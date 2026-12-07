"""Complex-domain, norm-ordered QR K-best with explicit bit labeling.

No learned receiver parameters. Squared distances use complex noise variance
(not its per-real-component half). The caller supplies scalar covariance per
RE; this changes LLR scale, not the search ordering. Follows the QR/list-search
formulation documented by NVlabs/Sionna KBestDetector, with our P0/P1 sign.
"""
from v11_paths import configure_runtime
configure_runtime()

import numpy as np
import torch


class ComplexKBest:
    def __init__(self, constellation, labels, k=64, chunk_size=512, llr_clip=20.0,
                 qr_backend="numpy"):
        self.points = constellation
        self.labels = labels.bool()
        self.k = int(k)
        self.chunk_size = int(chunk_size)
        self.llr_clip = float(llr_clip)
        self.qr_backend = qr_backend
        if self.k < 1 or self.chunk_size < 1 or self.llr_clip <= 0:
            raise ValueError("Positive K, chunk size and LLR bound required")
        if len(self.points) != len(self.labels):
            raise ValueError("One bit label per constellation point required")

    def _factor(self, h):
        if h.shape[2] > h.shape[1]:
            raise ValueError("This QR search requires Nr >= Nt")
        order = h.abs().square().sum(dim=1).argsort(dim=-1, descending=True)
        hs = h.gather(2, order[:, None, :].expand_as(h))
        if self.qr_backend == "numpy":
            # Tiny complex matrices are expensive through this Windows CUDA QR
            # backend. CPU LAPACK factors the same matrices; search remains GPU.
            qn, rn = np.linalg.qr(hs.cpu().numpy(), mode="reduced")
            q = torch.from_numpy(np.ascontiguousarray(qn)).to(h.device)
            r = torch.from_numpy(np.ascontiguousarray(rn)).to(h.device)
        elif self.qr_backend == "torch":
            q, r = torch.linalg.qr(hs, mode="reduced")
        else:
            raise ValueError("Unknown QR backend")
        return q, r, order.argsort(dim=-1)

    def _prepare(self, y, h):
        q, r, inverse = self._factor(h)
        z = (q.mH @ y[..., None]).squeeze(-1)
        return z, r, inverse

    def _search(self, y, h):
        """General unshared reference interface, also used by verification."""
        return self._search_prepared(*self._prepare(y, h))

    def _search_prepared(self, z, r, inverse):
        n, streams = z.shape
        paths = torch.zeros(n, 1, streams, device=z.device, dtype=torch.long)
        distance = torch.zeros(n, 1, device=z.device, dtype=z.real.dtype)
        for level in range(streams - 1, -1, -1):
            if level + 1 < streams:
                interference = (r[:, None, level, level + 1:]
                                * self.points[paths[..., level + 1:]]).sum(-1)
            else:
                interference = torch.zeros_like(distance, dtype=z.dtype)
            residual = z[:, None, level] - interference
            expanded = distance[..., None] + (
                residual[..., None] - r[:, None, level, level, None] * self.points
            ).abs().square()
            flat = expanded.flatten(1)
            count = min(self.k, flat.shape[1])
            distance, selected = flat.topk(count, dim=1, largest=False, sorted=True)
            parent = selected // len(self.points)
            paths = paths.gather(1, parent[..., None].expand(-1, -1, streams))
            paths[..., level] = selected % len(self.points)
        paths = paths.gather(2, inverse[:, None].expand(-1, paths.shape[1], -1))
        return distance, paths

    def _bit_distances(self, distance, paths):
        # Vectorize bits to avoid many tiny CUDA launches (especially on WDDM).
        # At the bounded RE chunk size this adds only a few tens of MiB.
        bits = self.labels[paths]
        expanded = distance[..., None, None].expand_as(bits)
        d0 = expanded.masked_fill(bits, torch.inf).amin(dim=1)
        d1 = expanded.masked_fill(~bits, torch.inf).amin(dim=1)
        return d0, d1

    def llr_from_distances(self, d0, d1, variance):
        missing = ~torch.isfinite(d0) | ~torch.isfinite(d1)
        raw = (d1 - d0) / variance[..., None, None].clamp_min(1e-12)
        llr = raw.clamp(-self.llr_clip, self.llr_clip)
        return llr, missing

    @torch.inference_mode()
    def detect(self, y, h, variances, prepared=None):
        """Flat RE input, multiple scalar noise models sharing the same search.

        Return name -> LLR [N,S,bits], plus missing-counterhypothesis flags.
        Equal minima resolve to LLR zero, matching the project's hard LLR<0.
        """
        predictions = {name: [] for name in variances}
        missing_parts = []
        prepared = self._prepare(y, h) if prepared is None else prepared
        for start in range(0, len(y), self.chunk_size):
            stop = start + self.chunk_size
            distance, paths = self._search_prepared(*(part[start:stop] for part in prepared))
            d0, d1 = self._bit_distances(distance, paths)
            for name, variance in variances.items():
                llr, missing = self.llr_from_distances(d0, d1, variance[start:stop])
                predictions[name].append(llr)
            missing_parts.append(missing)
        outputs = {key: torch.cat(value) for key, value in predictions.items()}
        if any(not torch.isfinite(value).all() for value in outputs.values()):
            raise FloatingPointError("Nonfinite list LLR")
        return outputs, torch.cat(missing_parts)

    @torch.inference_mode()
    def prepare_waveform(self, wf, y, h, n0, err):
        """Reuse the exact two time slices produced by nearest-neighbour LS.

        Only this LS waveform wrapper exploits repeated H. Generic detect()
        makes no static-channel/time-sharing assumption.
        """
        batch = len(y)
        yd = y.index_select(2, wf.data_idx).permute(0, 2, 3, 1).reshape(-1, 8)
        if not torch.equal(h, h.index_select(3, wf.nearest_t)):
            raise ValueError("QR sharing wrapper requires nearest-neighbour LS time repetition")
        pilot_times = torch.tensor([2, 11], device=h.device)
        unique_h = h.index_select(3, pilot_times).permute(0, 3, 4, 1, 2).reshape(-1, 8, 4)
        q, r, inverse = self._factor(unique_h)
        period = (wf.nearest_t.index_select(0, wf.data_idx) == 11).long()
        ids = (((torch.arange(batch, device=h.device)[:, None, None]*2
                  + period[None, :, None])*64)
               + torch.arange(64, device=h.device)[None, None, :]).reshape(-1)
        z = (q[ids].mH @ yd[..., None]).squeeze(-1)
        prepared = (z, r[ids], inverse[ids])
        nominal = n0[:, None, None].expand(batch, 12, 64).reshape(-1)
        # Same diagonal/white approximation as Waveform.lmmse(err=...).
        # Includes pilot AWGN error, not nearest-neighbour interpolation bias.
        error_noise = (n0[:, None, None]
                       + wf.constellation.abs().square().mean() * err.sum(dim=1))
        error_noise = error_noise.index_select(1, wf.data_idx).reshape(-1)
        return yd, {"awgn": nominal, "ls_error": error_noise}, prepared

    @torch.inference_mode()
    def waveform(self, wf, y, h, n0, err, prepared=None):
        batch = len(y)
        yd, variances, factors = self.prepare_waveform(wf, y, h, n0, err) if prepared is None else prepared
        outputs, missing = self.detect(yd, None, variances, prepared=factors)
        return ({key: value.reshape(batch, 768, 24) for key, value in outputs.items()},
                missing.reshape(batch, 768, 24))


@torch.inference_mode()
def verification(device):
    """Independent exhaustive reference, permutation/sign and noiseless checks."""
    from v10_data import Waveform, error_count

    rng = torch.Generator(device=device).manual_seed(2026101901)
    qpsk = torch.tensor([1+1j, -1+1j, 1-1j, -1-1j], device=device,
                        dtype=torch.complex128) / 2**0.5
    labels = ((torch.arange(4, device=device)[:, None]
               >> torch.arange(2, device=device)) & 1).bool()
    y = torch.randn(29, 4, device=device, dtype=torch.complex128, generator=rng)
    h = torch.randn(29, 4, 2, device=device, dtype=torch.complex128, generator=rng)
    # Strong column imbalance forces nontrivial per-RE stream ordering.
    h[:, :, 0] *= 3.0
    detector = ComplexKBest(qpsk, labels, 16, chunk_size=7, llr_clip=1000)
    ids = torch.cartesian_prod(torch.arange(4, device=device), torch.arange(4, device=device))
    symbols = qpsk[ids]
    # Direct original-coordinate Euclidean metric, independent of QR/search.
    distances = (y[:, None] - torch.einsum("nrs,ks->nkr", h, symbols)).abs().square().sum(-1)
    expected = []
    for stream in range(2):
        bit_llrs = []
        for bit in range(2):
            flag = labels[ids[:, stream], bit]
            bit_llrs.append(distances[:, flag].amin(-1) - distances[:, ~flag].amin(-1))
        expected.append(torch.stack(bit_llrs, -1))
    expected = torch.stack(expected, 1)
    got, _ = detector.detect(y, h, {"unit": torch.ones(29, device=device)})
    maximum = float((got["unit"] - expected).abs().max())
    assert maximum < 1e-9, maximum
    # Chunking must not alter the same RE's answer.
    detector.chunk_size = 512
    unchunked, _ = detector.detect(y, h, {"unit": torch.ones(29, device=device)})
    assert torch.allclose(got["unit"], unchunked["unit"], atol=1e-10, rtol=1e-10)
    wf = Waveform().to(device)
    identity = torch.zeros(2, 8, 4, 1, 64, device=device, dtype=torch.complex64)
    for stream in range(4):
        identity[:, stream, stream] = 1
    sample = wf.simulate(identity, 40, rng, noiseless=True)
    hls, err = wf.ls(sample["y"], sample["n0"])
    assert torch.allclose(hls, sample["h"], atol=1e-6)
    real = ComplexKBest(wf.constellation, wf.labels, 16, chunk_size=256)
    output, missing = real.waveform(wf, sample["y"], hls, sample["n0"], err)
    assert int(error_count(output["ls_error"], sample["bits"]).sum()) == 0
    assert torch.equal(output["awgn"] < 0, output["ls_error"] < 0)
    # Verify QR reuse on noisy, non-identity learned-64 channels against both
    # unshared CPU-QR and the original CUDA-QR implementation.
    random_h = torch.randn(1,8,4,1,64,device=device,dtype=torch.complex64,generator=rng)
    noisy = wf.simulate(random_h,15,rng)
    noisy_ls, noisy_err = wf.ls(noisy["y"],noisy["n0"])
    shared = real.prepare_waveform(wf,noisy["y"],noisy_ls,noisy["n0"],noisy_err)
    flat_h = noisy_ls.index_select(3,wf.data_idx).permute(0,3,4,1,2).reshape(-1,8,4)
    reference, _ = real.detect(shared[0],flat_h,shared[1])
    cached, _ = real.detect(shared[0],None,shared[1],shared[2])
    reuse_difference = float((reference["ls_error"]-cached["ls_error"]).abs().max())
    assert reuse_difference < 1e-4, reuse_difference
    assert torch.equal(reference["ls_error"]<0,cached["ls_error"]<0)
    cuda_reference = ComplexKBest(wf.constellation,wf.labels,16,256,qr_backend="torch")
    compared, _ = cuda_reference.detect(shared[0][:64],flat_h[:64],
                                       {key:value[:64] for key,value in shared[1].items()})
    backend_difference = float((compared["ls_error"]-reference["ls_error"][:64]).abs().max())
    assert backend_difference < 1e-3, backend_difference
    assert torch.equal(compared["ls_error"]<0,reference["ls_error"][:64]<0)
    return dict(passed=True, exhaustive_two_stream_qpsk_max_llr_difference=maximum,
                exhaustive_candidates=16, exhaustive_systems=29,
                noiseless_learned64_identity_ber=0, pilot_ls_recovery=True,
                original_stream_order_and_little_endian_labels=True,
                chunk_size_invariant=True, llr_convention="log(P0/P1); hard=(LLR<0)",
                cached_vs_unshared_qr_max_llr_difference=reuse_difference,
                numpy_vs_torch_qr_max_llr_difference=backend_difference,
                qr_backend_bit_decisions_identical=True,
                note="Exhaustive check uses double-precision direct metric, not detector internals.")
