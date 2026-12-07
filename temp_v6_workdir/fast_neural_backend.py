"""Cached physical features and tensor-noise inference for the compact receiver.

The optional 4x4 solve preserves the historical *biased* LMMSE definition;
it does not substitute the unit-gain equalizer used by other baselines.
"""
from v11_paths import configure_runtime
configure_runtime()

import copy
import torch
from torch import nn

from compact_neural_backend import compact_from_reference, data_views


class FastNeuralBackend(nn.Module):
    def __init__(self, backend, depth=3, solve_size=4):
        super().__init__()
        if not 1 <= depth <= len(backend.detector.iterations):
            raise ValueError("Invalid unfolded depth")
        if solve_size not in (4, 8):
            raise ValueError("Expected a transmit- or receive-side solve")
        self.detector = copy.deepcopy(backend.detector)
        self.detector.iterations = nn.ModuleList(list(self.detector.iterations)[:depth])
        self.detector.num_iterations = depth
        self.demapper = copy.deepcopy(backend.demapper)
        self.solve_size = solve_size
        self.register_buffer("identity", torch.eye(solve_size, dtype=torch.complex64), persistent=False)

    def equalize(self, y, h, n0):
        b, nr, ns, nf = y.shape
        hf = h.permute(0, 3, 4, 1, 2).reshape(-1, nr, 4)
        yf = y.permute(0, 2, 3, 1).reshape(-1, nr)
        hh = hf.mH
        noise = n0[:, None, None].expand(b, ns, nf).reshape(-1, 1, 1)
        if self.solve_size == 4:
            matrix = torch.bmm(hh, hf) + noise*self.identity
            weights, info = torch.linalg.solve_ex(matrix, hh, check_errors=False)
        else:
            matrix = torch.bmm(hf, hh) + noise*self.identity
            wh, info = torch.linalg.solve_ex(matrix, hf, check_errors=False)
            weights = wh.mH
        x = torch.bmm(weights, yf.unsqueeze(-1)).squeeze(-1)
        variance = noise.squeeze(-1)*weights.abs().square().sum(dim=-1)
        shape = (b, ns, nf, 4)
        return (x.reshape(shape).permute(0, 3, 1, 2).contiguous(),
                variance.reshape(shape).permute(0, 3, 1, 2).contiguous(), info)

    @staticmethod
    def physical_cache(h):
        gram = torch.einsum("brtsf,brusf->btusf", h.conj(), h)
        scale = h.abs().square().sum(dim=1).mean(dim=1).clamp_min(1e-8)
        gram = gram / scale[:, None, None, :, :]
        g = gram.permute(0, 3, 4, 1, 2)
        return scale, g.real.flatten(-2), g.imag.flatten(-2)

    @staticmethod
    def matched(y, h, x, scale):
        residual = y - torch.einsum("brtsf,btsf->brsf", h, x)
        return torch.einsum("brtsf,brsf->btsf", h.conj(), residual)/scale.unsqueeze(1)

    def initial(self, y, h, x, variance, cache):
        scale, gre, gim = cache
        matched = self.matched(y, h, x, scale).permute(0, 2, 3, 1)
        xx = x.permute(0, 2, 3, 1)
        noise = variance.clamp_min(1e-10).log10().permute(0, 2, 3, 1)
        features = torch.cat((xx.real, xx.imag, matched.real, matched.imag, gre, gim, noise), -1)
        detector = self.detector
        hidden = detector.backbone(detector.input_norm(features))
        ri = detector.output(hidden)
        delta = torch.complex(ri[..., :4], ri[..., 4:]).permute(0, 3, 1, 2).contiguous()
        raw = detector.variance_output(hidden)
        bound = detector.max_log_variance_correction
        log_update = (bound*torch.tanh(raw/bound)).permute(0, 3, 1, 2).contiguous()
        return x+delta, (variance*log_update.exp()).clamp_min(1e-10)

    def iteration(self, layer, y, h, x, variance, points, cache):
        scale, gre, gim = cache
        matched = self.matched(y, h, x, scale)
        proposal = x + layer.matched_step_logit.sigmoid()*matched
        displacement = layer._soft_project(proposal, variance, points)-x
        xx = x.permute(0, 2, 3, 1)
        rr = matched.permute(0, 2, 3, 1)
        pp = displacement.permute(0, 2, 3, 1)
        noise = variance.clamp_min(1e-10).log10().permute(0, 2, 3, 1)
        features = torch.cat((xx.real, xx.imag, rr.real, rr.imag, pp.real, pp.imag, gre, gim, noise), -1)
        hidden = layer.backbone(layer.input_norm(features))
        ri = layer.symbol_output(hidden)
        learned = torch.complex(ri[..., :4], ri[..., 4:]).permute(0, 3, 1, 2).contiguous()
        update = displacement+.25*matched+.1*learned
        magnitude = update.abs().clamp_min(1e-8)
        bound = layer.max_symbol_update
        update = update*((bound*torch.tanh(magnitude/bound))/magnitude)
        x = x+layer.symbol_gate_logits.tanh().view(1, 4, 1, 1)*update
        vb = layer.max_log_variance_update
        log_update = (vb*torch.tanh(layer.variance_output(hidden)/vb)).permute(0, 3, 1, 2).contiguous()
        variance = (variance*(layer.variance_gate_logits.tanh().view(1, 4, 1, 1)*log_update).exp()).clamp_min(1e-10)
        return x, variance

    def from_equalized(self, y, h, x, variance, points):
        cache = self.physical_cache(h)
        xb, vb = self.initial(y, h, x, variance, cache)
        current, current_variance = xb, vb
        for layer in self.detector.iterations:
            current, current_variance = self.iteration(layer, y, h, current, current_variance, points, cache)
        llr = self.demapper(current, current_variance).permute(0, 2, 3, 1, 4).reshape(len(y), -1, 24)
        return dict(llr=llr, x_detected=current, no_eff_corrected=current_variance,
                    base_x_detected=xb, base_no_eff_corrected=vb)

    def full_result(self, y, h, n0, points):
        x, variance, info = self.equalize(y, h, n0)
        result = self.from_equalized(y, h, x, variance, points)
        result["solver_info"] = info
        return result

    def forward(self, y, h, n0, points):
        return self.full_result(y, h, n0, points)["llr"]


class FastReceiver(nn.Module):
    """Vectorized pilot LS, unchanged FRMCM, and a data-only neural backend."""
    def __init__(self, reference, backend):
        super().__init__()
        self.frmcm = reference.frmcm
        self.backend = backend
        wf = reference.wf
        ti = wf.nearest_t[None, :, None].expand(4, 14, 64)
        fi = wf.nearest_f[:, None, :].expand(4, 14, 64)
        pilots = wf.xp.gather(1, ti).gather(2, fi)
        self.register_buffer("pilot_positions", (ti*64+fi).reshape(-1))
        self.register_buffer("pilots", pilots)
        self.register_buffer("data_idx", wf.data_idx)
        self.register_buffer("points", wf.constellation)

    def estimate(self, y):
        ls = y.flatten(2).index_select(2, self.pilot_positions).reshape(len(y), 8, 4, 14, 64)/self.pilots[None, None]
        return self.frmcm(ls.unsqueeze(1).unsqueeze(3)).squeeze(1).squeeze(2)

    def forward(self, y, n0):
        hh = self.estimate(y)
        yd, hd = y.index_select(2, self.data_idx), hh.index_select(3, self.data_idx)
        return self.backend(yd, hd, n0, self.points)


def load_compact(reference, checkpoint):
    payload = torch.load(checkpoint, map_location=next(reference.parameters()).device, weights_only=False)
    backend, _ = compact_from_reference(reference, payload["width"])
    backend.load_state_dict(payload["backend_state_dict"], strict=True)
    return backend.eval()
