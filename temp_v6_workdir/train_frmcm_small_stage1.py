from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn


os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib-codex")
)

import FRMCM  # noqa: E402


class RMSNormCompat(FRMCM.RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6, **kwargs) -> None:
        del kwargs
        super().__init__(dim, eps=eps)


FRMCM.RMSNorm = RMSNormCompat


def load_project_model_class(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    import_src = None
    model_src = None

    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if import_src is None and "from sionna.phy import Block" in src:
            import_src = src
        if model_src is None and "class Model(Block):" in src:
            model_src = src

    if import_src is None or model_src is None:
        raise RuntimeError("Could not find import cell or Model cell in notebook.")

    import_src = "\n".join(
        line for line in import_src.splitlines() if not line.strip().startswith("%")
    )

    ns = {}
    exec(import_src, ns)
    exec(model_src, ns)
    return ns["Model"]


class FRMCMSmallEstimator(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        residual_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.config = {
            "Nf": 64,
            "Na": 32,
            "Ns": 14,
            "channels": 2,
            "patch_size": (16, 8),
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "residual_scale": residual_scale,
        }
        self.backbone = FRMCM.MaskedCausalTransformer(
            Nf=64,
            Na=32,
            Ns=14,
            channels=2,
            patch_size=(16, 8),
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            cls_token=True,
            is_mask=False,
            norm_layer=RMSNormCompat,
        )
        self.projection_head = nn.Linear(embed_dim, 2 * 16 * 8)
        self.residual_scale = float(residual_scale)

    @staticmethod
    def to_frmcm(h_ls: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(h_ls):
            raise TypeError(f"h_ls must be complex, got {h_ls.dtype}")
        if tuple(h_ls.shape[1:]) != (1, 8, 1, 4, 14, 64):
            raise ValueError(f"Expected h_ls [B,1,8,1,4,14,64], got {tuple(h_ls.shape)}")
        batch_size = h_ls.shape[0]
        h = h_ls[:, 0, :, 0, :, :, :]
        h = h.permute(0, 3, 4, 1, 2).contiguous()
        h = h.reshape(batch_size, 14, 64, 32)
        return torch.stack((h.real, h.imag), dim=2)

    @staticmethod
    def from_frmcm(x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[1:]) != (14, 2, 64, 32):
            raise ValueError(f"Expected [B,14,2,64,32], got {tuple(x.shape)}")
        batch_size = x.shape[0]
        h = torch.complex(x[:, :, 0, :, :], x[:, :, 1, :, :])
        h = h.reshape(batch_size, 14, 64, 8, 4)
        h = h.permute(0, 3, 4, 1, 2).contiguous()
        return h.unsqueeze(1).unsqueeze(3)

    @staticmethod
    def recover_patches(x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(batch_size, 14, 4, 4, 2, 16, 8)
        x = x.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
        return x.reshape(batch_size, 14, 2, 64, 32)

    def forward_frmcm(self, x: torch.Tensor) -> torch.Tensor:
        _, features = self.backbone(x, 0.0)
        patches = self.projection_head(features[:, 1:, :])
        return self.recover_patches(patches)

    def forward(self, h_ls: torch.Tensor) -> torch.Tensor:
        frmcm_in = self.to_frmcm(h_ls)
        frmcm_raw = self.forward_frmcm(frmcm_in)
        frmcm_out = frmcm_in + self.residual_scale * (frmcm_raw - frmcm_in)
        return self.from_frmcm(frmcm_out)


def nmse(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x_hat - x).square()) / (
        torch.mean(torch.abs(x).square()) + 1e-8
    )


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ebno-min", type=float, default=0.0)
    parser.add_argument("--ebno-max", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/frmcm_small_stage1"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    Model = load_project_model_class(Path("sionna_project_baseline.ipynb"))
    link = Model(
        domain="freq",
        direction="uplink",
        cdl_model="A",
        delay_spread=100e-9,
        channel_estimator_mode="ls",
        receiver_mode="official_lmmse",
        return_debug=True,
    )

    estimator = FRMCMSmallEstimator()
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=args.lr, weight_decay=1e-4)

    ckpt_path = args.out_dir / "frmcm_small_stage1_step50.pt"
    log_path = args.out_dir / "train_log.csv"
    cfg_path = args.out_dir / "config.json"

    config = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "ebno_min": args.ebno_min,
        "ebno_max": args.ebno_max,
        "seed": args.seed,
        "trainable_params": count_parameters(estimator),
        "model_config": estimator.config,
        "loss": "nmse(h_pred, h_true)",
    }
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    start = time.time()
    print("FRMCM_SMALL_STAGE1_START")
    print("trainable_params", config["trainable_params"])

    for step in range(1, args.steps + 1):
        ebno_db = float(
            torch.empty(()).uniform_(args.ebno_min, args.ebno_max).item()
        )
        debug = link.forward_debug(batch_size=args.batch_size, ebno_db=ebno_db)
        h_ls = debug["h_ls"]
        h_true = debug["h_true"]

        optimizer.zero_grad(set_to_none=True)
        h_pred = estimator(h_ls)
        loss = nmse(h_pred, h_true)
        ls_nmse = nmse(h_ls, h_true)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(estimator.parameters(), max_norm=1.0)
        optimizer.step()

        row = {
            "step": step,
            "ebno_db": ebno_db,
            "loss_nmse": float(loss.detach().item()),
            "ls_nmse": float(ls_nmse.detach().item()),
            "elapsed_sec": time.time() - start,
        }
        rows.append(row)
        print(
            f"step={step:03d} ebno={ebno_db:5.2f} "
            f"loss_nmse={row['loss_nmse']:.6g} "
            f"ls_nmse={row['ls_nmse']:.6g}"
        )

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["step", "ebno_db", "loss_nmse", "ls_nmse", "elapsed_sec"],
        )
        writer.writeheader()
        writer.writerows(rows)

    torch.save(
        {
            "model_state_dict": estimator.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "last_step": args.steps,
            "last_loss_nmse": rows[-1]["loss_nmse"],
        },
        ckpt_path,
    )

    print("FRMCM_SMALL_STAGE1_DONE")
    print("checkpoint", ckpt_path)
    print("log", log_path)
    print("final_loss_nmse", rows[-1]["loss_nmse"])
    print("final_ls_nmse", rows[-1]["ls_nmse"])


if __name__ == "__main__":
    main()
