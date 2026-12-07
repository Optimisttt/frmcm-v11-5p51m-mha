"""V9.2 model-driven unfolded MIMO detector.

V9.2 preserves the trained V9.1 detector as its initialization, then appends
several gated interference-cancellation iterations.  Every new gate is exactly
zero at construction time, so an untrained V9.2 detector is numerically
identical to its V9.1 source checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from neural_mimo_detector_v91 import UncertaintyAwareResidualMIMODetector


class UnfoldedInterferenceCancellationLayer(nn.Module):
    """One shared per-resource-element detection iteration.

    The layer recomputes the receive residual, forms a normalized matched-
    filter step, softly projects the proposal onto the current trained
    64-point constellation, and predicts symbol and log-variance updates.
    Per-stream zero gates make the complete layer an exact identity at init.
    """

    def __init__(
        self,
        num_tx: int = 4,
        hidden_dims: tuple[int, ...] = (128, 96),
        max_symbol_update: float = 1.0,
        max_log_variance_update: float = 0.75,
    ) -> None:
        super().__init__()
        self.num_tx = int(num_tx)
        self.max_symbol_update = float(max_symbol_update)
        self.max_log_variance_update = float(max_log_variance_update)

        # x, matched residual, soft-projection displacement, Gram, log(no_eff)
        input_dim = 7 * self.num_tx + 2 * self.num_tx * self.num_tx
        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(in_dim, hidden_dim), nn.GELU()))
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.symbol_output = nn.Linear(in_dim, 2 * self.num_tx)
        self.variance_output = nn.Linear(in_dim, self.num_tx)

        # The proposals are meaningful before learning; only the gates are zero.
        self.matched_step_logit = nn.Parameter(torch.tensor(-1.0))
        self.temperature_log = nn.Parameter(torch.tensor(0.0))
        self.symbol_gate_logits = nn.Parameter(torch.zeros(self.num_tx))
        self.variance_gate_logits = nn.Parameter(torch.zeros(self.num_tx))

    @property
    def input_dim(self) -> int:
        return 7 * self.num_tx + 2 * self.num_tx * self.num_tx

    def _physical_features(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_current: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reconstructed = torch.einsum("brtsf,btsf->brsf", h_hat, x_current)
        residual = y - reconstructed
        matched = torch.einsum("brtsf,brsf->btsf", h_hat.conj(), residual)
        gram = torch.einsum("brtsf,brusf->btusf", h_hat.conj(), h_hat)
        scale = h_hat.abs().square().sum(dim=1).mean(dim=1).clamp_min(1e-8)
        matched = matched / scale.unsqueeze(1)
        gram = gram / scale[:, None, None, :, :]
        return residual, matched, gram

    def _soft_project(
        self,
        proposal: torch.Tensor,
        no_eff: torch.Tensor,
        constellation_points: torch.Tensor,
    ) -> torch.Tensor:
        points = constellation_points.reshape(1, 1, 1, 1, -1)
        temperature = self.temperature_log.exp().clamp(0.25, 4.0)
        denominator = (no_eff * temperature).clamp_min(1e-4).unsqueeze(-1)
        logits = -(proposal.unsqueeze(-1) - points).abs().square() / denominator
        probabilities = torch.softmax(logits, dim=-1)
        return (probabilities * points).sum(dim=-1)

    def forward(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_current: torch.Tensor,
        no_eff_current: torch.Tensor,
        constellation_points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        _, matched, gram = self._physical_features(y, h_hat, x_current)
        matched_step = torch.sigmoid(self.matched_step_logit)
        physical_proposal = x_current + matched_step * matched
        projected = self._soft_project(
            physical_proposal, no_eff_current, constellation_points
        )
        projection_delta = projected - x_current

        x_re = x_current.permute(0, 2, 3, 1).real
        x_im = x_current.permute(0, 2, 3, 1).imag
        r_re = matched.permute(0, 2, 3, 1).real
        r_im = matched.permute(0, 2, 3, 1).imag
        p_re = projection_delta.permute(0, 2, 3, 1).real
        p_im = projection_delta.permute(0, 2, 3, 1).imag
        gram_re = gram.permute(0, 3, 4, 1, 2).real.flatten(start_dim=-2)
        gram_im = gram.permute(0, 3, 4, 1, 2).imag.flatten(start_dim=-2)
        noise = torch.log10(no_eff_current.clamp_min(1e-10)).permute(0, 2, 3, 1)
        features = torch.cat(
            (x_re, x_im, r_re, r_im, p_re, p_im, gram_re, gram_im, noise),
            dim=-1,
        )
        if features.shape[-1] != self.input_dim:
            raise RuntimeError(
                f"Expected {self.input_dim} V9.2 features, got {features.shape[-1]}"
            )

        hidden = self.backbone(self.input_norm(features))
        learned_ri = self.symbol_output(hidden)
        learned = torch.complex(
            learned_ri[..., : self.num_tx], learned_ri[..., self.num_tx :]
        ).permute(0, 3, 1, 2).contiguous()

        # Combine model-driven and learned proposals, then bound unusually large
        # updates without changing the exact zero-gate identity invariant.
        raw_delta = projection_delta + 0.25 * matched + 0.1 * learned
        magnitude = raw_delta.abs().clamp_min(1e-8)
        bounded_magnitude = self.max_symbol_update * torch.tanh(
            magnitude / self.max_symbol_update
        )
        raw_delta = raw_delta * (bounded_magnitude / magnitude)
        symbol_gate = torch.tanh(self.symbol_gate_logits).view(1, -1, 1, 1)
        gated_delta = symbol_gate * raw_delta
        x_next = x_current + gated_delta

        raw_log_update = self.max_log_variance_update * torch.tanh(
            self.variance_output(hidden) / self.max_log_variance_update
        )
        raw_log_update = raw_log_update.permute(0, 3, 1, 2).contiguous()
        variance_gate = torch.tanh(self.variance_gate_logits).view(1, -1, 1, 1)
        gated_log_update = variance_gate * raw_log_update
        no_eff_next = (no_eff_current * torch.exp(gated_log_update)).clamp_min(1e-10)

        diagnostics = {
            "symbol_gate": torch.tanh(self.symbol_gate_logits),
            "variance_gate": torch.tanh(self.variance_gate_logits),
            "matched_step": matched_step,
            "temperature": self.temperature_log.exp().clamp(0.25, 4.0),
        }
        return x_next, no_eff_next, gated_delta, gated_log_update, diagnostics


class UnfoldedMIMODetectorV92(UncertaintyAwareResidualMIMODetector):
    """V9.1 detector followed by gated unfolded IC iterations."""

    def __init__(
        self,
        num_tx: int = 4,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        max_log_variance_correction: float = 2.0,
        num_iterations: int = 3,
        iteration_hidden_dims: tuple[int, ...] = (128, 96),
    ) -> None:
        super().__init__(
            num_tx=num_tx,
            hidden_dims=hidden_dims,
            max_log_variance_correction=max_log_variance_correction,
        )
        self.num_iterations = int(num_iterations)
        self.iterations = nn.ModuleList(
            UnfoldedInterferenceCancellationLayer(
                num_tx=num_tx, hidden_dims=iteration_hidden_dims
            )
            for _ in range(self.num_iterations)
        )

    def forward(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_lmmse: torch.Tensor,
        no_eff: torch.Tensor,
        constellation_points: torch.Tensor,
        uncertainty_enabled: bool = True,
        active_iterations: int | None = None,
    ) -> dict[str, torch.Tensor | list | int]:
        x_base, base_delta, no_base, base_log = super().forward(
            y,
            h_hat,
            x_lmmse,
            no_eff,
            uncertainty_enabled=uncertainty_enabled,
        )
        depth = self.num_iterations if active_iterations is None else int(active_iterations)
        if not 0 <= depth <= self.num_iterations:
            raise ValueError(f"active_iterations must be in [0,{self.num_iterations}]")

        x_current = x_base
        no_current = no_base
        iteration_deltas = []
        iteration_log_updates = []
        iteration_diagnostics = []
        for layer in self.iterations[:depth]:
            (
                x_current,
                no_current,
                delta,
                log_update,
                diagnostics,
            ) = layer(y, h_hat, x_current, no_current, constellation_points)
            iteration_deltas.append(delta)
            iteration_log_updates.append(log_update)
            iteration_diagnostics.append(diagnostics)

        return {
            "x_detected": x_current,
            "no_eff_corrected": no_current,
            "detector_delta": x_current - x_lmmse,
            "log_variance_correction": torch.log(
                no_current.clamp_min(1e-10) / no_eff.clamp_min(1e-10)
            ),
            "base_x_detected": x_base,
            "base_no_eff_corrected": no_base,
            "base_detector_delta": base_delta,
            "base_log_variance_correction": base_log,
            "iteration_deltas": iteration_deltas,
            "iteration_log_updates": iteration_log_updates,
            "iteration_diagnostics": iteration_diagnostics,
            "active_iterations": depth,
        }

    def set_trainable_stage(self, stage: str) -> None:
        """Freeze everything except the requested V9.2 training stage."""
        self.requires_grad_(False)
        if stage.startswith("iteration_"):
            index = int(stage.split("_")[-1]) - 1
            if not 0 <= index < self.num_iterations:
                raise ValueError(stage)
            self.iterations[index].requires_grad_(True)
        elif stage == "joint":
            self.requires_grad_(True)
        else:
            raise ValueError(stage)
