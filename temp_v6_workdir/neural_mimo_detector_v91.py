"""V9.1 uncertainty-aware extension of the V9 residual MIMO detector."""
from __future__ import annotations

import torch
import torch.nn as nn

from neural_mimo_detector import ResidualMIMODetector


class UncertaintyAwareResidualMIMODetector(ResidualMIMODetector):
    """Refine both the LMMSE symbol estimate and its effective variance.

    The inherited symbol branch is checkpoint-compatible with V9.  The added
    log-variance head is zero initialized, hence an untrained V9.1 model is
    exactly equivalent to its V9 source checkpoint.
    """

    def __init__(
        self,
        num_tx: int = 4,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        max_log_variance_correction: float = 2.0,
    ) -> None:
        super().__init__(num_tx=num_tx, hidden_dims=hidden_dims)
        self.max_log_variance_correction = float(max_log_variance_correction)
        self.variance_output = nn.Linear(hidden_dims[-1], self.num_tx)
        nn.init.zeros_(self.variance_output.weight)
        nn.init.zeros_(self.variance_output.bias)

    def forward(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_lmmse: torch.Tensor,
        no_eff: torch.Tensor,
        uncertainty_enabled: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encode(y, h_hat, x_lmmse, no_eff)
        delta_ri = self.output(hidden)
        delta = torch.complex(
            delta_ri[..., : self.num_tx], delta_ri[..., self.num_tx :]
        ).permute(0, 3, 1, 2).contiguous()

        raw_log_correction = self.variance_output(hidden)
        bounded_log_correction = self.max_log_variance_correction * torch.tanh(
            raw_log_correction / self.max_log_variance_correction
        )
        log_correction = bounded_log_correction.permute(0, 3, 1, 2).contiguous()
        if uncertainty_enabled:
            corrected_no_eff = no_eff * torch.exp(log_correction)
        else:
            corrected_no_eff = no_eff
            log_correction = torch.zeros_like(no_eff)

        return (
            x_lmmse + delta,
            delta,
            corrected_no_eff.clamp_min(1e-10),
            log_correction,
        )

    def freeze_symbol_branch(self) -> None:
        """Stage A: train only the newly added uncertainty head."""
        self.requires_grad_(False)
        self.variance_output.requires_grad_(True)

    def unfreeze_all_detector_parameters(self) -> None:
        """Stage B: jointly fine-tune symbol and uncertainty branches."""
        self.requires_grad_(True)
