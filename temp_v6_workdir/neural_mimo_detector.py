"""Trainable residual MIMO detector used by the V9 experiment.

The detector keeps the analytical LMMSE estimate as its initialization and
learns only a joint correction across all transmitted streams.  Its final
layer is zero-initialized, so an untrained detector is exactly equivalent to
the V7 LMMSE receiver.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualMIMODetector(nn.Module):
    """Joint per-resource-element residual detector.

    Inputs use all transmit streams together:
      * complex LMMSE estimate
      * complex matched-filter residual H^H(y-Hx)
      * complex normalized Gram matrix H^H H
      * log10 post-LMMSE effective noise variance

    The same MLP is shared by every OFDM symbol and subcarrier.
    """

    def __init__(
        self,
        num_tx: int = 4,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
    ) -> None:
        super().__init__()
        self.num_tx = int(num_tx)
        input_dim = 5 * self.num_tx + 2 * self.num_tx * self.num_tx
        output_dim = 2 * self.num_tx

        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(in_dim, hidden_dim), nn.GELU()))
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, output_dim)

        # Critical V9 invariant: before training, x_detected == x_lmmse.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @property
    def input_dim(self) -> int:
        return 5 * self.num_tx + 2 * self.num_tx * self.num_tx

    def build_features(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_lmmse: torch.Tensor,
        no_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Build the shared real-valued detector feature vector.

        Args:
            y:       [B, Nr, Ns, Nf] complex received grid.
            h_hat:   [B, Nr, Nt, Ns, Nf] complex channel estimate.
            x_lmmse: [B, Nt, Ns, Nf] complex LMMSE estimate.
            no_eff:  [B, Nt, Ns, Nf] real effective noise variance.
        """
        if x_lmmse.shape[1] != self.num_tx:
            raise ValueError(
                f"Expected Nt={self.num_tx}, got x_lmmse shape {tuple(x_lmmse.shape)}"
            )

        # Residual still unexplained by the LMMSE symbol estimate.
        y_reconstructed = torch.einsum("brtsf,btsf->brsf", h_hat, x_lmmse)
        receive_residual = y - y_reconstructed
        matched_residual = torch.einsum(
            "brtsf,brsf->btsf", h_hat.conj(), receive_residual
        )

        # Per-resource-element Gram matrix captures joint stream coupling.
        gram = torch.einsum("brtsf,brusf->btusf", h_hat.conj(), h_hat)
        channel_scale = (
            h_hat.abs().square().sum(dim=1).mean(dim=1).clamp_min(1e-8)
        )  # [B, Ns, Nf]
        matched_residual = matched_residual / channel_scale.unsqueeze(1)
        gram = gram / channel_scale[:, None, None, :, :]

        # Convert complex tensors to a shared real feature vector per RE.
        x_re = x_lmmse.permute(0, 2, 3, 1).real
        x_im = x_lmmse.permute(0, 2, 3, 1).imag
        r_re = matched_residual.permute(0, 2, 3, 1).real
        r_im = matched_residual.permute(0, 2, 3, 1).imag
        gram_re = gram.permute(0, 3, 4, 1, 2).real.flatten(start_dim=-2)
        gram_im = gram.permute(0, 3, 4, 1, 2).imag.flatten(start_dim=-2)
        noise = torch.log10(no_eff.clamp_min(1e-10)).permute(0, 2, 3, 1)

        features = torch.cat(
            (x_re, x_im, r_re, r_im, gram_re, gram_im, noise), dim=-1
        )
        if features.shape[-1] != self.input_dim:
            raise RuntimeError(
                f"Expected {self.input_dim} detector features, got {features.shape[-1]}"
            )

        return features

    def encode(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_lmmse: torch.Tensor,
        no_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Return the shared hidden representation for detector heads."""
        features = self.build_features(y, h_hat, x_lmmse, no_eff)
        return self.backbone(self.input_norm(features))

    def forward(
        self,
        y: torch.Tensor,
        h_hat: torch.Tensor,
        x_lmmse: torch.Tensor,
        no_eff: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the refined symbols and learned complex residual."""
        hidden = self.encode(y, h_hat, x_lmmse, no_eff)
        delta_ri = self.output(hidden)
        delta = torch.complex(
            delta_ri[..., : self.num_tx], delta_ri[..., self.num_tx :]
        ).permute(0, 3, 1, 2).contiguous()
        return x_lmmse + delta, delta


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
