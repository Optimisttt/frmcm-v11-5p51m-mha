from __future__ import annotations

import math

import torch


def gaussian_orthogonal_random_matrix(
    nb_rows: int,
    nb_columns: int,
    scaling: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compatibility implementation for FRMCM.py.

    The published nnk package available in this environment does not expose the
    nnk.nnk module expected by the original FRMCM.py. This local module preserves
    the required import path without changing FRMCM.py.
    """

    blocks = []
    remaining_rows = nb_rows
    while remaining_rows > 0:
        rows = min(remaining_rows, nb_columns)
        unstructured_block = torch.randn((nb_columns, nb_columns), device=device)
        q, _ = torch.linalg.qr(unstructured_block, mode="reduced")
        blocks.append(q[:rows])
        remaining_rows -= rows

    final_matrix = torch.cat(blocks, dim=0)
    if scaling == 0:
        multiplier = torch.randn((nb_rows, nb_columns), device=device).norm(dim=1)
    elif scaling == 1:
        multiplier = math.sqrt(float(nb_columns)) * torch.ones(nb_rows, device=device)
    else:
        raise ValueError(f"Unsupported scaling={scaling}")

    return torch.diag(multiplier) @ final_matrix


def phi_relu_mapping_torch(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return torch.relu(x)
