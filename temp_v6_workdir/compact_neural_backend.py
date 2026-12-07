"""Data-only inference and a narrower, checkpoint-initialized MIMO backend."""
from v11_paths import configure_runtime
configure_runtime()

import copy

import torch
from torch import nn

from neural_mimo_detector_v92 import UnfoldedMIMODetectorV92
from sionna_components import LMMSEEqualizer


class DataOnlyNeuralBackend(nn.Module):
    """Keep the existing equalizer, three unfolded layers and soft demapper."""

    def __init__(self, detector, demapper):
        super().__init__()
        self.detector = detector
        self.demapper = demapper
        self.equalizer = LMMSEEqualizer()

    def from_equalized(self, y, h, x, variance, points):
        result = self.detector(y, h, x, variance, points,
                               uncertainty_enabled=True, active_iterations=3)
        llr = self.demapper(result["x_detected"], result["no_eff_corrected"])
        result["llr"] = llr.permute(0, 2, 3, 1, 4).reshape(len(y), -1, 24)
        return result

    def forward(self, y, h, n0, points):
        assert torch.all(n0 == n0[0])
        x, variance = self.equalizer(y, h, no=float(n0[0]), num_rx=8, num_tx=4)
        return self.from_equalized(y, h, x, variance, points)["llr"]


def data_views(wf, y, h):
    return y.index_select(2, wf.data_idx), h.index_select(3, wf.data_idx)


def compact_from_reference(reference, width=128):
    """Select connected hidden channels, preserving heads/iterations/demapper.

    Selection uses incoming/outgoing weight norms only, never validation/test
    labels. The third hidden representation remains 128-dimensional.
    """
    source = reference.mimo_detector
    device = next(source.parameters()).device
    detector = UnfoldedMIMODetectorV92(
        num_tx=4, hidden_dims=(width, width, 128), num_iterations=3,
        iteration_hidden_dims=(128, 96), max_log_variance_correction=2.,
    ).to(device)
    old = source.state_dict()
    state = detector.state_dict()
    for name in state:
        if state[name].shape == old[name].shape:
            state[name] = old[name].clone()
    first = source.backbone[0].weight.norm(dim=1) * source.backbone[2].weight.norm(dim=0)
    second = source.backbone[2].weight.norm(dim=1) * source.backbone[4].weight.norm(dim=0)
    first_idx = first.topk(width).indices.sort().values
    second_idx = second.topk(width).indices.sort().values
    state["backbone.0.weight"] = old["backbone.0.weight"][first_idx].clone()
    state["backbone.0.bias"] = old["backbone.0.bias"][first_idx].clone()
    state["backbone.2.weight"] = old["backbone.2.weight"][second_idx][:, first_idx].clone()
    state["backbone.2.bias"] = old["backbone.2.bias"][second_idx].clone()
    state["backbone.4.weight"] = old["backbone.4.weight"][:, second_idx].clone()
    detector.load_state_dict(state, strict=True)
    backend = DataOnlyNeuralBackend(detector, copy.deepcopy(reference.demapper)).to(device)
    backend.requires_grad_(True)
    return backend, dict(first_hidden_indices=first_idx.cpu().tolist(),
                         second_hidden_indices=second_idx.cpu().tolist())
