"""The two earlier baselines must have the parameter counts of their originals."""
import torch

from ethsl import keypoints, models


def count(m):
    return sum(p.numel() for p in m.parameters())


def test_conv_bigru_baseline_matches_keras_parameter_count():
    # Keras total is 6,976,004, of which 2 * (48 + 96 + 192 + 256) are BatchNorm running
    # statistics that PyTorch keeps as buffers.
    m = models.ConvBiGRUBaseline(100)
    assert count(m) == 6_976_004 - 2 * (48 + 96 + 192 + 256)
    assert m(torch.zeros(2, 48, 150, 3)).shape == (2, 100)
    assert m(torch.zeros(2, 32, 150, 3)).shape == (2, 100)
    # L2 goes on convolution kernels, GRU input kernels and the hidden dense layer only.
    assert sum(p.numel() for p in m.decay_parameters()) == 651_616 - 592 + 2 * 3 * 192 * (4608 + 384) + 384 * 256


def test_gonfa_gru_matches_published_parameter_count():
    m = models.GonfaGRU(20)
    assert count(m) == 4_364_068
    assert m(torch.zeros(2, 30, 1662)).shape == (2, 20)


def test_pose_transformer_runs():
    for source, dim in keypoints.TOKEN_DIM.items():
        m = models.PoseTransformer(13, input_dim=dim)
        assert m(torch.zeros(2, 32, dim)).shape == (2, 13)
