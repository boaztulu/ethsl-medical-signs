"""Models. The first two are re-implementations of earlier baselines; their parameter
counts are checked in tests/test_models.py."""
import math

import torch
from torch import nn


class ConvBiGRUBaseline(nn.Module):
    """An earlier landmark baseline for this dataset: Conv2D blocks over a
    (frames x landmarks x 3) array, two bidirectional GRUs and a dense head, written for
    Keras (6,976,004 Keras parameters at 100 classes).

    Reproduced as described: the 3x3 kernels run over (time, landmark index) and time is
    pooled to a quarter. BatchNorm constants and weight initialisation follow the Keras
    defaults. Two Keras behaviours have no PyTorch equivalent and differ here:
    `recurrent_dropout=0.05` is omitted, and the dropout on each GRU's input draws a new
    mask per time step where Keras holds one mask per sequence.
    """

    def __init__(self, num_classes, frames=48, landmarks=150):
        super().__init__()

        def block(cin, cout, pool, drop):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                      nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01)]  # Keras: epsilon 1e-3, momentum 0.99
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers + [nn.Dropout(drop)]

        self.conv = nn.Sequential(*block(3, 48, (1, 2), 0.10), *block(48, 96, (2, 2), 0.15),
                                  *block(96, 192, (2, 2), 0.20), *block(192, 256, None, 0.25))
        width = landmarks // 2 // 2 // 2
        self.gru1 = nn.GRU(width * 256, 192, batch_first=True, bidirectional=True)
        self.gru2 = nn.GRU(384, 192, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.25)
        self.dense = nn.Linear(384, 256)
        self.out = nn.Linear(256, num_classes)
        self.head_drop = nn.Dropout(0.40)
        for name, p in self.named_parameters():   # Keras: Glorot kernels, orthogonal recurrent kernels, zero biases
            if "weight_hh" in name:
                for chunk in p.chunk(3, dim=0):
                    nn.init.orthogonal_(chunk)
            elif p.ndim > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def decay_parameters(self):
        """The tensors the original regularises: convolution kernels, GRU input kernels
        and the hidden dense layer (not recurrent kernels, not the output layer)."""
        return [p for n, p in self.named_parameters()
                if p.ndim > 1 and "weight_hh" not in n and not n.startswith("out.")]

    def forward(self, x):                      # (B, T, L, 3)
        x = self.conv(x.permute(0, 3, 1, 2))   # (B, 256, T/4, L/8)
        x = x.permute(0, 2, 3, 1).flatten(2)   # (B, T/4, L/8 * 256), Keras reshape order
        x, _ = self.gru1(self.drop(x))
        _, h = self.gru2(self.drop(x))
        return self.out(self.head_drop(torch.relu(self.dense(torch.cat([h[0], h[1]], dim=1)))))


class GonfaGRU(nn.Module):
    """The model selected by Gonfa et al. (Sci. Rep. 2025): nine stacked GRUs on
    30 x 1,662 flattened MediaPipe Holistic values. 4,364,068 parameters at 20 classes."""

    UNITS = (256, 448, 224, 224, 320, 256, 128, 64, 64)

    def __init__(self, num_classes, input_dim=1662):
        super().__init__()
        dims = (input_dim,) + self.UNITS
        self.grus = nn.ModuleList(nn.GRU(a, b, batch_first=True) for a, b in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(0.3)
        self.head = nn.Sequential(nn.Linear(self.UNITS[-1], 80), nn.ReLU(), nn.Linear(80, num_classes))

    def forward(self, x):                      # (B, 30, 1662)
        for i, gru in enumerate(self.grus):
            if i == len(self.grus) - 1:
                x = self.drop(x)
            x, _ = gru(x)
        return self.head(x[:, -1])


class PoseTransformer(nn.Module):
    """Temporal transformer over per-frame keypoint tokens (see keypoints.tokens)."""

    def __init__(self, num_classes, input_dim, dim=192, depth=4, heads=4, dropout=0.2, frames=32,
                 input_norm=False, input_dropout=0.0):
        super().__init__()
        # Image-encoder features are large and unnormalised: normalise them and drop part of
        # them before the embedding (`input_norm`, `input_dropout`); keypoint tokens need neither.
        front = ([nn.LayerNorm(input_dim)] if input_norm else []) + ([nn.Dropout(input_dropout)] if input_dropout else [])
        self.embed = nn.Sequential(*front, nn.Linear(input_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        pos = torch.zeros(frames + 1, dim)
        t = torch.arange(frames + 1)[:, None]
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pos[:, 0::2], pos[:, 1::2] = torch.sin(t * div), torch.cos(t * div)
        self.register_buffer("pos", pos[None])
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):                      # (B, T, D)
        x = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(x)], dim=1) + self.pos[:, : x.shape[1] + 1]
        return self.head(self.norm(self.encoder(x)[:, 0]))


def load_pretrained(model, path):
    """Copy pretrained weights into `model`, leaving its classification head as initialised.

    The file holds an encoder trained on another dataset (see scripts/pretrain_pose.py).
    Every tensor in it must exist in the model with the same shape: a silent partial load
    would pass for a pretrained model while training mostly from scratch.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    wrong = [k for k, v in state.items() if k not in own or own[k].shape != v.shape]
    if wrong:
        raise ValueError(f"{path} does not fit this model: {wrong[:5]}")
    if any(k.startswith("head.") for k in state):
        raise ValueError(f"{path} contains a classification head; save the encoder only")
    model.load_state_dict(state, strict=False)


def build(name, num_classes, **kw):
    return {"conv_bigru": ConvBiGRUBaseline, "gonfa_gru": GonfaGRU, "pose_transformer": PoseTransformer}[name](num_classes, **kw)
