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


# ----------------------------------------------------------------------------------------------
# Models of the like-for-like comparison. Every one of them reads the same tensor, the (B, T, 233)
# keypoint features of keypoints.tokens for RTMW, so inputs and augmentation are identical and
# only the network differs. The layout of the 233 values per frame:
#   body 11 points x 2 | left hand 21 x 2 | right hand 21 x 2 | left hand shape 21 x 2 |
#   right hand shape 21 x 2 | mouth 20 x 2 | found flags of left hand, right hand, mouth (3)
# ----------------------------------------------------------------------------------------------
TOKEN_POINTS = 115            # 11 + 4 * 21 + 20 points with two coordinates each
TOKEN_DIM_RTMW = 2 * TOKEN_POINTS + 3
_PART_SIZES = (11, 21, 21, 21, 21, 20)          # body, lh, rh, lh shape, rh shape, mouth
_PART_FLAG = (None, 0, 1, 0, 1, 2)              # which found flag belongs to each part (body: always shown)


def _check_tokens(x):
    if x.shape[-1] != TOKEN_DIM_RTMW:
        raise ValueError(f"expected {TOKEN_DIM_RTMW} keypoint values per frame (RTMW tokens), got {x.shape[-1]}")


def token_points(x):
    """(B, T, 233) -> (B, T, 115, 3): every point of the features as (x, y, found)."""
    _check_tokens(x)
    b, t, _ = x.shape
    pts = x[..., : 2 * TOKEN_POINTS].reshape(b, t, TOKEN_POINTS, 2)
    flags = x[..., 2 * TOKEN_POINTS:]
    found = [torch.ones_like(flags[..., :1]).expand(b, t, n) if f is None else flags[..., f:f + 1].expand(b, t, n)
             for n, f in zip(_PART_SIZES, _PART_FLAG)]
    return torch.cat([pts, torch.cat(found, dim=-1)[..., None]], dim=-1)


GRAPH_NODES = 73              # body 11, left hand 21, right hand 21, mouth 20


def token_graph(x):
    """(B, T, 233) -> (B, 5, T, 73): the same values as a skeleton graph. Channels: position
    (x, y) in the body frame, wrist-relative hand shape (x, y; zero on body and mouth nodes),
    and whether the part was found."""
    p = token_points(x)                                       # (B, T, 115, 3)
    body, lh, rh, lhs, rhs, mouth = torch.split(p, _PART_SIZES, dim=2)
    pos = torch.cat([body, lh, rh, mouth], dim=2)             # (B, T, 73, 3): x, y, found
    shape = torch.cat([torch.zeros_like(body[..., :2]), lhs[..., :2], rhs[..., :2], torch.zeros_like(mouth[..., :2])], dim=2)
    g = torch.cat([pos[..., :2], shape, pos[..., 2:]], dim=-1)  # (B, T, 73, 5)
    return g.permute(0, 3, 1, 2).contiguous()


def skeleton_edges():
    """Undirected edges of the 73-node skeleton (body in COCO order, hands in the 21-point
    layout, mouth as the outer and inner lip contours of the 68-point face)."""
    lh, rh, mo = 11, 32, 53
    body = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]
    fingers = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
               (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
    hands = [(lh + a, lh + b) for a, b in fingers] + [(rh + a, rh + b) for a, b in fingers] + [(9, lh), (10, rh)]
    outer = [(mo + i, mo + (i + 1) % 12) for i in range(12)]
    inner = [(mo + 12 + i, mo + 12 + (i + 1) % 8) for i in range(8)]
    mouth = outer + inner + [(mo + 0, mo + 12), (mo + 6, mo + 16), (0, mo + 3)]
    return body + hands + mouth


def spatial_adjacency(num_nodes=GRAPH_NODES, edges=None, root=0):
    """(3, V, V) adjacency of the spatial partition used by ST-GCN and SL-GCN: the node itself,
    neighbours closer to the root (the nose) and neighbours farther from it, each normalised so
    that the weights arriving at a node sum to one. Column w holds the weights into node w."""
    edges = edges if edges is not None else skeleton_edges()
    nbr = {i: set() for i in range(num_nodes)}
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    depth, frontier = {root: 0}, [root]
    while frontier:
        nxt = []
        for a in frontier:
            for b in nbr[a]:
                if b not in depth:
                    depth[b] = depth[a] + 1
                    nxt.append(b)
        frontier = nxt
    if len(depth) != num_nodes:
        raise ValueError("the skeleton graph is not connected")
    inward, outward = torch.zeros(num_nodes, num_nodes), torch.zeros(num_nodes, num_nodes)
    for a, b in edges:
        for src, dst in ((a, b), (b, a)):
            # a message from src arrives at dst; it comes from closer to the root if src is shallower
            (inward if depth[src] < depth[dst] else outward)[src, dst] = 1.0
            if depth[src] == depth[dst]:
                inward[src, dst] = outward[src, dst] = 1.0

    def norm(a):
        return a / a.sum(dim=0, keepdim=True).clamp(min=1.0)

    return torch.stack([torch.eye(num_nodes), norm(inward), norm(outward)])


class DecoupledGraphConv(nn.Module):
    """Spatial graph convolution of SL-GCN (Jiang et al., 2021): one learnable adjacency per
    subset and channel group, initialised from the skeleton and normalised per column."""

    def __init__(self, cin, cout, adjacency, groups=8):
        super().__init__()
        k, v, _ = adjacency.shape
        self.k, self.cout, self.groups = k, cout, groups
        self.adj = nn.Parameter(adjacency[:, None].repeat(1, groups, 1, 1).clone())   # (K, groups, V, V)
        self.weight = nn.Parameter(torch.empty(cin, cout * k))
        nn.init.normal_(self.weight, 0, math.sqrt(0.5 / (cout * k)))
        self.bias = nn.Parameter(torch.zeros(1, cout * k, 1, 1))
        self.bn0 = nn.BatchNorm2d(cout * k)
        self.bn = nn.BatchNorm2d(cout)
        nn.init.constant_(self.bn.weight, 1e-6)
        self.down = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))

    def forward(self, x):                                  # (N, C, T, V)
        a = self.adj.repeat(1, self.cout // self.groups, 1, 1)
        a = a / (a.sum(dim=2, keepdim=True) + 1e-3)
        y = self.bn0(torch.einsum("nctv,cd->ndtv", x, self.weight) + self.bias)
        n, kc, t, v = y.shape
        y = torch.einsum("nkctv,kcvw->nctw", y.view(n, self.k, kc // self.k, t, v), a)
        return torch.relu(self.bn(y) + self.down(x))


class STCAttention(nn.Module):
    """Spatial, temporal and channel attention of SL-GCN, each added as a residual reweighting."""

    def __init__(self, channels, num_nodes):
        super().__init__()
        ker = num_nodes if num_nodes % 2 else num_nodes - 1
        self.sa = nn.Conv1d(channels, 1, ker, padding=(ker - 1) // 2)
        self.ta = nn.Conv1d(channels, 1, 9, padding=4)
        self.fc1 = nn.Linear(channels, channels // 2)
        self.fc2 = nn.Linear(channels // 2, channels)
        nn.init.xavier_normal_(self.sa.weight)
        nn.init.zeros_(self.sa.bias)
        for m in (self.ta, self.fc2):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)

    def forward(self, y):                                  # (N, C, T, V)
        y = y * torch.sigmoid(self.sa(y.mean(-2))).unsqueeze(-2) + y
        y = y * torch.sigmoid(self.ta(y.mean(-1))).unsqueeze(-1) + y
        c = torch.sigmoid(self.fc2(torch.relu(self.fc1(y.mean(-1).mean(-1)))))
        return y * c[..., None, None] + y


class GCNUnit(nn.Module):
    def __init__(self, cin, cout, adjacency, stride=1, residual=True, groups=8):
        super().__init__()
        self.gcn = DecoupledGraphConv(cin, cout, adjacency, groups)
        self.att = STCAttention(cout, adjacency.shape[-1])
        self.tcn = nn.Sequential(nn.Conv2d(cout, cout, (9, 1), padding=(4, 0), stride=(stride, 1)), nn.BatchNorm2d(cout))
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=(stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.tcn(self.att(self.gcn(x)))
        return torch.relu(y if self.res is None else y + self.res(x))


class SLGCN(nn.Module):
    """Joint stream of SL-GCN (Jiang et al., 2021) on the 73-node skeleton of the keypoint features:
    ten units of decoupled graph convolution, spatial-temporal-channel attention and temporal
    convolution (64, 64, 64, 64, 128, 128, 128, 256, 256, 256 channels; stride 2 at the fifth and
    eighth unit), input batch normalisation, global average pooling and a linear classifier.
    DropGraph is replaced by dropout before the classifier."""

    WIDTHS = (64, 64, 64, 64, 128, 128, 128, 256, 256, 256)

    def __init__(self, num_classes, input_dim=TOKEN_DIM_RTMW, in_channels=5, dropout=0.2, groups=8, frames=32):
        super().__init__()
        if input_dim != TOKEN_DIM_RTMW:
            raise ValueError("SLGCN reads RTMW keypoint features")
        adjacency = spatial_adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * GRAPH_NODES)
        units, cin = [], in_channels
        for i, cout in enumerate(self.WIDTHS):
            units.append(GCNUnit(cin, cout, adjacency, stride=2 if i in (4, 7) else 1, residual=i > 0, groups=groups))
            cin = cout
        self.units = nn.Sequential(*units)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):                                  # (B, T, 233)
        g = token_graph(x)                                 # (B, C, T, V)
        n, c, t, v = g.shape
        g = self.data_bn(g.permute(0, 3, 1, 2).reshape(n, v * c, t)).view(n, v, c, t).permute(0, 2, 3, 1)
        return self.head(self.drop(self.units(g).mean(dim=(2, 3))))


class SPOTERDecoderLayer(nn.TransformerDecoderLayer):
    """SPOTER's decoder layer (Bohacek and Hruz, 2022): the standard post-norm layer with its
    self-attention removed, written as in the authors' implementation."""

    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation="relu", batch_first=True)
        del self.self_attn

    def forward(self, tgt, memory):
        tgt = self.norm1(tgt + self.dropout1(tgt))
        tgt = self.norm2(tgt + self.dropout2(self.multihead_attn(tgt, memory, memory, need_weights=False)[0]))
        return self.norm3(tgt + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(tgt))))))


class SPOTER(nn.Module):
    """SPOTER (Bohacek and Hruz, 2022): a transformer encoder over the frames and a decoder whose
    single learned class query reads them; 6 + 6 layers, 9 heads, width 108, feed-forward 2,048,
    dropout 0.1. As in the authors' code, one learned vector is added to every frame as its
    position code. The original reads 54 keypoints (108 values) per frame directly; here a linear
    layer maps the 233 values of the shared keypoint features to the width of 108."""

    def __init__(self, num_classes, input_dim=TOKEN_DIM_RTMW, dim=108, heads=9, enc_layers=6, dec_layers=6, ff=2048,
                 dropout=0.1, frames=32):
        super().__init__()
        self.embed = nn.Linear(input_dim, dim)
        self.pos = nn.Parameter(torch.rand(1, 1, dim))
        self.class_query = nn.Parameter(torch.rand(1, 1, dim))
        enc = nn.TransformerEncoderLayer(dim, heads, ff, dropout, activation="relu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        # the decoder stack of nn.Transformer, run as a plain loop (its fast path expects self-attention)
        self.decoder = nn.ModuleList(SPOTERDecoderLayer(dim, heads, ff, dropout) for _ in range(dec_layers))
        self.decoder_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):                                  # (B, T, 233)
        memory = self.encoder(self.embed(x) + self.pos)
        h = self.class_query.expand(len(x), -1, -1)
        for layer in self.decoder:
            h = layer(h, memory)
        return self.head(self.decoder_norm(h)[:, 0])


class TokenConvBiGRU(ConvBiGRUBaseline):
    """The Conv2D + BiGRU network unchanged, reading the shared keypoint features as an array of
    115 points x (x, y, found) instead of 150 raw MediaPipe landmarks x (x, y, z)."""

    def __init__(self, num_classes, input_dim=TOKEN_DIM_RTMW, frames=32):
        super().__init__(num_classes, frames=frames, landmarks=TOKEN_POINTS)

    def forward(self, x):                                  # (B, T, 233)
        return super().forward(token_points(x))


class HybridMultiCue(nn.Module):
    """Keypoint version of the hybrid design of Rajalakshmi et al. (IEEE Access 2023; ACM TALLIP
    2023), whose networks read video frames: separate spatial cues (body, each hand with its
    shape, mouth), each encoded by atrous (dilated) temporal convolutions; an attention over the
    cues in every frame; a bottleneck trained as an autoencoder with GELU activation; an
    attention-based bidirectional LSTM over time; and a linear classifier. The autoencoder's
    reconstruction error, weighted by `recon_weight`, is added to the training loss (see
    train.fit, `aux_loss`)."""

    # (start, end) slices of the 233 values that form each cue
    CUES = {"body": [(0, 22)], "left": [(22, 64), (106, 148), (230, 231)],
            "right": [(64, 106), (148, 190), (231, 232)], "mouth": [(190, 230), (232, 233)]}

    def __init__(self, num_classes, input_dim=TOKEN_DIM_RTMW, width=64, bottleneck=128, hidden=128, dropout=0.3,
                 recon_weight=0.1, frames=32):
        super().__init__()
        if input_dim != TOKEN_DIM_RTMW:
            raise ValueError("HybridMultiCue reads RTMW keypoint features")
        self.recon_weight = recon_weight
        self.proj, self.atrous = nn.ModuleDict(), nn.ModuleDict()
        for name, spans in self.CUES.items():
            d = sum(b - a for a, b in spans)
            self.proj[name] = nn.Sequential(nn.Linear(d, width), nn.GELU())
            self.atrous[name] = nn.ModuleList(
                nn.Sequential(nn.Conv1d(width, width, 3, padding=r, dilation=r), nn.BatchNorm1d(width), nn.GELU()) for r in (1, 2, 4))
        self.cue_score = nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 1))
        fused = width * len(self.CUES)
        self.encode = nn.Sequential(nn.Linear(fused, bottleneck), nn.GELU())
        self.decode = nn.Linear(bottleneck, fused)
        self.lstm = nn.LSTM(bottleneck, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.time_score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, num_classes)
        self.aux_loss = None

    def forward(self, x):                                  # (B, T, 233)
        cues = []
        for name, spans in self.CUES.items():
            h = self.proj[name](torch.cat([x[..., a:b] for a, b in spans], dim=-1)).transpose(1, 2)   # (B, W, T)
            for block in self.atrous[name]:
                h = h + block(h)
            cues.append(h.transpose(1, 2))                                                          # (B, T, W)
        c = torch.stack(cues, dim=2)                                                                # (B, T, cues, W)
        weight = torch.softmax(self.cue_score(c).squeeze(-1), dim=-1) * len(cues)                   # (B, T, cues)
        z = (c * weight[..., None]).flatten(2)                                                      # (B, T, cues * W)
        code = self.encode(z)
        self.aux_loss = self.recon_weight * torch.mean((self.decode(code) - z.detach()) ** 2) if self.training else None
        h, _ = self.lstm(code)                                                                      # (B, T, 2H)
        a = torch.softmax(self.time_score(h).squeeze(-1), dim=1)                                    # (B, T)
        return self.head(self.drop((h * a[..., None]).sum(dim=1)))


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


MODELS = {"conv_bigru": ConvBiGRUBaseline, "gonfa_gru": GonfaGRU, "pose_transformer": PoseTransformer,
          "token_conv_bigru": TokenConvBiGRU, "spoter": SPOTER, "slgcn": SLGCN, "hybrid_multicue": HybridMultiCue}


def build(name, num_classes, **kw):
    return MODELS[name](num_classes, **kw)
