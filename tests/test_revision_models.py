"""Checks on the models and procedures added for the comparison on identical inputs."""
import numpy as np
import torch

from ethsl import keypoints, models, train

D = keypoints.TOKEN_DIM["rtmw"]


def rtmw_landmarks(n=60, seed=0, hands=True):
    rng = np.random.default_rng(seed)
    kpts = rng.random((n, 133, 2), dtype=np.float32) * 1000
    scores = np.full((n, 133), 8.0, np.float32)
    if not hands:
        scores[:, 91:133] = 1.0
    return {"kpts": kpts, "scores": scores, "size": np.array([1920, 1080])}


def test_token_views_keep_every_value():
    assert D == models.TOKEN_DIM_RTMW == 233
    x = torch.from_numpy(keypoints.kp_tokens("rtmw")(rtmw_landmarks(), None, t=32))[None]
    pts = models.token_points(x)
    assert pts.shape == (1, 32, 115, 3)
    assert torch.equal(pts[..., :2].reshape(1, 32, -1), x[..., :230])
    g = models.token_graph(x)
    assert g.shape == (1, 5, 32, 73)
    # positions of body, hands and mouth, and the hand shapes, are all in the graph
    assert torch.equal(g[0, :2, :, :11].permute(1, 2, 0).reshape(32, -1), x[0, :, :22])
    assert torch.equal(g[0, :2, :, 11:32].permute(1, 2, 0).reshape(32, -1), x[0, :, 22:64])
    assert torch.equal(g[0, 2:4, :, 11:32].permute(1, 2, 0).reshape(32, -1), x[0, :, 106:148])
    assert torch.equal(g[0, :2, :, 53:].permute(1, 2, 0).reshape(32, -1), x[0, :, 190:230])
    assert torch.all(g[0, 2:4, :, :11] == 0) and torch.all(g[0, 2:4, :, 53:] == 0)


def test_found_flags_reach_the_graph():
    x = torch.from_numpy(keypoints.kp_tokens("rtmw")(rtmw_landmarks(hands=False), None, t=32))[None]
    g = models.token_graph(x)
    assert torch.all(g[0, 4, :, 11:53] == 0)          # hands not found
    assert torch.all(g[0, 4, :, :11] == 1)            # body always shown
    assert torch.all(g[0, :4, :, 11:53] == 0)         # and their values zeroed


def test_spatial_adjacency_is_connected_and_normalised():
    a = models.spatial_adjacency()
    assert a.shape == (3, 73, 73)
    assert torch.equal(a[0], torch.eye(73))
    for k in (1, 2):
        col = a[k].sum(dim=0)
        assert torch.all(((col - 1).abs() < 1e-6) | (col == 0))
    # every edge is used in at least one direction
    for i, j in models.skeleton_edges():
        assert a[1, i, j] + a[2, i, j] > 0 and a[1, j, i] + a[2, j, i] > 0


def test_new_models_run_and_train_one_step():
    x = torch.randn(4, 32, D)
    y = torch.tensor([0, 1, 2, 3])
    for name, kw in [("spoter", {}), ("slgcn", {}), ("token_conv_bigru", {}), ("gonfa_gru", {"input_dim": D}),
                     ("hybrid_multicue", {}), ("pose_transformer", {"input_dim": D})]:
        m = models.build(name, 13, **kw)
        m.train()
        out = m(x)
        assert out.shape == (4, 13), name
        loss = torch.nn.functional.cross_entropy(out, y)
        if getattr(m, "aux_loss", None) is not None:
            loss = loss + m.aux_loss
        loss.backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad), name
        m.eval()
        with torch.no_grad():
            assert m(x).shape == (4, 13)
        if name == "hybrid_multicue":
            assert m.aux_loss is None                  # no auxiliary loss outside training


def test_spoter_has_its_published_size_and_no_decoder_self_attention():
    m = models.SPOTER(100)
    assert len(m.decoder) == 6 and all(not hasattr(layer, "self_attn") for layer in m.decoder)
    n = sum(p.numel() for p in m.parameters())
    assert 5.5e6 < n < 6.5e6


def test_hand_shape_ablation_zeroes_only_the_shape_features():
    lm = rtmw_landmarks()
    full = keypoints.kp_tokens("rtmw")(lm, None, t=32)
    cut = keypoints.kp_tokens("rtmw")(lm, None, t=32, hand_shape=False)
    assert np.all(cut[:, 106:190] == 0) and np.any(full[:, 106:190] != 0)
    keep = np.r_[0:106, 190:233]
    assert np.array_equal(full[:, keep], cut[:, keep])


def test_learning_rate_and_epochs_come_from_the_best_smoothed_curve():
    flat = np.tile(np.linspace(0.5, 0.8, 20), (4, 1))
    better = flat + 0.05
    pick, epochs = train.select_lr_and_epochs([flat, better, flat])
    assert pick == 1 and epochs == train.select_epochs(better)
    pick, _ = train.select_lr_and_epochs([better, better])
    assert pick == 0                                    # ties go to the earlier rate of the grid
    assert train.select_lr_and_epochs([flat])[1] == train.select_epochs(flat)
