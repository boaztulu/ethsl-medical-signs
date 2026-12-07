"""One keypoint representation for every pose estimator.

Each estimator's output is first converted to the same parts (11 upper-body points, 21
points per hand, a set of mouth points, and whether each part was found), in isotropic
image units. `tokens` then builds the per-frame features from those parts, so two
estimators can be compared with the same model and the same feature design.

What is deliberately NOT in the features: per-point visibility of the head, shoulders and
hips, and the hips themselves. They depend on how the camera was framed, so where framing
varies with the recording session they identify the session, not the sign.
"""
import numpy as np

from .sampling import frame_positions, take

# MediaPipe x is a fraction of frame width and y of frame height, so x is rescaled by the
# aspect ratio. Feature files written before the frame size was stored are 1920x1080 clips.
DEFAULT_SIZE = (1920, 1080)
# Face-mesh lip points (outer and inner contour).
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
# Upper-body points in a shared order: nose, eyes, ears, shoulders, elbows, wrists (left
# before right). COCO-WholeBody uses exactly this order for its first 11 points.
MEDIAPIPE_BODY = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16]
RTMW_BODY = list(range(11))
RTMW_LEFT_HAND, RTMW_RIGHT_HAND = slice(91, 112), slice(112, 133)
RTMW_MOUTH = slice(71, 91)           # the 20 mouth points of the 68-point face
SHOULDERS = [5, 6]                   # positions within the 11 body points
# Left-right mirror: where each point goes when the image is flipped. Body points swap in
# pairs; mouth contours are traversed in the opposite direction (the lip mapping was
# derived from the data and is its own inverse).
BODY_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9]
MOUTH_MIRROR = {
    40: list(range(10, -1, -1)) + list(range(19, 10, -1)) + list(range(30, 19, -1)) + list(range(39, 30, -1)),  # MediaPipe lips
    20: list(range(6, -1, -1)) + list(range(11, 6, -1)) + list(range(16, 11, -1)) + list(range(19, 16, -1)),    # 68-point face, mouth
}
# RTMW always outputs every keypoint; its score is the height of the SimCC peak (roughly 0
# to 9), not a probability. A hand counts as found when its mean score reaches this value.
# Where MediaPipe finds a hand the RTMW score is rarely below 4.7; where the hand is out of
# frame it is mostly below 3.
RTMW_PART_FOUND = 3.5


def parts_from_mediapipe(lm):
    width, height = lm.get("size", DEFAULT_SIZE)
    scale = np.array([width / height, 1.0], np.float32)
    present = lm["present"]
    return {
        "body": lm["pose"][:, MEDIAPIPE_BODY, :2] * scale, "body_found": present[:, 0],
        "lh": lm["lh"][..., :2] * scale, "lh_found": present[:, 2],
        "rh": lm["rh"][..., :2] * scale, "rh_found": present[:, 3],
        "mouth": lm["face"][:, LIPS, :2] * scale, "mouth_found": present[:, 1],
    }


def parts_from_rtmw(lm):
    k = (lm["kpts"] / float(lm["size"][1])).astype(np.float32)   # square pixels: both axes over the height
    s = lm["scores"]
    return {
        "body": k[:, RTMW_BODY], "body_found": s[:, [5, 6]].min(axis=1) >= RTMW_PART_FOUND,
        "lh": k[:, RTMW_LEFT_HAND], "lh_found": s[:, RTMW_LEFT_HAND].mean(axis=1) >= RTMW_PART_FOUND,
        "rh": k[:, RTMW_RIGHT_HAND], "rh_found": s[:, RTMW_RIGHT_HAND].mean(axis=1) >= RTMW_PART_FOUND,
        "mouth": k[:, RTMW_MOUTH], "mouth_found": s[:, RTMW_MOUTH].mean(axis=1) >= RTMW_PART_FOUND,
    }


def mirrored(parts):
    """The same signing as seen in a mirror: a right-handed production becomes a left-handed one."""
    flip = np.array([-1.0, 1.0], np.float32)
    return {
        "body": parts["body"][:, BODY_MIRROR] * flip, "body_found": parts["body_found"],
        "lh": parts["rh"] * flip, "lh_found": parts["rh_found"],
        "rh": parts["lh"] * flip, "rh_found": parts["lh_found"],
        "mouth": parts["mouth"][:, MOUTH_MIRROR[parts["mouth"].shape[1]]] * flip, "mouth_found": parts["mouth_found"],
    }


def _hand_local(hand, found):
    """Hand points relative to the wrist, scaled by the hand's own extent: handshape only."""
    rel = hand - hand[:, :1]
    size = np.linalg.norm(rel, axis=-1).max(axis=1)[:, None, None]
    return np.where(found[:, None, None], rel / np.maximum(size, 1e-4), 0)


HEAD_AND_SHOULDERS = [0, 1, 2, 3, 4, 5, 6]   # body points that take no part in signing


def tokens(parts, rng=None, t=32, flip=0.0, mirror=False, keep=("arms", "hands", "mouth"), head_motion_only=False,
           hand_shape=True):
    """(t, D) per-frame features. `rng` switches on the training phase jitter and augmentation.

    `keep` lists the signing parts left in the features; the head and shoulders are always
    there. With keep=() the model sees no arm, hand or mouth at all: what it still predicts
    from head and shoulder positions is recording set-up and posture, not signing, which
    makes it a probe for shortcuts (and the other subsets are ablations).
    `hand_shape=False` zeroes the second, wrist-relative copy of each hand (an ablation of
    the hand-shape description; the hand positions in the body frame stay).
    `head_motion_only` replaces the head and shoulder positions by their displacement from
    the clip's median position: head movement (nods, tilts) is kept, while the static
    geometry of head over shoulders, which changes with camera height and tilt and so with
    the recording session, is removed.

    `flip` is the probability of mirroring a training clip, so the model sees left- and
    right-handed versions of every sign. `mirror` mirrors unconditionally: scoring a model
    on mirrored test clips shows how it would do on a signer who uses the other hand.

    Positions are expressed in a body frame: origin at the mid-shoulder point and unit =
    shoulder width, both medians over the frames in which the body was found, so camera
    distance and placement drop out while the movement of the hands stays.
    """
    if mirror or (rng is not None and rng.random() < flip):
        parts = mirrored(parts)
    pos = frame_positions(len(parts["body"]), t, rng)
    p = {}
    for name in ("body", "lh", "rh", "mouth"):
        found = parts[f"{name}_found"]
        p[name], p[f"{name}_found"] = take(parts[name], pos, found), take(found, pos)

    sh = p["body"][:, SHOULDERS]
    ref = sh[p["body_found"]] if p["body_found"].any() else sh
    origin = np.median(ref.mean(axis=1), axis=0)
    width = max(float(np.median(np.linalg.norm(ref[:, 0] - ref[:, 1], axis=-1))), 1e-4)

    rot, shift = np.eye(2, dtype=np.float32), np.zeros(2, np.float32)
    if rng is not None:  # one in-plane rotation, scale and shift for the whole clip
        ang, s = np.deg2rad(rng.uniform(-10, 10)), rng.uniform(0.9, 1.1)
        rot = (s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])).astype(np.float32)
        shift = rng.uniform(-0.1, 0.1, size=2).astype(np.float32)

    def frame(a):
        return (((a - origin) / width) @ rot.T + shift).astype(np.float32)

    def shown(a, found):
        """Zero the parts that were not found, so absence looks the same everywhere."""
        return np.where(found[:, None, None], a, 0)

    body, lh, rh, mouth = frame(p["body"]), frame(p["lh"]), frame(p["rh"]), frame(p["mouth"])
    if rng is not None:
        body = body + rng.normal(0, 0.01, body.shape).astype(np.float32)
    if head_motion_only:
        body[:, HEAD_AND_SHOULDERS] -= np.median(body[:, HEAD_AND_SHOULDERS], axis=0, keepdims=True)
    if "arms" not in keep:
        body[:, [i for i in range(body.shape[1]) if i not in HEAD_AND_SHOULDERS]] = 0
    if "hands" not in keep:
        p["lh_found"], p["rh_found"] = np.zeros_like(p["lh_found"]), np.zeros_like(p["rh_found"])
    if "mouth" not in keep:
        p["mouth_found"] = np.zeros_like(p["mouth_found"])
    shape_l, shape_r = _hand_local(lh, p["lh_found"]), _hand_local(rh, p["rh_found"])
    if not hand_shape:
        shape_l, shape_r = np.zeros_like(shape_l), np.zeros_like(shape_r)
    feats = [shown(body, p["body_found"]).reshape(t, -1),
             shown(lh, p["lh_found"]).reshape(t, -1), shown(rh, p["rh_found"]).reshape(t, -1),
             shape_l.reshape(t, -1), shape_r.reshape(t, -1),
             shown(mouth, p["mouth_found"]).reshape(t, -1),
             np.stack([p["lh_found"], p["rh_found"], p["mouth_found"]], axis=1)]
    return np.concatenate(feats, axis=1).astype(np.float32)


CROP_FEATURE_DIM = 384   # DINOv2 ViT-S/14 class token


def crop_tokens(lm, rng=None, t=32, flip=0.0, mirror=False, keep=("hands", "face")):
    """(t, 3 * 384 + 3) features of the appearance stream: frozen image-encoder features of
    the left-hand, right-hand and face crops of each sampled frame, plus whether each part
    was found by the pose estimator (features of parts that were not found are zeroed).

    Expects the clip's RTMW keypoints (for the found flags) and its crop features
    (scripts/extract_crops_dino.py) merged in `lm`. Mirroring uses the features of the
    flipped crops and swaps the hands, exactly as the keypoint stream does.
    `keep` drops the hand crops or the face crop (ablations; the face crop also shows
    clothing and backdrop around the head, so a face-only model doubles as a shortcut probe).
    """
    parts = parts_from_rtmw(lm)
    found = [parts["lh_found"], parts["rh_found"], parts["mouth_found"]]
    feats = lm["feats"]
    if mirror or (rng is not None and rng.random() < flip):
        feats = lm["feats_flip"][:, [1, 0, 2]]
        found = [found[1], found[0], found[2]]
    pos = frame_positions(len(feats), t, rng)
    x = take(feats.astype(np.float32), pos)
    flags = np.stack([take(f, pos) for f in found], axis=1)
    if "hands" not in keep:
        flags[:, :2] = False
    if "face" not in keep:
        flags[:, 2] = False
    x = np.where(flags[..., None], x, 0)
    return np.concatenate([x.reshape(t, -1), flags], axis=1).astype(np.float32)


CROP_TOKEN_DIM = 3 * CROP_FEATURE_DIM + 3


def token_dim(mouth_points):
    return 2 * len(RTMW_BODY) + 4 * 42 + 2 * mouth_points + 3


PARTS = {"mediapipe_holistic": parts_from_mediapipe, "rtmw": parts_from_rtmw}
TOKEN_DIM = {"mediapipe_holistic": token_dim(len(LIPS)), "rtmw": token_dim(20)}


def kp_tokens(source):
    """Feature builder for one estimator: (landmark arrays, rng, t) -> (t, D)."""
    to_parts = PARTS[source]
    return lambda lm, rng=None, **args: tokens(to_parts(lm), rng, **args)
