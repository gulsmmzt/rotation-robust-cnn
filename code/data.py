"""
Synthetic shape dataset whose class labels do not change under rotation.

Each "object" is sampled once with random parameters (size, position,
filled/outline, contrast, ...). The train / validation / test split is done at
the OBJECT level, and rotation (augmentation) is applied only AFTER this split,
so rotated copies of the same object never leak across splits.

Angle 0° = canonical (upright) pose: polygons and the star have a vertex pointing
up, the ellipse's major axis is vertical, the cross's arms are axis-aligned.
"""
import numpy as np
import cv2

IMG = 32          # network input size
SS = 4            # draw 4x larger and downsample for anti-aliasing

CLASSES = ["circle", "square", "triangle", "pentagon",
           "hexagon", "star", "cross", "ellipse"]
# Rotational symmetry order k: the shape maps onto itself after 360/k degrees.
# 0 for the circle = identical at every angle (angle undefined).
SYM = {"circle": 0, "square": 4, "triangle": 3, "pentagon": 5,
       "hexagon": 6, "star": 5, "cross": 4, "ellipse": 2}


def sample_object(cls, rng):
    """Sample the (rotation-independent) parameters of one object."""
    return dict(
        cls=cls,
        r=rng.uniform(9.0, 12.5),                  # radius in pixels (at 32x32)
        dx=rng.uniform(-2, 2), dy=rng.uniform(-2, 2),
        filled=bool(rng.random() < 0.6),
        thick=rng.uniform(1.4, 2.4),
        fg=rng.uniform(0.65, 1.0), bg=rng.uniform(0.0, 0.3),
        star_in=rng.uniform(0.38, 0.5),             # star inner-radius ratio
        ell=rng.uniform(0.45, 0.65),                # ellipse minor/major axis ratio
        arm=rng.uniform(0.28, 0.4),                 # cross arm-width ratio
        noise=rng.uniform(0.02, 0.08),
        blur=rng.uniform(0.0, 0.8),
    )


def _polygon(n, r, start=90.0):
    a = np.deg2rad(start + 360.0 * np.arange(n) / n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def shape_points(p):
    """Vertices of the object in its 0° pose (centred at the origin, y up)."""
    c, r = p["cls"], p["r"]
    if c == "circle":
        return _polygon(96, r)
    if c == "ellipse":
        a = np.deg2rad(np.linspace(0, 360, 96, endpoint=False))
        return np.stack([r * p["ell"] * np.cos(a), r * np.sin(a)], 1)
    if c in ("square", "triangle", "pentagon", "hexagon"):
        n = {"square": 4, "triangle": 3, "pentagon": 5, "hexagon": 6}[c]
        return _polygon(n, r)
    if c == "star":
        outer = _polygon(5, r)
        inner = _polygon(5, r * p["star_in"], start=90 + 36)
        pts = np.empty((10, 2))
        pts[0::2], pts[1::2] = outer, inner
        return pts
    if c == "cross":
        w = r * p["arm"]
        return np.array([[w, r], [w, w], [r, w], [r, -w], [w, -w], [w, -r],
                         [-w, -r], [-w, -w], [-r, -w], [-r, w], [-w, w], [-w, r]])
    raise ValueError(c)


def render(p, angle_deg, rng):
    """Draw the object rotated by the given angle (counter-clockwise); returns float32 in [0,1].

    The rotation is applied to the geometry itself, so there is no image
    interpolation artefact and the ground-truth angle is known exactly.
    """
    pts = shape_points(p)
    t = np.deg2rad(angle_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    pts = pts @ R.T
    cx, cy = IMG / 2 + p["dx"], IMG / 2 + p["dy"]
    # image coordinates: y points down
    xy = np.stack([cx + pts[:, 0], cy - pts[:, 1]], 1) * SS
    big = np.zeros((IMG * SS, IMG * SS), np.uint8)
    poly = np.round(xy * 16).astype(np.int32)       # 4-bit sub-pixel precision
    if p["filled"]:
        cv2.fillPoly(big, [poly], 255, cv2.LINE_AA, shift=4)
    else:
        cv2.polylines(big, [poly], True, 255, int(round(p["thick"] * SS)),
                      cv2.LINE_AA, shift=4)
    img = cv2.resize(big, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    img = p["bg"] + (p["fg"] - p["bg"]) * img
    if p["blur"] > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), p["blur"])
    img = img + rng.normal(0, p["noise"], img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def make_objects(n_per_class, seed):
    rng = np.random.default_rng(seed)
    objs = []
    for ci, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            objs.append(sample_object(c, rng))
    return objs


def build_split(objs, angle_fn, copies, seed):
    """Render `copies` samples of every object at angles drawn by angle_fn(rng)."""
    rng = np.random.default_rng(seed)
    X, y, a = [], [], []
    for o in objs:
        for _ in range(copies):
            ang = float(angle_fn(rng))
            X.append(render(o, ang, rng))
            y.append(CLASSES.index(o["cls"]))
            a.append(ang % 360)
    return np.stack(X)[:, None], np.array(y), np.array(a, np.float32)


def build_test_grid(objs, angles, seed):
    """Render every test object once at every angle (for accuracy-vs-angle)."""
    rng = np.random.default_rng(seed)
    X, y, a = [], [], []
    for ang in angles:
        for o in objs:
            X.append(render(o, ang, rng))
            y.append(CLASSES.index(o["cls"]))
            a.append(ang)
    return np.stack(X)[:, None], np.array(y), np.array(a, np.float32)
