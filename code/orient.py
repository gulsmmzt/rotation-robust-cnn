"""
Classical orientation normalisation ("straighten" the image before the CNN).

Two methods:
  moments  : principal-axis angle from second-order moments (PCA).
             theta = 0.5 * atan2(2*mu11, mu20 - mu02)
             Only meaningful for 2-fold symmetry (ellipse); for k>=3 shapes
             such as the square or hexagon the moment matrix is isotropic and
             the angle is pure noise.
  farthest : finds the outer-contour point farthest from the centroid and
             rotates it to point up (90°). Picks a vertex of polygons/stars and
             an end of the major axis of the ellipse.

Both rotate the image about its centroid and move the object to the centre.
"""
import numpy as np
import cv2

from data import IMG


def segment(img):
    """Otsu thresholding + largest outer contour. Returns (mask, contour)."""
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (3, 3), 0)
    _, m = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return m, None
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [c], -1, 255, -1)   # treat outline shapes as filled
    return filled, c


def estimate_angle(img, method):
    """Estimated angle of the object relative to its canonical pose (degrees, CCW)
    and its centroid."""
    mask, c = segment(img)
    M = cv2.moments(mask, binaryImage=True)
    if M["m00"] < 1:
        return 0.0, (IMG / 2, IMG / 2)
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    if method == "moments":
        # image y points down -> flip y to get a mathematical angle
        th = 0.5 * np.degrees(np.arctan2(-2 * M["mu11"], M["mu20"] - M["mu02"]))
        # the principal axis should be vertical (90°)
        ang = th - 90.0
    elif method == "farthest":
        pts = c[:, 0, :].astype(np.float32)
        vx, vy = pts[:, 0] - cx, -(pts[:, 1] - cy)       # y up
        d = np.hypot(vx, vy)
        phi = np.arctan2(vy, vx)
        # Robust to noise: mean direction of points within 20° of the farthest
        # point whose distance exceeds 95% of the maximum.
        best = np.argmax(d)
        dphi = np.angle(np.exp(1j * (phi - phi[best])))
        near = (np.abs(dphi) < np.deg2rad(20)) & (d > 0.95 * d[best])
        mean_dir = np.angle(np.exp(1j * phi[near]).mean())
        ang = np.degrees(mean_dir) - 90.0
    else:
        raise ValueError(method)
    return float(ang % 360), (cx, cy)


def normalize(img, method):
    """Rotate the image by minus the estimated angle and centre the object."""
    ang, (cx, cy) = estimate_angle(img, method)
    # cv2.getRotationMatrix2D treats positive angles as CCW; use -ang to undo
    R = cv2.getRotationMatrix2D((cx, cy), -ang, 1.0)
    R[0, 2] += IMG / 2 - cx
    R[1, 2] += IMG / 2 - cy
    bg = float(np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])))
    out = cv2.warpAffine(img, R, (IMG, IMG), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    return out, ang


def normalize_batch(X, method):
    out = np.empty_like(X)
    angs = np.empty(len(X), np.float32)
    for i in range(len(X)):
        out[i, 0], angs[i] = normalize(X[i, 0], method)
    return out, angs
