import cv2
import numpy as np


def fit_ellipse_ovality(contour):
    if contour is None or len(contour) < 5:
        return None
    ellipse = cv2.fitEllipse(contour)
    (_, _), (a, b), angle = ellipse
    major = max(float(a), float(b))
    minor = min(float(a), float(b))
    if minor <= 0:
        return None
    return {
        'center': ellipse[0],
        'major_axis_px': major,
        'minor_axis_px': minor,
        'ratio': major / minor,
        'angle_deg': float(angle),
    }


def radial_deviation(contour, center, samples=360):
    if contour is None or len(contour) < 5:
        return None
    pts = contour.reshape(-1, 2).astype(np.float32)
    c = np.asarray(center, dtype=np.float32)
    radii = np.linalg.norm(pts - c, axis=1)
    if len(radii) == 0:
        return None
    r_min, r_max = float(np.min(radii)), float(np.max(radii))
    return {
        'min_radius_px': r_min,
        'max_radius_px': r_max,
        'radial_deviation_px': r_max - r_min,
    }


def ovality_pass(ellipse_result, max_ratio):
    return ellipse_result is not None and ellipse_result['ratio'] <= max_ratio
