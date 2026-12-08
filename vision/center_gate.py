def is_centered(center, target, tolerance_x, tolerance_y):
    if center is None:
        return False
    cx, cy = center
    tx, ty = target
    return abs(cx-tx) <= tolerance_x and abs(cy-ty) <= tolerance_y
