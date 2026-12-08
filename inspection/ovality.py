import cv2
import numpy as np
import math


# ============================================================
# PLASTIC LID
# ============================================================

OUTER_DIAMETER_MM = 85.0
INNER_DIAMETER_MM = 74.0


# ============================================================
# OUTER RADIUS SEARCH
# ============================================================
#
# IMPORTANT:
# Inner diameter is NOT searched.
#
# Current setup:
# INNER radius  ~350-390 px
# OUTER radius  ~450-510 px
#
# Therefore only this region is searched.
# ============================================================

OUTER_RADIUS_MIN = 420
OUTER_RADIUS_MAX = 530

EXPECTED_OUTER_RADIUS = 475.0


# ============================================================
# ANGULAR RESOLUTION
# ============================================================

ANGLE_SAMPLES = 360


# ============================================================
# EDGE TRACKING
# ============================================================

MAX_RADIUS_JUMP = 5

SMOOTH_WINDOW = 9

MAX_RADIUS_RANGE = 140


# ============================================================
# EXPECTED CENTER
# ============================================================

EXPECTED_CENTER_X = 524.0
EXPECTED_CENTER_Y = 519.0

CENTER_SEARCH_X = 45
CENTER_SEARCH_Y = 45


# ============================================================
# PART PRESENCE
# ============================================================

MIN_MEAN_EDGE = 18.0
MIN_MEDIAN_EDGE = 14.0

MIN_EDGE_COVERAGE = 0.48

MIN_EDGE_CONTRAST_RATIO = 1.35

MIN_VALID_POINTS = 180


# ============================================================
# CIRCULAR MEDIAN
# ============================================================

def _circular_median(values, window):

    values = np.asarray(
        values,
        dtype=np.float32
    )

    if len(values) < 3:
        return values

    if window < 3:
        return values

    if window % 2 == 0:
        window += 1

    half = window // 2

    padded = np.concatenate([
        values[-half:],
        values,
        values[:half]
    ])

    result = np.empty_like(
        values
    )

    for i in range(
        len(values)
    ):

        result[i] = np.median(
            padded[
                i:i + window
            ]
        )

    return result


# ============================================================
# GRADIENT
# ============================================================

def _gradient_image(gray):

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    return cv2.magnitude(
        gx,
        gy
    )


# ============================================================
# CENTER SCORE
# ============================================================

def _center_ring_score(
    gradient,
    cx,
    cy
):

    h, w = gradient.shape

    angles = np.linspace(
        0,
        2 * np.pi,
        72,
        endpoint=False
    )

    radii = np.arange(
        OUTER_RADIUS_MIN,
        OUTER_RADIUS_MAX + 1,
        4
    )

    values = []

    for angle in angles:

        cos_a = math.cos(
            angle
        )

        sin_a = math.sin(
            angle
        )

        xs = (
            cx +
            radii *
            cos_a
        ).astype(
            np.int32
        )

        ys = (
            cy +
            radii *
            sin_a
        ).astype(
            np.int32
        )

        valid = (
            (xs >= 2) &
            (xs < w - 2) &
            (ys >= 2) &
            (ys < h - 2)
        )

        if not np.any(valid):
            continue

        g = gradient[
            ys[valid],
            xs[valid]
        ]

        if len(g):

            values.append(
                float(
                    np.percentile(
                        g,
                        90
                    )
                )
            )

    if not values:
        return 0.0

    return float(
        np.median(values)
    )


# ============================================================
# ESTIMATE CENTER
# ============================================================

def _estimate_center(
    gray,
    gradient
):

    h, w = gray.shape

    cx0 = EXPECTED_CENTER_X
    cy0 = EXPECTED_CENTER_Y

    cx0 = max(
        0,
        min(
            w - 1,
            cx0
        )
    )

    cy0 = max(
        0,
        min(
            h - 1,
            cy0
        )
    )

    best_score = -1.0

    best_center = (
        cx0,
        cy0
    )

    for cy in np.arange(
        cy0 - CENTER_SEARCH_Y,
        cy0 + CENTER_SEARCH_Y + 1,
        10
    ):

        for cx in np.arange(
            cx0 - CENTER_SEARCH_X,
            cx0 + CENTER_SEARCH_X + 1,
            10
        ):

            if (
                cx < OUTER_RADIUS_MAX
                or
                cy < OUTER_RADIUS_MAX
                or
                cx + OUTER_RADIUS_MAX >= w
                or
                cy + OUTER_RADIUS_MAX >= h
            ):
                continue

            score = _center_ring_score(
                gradient,
                cx,
                cy
            )

            if score > best_score:

                best_score = score

                best_center = (
                    float(cx),
                    float(cy)
                )

    return best_center


# ============================================================
# TRACE OUTER BOUNDARY
# ============================================================

def _trace_outer_boundary(
    gray,
    gradient,
    cx,
    cy
):

    h, w = gray.shape

    angles = np.linspace(
        0,
        2 * np.pi,
        ANGLE_SAMPLES,
        endpoint=False
    )

    radii = np.arange(
        OUTER_RADIUS_MIN,
        OUTER_RADIUS_MAX + 1,
        1
    )

    radius_count = len(
        radii
    )

    gradient_map = np.full(
        (
            ANGLE_SAMPLES,
            radius_count
        ),
        -1e6,
        dtype=np.float32
    )

    # ========================================================
    # POLAR EDGE SEARCH
    # ========================================================

    for i, angle in enumerate(
        angles
    ):

        cos_a = math.cos(
            angle
        )

        sin_a = math.sin(
            angle
        )

        xs = (
            cx +
            radii *
            cos_a
        ).astype(
            np.int32
        )

        ys = (
            cy +
            radii *
            sin_a
        ).astype(
            np.int32
        )

        valid = (
            (xs >= 2) &
            (xs < w - 2) &
            (ys >= 2) &
            (ys < h - 2)
        )

        if np.any(valid):

            gradient_map[
                i,
                valid
            ] = gradient[
                ys[valid],
                xs[valid]
            ]

    # ========================================================
    # DYNAMIC PROGRAMMING
    # ========================================================

    dp = np.full(
        (
            ANGLE_SAMPLES,
            radius_count
        ),
        -1e12,
        dtype=np.float32
    )

    back = np.zeros(
        (
            ANGLE_SAMPLES,
            radius_count
        ),
        dtype=np.int16
    )

    dp[0] = gradient_map[0]

    max_jump = MAX_RADIUS_JUMP

    for i in range(
        1,
        ANGLE_SAMPLES
    ):

        previous = dp[
            i - 1
        ]

        for r_idx in range(
            radius_count
        ):

            current_score = (
                gradient_map[
                    i,
                    r_idx
                ]
            )

            if current_score < 0:
                continue

            low = max(
                0,
                r_idx -
                max_jump
            )

            high = min(
                radius_count,
                r_idx +
                max_jump +
                1
            )

            candidates = previous[
                low:high
            ]

            if len(candidates) == 0:
                continue

            indices = np.arange(
                low,
                high
            )

            jumps = (
                indices -
                r_idx
            ).astype(
                np.float32
            )

            penalties = (
                jumps *
                jumps *
                2.0
            )

            scores = (
                candidates -
                penalties
            )

            best = int(
                np.argmax(
                    scores
                )
            )

            best_idx = (
                low +
                best
            )

            dp[
                i,
                r_idx
            ] = (
                current_score +
                scores[best]
            )

            back[
                i,
                r_idx
            ] = best_idx

    # ========================================================
    # BACKTRACK
    # ========================================================

    last_idx = int(
        np.argmax(
            dp[-1]
        )
    )

    if dp[
        -1,
        last_idx
    ] <= -1e11:

        return None, None, None

    path = np.zeros(
        ANGLE_SAMPLES,
        dtype=np.float32
    )

    edge_strength = np.zeros(
        ANGLE_SAMPLES,
        dtype=np.float32
    )

    current = last_idx

    for i in range(
        ANGLE_SAMPLES - 1,
        -1,
        -1
    ):

        path[i] = radii[
            current
        ]

        edge_strength[i] = (
            gradient_map[
                i,
                current
            ]
        )

        if i > 0:

            current = int(
                back[
                    i,
                    current
                ]
            )

    # ========================================================
    # SMOOTH
    # ========================================================

    path = _circular_median(
        path,
        SMOOTH_WINDOW
    )

    # ========================================================
    # VALIDATE
    # ========================================================

    if not np.all(
        np.isfinite(path)
    ):
        return None, None, None

    if not np.all(
        np.isfinite(edge_strength)
    ):
        return None, None, None

    radius_range = (
        float(
            np.max(path)
        )
        -
        float(
            np.min(path)
        )
    )

    if radius_range > MAX_RADIUS_RANGE:

        return None, None, None

    # ========================================================
    # BUILD CONTOUR
    # ========================================================

    points = np.zeros(
        (
            ANGLE_SAMPLES,
            2
        ),
        dtype=np.float32
    )

    points[:, 0] = (
        cx +
        path *
        np.cos(angles)
    )

    points[:, 1] = (
        cy +
        path *
        np.sin(angles)
    )

    if not np.all(
        np.isfinite(points)
    ):
        return None, None, None

    points = np.round(
        points
    ).astype(
        np.int32
    )

    return (
        points,
        path,
        edge_strength
    )


# ============================================================
# PART PRESENCE
# ============================================================

def _validate_part_presence(
    gray,
    gradient,
    points,
    edge_strength
):

    if points is None:
        return False

    if edge_strength is None:
        return False

    if len(points) < MIN_VALID_POINTS:
        return False

    mean_edge = float(
        np.mean(
            edge_strength
        )
    )

    median_edge = float(
        np.median(
            edge_strength
        )
    )

    threshold = max(
        MIN_MEDIAN_EDGE,
        mean_edge * 0.65
    )

    edge_coverage = float(
        np.mean(
            edge_strength >=
            threshold
        )
    )

    # ========================================================
    # LOCAL BACKGROUND COMPARISON
    # ========================================================

    h, w = gray.shape

    surrounding = []

    for i in range(
        len(points)
    ):

        x = int(
            points[i, 0]
        )

        y = int(
            points[i, 1]
        )

        if (
            x < 10 or
            x >= w - 10 or
            y < 10 or
            y >= h - 10
        ):
            continue

        dx = (
            x -
            EXPECTED_CENTER_X
        )

        dy = (
            y -
            EXPECTED_CENTER_Y
        )

        length = math.sqrt(
            dx * dx +
            dy * dy
        )

        if length <= 1:
            continue

        ux = dx / length
        uy = dy / length

        for distance in (
            -15,
            15
        ):

            px = int(
                round(
                    x +
                    ux *
                    distance
                )
            )

            py = int(
                round(
                    y +
                    uy *
                    distance
                )
            )

            if (
                1 <= px < w - 1
                and
                1 <= py < h - 1
            ):

                surrounding.append(
                    gradient[
                        py,
                        px
                    ]
                )

    if not surrounding:
        return False

    background = float(
        np.median(
            np.asarray(
                surrounding,
                dtype=np.float32
            )
        )
    )

    background = max(
        background,
        1.0
    )

    contrast_ratio = (
        median_edge /
        background
    )

    # ========================================================
    # FINAL PRESENCE TEST
    # ========================================================

    if mean_edge < MIN_MEAN_EDGE:
        return False

    if median_edge < MIN_MEDIAN_EDGE:
        return False

    if edge_coverage < MIN_EDGE_COVERAGE:
        return False

    if contrast_ratio < MIN_EDGE_CONTRAST_RATIO:
        return False

    return True


# ============================================================
# MAIN INSPECTION
# ============================================================

def inspect_ovality(
    frame,
    roi=None
):

    if frame is None:
        return None

    if frame.size == 0:
        return None

    # ========================================================
    # ROI
    # ========================================================

    if roi is not None:

        x1, y1, x2, y2 = roi

        x1 = max(
            0,
            int(x1)
        )

        y1 = max(
            0,
            int(y1)
        )

        x2 = min(
            frame.shape[1],
            int(x2)
        )

        y2 = min(
            frame.shape[0],
            int(y2)
        )

        if x2 <= x1 or y2 <= y1:
            return None

        image = frame[
            y1:y2,
            x1:x2
        ]

        offset_x = x1
        offset_y = y1

    else:

        image = frame

        offset_x = 0
        offset_y = 0

    # ========================================================
    # GRAYSCALE
    # ========================================================

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # ========================================================
    # GRADIENT
    # ========================================================

    gradient = _gradient_image(
        gray
    )

    # ========================================================
    # CENTER
    # ========================================================

    cx, cy = _estimate_center(
        gray,
        gradient
    )

    # ========================================================
    # OUTER PROFILE
    # ========================================================

    points, radii, edge_strength = (
        _trace_outer_boundary(
            gray,
            gradient,
            cx,
            cy
        )
    )

    if points is None:
        return None

    if radii is None:
        return None

    # ========================================================
    # PART PRESENCE
    # ========================================================

    if not _validate_part_presence(
        gray,
        gradient,
        points,
        edge_strength
    ):

        return None

    # ========================================================
    # FIT ELLIPSE
    # ========================================================

    try:

        ellipse = cv2.fitEllipse(
            points.reshape(
                (-1, 1, 2)
            )
        )

    except cv2.error:

        return None

    if ellipse is None:
        return None

    center, axes, angle = ellipse

    axis1 = float(
        axes[0]
    )

    axis2 = float(
        axes[1]
    )

    major_axis = max(
        axis1,
        axis2
    )

    minor_axis = min(
        axis1,
        axis2
    )

    if minor_axis <= 0:
        return None

    ratio = (
        major_axis /
        minor_axis
    )

    ovality_percent = (
        ratio -
        1.0
    ) * 100.0

    # ========================================================
    # CIRCULARITY
    # ========================================================

    a = major_axis / 2.0
    b = minor_axis / 2.0

    area = (
        math.pi *
        a *
        b
    )

    h = (
        (a - b) ** 2 /
        (a + b) ** 2
    )

    perimeter = (
        math.pi *
        (a + b) *
        (
            1.0 +
            (
                3.0 * h /
                (
                    10.0 +
                    math.sqrt(
                        4.0 -
                        3.0 * h
                    )
                )
            )
        )
    )

    if perimeter <= 0:
        return None

    circularity = (
        4.0 *
        math.pi *
        area /
        (
            perimeter *
            perimeter
        )
    )

    # ========================================================
    # FULL FRAME COORDINATES
    # ========================================================

    center_full = (
        float(
            center[0]
        ) +
        offset_x,

        float(
            center[1]
        ) +
        offset_y
    )

    points_full = points.copy()

    points_full[:, 0] += (
        offset_x
    )

    points_full[:, 1] += (
        offset_y
    )

    # ========================================================
    # RETURN
    # ========================================================

    return {

        "center": center_full,

        "center_roi": (
            float(cx),
            float(cy)
        ),

        "axes": (
            major_axis,
            minor_axis
        ),

        "angle": float(
            angle
        ),

        "ratio": float(
            ratio
        ),

        "ovality_percent": float(
            ovality_percent
        ),

        "circularity": float(
            circularity
        ),

        "contour": points_full,

        # ====================================================
        # MOST IMPORTANT:
        # 360-point outer radius profile
        # ====================================================

        "radii": radii.copy(),

        "angles": np.linspace(
            0,
            360,
            ANGLE_SAMPLES,
            endpoint=False
        ),

        "edge_strength": (
            edge_strength.copy()
        ),

        "mean_edge": float(
            np.mean(
                edge_strength
            )
        ),

        "median_edge": float(
            np.median(
                edge_strength
            )
        ),

        "edge_coverage": float(
            np.mean(
                edge_strength >=
                max(
                    MIN_MEDIAN_EDGE,
                    np.mean(
                        edge_strength
                    ) * 0.65
                )
            )
        )
    }


# ============================================================
# DRAW
# ============================================================

def draw_ovality_overlay(
    frame,
    result,
    color=(0, 255, 255),
    thickness=3
):

    if frame is None:
        return frame

    if result is None:
        return frame

    try:

        center = result[
            "center"
        ]

        axes = result[
            "axes"
        ]

        angle = result[
            "angle"
        ]

        cx = int(
            round(
                center[0]
            )
        )

        cy = int(
            round(
                center[1]
            )
        )

        major_axis = float(
            axes[0]
        )

        minor_axis = float(
            axes[1]
        )

        if (
            major_axis <= 0
            or
            minor_axis <= 0
        ):
            return frame

        cv2.ellipse(
            frame,
            (
                (cx, cy),
                (
                    major_axis,
                    minor_axis
                ),
                angle
            ),
            color,
            thickness,
            cv2.LINE_AA
        )

    except Exception:

        pass

    return frame