import copy
import math
import os
from collections import deque
import cv2
import numpy as np


PCU_WEIGHTS = {
    2: 1.0,  # Car
    5: 2.5,  # Bus
    7: 2.0,  # Truck
}

LANE_PALETTE = [
    (255, 200, 0),
    (0, 225, 130),
    (255, 120, 210),
    (0, 185, 255),
    (170, 255, 90),
    (255, 145, 70),
    (210, 150, 255),
    (80, 235, 235),
]


def _kmeans_1d(values, k, iters=30):
    """Phân cụm 1D K-Means thuần NumPy chia đều khoảng giá trị để tâm các làn phân bố đều, không co cụm."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return np.linspace(0.5 / k, 1.0 - 0.5 / k, k)

    lo = float(np.percentile(arr, 3))
    hi = float(np.percentile(arr, 97))
    if hi - lo < 1e-4:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-4:
        return np.linspace(0.5 / k, 1.0 - 0.5 / k, k)

    centers = np.linspace(lo + 0.5 * (hi - lo) / k, hi - 0.5 * (hi - lo) / k, k)

    for _ in range(iters):
        dists = np.abs(arr[:, None] - centers[None, :])
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for i in range(k):
            pts = arr[labels == i]
            if len(pts) > 0:
                new_centers[i] = float(np.mean(pts))
        if np.allclose(new_centers, centers, atol=1e-4):
            break
        centers = new_centers
    return np.sort(centers)


def _build_road_mask(frame_shape, points, y_top, y_bot):
    """Tạo mặt nạ vùng mặt đường từ bao lồi mở rộng của quỹ đạo xe để lọc bỏ lan can/vỉa hè."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if points is None or len(points) < 12:
        mask[y_top:y_bot, :] = 255
        return mask

    pts = np.asarray(points, dtype=np.float32)
    # Mở rộng sang hai bên theo bề rộng xe
    med_w = float(np.median(pts[:, 2])) if pts.shape[1] >= 3 else 48.0
    pad_x = max(32.0, med_w * 0.95)
    expanded = []
    for row in pts:
        x, y = float(row[0]), float(row[1])
        expanded.append([max(0.0, x - pad_x), y])
        expanded.append([min(w - 1.0, x + pad_x), y])

    hull = cv2.convexHull(np.asarray(expanded, dtype=np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask[:y_top, :] = 0
    mask[y_bot:, :] = 0
    return mask


def build_paint_mask(bg_frame, y_top, y_bot, road_mask=None):
    """Tách mặt nạ vạch sơn đường (cả vạch trắng lẫn vạch vàng) trên nền sạch."""
    if bg_frame is None:
        return None
    h, w = bg_frame.shape[:2]
    y_top = max(0, min(h - 2, int(y_top)))
    y_bot = max(y_top + 2, min(h, int(y_bot)))
    roi = bg_frame[y_top:y_bot, :]
    if roi.size == 0:
        return None

    hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
    h_ch, l_ch, s_ch = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]

    # Top-Hat ngang hẹp để bắt vạch kẻ mảnh bất kể bóng râm
    kw = max(9, min(25, int(round(w * 0.022)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kw))
    tophat = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, kernel)

    # Vạch trắng: sáng cao, bão hòa thấp hoặc nổi bật trên Top-Hat
    white_mask = ((l_ch > 150) & (s_ch < 90) & (tophat > 12)) | (tophat > 26)
    # Vạch vàng phân làn: Hue ~ [12..38] trong OpenCV HLS, đủ độ sáng và độ bão hòa
    yellow_mask = (h_ch >= 11) & (h_ch <= 38) & (s_ch >= 65) & (l_ch >= 85) & (tophat > 8)

    combined = ((white_mask | yellow_mask).astype(np.uint8)) * 255
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y_top:y_bot, :] = combined
    if road_mask is not None:
        full_mask = cv2.bitwise_and(full_mask, road_mask)
    full_mask = cv2.GaussianBlur(full_mask, (5, 5), 0)
    return full_mask


def _extract_paint_segments(bg_frame, y_top, y_bot, road_mask=None):
    """Trích xuất các đoạn thẳng ứng viên của vạch kẻ đường từ ảnh nền sạch."""
    paint_mask = build_paint_mask(bg_frame, y_top, y_bot, road_mask=road_mask)
    if paint_mask is None:
        return [], None

    roi_mask = paint_mask[y_top:y_bot, :]
    edges = cv2.Canny(roi_mask, 45, 145)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=max(22, int((y_bot - y_top) * 0.09)),
        maxLineGap=45,
    )
    if lines is None:
        return [], paint_mask

    h, w = bg_frame.shape[:2]
    segments = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        y1 += y_top
        y2 += y_top
        dy = float(y2 - y1)
        dx = float(x2 - x1)
        if abs(dy) < 14.0:
            continue
        # Loại bỏ các đường quá ngang (vạch dừng, gờ giảm tốc, bóng ngang)
        if abs(dx) > abs(dy) * 2.1:
            continue

        length = math.hypot(dx, dy)
        slope = dx / dy
        x_t = x1 + slope * (y_top - y1)
        x_b = x1 + slope * (y_bot - y1)
        if -w * 0.65 <= x_t <= w * 1.65 and -w * 0.85 <= x_b <= w * 1.85:
            segments.append((float(x1), float(y1), float(x2), float(y2), x_t, x_b, length))

    return segments, paint_mask


def estimate_vanishing_point(points, vectors, paint_segments, frame_shape, y_top):
    """
    Ước lượng điểm tụ phối cảnh (x_vp, y_vp) bằng RANSAC trên giao điểm của
    các vector quỹ đạo xe thẳng và các đoạn vạch kẻ đường.
    """
    h, w = frame_shape[:2]
    rays = []  # (x0, y0, dx, dy, weight)

    if points is not None and vectors is not None:
        for pt, vec in zip(points, vectors):
            if vec is None:
                continue
            vx, vy = float(vec[0]), float(vec[1])
            mag = math.hypot(vx, vy)
            if mag < 7.0 or abs(vy) < 3.5:
                continue
            if abs(vx) > abs(vy) * 2.2:
                continue
            rays.append((float(pt[0]), float(pt[1]), vx / mag, vy / mag, min(3.0, mag / 12.0)))

    for x1, y1, x2, y2, _, _, length in paint_segments:
        dx, dy = x2 - x1, y2 - y1
        mag = math.hypot(dx, dy)
        if mag < 16.0:
            continue
        rays.append((x1, y1, dx / mag, dy / mag, min(3.5, length / 35.0)))

    if len(rays) < 6:
        return float(w) * 0.5, float(min(y_top - 120.0, -0.15 * h))

    # Nếu quá nhiều tia thì lấy các tia có trọng số cao nhất để giao điểm nhanh & sạch
    rays.sort(key=lambda r: r[4], reverse=True)
    rays = rays[:140]

    rng = np.random.default_rng(42)
    candidates = []
    n_rays = len(rays)
    max_pairs = min(450, n_rays * (n_rays - 1) // 2)

    for _ in range(max_pairs):
        i, j = rng.choice(n_rays, size=2, replace=False)
        x1, y1, dx1, dy1, w1 = rays[i]
        x2, y2, dx2, dy2, w2 = rays[j]
        det = dx1 * dy2 - dy1 * dx2
        if abs(det) < 0.045:  # Gần song song
            continue
        t = ((x2 - x1) * dy2 - (y2 - y1) * dx2) / det
        ix = x1 + t * dx1
        iy = y1 + t * dy1
        # Điểm tụ của camera giao thông góc cao phải nằm phía trên vùng xe chạy
        if -2.5 * h <= iy <= y_top - 18.0 and -1.2 * w <= ix <= 2.2 * w:
            candidates.append((ix, iy, w1 * w2))

    if not candidates:
        return float(w) * 0.5, float(min(y_top - 120.0, -0.15 * h))

    rays_np = np.asarray(rays, dtype=np.float64)
    rx, ry = rays_np[:, 0], rays_np[:, 1]
    rdx, rdy = rays_np[:, 2], rays_np[:, 3]
    rw = rays_np[:, 4]

    best_score = -1.0
    best_vp = (float(w) * 0.5, float(y_top - 120.0))

    # Đánh giá từng ứng viên bằng khoảng cách vuông góc từ điểm tụ tới mọi tia
    step = max(1, len(candidates) // 160)
    for cx, cy, _ in candidates[::step]:
        # Khoảng cách từ (cx, cy) đến đường thẳng đi qua (rx, ry) có vector đơn vị (rdx, rdy)
        perp = np.abs((cx - rx) * rdy - (cy - ry) * rdx)
        inlier_score = float(np.sum(rw * np.maximum(0.0, 1.0 - perp / 28.0)))
        if inlier_score > best_score:
            best_score = inlier_score
            best_vp = (cx, cy)

    # Tinh chỉnh lại bằng trung bình có trọng số của các inliers quanh best_vp
    cx, cy = best_vp
    cand_np = np.asarray(candidates, dtype=np.float64)
    d2 = (cand_np[:, 0] - cx) ** 2 + (cand_np[:, 1] - cy) ** 2
    near = d2 <= (55.0 ** 2)
    if np.any(near):
        ws = cand_np[near, 2]
        w_sum = float(np.sum(ws)) or 1.0
        cx = float(np.sum(cand_np[near, 0] * ws) / w_sum)
        cy = float(np.sum(cand_np[near, 1] * ws) / w_sum)

    return cx, cy


def _project_to_yref(x, y, x_vp, y_vp, y_ref):
    """Chiếu điểm (x, y) theo tia từ điểm tụ (x_vp, y_vp) xuống dòng tham chiếu y_ref."""
    denom = float(y - y_vp)
    if abs(denom) < 8.0:
        denom = 8.0 if denom >= 0 else -8.0
    return x_vp + (x - x_vp) * (y_ref - y_vp) / denom


def _unproject_from_yref(u, y_target, x_vp, y_vp, y_ref):
    """Từ tọa độ u tại y_ref chiếu ngược lên dòng y_target qua điểm tụ."""
    denom = float(y_ref - y_vp)
    if abs(denom) < 8.0:
        return u
    return x_vp + (u - x_vp) * (y_target - y_vp) / denom


def _clip_polygon_halfplane(poly, inside_fn, intersect_fn):
    """Thuật toán Sutherland-Hodgman cắt đa giác theo 1 nửa mặt phẳng."""
    if not poly:
        return []
    out = []
    prev = poly[-1]
    prev_in = inside_fn(prev)
    for curr in poly:
        curr_in = inside_fn(curr)
        if curr_in:
            if not prev_in:
                out.append(intersect_fn(prev, curr))
            out.append(curr)
        elif prev_in:
            out.append(intersect_fn(prev, curr))
        prev, prev_in = curr, curr_in
    return out


def clip_lane_quad_to_viewport(x_tl, x_tr, x_br, x_bl, y_top, y_bot, frame_w, frame_h):
    """
    Cắt hình thang phối cảnh của làn theo khung hình [0, frame_w - 1] x [y_top, y_bot]
    để các làn ngoài cùng ôm sát mép trái/phải tự nhiên (tạo 4-5 đỉnh) thay vì méo góc!
    """
    poly = [
        (float(x_tl), float(y_top)),
        (float(x_tr), float(y_top)),
        (float(x_br), float(y_bot)),
        (float(x_bl), float(y_bot)),
    ]
    max_x = float(frame_w - 1)
    max_y = float(min(frame_h - 1, y_bot))
    min_y = float(max(0, y_top))

    # Clip x >= 0
    poly = _clip_polygon_halfplane(
        poly,
        lambda p: p[0] >= 0.0,
        lambda a, b: (0.0, a[1] + (b[1] - a[1]) * (0.0 - a[0]) / ((b[0] - a[0]) or 1e-6)),
    )
    # Clip x <= max_x
    poly = _clip_polygon_halfplane(
        poly,
        lambda p: p[0] <= max_x,
        lambda a, b: (max_x, a[1] + (b[1] - a[1]) * (max_x - a[0]) / ((b[0] - a[0]) or 1e-6)),
    )
    # Clip y >= min_y
    poly = _clip_polygon_halfplane(
        poly,
        lambda p: p[1] >= min_y,
        lambda a, b: (a[0] + (b[0] - a[0]) * (min_y - a[1]) / ((b[1] - a[1]) or 1e-6), min_y),
    )
    # Clip y <= max_y
    poly = _clip_polygon_halfplane(
        poly,
        lambda p: p[1] <= max_y,
        lambda a, b: (a[0] + (b[0] - a[0]) * (max_y - a[1]) / ((b[1] - a[1]) or 1e-6), max_y),
    )

    cleaned = []
    for px, py in poly:
        ipt = [int(round(max(0.0, min(max_x, px)))), int(round(max(0.0, min(float(frame_h - 1), py))))]
        if not cleaned or (abs(cleaned[-1][0] - ipt[0]) + abs(cleaned[-1][1] - ipt[1]) >= 4):
            cleaned.append(ipt)
    if len(cleaned) >= 2 and (abs(cleaned[0][0] - cleaned[-1][0]) + abs(cleaned[0][1] - cleaned[-1][1]) < 4):
        cleaned.pop()
    return cleaned


def _cluster_paint_u(paint_segments, x_vp, y_vp, y_ref, merge_dist):
    """Chiếu các đoạn thẳng vạch sơn đồng thuận với điểm tụ về tọa độ u tại y_ref và gom cụm."""
    u_candidates = []
    for x1, y1, x2, y2, _, _, length in paint_segments:
        # Kiểm tra độ đồng thuận hướng với tia từ điểm tụ
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        rx, ry = mx - x_vp, my - y_vp
        rmag = math.hypot(rx, ry)
        dx, dy = x2 - x1, y2 - y1
        lmag = math.hypot(dx, dy)
        if rmag < 10.0 or lmag < 10.0:
            continue
        cos_align = abs(rx * dx + ry * dy) / (rmag * lmag)
        if cos_align < 0.90:  # Lệch quá ~25 độ so với phối cảnh điểm tụ -> nhiễu
            continue
        u1 = _project_to_yref(x1, y1, x_vp, y_vp, y_ref)
        u2 = _project_to_yref(x2, y2, x_vp, y_vp, y_ref)
        u_mid = 0.5 * (u1 + u2)
        u_candidates.append((u_mid, length * cos_align))

    if not u_candidates:
        return []

    u_candidates.sort(key=lambda item: item[0])
    clusters = []
    for u_val, weight in u_candidates:
        placed = False
        for cl in clusters:
            c_u = sum(p[0] * p[1] for p in cl) / sum(p[1] for p in cl)
            if abs(u_val - c_u) <= merge_dist:
                cl.append((u_val, weight))
                placed = True
                break
        if not placed:
            clusters.append([(u_val, weight)])

    dividers = []
    for cl in clusters:
        tot_w = sum(p[1] for p in cl)
        if tot_w >= 32.0:
            c_u = sum(p[0] * p[1] for p in cl) / tot_w
            dividers.append((c_u, tot_w))
    dividers.sort(key=lambda d: d[0])
    return dividers


def _split_carriageways(u_pts, w_pts, dir_signs, med_vehicle_u_width):
    """
    Tự động phát hiện đường đôi 2 chiều hoặc dải phân cách cứng (con lươn / dead-zone)
    để tách các nhóm làn riêng biệt, tránh kẻ 1 làn ảo đè lên con lươn.
    """
    n = len(u_pts)
    if n < 20:
        return [(u_pts, w_pts)]

    order = np.argsort(u_pts)
    u_sorted = u_pts[order]
    w_sorted = w_pts[order]
    d_sorted = dir_signs[order]

    # 1. Ưu tiên số 1: Kiểm tra đảo chiều lưu thông rõ rệt giữa phần đường bên trái và bên phải
    valid_dirs = d_sorted != 0
    if np.sum(valid_dirs) >= 16:
        best_score = 0.0
        best_split = None
        for idx in range(max(8, int(n * 0.18)), min(n - 8, int(n * 0.82)), max(1, n // 45)):
            left_d = d_sorted[:idx][d_sorted[:idx] != 0]
            right_d = d_sorted[idx:][d_sorted[idx:] != 0]
            if len(left_d) < 6 or len(right_d) < 6:
                continue
            m_left = float(np.mean(left_d))
            m_right = float(np.mean(right_d))
            if m_left * m_right < -0.30 and abs(m_left - m_right) >= 1.15:
                gap_bonus = max(1.0, float(u_sorted[idx] - u_sorted[idx - 1]))
                score = abs(m_left - m_right) * min(len(left_d), len(right_d)) * math.sqrt(gap_bonus)
                if score > best_score:
                    best_score = score
                    best_split = idx
        if best_split is not None:
            # Nếu quanh điểm đảo chiều có khoảng trống con lươn lớn nhất thì đặt ranh giới đúng vào con lươn
            w_lo = max(6, best_split - max(4, n // 12))
            w_hi = min(n - 6, best_split + max(4, n // 12))
            if w_hi > w_lo + 1:
                local_gaps = np.diff(u_sorted[w_lo:w_hi])
                best_split = w_lo + int(np.argmax(local_gaps)) + 1
            return [
                (u_sorted[:best_split], w_sorted[:best_split]),
                (u_sorted[best_split:], w_sorted[best_split:]),
            ]

    # 2. Tìm dải phân cách cứng / con lươn (dead-zone không có xe chạy) bằng không gian hình học u thay vì phần trăm số điểm
    u_min = float(np.percentile(u_sorted, 2))
    u_max = float(np.percentile(u_sorted, 98))
    total_span = max(1.0, u_max - u_min)
    # Chỉ xét khoảng trống mà hai bên con lươn đều có ít nhất 10% bề rộng mặt đường và >= 6 mẫu xe
    inner_lo = u_min + 0.12 * total_span
    inner_hi = u_max - 0.12 * total_span
    gaps = np.diff(u_sorted)
    candidate_splits = []
    for i, g in enumerate(gaps):
        if i + 1 < 6 or (n - (i + 1)) < 6:
            continue
        mid_gap_u = 0.5 * float(u_sorted[i] + u_sorted[i + 1])
        if inner_lo <= mid_gap_u <= inner_hi:
            candidate_splits.append((float(g), i + 1))

    if candidate_splits:
        max_gap, split_idx = max(candidate_splits, key=lambda item: item[0])
        gap_thresh = max(med_vehicle_u_width * 1.95, total_span * 0.14)
        if max_gap >= gap_thresh:
            return [
                (u_sorted[:split_idx], w_sorted[:split_idx]),
                (u_sorted[split_idx:], w_sorted[split_idx:]),
            ]

    return [(u_sorted, w_sorted)]


def _fit_dividers_for_group(u_group, w_group, k_lanes, paint_dividers, med_u_w):
    """
    Tìm (k_lanes + 1) mốc biên phân làn tại dòng y_ref cho 1 chiều đường bằng cách
    kết hợp K-Means quỹ đạo xe + hít (snap) vào vạch sơn thực tế gần cực tiểu mật độ.
    """
    k_lanes = max(1, int(k_lanes))
    half_pad = max(18.0, 0.58 * float(np.median(w_group)) if len(w_group) > 0 else 0.55 * med_u_w)

    if len(u_group) < 4:
        lo, hi = -100.0, 100.0
        return np.linspace(lo, hi, k_lanes + 1).tolist()

    centers = _kmeans_1d(u_group, k_lanes)
    if k_lanes >= 2:
        lane_spacing = float(np.median(np.diff(centers)))
    else:
        lane_spacing = max(med_u_w * 1.45, float(np.percentile(u_group, 95) - np.percentile(u_group, 5)) + 2 * half_pad)

    lane_spacing = max(lane_spacing, med_u_w * 1.05)

    # Khởi tạo ranh giới từ tâm các cụm xe
    u_left = min(float(np.percentile(u_group, 3)) - half_pad, float(centers[0]) - 0.55 * lane_spacing)
    u_right = max(float(np.percentile(u_group, 97)) + half_pad, float(centers[-1]) + 0.55 * lane_spacing)

    raw_edges = [u_left]
    for i in range(k_lanes - 1):
        # Chia đều ranh giới tại trung điểm giữa tâm cụm i và i+1 để tránh dồn làn hẹp
        c_lo, c_hi = float(centers[i]), float(centers[i + 1])
        raw_edges.append(0.5 * (c_lo + c_hi))
    raw_edges.append(u_right)

    # Hít (snap) từng ranh giới vào vạch sơn thực tế nếu có vạch sơn mạnh nằm trong bán kính hợp lý
    snapped_edges = []
    snap_tol_inner = max(18.0, 0.34 * lane_spacing)
    snap_tol_outer = max(24.0, 0.45 * lane_spacing)
    used_paint = set()

    for idx, edge_u in enumerate(raw_edges):
        tol = snap_tol_outer if (idx == 0 or idx == len(raw_edges) - 1) else snap_tol_inner
        best_p = None
        best_score = -1.0
        for p_idx, (p_u, p_w) in enumerate(paint_dividers):
            if p_idx in used_paint:
                continue
            dist = abs(p_u - edge_u)
            if dist <= tol:
                score = p_w * (1.0 - 0.55 * (dist / tol))
                if score > best_score:
                    best_score = score
                    best_p = (p_idx, p_u)
        if best_p is not None:
            used_paint.add(best_p[0])
            snapped_edges.append(best_p[1])
        else:
            snapped_edges.append(edge_u)

    # Đảm bảo thứ tự tăng dần chặt chẽ và bề rộng tối thiểu mỗi làn
    min_w = max(20.0, 0.45 * med_u_w)
    for i in range(1, len(snapped_edges)):
        if snapped_edges[i] < snapped_edges[i - 1] + min_w:
            snapped_edges[i] = snapped_edges[i - 1] + min_w

    return snapped_edges


def compute_lane_axis(poly):
    """Tính vector trục dọc đơn vị (từ đáy lên đỉnh) của đa giác làn bất kỳ (>=3 đỉnh)."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return [0.0, -1.0], (0.0, 0.0), (0.0, 0.0)

    ys = pts[:, 1]
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    span = max(1.0, y_max - y_min)

    top_pts = pts[ys <= y_min + 0.22 * span]
    bot_pts = pts[ys >= y_max - 0.22 * span]
    if len(top_pts) == 0:
        top_pts = pts[np.argsort(ys)[:2]]
    if len(bot_pts) == 0:
        bot_pts = pts[np.argsort(ys)[-2:]]

    top_cx, top_cy = float(np.mean(top_pts[:, 0])), float(np.mean(top_pts[:, 1]))
    bot_cx, bot_cy = float(np.mean(bot_pts[:, 0])), float(np.mean(bot_pts[:, 1]))

    ax = top_cx - bot_cx
    ay = top_cy - bot_cy
    norm_a = math.hypot(ax, ay) or 1.0
    return [ax / norm_a, ay / norm_a], (top_cx, top_cy), (bot_cx, bot_cy)


def cycle_lane_direction_mode(lane):
    """
    Xoay vòng 3 chế độ chiều lưu thông khi click vào giữa làn:
    1. Một chiều hướng xuống / lại gần camera (vy >= 0)
    2. Một chiều hướng lên / ra xa camera (vy < 0)
    3. Làn đường 2 chiều (two_way = True) -> cho phép xe chạy cả 2 hướng, không báo lỗi ngược chiều!
    """
    axis, _, _ = compute_lane_axis(lane["polygon"])
    # Chuẩn hóa axis_down là chiều có dy >= 0 (đi xuống) và axis_up là chiều có dy < 0 (đi lên)
    if axis[1] >= 0:
        dir_down = [round(axis[0], 4), round(axis[1], 4)]
        dir_up = [round(-axis[0], 4), round(-axis[1], 4)]
    else:
        dir_up = [round(axis[0], 4), round(axis[1], 4)]
        dir_down = [round(-axis[0], 4), round(-axis[1], 4)]

    is_two_way = bool(lane.get("two_way", False))
    cur_vx, cur_vy = lane.get("direction", dir_down)

    if is_two_way:
        # Từ 2 chiều -> quay về 1 chiều hướng xuống
        lane["two_way"] = False
        lane["direction"] = dir_down
        return "1 Chieu (Di xuong)"
    elif cur_vy >= 0:
        # Từ 1 chiều hướng xuống -> sang 1 chiều hướng lên
        lane["two_way"] = False
        lane["direction"] = dir_up
        return "1 Chieu (Di len)"
    else:
        # Từ 1 chiều hướng lên -> sang Làn 2 chiều
        lane["two_way"] = True
        lane["direction"] = dir_down
        return "2 Chieu (Hai huong)"


def recompute_lane_direction(lane):
    """Cập nhật lại vector trục làn khi người dùng kéo thả đỉnh, giữ nguyên chiều lên/xuống và cờ two_way."""
    axis, _, _ = compute_lane_axis(lane["polygon"])
    old_vx, old_vy = lane.get("direction", axis)
    dot = old_vx * axis[0] + old_vy * axis[1]
    new_dir = axis if dot >= 0 else [-axis[0], -axis[1]]
    lane["direction"] = [round(new_dir[0], 4), round(new_dir[1], 4)]


def snap_point_to_paint(x, y, paint_mask, search_radius=18):
    """Hít (snap) tọa độ đỉnh đang kéo vào tâm vạch sơn sáng nhất trong bán kính lân cận."""
    if paint_mask is None:
        return int(x), int(y)
    h, w = paint_mask.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    y0 = max(0, iy - 6)
    y1 = min(h, iy + 7)
    x0 = max(0, ix - search_radius)
    x1 = min(w, ix + search_radius + 1)
    patch = paint_mask[y0:y1, x0:x1]
    if patch.size == 0:
        return ix, iy

    col_scores = np.mean(patch.astype(np.float32), axis=0)
    best_dx = int(np.argmax(col_scores))
    if col_scores[best_dx] >= 75.0:
        return int(x0 + best_dx), iy
    return ix, iy


def split_lane_polygon(lane):
    """Chia đôi 1 làn hiện có thành 2 làn liền kề theo chiều dọc mà không ảnh hưởng các làn khác."""
    axis, _, _ = compute_lane_axis(lane["polygon"])
    pts = np.asarray(lane["polygon"], dtype=np.float64)
    y_min = int(round(float(np.min(pts[:, 1]))))
    y_max = int(round(float(np.max(pts[:, 1]))))
    span = max(1.0, float(y_max - y_min))

    top_pts = pts[pts[:, 1] <= y_min + 0.25 * span]
    bot_pts = pts[pts[:, 1] >= y_max - 0.25 * span]
    if len(top_pts) < 2:
        top_pts = pts[np.argsort(pts[:, 1])[:2]]
    if len(bot_pts) < 2:
        bot_pts = pts[np.argsort(pts[:, 1])[-2:]]

    tl_x, tr_x = float(np.min(top_pts[:, 0])), float(np.max(top_pts[:, 0]))
    bl_x, br_x = float(np.min(bot_pts[:, 0])), float(np.max(bot_pts[:, 0]))
    tm_x = int(round(0.5 * (tl_x + tr_x)))
    bm_x = int(round(0.5 * (bl_x + br_x)))

    # Lọc các đỉnh bên trái và bên phải đường chia giữa (tm_x, y_min) -> (bm_x, y_max)
    def side_val(px, py):
        t = (py - y_min) / span
        mid_x = tm_x + t * (bm_x - tm_x)
        return px - mid_x

    poly_float = [(float(p[0]), float(p[1])) for p in lane["polygon"]]
    left_clipped = _clip_polygon_halfplane(
        poly_float,
        lambda p: side_val(p[0], p[1]) <= 0.0,
        lambda a, b: (
            a[0] + (b[0] - a[0]) * (-side_val(a[0], a[1])) / ((side_val(b[0], b[1]) - side_val(a[0], a[1])) or 1e-6),
            a[1] + (b[1] - a[1]) * (-side_val(a[0], a[1])) / ((side_val(b[0], b[1]) - side_val(a[0], a[1])) or 1e-6),
        ),
    )
    right_clipped = _clip_polygon_halfplane(
        poly_float,
        lambda p: side_val(p[0], p[1]) >= 0.0,
        lambda a, b: (
            a[0] + (b[0] - a[0]) * (-side_val(a[0], a[1])) / ((side_val(b[0], b[1]) - side_val(a[0], a[1])) or 1e-6),
            a[1] + (b[1] - a[1]) * (-side_val(a[0], a[1])) / ((side_val(b[0], b[1]) - side_val(a[0], a[1])) or 1e-6),
        ),
    )

    def to_int_poly(raw_p):
        res = []
        for px, py in raw_p:
            ipt = [int(round(px)), int(round(py))]
            if not res or (abs(res[-1][0] - ipt[0]) + abs(res[-1][1] - ipt[1]) >= 3):
                res.append(ipt)
        return res

    p_left = to_int_poly(left_clipped)
    p_right = to_int_poly(right_clipped)
    if len(p_left) < 3 or len(p_right) < 3:
        p_left = [[int(round(tl_x)), y_min], [tm_x, y_min], [bm_x, y_max], [int(round(bl_x)), y_max]]
        p_right = [[tm_x, y_min], [int(round(tr_x)), y_min], [int(round(br_x)), y_max], [bm_x, y_max]]

    two_way_flag = bool(lane.get("two_way", False))
    lane_a = {"name": lane["name"], "polygon": p_left, "direction": list(lane["direction"]), "two_way": two_way_flag}
    lane_b = {"name": lane["name"], "polygon": p_right, "direction": list(lane["direction"]), "two_way": two_way_flag}
    recompute_lane_direction(lane_a)
    recompute_lane_direction(lane_b)
    return lane_a, lane_b


def add_adjacent_lane(lanes, frame_shape, min_y2=220):
    """Thêm 1 làn mới kế bên phải làn cuối cùng (giữ nguyên mọi làn đã căn chỉnh)."""
    h, w = frame_shape[:2]
    if not lanes:
        y_t, y_b = max(min_y2, int(h * 0.36)), int(h * 0.96)
        return [{
            "name": "Lane 1",
            "polygon": [[int(w * 0.35), y_t], [int(w * 0.65), y_t], [int(w * 0.72), y_b], [int(w * 0.28), y_b]],
            "direction": [0.0, 1.0],
        }]

    new_lanes = copy.deepcopy(lanes)
    ref = new_lanes[-1]
    pts = np.asarray(ref["polygon"], dtype=np.float64)
    y_min = int(round(float(np.min(pts[:, 1]))))
    y_max = int(round(float(np.max(pts[:, 1]))))
    span = max(1.0, float(y_max - y_min))

    top_pts = pts[pts[:, 1] <= y_min + 0.25 * span]
    bot_pts = pts[pts[:, 1] >= y_max - 0.25 * span]
    if len(top_pts) == 0:
        top_pts = pts
    if len(bot_pts) == 0:
        bot_pts = pts

    tl_x, tr_x = float(np.min(top_pts[:, 0])), float(np.max(top_pts[:, 0]))
    bl_x, br_x = float(np.min(bot_pts[:, 0])), float(np.max(bot_pts[:, 0]))
    tw = max(22.0, tr_x - tl_x)
    bw = max(45.0, br_x - bl_x)

    # Nếu bên phải còn chỗ thì mở sang phải, hết chỗ thì thêm sang bên trái làn đầu tiên
    if tr_x + tw * 0.6 <= w - 8 or br_x + bw * 0.5 <= w - 8:
        poly = clip_lane_quad_to_viewport(tr_x, tr_x + tw, br_x + bw, br_x, y_min, y_max, w, h)
        if len(poly) >= 3:
            added = {
                "name": f"Lane {len(new_lanes) + 1}",
                "polygon": poly,
                "direction": list(ref["direction"]),
                "two_way": bool(ref.get("two_way", False)),
            }
            recompute_lane_direction(added)
            new_lanes.append(added)
            return new_lanes

    first = new_lanes[0]
    fpts = np.asarray(first["polygon"], dtype=np.float64)
    fy_min = int(round(float(np.min(fpts[:, 1]))))
    fy_max = int(round(float(np.max(fpts[:, 1]))))
    fspan = max(1.0, float(fy_max - fy_min))
    ftop = fpts[fpts[:, 1] <= fy_min + 0.25 * fspan]
    fbot = fpts[fpts[:, 1] >= fy_max - 0.25 * fspan]
    ftl_x, ftr_x = float(np.min(ftop[:, 0])), float(np.max(ftop[:, 0]))
    fbl_x, fbr_x = float(np.min(fbot[:, 0])), float(np.max(fbot[:, 0]))
    ftw = max(22.0, ftr_x - ftl_x)
    fbw = max(45.0, fbr_x - fbl_x)

    poly = clip_lane_quad_to_viewport(ftl_x - ftw, ftl_x, fbl_x, fbl_x - fbw, fy_min, fy_max, w, h)
    if len(poly) < 3:
        # Không còn chỗ hai bên -> chia đôi làn rộng nhất
        widest_idx = max(
            range(len(new_lanes)),
            key=lambda idx: np.ptp(np.asarray(new_lanes[idx]["polygon"])[:, 0]),
        )
        la, lb = split_lane_polygon(new_lanes[widest_idx])
        new_lanes[widest_idx : widest_idx + 1] = [la, lb]
    else:
        added = {
            "name": "Lane 1",
            "polygon": poly,
            "direction": list(first["direction"]),
            "two_way": bool(first.get("two_way", False)),
        }
        recompute_lane_direction(added)
        new_lanes.insert(0, added)

    for idx, l in enumerate(new_lanes):
        l["name"] = f"Lane {idx + 1}"
    return new_lanes


def build_lanes_from_trajectories(
    points, vectors, frame_shape, num_lanes=3, min_y2=220, bg_frame=None
):
    """
    Thuật toán tự tìm làn thế hệ mới:
    1. Dựng Road Mask từ quỹ đạo xe + tách mặt nạ vạch sơn trắng & vàng (Top-Hat + HLS).
    2. Ước lượng Điểm tụ phối cảnh (Vanishing Point) bằng RANSAC từ quỹ đạo xe & đoạn thẳng Hough.
    3. Chiếu toàn bộ điểm xe và vạch sơn về trục chuẩn y_ref theo tia điểm tụ.
    4. Tự phát hiện đường đôi / dải phân cách giữa để né con lươn (dead-zone).
    5. Lai ghép K-Means + cực tiểu mật độ luồng xe + Snap vào vạch sơn thực tế.
    6. Cắt đa giác làn theo khung hình (Sutherland-Hodgman) giúp các làn rìa ôm khít cạnh ảnh.
    """
    frame_h, frame_w = frame_shape[:2]
    num_lanes = max(1, min(8, int(num_lanes)))

    if points is not None and len(points) >= 15:
        pts = np.asarray(points, dtype=np.float64)
        xs, ys, ws = pts[:, 0], pts[:, 1], pts[:, 2]
        y_top = max(min_y2, int(np.percentile(ys, 2.5)))
        y_bot = min(frame_h - 1, max(int(frame_h * 0.94), int(np.percentile(ys, 98.5))))
        if y_bot - y_top < 90:
            y_top = max(min_y2, int(frame_h * 0.35))
            y_bot = frame_h - 1
    else:
        xs, ys, ws = np.array([]), np.array([]), np.array([])
        y_top = max(min_y2, int(frame_h * 0.35))
        y_bot = frame_h - 1

    y_ref = float(y_bot)
    road_mask = _build_road_mask(frame_shape, points, y_top, y_bot)
    paint_segments, _ = _extract_paint_segments(bg_frame, y_top, y_bot, road_mask=road_mask)

    # Ước lượng điểm tụ (x_vp, y_vp)
    x_vp, y_vp = estimate_vanishing_point(points, vectors, paint_segments, frame_shape, y_top)

    # Chiếu các đoạn vạch sơn đồng thuận về hệ quy chiếu u tại y_ref
    merge_dist = max(24.0, frame_w * 0.045)
    paint_dividers = _cluster_paint_u(paint_segments, x_vp, y_vp, y_ref, merge_dist=merge_dist)

    lane_quads = []  # Danh sách (u_left, u_right) tại y_ref

    if len(xs) >= 15:
        # Quy chiếu từng xe về tọa độ u tại dòng đáy y_ref (kèm quy đổi cả bề rộng xe theo tỷ lệ phối cảnh)
        scales = (y_ref - y_vp) / np.maximum(12.0, ys - y_vp)
        u_pts = x_vp + (xs - x_vp) * scales
        w_pts = ws * scales

        # Lọc nhiễu ngoại lai quá xa (outliers > 1..99 percentile mở rộng)
        q02, q98 = float(np.percentile(u_pts, 1.5)), float(np.percentile(u_pts, 98.5))
        span_q = max(60.0, q98 - q02)
        inlier_mask = (u_pts >= q02 - 0.18 * span_q) & (u_pts <= q98 + 0.18 * span_q)

        dir_signs = np.zeros(len(xs), dtype=np.float64)
        if vectors is not None:
            for idx, vec in enumerate(vectors):
                if vec is not None and abs(vec[1]) >= 2.0:
                    dir_signs[idx] = 1.0 if vec[1] > 0 else -1.0

        u_pts = u_pts[inlier_mask]
        w_pts = w_pts[inlier_mask]
        dir_signs = dir_signs[inlier_mask]
        med_u_w = float(np.median(w_pts)) if len(w_pts) > 0 else max(48.0, frame_w * 0.08)

        # Kiểm tra xem có phải đường đôi 2 chiều / có dải phân cách cứng ở giữa không
        groups = _split_carriageways(u_pts, w_pts, dir_signs, med_u_w) if num_lanes >= 2 else [(u_pts, w_pts)]

        if len(groups) == 2 and num_lanes >= 2:
            # Mở rộng vùng u của mỗi chiều bằng vạch sơn hoặc tính đối xứng đường đôi qua con lươn (khi 1 chiều vắng xe ở vài làn ngoài)
            gap_l = float(np.max(groups[0][0]))
            gap_r = float(np.min(groups[1][0]))
            gap_mid = 0.5 * (gap_l + gap_r)
            p_left = [p_u for p_u, _ in paint_dividers if p_u < gap_mid - 15.0]
            p_right = [p_u for p_u, _ in paint_dividers if p_u > gap_mid + 15.0]

            g0_lo = min([float(np.percentile(groups[0][0], 2)) - 0.55 * med_u_w] + p_left)
            g0_hi = gap_l + 0.45 * med_u_w
            g1_lo = gap_r - 0.45 * med_u_w
            g1_hi = max([float(np.percentile(groups[1][0], 98)) + 0.55 * med_u_w] + p_right)

            span_0 = max(med_u_w, g0_hi - g0_lo)
            span_1 = max(med_u_w, g1_hi - g1_lo)

            # Nếu đây là quốc lộ / đường đôi có con lươn nằm gần tâm khung hình nhưng 1 bên tạm thời ít xe ở các làn rìa,
            # dùng bề rộng đối xứng của bên đông xe để khôi phục đủ bề rộng phần đường bên kia!
            if 0.28 * frame_w <= gap_mid <= 0.72 * frame_w:
                if span_1 < 0.55 * span_0:
                    g1_hi = max(g1_hi, g1_lo + span_0 * 0.92)
                    span_1 = g1_hi - g1_lo
                elif span_0 < 0.55 * span_1:
                    g0_lo = min(g0_lo, g0_hi - span_1 * 0.92)
                    span_0 = g0_hi - g0_lo

            ratio_0 = span_0 / (span_0 + span_1)
            if num_lanes % 2 == 0 and 0.30 <= ratio_0 <= 0.70:
                k0 = num_lanes // 2
            else:
                k0 = max(1, min(num_lanes - 1, int(round(num_lanes * ratio_0))))
            k1 = num_lanes - k0

            # Bổ sung điểm neo phủ đều trên toàn bề rộng phần đường nếu 1 phía có làn chưa có xe chạy qua
            u_g0, w_g0 = groups[0][0], groups[0][1]
            if g0_lo < float(np.min(u_g0)) - 0.6 * med_u_w:
                anchors = np.linspace(g0_lo + 0.45 * med_u_w, g0_hi - 0.45 * med_u_w, max(9, k0 * 4))
                u_g0 = np.concatenate([u_g0, anchors])
                w_g0 = np.concatenate([w_g0, np.full(len(anchors), med_u_w)])

            u_g1, w_g1 = groups[1][0], groups[1][1]
            if g1_hi > float(np.max(u_g1)) + 0.6 * med_u_w:
                anchors = np.linspace(g1_lo + 0.45 * med_u_w, g1_hi - 0.45 * med_u_w, max(9, k1 * 4))
                u_g1 = np.concatenate([u_g1, anchors])
                w_g1 = np.concatenate([w_g1, np.full(len(anchors), med_u_w)])

            edges_0 = _fit_dividers_for_group(u_g0, w_g0, k0, [p for p in paint_dividers if p[0] < gap_mid], med_u_w)
            edges_1 = _fit_dividers_for_group(u_g1, w_g1, k1, [p for p in paint_dividers if p[0] > gap_mid], med_u_w)
            # Không cho 2 phần đường đè chồng lên nhau qua con lươn
            if edges_0[-1] > edges_1[0] - 8.0:
                mid_med = 0.5 * (edges_0[-1] + edges_1[0])
                edges_0[-1] = mid_med - 4.0
                edges_1[0] = mid_med + 4.0
            for i in range(k0):
                lane_quads.append((edges_0[i], edges_0[i + 1]))
            for i in range(k1):
                lane_quads.append((edges_1[i], edges_1[i + 1]))
        else:
            edges = _fit_dividers_for_group(u_pts, w_pts, num_lanes, paint_dividers, med_u_w)
            for i in range(num_lanes):
                lane_quads.append((edges[i], edges[i + 1]))

    elif len(paint_dividers) >= 2:
        if len(paint_dividers) >= num_lanes + 1:
            strongest = sorted(paint_dividers, key=lambda d: d[1], reverse=True)[: num_lanes + 1]
            strongest.sort(key=lambda d: d[0])
            edges = [d[0] for d in strongest]
        else:
            edges = np.linspace(paint_dividers[0][0], paint_dividers[-1][0], num_lanes + 1).tolist()
        for i in range(num_lanes):
            lane_quads.append((edges[i], edges[i + 1]))
    else:
        edges = np.linspace(frame_w * 0.10, frame_w * 0.90, num_lanes + 1).tolist()
        for i in range(num_lanes):
            lane_quads.append((edges[i], edges[i + 1]))

    # Dựng đa giác đã clip theo khung hình và xác định vector chiều lưu thông
    lanes = []
    for u_l, u_r in lane_quads:
        x_tl = _unproject_from_yref(u_l, y_top, x_vp, y_vp, y_ref)
        x_tr = _unproject_from_yref(u_r, y_top, x_vp, y_vp, y_ref)
        x_br = u_r
        x_bl = u_l

        clipped_poly = clip_lane_quad_to_viewport(x_tl, x_tr, x_br, x_bl, y_top, y_bot, frame_w, frame_h)
        if len(clipped_poly) < 3:
            continue
        poly_np = np.asarray(clipped_poly, dtype=np.int32)
        if cv2.contourArea(poly_np) < 250.0:
            continue

        axis, _, _ = compute_lane_axis(clipped_poly)

        lane_vecs = []
        if points is not None and vectors is not None:
            for pt, vec in zip(points, vectors):
                if vec is None:
                    continue
                if cv2.pointPolygonTest(poly_np, (float(pt[0]), float(pt[1])), False) >= 0:
                    lane_vecs.append(vec)

        if lane_vecs:
            mean_vx = float(np.mean([v[0] for v in lane_vecs]))
            mean_vy = float(np.mean([v[1] for v in lane_vecs]))
            dot = mean_vx * axis[0] + mean_vy * axis[1]
            direction = axis if dot >= 0 else [-axis[0], -axis[1]]
        else:
            direction = [-axis[0], -axis[1]]  # Mặc định đi từ xa lại gần nếu không có mẫu

        lanes.append({
            "name": f"Lane {len(lanes) + 1}",
            "polygon": clipped_poly,
            "direction": [round(direction[0], 4), round(direction[1], 4)],
        })

    return lanes


def _draw_perspective_dashed_line(img, p_far, p_near, color, base_thickness=2):
    """Vẽ vạch kẻ nét đứt chuẩn phối cảnh: ở xa nét ngắn/mảnh, lại gần camera nét dài/dày."""
    x1, y1 = float(p_far[0]), float(p_far[1])
    x2, y2 = float(p_near[0]), float(p_near[1])
    if y1 > y2:
        x1, y1, x2, y2 = x2, y2, x1, y1

    total_len = math.hypot(x2 - x1, y2 - y1)
    if total_len < 12.0:
        return

    t = 0.02
    while t < 0.98:
        # Bước tiến tăng dần theo phối cảnh khi t tiến về phía gần camera (t -> 1)
        scale = 0.45 + 1.15 * (t ** 1.15)
        dash_dt = min(0.18, (18.0 * scale) / total_len)
        gap_dt = min(0.16, (14.0 * scale) / total_len)
        t_end = min(0.99, t + dash_dt)

        sx = int(round(x1 + (x2 - x1) * t))
        sy = int(round(y1 + (y2 - y1) * t))
        ex = int(round(x1 + (x2 - x1) * t_end))
        ey = int(round(y1 + (y2 - y1) * t_end))
        thick = max(1, int(round(base_thickness * (0.65 + 0.75 * t))))
        cv2.line(img, (sx, sy), (ex, ey), color, thick, cv2.LINE_AA)
        t += dash_dt + gap_dt


def _draw_chevron_arrow(img, center, direction, color, scale=1.0, two_way=False):
    """Vẽ mũi tên chỉ hướng mặt đường sắc nét (hỗ trợ cả mũi tên 1 chiều và mũi tên 2 đầu cho làn 2 chiều)."""
    cx, cy = float(center[0]), float(center[1])
    vx, vy = float(direction[0]), float(direction[1])
    mag = math.hypot(vx, vy) or 1.0
    vx, vy = vx / mag, vy / mag
    nx, ny = -vy, vx

    len_half = (27.0 if two_way else 24.0) * scale
    wing_back = (11.5 if two_way else 13.0) * scale
    wing_w = (10.0 if two_way else 11.0) * scale

    tail = (int(round(cx - vx * len_half)), int(round(cy - vy * len_half)))
    tip = (int(round(cx + vx * len_half)), int(round(cy + vy * len_half)))
    tip_lw = (
        int(round(tip[0] - vx * wing_back + nx * wing_w)),
        int(round(tip[1] - vy * wing_back + ny * wing_w)),
    )
    tip_rw = (
        int(round(tip[0] - vx * wing_back - nx * wing_w)),
        int(round(tip[1] - vy * wing_back - ny * wing_w)),
    )

    tail_lw = (
        int(round(tail[0] + vx * wing_back + nx * wing_w)),
        int(round(tail[1] + vy * wing_back + ny * wing_w)),
    )
    tail_rw = (
        int(round(tail[0] + vx * wing_back - nx * wing_w)),
        int(round(tail[1] + vy * wing_back - ny * wing_w)),
    )

    # Đổ bóng đen tương phản trước khi vẽ màu chính
    out_th = max(3, int(round(5 * scale)))
    in_th = max(2, int(round(3 * scale)))

    cv2.line(img, tail, tip, (15, 15, 15), out_th, cv2.LINE_AA)
    cv2.line(img, tip, tip_lw, (15, 15, 15), out_th, cv2.LINE_AA)
    cv2.line(img, tip, tip_rw, (15, 15, 15), out_th, cv2.LINE_AA)
    if two_way:
        cv2.line(img, tail, tail_lw, (15, 15, 15), out_th, cv2.LINE_AA)
        cv2.line(img, tail, tail_rw, (15, 15, 15), out_th, cv2.LINE_AA)

    cv2.line(img, tail, tip, (255, 255, 255), in_th, cv2.LINE_AA)
    cv2.line(img, tip, tip_lw, color, in_th, cv2.LINE_AA)
    cv2.line(img, tip, tip_rw, color, in_th, cv2.LINE_AA)
    if two_way:
        cv2.line(img, tail, tail_lw, color, in_th, cv2.LINE_AA)
        cv2.line(img, tail, tail_rw, color, in_th, cv2.LINE_AA)


def _extract_side_boundaries(poly):
    """Tách cạnh bên trái và cạnh bên phải của đa giác làn (bỏ cạnh ngang nắp trên/đáy dưới)."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return [], []
    y_min, y_max = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    cx = float(np.mean(pts[:, 0]))

    left_segs = []
    right_segs = []
    n = len(pts)
    for i in range(n):
        p1, p2 = pts[i], pts[(i + 1) % n]
        dy = abs(float(p2[1] - p1[1]))
        dx = abs(float(p2[0] - p1[0]))
        # Bỏ qua cạnh nắp trên, cạnh đáy dưới hoặc cạnh chạy sát mép khung hình dọc
        if dy < 14.0 and dx > dy * 1.5:
            continue
        if abs(p1[1] - y_min) < 3.0 and abs(p2[1] - y_min) < 3.0:
            continue
        if abs(p1[1] - y_max) < 3.0 and abs(p2[1] - y_max) < 3.0:
            continue
        mid_x = 0.5 * float(p1[0] + p2[0])
        if mid_x <= cx:
            left_segs.append((p1, p2))
        else:
            right_segs.append((p1, p2))
    return left_segs, right_segs


def draw_lanes_overlay(
    frame,
    lanes,
    alpha_fill=0.15,
    show_names=True,
    show_handles=False,
    lane_stats=None,
    hover_lane_idx=None,
    active_handle=None,
):
    """
    Vẽ lớp phủ làn đường trực quan, thẩm mỹ cao & tối ưu hiệu năng:
    - Chỉ blend vùng bounding box của các làn thay vì copy toàn bộ frame 720p/1080p.
    - Viền ngoài liền nét, vạch ngăn cách giữa 2 làn liền kề vẽ nét đứt theo phối cảnh (perspective dashed).
    - Highlight đỏ nhấp nháy làn đang có xe đi ngược chiều + huy hiệu tốc độ/số xe từng làn.
    """
    if not lanes:
        return frame

    h, w = frame.shape[:2]
    all_pts = [pt for lane in lanes for pt in lane["polygon"] if len(lane.get("polygon", [])) >= 3]
    if not all_pts:
        return frame

    # Chỉ cắt ROI bao quanh vùng làn đường để alpha-blend nhanh gấp ~2-3 lần
    arr_all = np.asarray(all_pts, dtype=np.int32)
    rx0 = max(0, int(np.min(arr_all[:, 0])) - 2)
    ry0 = max(0, int(np.min(arr_all[:, 1])) - 2)
    rx1 = min(w, int(np.max(arr_all[:, 0])) + 3)
    ry1 = min(h, int(np.max(arr_all[:, 1])) + 3)

    if rx1 > rx0 and ry1 > ry0:
        roi = frame[ry0:ry1, rx0:rx1]
        overlay = roi.copy()
        for idx, lane in enumerate(lanes):
            if len(lane["polygon"]) < 3:
                continue
            poly_shifted = np.asarray(lane["polygon"], dtype=np.int32) - np.array([[rx0, ry0]], dtype=np.int32)
            stat = lane_stats.get(idx, {}) if lane_stats else {}
            has_alert = stat.get("wrong_way", False)
            if has_alert:
                color = (20, 30, 255)
            elif hover_lane_idx == idx:
                base_c = LANE_PALETTE[idx % len(LANE_PALETTE)]
                color = tuple(min(255, int(c * 1.25 + 35)) for c in base_c)
            else:
                color = LANE_PALETTE[idx % len(LANE_PALETTE)]
            cv2.fillPoly(overlay, [poly_shifted], color)

        eff_alpha = min(0.45, alpha_fill + (0.07 if hover_lane_idx is not None else 0.0))
        cv2.addWeighted(overlay, eff_alpha, roi, 1.0 - eff_alpha, 0, roi)

    # Thu thập các cạnh bên của từng làn để nhận diện vạch chia chung giữa 2 làn kề nhau
    side_list = [_extract_side_boundaries(lane["polygon"]) for lane in lanes]

    def _is_shared_segment(seg, self_idx):
        a1, a2 = seg
        ma = 0.5 * (a1 + a2)
        for j, (l_segs, r_segs) in enumerate(side_list):
            if j == self_idx:
                continue
            for b1, b2 in l_segs + r_segs:
                mb = 0.5 * (b1 + b2)
                if math.hypot(float(ma[0] - mb[0]), float(ma[1] - mb[1])) <= 18.0:
                    return True, j
        return False, -1

    drawn_shared_pairs = set()

    for idx, lane in enumerate(lanes):
        poly = np.asarray(lane["polygon"], dtype=np.int32)
        if len(poly) < 3:
            continue
        stat = lane_stats.get(idx, {}) if lane_stats else {}
        has_alert = stat.get("wrong_way", False)
        color = (0, 40, 255) if has_alert else LANE_PALETTE[idx % len(LANE_PALETTE)]

        if show_handles:
            # Trong chế độ chỉnh sửa: vẽ rõ cả 4-5 cạnh khép kín để người dùng dễ kéo đỉnh
            thick = 3 if hover_lane_idx == idx else 2
            cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=thick, lineType=cv2.LINE_AA)
        else:
            # Trong chế độ chạy phân tích: vẽ vạch sơn chân thực (viền ngoài liền, giữa các làn nét đứt phối cảnh)
            l_segs, r_segs = side_list[idx]
            for seg in l_segs + r_segs:
                p1, p2 = seg
                # Bỏ cạnh bị kẹp sát rìa trái/phải màn hình để không kẻ đường dọc mép video
                if (p1[0] <= 2 and p2[0] <= 2) or (p1[0] >= w - 3 and p2[0] >= w - 3):
                    continue
                is_shared, other_idx = _is_shared_segment(seg, idx)
                if is_shared:
                    pair_key = (min(idx, other_idx), max(idx, other_idx))
                    if pair_key in drawn_shared_pairs:
                        continue
                    drawn_shared_pairs.add(pair_key)
                    same_dir = True
                    if 0 <= other_idx < len(lanes):
                        if lanes[idx].get("two_way") or lanes[other_idx].get("two_way"):
                            same_dir = True
                        else:
                            d1 = lanes[idx]["direction"]
                            d2 = lanes[other_idx]["direction"]
                            same_dir = (d1[0] * d2[0] + d1[1] * d2[1]) >= 0.0
                    if same_dir and not has_alert:
                        _draw_perspective_dashed_line(frame, p1, p2, (245, 245, 245), base_thickness=2)
                    else:
                        # Giữa 2 chiều ngược nhau -> vạch vàng liền đôi / đậm
                        cv2.line(
                            frame,
                            (int(round(p1[0])), int(round(p1[1]))),
                            (int(round(p2[0])), int(round(p2[1]))),
                            (0, 215, 255),
                            3,
                            cv2.LINE_AA,
                        )
                else:
                    cv2.line(
                        frame,
                        (int(round(p1[0])), int(round(p1[1]))),
                        (int(round(p2[0])), int(round(p2[1]))),
                        color,
                        3 if has_alert else 2,
                        cv2.LINE_AA,
                    )

        # Tính tâm hiển thị nhãn & mũi tên hơi dịch về phía gần camera (60% chiều sâu) cho thoáng
        M = cv2.moments(poly)
        if M["m00"] > 1e-3:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx = int(np.mean(poly[:, 0]))
            cy = int(np.mean(poly[:, 1]))

        is_two_way = bool(lane.get("two_way", False))
        _draw_chevron_arrow(
            frame,
            (cx, cy + 6),
            lane["direction"],
            color,
            scale=0.85 if w < 650 else 1.0,
            two_way=is_two_way,
        )

        if show_names:
            base_name = lane.get("name", f"L{idx + 1}")
            name_txt = f"{base_name} [2-WAY]" if is_two_way else base_name
            sub_txt = None
            if stat:
                cnt = stat.get("count", 0)
                spd = stat.get("avg_speed")
                if has_alert:
                    sub_txt = "WRONG WAY!"
                elif spd is not None and cnt > 0:
                    sub_txt = f"{cnt}v | {spd:.0f}km/h"
                elif cnt > 0:
                    sub_txt = f"{cnt} veh"

            font = cv2.FONT_HERSHEY_SIMPLEX
            f_scale = 0.44 if w < 650 else 0.50
            (tw, th), _ = cv2.getTextSize(name_txt, font, f_scale, 2)
            box_w = tw + 14
            box_h = th + 12
            if sub_txt:
                (sw, sh), _ = cv2.getTextSize(sub_txt, font, f_scale * 0.84, 1)
                box_w = max(box_w, sw + 14)
                box_h += sh + 6

            bx0 = max(2, min(w - box_w - 2, cx - box_w // 2))
            by0 = max(2, cy - 32 - box_h)
            bx1 = bx0 + box_w
            by1 = by0 + box_h

            badge_roi = frame[by0:by1, bx0:bx1]
            if badge_roi.size > 0:
                dark = np.full_like(badge_roi, (15, 15, 90) if has_alert else (18, 20, 24))
                cv2.addWeighted(dark, 0.72, badge_roi, 0.28, 0, badge_roi)
            cv2.rectangle(frame, (bx0, by0), (bx1, by1), color, 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                name_txt,
                (bx0 + (box_w - tw) // 2, by0 + th + 5),
                font,
                f_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if sub_txt:
                (sw, sh), _ = cv2.getTextSize(sub_txt, font, f_scale * 0.84, 1)
                sub_color = (90, 110, 255) if has_alert else color
                cv2.putText(
                    frame,
                    sub_txt,
                    (bx0 + (box_w - sw) // 2, by0 + th + sh + 10),
                    font,
                    f_scale * 0.84,
                    sub_color,
                    1,
                    cv2.LINE_AA,
                )

        if show_handles:
            for pi, pt in enumerate(lane["polygon"]):
                is_active = active_handle is not None and (idx, pi) in active_handle
                r_outer = 9 if is_active else 7
                r_inner = 7 if is_active else 5
                fill_c = (0, 140, 255) if is_active else (0, 255, 255)
                cv2.circle(frame, (int(pt[0]), int(pt[1])), r_outer, (15, 15, 15), -1, cv2.LINE_AA)
                cv2.circle(frame, (int(pt[0]), int(pt[1])), r_inner, fill_c, -1, cv2.LINE_AA)

    return frame


class TrafficAnalyzer:
    def __init__(
        self,
        fps=30.0,
        lanes=None,
        window_sec=3.0,
        wrong_way_frames=9,
        min_move_px=18.0,
        violation_dir="output/violations",
    ):
        self.fps = fps if fps and fps > 0 else 30.0
        self.wrong_way_frames = wrong_way_frames
        self.confirm_frames = wrong_way_frames + max(4, int(round(self.fps * 0.15)))
        self.min_move_px = min_move_px
        self.violation_dir = violation_dir

        self.step_frames = max(9, int(round(self.fps * 0.4)))
        window_len = max(15, int(round(self.fps * window_sec)))
        self.pcu_window = deque(maxlen=window_len)
        self.speed_window = deque(maxlen=window_len)

        self.frame_tick = 0
        self.ground_history = {}
        self.last_seen_tick = {}
        self.wrong_way_counts = {}
        self.active_wrong_way_ids = set()
        self.confirmed_wrong_way_ids = set()
        self.saved_violation_ids = set()

        self.lanes = []
        self._lane_polys = []
        self.set_lanes(lanes or [])

    def set_lanes(self, lanes):
        self.lanes = lanes or []
        self._lane_polys = [
            np.asarray(lane["polygon"], dtype=np.int32) if len(lane.get("polygon", [])) >= 3 else None
            for lane in self.lanes
        ]
        self.ground_history.clear()
        self.last_seen_tick.clear()
        self.wrong_way_counts.clear()
        self.active_wrong_way_ids.clear()
        self.confirmed_wrong_way_ids.clear()

    def _find_lane_index(self, cx, y2):
        # Ưu tiên làn chứa trực tiếp điểm chạm đất (cx, y2)
        for idx, poly in enumerate(self._lane_polys):
            if poly is not None and cv2.pointPolygonTest(poly, (float(cx), float(y2)), False) >= 0:
                return idx
        # Dung sai nhỏ 6px ở sát biên làn để xe chạy đè vạch không bị rớt làn
        best_idx = None
        best_dist = -6.0
        for idx, poly in enumerate(self._lane_polys):
            if poly is None:
                continue
            dist = cv2.pointPolygonTest(poly, (float(cx), float(y2)), True)
            if dist > best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def _evaluate_motion_consistency(self, hist, vx, vy, curr_w):
        """
        Kiểm tra nhất quán chuyển động qua 3 đoạn con (sub-segments) trong cửa sổ step_frames:
        Trả về:
          +1 nếu xe thực sự di chuyển ngược chiều mượt và liên tục trên các đoạn con.
          -2 nếu xe đang di chuyển xuôi chiều rõ ràng (dùng để tự gỡ nhanh cảnh báo nhiễu).
          -1 cho các trường hợp đứng yên / chuyển làn ngang / chưa đủ quãng đường.
        """
        s = self.step_frames
        if len(hist) <= s:
            return 0

        p_start = hist[-1 - s]
        p_end = hist[-1]
        ux = p_end[0] - p_start[0]
        uy = p_end[1] - p_start[1]
        norm_u = math.hypot(ux, uy)
        norm_v = math.hypot(vx, vy) or 1.0

        eff_min_move = max(self.min_move_px, 0.42 * curr_w)
        if norm_u < eff_min_move:
            return 0

        cos_total = (ux * vx + uy * vy) / (norm_u * norm_v)

        # Chia cửa sổ [t - s .. t] thành 3 chặng con để chống nhiễu nhảy ID / giật bbox
        i0 = -1 - s
        i1 = -1 - (2 * s) // 3
        i2 = -1 - s // 3
        i3 = -1
        sub_indices = [(i0, i1), (i1, i2), (i2, i3)]

        reverse_subs = 0
        forward_subs = 0
        valid_subs = 0
        for a_idx, b_idx in sub_indices:
            pa, pb = hist[a_idx], hist[b_idx]
            sx = pb[0] - pa[0]
            sy = pb[1] - pa[1]
            snorm = math.hypot(sx, sy)
            if snorm < 2.5:
                continue
            valid_subs += 1
            scos = (sx * vx + sy * vy) / (snorm * norm_v)
            if scos < -0.55:
                reverse_subs += 1
            elif scos > 0.25:
                forward_subs += 1

        # Đi xuôi chiều rõ rệt -> giảm nhanh bộ đếm lỗi và cho phép tự gỡ cảnh báo
        if cos_total > 0.50 and forward_subs >= max(1, valid_subs - 1) and reverse_subs == 0:
            return -2

        # Đi ngược chiều thật sự: góc tổng > ~135 độ (cos < -0.70), ít nhất 2/3 chặng con đi ngược và KHÔNG có chặng con nào đi xuôi
        if (
            cos_total < -0.70
            and valid_subs >= 2
            and reverse_subs >= max(2, valid_subs - 1)
            and forward_subs == 0
        ):
            return 1

        return -1

    def update(self, tracked_vehicles, speeds):
        self.frame_tick += 1
        if len(self._lane_polys) != len(self.lanes):
            self._lane_polys = [
                np.asarray(lane["polygon"], dtype=np.int32) if len(lane.get("polygon", [])) >= 3 else None
                for lane in self.lanes
            ]

        active_ids = set(tracked_vehicles.keys())
        for vid in list(self.ground_history.keys()):
            if vid not in active_ids:
                self.ground_history.pop(vid, None)
                self.last_seen_tick.pop(vid, None)
                self.wrong_way_counts.pop(vid, None)
                self.active_wrong_way_ids.discard(vid)

        active_count = 0
        current_pcu = 0.0
        current_wrong_way = set()
        lane_buckets = {
            idx: {"count": 0, "speeds": [], "wrong_way": False}
            for idx in range(len(self.lanes))
        }

        for vid, info in tracked_vehicles.items():
            if info["disappeared"] > 0:
                continue

            active_count += 1
            cls_id = info["class_id"]
            current_pcu += PCU_WEIGHTS.get(cls_id, 1.0)

            x1, y1, x2, y2 = info["bbox"]
            w = float(max(1, x2 - x1))
            cx = (x1 + x2) / 2.0
            cy_ground = float(y2)
            hits = info.get("hits", 10)

            lane_idx = self._find_lane_index(cx, cy_ground) if self.lanes else None
            if lane_idx is not None:
                lane_buckets[lane_idx]["count"] += 1
                if vid in speeds:
                    lane_buckets[lane_idx]["speeds"].append(speeds[vid])

            # Kiểm tra tính liên tục với điểm lịch sử gần nhất để phát hiện đứt gãy / nhảy ID
            if vid not in self.ground_history:
                self.ground_history[vid] = deque(maxlen=self.step_frames + 8)
            else:
                prev_pt = self.ground_history[vid][-1]
                dt_ticks = max(1, self.frame_tick - self.last_seen_tick.get(vid, self.frame_tick - 1))
                jump_dist = math.hypot(cx - prev_pt[0], cy_ground - prev_pt[1])
                max_step = max(20.0, 1.30 * max(w, prev_pt[2])) * min(dt_ticks, 4)

                # Nếu nhảy vọt bất thường hoặc nhảy sang phần đường có mũi tên ngược chiều nhau -> reset lịch sử
                crossed_opposing = False
                prev_lane = prev_pt[3]
                if (
                    lane_idx is not None
                    and prev_lane is not None
                    and 0 <= prev_lane < len(self.lanes)
                    and prev_lane != lane_idx
                ):
                    d_prev = self.lanes[prev_lane]["direction"]
                    d_curr = self.lanes[lane_idx]["direction"]
                    if (d_prev[0] * d_curr[0] + d_prev[1] * d_curr[1]) < -0.2:
                        crossed_opposing = True

                if jump_dist > max_step or crossed_opposing or dt_ticks > 6:
                    self.ground_history[vid].clear()
                    self.wrong_way_counts[vid] = 0
                    if vid not in self.confirmed_wrong_way_ids:
                        self.active_wrong_way_ids.discard(vid)

            self.ground_history[vid].append((cx, cy_ground, w, lane_idx))
            self.last_seen_tick[vid] = self.frame_tick

            # Nếu làn được cấu hình là làn 2 chiều (two_way = True) -> hợp lệ cả 2 hướng, không bao giờ báo lỗi ngược chiều!
            if lane_idx is not None and self.lanes[lane_idx].get("two_way", False):
                self.wrong_way_counts[vid] = 0
                if vid not in self.confirmed_wrong_way_ids:
                    self.active_wrong_way_ids.discard(vid)
            elif (
                lane_idx is not None
                and w >= 20.0
                and hits >= 8
                and len(self.ground_history[vid]) > self.step_frames
            ):
                start_lane = self.ground_history[vid][-1 - self.step_frames][3]
                same_carriageway = True
                if start_lane is not None and 0 <= start_lane < len(self.lanes) and start_lane != lane_idx:
                    if not (self.lanes[start_lane].get("two_way") or self.lanes[lane_idx].get("two_way")):
                        d0 = self.lanes[start_lane]["direction"]
                        d1 = self.lanes[lane_idx]["direction"]
                        same_carriageway = (d0[0] * d1[0] + d0[1] * d1[1]) >= 0.2

                if same_carriageway:
                    vx, vy = self.lanes[lane_idx]["direction"]
                    verdict = self._evaluate_motion_consistency(self.ground_history[vid], vx, vy, w)
                    prev_cnt = self.wrong_way_counts.get(vid, 0)
                    if verdict == 1:
                        self.wrong_way_counts[vid] = min(self.confirm_frames + 10, prev_cnt + 1)
                    elif verdict == -2:
                        self.wrong_way_counts[vid] = max(0, prev_cnt - 2)
                    elif verdict == -1:
                        self.wrong_way_counts[vid] = max(0, prev_cnt - 1)

                    curr_cnt = self.wrong_way_counts.get(vid, 0)
                    if curr_cnt >= self.wrong_way_frames:
                        self.active_wrong_way_ids.add(vid)
                    if curr_cnt >= self.confirm_frames:
                        self.confirmed_wrong_way_ids.add(vid)
                    # Lớp 4: Tự động gỡ cảnh báo đỏ nếu xe đang đi xuôi chiều ổn định trở lại (cnt == 0)
                    if curr_cnt == 0 and vid in self.active_wrong_way_ids:
                        self.active_wrong_way_ids.discard(vid)

            if vid in self.active_wrong_way_ids:
                current_wrong_way.add(vid)
                if lane_idx is not None:
                    lane_buckets[lane_idx]["wrong_way"] = True

        self.pcu_window.append(current_pcu)
        if speeds:
            self.speed_window.append(float(np.mean(list(speeds.values()))))

        avg_pcu = float(np.mean(self.pcu_window)) if self.pcu_window else 0.0
        avg_speed = float(np.mean(self.speed_window)) if self.speed_window else None

        if avg_speed is None:
            status, status_color = "ANALYZING", (200, 200, 200)
        elif avg_pcu < 4.0 or avg_speed >= 35.0:
            status, status_color = "FREE FLOW", (0, 230, 100)
        elif avg_speed >= 15.0 or avg_pcu < 6.0:
            status, status_color = "MODERATE", (0, 200, 255)
        else:
            status, status_color = "CONGESTED", (0, 60, 255)

        lane_stats = {}
        for idx, b in lane_buckets.items():
            lane_stats[idx] = {
                "count": b["count"],
                "avg_speed": float(np.mean(b["speeds"])) if b["speeds"] else None,
                "wrong_way": b["wrong_way"],
            }

        return {
            "active_vehicles": active_count,
            "pcu": avg_pcu,
            "avg_speed": avg_speed,
            "status": status,
            "status_color": status_color,
            "wrong_way_ids": current_wrong_way,
            "total_wrong_way": len(self.confirmed_wrong_way_ids),
            "lane_stats": lane_stats,
        }

    def save_violation_snapshot(self, frame, vid, video_stem):
        """Lưu ảnh bằng chứng 1 lần duy nhất khi xe đã được xác nhận chắc chắn vi phạm ngược chiều."""
        if vid not in self.confirmed_wrong_way_ids or vid in self.saved_violation_ids:
            return None
        os.makedirs(self.violation_dir, exist_ok=True)
        path = os.path.join(self.violation_dir, f"wrong_way_{video_stem}_ID{vid}.jpg")
        cv2.imwrite(path, frame)
        self.saved_violation_ids.add(vid)
        return path
