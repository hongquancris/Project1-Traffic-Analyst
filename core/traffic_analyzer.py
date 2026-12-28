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


def _kmeans_1d(values, k, iters=25):
    """Phân cụm 1D K-Means thuần NumPy để tách tâm các làn đường."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return np.linspace(0.5 / k, 1.0 - 0.5 / k, k)

    centers = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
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


def _detect_white_dividers(bg_frame, y_top, y_bot):
    """Dò các đường phân làn màu trắng trên ảnh nền sạch (đã xóa xe)."""
    if bg_frame is None:
        return []

    h, w = bg_frame.shape[:2]
    roi = bg_frame[y_top:y_bot, :]
    if roi.size == 0:
        return []

    # Tách vạch sơn trắng/sáng nổi bật so với mặt đường nhựa
    hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
    l_ch = hls[:, :, 1]
    s_ch = hls[:, :, 2]

    # Dùng Top-Hat để làm nổi bật vạch kẻ sáng mảnh bất kể ánh sáng tối/sáng
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, kernel)

    white_mask = ((l_ch > 155) & (s_ch < 85)) | (tophat > 28)
    mask_u8 = (white_mask.astype(np.uint8)) * 255
    mask_u8 = cv2.GaussianBlur(mask_u8, (5, 5), 0)
    edges = cv2.Canny(mask_u8, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=max(25, int((y_bot - y_top) * 0.10)),
        maxLineGap=45,
    )
    if lines is None:
        return []

    # Quy đổi từng đoạn thẳng về cặp giao điểm (x_top, x_bot) tại y_top và y_bot
    raw_lines = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        y1 += y_top
        y2 += y_top
        dy = y2 - y1
        dx = x2 - x1
        if abs(dy) < 15:
            continue
        # Loại bỏ các vạch nằm ngang (vạch đi bộ, dải dừng)
        if abs(dx) > abs(dy) * 1.8:
            continue

        length = math.hypot(dx, dy)
        slope_x = dx / float(dy)
        x_top = x1 + slope_x * (y_top - y1)
        x_bot = x1 + slope_x * (y_bot - y1)

        if -w * 0.3 <= x_top <= w * 1.3 and -w * 0.3 <= x_bot <= w * 1.3:
            raw_lines.append((x_top, x_bot, length))

    if not raw_lines:
        return []

    # Gom các đoạn thẳng nằm gần nhau thành 1 đường phân làn duy nhất
    raw_lines.sort(key=lambda item: item[1])
    clusters = []
    merge_thresh = max(28.0, w * 0.065)

    for xt, xb, ln in raw_lines:
        placed = False
        for cl in clusters:
            c_xt = sum(p[0] * p[2] for p in cl) / sum(p[2] for p in cl)
            c_xb = sum(p[1] * p[2] for p in cl) / sum(p[2] for p in cl)
            if abs(xb - c_xb) < merge_thresh and abs(xt - c_xt) < merge_thresh:
                cl.append((xt, xb, ln))
                placed = True
                break
        if not placed:
            clusters.append([(xt, xb, ln)])

    dividers = []
    for cl in clusters:
        total_w = sum(p[2] for p in cl)
        if total_w < max(45.0, (y_bot - y_top) * 0.14):
            continue
        xt = sum(p[0] * p[2] for p in cl) / total_w
        xb = sum(p[1] * p[2] for p in cl) / total_w
        dividers.append((xt, xb, total_w))

    dividers.sort(key=lambda d: d[1])
    return dividers


def recompute_lane_direction(lane):
    """Cập nhật lại vector trục làn khi người dùng kéo thả đỉnh, giữ nguyên chiều lên/xuống."""
    poly = lane["polygon"]
    top_cx = (poly[0][0] + poly[1][0]) / 2.0
    top_cy = (poly[0][1] + poly[1][1]) / 2.0
    bot_cx = (poly[2][0] + poly[3][0]) / 2.0
    bot_cy = (poly[2][1] + poly[3][1]) / 2.0

    ax = top_cx - bot_cx
    ay = top_cy - bot_cy
    norm_a = math.hypot(ax, ay) or 1.0
    axis = [ax / norm_a, ay / norm_a]

    old_vx, old_vy = lane.get("direction", axis)
    dot = old_vx * axis[0] + old_vy * axis[1]
    new_dir = axis if dot >= 0 else [-axis[0], -axis[1]]
    lane["direction"] = [round(new_dir[0], 4), round(new_dir[1], 4)]


def build_lanes_from_trajectories(
    points, vectors, frame_shape, num_lanes=3, min_y2=220, bg_frame=None
):
    """
    Kết hợp dò vạch kẻ trắng trên nền trung vị (bg_frame) và quỹ đạo xe (points, vectors)
    để tự động dựng đa giác các làn đường sát mặt đường nhất.
    """
    frame_h, frame_w = frame_shape[:2]
    num_lanes = max(1, min(6, int(num_lanes)))

    if len(points) >= 15:
        pts = np.asarray(points, dtype=np.float64)
        xs, ys, ws = pts[:, 0], pts[:, 1], pts[:, 2]
        y_top = max(min_y2, int(np.percentile(ys, 3)))
        y_bot = min(frame_h - 10, int(np.percentile(ys, 97)))
        if y_bot - y_top < 80:
            y_top = max(min_y2, int(frame_h * 0.35))
            y_bot = int(frame_h * 0.95)
    else:
        xs, ys, ws = np.array([]), np.array([]), np.array([])
        y_top = max(min_y2, int(frame_h * 0.35))
        y_bot = int(frame_h * 0.96)

    # BƯỚC 1: Ưu tiên dò vạch kẻ trắng trên nền trung vị (đã xóa xe)
    dividers = _detect_white_dividers(bg_frame, y_top, y_bot)
    div_top = None
    div_bot = None

    if len(dividers) >= 2:
        if len(dividers) >= num_lanes + 1:
            strongest = sorted(dividers, key=lambda d: d[2], reverse=True)[: num_lanes + 1]
            strongest.sort(key=lambda d: d[1])
            div_top = [max(0.0, min(frame_w - 1.0, d[0])) for d in strongest]
            div_bot = [max(0.0, min(frame_w - 1.0, d[1])) for d in strongest]
        else:
            xl_t, xl_b = dividers[0][0], dividers[0][1]
            xr_t, xr_b = dividers[-1][0], dividers[-1][1]
            if (xr_b - xl_b) >= frame_w * 0.35:
                div_top = np.linspace(max(0.0, xl_t), min(frame_w - 1.0, xr_t), num_lanes + 1).tolist()
                div_bot = np.linspace(max(0.0, xl_b), min(frame_w - 1.0, xr_b), num_lanes + 1).tolist()

    # BƯỚC 2: Nếu không đủ vạch trắng rõ, fallback về quỹ đạo xe + K-Means
    if div_top is None or div_bot is None:
        if len(points) < 15:
            div_top = np.linspace(frame_w * 0.1, frame_w * 0.9, num_lanes + 1).tolist()
            div_bot = div_top[:]
        else:
            bins = np.linspace(y_top, y_bot, 6)
            bin_ys, bin_xls, bin_xrs = [], [], []
            for i in range(len(bins) - 1):
                mask = (ys >= bins[i]) & (ys <= bins[i + 1])
                if np.sum(mask) >= 4:
                    half_w = 0.5 * float(np.median(ws[mask]))
                    bin_ys.append(float(np.mean(ys[mask])))
                    bin_xls.append(float(np.percentile(xs[mask], 3)) - half_w)
                    bin_xrs.append(float(np.percentile(xs[mask], 97)) + half_w)

            if len(bin_ys) >= 2:
                m_l, c_l = np.polyfit(bin_ys, bin_xls, 1)
                m_r, c_r = np.polyfit(bin_ys, bin_xrs, 1)
            else:
                pad = 0.5 * float(np.median(ws))
                m_l, c_l = 0.0, max(5.0, float(np.percentile(xs, 2)) - pad)
                m_r, c_r = 0.0, min(frame_w - 5.0, float(np.percentile(xs, 98)) + pad)

            xl_t = max(0.0, min(frame_w - 1.0, m_l * y_top + c_l))
            xr_t = max(xl_t + 40.0, min(frame_w - 1.0, m_r * y_top + c_r))
            xl_b = max(0.0, min(frame_w - 1.0, m_l * y_bot + c_l))
            xr_b = max(xl_b + 60.0, min(frame_w - 1.0, m_r * y_bot + c_r))

            u_vals = []
            for x_v, y_v in zip(xs, ys):
                xl = m_l * y_v + c_l
                xr = m_r * y_v + c_r
                u_vals.append(max(0.0, min(1.0, (x_v - xl) / max(1.0, xr - xl))))
            centers = _kmeans_1d(u_vals, num_lanes)
            edges = [0.0] + [float((centers[i] + centers[i + 1]) / 2.0) for i in range(num_lanes - 1)] + [1.0]

            div_top = [xl_t + e * (xr_t - xl_t) for e in edges]
            div_bot = [xl_b + e * (xr_b - xl_b) for e in edges]

    # BƯỚC 3: Tạo đa giác làn và gán chiều mặc định theo đa số xe chạy trong làn
    lanes = []
    for i in range(num_lanes):
        p_tl = [int(round(div_top[i])), int(y_top)]
        p_tr = [int(round(div_top[i + 1])), int(y_top)]
        p_br = [int(round(div_bot[i + 1])), int(y_bot)]
        p_bl = [int(round(div_bot[i])), int(y_bot)]
        poly_np = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.int32)

        top_cx = (p_tl[0] + p_tr[0]) / 2.0
        bot_cx = (p_bl[0] + p_br[0]) / 2.0
        ax = top_cx - bot_cx
        ay = float(y_top - y_bot)
        norm_a = math.hypot(ax, ay) or 1.0
        axis = [ax / norm_a, ay / norm_a]

        lane_vecs = []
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
            direction = axis

        lanes.append({
            "name": f"Lane {i + 1}",
            "polygon": [p_tl, p_tr, p_br, p_bl],
            "direction": [round(direction[0], 4), round(direction[1], 4)],
        })

    return lanes


def draw_lanes_overlay(frame, lanes, alpha_fill=0.16, show_names=True, show_handles=False):
    """Vẽ đa giác làn đường trong suốt, mũi tên chiều lưu thông và (tùy chọn) chấm tròn kéo thả đỉnh."""
    if not lanes:
        return frame

    overlay = frame.copy()
    palette = [
        (255, 200, 0),
        (0, 220, 120),
        (255, 120, 200),
        (0, 180, 255),
        (180, 255, 100),
        (255, 140, 80),
    ]

    for idx, lane in enumerate(lanes):
        poly = np.array(lane["polygon"], dtype=np.int32)
        color = palette[idx % len(palette)]
        cv2.fillPoly(overlay, [poly], color)

    cv2.addWeighted(overlay, alpha_fill, frame, 1.0 - alpha_fill, 0, frame)

    for idx, lane in enumerate(lanes):
        poly = np.array(lane["polygon"], dtype=np.int32)
        color = palette[idx % len(palette)]
        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2)

        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        vx, vy = lane["direction"]
        p1 = (int(cx - vx * 32), int(cy - vy * 32))
        p2 = (int(cx + vx * 32), int(cy + vy * 32))
        cv2.arrowedLine(frame, p1, p2, (255, 255, 255), 4, tipLength=0.38)
        cv2.arrowedLine(frame, p1, p2, color, 2, tipLength=0.38)

        if show_names:
            cv2.putText(
                frame,
                lane.get("name", f"L{idx + 1}"),
                (cx - 26, cy - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        if show_handles:
            for pt in lane["polygon"]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 7, (0, 0, 0), -1)
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 5, (0, 255, 255), -1)

    return frame


class TrafficAnalyzer:
    def __init__(
        self,
        fps=30.0,
        lanes=None,
        window_sec=3.0,
        wrong_way_frames=8,
        min_move_px=18.0,
        violation_dir="output/violations",
    ):
        self.fps = fps if fps and fps > 0 else 30.0
        self.lanes = lanes or []
        self.wrong_way_frames = wrong_way_frames
        self.min_move_px = min_move_px
        self.violation_dir = violation_dir

        self.step_frames = max(8, int(round(self.fps * 0.4)))
        window_len = max(15, int(round(self.fps * window_sec)))
        self.pcu_window = deque(maxlen=window_len)
        self.speed_window = deque(maxlen=window_len)

        self.ground_history = {}
        self.wrong_way_counts = {}
        self.wrong_way_ids = set()
        self.saved_violation_ids = set()

    def set_lanes(self, lanes):
        self.lanes = lanes or []
        self.wrong_way_counts.clear()
        self.wrong_way_ids.clear()

    def _find_lane(self, cx, y2):
        for lane in self.lanes:
            poly = np.array(lane["polygon"], dtype=np.int32)
            if cv2.pointPolygonTest(poly, (float(cx), float(y2)), False) >= 0:
                return lane
        return None

    def update(self, tracked_vehicles, speeds):
        active_ids = set(tracked_vehicles.keys())
        for vid in list(self.ground_history.keys()):
            if vid not in active_ids:
                self.ground_history.pop(vid, None)
                self.wrong_way_counts.pop(vid, None)

        active_count = 0
        current_pcu = 0.0
        current_wrong_way = set()

        for vid, info in tracked_vehicles.items():
            if info["disappeared"] > 0:
                continue

            active_count += 1
            cls_id = info["class_id"]
            current_pcu += PCU_WEIGHTS.get(cls_id, 1.0)

            x1, y1, x2, y2 = info["bbox"]
            cx = (x1 + x2) / 2.0

            if vid not in self.ground_history:
                self.ground_history[vid] = deque(maxlen=self.step_frames + 5)
            self.ground_history[vid].append((cx, float(y2)))

            if self.lanes and len(self.ground_history[vid]) > self.step_frames:
                lane = self._find_lane(cx, y2)
                if lane is not None:
                    old_x, old_y = self.ground_history[vid][-1 - self.step_frames]
                    ux = cx - old_x
                    uy = y2 - old_y
                    norm_u = math.hypot(ux, uy)
                    if norm_u >= self.min_move_px:
                        vx, vy = lane["direction"]
                        norm_v = math.hypot(vx, vy) or 1.0
                        cos_phi = (ux * vx + uy * vy) / (norm_u * norm_v)
                        if cos_phi < -0.5:
                            self.wrong_way_counts[vid] = self.wrong_way_counts.get(vid, 0) + 1
                        else:
                            self.wrong_way_counts[vid] = max(0, self.wrong_way_counts.get(vid, 0) - 1)

                        if self.wrong_way_counts[vid] >= self.wrong_way_frames:
                            self.wrong_way_ids.add(vid)

            if vid in self.wrong_way_ids:
                current_wrong_way.add(vid)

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

        return {
            "active_vehicles": active_count,
            "pcu": avg_pcu,
            "avg_speed": avg_speed,
            "status": status,
            "status_color": status_color,
            "wrong_way_ids": current_wrong_way,
            "total_wrong_way": len(self.wrong_way_ids),
        }

    def save_violation_snapshot(self, frame, vid, video_stem):
        """Lưu ảnh bằng chứng 1 lần duy nhất cho mỗi xe vi phạm ngược chiều."""
        if vid in self.saved_violation_ids:
            return None
        os.makedirs(self.violation_dir, exist_ok=True)
        path = os.path.join(self.violation_dir, f"wrong_way_{video_stem}_ID{vid}.jpg")
        cv2.imwrite(path, frame)
        self.saved_violation_ids.add(vid)
        return path
