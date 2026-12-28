import argparse
import copy
import json
import os
import cv2
import numpy as np
from core.detector import VehicleDetector
from core.tracker import CustomVehicleTracker
from core.stabilizer import VideoStabilizer
from core.speed_estimator import SpeedEstimator
from core.traffic_analyzer import (
    TrafficAnalyzer,
    build_lanes_from_trajectories,
    draw_lanes_overlay,
    recompute_lane_direction,
)

VEHICLE_CLASSES = {2: "Car", 5: "Bus", 7: "Truck"}
COLORS = {2: (255, 180, 0), 5: (0, 140, 255), 7: (180, 0, 255)}
CALIB_FILE = "data/calib_config.json"


def load_video_config(video_path):
    """Đọc cấu hình video từ JSON (tương thích ngược với định dạng cũ chỉ lưu số alpha)."""
    if not os.path.exists(CALIB_FILE):
        return {}
    try:
        with open(CALIB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        entry = data.get(os.path.basename(video_path))
        if isinstance(entry, (int, float)):
            return {"alpha": float(entry)}
        if isinstance(entry, dict):
            return entry
        return {}
    except Exception:
        return {}


def save_video_config(video_path, updates):
    """Cập nhật từng phần hoặc toàn bộ cấu hình của video vào calib_config.json."""
    data = {}
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}

    key = os.path.basename(video_path)
    existing = data.get(key)
    if isinstance(existing, (int, float)):
        entry = {"alpha": float(existing)}
    elif isinstance(existing, dict):
        entry = existing
    else:
        entry = {}

    entry.update(updates)
    data[key] = entry
    os.makedirs(os.path.dirname(CALIB_FILE), exist_ok=True)
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def resize_if_needed(frame, max_width=1280, max_height=720):
    h, w = frame.shape[:2]
    if w <= max_width and h <= max_height:
        return frame
    scale = min(max_width / w, max_height / h)
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def run_precalibration(video_path, detector, fps, existing_alpha=None, max_scan_frames=220, min_y2=220):
    """Quét ngầm để gom mẫu hồi quy S_x(y), tạo nền sạch dò vạch sơn và thu quỹ đạo dựng làn."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_scan_frames
    scan_limit = min(max_scan_frames, total_frames)

    print(f"[PRE-CALIB] Đang quét ngầm {scan_limit} frames để hiệu chuẩn S(y) và dò vạch làn...")
    tracker = CustomVehicleTracker(max_disappeared=15, max_distance=80, history_len=30)
    stabilizer = VideoStabilizer(border_crop_ratio=0.04)
    speed_est = SpeedEstimator(fps=fps)
    if existing_alpha is not None:
        speed_est.set_alpha(existing_alpha)

    traj_points = []
    traj_vectors = []
    bg_samples = []
    preview_frame = None
    step_vec = max(5, int(round(fps * 0.3)))
    bg_stride = max(1, scan_limit // 25)

    for idx in range(scan_limit):
        ret, raw_frame = cap.read()
        if not ret:
            break
        raw_frame = resize_if_needed(raw_frame, max_width=1280, max_height=720)
        frame = stabilizer.stabilize(raw_frame)

        if idx % bg_stride == 0:
            bg_samples.append(frame)
        if idx == min(30, scan_limit // 2):
            preview_frame = frame.copy()

        detections = detector.detect(frame, min_y2=min_y2)
        tracked = tracker.update(detections)
        speed_est.update(tracked, frame.shape)

        for vid, info in tracked.items():
            if info["disappeared"] > 0:
                continue
            x1, y1, x2, y2 = info["bbox"]
            w = x2 - x1
            cx = (x1 + x2) / 2.0
            hist = speed_est.ground_history.get(vid)
            vec = None
            if hist and len(hist) > step_vec:
                ox, oy = hist[-1 - step_vec]
                dx, dy = cx - ox, float(y2) - oy
                if (dx * dx + dy * dy) ** 0.5 > 6.0:
                    vec = (dx, dy)
            traj_points.append((cx, float(y2), float(w)))
            traj_vectors.append(vec)

        if (idx + 1) % 50 == 0 or idx + 1 == scan_limit:
            print(
                f"  -> Đã quét {idx + 1}/{scan_limit} frames | "
                f"Mẫu S(y): {len(speed_est.calib_y)} | Điểm quỹ đạo: {len(traj_points)}"
            )

    cap.release()
    speed_est.fit_now()
    slope, intercept = speed_est.get_regression()

    if preview_frame is None:
        cap = cv2.VideoCapture(video_path)
        ret, raw_frame = cap.read()
        cap.release()
        if ret:
            preview_frame = resize_if_needed(raw_frame, max_width=1280, max_height=720)

    median_bg = (
        np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)
        if len(bg_samples) >= 5
        else preview_frame
    )

    print(
        f"[PRE-CALIB DONE] S(y): {'Ready' if slope is not None else 'Online fallback'} | "
        f"Alpha: {speed_est.alpha_deg:.1f} deg"
    )
    return {
        "preview_frame": preview_frame,
        "median_bg": median_bg,
        "traj_points": traj_points,
        "traj_vectors": traj_vectors,
        "slope": slope,
        "intercept": intercept,
        "alpha": round(float(speed_est.alpha_deg), 2),
    }


def select_lane_directions_ui(
    preview_frame,
    median_bg,
    traj_points,
    traj_vectors,
    init_lanes=3,
    min_y2=220,
    existing_lanes=None,
):
    """Hiện ảnh nền sạch: nạp làn cũ (nếu có), kéo chấm vàng chỉnh góc, chuột phải kéo cả làn, [d] xóa làn."""
    win_name = "Setup Lanes - Drag corners | R-Drag move | [d] Delete lane | [s] Split | ENTER Save"
    cv2.namedWindow(win_name)

    bg_clean = median_bg if median_bg is not None else preview_frame
    if existing_lanes:
        initial_lanes = copy.deepcopy(existing_lanes)
        initial_count = len(initial_lanes)
        print(f"[LANE] Đã nạp lại {initial_count} làn đã lưu trước đó (nhấn +/- để dựng lại làn mặc định).")
    else:
        initial_lanes = build_lanes_from_trajectories(
            traj_points,
            traj_vectors,
            preview_frame.shape,
            num_lanes=init_lanes,
            min_y2=min_y2,
            bg_frame=bg_clean,
        )
        initial_count = len(initial_lanes)

    state = {
        "num_lanes": initial_count,
        "use_clean_bg": True,
        "linked": True,        # True: dính liền cạnh chung | False: tách rời từng làn
        "dragging": [],        # Danh sách (lane_idx, pt_idx) đang kéo
        "moving_lane": None,   # [lane_idx, last_x, last_y] khi kéo cả làn bằng chuột phải
        "mouse_pos": (0, 0),   # Vị trí con trỏ chuột hiện tại để xóa làn bằng phím [d]
        "lanes": initial_lanes,
    }

    def on_mouse(event, x, y, flags, param):
        h, w = preview_frame.shape[:2]
        state["mouse_pos"] = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            # Ưu tiên kiểm tra xem có bấm trúng chấm tròn góc làn nào không (bán kính 14px)
            hits = []
            for li, lane in enumerate(state["lanes"]):
                for pi, pt in enumerate(lane["polygon"]):
                    if (pt[0] - x) ** 2 + (pt[1] - y) ** 2 <= 14 ** 2:
                        hits.append((li, pi))
            if hits:
                state["dragging"] = hits if state["linked"] else [hits[0]]
                return

            # Nếu không bấm trúng góc -> click giữa làn để đảo chiều
            for lane in state["lanes"]:
                poly = np.array(lane["polygon"], dtype=np.int32)
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    vx, vy = lane["direction"]
                    lane["direction"] = [round(-vx, 4), round(-vy, 4)]
                    print(f"[LANE] Đảo chiều {lane['name']} -> {lane['direction']}")
                    break

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Chuột phải vào giữa làn để bê nguyên cả làn sang vị trí khác
            for li, lane in enumerate(state["lanes"]):
                poly = np.array(lane["polygon"], dtype=np.int32)
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    state["moving_lane"] = [li, x, y]
                    break

        elif event == cv2.EVENT_MOUSEMOVE:
            if state["dragging"]:
                nx = max(0, min(w - 1, x))
                ny = max(min_y2, min(h - 1, y))
                touched_lanes = set()
                for li, pi in state["dragging"]:
                    state["lanes"][li]["polygon"][pi] = [nx, ny]
                    touched_lanes.add(li)
                for li in touched_lanes:
                    recompute_lane_direction(state["lanes"][li])

            elif state["moving_lane"] is not None:
                li, lx, ly = state["moving_lane"]
                dx, dy = x - lx, y - ly
                poly = state["lanes"][li]["polygon"]

                min_x = min(p[0] for p in poly)
                max_x = max(p[0] for p in poly)
                min_y = min(p[1] for p in poly)
                max_y = max(p[1] for p in poly)

                dx = max(-min_x, min((w - 1) - max_x, dx))
                dy = max(min_y2 - min_y, min((h - 1) - max_y, dy))

                for pt in poly:
                    pt[0] += dx
                    pt[1] += dy
                state["moving_lane"] = [li, x, y]

        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = []
        elif event == cv2.EVENT_RBUTTONUP:
            state["moving_lane"] = None

    cv2.setMouseCallback(win_name, on_mouse)
    print(
        "Thiết lập làn: [Kéo chấm vàng] Chỉnh góc | [Chuột phải kéo] Bê cả làn | "
        "[Di chuột + d] Xóa làn | [s] Tách/Dính | [Click giữa] Đảo chiều | [ENTER] Lưu"
    )

    confirmed = False
    while True:
        base_img = bg_clean if state["use_clean_bg"] else preview_frame
        vis = base_img.copy()
        draw_lanes_overlay(vis, state["lanes"], alpha_fill=0.22, show_names=True, show_handles=True)

        # Vẽ đường giới hạn trên (min_y2)
        h, w = vis.shape[:2]
        cv2.line(vis, (0, min_y2), (w, min_y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"Upper Limit (min_y2 = {min_y2})",
            (12, max(100, min_y2 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 0, 255),
            2,
        )

        mode_str = "LINKED" if state["linked"] else "DETACHED"
        mode_color = (0, 255, 255) if state["linked"] else (0, 255, 120)
        bar_w = min(w - 20, 680)
        cv2.rectangle(vis, (10, 10), (10 + bar_w, 82), (0, 0, 0), -1)
        cv2.putText(
            vis,
            f"Lanes: {len(state['lanes'])} | Mode: {mode_str} ([s]) | Hover + [d]: Delete Lane",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44 if w < 600 else 0.50,
            mode_color,
            2,
        )
        cv2.putText(
            vis,
            "L-Drag dots: Reshape | R-Drag: Move | L-Click: Flip | [b] BG | [+/-] Reset | [ENTER] Save",
            (18, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39 if w < 600 else 0.44,
            (220, 220, 220),
            1,
        )

        cv2.imshow(win_name, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10, 32):  # Enter hoặc Space
            confirmed = True
            break
        elif key in (ord("q"), 27):  # q hoặc Esc
            break
        elif key == ord("b"):
            state["use_clean_bg"] = not state["use_clean_bg"]
        elif key == ord("s"):
            state["linked"] = not state["linked"]
            print(f"[LANE MODE] Chuyển sang chế độ: {'LINKED (Dính liền)' if state['linked'] else 'DETACHED (Tách rời)'}")
        elif key in (ord("d"), ord("x")):
            # Xóa làn mà con trỏ chuột đang nằm bên trong (giữ lại ít nhất 1 làn)
            if len(state["lanes"]) > 1:
                mx, my = state["mouse_pos"]
                for li, lane in enumerate(state["lanes"]):
                    poly = np.array(lane["polygon"], dtype=np.int32)
                    if cv2.pointPolygonTest(poly, (float(mx), float(my)), False) >= 0:
                        removed = state["lanes"].pop(li)
                        state["dragging"] = []
                        state["moving_lane"] = None
                        for idx, l in enumerate(state["lanes"]):
                            l["name"] = f"Lane {idx + 1}"
                        state["num_lanes"] = len(state["lanes"])
                        print(f"[LANE] Đã xóa {removed['name']} -> Còn {len(state['lanes'])} làn")
                        break
        elif key in (ord("+"), ord("=")):
            if state["num_lanes"] < 6:
                state["num_lanes"] += 1
                state["lanes"] = build_lanes_from_trajectories(
                    traj_points,
                    traj_vectors,
                    preview_frame.shape,
                    num_lanes=state["num_lanes"],
                    min_y2=min_y2,
                    bg_frame=bg_clean,
                )
        elif key in (ord("-"), ord("_")):
            if state["num_lanes"] > 1:
                state["num_lanes"] -= 1
                state["lanes"] = build_lanes_from_trajectories(
                    traj_points,
                    traj_vectors,
                    preview_frame.shape,
                    num_lanes=state["num_lanes"],
                    min_y2=min_y2,
                    bg_frame=bg_clean,
                )

    cv2.destroyWindow(win_name)
    return state["lanes"] if confirmed else None


def draw_hud(display, status_text, traffic_info):
    """Vẽ thanh trạng thái hiệu chuẩn và bảng HUD tình trạng giao thông thích ứng ngang/dọc."""
    h, w = display.shape[:2]

    # 1. Thanh trạng thái hiệu chuẩn góc trên trái
    top_w = min(w - 20, 580)
    cv2.rectangle(display, (10, 10), (10 + top_w, 40), (0, 0, 0), -1)
    cv2.putText(
        display,
        status_text,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50 if w < 600 else 0.56,
        (0, 255, 255),
        2,
    )

    # 2. Bảng HUD tình trạng giao thông (góc trên phải nếu video ngang, dưới thanh trên nếu video dọc)
    panel_w, panel_h = 250, 112
    if w >= 850:
        px, py = w - panel_w - 10, 10
    else:
        px, py = 10, 46

    overlay = display.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)
    cv2.rectangle(display, (px, py), (px + panel_w, py + panel_h), traffic_info["status_color"], 2)

    speed_str = f"{traffic_info['avg_speed']:.1f} km/h" if traffic_info["avg_speed"] is not None else "-- km/h"
    cv2.putText(
        display,
        f"STATUS: {traffic_info['status']}",
        (px + 10, py + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        traffic_info["status_color"],
        2,
    )
    cv2.putText(
        display,
        f"Vehicles: {traffic_info['active_vehicles']} | PCU: {traffic_info['pcu']:.1f}",
        (px + 10, py + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        display,
        f"Avg Speed: {speed_str}",
        (px + 10, py + 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
    )
    ww_color = (0, 80, 255) if traffic_info["total_wrong_way"] > 0 else (180, 180, 180)
    cv2.putText(
        display,
        f"Wrong-Way Alerts: {traffic_info['total_wrong_way']}",
        (px + 10, py + 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        ww_color,
        2 if traffic_info["total_wrong_way"] > 0 else 1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", "-v", type=str, default="data/sample_traffic.mp4")
    parser.add_argument("--recalib", action="store_true", help="Quét ngầm và chỉnh lại làn đường")
    parser.add_argument("--lanes", type=int, default=None, help="Ép dựng lại số làn mặc định (bỏ qua làn đã lưu)")
    parser.add_argument("--delay", type=int, default=1, help="Độ trễ hiển thị ms (tăng lên 30-60 để xem chậm)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Lỗi: Không mở được file {args.video}!")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    detector = VehicleDetector(model_path="yolov8n.pt", conf_threshold=0.35)
    video_name = os.path.basename(args.video)
    video_stem = os.path.splitext(video_name)[0]
    cfg = load_video_config(args.video)

    # Kiểm tra xem đã có cấu hình đầy đủ (lanes) chưa; nếu chưa hoặc có --recalib thì chạy quét ngầm
    needs_precalib = args.recalib or ("lanes" not in cfg) or (not cfg["lanes"])
    if needs_precalib:
        existing_alpha = cfg.get("alpha")
        pre = run_precalibration(args.video, detector, fps, existing_alpha=existing_alpha)
        if pre["preview_frame"] is None:
            print("Lỗi: Không đọc được khung hình từ video!")
            return

        # Nếu không truyền --lanes thì giữ lại làn đã chỉnh trước đó (nếu có)
        saved_lanes = cfg.get("lanes") if (args.lanes is None and cfg.get("lanes")) else None
        init_lanes = args.lanes if args.lanes is not None else 3

        lanes = select_lane_directions_ui(
            pre["preview_frame"],
            pre["median_bg"],
            pre["traj_points"],
            pre["traj_vectors"],
            init_lanes=init_lanes,
            existing_lanes=saved_lanes,
        )
        if lanes is None:
            print("Đã hủy thiết lập làn đường.")
            return

        updates = {
            "alpha": existing_alpha if existing_alpha is not None else pre["alpha"],
            "lanes": lanes,
        }
        if pre["slope"] is not None and pre["intercept"] is not None:
            updates["slope"] = round(pre["slope"], 8)
            updates["intercept"] = round(pre["intercept"], 6)

        save_video_config(args.video, updates)
        cfg = load_video_config(args.video)
        print(f"[SAVED] Đã lưu toàn bộ cấu hình hiệu chuẩn & {len(lanes)} làn cho {video_name}")

    # Bắt đầu chạy phân tích chính thức từ giây 0:00
    cap = cv2.VideoCapture(args.video)
    tracker = CustomVehicleTracker(max_disappeared=15, max_distance=80, history_len=30)
    stabilizer = VideoStabilizer(border_crop_ratio=0.04)
    speed_estimator = SpeedEstimator(fps=fps)
    analyzer = TrafficAnalyzer(fps=fps, lanes=cfg.get("lanes", []))

    if cfg.get("alpha") is not None:
        speed_estimator.set_alpha(cfg["alpha"])
    if cfg.get("slope") is not None and cfg.get("intercept") is not None:
        speed_estimator.set_regression(cfg["slope"], cfg["intercept"])

    print(f"Đang chạy {args.video} ({fps:.1f} FPS)")
    print("Phím tắt: [SPACE] Dừng/Chạy | [Click xe] Chọn & Lưu Alpha | [h] Ẩn/Hiện làn | [q] Thoát")

    win_name = "Project 1 - Traffic Analyst (Week 10)"
    cv2.namedWindow(win_name)

    state = {
        "tracked": {},
        "selected_id": None,
        "paused": False,
        "show_lanes": True,
    }

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        candidates = []
        for vid, info in state["tracked"].items():
            if info["disappeared"] > 0:
                continue
            x1, y1, x2, y2 = info["bbox"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                area = (x2 - x1) * (y2 - y1)
                candidates.append((area, vid, info["bbox"]))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            _, vid, bbox = candidates[0]
            alpha_deg, ratio = speed_estimator.set_manual_alpha_from_bbox(bbox)
            save_video_config(args.video, {"alpha": round(float(alpha_deg), 2)})
            state["selected_id"] = vid
            print(f"[SAVED ALPHA] ID:{vid} | h/w = {ratio:.2f} => Cập nhật Alpha = {alpha_deg:.1f} độ")

    cv2.setMouseCallback(win_name, on_mouse)

    current_frame = None
    current_speeds = {}
    current_traffic = {
        "active_vehicles": 0,
        "pcu": 0.0,
        "avg_speed": None,
        "status": "ANALYZING",
        "status_color": (200, 200, 200),
        "wrong_way_ids": set(),
        "total_wrong_way": 0,
    }

    while True:
        if not state["paused"] or current_frame is None:
            ret, raw_frame = cap.read()
            if not ret:
                break

            raw_frame = resize_if_needed(raw_frame, max_width=1280, max_height=720)
            current_frame = stabilizer.stabilize(raw_frame)

            detections = detector.detect(current_frame, min_y2=220)
            state["tracked"] = tracker.update(detections)
            current_speeds = speed_estimator.update(state["tracked"], current_frame.shape)
            current_traffic = analyzer.update(state["tracked"], current_speeds)

        display = current_frame.copy()

        if state["show_lanes"]:
            draw_lanes_overlay(display, analyzer.lanes, alpha_fill=0.14, show_names=True)

        wrong_way_ids = current_traffic["wrong_way_ids"]

        for vid, info in state["tracked"].items():
            if info["disappeared"] > 0:
                continue

            x1, y1, x2, y2 = info["bbox"]
            cls_id = info["class_id"]
            v_type = VEHICLE_CLASSES.get(cls_id, "Vehicle")
            is_wrong = vid in wrong_way_ids

            if is_wrong:
                color = (0, 0, 255)
            elif vid == state["selected_id"]:
                color = (0, 255, 0)
            else:
                color = COLORS.get(cls_id, (0, 255, 0))

            if vid in current_speeds:
                label = f"ID:{vid} {v_type} | {current_speeds[vid]:.1f} km/h"
            else:
                label = f"ID:{vid} {v_type}"
            if is_wrong:
                label = f"WRONG WAY | {label}"

            thickness_box = 3 if (is_wrong or vid == state["selected_id"]) else 2
            cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness_box)
            cv2.putText(
                display,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )

            pts = list(info["trajectory"])
            for i in range(1, len(pts)):
                thickness = int(np.sqrt(30 / float(len(pts) - i + 1)) * 1.5)
                cv2.line(display, pts[i - 1], pts[i], color, max(1, thickness))

        status_text = speed_estimator.get_status_text()
        if state["paused"]:
            status_text += " | [PAUSED]"
        draw_hud(display, status_text, current_traffic)

        # Tự động lưu ảnh bằng chứng nếu phát hiện xe ngược chiều mới
        for vid in wrong_way_ids:
            saved_path = analyzer.save_violation_snapshot(display, vid, video_stem)
            if saved_path:
                print(f"[VIOLATION] Phát hiện xe ngược chiều ID:{vid} -> Đã lưu ảnh: {saved_path}")

        cv2.imshow(win_name, display)
        wait_ms = 30 if state["paused"] else max(1, args.delay)
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            state["paused"] = not state["paused"]
        elif key == ord("h"):
            state["show_lanes"] = not state["show_lanes"]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
