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
    add_adjacent_lane,
    build_lanes_from_trajectories,
    build_paint_mask,
    draw_lanes_overlay,
    recompute_lane_direction,
    snap_point_to_paint,
    split_lane_polygon,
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


def _compute_masked_median_bg(bg_samples, bg_masks, fallback_frame):
    """
    Tính ảnh nền sạch bằng trung vị có loại bỏ pixel thuộc bounding box xe đang chạy,
    giúp xóa sạch bóng mờ kể cả khi đường đông hoặc xe dừng đèn đỏ.
    """
    if len(bg_samples) < 3:
        return fallback_frame

    stack = np.stack(bg_samples, axis=0).astype(np.float32)  # (N, H, W, 3)
    raw_median = np.median(stack, axis=0).astype(np.uint8)
    if not bg_masks or len(bg_masks) != len(bg_samples):
        return raw_median

    mask_stack = np.stack(bg_masks, axis=0)  # True = không có xe
    valid_counts = np.sum(mask_stack, axis=0)  # (H, W)

    # Dùng masked nanmedian cho các vùng có ít nhất 2 frame trống xe
    masked = stack.copy()
    masked[~mask_stack] = np.nan
    with np.errstate(all="ignore"):
        clean = np.nanmedian(masked, axis=0)

    use_clean = (valid_counts >= 2) & (~np.isnan(clean[:, :, 0]))
    result = raw_median.copy()
    result[use_clean] = np.clip(clean[use_clean], 0, 255).astype(np.uint8)
    return result


def run_precalibration(
    video_path,
    detector,
    fps,
    existing_alpha=None,
    max_scan_frames=220,
    min_y2=220,
    progress_cb=None,
    stop_event=None,
):
    """Quét ngầm để gom mẫu hồi quy S_x(y), tạo nền sạch xóa xe và thu quỹ đạo dựng làn."""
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
    bg_masks = []
    preview_frame = None
    step_vec = max(5, int(round(fps * 0.3)))
    bg_stride = max(1, scan_limit // 26)

    for idx in range(scan_limit):
        if stop_event is not None and stop_event.is_set():
            break
        ret, raw_frame = cap.read()
        if not ret:
            break
        raw_frame = resize_if_needed(raw_frame, max_width=1280, max_height=720)
        frame = stabilizer.stabilize(raw_frame)

        if idx == min(30, scan_limit // 2):
            preview_frame = frame.copy()

        detections = detector.detect(frame, min_y2=min_y2)

        if idx % bg_stride == 0:
            bg_samples.append(frame.copy())
            fh, fw = frame.shape[:2]
            free_mask = np.ones((fh, fw), dtype=bool)
            for det in detections:
                x1, y1, x2, y2 = det[:4]
                pad = 6
                free_mask[max(0, y1 - pad) : min(fh, y2 + pad), max(0, x1 - pad) : min(fw, x2 + pad)] = False
            bg_masks.append(free_mask)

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

        if progress_cb is not None and ((idx + 1) % 5 == 0 or idx + 1 == scan_limit):
            progress_cb(idx + 1, scan_limit, len(traj_points))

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

    median_bg = _compute_masked_median_bg(bg_samples, bg_masks, preview_frame)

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
    """
    Trình chỉnh sửa & kẻ làn 100% THUẦN CHUỘT (Zero-Keyboard Lane Studio):
    - Thanh công cụ nút bấm trực quan ngay phía trên cửa sổ (Lưu, Hủy, Undo, Vẽ làn mới 4-click,
      Thêm làn, Chia đôi làn, Xóa làn, Đảo chiều, Hít vạch sơn, Chế độ Dính/Tách, Đổi nền, Auto +/-).
    - Chế độ 'Draw 4-Pt': chỉ cần click lần lượt 4 góc trên mặt đường để tự kẻ 1 làn mới!
    - Vẫn tương thích đầy đủ các phím tắt cũ cho người quen dùng phím.
    """
    win_name = "Lane Studio - Pure Mouse Click Controls"
    cv2.namedWindow(win_name)

    bg_clean = median_bg if median_bg is not None else preview_frame
    h_img, w_img = preview_frame.shape[:2]
    paint_mask = build_paint_mask(bg_clean, min_y2, h_img)

    if existing_lanes:
        initial_lanes = copy.deepcopy(existing_lanes)
        initial_count = len(initial_lanes)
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

    # Khung toolbar riêng biệt ở phía trên ảnh để không che mất bất kỳ phần nào của video!
    toolbar_h = 98
    canvas_w = max(w_img, 920)
    pad_left = (canvas_w - w_img) // 2

    state = {
        "num_lanes": initial_count,
        "use_clean_bg": True,
        "show_paint": False,
        "linked": True,
        "magnet_snap": True,
        "tool": "edit",  # 'edit' | 'draw' | 'split' | 'delete'
        "draw_pts": [],  # Các đỉnh đang click dở trong chế độ 'draw' (4-click kẻ làn mới)
        "dragging": [],
        "moving_lane": None,
        "mouse_pos": (0, 0),
        "mouse_canvas": (0, 0),
        "hover_lane": None,
        "hover_btn": None,
        "lanes": initial_lanes,
        "undo_stack": [],
        "confirmed": None,  # True = Lưu, False = Hủy
        "toast": "Dung chuot click cac nut tren thanh cong cu hoac keo tha truc tiep tren anh",
    }

    def push_undo():
        state["undo_stack"].append(copy.deepcopy(state["lanes"]))
        if len(state["undo_stack"]) > 35:
            state["undo_stack"].pop(0)

    def rename_all():
        for idx, l in enumerate(state["lanes"]):
            l["name"] = f"Lane {idx + 1}"
        state["num_lanes"] = len(state["lanes"])

    def order_quad_points(pts4):
        """Sắp xếp 4 điểm click bất kỳ thành chuẩn [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
        arr = sorted([list(p) for p in pts4], key=lambda p: p[1])
        top2 = sorted(arr[:2], key=lambda p: p[0])
        bot2 = sorted(arr[2:], key=lambda p: p[0])
        return [top2[0], top2[1], bot2[1], bot2[0]]

    def build_buttons():
        """Định nghĩa danh sách các nút bấm trên thanh Toolbar 2 hàng."""
        btns = []
        # Hàng 1: Các công cụ thao tác làn chính + Lưu / Hủy
        r1_y1, r1_y2 = 8, 46
        row1_defs = [
            ("tool_edit", "Select / Drag", 122),
            ("tool_draw", "+ Draw 4-Click", 132),
            ("add_lane", "+ Add Adjacent", 128),
            ("tool_split", "Split Lane", 104),
            ("tool_delete", "Delete Lane", 110),
            ("undo", f"Undo ({len(state['undo_stack'])})", 96),
        ]
        cx = 10
        for bid, label, bw in row1_defs:
            btns.append({"id": bid, "label": label, "rect": (cx, r1_y1, cx + bw, r1_y2)})
            cx += bw + 6

        # Cụm nút Cancel & Save cố định góc trên bên phải
        save_w, cancel_w = 112, 86
        sx2 = canvas_w - 10
        sx1 = sx2 - save_w
        cx2 = sx1 - 6
        cx1 = cx2 - cancel_w
        btns.append({"id": "cancel", "label": "Cancel", "rect": (cx1, r1_y1, cx2, r1_y2)})
        btns.append({"id": "save", "label": "SAVE LANES", "rect": (sx1, r1_y1, sx2, r1_y2)})

        # Hàng 2: Tùy chọn hít vạch sơn, dính cạnh, xem vạch sơn, nền sạch & Auto +/-
        r2_y1, r2_y2 = 54, 88
        row2_defs = [
            ("toggle_snap", f"Snap: {'ON' if state['magnet_snap'] else 'OFF'}", 106),
            ("toggle_link", f"Edges: {'LINKED' if state['linked'] else 'FREE'}", 134),
            ("toggle_paint", f"Paint Mask: {'ON' if state['show_paint'] else 'OFF'}", 142),
            ("toggle_bg", f"Clean BG: {'ON' if state['use_clean_bg'] else 'OFF'}", 132),
            ("auto_minus", "Auto -1 Lane", 114),
            ("auto_plus", "Auto +1 Lane", 114),
            ("clear_all", "Clear All", 92),
        ]
        cx = 10
        for bid, label, bw in row2_defs:
            btns.append({"id": bid, "label": label, "rect": (cx, r2_y1, cx + bw, r2_y2)})
            cx += bw + 6

        return btns

    def trigger_button(bid):
        if bid == "tool_edit":
            state["tool"] = "edit"
            state["draw_pts"].clear()
            state["toast"] = "Che do Chinh sua: Keo cham vang de chinh goc | Click giua lan de dao chieu | Chuot phai keo ca lan"
        elif bid == "tool_draw":
            state["tool"] = "draw"
            state["draw_pts"].clear()
            state["toast"] = "Che do Ve lan moi: Click lan luot 4 diem goc tren mat duong de tao 1 lan moi (Chuot phai de huy diem)"
        elif bid == "tool_split":
            state["tool"] = "split" if state["tool"] != "split" else "edit"
            state["draw_pts"].clear()
            state["toast"] = (
                "Che do Chia doi: Click vao bat ky lan nao tren anh de chia doi lan do"
                if state["tool"] == "split"
                else "Da quay ve che do Chinh sua"
            )
        elif bid == "tool_delete":
            state["tool"] = "delete" if state["tool"] != "delete" else "edit"
            state["draw_pts"].clear()
            state["toast"] = (
                "Che do Xoa lan: Click vao lan muon xoa tren anh"
                if state["tool"] == "delete"
                else "Da quay ve che do Chinh sua"
            )
        elif bid == "add_lane":
            if len(state["lanes"]) < 8:
                push_undo()
                state["lanes"] = add_adjacent_lane(state["lanes"], preview_frame.shape, min_y2=min_y2)
                rename_all()
                state["tool"] = "edit"
                state["toast"] = f"Da them 1 lan ke ben -> Tong {len(state['lanes'])} lan"
        elif bid == "undo":
            if state["undo_stack"]:
                state["lanes"] = state["undo_stack"].pop()
                rename_all()
                state["draw_pts"].clear()
                state["toast"] = f"Da hoan tac (Undo) -> Hien co {len(state['lanes'])} lan"
        elif bid == "toggle_snap":
            state["magnet_snap"] = not state["magnet_snap"]
            state["toast"] = f"Che do Hit tu dong vao vach son: {'BAT' if state['magnet_snap'] else 'TAT'}"
        elif bid == "toggle_link":
            state["linked"] = not state["linked"]
            state["toast"] = f"Che do Dinh canh chung giua 2 lan: {'DINH LIEN' if state['linked'] else 'TACH ROI'}"
        elif bid == "toggle_paint":
            state["show_paint"] = not state["show_paint"]
        elif bid == "toggle_bg":
            state["use_clean_bg"] = not state["use_clean_bg"]
        elif bid == "auto_plus":
            target = min(8, max(1, len(state["lanes"]) + 1))
            push_undo()
            state["lanes"] = build_lanes_from_trajectories(
                traj_points, traj_vectors, preview_frame.shape, num_lanes=target, min_y2=min_y2, bg_frame=bg_clean
            )
            rename_all()
            state["tool"] = "edit"
            state["toast"] = f"Da tu dong dung lai {len(state['lanes'])} lan"
        elif bid == "auto_minus":
            if len(state["lanes"]) > 1:
                target = max(1, len(state["lanes"]) - 1)
                push_undo()
                state["lanes"] = build_lanes_from_trajectories(
                    traj_points, traj_vectors, preview_frame.shape, num_lanes=target, min_y2=min_y2, bg_frame=bg_clean
                )
                rename_all()
                state["tool"] = "edit"
                state["toast"] = f"Da tu dong dung lai {len(state['lanes'])} lan"
        elif bid == "clear_all":
            if state["lanes"]:
                push_undo()
                state["lanes"] = []
                state["num_lanes"] = 0
                state["tool"] = "draw"
                state["draw_pts"].clear()
                state["toast"] = "Da xoa trang! Hay click 4 diem tren mat duong de tu ke lan moi"
        elif bid == "save":
            if len(state["lanes"]) == 0:
                state["toast"] = "Can it nhat 1 lan duong truoc khi Luu! Hay bam '+ Add Adjacent' hoac click 4 diem de ve"
            else:
                state["confirmed"] = True
        elif bid == "cancel":
            state["confirmed"] = False

    def update_hover_lane(ix, iy):
        state["hover_lane"] = None
        if iy < 0 or ix < 0 or ix >= w_img or iy >= h_img:
            return
        for li, lane in enumerate(state["lanes"]):
            poly = np.asarray(lane["polygon"], dtype=np.int32)
            if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                state["hover_lane"] = li
                break

    def on_mouse(event, cx, cy, flags, param):
        state["mouse_canvas"] = (cx, cy)
        ix = cx - pad_left
        iy = cy - toolbar_h
        state["mouse_pos"] = (ix, iy)

        # Kiểm tra hover trên nút bấm Toolbar
        buttons = build_buttons()
        state["hover_btn"] = None
        if cy < toolbar_h:
            for b in buttons:
                x1, y1, x2, y2 = b["rect"]
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    state["hover_btn"] = b["id"]
                    break

        # 1. Xử lý click vào thanh Toolbar phía trên
        if event == cv2.EVENT_LBUTTONDOWN and cy < toolbar_h:
            if state["hover_btn"] is not None:
                trigger_button(state["hover_btn"])
            return

        # Bỏ qua nếu click ra ngoài vùng khung hình video
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            if ix < 0 or ix >= w_img or iy < 0 or iy >= h_img:
                return

        # 2. Chế độ VẼ LÀN BẰNG 4 CLICK ('draw')
        if state["tool"] == "draw":
            if event == cv2.EVENT_LBUTTONDOWN:
                px = max(0, min(w_img - 1, ix))
                py = max(min_y2, min(h_img - 1, iy))
                if state["magnet_snap"] and paint_mask is not None and 4 < px < w_img - 5:
                    px, py = snap_point_to_paint(px, py, paint_mask, search_radius=16)
                state["draw_pts"].append([px, py])
                rem = 4 - len(state["draw_pts"])
                if rem > 0:
                    state["toast"] = f"Da chon {len(state['draw_pts'])}/4 goc -> Click them {rem} goc nua (Chuot phai de bo diem vua chon)"
                else:
                    push_undo()
                    quad = order_quad_points(state["draw_pts"])
                    new_lane = {
                        "name": f"Lane {len(state['lanes']) + 1}",
                        "polygon": quad,
                        "direction": [0.0, 1.0],
                    }
                    recompute_lane_direction(new_lane)
                    state["lanes"].append(new_lane)
                    rename_all()
                    state["draw_pts"].clear()
                    state["toast"] = f"Da tao xong {new_lane['name']}! Tiep tuc click 4 diem de ve lan tiep theo, hoac chon 'Select / Drag'"
                return
            elif event == cv2.EVENT_RBUTTONDOWN:
                if state["draw_pts"]:
                    state["draw_pts"].pop()
                    state["toast"] = f"Da bo 1 diem -> Con {len(state['draw_pts'])}/4 diem"
                else:
                    state["tool"] = "edit"
                    state["toast"] = "Da thoat che do Ve 4 diem -> Quay ve Select / Drag"
                return

        # 3. Chế độ CLICK ĐỂ CHIA ĐÔI LÀN ('split')
        if state["tool"] == "split" and event == cv2.EVENT_LBUTTONDOWN:
            if len(state["lanes"]) >= 8:
                state["toast"] = "Da dat toi da 8 lan!"
                return
            for li, lane in enumerate(state["lanes"]):
                poly = np.asarray(lane["polygon"], dtype=np.int32)
                if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                    push_undo()
                    la, lb = split_lane_polygon(lane)
                    state["lanes"][li : li + 1] = [la, lb]
                    rename_all()
                    update_hover_lane(ix, iy)
                    state["toast"] = f"Da chia doi lan -> Tong {len(state['lanes'])} lan (Click lan khac de chia tiep hoac chon Select / Drag)"
                    return
            return

        # 4. Chế độ CLICK ĐỂ XÓA LÀN ('delete')
        if state["tool"] == "delete" and event == cv2.EVENT_LBUTTONDOWN:
            for li, lane in enumerate(state["lanes"]):
                poly = np.asarray(lane["polygon"], dtype=np.int32)
                if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                    push_undo()
                    removed = state["lanes"].pop(li)
                    rename_all()
                    update_hover_lane(ix, iy)
                    state["toast"] = f"Da xoa {removed['name']} -> Con {len(state['lanes'])} lan"
                    return
            return

        # 5. Chế độ CHỈNH SỬA MẶC ĐỊNH ('edit'): Kéo đỉnh / Double-click chia đôi / Click đảo chiều / Chuột phải kéo cả làn
        if event == cv2.EVENT_LBUTTONDBLCLK:
            if len(state["lanes"]) < 8:
                for li, lane in enumerate(state["lanes"]):
                    poly = np.asarray(lane["polygon"], dtype=np.int32)
                    if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                        push_undo()
                        la, lb = split_lane_polygon(lane)
                        state["lanes"][li : li + 1] = [la, lb]
                        rename_all()
                        update_hover_lane(ix, iy)
                        state["toast"] = f"Double-click: Da chia doi lan -> Tong {len(state['lanes'])} lan"
                        return

        elif event == cv2.EVENT_LBUTTONDOWN:
            hits = []
            for li, lane in enumerate(state["lanes"]):
                for pi, pt in enumerate(lane["polygon"]):
                    if (pt[0] - ix) ** 2 + (pt[1] - iy) ** 2 <= 15 ** 2:
                        hits.append((li, pi))
            if hits:
                push_undo()
                state["dragging"] = hits if state["linked"] else [hits[0]]
                return

            # Click trái vào giữa làn để đảo chiều mũi tên
            for lane in state["lanes"]:
                poly = np.asarray(lane["polygon"], dtype=np.int32)
                if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                    push_undo()
                    vx, vy = lane["direction"]
                    lane["direction"] = [round(-vx, 4), round(-vy, 4)]
                    state["toast"] = f"Da dao chieu mui ten cua {lane['name']}"
                    break

        elif event == cv2.EVENT_RBUTTONDOWN:
            for li, lane in enumerate(state["lanes"]):
                poly = np.asarray(lane["polygon"], dtype=np.int32)
                if len(poly) >= 3 and cv2.pointPolygonTest(poly, (float(ix), float(iy)), False) >= 0:
                    push_undo()
                    state["moving_lane"] = [li, ix, iy]
                    state["toast"] = f"Dang di chuyen ca {lane['name']}..."
                    break

        elif event == cv2.EVENT_MOUSEMOVE:
            if state["dragging"]:
                nx = max(0, min(w_img - 1, ix))
                ny = max(min_y2, min(h_img - 1, iy))
                if state["magnet_snap"] and paint_mask is not None and 4 < nx < w_img - 5:
                    nx, ny = snap_point_to_paint(nx, ny, paint_mask, search_radius=16)
                touched_lanes = set()
                for li, pi in state["dragging"]:
                    state["lanes"][li]["polygon"][pi] = [nx, ny]
                    touched_lanes.add(li)
                for li in touched_lanes:
                    recompute_lane_direction(state["lanes"][li])

            elif state["moving_lane"] is not None:
                li, lx, ly = state["moving_lane"]
                dx, dy = ix - lx, iy - ly
                poly = state["lanes"][li]["polygon"]

                min_x = min(p[0] for p in poly)
                max_x = max(p[0] for p in poly)
                min_y = min(p[1] for p in poly)
                max_y = max(p[1] for p in poly)

                dx = max(-min_x, min((w_img - 1) - max_x, dx))
                dy = max(min_y2 - min_y, min((h_img - 1) - max_y, dy))

                for pt in poly:
                    pt[0] += dx
                    pt[1] += dy
                state["moving_lane"] = [li, ix, iy]
            else:
                update_hover_lane(ix, iy)

        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = []
        elif event == cv2.EVENT_RBUTTONUP:
            state["moving_lane"] = None

    cv2.setMouseCallback(win_name, on_mouse)

    while state["confirmed"] is None:
        base_img = bg_clean if state["use_clean_bg"] else preview_frame
        vis = base_img.copy()

        if state["show_paint"] and paint_mask is not None:
            tint = np.zeros_like(vis)
            tint[:, :, 1] = paint_mask
            tint[:, :, 2] = paint_mask
            vis = cv2.addWeighted(vis, 0.82, tint, 0.45, 0)

        draw_lanes_overlay(
            vis,
            state["lanes"],
            alpha_fill=0.22,
            show_names=True,
            show_handles=True,
            hover_lane_idx=state["hover_lane"],
            active_handle=set(state["dragging"]) if state["dragging"] else None,
        )

        # Vẽ đường giới hạn chân trời min_y2
        cv2.line(vis, (0, min_y2), (w_img, min_y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"Upper Horizon (min_y2 = {min_y2})",
            (12, max(24, min_y2 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (60, 70, 255),
            2,
            cv2.LINE_AA,
        )

        # Vẽ preview trực tiếp các điểm đang click dở ở chế độ Draw 4-Click
        if state["tool"] == "draw":
            dpts = state["draw_pts"]
            mx, my = state["mouse_pos"]
            if 0 <= mx < w_img and 0 <= my < h_img:
                cv2.circle(vis, (mx, max(min_y2, my)), 6, (0, 255, 255), 2, cv2.LINE_AA)
            for idx_p, pt in enumerate(dpts):
                cv2.circle(vis, (pt[0], pt[1]), 8, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, (pt[0], pt[1]), 6, (0, 220, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"P{idx_p + 1}",
                    (pt[0] + 9, pt[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if idx_p > 0:
                    cv2.line(vis, tuple(dpts[idx_p - 1]), tuple(pt), (0, 230, 255), 2, cv2.LINE_AA)
            if len(dpts) > 0 and 0 <= mx < w_img and 0 <= my < h_img:
                cv2.line(vis, tuple(dpts[-1]), (mx, max(min_y2, my)), (140, 255, 255), 1, cv2.LINE_AA)

        # Ghép khung Toolbar phía trên + Ảnh video + Thanh hướng dẫn trạng thái phía dưới
        footer_h = 32
        full_canvas = np.full((toolbar_h + h_img + footer_h, canvas_w, 3), (22, 27, 34), dtype=np.uint8)
        full_canvas[toolbar_h : toolbar_h + h_img, pad_left : pad_left + w_img] = vis
        cv2.line(full_canvas, (0, toolbar_h - 1), (canvas_w, toolbar_h - 1), (55, 65, 80), 1)

        # Render các nút bấm trên Toolbar
        buttons = build_buttons()
        active_tool_map = {
            "tool_edit": state["tool"] == "edit",
            "tool_draw": state["tool"] == "draw",
            "tool_split": state["tool"] == "split",
            "tool_delete": state["tool"] == "delete",
            "toggle_snap": state["magnet_snap"],
            "toggle_link": state["linked"],
            "toggle_paint": state["show_paint"],
            "toggle_bg": state["use_clean_bg"],
        }

        for b in buttons:
            bid = b["id"]
            x1, y1, x2, y2 = b["rect"]
            is_hover = state["hover_btn"] == bid
            is_on = active_tool_map.get(bid, False)

            if bid == "save":
                bg_c = (65, 175, 55) if is_hover else (46, 145, 42)
                border_c = (120, 235, 110)
            elif bid == "cancel":
                bg_c = (65, 70, 155) if is_hover else (45, 50, 115)
                border_c = (100, 110, 210)
            elif bid == "tool_delete" and is_on:
                bg_c = (45, 55, 185)
                border_c = (90, 110, 255)
            elif is_on:
                bg_c = (175, 105, 25) if is_hover else (150, 88, 18)
                border_c = (255, 185, 75)
            else:
                bg_c = (56, 66, 82) if is_hover else (38, 45, 56)
                border_c = (95, 110, 130) if is_hover else (62, 72, 88)

            cv2.rectangle(full_canvas, (x1, y1), (x2, y2), bg_c, -1)
            cv2.rectangle(full_canvas, (x1, y1), (x2, y2), border_c, 2 if is_on else 1)

            font = cv2.FONT_HERSHEY_SIMPLEX
            f_sc = 0.43
            thick = 2 if bid == "save" else 1
            (tw, th), _ = cv2.getTextSize(b["label"], font, f_sc, thick)
            tx = x1 + max(4, (x2 - x1 - tw) // 2)
            ty = y1 + (y2 - y1 + th) // 2
            cv2.putText(full_canvas, b["label"], (tx, ty), font, f_sc, (248, 250, 252), thick, cv2.LINE_AA)

        # Thanh hướng dẫn trạng thái dưới đáy
        fy0 = toolbar_h + h_img
        cv2.rectangle(full_canvas, (0, fy0), (canvas_w, fy0 + footer_h), (16, 20, 26), -1)
        status_line = f"[Lanes: {len(state['lanes'])}]  {state['toast']}"
        cv2.putText(
            full_canvas,
            status_line,
            (14, fy0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (140, 225, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(win_name, full_canvas)
        key = cv2.waitKey(20) & 0xFF
        # Vẫn hỗ trợ phím tắt song song nếu người dùng bấm phím
        if key in (13, 10):
            trigger_button("save")
        elif key in (ord("q"), 27):
            trigger_button("cancel")
        elif key == ord("z"):
            trigger_button("undo")
        elif key == ord("a"):
            trigger_button("add_lane")
        elif key == ord("b"):
            trigger_button("toggle_bg")
        elif key == ord("p"):
            trigger_button("toggle_paint")
        elif key == ord("m"):
            trigger_button("toggle_snap")
        elif key == ord("s"):
            trigger_button("toggle_link")

        # Nếu người dùng bấm nút X đóng cửa sổ OpenCV thì coi như Hủy
        try:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                state["confirmed"] = False
                break
        except cv2.error:
            state["confirmed"] = False
            break

    try:
        cv2.destroyWindow(win_name)
    except cv2.error:
        pass
    return state["lanes"] if state["confirmed"] else None


def draw_hud(display, status_text, traffic_info):
    """Vẽ thanh trạng thái hiệu chuẩn và bảng HUD tình trạng giao thông thích ứng ngang/dọc."""
    h, w = display.shape[:2]

    top_w = min(w - 20, 580)
    top_roi = display[10:40, 10 : 10 + top_w]
    if top_roi.size > 0:
        dark = np.zeros_like(top_roi)
        cv2.addWeighted(dark, 0.72, top_roi, 0.28, 0, top_roi)
    cv2.putText(
        display,
        status_text,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50 if w < 600 else 0.56,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    panel_w, panel_h = 255, 114
    if w >= 850:
        px, py = w - panel_w - 10, 10
    else:
        px, py = 10, 46

    hud_roi = display[py : py + panel_h, px : px + panel_w]
    if hud_roi.size > 0:
        dark = np.full_like(hud_roi, 15)
        cv2.addWeighted(dark, 0.75, hud_roi, 0.25, 0, hud_roi)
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
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"Vehicles: {traffic_info['active_vehicles']} | PCU: {traffic_info['pcu']:.1f}",
        (px + 10, py + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"Avg Speed: {speed_str}",
        (px + 10, py + 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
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
        cv2.LINE_AA,
    )


def render_analyzed_frame(
    frame,
    tracked,
    speeds,
    traffic_info,
    lanes,
    status_text,
    show_lanes=True,
    selected_id=None,
):
    """Hàm render dùng chung cho cả CLI (main.py) và Giao diện Demo (demo_app.py)."""
    display = frame.copy()

    if show_lanes:
        draw_lanes_overlay(
            display,
            lanes,
            alpha_fill=0.14,
            show_names=True,
            show_handles=False,
            lane_stats=traffic_info.get("lane_stats"),
        )

    wrong_way_ids = traffic_info["wrong_way_ids"]

    for vid, info in tracked.items():
        if info["disappeared"] > 0:
            continue

        x1, y1, x2, y2 = info["bbox"]
        cls_id = info["class_id"]
        v_type = VEHICLE_CLASSES.get(cls_id, "Vehicle")
        is_wrong = vid in wrong_way_ids

        if is_wrong:
            color = (0, 0, 255)
        elif vid == selected_id:
            color = (0, 255, 0)
        else:
            color = COLORS.get(cls_id, (0, 255, 0))

        if vid in speeds:
            label = f"ID:{vid} {v_type} | {speeds[vid]:.1f} km/h"
        else:
            label = f"ID:{vid} {v_type}"
        if is_wrong:
            label = f"WRONG WAY | {label}"

        thickness_box = 3 if (is_wrong or vid == selected_id) else 2
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness_box)
        cv2.putText(
            display,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )

        pts = list(info["trajectory"])
        for i in range(1, len(pts)):
            thickness = int(np.sqrt(30 / float(len(pts) - i + 1)) * 1.5)
            cv2.line(display, pts[i - 1], pts[i], color, max(1, thickness), cv2.LINE_AA)

    draw_hud(display, status_text, traffic_info)
    return display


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

    needs_precalib = args.recalib or ("lanes" not in cfg) or (not cfg["lanes"])
    if needs_precalib:
        existing_alpha = cfg.get("alpha")
        pre = run_precalibration(args.video, detector, fps, existing_alpha=existing_alpha)
        if pre["preview_frame"] is None:
            print("Lỗi: Không đọc được khung hình từ video!")
            return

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
    print("Phím tắt: [SPACE] Dừng/Chạy | [Click xe] Chọn & Lưu Alpha | [e] Chỉnh lại làn | [h] Ẩn/Hiện làn | [q] Thoát")

    win_name = "Project 1 - Traffic Analyst"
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
        "lane_stats": {},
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

        status_text = speed_estimator.get_status_text()
        if state["paused"]:
            status_text += " | [PAUSED]"

        display = render_analyzed_frame(
            current_frame,
            state["tracked"],
            current_speeds,
            current_traffic,
            analyzer.lanes,
            status_text,
            show_lanes=state["show_lanes"],
            selected_id=state["selected_id"],
        )

        for vid in current_traffic["wrong_way_ids"]:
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
        elif key == ord("e") and current_frame is not None:
            new_lanes = select_lane_directions_ui(
                current_frame,
                current_frame,
                [],
                [],
                init_lanes=max(1, len(analyzer.lanes)),
                existing_lanes=analyzer.lanes,
            )
            if new_lanes is not None:
                analyzer.set_lanes(new_lanes)
                save_video_config(args.video, {"lanes": new_lanes})
                # Khởi động chạy lại video từ đầu (giây 0:00) sau khi bấm Save
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                tracker = CustomVehicleTracker(max_disappeared=15, max_distance=80, history_len=30)
                stabilizer = VideoStabilizer(border_crop_ratio=0.04)
                speed_estimator = SpeedEstimator(fps=fps)
                current_cfg = load_video_config(args.video)
                if current_cfg.get("alpha") is not None:
                    speed_estimator.set_alpha(current_cfg["alpha"])
                if current_cfg.get("slope") is not None and current_cfg.get("intercept") is not None:
                    speed_estimator.set_regression(current_cfg["slope"], current_cfg["intercept"])
                analyzer = TrafficAnalyzer(fps=fps, lanes=new_lanes)
                state["tracked"] = {}
                state["selected_id"] = None
                state["paused"] = False
                current_frame = None
                print(f"[SAVED] Đã lưu {len(new_lanes)} làn và phát lại {video_name} từ đầu!")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
