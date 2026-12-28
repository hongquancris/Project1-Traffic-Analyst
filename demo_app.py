import glob
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from core.detector import VehicleDetector
from core.tracker import CustomVehicleTracker
from core.stabilizer import VideoStabilizer
from core.speed_estimator import SpeedEstimator
from core.traffic_analyzer import TrafficAnalyzer, build_lanes_from_trajectories
from main import (
    load_video_config,
    render_analyzed_frame,
    resize_if_needed,
    run_precalibration,
    save_video_config,
    select_lane_directions_ui,
)


VIDEO_EXTENSIONS = ("*.mp4", "*.avi", "*.mov", "*.mkv")

THEME = {
    "bg_root": "#0d1117",
    "bg_sidebar": "#161b22",
    "bg_card": "#1f2630",
    "bg_card_hover": "#283240",
    "bg_card_active": "#1e3a5f",
    "border_active": "#388bfd",
    "bg_stage": "#090c10",
    "text_primary": "#f0f6fc",
    "text_secondary": "#8b949e",
    "accent": "#2f81f7",
    "accent_hover": "#58a6ff",
    "green": "#238636",
    "amber": "#d29922",
    "red": "#f85149",
}


def discover_videos(data_dir="data"):
    """Quét toàn bộ danh sách video hiện có trong thư mục data/ kèm thông số & ảnh thumbnail."""
    files = []
    for ext in VIDEO_EXTENSIONS:
        files.extend(glob.glob(os.path.join(data_dir, ext)))
    files = sorted(set(files), key=lambda p: os.path.basename(p).lower())

    videos = []
    for path in files:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frames / fps if fps > 0 else 0.0

        # Đọc frame thứ 10 (hoặc frame 0) làm thumbnail
        if frames > 12:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
        ret, frame = cap.read()
        cap.release()

        thumb_rgb = None
        if ret and frame is not None:
            th, tw = 58, 96
            fh, fw = frame.shape[:2]
            scale = max(tw / float(fw), th / float(fh))
            resized = cv2.resize(frame, (int(fw * scale), int(fh * scale)), interpolation=cv2.INTER_AREA)
            y0 = max(0, (resized.shape[0] - th) // 2)
            x0 = max(0, (resized.shape[1] - tw) // 2)
            crop = resized[y0 : y0 + th, x0 : x0 + tw]
            thumb_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        cfg = load_video_config(path)
        lanes = cfg.get("lanes", [])
        videos.append({
            "path": path,
            "name": os.path.basename(path),
            "width": w,
            "height": h,
            "fps": fps,
            "frames": frames,
            "duration": duration,
            "num_lanes": len(lanes),
            "calibrated": len(lanes) > 0,
            "thumb_rgb": thumb_rgb,
        })
    return videos


class TrafficDemoApp:
    def __init__(self, root, data_dir="data"):
        self.root = root
        self.data_dir = data_dir
        self.root.title("HUST Project 1 - Traffic Analyst Live Demo")
        self.root.geometry("1420x840")
        self.root.minsize(1060, 660)
        self.root.configure(bg=THEME["bg_root"])

        self.detector = None
        self.detector_lock = threading.Lock()

        self.videos = []
        self.card_widgets = {}
        self.thumb_refs = {}

        self.active_video_path = None
        self.session_id = 0
        self.worker_thread = None
        self.worker_stop_event = None
        self.pause_event = threading.Event()
        self.show_lanes_var = tk.BooleanVar(value=True)
        self.frame_queue = queue.Queue(maxsize=2)
        self.action_queue = queue.Queue()

        self.current_photo = None
        self.last_raw_frame = None
        self.last_frame_size = (1280, 720)
        self.last_scale_box = (0, 0, 1280, 720)
        self.open_editor_requested = False
        self.editor_open = False
        self.status_banner_state = None

        self._build_layout()
        self.refresh_video_list()
        self._poll_ui_queue()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _get_detector(self):
        with self.detector_lock:
            if self.detector is None:
                self.detector = VehicleDetector(model_path="yolov8n.pt", conf_threshold=0.35)
        app_ref = self

        class _SafeDetectorProxy:
            def detect(self, frame, min_y2=220):
                with app_ref.detector_lock:
                    return app_ref.detector.detect(frame, min_y2=min_y2)

        return _SafeDetectorProxy()

    def _build_layout(self):
        # Thanh Header trên cùng
        header = tk.Frame(self.root, bg=THEME["bg_sidebar"], height=56, highlightthickness=1, highlightbackground="#21262d")
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        title_lbl = tk.Label(
            header,
            text="TRAFFIC ANALYST DEMO",
            font=("Segoe UI", 14, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_sidebar"],
        )
        title_lbl.pack(side=tk.LEFT, padx=(18, 10))

        sub_lbl = tk.Label(
            header,
            text="Click chọn video bất kỳ ở danh sách bên trái để chạy nhận diện xe, làn đường, tốc độ & ngược chiều",
            font=("Segoe UI", 10),
            fg=THEME["text_secondary"],
            bg=THEME["bg_sidebar"],
        )
        sub_lbl.pack(side=tk.LEFT, padx=6)

        self.model_badge = tk.Label(
            header,
            text="YOLOv8n + Perspective Lane Engine",
            font=("Segoe UI", 9, "bold"),
            fg="#58a6ff",
            bg="#122338",
            padx=10,
            pady=4,
        )
        self.model_badge.pack(side=tk.RIGHT, padx=18)

        # Khung chính gồm Sidebar danh sách video (trái) + Khu vực phát video (phải)
        body = tk.Frame(self.root, bg=THEME["bg_root"])
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 1. SIDEBAR DANH SÁCH VIDEO
        sidebar_outer = tk.Frame(
            body,
            bg=THEME["bg_sidebar"],
            width=355,
            highlightthickness=1,
            highlightbackground="#21262d",
        )
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y)
        sidebar_outer.pack_propagate(False)

        sb_top = tk.Frame(sidebar_outer, bg=THEME["bg_sidebar"])
        sb_top.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(14, 8))

        tk.Label(
            sb_top,
            text="DANH SÁCH VIDEO HIỆN CÓ",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_sidebar"],
        ).pack(side=tk.LEFT)

        refresh_btn = tk.Button(
            sb_top,
            text="Làm mới",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hover"],
            activeforeground=THEME["text_primary"],
            relief=tk.FLAT,
            cursor="hand2",
            padx=8,
            pady=2,
            command=self.refresh_video_list,
        )
        refresh_btn.pack(side=tk.RIGHT)

        # Scrollable Canvas cho danh sách thẻ video
        list_wrap = tk.Frame(sidebar_outer, bg=THEME["bg_sidebar"])
        list_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=(10, 4), pady=(0, 10))

        self.list_canvas = tk.Canvas(list_wrap, bg=THEME["bg_sidebar"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.list_canvas.yview)
        self.cards_container = tk.Frame(self.list_canvas, bg=THEME["bg_sidebar"])

        self.cards_container.bind(
            "<Configure>",
            lambda e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")),
        )
        self.cards_win = self.list_canvas.create_window((0, 0), window=self.cards_container, anchor="nw")
        self.list_canvas.bind(
            "<Configure>",
            lambda e: self.list_canvas.itemconfig(self.cards_win, width=e.width),
        )
        self.list_canvas.configure(yscrollcommand=scrollbar.set)

        self.list_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 2. KHU VỰC MÀN HÌNH CHÍNH & BẢNG ĐIỀU KHIỂN
        right_pane = tk.Frame(body, bg=THEME["bg_root"])
        right_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=14, pady=12)

        # Dải KPI Metrics thời gian thực
        kpi_bar = tk.Frame(right_pane, bg=THEME["bg_root"])
        kpi_bar.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        self.kpi_video = self._create_kpi_card(kpi_bar, "VIDEO ĐANG CHẠY", "Chưa chọn video", "#58a6ff")
        self.kpi_status = self._create_kpi_card(kpi_bar, "TÌNH TRẠNG GIAO THÔNG", "--", "#8b949e")
        self.kpi_vehicles = self._create_kpi_card(kpi_bar, "PHƯƠNG TIỆN / PCU", "0 xe | 0.0 PCU", "#f0f6fc")
        self.kpi_speed = self._create_kpi_card(kpi_bar, "VẬN TỐC TRUNG BÌNH", "-- km/h", "#3fb950")
        self.kpi_alerts = self._create_kpi_card(kpi_bar, "CẢNH BÁO NGƯỢC CHIỀU", "0 vi phạm", "#d29922")

        # Khung Canvas trình chiếu video
        stage_frame = tk.Frame(
            right_pane,
            bg=THEME["bg_stage"],
            highlightthickness=1,
            highlightbackground="#21262d",
        )
        stage_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.video_canvas = tk.Canvas(stage_frame, bg=THEME["bg_stage"], highlightthickness=0, cursor="crosshair")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        self.video_canvas.bind("<Button-1>", self._on_video_click)
        self.video_canvas.bind("<Configure>", lambda e: self._draw_placeholder_if_idle())

        # Thanh công cụ điều khiển bên dưới
        ctrl_bar = tk.Frame(
            right_pane,
            bg=THEME["bg_sidebar"],
            height=54,
            highlightthickness=1,
            highlightbackground="#21262d",
        )
        ctrl_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        ctrl_bar.pack_propagate(False)

        self.btn_pause = tk.Button(
            ctrl_bar,
            text="Tạm dừng",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["accent"],
            activebackground=THEME["accent_hover"],
            activeforeground=THEME["text_primary"],
            relief=tk.FLAT,
            cursor="hand2",
            padx=14,
            pady=5,
            state=tk.DISABLED,
            command=self.toggle_pause,
        )
        self.btn_pause.pack(side=tk.LEFT, padx=(14, 8), pady=9)

        self.btn_restart = tk.Button(
            ctrl_bar,
            text="Phát lại từ đầu",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hover"],
            activeforeground=THEME["text_primary"],
            relief=tk.FLAT,
            cursor="hand2",
            padx=12,
            pady=6,
            state=tk.DISABLED,
            command=self.restart_current_video,
        )
        self.btn_restart.pack(side=tk.LEFT, padx=6, pady=9)

        self.btn_edit_lanes = tk.Button(
            ctrl_bar,
            text="Chỉnh / Kẻ làn (Lane Studio)",
            font=("Segoe UI", 9, "bold"),
            fg="#f0f6fc",
            bg="#238636",
            activebackground="#2ea043",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=12,
            pady=6,
            state=tk.DISABLED,
            command=self.request_lane_editor,
        )
        self.btn_edit_lanes.pack(side=tk.LEFT, padx=6, pady=9)

        self.btn_auto_lanes = tk.Button(
            ctrl_bar,
            text="Tự dò lại làn (Auto)",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card_hover"],
            activeforeground=THEME["text_primary"],
            relief=tk.FLAT,
            cursor="hand2",
            padx=12,
            pady=6,
            state=tk.DISABLED,
            command=self.auto_rebuild_current_lanes,
        )
        self.btn_auto_lanes.pack(side=tk.LEFT, padx=6, pady=9)

        chk_lanes = tk.Checkbutton(
            ctrl_bar,
            text="Hiển thị làn đường",
            variable=self.show_lanes_var,
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_sidebar"],
            selectcolor=THEME["bg_card"],
            activebackground=THEME["bg_sidebar"],
            activeforeground=THEME["text_primary"],
            cursor="hand2",
        )
        chk_lanes.pack(side=tk.LEFT, padx=12)

        self.progress_lbl = tk.Label(
            ctrl_bar,
            text="Sẵn sàng - Chọn 1 video bên trái để bắt đầu",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg=THEME["bg_sidebar"],
        )
        self.progress_lbl.pack(side=tk.RIGHT, padx=16)

    def _create_kpi_card(self, parent, title, init_val, val_color):
        card = tk.Frame(
            parent,
            bg=THEME["bg_sidebar"],
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground="#21262d",
        )
        card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 8, "bold"),
            fg=THEME["text_secondary"],
            bg=THEME["bg_sidebar"],
        ).pack(anchor="w")
        val_lbl = tk.Label(
            card,
            text=init_val,
            font=("Segoe UI", 11, "bold"),
            fg=val_color,
            bg=THEME["bg_sidebar"],
        )
        val_lbl.pack(anchor="w", pady=(2, 0))
        return val_lbl

    def _draw_placeholder_if_idle(self):
        if self.active_video_path is not None:
            return
        if self.status_banner_state is not None:
            title, subtitle, detail, title_color = self.status_banner_state
            self._draw_status_screen(title, subtitle, detail, title_color)
            return
        self.video_canvas.delete("all")
        cw = max(200, self.video_canvas.winfo_width())
        ch = max(200, self.video_canvas.winfo_height())
        self.video_canvas.create_text(
            cw // 2,
            ch // 2 - 16,
            text="Chọn một video ở danh sách bên trái để phát & phân tích trực tiếp",
            fill="#c9d1d9",
            font=("Segoe UI", 14, "bold"),
        )
        self.video_canvas.create_text(
            cw // 2,
            ch // 2 + 18,
            text="Mẹo: Khi video đang chạy, bạn có thể click trực tiếp lên 1 chiếc ô tô để hiệu chuẩn góc nghiêng Alpha, hoặc mở Lane Studio để chỉnh làn.",
            fill="#8b949e",
            font=("Segoe UI", 10),
        )

    def refresh_video_list(self):
        for child in self.cards_container.winfo_children():
            child.destroy()
        self.card_widgets.clear()
        self.thumb_refs.clear()

        self.videos = discover_videos(self.data_dir)
        if not self.videos:
            tk.Label(
                self.cards_container,
                text=f"Không tìm thấy video nào trong '{self.data_dir}/'",
                font=("Segoe UI", 10),
                fg=THEME["text_secondary"],
                bg=THEME["bg_sidebar"],
                pady=30,
            ).pack(fill=tk.X)
            return

        for v in self.videos:
            self._create_video_card(v)

        self._update_active_card_style()
        self.root.after(80, self._draw_placeholder_if_idle)

    def _create_video_card(self, v_info):
        v_path = v_info["path"]
        card = tk.Frame(
            self.cards_container,
            bg=THEME["bg_card"],
            padx=10,
            pady=9,
            highlightthickness=2,
            highlightbackground="#262e3a",
            cursor="hand2",
        )
        card.pack(side=tk.TOP, fill=tk.X, padx=4, pady=5)

        # Ảnh thumbnail bên trái
        if v_info["thumb_rgb"] is not None:
            pil_img = Image.fromarray(v_info["thumb_rgb"])
        else:
            pil_img = Image.new("RGB", (96, 58), (30, 35, 42))
        tk_thumb = ImageTk.PhotoImage(pil_img)
        self.thumb_refs[v_path] = tk_thumb

        thumb_lbl = tk.Label(card, image=tk_thumb, bg="#000000", bd=0, cursor="hand2")
        thumb_lbl.pack(side=tk.LEFT, padx=(0, 10))

        meta = tk.Frame(card, bg=THEME["bg_card"], cursor="hand2")
        meta.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        name_lbl = tk.Label(
            meta,
            text=v_info["name"],
            font=("Segoe UI", 10, "bold"),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            anchor="w",
            cursor="hand2",
        )
        name_lbl.pack(fill=tk.X)

        spec_str = f"{v_info['width']}x{v_info['height']}  •  {v_info['fps']:.0f} FPS  •  {v_info['duration']:.0f}s"
        spec_lbl = tk.Label(
            meta,
            text=spec_str,
            font=("Segoe UI", 8),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="w",
            cursor="hand2",
        )
        spec_lbl.pack(fill=tk.X, pady=(2, 3))

        if v_info["calibrated"]:
            badge_txt = f"✓ Đã cấu hình ({v_info['num_lanes']} làn)"
            badge_fg = "#3fb950"
        else:
            badge_txt = "⚡ Tự động tìm làn khi mở"
            badge_fg = "#d29922"

        badge_lbl = tk.Label(
            meta,
            text=badge_txt,
            font=("Segoe UI", 8, "bold"),
            fg=badge_fg,
            bg=THEME["bg_card"],
            anchor="w",
            cursor="hand2",
        )
        badge_lbl.pack(fill=tk.X)

        all_widgets = [card, thumb_lbl, meta, name_lbl, spec_lbl, badge_lbl]
        for w in all_widgets:
            w.bind("<Button-1>", lambda e, p=v_path: self.play_video(p))
            w.bind("<Enter>", lambda e, p=v_path: self._on_card_hover(p, True))
            w.bind("<Leave>", lambda e, p=v_path: self._on_card_hover(p, False))

        self.card_widgets[v_path] = {
            "card": card,
            "children": [meta, name_lbl, spec_lbl, badge_lbl],
            "badge": badge_lbl,
        }

    def _on_card_hover(self, video_path, entering):
        if video_path == self.active_video_path:
            return
        entry = self.card_widgets.get(video_path)
        if not entry:
            return
        bg = THEME["bg_card_hover"] if entering else THEME["bg_card"]
        entry["card"].configure(bg=bg)
        for child in entry["children"]:
            child.configure(bg=bg)

    def _update_active_card_style(self):
        for path, entry in self.card_widgets.items():
            is_active = path == self.active_video_path
            bg = THEME["bg_card_active"] if is_active else THEME["bg_card"]
            border = THEME["border_active"] if is_active else "#262e3a"
            entry["card"].configure(bg=bg, highlightbackground=border)
            for child in entry["children"]:
                child.configure(bg=bg)

    def _stop_worker(self):
        """
        Dừng triệt để luồng video/dò làn cũ bằng Event riêng biệt và tăng session_id
        để mọi khung hình còn sót của video trước bị loại bỏ 100%, không bao giờ đè 2 video lên nhau.
        """
        self.session_id += 1
        self.open_editor_requested = False
        if self.worker_stop_event is not None:
            self.worker_stop_event.set()
        self.pause_event.clear()

        old_thread = self.worker_thread
        self.worker_thread = None
        self.worker_stop_event = None
        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=4.0)

        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        while not self.action_queue.empty():
            try:
                self.action_queue.get_nowait()
            except queue.Empty:
                break

        self.video_canvas.delete("all")
        self.current_photo = None
        self.last_raw_frame = None

    def play_video(self, video_path):
        if self.editor_open or not os.path.exists(video_path):
            return
        self._stop_worker()
        self.status_banner_state = None

        self.session_id += 1
        cur_session = self.session_id
        stop_evt = threading.Event()
        self.worker_stop_event = stop_evt

        self.active_video_path = video_path
        self._update_active_card_style()

        self.pause_event.clear()
        self.btn_pause.configure(text="Tạm dừng", state=tk.NORMAL)
        self.btn_restart.configure(state=tk.NORMAL)
        self.btn_edit_lanes.configure(state=tk.NORMAL)
        self.btn_auto_lanes.configure(state=tk.NORMAL)

        v_name = os.path.basename(video_path)
        self.kpi_video.configure(text=v_name)
        self.kpi_status.configure(text="LOADING...", fg="#58a6ff")
        self.kpi_vehicles.configure(text="0 xe | 0.0 PCU")
        self.kpi_speed.configure(text="-- km/h")
        self.kpi_alerts.configure(text="0 vi phạm", fg="#8b949e")
        self.progress_lbl.configure(text=f"Đang khởi tạo {v_name}...", fg=THEME["text_secondary"])

        self.worker_thread = threading.Thread(
            target=self._video_worker,
            args=(video_path, cur_session, stop_evt),
            daemon=True,
        )
        self.worker_thread.start()

    def restart_current_video(self):
        if self.active_video_path and not self.editor_open:
            self.play_video(self.active_video_path)

    def auto_rebuild_current_lanes(self):
        """
        Tắt hẳn video đang chạy, hiển thị màn hình thông báo đang tự động dò làn đường,
        và sau khi dò xong giữ ở trạng thái dừng (bắt buộc người dùng click chọn lại video để phát).
        """
        if self.editor_open:
            return
        target_video = self.active_video_path
        if not target_video or not os.path.exists(target_video):
            return

        # 1. Tắt hoàn toàn video đang chạy và hủy trạng thái đang phát
        self._stop_worker()
        self.active_video_path = None
        self._update_active_card_style()

        # Vô hiệu hóa các nút điều khiển phát video vì video đã bị tắt
        self.btn_pause.configure(text="Tạm dừng", state=tk.DISABLED)
        self.btn_restart.configure(state=tk.DISABLED)
        self.btn_edit_lanes.configure(state=tk.DISABLED)
        self.btn_auto_lanes.configure(state=tk.DISABLED)

        # Reset bảng chỉ số KPI
        v_name = os.path.basename(target_video)
        self.kpi_video.configure(text="Đã tắt video (Đang dò làn)")
        self.kpi_status.configure(text="AUTO DETECTING", fg="#58a6ff")
        self.kpi_vehicles.configure(text="0 xe | 0.0 PCU")
        self.kpi_speed.configure(text="-- km/h")
        self.kpi_alerts.configure(text="0 vi phạm", fg="#8b949e")

        init_msg = f"Video '{v_name}' đã được tắt. Đang tự động dò làn đường..."
        self.progress_lbl.configure(text=init_msg, fg="#58a6ff")
        self._draw_status_screen(
            title="ĐANG TỰ ĐỘNG DÒ LÀN ĐƯỜNG...",
            subtitle=f"Video '{v_name}' đã tắt để quét mặt đường & quỹ đạo xe. Vui lòng đợi trong giây lát...",
            detail="Khởi tạo trình quét...",
            title_color="#58a6ff",
        )

        # 2. Chạy tiến trình chỉ dò làn & lưu cấu hình với session_id & stop_evt riêng biệt
        self.session_id += 1
        cur_session = self.session_id
        stop_evt = threading.Event()
        self.worker_stop_event = stop_evt
        self.worker_thread = threading.Thread(
            target=self._auto_detect_only_worker,
            args=(target_video, cur_session, stop_evt),
            daemon=True,
        )
        self.worker_thread.start()

    def toggle_pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.configure(text="Tạm dừng")
        else:
            self.pause_event.set()
            self.btn_pause.configure(text="Tiếp tục")

    def request_lane_editor(self):
        if self.active_video_path:
            self.open_editor_requested = True

    def _on_video_click(self, event):
        """Cho phép click trực tiếp lên ô tô đang chạy trên màn hình demo để hiệu chuẩn góc Alpha."""
        if self.active_video_path is None:
            return
        ox, oy, dw, dh = self.last_scale_box
        fw, fh = self.last_frame_size
        if dw <= 1 or dh <= 1:
            return
        if not (ox <= event.x <= ox + dw and oy <= event.y <= oy + dh):
            return
        fx = int((event.x - ox) * fw / float(dw))
        fy = int((event.y - oy) * fh / float(dh))
        self.action_queue.put(("click_vehicle", (fx, fy)))

    def _push_ui_payload(self, payload, session_id, stop_evt=None):
        if stop_evt is not None and stop_evt.is_set():
            return
        if session_id != self.session_id:
            return
        payload["session_id"] = session_id
        try:
            self.frame_queue.put_nowait(payload)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            if session_id == self.session_id and (stop_evt is None or not stop_evt.is_set()):
                try:
                    self.frame_queue.put_nowait(payload)
                except queue.Full:
                    pass

    def _auto_detect_only_worker(self, video_path, session_id, stop_evt):
        """
        Luồng chạy độc lập khi người dùng bấm 'Tự dò lại làn (Auto)':
        Chỉ quét & tự động tìm làn rồi lưu cấu hình, TUYỆT ĐỐI KHÔNG tự mở lại video.
        """
        v_name = os.path.basename(video_path)
        try:
            detector = self._get_detector()
        except Exception as exc:
            self._push_ui_payload({"type": "error", "message": f"Lỗi nạp model YOLO: {exc}"}, session_id, stop_evt)
            return

        if stop_evt.is_set():
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self._push_ui_payload({"type": "error", "message": f"Không mở được {video_path}"}, session_id, stop_evt)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        cfg = load_video_config(video_path)
        old_lanes = cfg.get("lanes", [])
        target_k = len(old_lanes) if old_lanes else 3

        def on_prog(done_f, total_f, n_pts):
            if stop_evt.is_set():
                return
            self._push_ui_payload(
                {
                    "type": "auto_detect_progress",
                    "video_name": v_name,
                    "text": f"Đang quét mặt đường & quỹ đạo xe: {done_f}/{total_f} frames ({n_pts} mẫu thu thập)...",
                },
                session_id,
                stop_evt,
            )

        pre = run_precalibration(
            video_path,
            detector,
            fps,
            existing_alpha=cfg.get("alpha"),
            max_scan_frames=180,
            progress_cb=on_prog,
            stop_event=stop_evt,
        )
        if stop_evt.is_set():
            return

        auto_lanes = build_lanes_from_trajectories(
            pre["traj_points"],
            pre["traj_vectors"],
            pre["preview_frame"].shape,
            num_lanes=target_k,
            bg_frame=pre["median_bg"],
        )
        if stop_evt.is_set():
            return

        updates = {
            "alpha": cfg.get("alpha") if cfg.get("alpha") is not None else pre["alpha"],
            "lanes": auto_lanes,
        }
        if pre["slope"] is not None and pre["intercept"] is not None:
            updates["slope"] = round(pre["slope"], 8)
            updates["intercept"] = round(pre["intercept"], 6)

        save_video_config(video_path, updates)
        self._push_ui_payload(
            {
                "type": "auto_detect_done",
                "video_path": video_path,
                "video_name": v_name,
                "num_lanes": len(auto_lanes),
            },
            session_id,
            stop_evt,
        )

    def _video_worker(self, video_path, session_id, stop_evt):
        try:
            detector = self._get_detector()
        except Exception as exc:
            self._push_ui_payload({"type": "error", "message": f"Lỗi nạp model YOLO: {exc}"}, session_id, stop_evt)
            return

        if stop_evt.is_set():
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self._push_ui_payload({"type": "error", "message": f"Không mở được {video_path}"}, session_id, stop_evt)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()

        cfg = load_video_config(video_path)
        lanes = cfg.get("lanes", [])

        # Nếu mở một video mới tinh chưa từng có cấu hình làn -> tự động quét lần đầu để có làn chạy
        if not lanes:
            def on_prog(done_f, total_f, n_pts):
                if stop_evt.is_set():
                    return
                self._push_ui_payload(
                    {
                        "type": "calib_progress",
                        "text": f"Đang tự động quét quỹ đạo & dò vạch làn lần đầu: {done_f}/{total_f} frames ({n_pts} mẫu)...",
                    },
                    session_id,
                    stop_evt,
                )

            pre = run_precalibration(
                video_path,
                detector,
                fps,
                existing_alpha=cfg.get("alpha"),
                max_scan_frames=180,
                progress_cb=on_prog,
                stop_event=stop_evt,
            )
            if stop_evt.is_set():
                return

            auto_lanes = build_lanes_from_trajectories(
                pre["traj_points"],
                pre["traj_vectors"],
                pre["preview_frame"].shape,
                num_lanes=3,
                bg_frame=pre["median_bg"],
            )
            if stop_evt.is_set():
                return

            updates = {
                "alpha": cfg.get("alpha") if cfg.get("alpha") is not None else pre["alpha"],
                "lanes": auto_lanes,
            }
            if pre["slope"] is not None and pre["intercept"] is not None:
                updates["slope"] = round(pre["slope"], 8)
                updates["intercept"] = round(pre["intercept"], 6)
            save_video_config(video_path, updates)
            cfg = load_video_config(video_path)
            lanes = cfg.get("lanes", [])
            self._push_ui_payload(
                {"type": "config_saved", "video_path": video_path, "num_lanes": len(lanes)},
                session_id,
                stop_evt,
            )

        cap = cv2.VideoCapture(video_path)
        tracker = CustomVehicleTracker(max_disappeared=15, max_distance=80, history_len=30)
        stabilizer = VideoStabilizer(border_crop_ratio=0.04)
        speed_estimator = SpeedEstimator(fps=fps)
        analyzer = TrafficAnalyzer(fps=fps, lanes=lanes)

        if cfg.get("alpha") is not None:
            speed_estimator.set_alpha(cfg["alpha"])
        if cfg.get("slope") is not None and cfg.get("intercept") is not None:
            speed_estimator.set_regression(cfg["slope"], cfg["intercept"])

        video_stem = os.path.splitext(os.path.basename(video_path))[0]
        frame_idx = 0
        selected_id = None
        current_frame = None
        tracked = {}
        speeds = {}
        traffic_info = {
            "active_vehicles": 0,
            "pcu": 0.0,
            "avg_speed": None,
            "status": "ANALYZING",
            "status_color": (200, 200, 200),
            "wrong_way_ids": set(),
            "total_wrong_way": 0,
            "lane_stats": {},
        }

        frame_interval = 1.0 / min(60.0, max(15.0, fps))

        while not stop_evt.is_set():
            t0 = time.perf_counter()

            # Xử lý sự kiện click chọn xe để hiệu chuẩn góc Alpha
            while not self.action_queue.empty():
                try:
                    act, data = self.action_queue.get_nowait()
                except queue.Empty:
                    break
                if act == "click_vehicle":
                    fx, fy = data
                    candidates = []
                    for vid, info in tracked.items():
                        if info["disappeared"] > 0:
                            continue
                        x1, y1, x2, y2 = info["bbox"]
                        if x1 <= fx <= x2 and y1 <= fy <= y2:
                            candidates.append(((x2 - x1) * (y2 - y1), vid, info["bbox"]))
                    if candidates:
                        candidates.sort(key=lambda it: it[0])
                        _, vid, bbox = candidates[0]
                        alpha_deg, _ = speed_estimator.set_manual_alpha_from_bbox(bbox)
                        save_video_config(video_path, {"alpha": round(float(alpha_deg), 2)})
                        selected_id = vid

            is_paused = self.pause_event.is_set()
            if not is_paused or current_frame is None:
                ret, raw = cap.read()
                if stop_evt.is_set():
                    break
                if not ret:
                    # Tự động lặp lại video mượt mà để phục vụ trình chiếu Demo liên tục
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tracker = CustomVehicleTracker(max_disappeared=15, max_distance=80, history_len=30)
                    stabilizer = VideoStabilizer(border_crop_ratio=0.04)
                    frame_idx = 0
                    continue

                frame_idx += 1
                raw = resize_if_needed(raw, max_width=1280, max_height=720)
                current_frame = stabilizer.stabilize(raw)
                detections = detector.detect(current_frame, min_y2=220)
                if stop_evt.is_set():
                    break
                tracked = tracker.update(detections)
                speeds = speed_estimator.update(tracked, current_frame.shape)
                traffic_info = analyzer.update(tracked, speeds)

            status_text = speed_estimator.get_status_text()
            if is_paused:
                status_text += " | [PAUSED]"

            display_bgr = render_analyzed_frame(
                current_frame,
                tracked,
                speeds,
                traffic_info,
                analyzer.lanes,
                status_text,
                show_lanes=self.show_lanes_var.get(),
                selected_id=selected_id,
            )

            for vid in traffic_info["wrong_way_ids"]:
                analyzer.save_violation_snapshot(display_bgr, vid, video_stem)

            display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
            self._push_ui_payload(
                {
                    "type": "frame",
                    "rgb": display_rgb,
                    "raw_bgr": current_frame.copy(),
                    "lanes": [dict(l) for l in analyzer.lanes],
                    "traffic": traffic_info,
                    "frame_idx": frame_idx,
                    "total_frames": total_frames,
                },
                session_id,
                stop_evt,
            )

            elapsed = time.perf_counter() - t0
            sleep_for = (0.04 if is_paused else max(0.002, frame_interval - elapsed))
            time.sleep(sleep_for)

        cap.release()

    def _poll_ui_queue(self):
        latest_frame_item = None
        while True:
            try:
                item = self.frame_queue.get_nowait()
            except queue.Empty:
                break

            # Chặn tuyệt đối mọi gói tin đến trễ từ phiên video cũ (chống đè 2 video)
            if item.get("session_id") != self.session_id:
                continue

            m_type = item.get("type")
            if m_type == "frame":
                latest_frame_item = item
            elif m_type == "calib_progress":
                self.progress_lbl.configure(text=item["text"], fg="#58a6ff")
                self._draw_status_screen(
                    title="ĐANG TỰ ĐỘNG HIỆU CHUẨN & TÌM LÀN ĐƯỜNG...",
                    subtitle="Đang phân tích luồng giao thông lần đầu cho video...",
                    detail=item["text"],
                    title_color="#58a6ff",
                )
            elif m_type == "auto_detect_progress":
                v_name = item["video_name"]
                self.progress_lbl.configure(text=item["text"], fg="#58a6ff")
                self._draw_status_screen(
                    title="ĐANG TỰ ĐỘNG DÒ LÀN ĐƯỜNG...",
                    subtitle=f"Video '{v_name}' đã được tắt để quét mặt đường & quỹ đạo xe.",
                    detail=item["text"],
                    title_color="#58a6ff",
                )
            elif m_type == "auto_detect_done":
                v_path = item["video_path"]
                v_name = item["video_name"]
                n_lanes = item["num_lanes"]
                if v_path in self.card_widgets:
                    self.card_widgets[v_path]["badge"].configure(
                        text=f"✓ Đã cấu hình ({n_lanes} làn)",
                        fg="#3fb950",
                    )
                self.kpi_video.configure(text="Chưa mở video")
                self.kpi_status.configure(text="READY", fg="#3fb950")
                done_msg = f"Đã tự động dò xong {n_lanes} làn cho '{v_name}'. Click vào video bên trái để mở lại."
                self.progress_lbl.configure(text=done_msg, fg="#3fb950")
                self._draw_status_screen(
                    title=f"ĐÃ TỰ ĐỘNG DÒ XONG {n_lanes} LÀN ĐƯỜNG CHO '{v_name}'",
                    subtitle="Cấu hình làn đường mới đã được lưu thành công.",
                    detail=f"👉 Để chạy video '{v_name}', vui lòng click chọn lại video đó ở danh sách bên trái.",
                    title_color="#3fb950",
                )
            elif m_type == "config_saved":
                v_path = item["video_path"]
                n_lanes = item["num_lanes"]
                if v_path in self.card_widgets:
                    self.card_widgets[v_path]["badge"].configure(
                        text=f"✓ Đã cấu hình ({n_lanes} làn)",
                        fg="#3fb950",
                    )
            elif m_type == "error":
                self.progress_lbl.configure(text=item["message"], fg=THEME["red"])

        if latest_frame_item is not None and self.active_video_path is not None:
            self._render_to_canvas(latest_frame_item)

        if (
            self.open_editor_requested
            and not self.editor_open
            and self.last_raw_frame is not None
            and self.active_video_path
        ):
            self.open_editor_requested = False
            self.editor_open = True
            editing_video_path = self.active_video_path
            frame_for_edit = self.last_raw_frame.copy()
            was_paused = self.pause_event.is_set()
            self.pause_event.set()

            try:
                cfg = load_video_config(editing_video_path)
                cur_lanes = cfg.get("lanes", [])
                edited = select_lane_directions_ui(
                    frame_for_edit,
                    frame_for_edit,
                    [],
                    [],
                    init_lanes=max(1, len(cur_lanes) or 3),
                    existing_lanes=cur_lanes if cur_lanes else None,
                )
            finally:
                self.editor_open = False

            if edited is not None:
                # Lưu làn mới và KHỞI ĐỘNG CHẠY LẠI VIDEO TỪ ĐẦU (Frame 0)
                save_video_config(editing_video_path, {"lanes": edited})
                if editing_video_path in self.card_widgets:
                    self.card_widgets[editing_video_path]["badge"].configure(
                        text=f"✓ Đã cấu hình ({len(edited)} làn)",
                        fg="#3fb950",
                    )
                self.play_video(editing_video_path)
            else:
                if not was_paused:
                    self.pause_event.clear()

        self.root.after(15, self._poll_ui_queue)

    def _draw_status_screen(self, title, subtitle, detail="", title_color="#58a6ff"):
        self.status_banner_state = (title, subtitle, detail, title_color)
        self.video_canvas.delete("all")
        cw = max(240, self.video_canvas.winfo_width())
        ch = max(220, self.video_canvas.winfo_height())

        box_w = min(cw - 60, 760)
        box_h = 165
        x0 = (cw - box_w) // 2
        y0 = (ch - box_h) // 2
        self.video_canvas.create_rectangle(
            x0,
            y0,
            x0 + box_w,
            y0 + box_h,
            fill="#131922",
            outline="#2b3648",
            width=2,
        )
        self.video_canvas.create_text(
            cw // 2,
            y0 + 42,
            text=title,
            fill=title_color,
            font=("Segoe UI", 13, "bold"),
            width=box_w - 40,
            justify=tk.CENTER,
        )
        self.video_canvas.create_text(
            cw // 2,
            y0 + 84,
            text=subtitle,
            fill="#e6edf3",
            font=("Segoe UI", 10),
            width=box_w - 40,
            justify=tk.CENTER,
        )
        if detail:
            self.video_canvas.create_text(
                cw // 2,
                y0 + 124,
                text=detail,
                fill="#8b949e",
                font=("Segoe UI", 10, "bold"),
                width=box_w - 40,
                justify=tk.CENTER,
            )

    def _render_to_canvas(self, item):
        rgb = item["rgb"]
        self.last_raw_frame = item["raw_bgr"]
        fh, fw = rgb.shape[:2]
        self.last_frame_size = (fw, fh)

        cw = max(64, self.video_canvas.winfo_width())
        ch = max(64, self.video_canvas.winfo_height())
        scale = min(cw / float(fw), ch / float(fh))
        dw = max(1, int(fw * scale))
        dh = max(1, int(fh * scale))
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self.last_scale_box = (ox, oy, dw, dh)

        if dw != fw or dh != fh:
            resized = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
        else:
            resized = rgb

        self.current_photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.video_canvas.delete("all")
        self.video_canvas.create_image(ox, oy, anchor=tk.NW, image=self.current_photo)

        # Cập nhật dải KPI phía trên
        t_info = item["traffic"]
        st = t_info["status"]
        b, g, r = t_info["status_color"]
        hex_status = f"#{r:02x}{g:02x}{b:02x}"
        self.kpi_status.configure(text=st, fg=hex_status)
        self.kpi_vehicles.configure(text=f"{t_info['active_vehicles']} xe  |  {t_info['pcu']:.1f} PCU")
        if t_info["avg_speed"] is not None:
            self.kpi_speed.configure(text=f"{t_info['avg_speed']:.1f} km/h")
        else:
            self.kpi_speed.configure(text="-- km/h")

        ww = t_info["total_wrong_way"]
        self.kpi_alerts.configure(
            text=f"{ww} vi phạm",
            fg=THEME["red"] if ww > 0 else "#8b949e",
        )

        tot = item["total_frames"]
        idx = item["frame_idx"]
        prog_txt = f"Frame {idx}/{tot}" if tot > 0 else f"Frame {idx}"
        self.progress_lbl.configure(
            text=f"{prog_txt}  •  Click lên xe để lưu góc Alpha",
            fg=THEME["text_secondary"],
        )

    def on_close(self):
        self._stop_worker()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = TrafficDemoApp(root, data_dir="data")
    root.mainloop()


if __name__ == "__main__":
    main()
