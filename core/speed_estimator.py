import math
from collections import deque
import numpy as np


class SpeedEstimator:
    def __init__(
        self,
        fps=30.0,
        car_width_m=2.0,
        car_height_m=1.45,
        car_length_m=4.5,
        min_calib_samples=20,
        max_calib_samples=400,
        smooth_window=15,
    ):
        self.fps = fps if fps and fps > 0 else 30.0
        self.car_w = car_width_m
        self.car_h = car_height_m
        self.car_l = car_length_m

        self.min_calib_samples = min_calib_samples
        self.max_calib_samples = max_calib_samples
        self.smooth_window = smooth_window
        self.step_frames = max(5, int(round(self.fps * 0.3)))

        self.calib_y = deque(maxlen=max_calib_samples)
        self.calib_sx = deque(maxlen=max_calib_samples)
        self.slope = None
        self.intercept = None
        self.regression_locked = False

        self.ratio_samples = deque(maxlen=150)
        self.alpha_deg = 20.0
        self.sin_alpha = math.sin(math.radians(self.alpha_deg))
        self.alpha_calibrated = False
        self.alpha_locked = False

        self.ground_history = {}
        self.speed_history = {}
        self.frame_count = 0

    def _solve_alpha(self, target_r):
        low, high = 5.0, 65.0
        for _ in range(25):
            mid = (low + high) / 2.0
            rad = math.radians(mid)
            val = (self.car_h * math.cos(rad) + self.car_l * math.sin(rad)) / self.car_w
            if val < target_r:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0

    def set_regression(self, slope, intercept):
        if slope is None or intercept is None:
            return
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.regression_locked = True

    def get_regression(self):
        return self.slope, self.intercept

    def set_alpha(self, alpha_deg):
        self.alpha_deg = float(alpha_deg)
        self.sin_alpha = math.sin(math.radians(self.alpha_deg))
        self.alpha_calibrated = True
        self.alpha_locked = True
        for vid in self.speed_history:
            self.speed_history[vid].clear()

    def set_manual_alpha_from_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        ratio = float(h) / float(w)
        alpha_deg = self._solve_alpha(ratio)
        self.set_alpha(alpha_deg)
        return self.alpha_deg, ratio

    def fit_now(self):
        """Ép tính hồi quy tuyến tính và góc alpha ngay lập tức (dùng cuối bước quét ngầm)."""
        if not self.regression_locked:
            self._fit_regression()
        if not self.alpha_locked and len(self.ratio_samples) >= 5:
            median_r = float(np.median(self.ratio_samples))
            self.alpha_deg = self._solve_alpha(median_r)
            self.sin_alpha = math.sin(math.radians(self.alpha_deg))
            self.alpha_calibrated = True

    def _fit_regression(self):
        if len(self.calib_y) < self.min_calib_samples:
            return
        y_arr = np.array(self.calib_y, dtype=np.float64)
        sx_arr = np.array(self.calib_sx, dtype=np.float64)
        if np.ptp(y_arr) < 40:
            return
        a, b = np.polyfit(y_arr, sx_arr, 1)
        if a < 0:
            self.slope = float(a)
            self.intercept = float(b)

    def get_sx(self, y):
        if self.slope is None or self.intercept is None:
            return None
        sx = self.slope * y + self.intercept
        return max(0.005, min(sx, 0.25))

    def update(self, tracked_vehicles, frame_shape):
        self.frame_count += 1
        frame_h, frame_w = frame_shape[:2]
        active_ids = set(tracked_vehicles.keys())

        for vid in list(self.ground_history.keys()):
            if vid not in active_ids:
                del self.ground_history[vid]
                self.speed_history.pop(vid, None)

        speeds = {}

        for vid, info in tracked_vehicles.items():
            if info["disappeared"] > 0:
                continue

            x1, y1, x2, y2 = info["bbox"]
            cls_id = info["class_id"]
            w = x2 - x1
            h = y2 - y1
            cx = (x1 + x2) / 2.0

            if w <= 10 or h <= 10:
                continue

            if vid not in self.ground_history:
                self.ground_history[vid] = deque(maxlen=max(30, self.step_frames + 5))
                self.speed_history[vid] = deque(maxlen=self.smooth_window)
            self.ground_history[vid].append((cx, float(y2)))

            hist = self.ground_history[vid]
            if len(hist) <= self.step_frames:
                continue

            old_x, old_y = hist[-1 - self.step_frames]
            dx = abs(cx - old_x)
            dy = abs(y2 - old_y)

            if dy > 4.0 and (not self.regression_locked or not self.alpha_locked):
                theta_deg = math.degrees(math.atan2(dx, dy))
                margin = 10
                not_touching_border = (
                    x1 > margin and x2 < frame_w - margin and y2 < frame_h - margin
                )
                if cls_id == 2 and theta_deg < 15.0 and not_touching_border:
                    if not self.regression_locked:
                        sx_sample = self.car_w / float(w)
                        if 0.005 <= sx_sample <= 0.2:
                            self.calib_y.append(float(y2))
                            self.calib_sx.append(sx_sample)

                    if not self.alpha_locked and theta_deg < 10.0 and y2 > frame_h * 0.55 and w > 45:
                        ratio = float(h) / float(w)
                        if 0.9 <= ratio <= 2.3:
                            self.ratio_samples.append(ratio)

            if self.slope is not None:
                y_mid = (y2 + old_y) / 2.0
                sx = self.get_sx(y_mid)
                if sx is not None:
                    dx_m = dx * sx
                    dy_m = dy * (sx / self.sin_alpha)
                    dist_m = math.hypot(dx_m, dy_m)
                    dt = self.step_frames / self.fps
                    v_kmh = (dist_m / dt) * 3.6
                    if 0.0 <= v_kmh <= 180.0:
                        self.speed_history[vid].append(v_kmh)

            if self.speed_history[vid]:
                speeds[vid] = float(np.mean(self.speed_history[vid]))

        if self.frame_count % 10 == 0:
            if not self.regression_locked:
                self._fit_regression()
            if not self.alpha_locked and len(self.ratio_samples) >= 10:
                median_r = float(np.median(self.ratio_samples))
                self.alpha_deg = self._solve_alpha(median_r)
                self.sin_alpha = math.sin(math.radians(self.alpha_deg))
                self.alpha_calibrated = True

        return speeds

    def get_status_text(self):
        if self.slope is None:
            s_text = f"Calib S(y): {len(self.calib_y)}/{self.min_calib_samples}"
        else:
            s_text = "S(y) Ready"

        if self.alpha_locked:
            a_text = f"Alpha: {self.alpha_deg:.1f} deg [LOCKED]"
        elif self.alpha_calibrated:
            a_text = f"Alpha: {self.alpha_deg:.1f} deg [Auto]"
        else:
            a_text = f"Alpha: ~{self.alpha_deg:.0f} deg [Wait]"
        return f"{s_text} | {a_text}"
