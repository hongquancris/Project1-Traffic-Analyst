import math
from collections import deque


class CustomVehicleTracker:
    def __init__(self, max_disappeared=15, max_distance=80, iou_threshold=0.25, history_len=30):
        self.next_object_id = 1
        self.vehicles = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.iou_threshold = iou_threshold
        self.history_len = history_len

    def _get_centroid(self, bbox):
        x1, y1, x2, y2 = bbox
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5

    def _compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, float(xB - xA)) * max(0.0, float(yB - yA))
        if interArea <= 0.0:
            return 0.0

        boxAArea = max(1.0, float(boxA[2] - boxA[0]) * float(boxA[3] - boxA[1]))
        boxBArea = max(1.0, float(boxB[2] - boxB[0]) * float(boxB[3] - boxB[1]))
        return interArea / (boxAArea + boxBArea - interArea)

    def _register(self, bbox, class_id):
        cx, cy = self._get_centroid(bbox)
        self.vehicles[self.next_object_id] = {
            "bbox": bbox,
            "class_id": class_id,
            "disappeared": 0,
            "hits": 1,
            "velocity": (0.0, 0.0),
            "trajectory": deque([(int(round(cx)), int(round(cy)))], maxlen=self.history_len),
        }
        self.next_object_id += 1

    def update(self, detections):
        if len(detections) == 0:
            for vid in list(self.vehicles.keys()):
                self.vehicles[vid]["disappeared"] += 1
                if self.vehicles[vid]["disappeared"] > self.max_disappeared:
                    del self.vehicles[vid]
            return self.vehicles

        if len(self.vehicles) == 0:
            for det in detections:
                self._register(det[:4], int(det[4]))
            return self.vehicles

        vehicle_ids = list(self.vehicles.keys())
        used_rows = set()
        used_cols = set()
        matches = []

        for r, vid in enumerate(vehicle_ids):
            track = self.vehicles[vid]
            prev_bbox = track["bbox"]
            prev_cls = track["class_id"]
            gap = track["disappeared"] + 1
            hits = track.get("hits", 1)
            vx, vy = track.get("velocity", (0.0, 0.0))

            prev_cx, prev_cy = self._get_centroid(prev_bbox)
            prev_w = max(8.0, float(prev_bbox[2] - prev_bbox[0]))
            prev_h = max(8.0, float(prev_bbox[3] - prev_bbox[1]))
            prev_diag = math.hypot(prev_w, prev_h)

            # Dự đoán vị trí tiếp theo theo quán tính vận tốc (giới hạn ngoại suy tối đa 6 frames)
            eff_gap = min(gap, 6)
            shift_x = vx * eff_gap
            shift_y = vy * eff_gap
            pred_cx = prev_cx + shift_x
            pred_cy = prev_cy + shift_y
            pred_bbox = [
                prev_bbox[0] + shift_x,
                prev_bbox[1] + shift_y,
                prev_bbox[2] + shift_x,
                prev_bbox[3] + shift_y,
            ]

            # Bán kính nối tâm thích ứng theo kích thước phối cảnh của xe (ở xa bán kính nhỏ, gần bán kính lớn)
            adaptive_radius = max(
                14.0,
                min(115.0, 0.82 * prev_diag + 3.5 * min(gap - 1, 4)),
            )
            adaptive_radius = min(max(float(self.max_distance), 0.70 * prev_diag), adaptive_radius)

            speed_mag = math.hypot(vx, vy)
            has_motion_dir = (hits >= 3) and (speed_mag >= 1.2)
            if has_motion_dir:
                uvx, uvy = vx / speed_mag, vy / speed_mag
            else:
                uvx, uvy = 0.0, 0.0

            for c, det in enumerate(detections):
                curr_bbox = det[:4]
                curr_cls = int(det[4])
                curr_cx, curr_cy = self._get_centroid(curr_bbox)
                curr_w = max(8.0, float(curr_bbox[2] - curr_bbox[0]))
                curr_h = max(8.0, float(curr_bbox[3] - curr_bbox[1]))
                curr_diag = math.hypot(curr_w, curr_h)

                # Chặn nhảy ID giữa 2 xe lệch hẳn kích thước phối cảnh (vd xe con ở xa nhảy vào xe tải/bus)
                size_ratio = max(prev_diag, curr_diag) / max(1.0, min(prev_diag, curr_diag))
                if size_ratio > 1.85:
                    continue

                pred_dist = math.hypot(curr_cx - pred_cx, curr_cy - pred_cy)
                iou_raw = self._compute_iou(prev_bbox, curr_bbox)
                iou_pred = self._compute_iou(pred_bbox, curr_bbox)
                iou = max(iou_raw, iou_pred)

                # Nếu xe vừa bị khuất 1+ frame rồi nối lại: kiểm tra chặt hướng quán tính & độ lệch ngang làn
                dir_penalty = 0.0
                if has_motion_dir:
                    dx = curr_cx - prev_cx
                    dy = curr_cy - prev_cy
                    forward_proj = dx * uvx + dy * uvy
                    lateral_orth = abs(-dx * uvy + dy * uvx)

                    if gap > 1:
                        # Không cho phép nối ngược lùi về xe phía sau (như sau đuôi xe buýt hoặc về chân trời)
                        if forward_proj < -0.25 * prev_w:
                            continue
                        # Không cho phép nhảy ngang sang làn bên cạnh khi mất dấu ở xa
                        if lateral_orth > 0.65 * prev_w and iou < 0.20:
                            continue
                        if curr_cls != prev_cls and iou < 0.20:
                            continue
                    else:
                        # Ngay cả ở 2 frame liền kề, nếu không chồng lắp IoU mà lệch ngang quá mạnh hoặc giật lùi -> phạt/chặn
                        if iou < 0.05 and forward_proj < -0.45 * prev_w:
                            continue
                        if iou < 0.05 and lateral_orth > 0.80 * prev_w:
                            continue
                        if forward_proj < 0:
                            dir_penalty += abs(forward_proj) * 0.8

                if pred_dist <= adaptive_radius or iou >= self.iou_threshold:
                    cls_penalty = 0.0 if curr_cls == prev_cls else 16.0
                    size_penalty = (size_ratio - 1.0) * 14.0
                    disappear_penalty = track["disappeared"] * 2.5
                    score = pred_dist - (iou * 60.0) + cls_penalty + size_penalty + dir_penalty + disappear_penalty
                    matches.append((score, r, c))

        matches.sort(key=lambda x: x[0])

        for _, r, c in matches:
            if r in used_rows or c in used_cols:
                continue
            vid = vehicle_ids[r]
            track = self.vehicles[vid]
            prev_cx, prev_cy = self._get_centroid(track["bbox"])
            gap = max(1, track["disappeared"] + 1)

            curr_bbox = detections[c][:4]
            curr_cls = int(detections[c][4])
            curr_cx, curr_cy = self._get_centroid(curr_bbox)

            inst_vx = (curr_cx - prev_cx) / float(gap)
            inst_vy = (curr_cy - prev_cy) / float(gap)
            old_vx, old_vy = track.get("velocity", (0.0, 0.0))
            if track.get("hits", 1) <= 1:
                new_vx, new_vy = inst_vx, inst_vy
            else:
                alpha_v = 0.45
                new_vx = (1.0 - alpha_v) * old_vx + alpha_v * inst_vx
                new_vy = (1.0 - alpha_v) * old_vy + alpha_v * inst_vy

            track["bbox"] = curr_bbox
            track["class_id"] = curr_cls
            track["disappeared"] = 0
            track["hits"] = track.get("hits", 1) + 1
            track["velocity"] = (new_vx, new_vy)
            track["trajectory"].append((int(round(curr_cx)), int(round(curr_cy))))

            used_rows.add(r)
            used_cols.add(c)

        for r, vid in enumerate(vehicle_ids):
            if r not in used_rows:
                self.vehicles[vid]["disappeared"] += 1
                if self.vehicles[vid]["disappeared"] > self.max_disappeared:
                    del self.vehicles[vid]

        for c in range(len(detections)):
            if c not in used_cols:
                self._register(detections[c][:4], int(detections[c][4]))

        return self.vehicles
