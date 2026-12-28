# Project1-Traffic-Analyst

Hệ thống phân tích giao thông thông minh từ camera góc cao sử dụng **YOLOv8**, ổn định khung hình quang học (**Optical Flow Stabilization**), ước lượng tốc độ phối cảnh thực tế và **tự động tìm làn / phát hiện đi ngược chiều**.

## Tính năng nổi bật

1. **Tự động tìm làn chuẩn phối cảnh (Perspective Vanishing Point Lane Engine)**:
   - Ước lượng **Điểm tụ phối cảnh (Vanishing Point)** bằng RANSAC từ quỹ đạo phương tiện và vạch kẻ đường.
   - Tách đồng thời cả **vạch sơn trắng & vạch sơn vàng** bằng Top-Hat + HLS kết hợp mặt nạ mặt đường (Road Hull Mask) và nền sạch đã xóa vùng bounding box xe.
   - Tự động phát hiện **đường đôi 2 chiều / dải phân cách cứng (con lươn)** để tách cụm làn độc lập, không kẻ làn đè lên con lươn.
   - Cắt đa giác làn theo khung hình (**Sutherland-Hodgman Viewport Clipping**) giúp các làn ngoài cùng ôm sát mép video không bị méo góc.
2. **Công cụ chỉnh & kẻ làn 100% Thuần Chuột (Pure-Click Lane Studio)**:
   - Thanh công cụ trực quan tích hợp sẵn các nút bấm chuột: **`+ Draw 4-Click`** (click 4 góc bất kỳ trên đường để tự kẻ làn mới), **`+ Add Adjacent`** (thêm làn kế bên), **`Split Lane`** (click để chia đôi làn), **`Delete Lane`** (click xóa làn), **`Undo`**, **`Clear All`**, **`SAVE LANES`** / **`Cancel`**.
   - Các nút bật/tắt nhanh bằng chuột: **`Snap: ON/OFF`** (hít tự động vào tâm vạch sơn), **`Edges: LINKED/FREE`**, **`Paint Mask`**, **`Clean BG`**, **`Auto +/- 1 Lane`**.
   - Click trái giữa làn để xoay vòng **3 chế độ chiều lưu thông** (`1 Chiều đi xuống` $\rightarrow$ `1 Chiều đi lên` $\rightarrow$ `Làn 2 chiều [2-WAY]`), kéo chấm vàng để chỉnh đỉnh, giữ chuột phải kéo di chuyển cả làn. (Chia đôi làn chỉ thực hiện khi bấm nút `Split Lane` trên thanh công cụ).
3. **Giao diện Live Demo trực quan (`demo_app.py`)**:
   - Màn hình chính hiển thị danh sách toàn bộ video hiện có trong `data/` kèm ảnh thumbnail, độ phân giải, FPS và trạng thái cấu hình làn.
   - Click vào bất kỳ video nào để chạy nhận diện phương tiện, hiển thị vạch làn nét đứt phối cảnh, huy hiệu tốc độ từng làn, mật độ PCU và cảnh báo xe đi ngược chiều theo thời gian thực.
   - Khi nhấn **`Tự dò lại làn (Auto)`**, video đang chạy sẽ tự động tắt và chuyển sang màn hình thông báo tiến độ dò làn; sau khi dò xong hệ thống giữ trạng thái dừng cho tới khi người dùng chủ động click mở lại video.

## Cách chạy

### 1. Chạy Giao diện Demo (Khuyên dùng)
```bash
python demo_app.py
```

### 2. Chạy chế độ dòng lệnh (CLI) cho 1 video cụ thể
```bash
# Chạy video với cấu hình đã lưu (hoặc tự động quét nếu chưa có)
python main.py --video data/sample_traffic.mp4

# Quét lại và mở công cụ Lane Studio để chỉnh làn
python main.py --video data/sample_traffic.mp4 --recalib
```

## Cấu trúc dự án

```text
Project1-Traffic-Analyst/
├── data/
│   ├── calib_config.json        # Cấu hình góc Alpha, hồi quy S(y) và đa giác làn của từng video
│   └── *.mp4                    # Danh sách video giao thông
├── core/
│   ├── detector.py              # Nhận diện Car / Bus / Truck với YOLOv8
│   ├── stabilizer.py            # Khử rung video bằng Lucas-Kanade Optical Flow + RANSAC
│   ├── tracker.py               # Theo vết ID phương tiện bằng IoU + khoảng cách tâm
│   ├── speed_estimator.py       # Hồi quy tỷ lệ S_x(y) & ước lượng tốc độ thực (km/h)
│   └── traffic_analyzer.py      # Thuật toán tìm làn điểm tụ, vẽ làn phối cảnh, PCU & ngược chiều
├── demo_app.py                  # Giao diện Demo hiển thị danh sách video & phát phân tích trực tiếp
├── main.py                      # Chạy phân tích CLI & trình chỉnh sửa Lane Studio
├── requirements.txt             # Danh sách thư viện cần thiết
└── README.md
```
