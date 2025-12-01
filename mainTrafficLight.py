import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from tensorflow.keras.preprocessing.image import img_to_array
import os
from datetime import datetime

# Load model phân loại màu đèn giao thông
model = tf.keras.models.load_model(r"traffic_light_model.h5")
labels = ["Do", "Vang", "Xanh"]

# Load YOLO model
model_yolo = YOLO("yolov8n.pt")

# Tạo thư mục lưu ảnh
output_dir = "output_images2"
os.makedirs(output_dir, exist_ok=True)

# Tạo thư mục con cho từng màu
folders = ['Do', 'Vang', 'Xanh']
for folder in folders:
    os.makedirs(os.path.join(output_dir, folder), exist_ok=True)

# Đường dẫn video đầu vào
video_path = r"den5.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Không thể mở video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)  # Lấy số khung hình mỗi giây
frame_interval = int(fps // 2)  # Lấy 2 khung hình mỗi giây
frame_count = 0
frame_processed = 0  # Biến đếm số khung hình đã xử lý

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # Chỉ xử lý khung hình theo interval đã đặt (mỗi giây lấy 2 khung hình)
    if frame_count % frame_interval == 0:
        frame_processed += 1
        results = model_yolo(frame)

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                w, h = x2 - x1, y2 - y1

                # Lọc object là traffic light + confidence cao + hình dạng dọc
                if cls_id == 9 and conf > 0.3 and h / w > 1.5 and h > 140 and w> 50:
                    traffic_light = frame[y1:y2, x1:x2]

                    try:
                        # Resize và dự đoán
                        img = cv2.resize(traffic_light, (64, 64))
                        img = img_to_array(img) / 255.0
                        img = np.expand_dims(img, axis=0)
                        prediction = model.predict(img, verbose=0)
                        color = labels[np.argmax(prediction)]
                        score = np.max(prediction)

                        # Tạo đường dẫn lưu ảnh theo màu sắc
                        color_folder = os.path.join(output_dir, color)
                        timestamp = datetime.now().strftime("211611587_DangHoangAnh_%Y%m%d_%H%M%S%f")
                        filename = f"{color}_{frame_processed}_{timestamp}.jpg"
                        filepath = os.path.join(color_folder, filename)

                        # Lưu ảnh vào thư mục tương ứng
                        cv2.imwrite(filepath, traffic_light)

                    except Exception as e:
                        print("Lỗi xử lý ảnh:", e)
                        continue

    # Hiển thị video nếu cần
    cv2.imshow("Traffic Light Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
