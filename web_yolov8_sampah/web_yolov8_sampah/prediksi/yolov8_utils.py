import os
import uuid
from collections import Counter

from PIL import Image
from django.conf import settings
from ultralytics import YOLO

# Gunakan path absolut yang lebih aman
MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "model",
    "best_yolov8_detect_combined.pt"
)

YOLO_MODEL = None

def load_yolov8_model():
    global YOLO_MODEL
    if YOLO_MODEL is None:
        if os.path.exists(MODEL_PATH):
            YOLO_MODEL = YOLO(MODEL_PATH)
        else:
            # Fallback otomatis ke model bawaan jika file kustom tidak ketemu
            YOLO_MODEL = YOLO('yolov8n.pt')
    return YOLO_MODEL

def predict_yolov8_image(image_path, conf_threshold=0.25):
    model = load_yolov8_model()

    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=False,
        verbose=False
    )

    result = results[0]

    # Simpan ke folder /tmp agar diizinkan oleh server Render
    result_dir = os.path.join('/tmp', "hasil_yolov8")
    os.makedirs(result_dir, exist_ok=True)

    result_filename = f"yolov8_{uuid.uuid4().hex}.jpg"
    result_path = os.path.join(result_dir, result_filename)

    plotted = result.plot()
    plotted_rgb = plotted[:, :, ::-1]

    img = Image.fromarray(plotted_rgb)
    img.save(result_path, quality=95)

    objects = []
    class_counts = Counter()

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            score = float(box.conf[0])
            class_name = model.names[class_id]

            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()

            objects.append({
                "class_name": class_name,
                "score": round(score, 3),
                "score_percent": round(score * 100, 2),
                "box": xyxy,
            })

            class_counts[class_name] += 1

    # Perhatikan: karena disimpan di /tmp, pastikan view Anda menangani URL ini atau gunakan base64. 
    # Untuk sementara kita arahkan URL-nya atau biarkan ke media standar jika menggunakan cloud storage.
    result_url = settings.MEDIA_URL + "hasil_yolov8/" + result_filename

    return {
        "result_url": result_url,
        "total_objects": len(objects),
        "objects": objects,
        "class_counts": dict(class_counts),
    }