import os
import uuid
import time

from django.shortcuts import render
from django.conf import settings

from .yolov8_utils import predict_yolov8_image


def upload_gambar(request):
    if request.method == "POST":
        uploaded_files = request.FILES.getlist("gambar")

        if uploaded_files:
            source_dir = os.path.join(settings.MEDIA_ROOT, "source")
            os.makedirs(source_dir, exist_ok=True)

            results = []
            total_all_objects = 0
            total_process_time = 0
            total_class_counts = {}

            for uploaded_file in uploaded_files:
                filename = f"{uuid.uuid4().hex}_{uploaded_file.name}"
                image_path = os.path.join(source_dir, filename)

                with open(image_path, "wb+") as destination:
                    for chunk in uploaded_file.chunks():
                        destination.write(chunk)

                start_time = time.time()

                result = predict_yolov8_image(
                    image_path,
                    conf_threshold=0.25
                )

                process_time = round((time.time() - start_time) * 1000, 2)
                original_url = settings.MEDIA_URL + "source/" + filename

                total_all_objects += result["total_objects"]
                total_process_time += process_time

                for class_name, count in result["class_counts"].items():
                    total_class_counts[class_name] = total_class_counts.get(class_name, 0) + count

                results.append({
                    "filename": uploaded_file.name,
                    "original_url": original_url,
                    "result_url": result["result_url"],
                    "total_objects": result["total_objects"],
                    "objects": result["objects"],
                    "class_counts": result["class_counts"],
                    "process_time": process_time,
                })

            context = {
                "results": results,
                "total_files": len(uploaded_files),
                "total_all_objects": total_all_objects,
                "total_process_time": round(total_process_time, 2),
                "total_class_counts": total_class_counts,
                "model_name": "YOLOv8 Detection",
            }

            return render(request, "prediksi/dashboard.html", context)

    return render(request, "prediksi/dashboard.html")