from pathlib import Path
import io

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from matplotlib import image
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

app = FastAPI(
    title="Railway Track Defect Detection API",
    description="YOLO-based railway track surface defect detection",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Railway Track Defect Detection API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_PATH.name,
        "classes": model.names
    }


def process_image(contents):

    try:
        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        return image

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = 0.25
):

    if not 0.05 <= conf <= 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    contents = await file.read()
    image = process_image(contents)

    results = model.predict(
        source=image,
        conf=conf,
        imgsz=640,
        verbose=False
    )

    result = results[0]
    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                float,
                box.xyxy[0].tolist()
            )

            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(confidence, 4),
                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2)
                }
            })

    return {
        "filename": file.filename,
        "image_width": image.width,
        "image_height": image.height,
        "detection_count": len(detections),
        "detections": detections
    }


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    conf: float = 0.25
):

    if not 0.05 <= conf <= 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    contents = await file.read()
    image = process_image(contents)
    results = model.predict(
    source=image,
    conf=conf,
    imgsz=640,
    device="cpu",
    verbose=False
)

    result = results[0]

    annotated = result.plot()
    annotated_rgb = annotated[:, :, ::-1]

    output = io.BytesIO()

    Image.fromarray(annotated_rgb).save(
        output,
        format="JPEG"
    )

    output.seek(0)

    return StreamingResponse(
        output,
        media_type="image/jpeg"
    )