from pathlib import Path
import io

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image, ImageDraw


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "best.onnx"

CLASS_NAMES = {
    0: "Cracks",
    1: "Flakings",
    2: "Grooves",
    3: "Joints",
    4: "Shellings",
    5: "Spallings",
    6: "Squats"
}

IMG_SIZE = 640

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

app = FastAPI(
    title="Railway Track Defect Detection API",
    description="ONNX-based railway track surface defect detection",
    version="2.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Railway Track Defect Detection API",
        "status": "running",
        "model": "ONNX"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_PATH.name,
        "classes": CLASS_NAMES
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


def preprocess_image(image):

    width, height = image.size

    ratio = min(
        IMG_SIZE / width,
        IMG_SIZE / height
    )

    new_width = round(width * ratio)
    new_height = round(height * ratio)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    pad_width = (IMG_SIZE - new_width) / 2
    pad_height = (IMG_SIZE - new_height) / 2

    left = round(pad_width - 0.1)
    top = round(pad_height - 0.1)

    canvas = Image.new(
        "RGB",
        (IMG_SIZE, IMG_SIZE),
        (114, 114, 114)
    )

    canvas.paste(resized, (left, top))

    array = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    array = np.transpose(
        array,
        (2, 0, 1)
    )

    array = np.expand_dims(
        array,
        axis=0
    )

    return array, ratio, left, top


def predict_image(image, conf):

    tensor, ratio, left, top = preprocess_image(image)

    outputs = session.run(
        None,
        {input_name: tensor}
    )

    predictions = outputs[0][0]

    detections = []

    for prediction in predictions:

        x1, y1, x2, y2, confidence, class_id = prediction

        confidence = float(confidence)
        class_id = int(class_id)

        if confidence < conf:
            continue

        if class_id not in CLASS_NAMES:
            continue

        x1 = max(0, min(image.width, (float(x1) - left) / ratio))
        y1 = max(0, min(image.height, (float(y1) - top) / ratio))
        x2 = max(0, min(image.width, (float(x2) - left) / ratio))
        y2 = max(0, min(image.height, (float(y2) - top) / ratio))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": round(confidence, 4),
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            }
        })

    return detections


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

    detections = predict_image(image, conf)

    return {
        "filename": file.filename,
        "image_width": image.width,
        "image_height": image.height,
        "detection_count": len(detections),
        "detections": detections
    }


@app.post("/predict/image")
async def predict_annotated_image(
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

    detections = predict_image(image, conf)

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for detection in detections:

        box = detection["bbox"]

        coordinates = (
            box["x1"],
            box["y1"],
            box["x2"],
            box["y2"]
        )

        label = (
            f'{detection["class_name"]} '
            f'{detection["confidence"]:.2f}'
        )

        draw.rectangle(
            coordinates,
            outline="red",
            width=3
        )

        draw.text(
            (box["x1"], max(0, box["y1"] - 15)),
            label,
            fill="red"
        )

    output = io.BytesIO()

    annotated.save(
        output,
        format="JPEG"
    )

    output.seek(0)

    return StreamingResponse(
        output,
        media_type="image/jpeg"
    )
