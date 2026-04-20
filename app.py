import io
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import uvicorn
import os

app = FastAPI()

# Load model - priorities: 1. best.pt 2. yolov8n.pt
model_path = "best.pt" if os.path.exists("best.pt") else "yolov8n.pt"
model = YOLO(model_path)

@app.get("/health")
def health():
    return {"status": "ready", "model": model_path}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Read and Resize to save RAM (512MB limit)
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    
    # Resize to 416 to keep memory footprint low
    img.thumbnail((416, 416))
    
    # 2. Inference
    results = model.predict(img, imgsz=416, conf=0.25)
    
    # 3. Clean JSON Output
    detections = []
    for r in results:
        for box in r.boxes:
            coords = box.xyxy[0].tolist()
            detections.append({
                "label": r.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "box": [int(x) for x in coords]
            })
            
    return {"detections": detections, "count": len(detections)}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
