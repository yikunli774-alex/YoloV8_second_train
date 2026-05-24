from ultralytics import YOLO
import sys

model = YOLO("yolov8n.pt")

if sys.platform == "darwin":
    device = "mps"
else:
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

print(f"Using device: {device}")

result = model.train(
    data="data.yaml",
    epochs=100,
    batch=-1,
    imgsz=640,
    device=device,
    verbose=True,
)
