from ultralytics import YOLO

model = YOLO("runs/detect/train-2/weights/best.pt")  # Load the best model from training

print("Model loaded successfully. Starting prediction...")

model.predict(source="test_pic_1.jpg", conf=0.5, iou = 0.1, save=True, show=True)
