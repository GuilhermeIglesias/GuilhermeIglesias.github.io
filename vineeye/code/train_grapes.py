from ultralytics import YOLO

# Carrega o modelo base
model = YOLO("yolo12n.pt")

# Treina com o teu dataset de uvas
model.train(
    data="C:/Users/guiir/Downloads/grape.v1i.yolov8/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="vineeye_uvas"
)