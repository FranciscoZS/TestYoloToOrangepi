from roboflow import Roboflow

from ultralytics import YOLO
import torch


#rf = Roboflow(api_key="GzCov6WBPCdfXo5pb7KP")
#project = rf.workspace("tt-f6zcp").project("tt-duff5")
#dataset = project.version(1).download("yolov8")



# Entrenar el modelo
if __name__ == '__main__':
    # Cargar modelo preentrenado (YOLOv8n es el más liviano)
    model = YOLO("yolov8n.pt")  # Usar "yolov8s.pt" para más precisión (pero más lento)
    results = model.train(
        data=r"TT-1\data.yaml",  # Archivo con las clases y paths
        epochs=3,  # Número de iteraciones
        imgsz=640,  # Tamaño de imagen
        pretrained=True,
        batch=16,    # Tamaño de lote (depende de la RAM de Colab)
        patience=20,
        optimizer='auto',
        amp=False,
        device=0,
        plots=True,
        name="salon_detection_Q"  # Nombre del experimento
    )
    model.export(format="ncnn")  # O "engine" si usas TensorRT
