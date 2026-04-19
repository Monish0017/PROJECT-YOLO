from ultralytics import YOLO

def main():
    print("Initialize YOLOv8n for Traffic Cone detection")
    model = YOLO("yolov8n.pt")
    
    # Train the model for multiple epochs using GPU (device=0)
    print("Starting Fine-tuning loop...")
    results = model.train(
        data="traffic_cone.yaml",
        epochs=2,
        imgsz=640,
        device="cpu",
        batch=4,
        name="cone_detection"
    )
    print("Training finished! Evaluating model...")
    
    metrics = model.val()
    print("Evaluation Results:", metrics)
    print("Trained weights are located in runs/detect/cone_detection/weights/best.pt")

if __name__ == "__main__":
    main()
