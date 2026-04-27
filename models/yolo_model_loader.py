from ultralytics import YOLO

class YOLOLoader:
    def __init__(self, model_path="yolov8n.pt"):
        """
        Initialize the YOLOv8 model.
        NOTE: yolov8n.pt is trained on COCO, which does NOT have a pothole class.
        For real pothole detection, you must provide a custom trained model.
        """
        self.model = YOLO(model_path)
        
    def detect(self, frame):
        """
        Run inference on a single frame.
        """
        results = self.model(frame, verbose=False)
        return results[0] # Return the first result (single frame)
