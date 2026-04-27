import cv2
from models.yolo_model_loader import YOLOLoader
from models.midas_loader import MiDaSLoader
from utils.size_estimator import SizeEstimator
from utils.depth_estimator import DepthEstimator

class PotholeAgent:
    def __init__(self, config):
        self.config = config
        self.yolo = YOLOLoader(model_path=config.get("yolo_model", "yolov8n.pt"))
        self.midas = MiDaSLoader(model_type=config.get("midas_model", "MiDaS_small"))

    def process_frame(self, frame):
        # 1. Detect potholes
        results = self.yolo.detect(frame)
        
        detections_data = []
        
        # 2. If there are detections, estimate depth for the frame
        if len(results.boxes) > 0:
            depth_map = self.midas.estimate_depth(frame)
            
            for box in results.boxes:
                # get box coordinates in (left, top, right, bottom) format
                b = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, b)
                
                # Confidence and class
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # 3. Estimate size
                area = SizeEstimator.estimate([x1, y1, x2, y2])
                
                # 4. Estimate depth for this bounding box
                mean_depth = DepthEstimator.estimate(depth_map, [x1, y1, x2, y2])
                
                detections_data.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": cls,
                    "area_pixels": area,
                    "relative_depth": mean_depth
                })
                
        return detections_data
