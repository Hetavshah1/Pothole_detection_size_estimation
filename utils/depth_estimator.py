import numpy as np

class DepthEstimator:
    @staticmethod
    def estimate(depth_map, bbox):
        """
        Extracts the mean depth from the depth map for a specific bounding box.
        bbox format: [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure coordinates are within image bounds
        h, w = depth_map.shape
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # Extract the region of interest from the depth map
        roi = depth_map[y1:y2, x1:x2]
        
        if roi.size == 0:
            return 0.0
            
        mean_depth = float(np.mean(roi))
        return mean_depth
