class SizeEstimator:
    @staticmethod
    def estimate(bbox):
        """
        Estimates the pixel area of a bounding box.
        bbox format: [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height
        return float(area)
