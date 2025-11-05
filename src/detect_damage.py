from ultralytics import YOLO

class DamageDetector:
    def __init__(self, weights_path):
        self.model = YOLO(weights_path)

    def infer(self, frame):
        result = self.model.predict(frame, conf=0.25, verbose=False)[0]
        return result
