import cv2
import os
from lane_cv import detect_lanes
from detect_damage import DamageDetector

def process(video_path, weights_path, out_path):

    print("🔍 Checking paths...")
    print("Video path:", video_path)
    print("Model path:", weights_path)
    print("Output path:", out_path)

    if not os.path.exists(video_path):
        print("❌ ERROR: Video not found at:", video_path)
        return
    
    if not os.path.exists(weights_path):
        print("❌ ERROR: best.pt model not found at:", weights_path)
        return

    print("✅ Paths are correct. Loading video and model...")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ ERROR: Could not open video file.")
        return

    det = DamageDetector(weights_path)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    print("▶️ Processing started...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        lane_frame = detect_lanes(frame)
        result = det.infer(lane_frame)
        final_frame = result.plot()
        writer.write(final_frame)

    cap.release()
    writer.release()
    print("✅ Processing Complete →", out_path)

if __name__ == "__main__":
    process(
        r"C:\Users\Kumar Ganesh\Downloads\AI_Car_Project\data\road_video\sample.mp4",
        r"C:\Users\Kumar Ganesh\Downloads\AI_Car_Project\models\best.pt",
        r"C:\Users\Kumar Ganesh\Downloads\AI_Car_Project\outputs\result.mp4"
    )