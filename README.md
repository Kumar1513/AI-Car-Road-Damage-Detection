# AI Car: Real-Time Lane + Road Damage Detection

This system identifies lane boundaries and detects road surface damages (potholes & cracks) in real-time using a hybrid approach combining Classical Computer Vision and Deep Learning.

## 🚗 Features
- Real-time lane detection using Canny + Hough Transform.
- YOLOv8-based damaged road detection (D00, D10, D20, D40 classes).
- Works on dashcam, CCTV, and live webcam feeds.
- Outputs processed video with AR overlays.

## 🧠 Architecture
1. Input Video Stream
2. Lane Detection (OpenCV Pipeline)
3. Road Damage Detection (YOLOv8 Custom Trained)
4. AR Overlay & HUD
5. Output Render (result.mp4)

## 🗂 Dataset Used
- RDD2022 — Global Road Damage Dataset (Potholes & Crack Types)
- Trained using Google Colab + YOLOv8

## ⚙ Tech Stack
`Python`, `OpenCV`, `YOLOv8`, `Ultralytics`, `Google Colab`

## 📦 How to Run


## 🎥 Output Example
*(Place your result.mp4 or screenshot here later)*

## 🚀 Future Improvements
- Deploy as a mobile road scanning app
- Add more road damage class types
- Live navigation voice warnings
