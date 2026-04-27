# Pothole Detection & Severity Classification

An end-to-end Python project for real-time pothole detection, size estimation, and depth estimation without using any external hardware sensors.

## Architecture Pipeline
Input Frame → YOLOv8 Detection → MiDaS Depth Estimation → Size Estimation → Severity Classification → Output

## Note on Model Training
This repository is configured to use `yolov8n.pt` by default. However, **the standard YOLOv8 models are trained on the COCO dataset, which does not contain a pothole class**.
To make this work effectively in a real environment, you must:
1. Obtain a dataset of pothole images (e.g., from Roboflow Universe or Kaggle).
2. Train a custom YOLOv8 model on that dataset:
   ```bash
   yolo task=detect mode=train model=yolov8n.pt data=your_pothole_dataset.yaml epochs=50
   ```
3. Place your custom trained weights (e.g., `best.pt`) in the `models/` directory or root, and update `config/config.yaml` to point to it:
   ```yaml
   yolo_model: "best.pt"
   ```

## Note on Depth Estimation
The depth estimated by the MiDaS model is **relative depth**, not absolute metric depth. Therefore, the system uses normalized severity thresholds to classify potholes into LOW, MEDIUM, and HIGH severity. It does not output measurements in meters or feet.

## Setup Instructions

1. **Create and activate a virtual environment (Recommended)**:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure the Application**:
   Edit `config/config.yaml`. By default, it will stream a YouTube video of a road to demonstrate the pipeline.

4. **Run the Application**:
   ```bash
   python main.py
   ```

## Limitations
* Single camera monocular depth estimation lacks absolute scale.
* Running both YOLOv8 and MiDaS concurrently requires significant compute; a GPU is recommended for high FPS.
