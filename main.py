import cv2
import yaml
import json
import time
import yt_dlp
from agent.pothole_agent import PotholeAgent

def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_youtube_stream_url(url):
    ydl_opts = {'format': 'bestvideo[ext=mp4]/best'}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return info['url']

def draw_visualizations(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        depth = det["relative_depth"]
        area = det["area_pixels"]
        
        color = (0, 0, 255) # Red
            
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label = f"Depth: {depth:.2f} | Area: {area:.0f}"
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    return frame

def main():
    config = load_config()
    
    agent = PotholeAgent(config)
    
    video_source = config.get("video_source", 0)
    
    print(f"Opening video source: {video_source}")
    if isinstance(video_source, str) and ("youtube.com" in video_source or "youtu.be" in video_source):
        print("Extracting YouTube stream URL...")
        stream_url = get_youtube_stream_url(video_source)
        cap = cv2.VideoCapture(stream_url)
    else:
        # It's a local file or webcam index
        try:
            video_source = int(video_source)
        except ValueError:
            pass
        cap = cv2.VideoCapture(video_source)
        
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return
        
    print("Starting video processing... Press 'q' to quit.")
    
    # For FPS calculation
    prev_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream.")
            break
            
        # Process the frame
        detections = agent.process_frame(frame)
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        if detections:
            # Print structured JSON output to console
            print(json.dumps(detections, indent=2))
            
        # Draw on frame
        frame = draw_visualizations(frame, detections)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow("Pothole Detection & Severity", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
