import os
import sys
from pathlib import Path

# 1. Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# CRITICAL: Force FFmpeg to use TCP instead of UDP for RTSP.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import time
import threading
from dotenv import load_dotenv

from config.settings import MODEL_PATH, YOLO_CONF_THRESHOLD
from ultralytics import YOLO

# Load environment variables
load_dotenv()

class CameraStream:
    """Reads frames from an RTSP stream in a background thread to prevent lag."""
    def __init__(self, name, rtsp_url):
        self.name = name
        self.rtsp_url = rtsp_url
        self.cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Reduce latency
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open stream: {name}")
            
        self.frame = None
        self.ret = False
        self.running = True
        
        # Start the background thread
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
                self.ret = True
            else:
                time.sleep(0.01)

    def read(self):
        return self.ret, self.frame

    def release(self):
        self.running = False
        self.thread.join()
        self.cap.release()

def run_live_monitor(url1, url2):
    print("[+] Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))
    
    print("[+] Connecting to NVR 1...")
    stream1 = CameraStream("NVR 1", url1)
    
    print("[+] Connecting to NVR 2...")
    stream2 = CameraStream("NVR 2", url2)
    
    print("[+] Streams connected. Waiting for first frames...")
    
    frame_count = 0
    process_every = 5 
    
    while True:
        ret1, frame1 = stream1.read()
        ret2, frame2 = stream2.read()
        
        if not ret1 or not ret2 or frame1 is None or frame2 is None:
            time.sleep(0.01)
            continue
            
        frame_count += 1
        
        if frame_count % process_every == 0:
            # Run YOLO on NVR 1
            res1 = model(frame1, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]
            for box in res1.boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame1, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
            # Run YOLO on NVR 2
            res2 = model(frame2, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]
            for box in res2.boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame2, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Show both streams
        cv2.imshow("NVR 1 - Ch 1", frame1)
        cv2.imshow("NVR 2 - Ch 1", frame2)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stream1.release()
    stream2.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Load from .env and encode the password (@ -> %40)
    ip1 = os.getenv("NVR1_IP", "192.168.1.110")
    user1 = os.getenv("NVR1_USER", "admin")
    pass1 = os.getenv("NVR1_PASS", "").replace("@", "%40")
    
    ip2 = os.getenv("NVR2_IP", "192.168.1.111")
    user2 = os.getenv("NVR2_USER", "admin")
    pass2 = os.getenv("NVR2_PASS", "").replace("@", "%40")

    URL_1 = f"rtsp://{user1}:{pass1}@{ip1}:554/cam/realmonitor?channel=1&subtype=1"
    URL_2 = f"rtsp://{user2}:{pass2}@{ip2}:554/cam/realmonitor?channel=1&subtype=1"
    
    run_live_monitor(URL_1, URL_2)