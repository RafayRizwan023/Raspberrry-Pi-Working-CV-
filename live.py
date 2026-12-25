"""Phone camera -> YOLO on the Pi -> view in a browser at http://<pi-ip>:5000
Usage: python live.py http://PHONE_IP:8080/video
"""
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from soac.demo import draw_detections
from soac.ortrun import OrtDetector

NAMES = ["car", "pedestrian", "traffic sign", "traffic light"]
det = OrtDetector("best_int8.onnx", threads=4,
                  class_map={2: 0, 0: 1, 9: 2, 8: 3}, display_names=NAMES)

latest = None   # newest frame from the phone
output = None   # newest annotated JPEG


def grab(url):
    """Keep only the newest frame, so a slow model does not build up delay."""
    global latest
    while True:
        cap = cv2.VideoCapture(url)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            latest = frame
        cap.release()
        print("Cannot read the phone stream, retrying...")
        time.sleep(2)


def detect():
    global latest, output
    while True:
        frame, latest = latest, None
        if frame is None:
            time.sleep(0.01)
            continue
        start = time.time()
        dets, _ = det(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), conf=0.25)
        img = draw_detections(frame, dets, det.names, 640)
        fps = 1 / (time.time() - start)
        cv2.putText(img, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        output = cv2.imencode(".jpg", img)[1].tobytes()


class Stream(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        sent = None
        try:
            while True:
                if output is not None and output is not sent:
                    sent = output
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + sent + b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    threading.Thread(target=grab, args=(sys.argv[1],), daemon=True).start()
    threading.Thread(target=detect, daemon=True).start()
    print("Open http://<pi-ip>:5000 in your browser. Ctrl+C to stop.")
    ThreadingHTTPServer(("0.0.0.0", 5000), Stream).serve_forever()
