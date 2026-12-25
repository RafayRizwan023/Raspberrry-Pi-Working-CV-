# Road object detection on Raspberry Pi 4 (INT8 YOLO11n)

Detects cars, pedestrians, traffic signs and traffic lights. A phone is the camera, the Pi runs the model, and a browser shows the result.

```
Phone (IP Webcam) --Wi-Fi--> Router --LAN--> Raspberry Pi 4 --> Browser on PC (port 5000)
```
using Phone as the Webcam for raspberry had a broken ribbion cable. used the phone by using a IP webcam app and starting a sever on it.s

## 1. Setup used

| Item | Value |
|---|---|
| Board | Raspberry Pi 4 Model B |
| Boot device | Kingston DataTraveler USB drive (blue USB 3.0 port) |
| OS | Raspberry Pi OS (64-bit) |
| Access | SSH over the network, no monitor |
| User / hostname | `rafay` / `rafay` |
| Pi IP / phone IP | `192.168.18.29` / `192.168.18.26` (these can change) |
| Model | YOLO11n pretrained on BDD100K (`dronefreak/bdd100k-yolo11n`, AGPL-3.0) |
| Precision / input | INT8 / 384 x 640 |
| Calibration | 18 video frames vs 300 frames (300+ recommended) |
| Speed seen | about 1.9 FPS in one live test |



## 2. Flash the USB drive (PC)

1. Open Raspberry Pi Imager and choose **Raspberry Pi 4**, **Raspberry Pi OS (64-bit)** and the USB drive.
2. Set the hostname, username and password.
3. Enable **SSH** with password authentication. Raspberry Pi Connect is not needed.
4. Click **Write**. This erases the drive.

## 3. First boot

1. Power off the Pi and remove any SD card.
2. Insert the USB drive, connect the LAN cable to the router, then connect a 5 V 3 A supply.
3. Wait about 5 minutes, then from PowerShell:

```powershell or Terminal
ssh rafay@192.168.18.29
```

Type `yes` the first time. The password does not show as you type.

## 4. Make the INT8 model (Google Colab)

Upload `cv_roj.zip` and a road video `road.mp4`, then run:

```python
%cd /content
!unzip -oq cv_roj.zip
%cd edge-road-perception
!pip -q install -r requirements.txt
!python run.py instant --weights bdd/best.pt --source /content/road.mp4 --work-dir work/bdd --max-frames 100 --no-show --save check.mp4
from google.colab import files
files.download('bdd/best_int8.onnx')
```

Ignore the class labels in `check.mp4`: that command uses a different class numbering. For better calibration add `--calib-frames 320` and use a video of several minutes.

## 5. Copy files to the Pi (PC)

```powershell
cd "G:\NUST MASTERS\Semester 3\CV\Project Files"
scp cv_roj.zip live.py best_int8.onnx rafay@192.168.18.29:~/
Get-FileHash best_int8.onnx
```

## 6. Install on the Pi (once)

```bash 
cd ~
sudo apt update
sudo apt install -y unzip python3-venv
unzip -o cv_roj.zip
mv live.py best_int8.onnx edge-road-perception/
cd edge-road-perception
python3 -m venv ~/yolo
source ~/yolo/bin/activate
pip install onnxruntime numpy opencv-python-headless psutil pyyaml pillow
```

## 7. Verify the model on Pi

```bash
sha256sum best_int8.onnx                      # same as the PC hash
grep -ao QuantizeLinear best_int8.onnx | wc -l   # above 0 = has quantization steps
python -c "from soac.ortrun import OrtDetector; OrtDetector('best_int8.onnx'); print('MODEL OK')"
```

## 8. Phone camera 
1. Join the same Wi-Fi/router as the Pi.
2. Install **IP Webcam** and tap **Start server**.
3. Check `http://192.168.18.26:8080/video` in the PC browser.
4. Keep the app open with the screen on.

## 9. Run detection (every time)
```bash
ssh rafay@192.168.18.29
cd ~/edge-road-perception
source ~/yolo/bin/activate
python live.py http://192.168.18.26:8080/video
```

The first line is typed on the PC; the rest run on the Pi. Then open `http://192.168.18.29:5000` on the PC. Stop with **Ctrl+C**.

Class mapping in `live.py` (model ID to project ID): car 2 to 0, pedestrian 0 to 1, traffic sign 9 to 2, traffic light 8 to 3. The confidence threshold is 0.25.

## 10. Benchmark (optional)

Put some road images in `~/edge-road-perception/val/`, stop `live.py`, then:

```bash
python -m soac.bench --worker --model best_int8.onnx --threads 4 --runs 200 --images val/*.jpg
vcgencmd get_throttled    # 0x0 = no throttling or power problems since boot
```

## 11. Shut down

```bash
sudo shutdown -h now
```

Wait for the green LED to stop blinking before removing power.

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not resolve hostname` | Use the IP address; check the PC is on the same network |
| `Connection timed out` | Check Pi power, LAN lights, and the IP in the router's device list |
| `yolo/bin/activate: No such file` | Run section 6 |
| `No module named 'cv2'` | Run `source ~/yolo/bin/activate` |
| `No module named 'soac'` | Run from `~/edge-road-perception` |
| `Cannot read the phone stream` | Restart IP Webcam and check its address |
| `Address already in use` | `live.py` is already running; stop it first |
| Low FPS | Use a heat sink or fan, or export with `--imgsz 416` (misses more small objects) |


## addnitional Help
# to change the Onnx File 
cd ~/edge-road-perception
source ~/yolo/bin/activate
ls -lh *.onnx
sed -i 's/"best_int8.onnx"/"best_int8_40_min_vid.onnx"/' live.py
grep -n "onnx" live.py

## additionl commands

# Ctrl+C                # stop the running program (use this)
jobs                    # show paused programs (after Ctrl+Z)
kill -9 %1              # kill paused job 1
pgrep -af live.py       # find live.py and its process ID
kill 1234               # kill by ID (use the real number)
pkill -9 -f live.py     # force kill live.py


pwd                     # current folder
ls -lh                  # list files
cd ..                   # up one folder
cp live.py live.py.bak  # copy
mv old.onnx new.onnx    # move or rename
rm file.txt             # delete (no undo)
nano live.py            # edit
scp file rafay@192.168.18.29:~/   # from PC: send a file


hostname -I             # IP address
top                     # CPU and memory use (q to quit)
free -h                 # RAM
df -h                   # storage
vcgencmd measure_temp   # temperature
vcgencmd get_throttled  # 0x0 = no throttling or power problems