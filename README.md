# Road Object Detection on Raspberry Pi 4 (INT8 YOLO11n)

Detects cars, pedestrians, traffic signs and traffic lights. A phone is the camera, the Pi runs the model, and a browser shows the result.

```text
Phone (IP Webcam) --Wi-Fi--> Router --LAN--> Raspberry Pi 4 --> Browser on PC (port 5000)
```

> **Note:** The Raspberry Pi camera had a broken ribbon cable, so a phone is used as the webcam. The IP Webcam app runs a video server on the phone.

## Contents

1. [Setup used](#1-setup-used)
2. [Flash the USB drive](#2-flash-the-usb-drive-pc)
3. [First boot](#3-first-boot)
4. [Make the INT8 model](#4-make-the-int8-model-google-colab)
5. [Copy files to the Pi](#5-copy-files-to-the-pi-pc)
6. [Install on the Pi](#6-install-on-the-pi-once)
7. [Verify the model](#7-verify-the-model-on-the-pi)
8. [Phone camera](#8-phone-camera)
9. [Run detection](#9-run-detection-every-time)
10. [Benchmark](#10-benchmark-optional)
11. [Shut down](#11-shut-down)
12. [Troubleshooting](#12-troubleshooting)
13. [Change the ONNX file](#13-change-the-onnx-file)
14. [Useful commands](#14-useful-commands)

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
| Speed seen | About 1.9 FPS in one live test |

## 2. Flash the USB drive (PC)

1. Open Raspberry Pi Imager and choose **Raspberry Pi 4**, **Raspberry Pi OS (64-bit)** and the USB drive.
2. Set the hostname, username and password.
3. Enable **SSH** with password authentication. Raspberry Pi Connect is not needed.
4. Click **Write**. **This erases the drive.**

## 3. First boot

1. Power off the Pi and remove any SD card.
2. Insert the USB drive, connect the LAN cable to the router, then connect a 5 V 3 A supply.
3. Wait about 5 minutes, then connect from PowerShell or a terminal:

```bash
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

Ignore the class labels in `check.mp4`, because that command uses a different class numbering. For better calibration, add `--calib-frames 320` and use a video of several minutes.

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

## 7. Verify the model on the Pi

```bash
sha256sum best_int8.onnx                           # same as the PC hash
grep -ao QuantizeLinear best_int8.onnx | wc -l     # above 0 = has quantization steps
python -c "from soac.ortrun import OrtDetector; OrtDetector('best_int8.onnx'); print('MODEL OK')"
```

## 8. Phone camera

1. Join the same Wi-Fi/router as the Pi.
2. Install **IP Webcam** and tap **Start server**.
3. Check `http://192.168.18.26:8080/video` in the PC browser.
4. Keep the app open with the screen on.

## 9. Run detection (every time)

On the PC:

```bash
ssh rafay@192.168.18.29
```

Then on the Pi:

```bash
cd ~/edge-road-perception
source ~/yolo/bin/activate
python live.py http://192.168.18.26:8080/video
```

Open `http://192.168.18.29:5000` on the PC. Stop with **Ctrl+C**.

### Class mapping in `live.py`

| Class | Model ID | Project ID |
|---|---|---|
| Car | 2 | 0 |
| Pedestrian | 0 | 1 |
| Traffic sign | 9 | 2 |
| Traffic light | 8 | 3 |

The confidence threshold is 0.25.

## 10. Benchmark (optional)

Put some road images in `~/edge-road-perception/val/`, stop `live.py`, then run:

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
| `Could not resolve hostname` | Use the IP address and check the PC is on the same network |
| `Connection timed out` | Check Pi power, LAN lights, and the IP in the router's device list |
| `yolo/bin/activate: No such file` | Run [section 6](#6-install-on-the-pi-once) |
| `No module named 'cv2'` | Run `source ~/yolo/bin/activate` |
| `No module named 'soac'` | Run from `~/edge-road-perception` |
| `Cannot read the phone stream` | Restart IP Webcam and check its address |
| `Address already in use` | `live.py` is already running; stop it first |
| Low FPS | Use a heat sink or fan, or export with `--imgsz 416` (misses more small objects) |

## 13. Change the ONNX file

This switches `live.py` from `best_int8.onnx` to `best_int8_40_min_vid.onnx`:

```bash
cd ~/edge-road-perception
source ~/yolo/bin/activate
ls -lh *.onnx
sed -i 's/"best_int8.onnx"/"best_int8_40_min_vid.onnx"/' live.py
grep -n "onnx" live.py
```

## 14. Useful commands

### Stop programs

```bash
# Ctrl+C              # stop the running program (use this)
jobs                  # show paused programs (after Ctrl+Z)
kill -9 %1            # kill paused job 1
pgrep -af live.py     # find live.py and its process ID
kill 1234             # kill by ID (use the real number)
pkill -9 -f live.py   # force kill live.py
```

### Files and folders

```bash
pwd                        # current folder
ls -lh                     # list files
cd ..                      # up one folder
cp live.py live.py.bak     # copy
mv old.onnx new.onnx       # move or rename
rm file.txt                # delete (no undo)
nano live.py               # edit
scp file rafay@192.168.18.29:~/    # run on PC: send a file
```

### System information

```bash
hostname -I             # IP address
top                     # CPU and memory use (q to quit)
free -h                 # RAM
df -h                   # storage
vcgencmd measure_temp   # temperature
vcgencmd get_throttled  # 0x0 = no throttling or power problems
```
