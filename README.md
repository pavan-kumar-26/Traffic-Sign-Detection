### Roadside Traffic Sign Detection and Recognition (Indian Signs)

Detect Indian traffic signs from a webcam in real time and announce them via text-to-speech.

#### Setup

1) Install Python 3.10+ and pip.
2) In the project directory:

```bash
pip install -r requirements.txt
# If ultralytics asks for torch, install a matching build (CPU example):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

#### Run demo

```bash
python detect_and_announce.py --model yolov8n.pt --conf 0.35 --device auto --show
```

- Press 'q' to quit.
- Detected signs are outlined and spoken with cooldown to avoid repeats.

Use your trained weights:

```bash
python detect_and_announce.py --model runs/detect/train/weights/best.pt --conf 0.35 --show
```

#### Files
- `detect_and_announce.py`: YOLO webcam detection + throttled TTS.
- `tts.py`: Threaded pyttsx3 speech queue.
- `sign_messages.py`: Maps dataset class names to spoken phrases.
- `train_yolo_stub.md`: Data format and training guidance for Ultralytics YOLO.
- `requirements.txt`: Python dependencies.

#### Tips
- Start with `yolov8n.pt` for speed; fine-tune on Indian signs for accuracy.
- If FPS is low, try `--img 640`, smaller models, or CPU torch builds optimized for your machine.


