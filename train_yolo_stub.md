### Training YOLO on Indian Traffic Signs (Stub)

1) Prepare data in YOLO format:
- Images: `datasets/indian_signs/images/train`, `datasets/indian_signs/images/val`
- Labels (same names, `.txt` per image): `datasets/indian_signs/labels/train`, `datasets/indian_signs/labels/val`
- Each label line: `class_id x_center y_center width height` normalized 0..1

2) Create a dataset YAML, e.g. `datasets/indian_signs.yaml`:

```yaml
path: datasets/indian_signs
train: images/train
val: images/val
names:
  0: Stop
  1: No Entry
  2: No Parking
  3: SpeedLimit40
  4: Pedestrian Crossing
  # ... extend with your classes
```

3) Install deps and train:

```bash
pip install -r requirements.txt
# Install appropriate torch build if requested by ultralytics
# Example CPU-only (Windows):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

python -m ultralytics.cfg  # optional: verify install

# Train with YOLOv8n as a starting point
yolo task=detect mode=train model=yolov8n.pt data=datasets/indian_signs.yaml epochs=100 imgsz=640 batch=16 device=auto
```

4) Use the best weights:

```bash
python detect_and_announce.py --model runs/detect/train/weights/best.pt --conf 0.35 --show
```

Tips:
- Increase `imgsz` or switch to `yolov8s.pt` for accuracy (slower)
- Balance classes and add augmentations for lighting/angles
- Evaluate mAP and inspect confusion matrix to address confusions


