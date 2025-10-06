### Labeling Guide (YOLO format)

1) Install LabelImg (first time only):

```powershell
pip install labelImg
```

2) Launch LabelImg with our dataset:

```powershell
labelImg datasets/indian_signs/images/train datasets/indian_signs/labels/train -O datasets/indian_signs/classes.txt
```

- If the classes list is not auto-loaded: open `datasets/indian_signs/classes.txt` from the app (Open->PascalVOC/YOLO->Change Save Dir->Open Predefined Classes File).
- Ensure `YOLO` is selected as output format (Menu: View -> YOLO). Labels must be saved alongside the images in `labels/train`.

3) Draw boxes and assign class for each traffic sign:
- One line per sign: `class_id x_center y_center width height` normalized 0..1
- Save for each image; a `.txt` with the same base name will be created under `labels/train`.

4) Create a small validation split:
- Move ~20% of labeled images and their matching `.txt` files to:
  - images/val
  - labels/val

5) Verify a sample label file (example content):
```
0 0.512 0.438 0.120 0.180  # Stop
3 0.230 0.550 0.090 0.120  # SpeedLimit20
```

6) Train YOLOv8:

```powershell
# from project root
yolo task=detect mode=train model=yolov8n.pt data=datasets/indian_signs.yaml epochs=60 imgsz=640 batch=16 device=cpu
```

7) Run the demo with the trained model:

```powershell
py detect_and_announce.py --model runs/detect/train/weights/best.pt --device cpu --show --cooldown 0 --allowed "Stop,No Entry,No Parking,SpeedLimit20,SpeedLimit30,SpeedLimit40,SpeedLimit50,SpeedLimit60,SpeedLimit80,Sharp Turn Left,Sharp Turn Right,Pedestrian Crossing,Give Way,School Ahead"
```

Tips:
- Keep boxes tight around the sign. Include the red border if present.
- Label all visible signs per image. Skip non-sign objects.
- If class names change, update `datasets/indian_signs.yaml` and `sign_messages.py` accordingly.


