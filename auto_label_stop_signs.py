import os
from typing import List

import cv2
from ultralytics import YOLO

TRAIN_IMG_DIR = os.path.join('datasets', 'indian_signs', 'images', 'train')
VAL_IMG_DIR = os.path.join('datasets', 'indian_signs', 'images', 'val')
TRAIN_LBL_DIR = os.path.join('datasets', 'indian_signs', 'labels', 'train')
VAL_LBL_DIR = os.path.join('datasets', 'indian_signs', 'labels', 'val')

STOP_CLASS_NAME = 'stop sign'  # COCO class name in yolov8n.pt
STOP_CLASS_ID_TARGET = 0       # our dataset classes.txt index for Stop


def list_images(directory: str) -> List[str]:
	paths = []
	for name in os.listdir(directory):
		lower = name.lower()
		if lower.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
			paths.append(os.path.join(directory, name))
	return sorted(paths)


def write_yolo_labels(img_path: str, out_dir: str, dets: List[List[float]]) -> None:
	img = cv2.imread(img_path)
	if img is None:
		return
	h, w = img.shape[:2]
	os.makedirs(out_dir, exist_ok=True)
	base = os.path.splitext(os.path.basename(img_path))[0] + '.txt'
	out_path = os.path.join(out_dir, base)
	lines = []
	for x1, y1, x2, y2, conf in dets:
		xc = (x1 + x2) / 2.0 / w
		yc = (y1 + y2) / 2.0 / h
		bw = (x2 - x1) / w
		bh = (y2 - y1) / h
		# class_id x_center y_center width height
		lines.append(f"{STOP_CLASS_ID_TARGET} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
	with open(out_path, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))


def autolabel_for_dir(model: YOLO, img_dir: str, lbl_dir: str, conf_thr: float = 0.35) -> int:
	count = 0
	for img_path in list_images(img_dir):
		results = model.predict(source=img_path, conf=conf_thr, imgsz=640, device='cpu', verbose=False)
		stop_dets: List[List[float]] = []
		for r in results:
			if r.boxes is None or r.boxes.shape[0] == 0:
				continue
			for box in r.boxes:
				if box.cls is None:
					continue
				cls_id = int(box.cls[0].item())
				# COCO class id 11 is 'stop sign' in yolov8n names
				if not hasattr(model, 'names') or cls_id not in model.names or model.names[cls_id] != STOP_CLASS_NAME:
					continue
				x1, y1, x2, y2 = box.xyxy[0].tolist()
				conf = float(box.conf[0].item()) if box.conf is not None else 0.0
				stop_dets.append([x1, y1, x2, y2, conf])
		if stop_dets:
			write_yolo_labels(img_path, lbl_dir, stop_dets)
			count += 1
	return count


def main() -> None:
	model = YOLO('yolov8n.pt')
	train_count = autolabel_for_dir(model, TRAIN_IMG_DIR, TRAIN_LBL_DIR)
	val_count = autolabel_for_dir(model, VAL_IMG_DIR, VAL_LBL_DIR)
	print(f'Auto-labeled stop signs -> train: {train_count}, val: {val_count}')


if __name__ == '__main__':
	main()


