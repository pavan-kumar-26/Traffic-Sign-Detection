import csv
import os
from typing import List, Tuple

import cv2

DATA_ROOT = os.path.join('datasets', 'indian_signs')
IM_DIRS = [os.path.join(DATA_ROOT, 'images', 'train'), os.path.join(DATA_ROOT, 'images', 'val')]
LB_DIRS = [os.path.join(DATA_ROOT, 'labels', 'train'), os.path.join(DATA_ROOT, 'labels', 'val')]
OUT_DIR = os.path.join('datasets', 'refine_crops')
CSV_PATH = os.path.join(OUT_DIR, 'refine.csv')

# Existing classes we want to refine from generic to specific
CLASS_LIST_PATH = os.path.join('datasets', 'indian_signs', 'classes.txt')


def list_images(directory: str) -> List[str]:
	return sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])


def label_path_for(image_path: str, label_dir: str) -> str:
	base = os.path.splitext(os.path.basename(image_path))[0] + '.txt'
	return os.path.join(label_dir, base)


def read_labels(label_path: str) -> List[Tuple[int, float, float, float, float]]:
	if not os.path.exists(label_path):
		return []
	rows: List[Tuple[int, float, float, float, float]] = []
	with open(label_path, 'r', encoding='utf-8') as f:
		for line in f:
			parts = line.strip().split()
			if len(parts) != 5:
				continue
			cls_id = int(parts[0])
			xc, yc, bw, bh = map(float, parts[1:])
			rows.append((cls_id, xc, yc, bw, bh))
	return rows


def xywhn_to_xyxy(xc: float, yc: float, bw: float, bh: float, w: int, h: int) -> Tuple[int, int, int, int]:
	x1 = max(0, int((xc - bw / 2.0) * w))
	y1 = max(0, int((yc - bh / 2.0) * h))
	x2 = min(w - 1, int((xc + bw / 2.0) * w))
	y2 = min(h - 1, int((yc + bh / 2.0) * h))
	return x1, y1, x2, y2


def main() -> None:
	os.makedirs(OUT_DIR, exist_ok=True)
	# Optional: save current classes list alongside
	if os.path.exists(CLASS_LIST_PATH):
		try:
			with open(CLASS_LIST_PATH, 'r', encoding='utf-8') as fsrc, open(os.path.join(OUT_DIR, 'classes.txt'), 'w', encoding='utf-8') as fdst:
				fdst.write(fsrc.read())
		except Exception:
			pass

	with open(CSV_PATH, 'w', newline='', encoding='utf-8') as csvfile:
		writer = csv.writer(csvfile)
		writer.writerow(['crop_path', 'source_image', 'old_class_id', 'suggested_new_class', 'notes'])
		for im_dir, lb_dir in zip(IM_DIRS, LB_DIRS):
			for img_path in list_images(im_dir):
				img = cv2.imread(img_path)
				if img is None:
					continue
				h, w = img.shape[:2]
				lbl_path = label_path_for(img_path, lb_dir)
				labels = read_labels(lbl_path)
				for idx, (cls_id, xc, yc, bw, bh) in enumerate(labels):
					x1, y1, x2, y2 = xywhn_to_xyxy(xc, yc, bw, bh, w, h)
					crop = img[y1:y2, x1:x2]
					if crop.size == 0:
						continue
					crop_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_{idx}.jpg"
					crop_path = os.path.join(OUT_DIR, crop_name)
					cv2.imwrite(crop_path, crop)
					writer.writerow([crop_path.replace('\\', '/'), img_path.replace('\\', '/'), cls_id, '', ''])
	print(f"Exported crops and refine CSV to: {OUT_DIR}")


if __name__ == '__main__':
	main()


