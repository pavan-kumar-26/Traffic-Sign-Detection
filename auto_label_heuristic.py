import os
from typing import List, Tuple

import cv2
import numpy as np

TRAIN_IMG_DIR = os.path.join('datasets', 'indian_signs', 'images', 'train')
VAL_IMG_DIR = os.path.join('datasets', 'indian_signs', 'images', 'val')
TRAIN_LBL_DIR = os.path.join('datasets', 'indian_signs', 'labels', 'train')
VAL_LBL_DIR = os.path.join('datasets', 'indian_signs', 'labels', 'val')

# Placeholder class ids: adjust to your classes.txt ordering
CLASS_SPEED_LIMIT = 3  # SpeedLimit20 as placeholder; refine later
CLASS_WARNING = 11     # Pedestrian Crossing placeholder for warnings; refine later


def list_images(directory: str) -> List[str]:
	paths = []
	for name in os.listdir(directory):
		lower = name.lower()
		if lower.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
			paths.append(os.path.join(directory, name))
	return sorted(paths)


def write_yolo_labels(img_path: str, out_dir: str, dets: List[Tuple[int, float, float, float, float]]) -> None:
	img = cv2.imread(img_path)
	if img is None:
		return
	h, w = img.shape[:2]
	os.makedirs(out_dir, exist_ok=True)
	base = os.path.splitext(os.path.basename(img_path))[0] + '.txt'
	out_path = os.path.join(out_dir, base)
	lines = []
	for cls_id, x1, y1, x2, y2 in dets:
		xc = (x1 + x2) / 2.0 / w
		yc = (y1 + y2) / 2.0 / h
		bw = (x2 - x1) / w
		bh = (y2 - y1) / h
		lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
	with open(out_path, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))


def find_red_masks(hsv: np.ndarray) -> np.ndarray:
	# Red wraps around HSV hue range; combine two ranges
	lower1 = np.array([0, 70, 50])
	upper1 = np.array([10, 255, 255])
	lower2 = np.array([170, 70, 50])
	upper2 = np.array([180, 255, 255])
	mask1 = cv2.inRange(hsv, lower1, upper1)
	mask2 = cv2.inRange(hsv, lower2, upper2)
	mask = cv2.bitwise_or(mask1, mask2)
	mask = cv2.medianBlur(mask, 5)
	return mask


def detect_circles(image: np.ndarray, mask: np.ndarray) -> List[Tuple[int, int, int]]:
	# Use masked image for circle detection
	masked = cv2.bitwise_and(image, image, mask=mask)
	gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
	gray = cv2.GaussianBlur(gray, (9, 9), 2)
	circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=100, param2=30, minRadius=8, maxRadius=300)
	if circles is not None:
		return [(int(x), int(y), int(r)) for x, y, r in np.round(circles[0, :]).astype("int")]
	return []


def detect_triangles(mask: np.ndarray) -> List[np.ndarray]:
	contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	triangles = []
	for cnt in contours:
		peri = cv2.arcLength(cnt, True)
		if peri < 60:
			continue
		approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
		if len(approx) == 3:
			triangles.append(approx)
	return triangles


def autolabel_dir(img_dir: str, lbl_dir: str) -> int:
	wrote = 0
	for img_path in list_images(img_dir):
		img = cv2.imread(img_path)
		if img is None:
			continue
		hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
		red_mask = find_red_masks(hsv)

		# Circles -> speed limit-like
		circle_dets = []
		for x, y, r in detect_circles(img, red_mask):
			x1 = max(0, x - r)
			y1 = max(0, y - r)
			x2 = min(img.shape[1] - 1, x + r)
			y2 = min(img.shape[0] - 1, y + r)
			circle_dets.append((CLASS_SPEED_LIMIT, float(x1), float(y1), float(x2), float(y2)))

		# Triangles -> warning-like
		tri_dets = []
		for tri in detect_triangles(red_mask):
			x, y, w, h = cv2.boundingRect(tri)
			tri_dets.append((CLASS_WARNING, float(x), float(y), float(x + w), float(y + h)))

		all_dets = circle_dets + tri_dets
		if all_dets:
			write_yolo_labels(img_path, lbl_dir, all_dets)
			wrote += 1
	return wrote


def main() -> None:
	train_w = autolabel_dir(TRAIN_IMG_DIR, TRAIN_LBL_DIR)
	val_w = autolabel_dir(VAL_IMG_DIR, VAL_LBL_DIR)
	print(f'Heuristic auto-labeled files -> train: {train_w}, val: {val_w}')


if __name__ == '__main__':
	main()


