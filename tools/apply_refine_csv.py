import csv
import os
from typing import Dict, List, Tuple

DATA_ROOT = os.path.join('datasets', 'indian_signs')
IM_DIRS = [os.path.join(DATA_ROOT, 'images', 'train'), os.path.join(DATA_ROOT, 'images', 'val')]
LB_DIRS = [os.path.join(DATA_ROOT, 'labels', 'train'), os.path.join(DATA_ROOT, 'labels', 'val')]
REFINE_CSV = os.path.join('datasets', 'refine_crops', 'refine.csv')

# Map class name to id from classes.txt
CLASS_LIST_PATH = os.path.join('datasets', 'indian_signs', 'classes.txt')


def load_class_to_id() -> Dict[str, int]:
	mapping: Dict[str, int] = {}
	with open(CLASS_LIST_PATH, 'r', encoding='utf-8') as f:
		for idx, line in enumerate(f):
			name = line.strip()
			if name:
				mapping[name] = idx
	return mapping


def label_path_for(image_path: str, label_dir: str) -> str:
	base = os.path.splitext(os.path.basename(image_path))[0] + '.txt'
	return os.path.join(label_dir, base)


def read_labels(label_path: str) -> List[List[float]]:
	rows: List[List[float]] = []
	if not os.path.exists(label_path):
		return rows
	with open(label_path, 'r', encoding='utf-8') as f:
		for line in f:
			parts = line.strip().split()
			if len(parts) == 5:
				rows.append([float(x) for x in parts])
	return rows


def write_labels(label_path: str, rows: List[List[float]]) -> None:
	os.makedirs(os.path.dirname(label_path), exist_ok=True)
	with open(label_path, 'w', encoding='utf-8') as f:
		for r in rows:
			f.write(' '.join(str(x if i > 0 else int(x)) for i, x in enumerate(r)) + '\n')


def main() -> None:
	name_to_id = load_class_to_id()
	# Build quick lookup: image -> label file, and an index counter per image to map crops back to lines
	image_to_dir = {os.path.join(IM_DIRS[0], fn): LB_DIRS[0] for fn in os.listdir(IM_DIRS[0])}
	image_to_dir.update({os.path.join(IM_DIRS[1], fn): LB_DIRS[1] for fn in os.listdir(IM_DIRS[1])})

	updated = 0
	with open(REFINE_CSV, 'r', encoding='utf-8') as f:
		reader = csv.DictReader(f)
		for row in reader:
			img_path = row['source_image']
			new_cls_name = (row.get('suggested_new_class') or '').strip()
			if not new_cls_name:
				continue
			if img_path not in image_to_dir:
				# Try basename match
				basename = os.path.basename(img_path)
				cand = [os.path.join(d, basename) for d in IM_DIRS if os.path.exists(os.path.join(d, basename))]
				if not cand:
					continue
				img_path = cand[0]
			label_dir = image_to_dir.get(img_path)
			if label_dir is None:
				label_dir = LB_DIRS[0] if os.path.exists(os.path.join(LB_DIRS[0], os.path.splitext(os.path.basename(img_path))[0] + '.txt')) else LB_DIRS[1]
			label_path = label_path_for(img_path, label_dir)
			rows = read_labels(label_path)
			if not rows:
				continue
			# Identify which line corresponds to the crop index from its filename suffix
			crop_file = os.path.basename(row['crop_path'])
			try:
				crop_idx = int(os.path.splitext(crop_file)[0].split('_')[-1])
			except Exception:
				crop_idx = 0
			if crop_idx >= len(rows):
				continue
			if new_cls_name not in name_to_id:
				continue
			new_id = name_to_id[new_cls_name]
			rows[crop_idx][0] = float(new_id)
			write_labels(label_path, rows)
			updated += 1
	print(f"Applied refined labels to {updated} annotations")


if __name__ == '__main__':
	main()


