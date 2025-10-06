import os
import math
import shutil
from typing import List

TRAIN_DIR = os.path.join('datasets', 'indian_signs', 'images', 'train')
VAL_DIR = os.path.join('datasets', 'indian_signs', 'images', 'val')


def list_images(directory: str) -> List[str]:
	entries = []
	for name in os.listdir(directory):
		path = os.path.join(directory, name)
		if os.path.isfile(path) and name.lower().split('.')[-1] in {'jpg', 'jpeg', 'png', 'bmp'}:
			entries.append(path)
	return sorted(entries)


def main() -> None:
	os.makedirs(VAL_DIR, exist_ok=True)
	files = list_images(TRAIN_DIR)
	if not files:
		print('No files found in', TRAIN_DIR)
		return
	move_count = max(1, math.ceil(len(files) * 0.2))
	to_move = files[:move_count]
	for src in to_move:
		dst = os.path.join(VAL_DIR, os.path.basename(src))
		shutil.move(src, dst)
	print(f'Moved {len(to_move)} of {len(files)} images to validation folder')


if __name__ == '__main__':
	main()


