import argparse
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple, List, Set

import cv2
from ultralytics import YOLO

from tts import SpeechEngine
from sign_messages import SIGN_TO_MESSAGE, format_message, DEFAULT_SIGN_LABELS


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Indian traffic sign detection with TTS announcements")
	parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO model weights (e.g., best.pt)")
	parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold for detections")
	parser.add_argument("--img", type=int, default=640, help="Inference image size")
	parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1,...")
	parser.add_argument("--camera", type=int, default=0, help="Preferred webcam index (0=default)")
	parser.add_argument("--cooldown", type=float, default=8.0, help="Seconds to suppress repeat announcements per unique track (0 = every frame)")
	parser.add_argument("--show", action="store_true", help="Show OpenCV window with detections")
	parser.add_argument("--allowed", type=str, default="", help="Comma-separated allowed class names; only these will be shown/announced (defaults to traffic signs)")
	parser.add_argument("--verbose", action="store_true", help="Print detections and announcements to console")
	parser.add_argument("--track_ttl", type=int, default=30, help="Frames to keep a lost track before removing")
	parser.add_argument("--iou_match", type=float, default=0.4, help="IoU threshold for matching detections to existing tracks")
	return parser.parse_args()


def parse_allowed(raw: str) -> Set[str]:
	if not raw:
		# Default to sign-only labels if not provided
		return set(DEFAULT_SIGN_LABELS)
	return {s.strip() for s in raw.split(",") if s.strip()}


def should_announce(last_time: Optional[float], cooldown_s: float, now_s: float) -> bool:
	if cooldown_s <= 0:
		return True
	if last_time is None:
		return True
	return (now_s - last_time) >= cooldown_s


def try_open_camera(indices: List[int]) -> Tuple[Optional[cv2.VideoCapture], Optional[int]]:
	backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, 0]
	tried = set()
	for idx in indices:
		for be in backends:
			key = (idx, be)
			if key in tried:
				continue
			tried.add(key)
			cap = cv2.VideoCapture(idx, be) if be != 0 else cv2.VideoCapture(idx)
			if cap.isOpened():
				ok, _ = cap.read()
				if ok:
					return cap, idx
				cap.release()
	return None, None


def iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
	x1a, y1a, x2a, y2a = box_a
	x1b, y1b, x2b, y2b = box_b
	xi1 = max(x1a, x1b)
	yi1 = max(y1a, y1b)
	xi2 = min(x2a, x2b)
	yi2 = min(y2a, y2b)
	inter_w = max(0.0, xi2 - xi1)
	inter_h = max(0.0, yi2 - yi1)
	inter = inter_w * inter_h
	area_a = max(0.0, (x2a - x1a)) * max(0.0, (y2a - y1a))
	area_b = max(0.0, (x2b - x1b)) * max(0.0, (y2b - y1b))
	union = area_a + area_b - inter
	return inter / union if union > 0 else 0.0


def assign_tracks(dets: List[Tuple[str, Tuple[float, float, float, float], float]], tracks: Dict[int, Dict], iou_thr: float, ttl: int, now_s: float, verbose: bool) -> None:
	# Greedy IoU matching per label
	unmatched_det_indices = set(range(len(dets)))
	for track_id, tr in list(tracks.items()):
		tr['age'] += 1
		tr['matched'] = False

	# Try to match each detection to best track of same label
	for di, (label, bbox, conf) in enumerate(dets):
		best_id = None
		best_iou = 0.0
		for track_id, tr in tracks.items():
			if tr['label'] != label:
				continue
			i = iou(bbox, tr['bbox'])
			if i > best_iou:
				best_iou = i
				best_id = track_id
		if best_id is not None and best_iou >= iou_thr:
			tr = tracks[best_id]
			tr['bbox'] = bbox
			tr['conf'] = conf
			tr['last_seen_s'] = now_s
			tr['age'] = 0
			tr['matched'] = True
			unmatched_det_indices.discard(di)

	# Create new tracks for unmatched detections
	for di in sorted(unmatched_det_indices):
		label, bbox, conf = dets[di]
		new_id = assign_tracks.next_id
		assign_tracks.next_id += 1
		tracks[new_id] = {
			'id': new_id,
			'label': label,
			'bbox': bbox,
			'conf': conf,
			'last_seen_s': now_s,
			'last_ann_s': None,
			'age': 0,
			'matched': True,
		}
		if verbose:
			print(f"New track {new_id}: {label} {conf:.2f}")

	# Drop stale tracks
	for track_id, tr in list(tracks.items()):
		if tr['age'] > ttl:
			if verbose:
				print(f"Drop track {track_id} ({tr['label']}) - TTL exceeded")
			del tracks[track_id]


assign_tracks.next_id = 1  # static attribute


def main() -> None:
	args = parse_args()
	allowed = parse_allowed(args.allowed)

	# Load model
	model = YOLO(args.model)
	if args.verbose:
		print("Model classes:", getattr(model, "names", {}))

	# Init TTS
	speech = SpeechEngine()

	# Open camera robustly
	candidate_indices = [args.camera, 1, 2, 0]
	seen = set()
	candidate_indices = [i for i in candidate_indices if (i not in seen and not seen.add(i))]
	cap, used_idx = try_open_camera(candidate_indices)
	if cap is None:
		if args.verbose:
			print("Unable to access camera with indices:", candidate_indices)
		speech.say("Unable to access camera.")
		return

	cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
	cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

	tracks: Dict[int, Dict] = {}

	window_name = f"Traffic Sign Detection (camera {used_idx})"
	if args.show:
		cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

	try:
		while True:
			ok, frame = cap.read()
			if not ok:
				break

			results = model.predict(source=frame, conf=args.conf, imgsz=args.img, device=args.device, verbose=False)

			# Collect current detections
			dets: List[Tuple[str, Tuple[float, float, float, float], float]] = []
			for r in results:
				if r.boxes is None or r.boxes.shape[0] == 0:
					continue
				for box in r.boxes:
					x1, y1, x2, y2 = box.xyxy[0].tolist()
					conf = float(box.conf[0].item()) if box.conf is not None else 0.0
					if box.cls is None:
						continue
					cls_id = int(box.cls[0].item())
					if not hasattr(model, "names") or cls_id not in model.names:
						continue
					label = str(model.names[cls_id])
					if allowed and label not in allowed:
						continue
					dets.append((label, (x1, y1, x2, y2), conf))

			now_s = time.time()
			assign_tracks(dets, tracks, args.iou_match, args.track_ttl, now_s, args.verbose)

			# Draw and announce per track
			if args.show:
				vis = frame
			for track_id, tr in tracks.items():
				label = tr['label']
				x1, y1, x2, y2 = tr['bbox']
				conf = tr['conf']
				msg_text = SIGN_TO_MESSAGE.get(label) or format_message(label)
				if args.show:
					cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
					caption = f"ID {track_id}: {label} {conf:.2f}"
					cv2.putText(vis, caption, (int(x1), max(0, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2, cv2.LINE_AA)

				if should_announce(tr['last_ann_s'], args.cooldown, now_s):
					tr['last_ann_s'] = now_s
					if args.verbose:
						print(f"Announce (ID {track_id}): {msg_text}")
					speech.say(msg_text)

			if args.show:
				cv2.imshow(window_name, vis)
				if (cv2.waitKey(1) & 0xFF) == ord('q'):
					break
	except KeyboardInterrupt:
		pass
	finally:
		speech.stop()
		cap.release()
		if args.show:
			cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
