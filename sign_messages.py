from typing import Dict, Set

# Map your dataset's exact class names to friendly speech messages.
SIGN_TO_MESSAGE: Dict[str, str] = {
	"Stop": "Stop sign ahead.",
	"No Entry": "No entry road.",
	"No Parking": "No parking zone.",
	"Pedestrian Crossing": "Pedestrian crossing ahead.",
	"SpeedLimit20": "Speed limit twenty kilometers per hour.",
	"SpeedLimit30": "Speed limit thirty kilometers per hour.",
	"SpeedLimit40": "Speed limit forty kilometers per hour.",
	"SpeedLimit50": "Speed limit fifty kilometers per hour.",
	"SpeedLimit60": "Speed limit sixty kilometers per hour.",
	"SpeedLimit80": "Speed limit eighty kilometers per hour.",
	"Give Way": "Give way ahead.",
	"School Ahead": "School zone ahead. Drive carefully.",
	"stop sign": "Stop sign ahead.",
}

# Default sign-like labels when using generic models (e.g., COCO)
DEFAULT_SIGN_LABELS: Set[str] = {
	"stop sign",
	# Extend if your generic model exposes other sign labels
}


def format_message(raw_label: str) -> str:
	# Fallback: turn class name into a readable phrase
	clean = raw_label.replace("_", " ").strip()
	return f"{clean}."
