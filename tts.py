import threading
import queue
from typing import Optional

import pyttsx3


class SpeechEngine:
	def __init__(self) -> None:
		self._engine = pyttsx3.init()
		self._queue: "queue.Queue[str]" = queue.Queue()
		self._thread = threading.Thread(target=self._run_loop, daemon=True)
		self._stop_event = threading.Event()
		self._thread.start()

	def say(self, text: str) -> None:
		if not text:
			return
		self._queue.put(text)

	def stop(self) -> None:
		self._stop_event.set()
		self._queue.put("__STOP__")
		try:
			self._thread.join(timeout=2.0)
		except Exception:
			pass
		try:
			self._engine.stop()
		except Exception:
			pass

	def _run_loop(self) -> None:
		while not self._stop_event.is_set():
			try:
				text: Optional[str] = self._queue.get(timeout=0.1)
			except queue.Empty:
				continue
			if text == "__STOP__":
				break
			try:
				self._engine.say(text)
				self._engine.runAndWait()
			except Exception:
				# Skip failed utterance but keep the loop alive
				continue


