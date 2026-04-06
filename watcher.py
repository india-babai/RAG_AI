"""
watcher.py — Background folder watcher.
Monitors the papers/ folder and auto-ingests new, modified, or deleted files.
Uses watchdog to detect OS-level file system events.
"""

import os
import time
import threading
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

import config
from ingestor import ingest_file, remove_file

# Shared status string — read by the Streamlit UI
watcher_status = {"message": "Initialising watcher..."}
_observer = None
_lock = threading.Lock()


class PaperHandler(FileSystemEventHandler):
    """Handles file events in the watched folder."""

    def _is_supported(self, path: str) -> bool:
        return path.lower().endswith(config.SUPPORTED_EXTENSIONS)

    def on_created(self, event):
        if event.is_directory or not self._is_supported(event.src_path):
            return
        time.sleep(1.0)  # Wait for file write to complete
        ingest_file(event.src_path)
        fname = os.path.basename(event.src_path)
        with _lock:
            watcher_status["message"] = f"✅ New document picked up: {fname}"

    def on_modified(self, event):
        if event.is_directory or not self._is_supported(event.src_path):
            return
        time.sleep(1.0)
        ingest_file(event.src_path)
        fname = os.path.basename(event.src_path)
        with _lock:
            watcher_status["message"] = f"🔄 Re-indexed (modified): {fname}"

    def on_deleted(self, event):
        if event.is_directory or not self._is_supported(event.src_path):
            return
        remove_file(event.src_path)
        fname = os.path.basename(event.src_path)
        with _lock:
            watcher_status["message"] = f"🗑️ Removed from index: {fname}"


def start_watcher(folder: str = config.PAPERS_DIR):
    """
    Start the folder observer in a daemon thread.
    Safe to call multiple times — only starts once.
    """
    global _observer
    if _observer is not None:
        return  # Already running

    handler = PaperHandler()
    _observer = Observer()
    _observer.schedule(handler, path=folder, recursive=False)
    _observer.daemon = True
    _observer.start()

    with _lock:
        watcher_status["message"] = f"👀 Watching: {folder}"
    print(f"[WATCHER] Started. Monitoring: {folder}")


def get_status() -> str:
    with _lock:
        return watcher_status["message"]
