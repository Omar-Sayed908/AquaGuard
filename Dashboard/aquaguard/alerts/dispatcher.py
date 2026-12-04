"""Non-blocking background alert dispatcher (Phase P8.1)."""
from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Optional

from aquaguard.alerts.telegram import TelegramSender, format_alarm_caption
from aquaguard.config import TelegramAlertsConfig
from aquaguard.types import EventRecord

logger = logging.getLogger("aquaguard.alerts.dispatcher")


class AlertDispatcher:
    """Non-blocking queue dispatcher for delivering real-time incident alerts."""

    def __init__(self, config: TelegramAlertsConfig, camera_name: str = "Pool Camera") -> None:
        self.config = config
        self.camera_name = camera_name
        self.queue: queue.Queue = queue.Queue(maxsize=config.queue_size)
        self.sender = TelegramSender(
            timeout_s=config.timeout_s,
            retries=config.retries,
            dry_run=config.dry_run,
        )
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        if self.config.enabled:
            self.start()

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="AlertDispatcherWorker")
        self._worker_thread.start()
        logger.info("AlertDispatcher worker started.")

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        logger.info("AlertDispatcher stopped.")

    def dispatch_alarm(self, event: EventRecord, snapshot_path: Optional[Path]) -> None:
        """Push an alarm notification to the queue without blocking the caller."""
        if not self.config.enabled:
            return

        item = (event, snapshot_path)
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            # Drop oldest item to make room for newest alarm
            try:
                dropped = self.queue.get_nowait()
                logger.warning("Alert queue full (size %d)! Dropped oldest alarm for track %s", self.config.queue_size, dropped[0].canonical_track_id)
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                logger.error("Failed to enqueue alarm after drop.")

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            event, snapshot_path = item
            caption = format_alarm_caption(event, self.camera_name)
            try:
                self.sender.send_photo(snapshot_path, caption)
            except Exception as e:
                logger.error("Unexpected error in alert worker: %s", type(e).__name__)
            finally:
                self.queue.task_done()
