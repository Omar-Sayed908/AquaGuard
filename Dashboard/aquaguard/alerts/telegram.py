"""Telegram Bot API Alert Sender (Phase P8.1)."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx

from aquaguard.types import EventRecord

logger = logging.getLogger("aquaguard.alerts.telegram")

TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_CAPTION_LENGTH = 1000  # Telegram limit is 1024, truncate defensively


def mask_token(token: str) -> str:
    """Mask Telegram token for safe logging (e.g. 1234...wxyz)."""
    if len(token) <= 8:
        return "***"
    return f"{token[:4]}...{token[-4:]}"


def format_alarm_caption(event: EventRecord, camera_name: str = "Pool Camera") -> str:
    """Format plain, factual caption text per Section P8.1."""
    mins = int(event.video_time_s) // 60
    secs = int(event.video_time_s) % 60
    time_str = f"{mins:02d}:{secs:02d}"

    lines = [
        "🚨 AquaGuard Alarm",
        f"Camera: {camera_name}",
        f"Video Time: {time_str} ({event.video_time_s:.1f}s)",
        f"Track ID: {event.canonical_track_id}",
        f"Trigger Reason: {event.reason}",
        "",
        "Please check the pool area now.",
    ]
    caption = "\n".join(lines)
    if len(caption) > MAX_CAPTION_LENGTH:
        caption = caption[:MAX_CAPTION_LENGTH - 3] + "..."
    return caption


class TelegramSender:
    """Synchronous sender for Telegram alerts with retry and token masking."""

    def __init__(
        self,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        timeout_s: float = 10.0,
        retries: int = 2,
        dry_run: bool = False,
    ) -> None:
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self.timeout_s = timeout_s
        self.retries = retries
        self.dry_run = dry_run

    def is_configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send_photo(
        self,
        photo_path: Optional[Path],
        caption: str,
    ) -> bool:
        """Send a photo to the Telegram chat. Safe logging: token is NEVER logged."""
        if self.dry_run:
            log_dir = Path("outputs")
            log_dir.mkdir(parents=True, exist_ok=True)
            dry_run_log = log_dir / "telegram_dry_run.log"
            with open(dry_run_log, "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] DRY RUN | Photo: {photo_path} | Caption: {caption}\n")
            logger.info("Telegram DRY RUN message appended to outputs/telegram_dry_run.log")
            return True

        if not self.is_configured():
            logger.warning("Telegram alert skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured.")
            return False

        url = f"{TELEGRAM_API_BASE}/bot{self.token}/sendPhoto"
        masked_url = f"{TELEGRAM_API_BASE}/bot{mask_token(self.token)}/sendPhoto"

        data = {
            "chat_id": self.chat_id,
            "caption": caption,
        }

        for attempt in range(self.retries + 1):
            try:
                files = None
                file_obj = None
                if photo_path and Path(photo_path).exists():
                    file_obj = open(photo_path, "rb")
                    files = {"photo": (Path(photo_path).name, file_obj, "image/jpeg")}

                with httpx.Client(timeout=self.timeout_s) as client:
                    if files:
                        resp = client.post(url, data=data, files=files)
                    else:
                        # Fallback to sendMessage if no photo
                        msg_url = f"{TELEGRAM_API_BASE}/bot{self.token}/sendMessage"
                        resp = client.post(msg_url, data={"chat_id": self.chat_id, "text": caption})

                if file_obj:
                    file_obj.close()

                if resp.status_code == 200:
                    logger.info("Telegram notification sent successfully to %s", self.chat_id)
                    return True
                elif resp.status_code == 429:
                    # Rate limited: check retry_after
                    retry_after = 1.0
                    try:
                        resp_json = resp.json()
                        retry_after = float(resp_json.get("parameters", {}).get("retry_after", 1.0))
                    except Exception:
                        pass
                    logger.warning("Telegram rate limited (429). Retrying after %.1f s", retry_after)
                    time.sleep(retry_after)
                else:
                    logger.error(
                        "Telegram send failed (status %d) to %s. Attempt %d/%d",
                        resp.status_code,
                        masked_url,
                        attempt + 1,
                        self.retries + 1,
                    )
            except Exception as e:
                # CRITICAL RULE R5/P8.1: NEVER leak the token in log messages or exceptions
                logger.error(
                    "Telegram request exception: %s against endpoint %s. Attempt %d/%d",
                    type(e).__name__,
                    masked_url,
                    attempt + 1,
                    self.retries + 1,
                )

            if attempt < self.retries:
                time.sleep(1.0 * (attempt + 1))

        return False
