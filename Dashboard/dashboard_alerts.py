"""Telegram alert helpers for the dashboard.

Wraps the project's own aquaguard.alerts (TelegramSender / AlertDispatcher) so that:
  * alerts are sent from a background worker and never block the analysis or the UI,
  * missing credentials or API errors become a readable message instead of a crash,
  * the bot token / chat id are only ever read from the environment (or .env) and are never displayed or logged here.
"""
from __future__ import annotations

import time
from pathlib import Path

from dashboard_data import telegram_credentials_set

OFF, DRY, LIVE = "Off", "Dry run (log only)", "Send to Telegram"
MODES = [OFF, DRY, LIVE]


class AlarmNotifier:
    """Per-analysis helper. Use .on_event as the pipeline's on_event callback and .finish() when the run is over."""

    def __init__(self, base_cfg, out_dir: Path, mode: str):
        self.ok, self.note, self.queued, self.out_dir, self._d, self.results = False, "", 0, Path(out_dir), None, []
        self.dry = mode == DRY
        if mode == OFF:
            return
        if mode == LIVE and not telegram_credentials_set():
            self.note = "Telegram alerts skipped: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set (see the Alerts page)."
            return
        try:
            from aquaguard.alerts.dispatcher import AlertDispatcher
            from aquaguard.config import TelegramAlertsConfig
            t = base_cfg.alerts.telegram
            cfg = TelegramAlertsConfig(enabled=True, dry_run=self.dry, timeout_s=t.timeout_s, retries=t.retries, queue_size=t.queue_size)
            self._d = AlertDispatcher(cfg, camera_name=base_cfg.api.camera_name)
            send = self._d.sender.send_photo  # the dispatcher discards the result, so record it here (no project code is modified)
            def recorded(*a, **k):
                r = bool(send(*a, **k)); self.results.append(r); return r
            self._d.sender.send_photo = recorded
            self.ok = True
        except Exception as e:  # never let alert setup break an analysis
            self.note = f"Telegram alerts unavailable ({type(e).__name__})."

    def on_event(self, ev) -> None:
        if not self.ok or getattr(ev.type, "value", ev.type) != "alarm":
            return
        self.queued += 1
        # The pipeline saves the snapshot before calling on_event, using this deterministic name.
        snap = self.out_dir / "snapshots" / f"alarm_{self.queued:03d}_t{int(ev.video_time_s):04d}s.jpg"
        try:
            self._d.dispatch_alarm(ev, snap if snap.exists() else None)
        except Exception:
            pass

    def finish(self, wait_s: float = 20.0) -> str:
        """Let queued alerts go out (the dispatcher's stop() would otherwise drop them), then stop the worker."""
        if not self.ok:
            return self.note
        end = time.time() + wait_s
        while time.time() < end and getattr(self._d.queue, "unfinished_tasks", 0):
            time.sleep(0.2)
        pending = getattr(self._d.queue, "unfinished_tasks", 0)
        try:
            self._d.stop()
        except Exception:
            pass
        if self.queued == 0:
            return "Telegram alerts were on, but this video raised no alarms, so nothing was sent."
        done, bad = sum(self.results), len(self.results) - sum(self.results)
        n = f"{self.queued} alarm alert{'s' if self.queued != 1 else ''}"
        if self.dry:
            return f"{n} written to outputs/telegram_dry_run.log (dry run, nothing sent)."
        if bad:
            return f"Telegram: {done} of {self.queued} alert(s) delivered, {bad} failed. Check the bot token, chat id and your connection (details in the terminal)."
        if pending:
            return f"Telegram: {done} delivered, {pending} still sending in the background."
        return f"Telegram: {n} delivered."


def dry_run_tail(log: Path, n: int = 3) -> str:
    """Last n complete dry-run entries (an entry spans several lines because the caption has line breaks)."""
    if not Path(log).exists():
        return "No dry-run messages yet."
    entries, cur = [], []
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[") and "DRY RUN" in line[:40]:
            if cur: entries.append("\n".join(cur))
            cur = [line]
        elif cur:
            cur.append(line)
    if cur: entries.append("\n".join(cur))
    return "\n\n".join(entries[-n:]) or "No dry-run messages yet."


def status(config_yaml: Path) -> dict:
    """Facts for the Alerts page. Only booleans about credentials, never their values."""
    import yaml
    cfg = {}
    try:
        cfg = (yaml.safe_load(Path(config_yaml).read_text(encoding="utf-8")) or {}).get("alerts", {}) or {}
    except Exception:
        pass
    t = cfg.get("telegram", {}) or {}
    return {"enabled": bool(t.get("enabled")), "dry_run": bool(t.get("dry_run")), "credentials": telegram_credentials_set()}


def send_test(live: bool) -> str:
    """One test message. live=False -> dry run (log only). live=True -> real message via the Bot API."""
    try:
        from aquaguard.alerts.telegram import TelegramSender
    except Exception as e:
        return f"Cannot import aquaguard.alerts.telegram ({type(e).__name__}). Run the dashboard from the project folder."
    if live and not telegram_credentials_set():
        return "Credentials are not set. Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (see README), then try again."
    try:
        ok = TelegramSender(dry_run=not live, timeout_s=10, retries=1).send_photo(
            None, "AquaGuard test alert. If you can read this, Telegram alerts work." if live else "AquaGuard test alert (dry run). Nothing was sent.")
    except Exception as e:
        return f"Test failed ({type(e).__name__})."
    if ok:
        return "Test message sent to Telegram." if live else "Dry-run entry written to the log below."
    return "Telegram did not accept the message. Check the bot token, the chat id and that you pressed Start on the bot."
