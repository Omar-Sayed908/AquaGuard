"""Data helpers for the AquaGuard dashboard.

Pure Python + pandas (no Gradio / Plotly / torch), so everything here can be tested on its own.
Nothing in this file retrains or re-runs a model: it only reads files the project already produced.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pickle
import zipfile
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ environment (.env, secrets never printed)
TELEGRAM_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")


def load_env(root: Path) -> None:
    """Load TELEGRAM_* values from <root>/.env into os.environ (existing variables win). Values are never logged."""
    f = Path(root) / ".env"
    if not f.exists():
        return
    try:
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in TELEGRAM_KEYS and v and not os.environ.get(k):
                os.environ[k] = v
    except OSError:
        pass


def telegram_credentials_set() -> bool:
    return all(os.environ.get(k) for k in TELEGRAM_KEYS)


# ------------------------------------------------------------------ small file helpers
def jl(path) -> list:
    """Read a .jsonl file; missing file -> []. Bad lines are skipped instead of crashing the dashboard."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def runs(out_dir: Path) -> list:
    """All finished runs (folders run_* that contain summary.json), oldest first."""
    found = []
    for d in sorted(Path(out_dir).glob("run_*")):
        sf = d / "summary.json"
        if sf.exists():
            try:
                s = json.loads(sf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            s["run"], s["dir"] = d.name, d
            found.append(s)
    return found


def label(name: str) -> str:
    try:
        d, t = name.replace("run_", "").split("_")
        return f"{d[6:8]}/{d[4:6]} {t[:2]}:{t[2:4]}"
    except Exception:
        return name


# ------------------------------------------------------------------ training history stored inside the .pt checkpoint
class _Stub:
    """Placeholder for every class found in the pickle. Nothing is executed, so reading is safe and needs no torch."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *a, **k):
        return _Stub()


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        return _Stub

    def persistent_load(self, pid):  # tensor storages are not needed
        return None


def read_checkpoint_meta(weights: Path) -> dict:
    """Return the training metadata Ultralytics stores in a checkpoint (args, final metrics, per-epoch curves)."""
    with zipfile.ZipFile(weights) as z:
        pk = next(n for n in z.namelist() if n.endswith("data.pkl"))
        with z.open(pk) as f:
            ck = _SafeUnpickler(f).load()
    out = {k: ck[k] for k in ("date", "version", "train_args", "train_metrics", "train_results") if k in ck}
    model = ck.get("model")
    mstate = getattr(model, "state", {}) if model is not None else {}
    out["names"] = mstate.get("names")
    out["arch"] = _arch_label(mstate.get("yaml"))
    out["source"] = f"checkpoint {Path(weights).name}"
    out["weights_sha256"] = weights_fingerprint(weights)
    return out


def _arch_label(yaml_cfg) -> str | None:
    """'yolo11n.yaml' -> 'YOLO11n'. Read from the checkpoint, so it follows whichever model is loaded."""
    try:
        stem = Path(str(yaml_cfg.get("yaml_file"))).stem
    except Exception:
        return None
    if not stem or stem == "None":
        return None
    return "YOLO" + stem[4:] if stem.lower().startswith("yolo") else stem


def weights_fingerprint(weights: Path) -> str:
    """SHA-256 of the weights file. Ties the cached history to one exact model."""
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _weights_path(root: Path) -> Path | None:
    try:
        import yaml
        cfg = yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8")) or {}
        w = Path(root) / (cfg.get("detector", {}) or {}).get("weights", "")
        if w.is_file():
            return w
    except Exception:
        pass
    wd = Path(root) / "weights"
    if (wd / "best.pt").is_file():
        return wd / "best.pt"
    cands = sorted(wd.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True) if wd.exists() else []
    return cands[0] if cands else None


def training_history(root: Path) -> dict | None:
    """Training history of the model currently in weights/.

    assets/training_history.json is only a cache. It is used only if it was built from the SAME weights file
    (matching SHA-256); after you swap the model it is rebuilt automatically, so numbers from a previous model never show.
    If there is no weights file at all, the cache is used as is.
    """
    cache = Path(root) / "assets" / "training_history.json"
    w = _weights_path(root)
    cached = None
    if cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
    if w is None:
        return cached
    try:
        fp = weights_fingerprint(w)
    except OSError:
        return cached
    if cached and cached.get("weights_sha256") == fp:
        return cached
    try:
        meta = read_checkpoint_meta(w)
    except Exception:
        return None  # unreadable weights: show "not found" rather than a previous model's numbers
    if not meta.get("train_results"):
        return None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    except OSError:
        pass
    return meta


def model_label(root: Path) -> str:
    """Short architecture name for the UI, for example 'YOLO11n'. Falls back to 'YOLO'."""
    h = training_history(root)
    return (h or {}).get("arch") or "YOLO"


def history_frame(h: dict | None) -> pd.DataFrame:
    if not h or not h.get("train_results"):
        return pd.DataFrame()
    tr = h["train_results"]
    n = min(len(v) for v in tr.values())
    df = pd.DataFrame({k: v[:n] for k, v in tr.items()})
    if {"metrics/mAP50(B)", "metrics/mAP50-95(B)"} <= set(df.columns):
        df["fitness"] = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]  # Ultralytics' own formula
    return df


def best_epoch(df: pd.DataFrame) -> int | None:
    return int(df.loc[df["fitness"].idxmax(), "epoch"]) if "fitness" in df and len(df) else None


# ------------------------------------------------------------------ inference-time statistics from saved runs
_cache: dict = {}


def _load_run_detections(run: dict):
    """Rows for one run, cached by file identity so the dashboard does not re-parse unchanged files."""
    f = run["dir"] / "detections.jsonl"
    if not f.exists():
        return [], []
    st = f.stat()
    key = (str(f), st.st_mtime_ns, st.st_size)
    if key not in _cache:
        det_rows, frame_rows = [], []
        for rec in jl(f):
            dets = rec.get("detections", [])
            t = rec.get("video_time_s", 0.0)
            frame_rows.append((run["run"], rec.get("frame_index"), t, len(dets),
                               max([d["conf"] for d in dets if d.get("cls") == 1], default=0.0)))
            for d in dets:
                det_rows.append((run["run"], rec.get("frame_index"), t, d.get("track_id"), d.get("cls"), d.get("conf")))
        if len(_cache) > 40:
            _cache.clear()
        _cache[key] = (det_rows, frame_rows)
    return _cache[key]


def detection_stats(rs: list):
    """(detections, frames) DataFrames over all runs that saved detections.jsonl."""
    det_rows, frame_rows = [], []
    for r in rs:
        d, fr = _load_run_detections(r)
        det_rows += d
        frame_rows += fr
    dets = pd.DataFrame(det_rows, columns=["run", "frame", "time_s", "track_id", "cls", "conf"])
    frames = pd.DataFrame(frame_rows, columns=["run", "frame", "time_s", "people", "top_drowning_conf"])
    return dets, frames


def track_lifetimes(dets: pd.DataFrame) -> pd.DataFrame:
    d = dets.dropna(subset=["track_id"])
    if d.empty:
        return pd.DataFrame(columns=["run", "track_id", "frames", "seconds", "drowning_share"])
    g = d.groupby(["run", "track_id"])
    out = g.agg(frames=("frame", "count"), t0=("time_s", "min"), t1=("time_s", "max"), drowning_share=("cls", "mean")).reset_index()
    out["seconds"] = (out["t1"] - out["t0"]).round(2)
    return out.drop(columns=["t0", "t1"])


def aggregate(rs: list) -> dict:
    if not rs:
        return {}
    return {
        "runs": len(rs),
        "videos": len({r["video_name"] for r in rs}),
        "frames": sum(r["frames_processed"] for r in rs),
        "alarms": sum(r["total_alarms"] for r in rs),
        "runs_with_alarm": sum(1 for r in rs if r["total_alarms"]),
        "events": sum(r["total_events"] for r in rs),
        "mean_fps": round(sum(r["processing_fps"] for r in rs) / len(rs), 1),
        "mean_rtf": round(sum(r["real_time_factor"] for r in rs) / len(rs), 2),
    }
