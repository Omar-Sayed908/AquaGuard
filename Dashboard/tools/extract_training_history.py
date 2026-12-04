"""Rebuild assets/training_history.json from the detector weights (no torch needed).

Usage:  python tools/extract_training_history.py [weights/best.pt]
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dashboard_data import read_checkpoint_meta  # noqa: E402

w = Path(sys.argv[1]) if len(sys.argv) > 1 else next((ROOT / "weights").glob("*.pt"))
meta = read_checkpoint_meta(w)
out = ROOT / "assets" / "training_history.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
print(f"Wrote {out} ({len(meta.get('train_results', {}).get('epoch', []))} epochs) from {w.name}")
