"""Checks the dashboard's data layer against the real project files. Run:  python tests/test_data_layer.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dashboard_data as dd

h = dd.training_history(ROOT)
assert h and h["train_results"], "training history not found (weights/ or assets/training_history.json)"
df = dd.history_frame(h)
tm = h["train_metrics"]
assert len(df) == len(h["train_results"]["epoch"])
assert abs(df["fitness"].max() - tm["fitness"]) < 1e-3, "recomputed fitness should match the value stored in the checkpoint"
assert abs(df.iloc[-1]["metrics/mAP50(B)"] - tm["metrics/mAP50(B)"]) < 1e-4
print(f"training history OK: {len(df)} epochs, mAP50 {tm['metrics/mAP50(B)']:.3f}, best epoch {dd.best_epoch(df)}")
rs = dd.runs(ROOT / "outputs")
dets, frames = dd.detection_stats(rs)
print(f"runs OK: {len(rs)} run(s), {len(dets)} detections, {len(frames)} frames; aggregate = {dd.aggregate(rs)}")
assert not dets.empty and set(dets["cls"].unique()) <= {0, 1}
print("ALL DATA-LAYER CHECKS PASSED")
