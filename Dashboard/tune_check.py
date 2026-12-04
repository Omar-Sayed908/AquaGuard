import json, glob, sys, collections
from aquaguard.types import TrackObservation
from aquaguard.tracking.features import compute_class_metrics

run = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("outputs/run_*"))[-1]
WINDOW, MIN_COV, MIN_AGE, HOLD, GAP = 2.0, 0.7, 1.0, 3.0, 0.5
tracks = collections.defaultdict(list)
for line in open(f"{run}/detections.jsonl"):
    f = json.loads(line)
    for d in f["detections"]:
        tracks[d["track_id"]].append(TrackObservation(f["frame_index"], f["video_time_s"], tuple(d["bbox_xyxy"]), d["cls"], d["conf"]))
print("run:", run, "| tracks:", len(tracks), "| video seconds:", round(max(o.time_s for t in tracks.values() for o in t), 1))

def longest_run(thr, frac):
    best = 0.0
    for obs in tracks.values():
        start = last = None
        for i, o in enumerate(obs):
            win = [x for x in obs[:i + 1] if x.time_s >= o.time_s - WINDOW]
            age = o.time_s - obs[0].time_s
            cf, _ = compute_class_metrics(win, o.time_s, WINDOW, thr, MIN_COV)
            ok = age >= MIN_AGE and cf is not None and cf >= frac
            if ok:
                if start is None or (last is not None and o.time_s - last > GAP):
                    start = o.time_s
                last = o.time_s
                best = max(best, last - start)
    return best

print("\nlongest continuous 'suspicious' time in seconds (alarm needs >= 3.0)")
fracs = [0.6, 0.5, 0.4, 0.3, 0.2]
print("threshold | " + " | ".join(f"frac {f}" for f in fracs))
for thr in [0.5, 0.45, 0.4, 0.35, 0.3, 0.25]:
    print(f"   {thr:.2f}   | " + " | ".join(f"{longest_run(thr, f):8.1f}" for f in fracs))
