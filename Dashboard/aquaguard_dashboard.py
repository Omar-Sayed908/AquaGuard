"""AquaGuard Lifeguard Copilot dashboard (Gradio 6).

Place next to config.yaml (project root). Run:  python aquaguard_dashboard.py
Colab:  import aquaguard_dashboard as d; d.launch(share=True)
Env:    AQUAGUARD_DIR         project root (default = this file's folder)
        AQUAGUARD_TRAIN_DIR   optional Ultralytics run folder with PNG plots (default = <root>/training)
        TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID   optional, for Telegram alerts (or put them in <root>/.env)
Calls aquaguard/ read-only; never edits default config or tracking files. Nothing is retrained here.
"""
import os, sys, json, time, copy, glob, html, base64, shutil, subprocess, threading, traceback, urllib.parse
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import gradio as gr

ROOT = Path(os.environ.get("AQUAGUARD_DIR", Path(__file__).resolve().parent))
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import dashboard_data as dd
import dashboard_alerts as da
dd.load_env(ROOT)

OUT = ROOT / "outputs"
TRAIN = Path(os.environ.get("AQUAGUARD_TRAIN_DIR", ROOT / "training"))
VEXT = {".mp4", ".avi", ".mov", ".mkv"}
ECOLS = ["type", "video_time_s", "canonical_track_id", "reason", "confidence", "class_fraction", "net_travel", "snapshot"]
CLASS_NAMES = {0: "normal", 1: "drowning"}

# palette: deep ocean navy, lagoon teal, soft sky background; fixed status colours
NAVY, NAVY2, TEAL, TEAL_D, FOAM, BG, INK, MUTE = "#0A2540", "#0E4466", "#0FA3B1", "#0B7F8B", "#E4F6F8", "#EFF6FA", "#0B2231", "#2F4B5A"
RED, AMBER, GREEN, GREY, VIOLET = "#E5484D", "#F2A20E", "#12A594", "#B4C8D2", "#6E56CF"
ACCENTS = [TEAL, VIOLET, GREEN, AMBER, "#2B7BE4", RED]
STATE = {"alarm": RED, "suspicious_started": AMBER, "cleared": GREEN, "track_lost": GREY}

_det, _run_lock = {}, threading.Lock()

def _patch_reset(det):
    """Work around an Ultralytics tracking bug without touching project code.
    The project's detector.reset() sets predictor.trackers = None. Ultralytics then thinks trackers already exist and skips
    creating new ones, so the next model.track(persist=True) call fails with "'NoneType' object is not subscriptable".
    Deleting the attribute instead lets Ultralytics build fresh trackers for the next video."""
    orig = getattr(det, "reset", None)
    if orig is None: return det
    def reset():
        orig()
        pred = getattr(getattr(det, "model", None), "predictor", None)
        if pred is not None and getattr(pred, "trackers", 0) is None:
            try: del pred.trackers
            except AttributeError: pass
    try: det.reset = reset
    except AttributeError: pass
    return det

def pipeline():
    if "d" not in _det:
        from aquaguard.config import load_config
        from aquaguard.pipeline.runner import create_detector
        _det["c"] = load_config("config.yaml"); _det["d"] = _patch_reset(create_detector(_det["c"]))
    return _det["c"], _det["d"]

def tuned_config(base, fusion, conf, hold):
    c = copy.deepcopy(base); sm = c.state_machine
    sm.fusion_mode, sm.class_conf_threshold, sm.alarm_hold_s = fusion, float(conf), float(hold)
    return c

jl, runs, label = dd.jl, lambda: dd.runs(OUT), dd.label
esc = lambda x: html.escape(str(x))

def _ffmpeg_candidates():
    found = []
    if shutil.which("ffmpeg"): found.append(shutil.which("ffmpeg"))
    try:
        import imageio_ffmpeg  # pip package that ships its own ffmpeg, so nothing else has to be installed
        found.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    return found

def h264(src):
    """Return (path, ok). OpenCV writes 'mp4v' video, which browsers cannot play, so re-encode it to H.264."""
    src = Path(src)
    if not src.exists(): return src, False
    dst = src.with_name("annotated_h264.mp4")
    if dst.exists() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime: return dst, True
    for exe in _ffmpeg_candidates():
        try:
            r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                                "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], capture_output=True, timeout=900)
            if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0: return dst, True
            print("ffmpeg could not convert the video:", r.stderr.decode(errors="replace")[-400:])
        except (OSError, subprocess.SubprocessError) as e:
            print("ffmpeg failed:", type(e).__name__)
    return src, False

def _thumb_uri(path, width):
    """Embed an image in the page (resized, whole picture kept) so it needs no file serving."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    png = str(path).lower().endswith(".png")
    try:
        import cv2, numpy as np
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            if img.shape[1] > width: img = cv2.resize(img, (width, max(1, int(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".png" if png else ".jpg", img, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok: return f'data:image/{"png" if png else "jpeg"};base64,' + base64.b64encode(buf).decode()
    except Exception:
        pass
    return f'data:image/{"png" if png else "jpeg"};base64,' + base64.b64encode(data).decode()

def img_grid(items, min_px=200, width=480, empty="Nothing to show yet.", limit=12, compact=False):
    """items: (path, caption). A wrapping grid: every picture is shown whole, nothing scrolls or slides."""
    cells = []
    for path, cap in list(items)[:limit]:
        uri = _thumb_uri(path, width)
        if uri: cells.append(f'<figure class="pic"><img src="{uri}" alt="{esc(cap)}"><figcaption>{esc(cap)}</figcaption></figure>')
    if not cells: return f'<div class="ban idle">{esc(empty)}</div>'
    more = f'<div class="cs" style="margin-top:8px">+{len(items) - limit} more are saved in the run folder.</div>' if len(items) > limit else ""
    return f'<div class="pics{" compact" if compact else ""}" style="--min:{min_px}px">' + "".join(cells) + "</div>" + more

# ---------------------------------------------------------------- charts
def style(f, h=300):
    f.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Manrope, Inter, system-ui, sans-serif", color="#243F4E", size=13), legend=dict(orientation="h", y=1.14, x=0, font=dict(size=13)),
                    xaxis=dict(showgrid=False, linecolor="#CFE0E8", ticks="outside", tickcolor="#CFE0E8", title_font=dict(size=13, color=MUTE)),
                    yaxis=dict(gridcolor="#E2EDF2", zeroline=False, title_font=dict(size=13, color=MUTE)),
                    hoverlabel=dict(font=dict(family="Manrope, system-ui, sans-serif", size=13)))
    return f

def empty(msg, h=300):
    f = go.Figure(); f.add_annotation(text=msg, showarrow=False, font=dict(size=13, color=MUTE))
    f.update_xaxes(visible=False); f.update_yaxes(visible=False); return style(f, h)

def fig_lanes(ev):
    if not ev: return empty("No events in this video")
    f = go.Figure()
    for t in sorted({e["type"] for e in ev}):
        x = [e for e in ev if e["type"] == t]
        f.add_trace(go.Scatter(x=[e["video_time_s"] for e in x], y=[f'track {e["canonical_track_id"]}' for e in x], mode="markers",
                               name=t.replace("_", " "), marker=dict(size=15, color=STATE.get(t, GREY), line=dict(color="white", width=2))))
    f.update_xaxes(title="video time (s)"); f.update_yaxes(gridwidth=2)  # tracks read as swim lanes
    return style(f)

def fig_curve(dets):
    if not dets: return empty("Detections were not saved for this run")
    t = [d["video_time_s"] for d in dets]
    f = go.Figure()
    f.add_trace(go.Scatter(x=t, y=[len(d["detections"]) for d in dets], name="People tracked", line=dict(color=GREY, width=2, shape="hv"), fill="tozeroy", fillcolor="rgba(185,205,211,.3)"))
    f.add_trace(go.Scatter(x=t, y=[max([x["conf"] for x in d["detections"] if x["cls"] == 1], default=0) for d in dets], name="Top drowning confidence",
                           yaxis="y2", line=dict(color=TEAL, width=2.5)))
    f.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 1], showgrid=False)); f.update_xaxes(title="video time (s)")
    return style(f)

def fig_history(rs):
    if not rs: return empty("Analyze a video to start the history")
    v = [r["total_alarms"] for r in rs]
    f = go.Figure(go.Bar(x=[label(r["run"]) for r in rs], y=v, marker_color=[RED if x else GREEN for x in v]))
    f.update_yaxes(dtick=1, rangemode="tozero", title="alarms"); f.update_layout(bargap=.5); return style(f)

def fig_speed(rs):
    if not rs: return empty("No runs yet")
    f = go.Figure(go.Bar(x=[label(r["run"]) for r in rs], y=[r["real_time_factor"] for r in rs], marker_color=TEAL))
    f.add_hline(y=1, line=dict(color=RED, dash="dash"), annotation_text="real time", annotation_position="top left")
    f.update_yaxes(title="x real time", rangemode="tozero"); f.update_layout(bargap=.5); return style(f)

def fig_final(h):
    m = (h or {}).get("train_metrics")
    if not m: return empty("No training metrics available")
    k = [("Precision", "metrics/precision(B)"), ("Recall", "metrics/recall(B)"), ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)")]
    v = [m[c] for _, c in k if c in m]
    f = go.Figure(go.Bar(x=[n for n, c in k if c in m], y=v, marker_color=[TEAL, TEAL, NAVY, NAVY], text=[f"{x:.3f}" for x in v], textposition="outside"))
    f.update_yaxes(range=[0, 1.05], title="score (0 to 1)"); f.update_layout(bargap=.5); return style(f)

def fig_loss(df, kind, title):
    if df.empty or f"train/{kind}_loss" not in df: return empty("Training history not available")
    f = go.Figure()
    f.add_trace(go.Scatter(x=df["epoch"], y=df[f"train/{kind}_loss"], name="train", line=dict(color=TEAL, width=2.5)))
    f.add_trace(go.Scatter(x=df["epoch"], y=df[f"val/{kind}_loss"], name="validation", line=dict(color=AMBER, width=2.5, dash="dot")))
    f.update_xaxes(title="epoch"); f.update_yaxes(title=title); return style(f, 260)

def fig_metrics(df):
    if df.empty: return empty("Training history not available")
    f = go.Figure()
    for col, nm, c in [("metrics/precision(B)", "precision", TEAL), ("metrics/recall(B)", "recall", GREEN), ("metrics/mAP50(B)", "mAP50", NAVY), ("metrics/mAP50-95(B)", "mAP50-95", AMBER)]:
        if col in df: f.add_trace(go.Scatter(x=df["epoch"], y=df[col], name=nm, line=dict(color=c, width=2.5)))
    f.update_xaxes(title="epoch"); f.update_yaxes(title="score", range=[0, 1]); return style(f, 320)

def fig_lr(df):
    if df.empty or "lr/pg0" not in df: return empty("Training history not available")
    f = go.Figure(go.Scatter(x=df["epoch"], y=df["lr/pg0"], line=dict(color=NAVY, width=2.5), name="learning rate"))
    f.update_xaxes(title="epoch"); f.update_yaxes(title="learning rate"); return style(f, 320)

def fig_class_dist(d):
    if d.empty: return empty("No saved detections yet")
    c = d["cls"].value_counts().reindex([0, 1], fill_value=0)
    f = go.Figure(go.Bar(x=[CLASS_NAMES[i] for i in c.index], y=c.values, marker_color=[TEAL, RED], text=c.values, textposition="outside"))
    f.update_yaxes(title="detections"); f.update_layout(bargap=.6); return style(f)

def fig_conf_hist(d):
    if d.empty: return empty("No saved detections yet")
    f = go.Figure()
    for k, c in ((0, TEAL), (1, RED)):
        f.add_trace(go.Histogram(x=d.loc[d["cls"] == k, "conf"], name=CLASS_NAMES[k], marker_color=c, opacity=.65, xbins=dict(start=0, end=1, size=.05)))
    f.update_layout(barmode="overlay"); f.update_xaxes(title="detection confidence", range=[0, 1]); f.update_yaxes(title="detections"); return style(f)

def fig_people(fr):
    if fr.empty: return empty("No saved detections yet")
    c = fr["people"].value_counts().sort_index()
    f = go.Figure(go.Bar(x=c.index.astype(str), y=c.values, marker_color=TEAL))
    f.update_xaxes(title="people detected in a frame"); f.update_yaxes(title="frames"); f.update_layout(bargap=.3); return style(f)

def fig_tracks(tl):
    if tl.empty: return empty("No tracks yet")
    f = go.Figure(go.Scatter(x=tl["seconds"], y=tl["drowning_share"], mode="markers", marker=dict(size=[min(40, 8 + x / 8) for x in tl["frames"]], color=TEAL, opacity=.7, line=dict(color="white", width=1)),
                             text=[f"track {int(t)}: {int(n)} frames" for t, n in zip(tl["track_id"], tl["frames"])], hoverinfo="text+x+y"))
    f.update_xaxes(title="how long the track lasted (s)"); f.update_yaxes(title="share of frames labelled drowning", range=[-.05, 1.05]); return style(f)

# ---------------------------------------------------------------- cards
def banner(s, extra=""):
    note = f'<div class="ban idle" style="margin-top:10px">{esc(extra)}</div>' if extra else ""
    if s is None: return '<div class="ban idle">Upload a video and press Analyze. Results appear here.</div>'
    n = s["total_alarms"]
    if n: return f'<div class="ban alarm"><b>{n} alarm{"s" if n > 1 else ""} raised.</b> Review the snapshots below and confirm on site.</div>{note}'
    return f'<div class="ban ok"><b>No alarms in this video.</b> Copilot results support, and never replace, lifeguard judgment.</div>{note}'

def cards(s):
    if s is None: items = [("Frames", "-"), ("Alarms", "-"), ("Events", "-"), ("Speed", "-"), ("Wall time", "-")]
    else: items = [("Frames", f'{s["frames_processed"]:,}'), ("Alarms", s["total_alarms"]), ("Events", s["total_events"]),
                   ("Speed", f'{s["processing_fps"]} fps'), ("Wall time", f'{s["wall_time_s"]} s')]
    sub = {"Speed": f'source {s["fps"]:.0f} fps, real-time x{s["real_time_factor"]}' if s else "", "Alarms": "from state machine" if s else ""}
    return kpis([(k, v, sub.get(k, "")) for k, v in items])

def kpis(items):
    """items: (label, value, small caption[, colour of the value])."""
    def cell(n, i):
        val = f' style="color:{i[3]}"' if len(i) > 3 else ""
        return (f'<div class="kpi" style="--c:{ACCENTS[n % len(ACCENTS)]}"><div class="kl">{esc(i[0])}</div>'
                f'<div class="kv"{val}>{esc(i[1])}</div><div class="ks">{esc(i[2])}</div></div>')
    return '<div class="kpis">' + "".join(cell(n, i) for n, i in enumerate(items)) + "</div>"

def live(ev, t0):
    a = sum((getattr(e.type, "value", e.type) == "alarm") for e in ev)
    return f'<div class="ban idle">Analyzing... {int(time.time() - t0)} s elapsed, {len(ev)} events so far, {a} alarms.</div>'

# ---------------------------------------------------------------- actions
SKIP = gr.update()
def analyze(up, pick, fusion, conf, hold, tgmode):
    vp = Path(up) if up else (ROOT / "videos" / pick if pick else None)
    if vp is None: raise gr.Error("Upload a video or pick one from the videos folder.")
    if not vp.exists(): raise gr.Error(f"Video not found: {vp.name}")
    if not _run_lock.acquire(blocking=False): raise gr.Error("Another analysis is still running. Wait for it to finish.")
    note = None
    try:
        try: base, det = pipeline()
        except Exception as e: raise gr.Error(f"Could not load the detector ({type(e).__name__}). Check config.yaml and the weights/ folder.")
        from aquaguard.pipeline.runner import run_pipeline
        cfg = tuned_config(base, fusion, conf, hold)
        od = OUT / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        note = da.AlarmNotifier(base, od, tgmode)
        seen, res, t0 = [], {}, time.time()
        def hook(ev): seen.append(ev); note.on_event(ev)
        def work():
            try: res["s"] = run_pipeline(vp, cfg, od, detector=det, dump_detections=True, on_event=hook)
            except Exception as e:
                traceback.print_exc()  # full details in the terminal
                res["e"] = e
        t = threading.Thread(target=work, daemon=True); t.start()
        while t.is_alive():
            yield (live(seen, t0), SKIP, SKIP, SKIP, SKIP, SKIP, SKIP); time.sleep(.8)
        if "e" in res: raise gr.Error(f"Analysis failed: {type(res['e']).__name__}: {res['e']}")
        s = res["s"]
        try: (od / "settings_used.json").write_text(json.dumps(dict(fusion_mode=fusion, class_conf_threshold=conf, alarm_hold_s=hold, telegram_mode=tgmode, config_hash=s["config_hash"]), indent=2))
        except OSError: pass
        ev, dets = jl(od / "events.jsonl"), jl(od / "detections.jsonl")
        snaps = [(str(od / e["snapshot"]), f'{e["type"]} at {e["video_time_s"]} s, track {e["canonical_track_id"]}') for e in ev if e.get("snapshot")]
        v = od / "annotated.mp4"
        tg_msg = note.finish() if tgmode != da.OFF else ""
        vpath, vok = h264(v)
        vnote = "" if vok or not v.exists() else f"The annotated video could not be converted for the browser. Run: pip install imageio-ffmpeg (then restart), or open this file in a video player: {v}"
        yield (banner(s, " ".join(x for x in (tg_msg, vnote) if x)), str(vpath) if vok else None, cards(s), fig_curve(dets), fig_lanes(ev),
               pd.DataFrame(ev, columns=ECOLS) if ev else pd.DataFrame(columns=ECOLS),
               img_grid(snaps, 200, 560, "This run raised no alarm, so there are no alarm pictures.", compact=True))
    finally:
        if note is not None and note.ok: note.finish(0)  # stops the worker if the run failed
        _run_lock.release()

def history():
    rs = runs()
    df = pd.DataFrame([{"Run": label(r["run"]), "Video": r["video_name"], "Frames": r["frames_processed"], "Alarms": r["total_alarms"], "Events": r["total_events"],
                        "FPS": r["processing_fps"], "Config": r["config_hash"][:8]} for r in reversed(rs)], columns=["Run", "Video", "Frames", "Alarms", "Events", "FPS", "Config"])
    cols = ["run", "video", "type", "video_time_s", "canonical_track_id", "reason"]
    ev = [dict(e, run=label(r["run"]), video=r["video_name"]) for r in rs for e in jl(r["dir"] / "events.jsonl")]
    return fig_history(rs), fig_speed(rs), df, pd.DataFrame([{k: e.get(k) for k in cols} for e in ev], columns=cols)

def cfg_values():
    try:
        import yaml
        return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        return {}

STEP = '<div class="step"><div class="sn">{n}</div><div class="st">{t}</div><div class="sd">{d}</div></div>'
def pipeline_html():
    c = cfg_values(); sm, d = c.get("state_machine", {}) or {}, c.get("detector", {}) or {}
    steps = [("Detect", f"A {esc(dd.model_label(ROOT))} model finds each person and labels the box <b>normal</b> or <b>drowning</b> (confidence floor {d.get('conf', '?')}, image size {d.get('imgsz', '?')})."),
             ("Track", f"{esc(str(d.get('tracker', 'ByteTrack')).replace('.yaml', ''))} gives every swimmer an ID across frames; a lost ID can be re-linked within {(sm.get('relink') or {}).get('timeout_s', '?')} s."),
             ("Judge over time", f"A state machine looks at a {sm.get('class_window_s', '?')} s window: at least {sm.get('class_fraction_min', '?')} of frames labelled drowning above {sm.get('class_conf_threshold', '?')} confidence. One bad frame never raises an alarm."),
             ("Alarm", f"A swimmer must stay suspicious for {sm.get('alarm_hold_s', '?')} s to raise an alarm, then a {sm.get('cooldown_s', '?')} s cooldown avoids repeats."),
             ("Alert a human", "Snapshots and events are saved, and an optional Telegram message tells the lifeguard to check the pool.")]
    return '<div class="steps">' + "".join(STEP.format(n=i + 1, t=t, d=d_) for i, (t, d_) in enumerate(steps)) + "</div>"

def overview():
    h = dd.training_history(ROOT); rs = runs(); m = (h or {}).get("train_metrics") or {}
    g = lambda k: m.get(k)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
    kp = kpis([("Precision", fmt(g("metrics/precision(B)")), "alarms that were real"), ("Recall", fmt(g("metrics/recall(B)")), "real cases found"),
               ("mAP50", fmt(g("metrics/mAP50(B)")), "overall detection quality"), ("mAP50-95", fmt(g("metrics/mAP50-95(B)")), "strict box accuracy")]) if m else \
         '<div class="ban idle">Training metrics were not found. Keep the weights file in weights/ or run tools/extract_training_history.py.</div>'
    a = dd.aggregate(rs)
    kr = kpis([("Saved runs", a["runs"], f'{a["videos"]} video(s)'), ("Frames analyzed", f'{a["frames"]:,}', ""), ("Alarms raised", a["alarms"], f'in {a["runs_with_alarm"]} run(s)'),
               ("Avg speed", f'{a["mean_fps"]} fps', f'x{a["mean_rtf"]} real time')]) if a else '<div class="ban idle">No saved analysis runs yet. Analyze a video to fill this in.</div>'
    pts = []
    if m:
        ta = (h or {}).get("train_args") or {}
        pts.append(f'The detector was trained for {len((h.get("train_results") or {}).get("epoch", []))} epochs ({esc(dd.model_label(ROOT))}, image size {ta.get("imgsz", "?")}). On its validation data it reaches mAP50 {fmt(g("metrics/mAP50(B)"))}, precision {fmt(g("metrics/precision(B)"))} and recall {fmt(g("metrics/recall(B)"))}.')
        if g("metrics/mAP50(B)") and g("metrics/mAP50-95(B)"): pts.append(f'The gap between mAP50 ({fmt(g("metrics/mAP50(B)"))}) and mAP50-95 ({fmt(g("metrics/mAP50-95(B)"))}) usually means people are found reliably but boxes are not always drawn tightly.')
    if a: pts.append(f'{a["runs"]} saved run(s) over {a["videos"]} video(s) raised {a["alarms"]} alarm(s). Average processing speed is {a["mean_fps"]} fps, about x{a["mean_rtf"]} real time.')
    if train_images(TRAIN_FILES[:6]): pts.append("The Ultralytics validation plots in training/ come from a separate evaluation. Their scores can differ from the numbers above, so open the Model training page and compare them before quoting one accuracy figure.")
    pts.append("Limit: these videos have no ground-truth labels stored in the project, so false alarms and missed events are not measured here. Treat alarms as a prompt to look, not as a verdict.")
    return kp, fig_final(h), pipeline_html(), kr, '<ul class="find">' + "".join(f"<li>{esc(p)}</li>" for p in pts) + "</ul>"

def data_page():
    h = dd.training_history(ROOT); ta = (h or {}).get("train_args") or {}; names = (h or {}).get("names") or {}
    dimgs = train_images(DATA_FILES)
    facts = pd.DataFrame([
        {"Item": "Classes", "Value": ", ".join(f"{k} = {v}" for k, v in sorted(names.items())) or "0 = normal, 1 = drowning"},
        {"Item": "Training data location", "Value": ta.get("data", "not recorded") + "  (not included in this project folder)"},
        {"Item": "Image size used", "Value": ta.get("imgsz", "n/a")},
        {"Item": "Dataset size, class balance, missing values", "Value": ("See the Ultralytics dataset charts below (class counts and box sizes)." if any(c.startswith("Class counts") for _, c in dimgs) else "Labelled validation samples are shown below. Class counts are not available because labels.jpg was not provided.") if dimgs else "Not available: the dataset is not part of the project. Copy the Ultralytics run folder into training/ to see class counts and box sizes here."}])
    rs = runs(); dets, frames = dd.detection_stats(rs); tl = dd.track_lifetimes(dets)
    note = ('<div class="ban idle"><b>What this page shows.</b> The training dataset is not in the project files, so its size and class balance cannot be shown. '
            'Below are statistics of what the detector actually produced on the videos you analyzed (saved in outputs/). They describe model behaviour, not the training data.</div>')
    if dets.empty: kp = '<div class="ban idle">No saved detections yet. Analyze a video to fill the charts.</div>'
    else:
        dr = (dets["cls"] == 1).mean()
        kp = kpis([("Videos / runs", len(rs), ""), ("Frames", f"{len(frames):,}", ""), ("Detections", f"{len(dets):,}", f"{dr:.0%} labelled drowning"),
                   ("Tracks", len(tl), "distinct swimmer IDs"), ("Max people in a frame", int(frames["people"].max()), "")])
    return note, facts, kp, fig_class_dist(dets), fig_conf_hist(dets), fig_people(frames), fig_tracks(tl), img_grid(dimgs, 380, 1000, "Not available. Copy the Ultralytics run folder into training/ to show class counts, box sizes and labelled samples here.")

CAPTIONS = {"confusion_matrix": "Confusion matrix (counts)", "confusion_matrix_normalized": "Confusion matrix (share of each true class)",
            "PR_curve": "Precision-recall curve", "F1_curve": "F1 score vs confidence", "P_curve": "Precision vs confidence", "R_curve": "Recall vs confidence",
            "results": "Training results", "labels": "Class counts and box sizes (training labels)", "labels_correlogram": "Label correlogram",
            **{f"val_batch{i}_{k}": f"Validation sample {i}: {'true labels' if k == 'labels' else 'model predictions'}" for i in range(3) for k in ("labels", "pred")},
            **{f"train_batch{i}": f"Training sample batch {i}" for i in range(3)}}
DATA_FILES = ["labels.jpg", "labels_correlogram.jpg", "train_batch0.jpg", "train_batch1.jpg", "train_batch2.jpg", "val_batch0_labels.jpg"]
TRAIN_FILES = ["confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png", "results.png",
               "val_batch0_labels.jpg", "val_batch0_pred.jpg", "val_batch1_labels.jpg", "val_batch1_pred.jpg", "val_batch2_labels.jpg", "val_batch2_pred.jpg"]
def train_images(names):
    out = []
    for n in names:
        hit = glob.glob(str(TRAIN / "**" / n), recursive=True)
        if hit: out.append((hit[0], CAPTIONS.get(n.rsplit(".", 1)[0], n.rsplit(".", 1)[0].replace("_", " "))))
    return out

def model_perf():
    h = dd.training_history(ROOT); df = dd.history_frame(h); ta = (h or {}).get("train_args") or {}
    imgs = train_images(TRAIN_FILES)  # optional: Ultralytics plots if the training folder was copied in
    if df.empty and not imgs:
        msg = f'<div class="ban idle">No training results found. Keep the weights file in weights/ (it stores the training history) or copy the Ultralytics run folder into {esc(TRAIN)}.</div>'
        e = empty("Not available")
        return msg, "", e, e, e, e, e, pd.DataFrame(), pd.DataFrame(), img_grid([], empty="Not available.")
    be = dd.best_epoch(df); last = df.iloc[-1] if len(df) else None
    msg = ""
    kp = kpis([("Epochs", len(df), f'patience {ta.get("patience", "?")}'), ("Best epoch", be if be is not None else "n/a", "by Ultralytics fitness"),
               ("Final mAP50", f'{last["metrics/mAP50(B)"]:.3f}', ""), ("Final mAP50-95", f'{last["metrics/mAP50-95(B)"]:.3f}', ""),
               ("Final precision / recall", f'{last["metrics/precision(B)"]:.3f} / {last["metrics/recall(B)"]:.3f}', ""),
               ("Training time", f'{last["time"] / 3600:.1f} h', "as logged")]) if last is not None else ""
    cfg = pd.DataFrame([{"Setting": k, "Value": ta.get(k)} for k in ["model", "data", "epochs", "batch", "imgsz", "optimizer", "lr0", "patience", "seed", "mosaic", "close_mosaic"] if k in ta], columns=["Setting", "Value"])
    tbl = df[["epoch", "train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]].round(4) if len(df) else pd.DataFrame()
    return msg, kp, fig_loss(df, "box", "box loss"), fig_loss(df, "cls", "class loss"), fig_loss(df, "dfl", "DFL loss"), fig_metrics(df), fig_lr(df), cfg, tbl, img_grid(imgs, 380, 1000, "Not available. Copy the Ultralytics run folder into training/ to show the confusion matrix and PR curves here.", limit=20)

def alerts_status():
    st = da.status(Path("config.yaml")); lines = da.dry_run_tail(Path("outputs/telegram_dry_run.log"))
    ok = lambda b: GREEN if b else MUTE
    return kpis([("Telegram in config.yaml", "on" if st["enabled"] else "off", "used by the command line", ok(st["enabled"])), ("Config dry run", "on" if st["dry_run"] else "off", "", ok(st["dry_run"])),
                 ("Bot credentials", "set" if st["credentials"] else "not set", "token and chat id", ok(st["credentials"]))]), lines

def alert_test(live_send):
    msg = da.send_test(live_send)
    return f'<div class="ban idle">{esc(msg)}</div>', alerts_status()[1]

# ---------------------------------------------------------------- style
_ICON = {
    "logo": "<path d='M2 18c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2'/><path d='M2 13c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2'/><circle cx='12' cy='5.5' r='2.5'/>",
    "overview": "<rect x='3' y='3' width='7' height='7' rx='1.6'/><rect x='14' y='3' width='7' height='7' rx='1.6'/><rect x='3' y='14' width='7' height='7' rx='1.6'/><rect x='14' y='14' width='7' height='7' rx='1.6'/>",
    "analyze": "<rect x='2.5' y='5' width='13' height='14' rx='3'/><path d='M15.5 10l6-3v10l-6-3z'/>",
    "history": "<circle cx='12' cy='12' r='9'/><path d='M12 7v5.2l3.4 2'/>",
    "data": "<path d='M5 20v-9M12 20V4M19 20v-6'/><path d='M3 20h18'/>",
    "model": "<path d='M3 17l6-6 4 4 8-9'/><path d='M15 6h6v6'/>",
    "alerts": "<path d='M6 9a6 6 0 0112 0c0 7 3 8.5 3 8.5H3S6 16 6 9z'/><path d='M10 21a2 2 0 004 0'/>"}
ICONS = {k: k for k in _ICON}
def svg(name, color="#fff", size=30, sw=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">{_ICON[name]}</svg>')
def icon_url(name, color): return 'url("data:image/svg+xml,' + urllib.parse.quote(svg(name, color, 24, 2)) + '")'

LOGO = svg("logo", "#FFFFFF", 26)
THEME = gr.themes.Base(primary_hue="teal", neutral_hue="slate", font=[gr.themes.GoogleFont("Manrope"), "system-ui", "sans-serif"]).set(
    body_background_fill=BG, body_text_color=INK, body_text_color_subdued=MUTE, block_background_fill="transparent", block_border_width="0px", block_shadow="none", block_padding="0px",
    block_label_text_color=INK, block_title_text_color=INK,
    button_primary_background_fill=TEAL, button_primary_background_fill_hover=TEAL_D, button_primary_text_color="white",
    input_background_fill="#FFFFFF", input_border_width="1px", input_border_color="#CFE0E8", input_radius="12px", button_large_radius="14px")
def _nav_icon_css():
    out = []
    for q in _ICON:
        if q == "logo": continue
        out.append(f".ni-{q}{{background-image:{icon_url(q, '#BFE3EA')}!important}}")
        out.append(f".on.ni-{q}{{background-image:{icon_url(q, '#FFFFFF')}!important}}")
    return "\n".join(out)
NAV_ICON_CSS = _nav_icon_css()
CSS = f"""
.gradio-container{{max-width:1500px!important;padding:20px 26px!important;background:{BG}!important;font-size:15px}} footer{{display:none!important}}
.gradio-container, .gradio-container button, .gradio-container input, .gradio-container textarea{{font-family:'Manrope',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif!important}}
/* sidebar */
#side{{background:linear-gradient(180deg,{NAVY} 0%,{NAVY2} 100%);border-radius:24px;padding:26px 16px!important;position:sticky;top:20px;align-self:flex-start;min-height:calc(100vh - 40px);box-shadow:0 14px 34px rgba(10,37,64,.22)}}
.brand{{display:flex;align-items:center;gap:12px;padding:2px 8px 26px;color:#fff}}
.logo{{width:46px;height:46px;border-radius:14px;background:linear-gradient(135deg,{TEAL},#5CE1E6);display:flex;align-items:center;justify-content:center;font-size:24px;box-shadow:0 6px 16px rgba(15,163,177,.45)}}
.bt{{font-size:21px;font-weight:800;line-height:1.1}} .bs{{font-size:13px;font-weight:600;color:#BFE6EE;margin-top:3px}}
.nav{{justify-content:flex-start!important;text-align:left!important;background-color:transparent!important;color:#DDEFF4!important;border:none!important;box-shadow:none!important;font-weight:600!important;font-size:15.5px!important;padding:14px 16px 14px 52px!important;border-radius:14px!important;margin-bottom:4px!important;background-repeat:no-repeat!important;background-position:16px center!important;background-size:21px!important}}
.nav:hover{{background-color:rgba(255,255,255,.10)!important;color:#fff!important}}
.on{{background-color:{TEAL}!important;color:#fff!important;box-shadow:0 6px 16px rgba(15,163,177,.40)!important}}
{NAV_ICON_CSS}
.foot{{margin:26px 6px 0;padding:14px 16px;border-radius:14px;background:rgba(255,255,255,.08);color:#D2EAF0;font-size:12.5px;line-height:1.9}}
/* page header */
.hero{{background:linear-gradient(120deg,{NAVY} 0%,{NAVY2} 55%,{TEAL_D} 100%);border-radius:22px;padding:26px 30px;color:#fff;display:flex;align-items:center;gap:18px;box-shadow:0 10px 26px rgba(10,37,64,.18)}}
.hero .hi{{font-size:34px;width:62px;height:62px;border-radius:18px;background:rgba(255,255,255,.14);display:flex;align-items:center;justify-content:center;flex:none}}
.h{{font-size:27px;font-weight:800;letter-spacing:-.01em}} .s{{font-size:15px;color:#E3F3F7;margin-top:4px;line-height:1.5}}
/* cards */
.card{{background:#fff!important;border-radius:20px!important;padding:22px 24px!important;border:1px solid #DFEBF1!important;box-shadow:0 6px 20px rgba(10,37,64,.06)!important;gap:12px!important;min-width:0!important}}
.card .block,.card .form,.card .wrap{{background:transparent!important;border:none!important;box-shadow:none!important}}
.ct{{font-size:17px;font-weight:800;color:{INK};display:flex;align-items:center;gap:10px}} .ct::before{{content:"";width:5px;height:20px;border-radius:3px;background:linear-gradient(180deg,{TEAL},{VIOLET})}}
.cs{{font-size:14px;color:{MUTE};margin-top:-4px;line-height:1.55}} .stack{{gap:22px!important}}
.gradio-container label span, .gradio-container [data-testid="block-info"]{{color:{INK}!important;font-weight:700!important;font-size:14px!important}}
.gradio-container input, .gradio-container textarea{{color:{INK}!important;font-size:15px!important;background:#fff!important}}
#go button, button#go{{height:54px;font-size:17px!important;font-weight:800!important;border-radius:16px!important;box-shadow:0 8px 20px rgba(15,163,177,.35)!important}}
/* kpis */
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px}}
.kpi{{background:#fff;border:1px solid #DFEBF1;border-top:5px solid var(--c,{TEAL});border-radius:18px;padding:16px 20px 14px;box-shadow:0 6px 18px rgba(10,37,64,.06)}}
.kl{{font-size:12.5px;font-weight:700;color:{MUTE};text-transform:uppercase;letter-spacing:.05em}} .kv{{font-size:30px;font-weight:800;color:{INK};margin-top:6px;line-height:1.1}} .ks{{font-size:13px;color:{MUTE};min-height:16px;margin-top:4px}}
/* banners */
.ban{{border-radius:16px;padding:16px 20px;font-size:15px;line-height:1.55;border-left:7px solid}}
.idle{{background:{FOAM};color:{INK};border-color:{TEAL}}} .ok{{background:#E2F6F1;color:#0E5846;border-color:{GREEN}}} .alarm{{background:#FDEAEA;color:#8F2226;border-color:{RED}}}
/* how-it-works */
.steps{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}}
.step{{background:linear-gradient(180deg,#F3FAFC,#E8F5F8);border:1px solid #D3EAEF;border-radius:16px;padding:13px 14px}} .sn{{width:26px;height:26px;border-radius:13px;background:linear-gradient(135deg,{TEAL},{VIOLET});color:#fff;font-weight:800;text-align:center;line-height:26px;font-size:13px}}
.st{{font-weight:800;font-size:15px;color:{INK};margin:8px 0 4px}} .sd{{font-size:12.5px;color:#26414F;line-height:1.55}}
.find{{margin:0;padding-left:22px;color:{INK};font-size:15px;line-height:1.85}} .find li{{margin-bottom:4px}}
.help{{font-size:15px;line-height:1.8;color:#1F3A49}}
/* make every Gradio label, hint and placeholder dark enough to read */
:root, .gradio-container, .dark, .dark .gradio-container{{color-scheme:light!important;--background-fill-primary:#FFFFFF!important;--background-fill-secondary:#F3F8FB!important;--border-color-primary:#D2E3EA!important;--block-border-color:#DDE9EF!important;--input-background-fill:#FFFFFF!important;--input-border-color:#CFE0E8!important;--color-accent-soft:#E4F6F8!important;--table-even-background-fill:#FFFFFF!important;--table-odd-background-fill:#F3F9FB!important;--table-border-color:#D5E4EA!important;--table-row-focus:#E4F6F8!important;--table-text-color:#0B2231!important;--font-mono:'Manrope',system-ui,-apple-system,'Segoe UI',sans-serif!important;--body-text-color-subdued:#2F4B5A!important;--block-info-text-color:#2F4B5A!important;--input-placeholder-color:#4A6575!important;--block-label-text-color:{INK}!important;--block-title-text-color:{INK}!important;--body-text-color:{INK}!important;--neutral-500:#2F4B5A!important;--neutral-400:#4A6575!important}}
.gradio-container .label-wrap, .gradio-container .label-wrap span, .gradio-container label, .gradio-container label span, .gradio-container .info, .gradio-container [data-testid="block-info"]{{color:{INK}!important;opacity:1!important;font-weight:700!important}}
.gradio-container input::placeholder, .gradio-container textarea::placeholder, .gradio-container .placeholder{{color:#4A6575!important;opacity:1!important}}
.gradio-container .secondary-wrap, .gradio-container .wrap-inner, .gradio-container ul.options li{{color:{INK}!important}}
.pics{{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--min,200px),1fr));gap:14px}}
.pics.compact{{grid-template-columns:repeat(auto-fill,280px)}}
.pics.compact .pic{{background:#fff;box-shadow:0 4px 14px rgba(10,37,64,.08)}}
.pic{{margin:0;background:#F3F9FB;border:1px solid #D5E4EA;border-radius:14px;padding:8px;text-align:center}}
.pic img{{width:100%;height:auto;display:block;border-radius:10px;background:#fff}}
.pic figcaption{{font-size:13px;font-weight:600;margin-top:6px;color:{MUTE}!important}}
#annot{{justify-content:center!important}} #annot video{{object-fit:contain}}
/* tables: navy header + white text, light rows + dark text (readable in light and dark mode) */
.gradio-container table, .gradio-container .table-wrap{{background:#FFFFFF!important;color:{INK}!important;font-family:'Manrope',system-ui,sans-serif!important;font-size:14px!important}}
.gradio-container table thead th, .gradio-container table thead th *{{background:{NAVY}!important;color:#FFFFFF!important;font-weight:700!important}}
.gradio-container table tbody td, .gradio-container table tbody td *{{background-color:#FFFFFF!important;color:{INK}!important}}
.gradio-container table tbody tr:nth-child(even) td, .gradio-container table tbody tr:nth-child(even) td *{{background-color:#F3F9FB!important}}
.gradio-container table tbody tr:hover td, .gradio-container table tbody tr:hover td *{{background-color:#E4F6F8!important}}
.gradio-container table th, .gradio-container table td{{border-color:#D5E4EA!important}}
/* light text on every dark surface, dark text on every light surface (set explicitly so Gradio cannot override it) */
.brand, .brand .bt{{color:#FFFFFF!important}} .brand .bs{{color:#BFE6EE!important}}
.hero, .hero .h{{color:#FFFFFF!important}} .hero .s{{color:#E3F3F7!important}}
.foot, .foot *{{color:#D6ECF2!important}} .foot b{{color:#FFFFFF!important}}
.sn{{color:#FFFFFF!important}} .st, .ct, .ct *{{color:{INK}!important}} .sd{{color:#26414F!important}} .cs, .kl, .ks{{color:{MUTE}!important}}
.idle, .idle *{{color:{INK}!important}} .ok, .ok *{{color:#0E5846!important}} .alarm, .alarm *{{color:#8F2226!important}}
.find, .find *, .help, .help *{{color:#1F3A49!important}}
@media (max-width:760px){{.steps{{grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}}}}
@media (max-width:900px){{#side{{position:static;min-height:auto}} .hero{{padding:20px}} .h{{font-size:22px}}}}
"""

PAGES = ["overview", "analyze", "history", "data", "model", "alerts"]
NAMES = {"overview": "Overview and results", "analyze": "Analyze video", "history": "Run history", "data": "Data and EDA", "model": "Model training", "alerts": "Alerts"}
def ncls(p, on=False): return ["nav", f"ni-{p}"] + (["on"] if on else [])
def hd(t, s, icon="logo"): return f'<div class="hero"><div class="hi">{svg(icon, "#FFFFFF", 30)}</div><div><div class="h">{t}</div><div class="s">{s}</div></div></div>'
def ct(t, sub=""): return f'<div class="ct">{t}</div>' + (f'<div class="cs">{sub}</div>' if sub else "")
def show(p): return [gr.update(visible=q == p) for q in PAGES] + [gr.update(elem_classes=ncls(q, q == p)) for q in PAGES]
def vids():
    d = ROOT / "videos"; return sorted(v.name for v in d.glob("*") if v.suffix.lower() in VEXT) if d.exists() else []
def plot(): return gr.Plot(empty("Loading..."), show_label=False, container=False)

with gr.Blocks(title="AquaGuard") as demo:
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=230, elem_id="side"):
            gr.HTML(f'<div class="brand"><div class="logo">{LOGO}</div><div><div class="bt">AquaGuard</div><div class="bs">Lifeguard Copilot</div></div></div>')
            nav = {p: gr.Button(NAMES[p], elem_classes=ncls(p, p == PAGES[0])) for p in PAGES}
            gr.HTML(f'<div class="foot"><b>{html.escape(dd.model_label(ROOT))}</b> detector<br><b>ByteTrack</b> tracking<br>States: normal, suspicious, alarm</div>')
        with gr.Column(scale=5, min_width=0):
            # ---- overview and final results
            with gr.Column(elem_classes="stack") as p_ov:
                gr.HTML(hd("Overview and results", "AquaGuard watches pool video and asks a lifeguard to look when a swimmer shows signs of drowning for a sustained time.", icon=ICONS["overview"]))
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("How it works", "The settings below are read from config.yaml, so they always match the running system.")); ov_pipe = gr.HTML()
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Final detector quality", "Validation results stored with the trained weights."))
                        ov_k = gr.HTML(); ov_f = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Results on analyzed videos", "Totals over every saved run in outputs/.")); ov_r = gr.HTML()
                        gr.HTML(ct("Main findings")); ov_n = gr.HTML()
            # ---- analyze
            with gr.Column(visible=False, elem_classes="stack") as p_an:
                gr.HTML(hd("Analyze video", "Upload a pool video. Copilot flags suspicious and alarm moments for a lifeguard to confirm.", icon=ICONS["analyze"]))
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes="card"):
                        gr.HTML(ct("1. Choose a video", "Upload a file, or pick one from the videos folder."))
                        up = gr.Video(show_label=False, height=320); pick = gr.Dropdown(vids(), label="Or pick from the videos folder")
                    with gr.Column(scale=1, elem_classes="card", elem_id="annot"):
                        gr.HTML(ct("2. Annotated result", "Boxes and states drawn on the video.")); ovid = gr.Video(show_label=False, height=320, interactive=False)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("3. Run", "Choose whether to send Telegram alerts, then press Analyze."))
                    with gr.Row(equal_height=True):
                        tg = gr.Dropdown(da.MODES, value=da.OFF, label="Telegram alerts for this run (optional)", scale=2)
                        go_btn = gr.Button("Analyze video", variant="primary", elem_id="go", scale=1, min_width=220)
                    with gr.Accordion("Detection settings (optional, this run only)", open=False):
                        _sm = (cfg_values().get("state_machine") or {})
                        fusion = gr.Dropdown(["class_only", "motion_only", "class_and_motion", "class_or_motion"], value=_sm.get("fusion_mode", "class_only"), label="Fusion mode")
                        conf = gr.Slider(0.1, 0.95, value=float(_sm.get("class_conf_threshold", 0.5)), step=0.05, label="Class confidence threshold")
                        hold = gr.Slider(1, 8, value=float(_sm.get("alarm_hold_s", 3)), step=0.5, label="Alarm hold (seconds)")
                status = gr.HTML(banner(None)); kp = gr.HTML(cards(None))
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Event lanes")); lanes = gr.Plot(empty("Run a video to see results"), show_label=False, container=False)
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("People tracked and drowning confidence")); curve = gr.Plot(empty("Run a video to see results"), show_label=False, container=False)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Events in this run")); edf = gr.Dataframe(pd.DataFrame(columns=ECOLS), show_label=False, interactive=False, max_height=280)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Alarm snapshots", "Click a picture to enlarge it.")); gal = gr.HTML(img_grid([], empty="Alarm pictures appear here after an analysis that raises an alarm."))
            # ---- history
            with gr.Column(visible=False, elem_classes="stack") as p_hi:
                gr.HTML(hd("Run history", "Every run saved in the outputs folder, with the config hash it used.", icon=ICONS["history"]))
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Alarms per run")); hb = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Processing speed per run", "Above the dashed line the system keeps up with live video.")); hs = plot()
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Runs")); hdf = gr.Dataframe(show_label=False, interactive=False, max_height=280)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("All events")); hev = gr.Dataframe(show_label=False, interactive=False, max_height=320)
            # ---- data and EDA
            with gr.Column(visible=False, elem_classes="stack") as p_da:
                gr.HTML(hd("Data and exploratory analysis", "What is known about the data, and what the detector produced on analyzed videos.", icon=ICONS["data"]))
                dnote = gr.HTML()
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Dataset facts")); dfacts = gr.Dataframe(show_label=False, interactive=False, max_height=240)
                dk = gr.HTML()
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Detections by class", "Counted over saved runs.")); dcls = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Detection confidence", "A tall right-hand bar means confident detections.")); dconf = plot()
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("People per frame")); dppl = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Tracks", "One dot per swimmer ID. Dots near the top were mostly labelled drowning.")); dtrk = plot()
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Training dataset charts", "Class counts, box sizes and labelled samples from the Ultralytics run. Shown when the files are in training/.")); dgal = gr.HTML()
            # ---- model training
            with gr.Column(visible=False, elem_classes="stack") as p_mo:
                gr.HTML(hd("Model training", "How the detector learned, and how well it performs.", icon=ICONS["model"]))
                mmsg = gr.HTML(); mk = gr.HTML()
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Box loss", "Lower is better. A big gap between the lines suggests overfitting.")); l1 = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Class loss")); l2 = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("DFL loss")); l3 = plot()
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Validation metrics per epoch", "Higher is better.")); mm = plot()
                    with gr.Column(elem_classes="card"):
                        gr.HTML(ct("Learning rate")); lr = plot()
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Training settings")); mcfg = gr.Dataframe(show_label=False, interactive=False, max_height=300)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Every epoch")); mtb = gr.Dataframe(show_label=False, interactive=False, max_height=320)
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Ultralytics validation plots", "Confusion matrix, PR curve, F1 curve and sample predictions from the training folder."))
                    gr.HTML('<div class="ban idle"><b>Two sources, check the numbers.</b> The curves above come from the history stored inside the weights file. The pictures below come from the Ultralytics run folder in <code>training/</code>. '
                            'If they were produced on different data (for example a separate validation or test run), their scores will differ. Each picture shows its own score in its legend, so quote the one that matches the data you are describing.</div>')
                    mg = gr.HTML()
            # ---- alerts
            with gr.Column(visible=False, elem_classes="stack") as p_al:
                gr.HTML(hd("Alerts", "Telegram alert status. Credentials are read from the environment and are never shown here.", icon=ICONS["alerts"]))
                ast = gr.HTML(); amsg = gr.HTML()
                with gr.Column(elem_classes="card"):
                    gr.HTML(ct("Dry-run log")); alog = gr.Textbox(show_label=False, lines=8, interactive=False)
                    with gr.Row():
                        tb = gr.Button("Send test (dry run)", variant="primary"); tl_ = gr.Button("Send real test message"); rb = gr.Button("Refresh")
    pages, navs = [p_ov, p_an, p_hi, p_da, p_mo, p_al], [nav[p] for p in PAGES]
    ov_out, hi_out, da_out = [ov_k, ov_f, ov_pipe, ov_r, ov_n], [hb, hs, hdf, hev], [dnote, dfacts, dk, dcls, dconf, dppl, dtrk, dgal]
    mo_out = [mmsg, mk, l1, l2, l3, mm, lr, mcfg, mtb, mg]
    for p in PAGES: nav[p].click(lambda p=p: show(p), None, pages + navs)
    nav["overview"].click(overview, None, ov_out); nav["history"].click(history, None, hi_out); nav["data"].click(data_page, None, da_out)
    nav["model"].click(model_perf, None, mo_out); nav["alerts"].click(alerts_status, None, [ast, alog])
    demo.load(overview, None, ov_out)
    go_btn.click(analyze, [up, pick, fusion, conf, hold, tg], [status, ovid, kp, curve, lanes, edf, gal])
    tb.click(lambda: alert_test(False), None, [amsg, alog]); tl_.click(lambda: alert_test(True), None, [amsg, alog]); rb.click(alerts_status, None, [ast, alog])

def launch(**kw):
    demo.queue(); return demo.launch(css=CSS, theme=THEME, prevent_thread_lock=True, **kw)

if __name__ == "__main__":
    launch(share=False, server_name=os.environ.get("AQUAGUARD_HOST", "127.0.0.1"), server_port=int(os.environ.get("AQUAGUARD_PORT", "7860")))
    demo.block_thread()  # launch() returns immediately (prevent_thread_lock=True); keep the script alive when run from a terminal
