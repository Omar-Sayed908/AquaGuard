# AquaGuard Lifeguard Copilot: dashboard

AquaGuard watches pool video, tracks every swimmer, and asks a lifeguard to look when someone shows signs of
drowning for a sustained time. This folder is the full project plus an upgraded Gradio dashboard.
It supports a lifeguard and never replaces one.

## What is in this folder

| Path | What it is |
|---|---|
| `aquaguard_dashboard.py` | The dashboard (start here) |
| `dashboard_data.py` | Reads runs, training history and statistics. No Gradio needed |
| `dashboard_alerts.py` | Telegram alerts for the dashboard (background, safe, never shows secrets) |
| `aquaguard/` | The original project code, unchanged (detector, tracking, state machine, alerts, CLI) |
| `config.yaml` | Original configuration, unchanged |
| `weights/best.pt` | Trained detector (current model). It also stores the training history the dashboard plots |
| `assets/training_history.json` | Cache of that training history. It is tied to the exact weights file and rebuilt automatically when you replace the model |
| `outputs/` | Saved analysis runs. One sample run is included; your own runs appear here |
| `videos/` | Put videos here to pick them from the Analyze page |
| `training/` | Put the Ultralytics training run here (results, confusion matrix, PR curve, labels charts). See `training/README.txt` |
| `tools/extract_training_history.py` | Rebuilds `assets/training_history.json` from the weights |
| `tests/test_data_layer.py` | Quick self-check of the dashboard's data layer |
| `requirements.txt`, `.env.example` | Dependencies and the Telegram settings template |

## Run it

1. **Extract** the ZIP anywhere and open a terminal in the extracted `aquaguard` folder.
2. **Create and activate a virtual environment** (Python 3.11 recommended):
   - Windows: `py -3.11 -m venv .venv` then `.venv\Scripts\activate`
   - macOS / Linux: `python3.11 -m venv .venv` then `source .venv/bin/activate`
3. **Install dependencies:** `pip install -r requirements.txt`
4. **Annotated video:** nothing extra to install. `imageio-ffmpeg` (in `requirements.txt`) ships its own ffmpeg, and the dashboard converts the result to H.264 so the browser can play it.
5. **Optional, Telegram:** see below.
6. **Launch:** `python aquaguard_dashboard.py`
7. **Open** http://127.0.0.1:7860 . Change the address or port with `AQUAGUARD_HOST` / `AQUAGUARD_PORT`.

In Colab: `import aquaguard_dashboard as d; d.launch(share=True)` (set `AQUAGUARD_DIR` to the project folder first).

## Check that everything works

- `python tests/test_data_layer.py` prints `ALL DATA-LAYER CHECKS PASSED`.
- **Overview** shows precision, recall, mAP50 and mAP50-95 of the model in `weights/best.pt`.
- **Model training** shows the loss and metric curves of every epoch of that model.
- **Run history** and **Data and EDA** show the sample run (1 video, 451 frames, 1 alarm).
- **Analyze**: pick or upload a video and press Analyze. You should see the live counter, the annotated video, event lanes, and the snapshot of any alarm.
- **Alerts**: press *Send test (dry run)*. A new entry appears in the log.


## How an alarm is raised

There is nothing to switch on: alarms are raised automatically while a video is analyzed. For one swimmer, the detector must label them
**drowning** with confidence above 0.5 in at least 60% of the frames of a 2 s window, and that suspicious state must then last for
**3 s** (`alarm_hold_s`). After an alarm, the same swimmer cannot alarm again for 30 s (`cooldown_s`). All values are in `config.yaml`, and the
Overview page shows the current ones. Each alarm saves a snapshot, appears in the event table, and, if you chose it, is sent to Telegram.
To see an alarm, analyze the sample drowning video; to test only the Telegram message, use the Alerts page.

## Telegram alerts

1. In Telegram, talk to **@BotFather**, create a bot, and copy the token.
2. Open a chat with your new bot and press **Start** (for a group, add the bot to it). Find the chat id, for example by opening `https://api.telegram.org/bot<TOKEN>/getUpdates` after sending the bot a message.
3. Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, or export them in your terminal. Restart the dashboard.
4. On the **Alerts** page press *Send real test message*. Then on **Analyze** choose **Send to Telegram** in "Telegram alerts for this run".

Modes on the Analyze page: **Off** (default), **Dry run** (writes `outputs/telegram_dry_run.log`, sends nothing), **Send to Telegram**.
Alerts go through the project's own sender in a background thread, with its retries and rate-limit handling, so a slow or failing Telegram never blocks analysis.
After each run the banner says how many alerts were delivered or failed. The token and chat id are read only from the environment or `.env`, are never shown in the UI, and the project's logging masks the token.

## What changed compared with the original dashboard

- New pages: Overview and results, Data and EDA, Model training. Run history gained a speed chart.
- Model training now works without a `training/` folder, because it reads the history stored in the weights.
- Telegram can be used for real from the dashboard, with snapshots attached. Photos work because the dashboard works out the snapshot path itself.
- Fixed: crash when `ffmpeg` is missing, the script exiting right after launch, two analyses running at once, unescaped video names in the page, annotated videos that browsers could not play, and the error `'NoneType' object is not subscriptable` that appeared when analyzing a second video in the same session (the dashboard now resets the Ultralytics tracker safely; project code is untouched).
- New look: navy and teal theme, larger clearer text, icon navigation, page banners, coloured metric cards and numbered steps on the Analyze page.
- Unchanged: the analysis flow and look.

## Replacing the model

1. Put the new weights in `weights/` (this project uses `weights/best.pt`). Delete the previous `.pt` file so there is no mix-up.
2. If the file has a different name, set `detector.weights` in `config.yaml` to it.
3. Delete the old plots in `training/` and copy in the ones from the new training run (see `training/README.txt`).
4. Restart the dashboard. The training history is re-read from the new weights automatically (or run `python tools/extract_training_history.py`).

Runs saved in `outputs/` were made by the earlier model and stay as history. Each run records `config_hash` and the weights hash, so you can tell which model produced it.

## Honest limits

- **No dataset in the project.** Dataset size, class balance and missing values cannot be shown. The Data page says so and only shows statistics of detections made on your analyzed videos.
- **Confusion matrix, PR/F1 curves and validation samples** come from the Ultralytics run folder, not from the weights. Copy them from the Ultralytics run folder of the current model into `training/` and they appear automatically (or set `AQUAGUARD_TRAIN_DIR`). Without `results.csv` / `labels.jpg`, class counts are not shown.
- **Two sets of scores.** The curves come from the history stored in the weights, the pictures in `training/` from a separate Ultralytics evaluation. If their scores differ, check which data split each used before quoting a single accuracy figure.
- **Alarm accuracy is not measured.** The videos have no ground-truth labels, so false alarms and missed events are unknown.
- Training metrics come from the validation set used during training, as stored in the checkpoint.
- Known issue left as is: `aquaguard/cli.py` (`run --telegram`) never receives the snapshot path, so CLI alerts are text only. Use the dashboard for alerts with photos.
- The `api/` service folder from the original Drive project is not needed by the dashboard and is not included.

## Troubleshooting

- *"Could not load the detector"*: run from the project folder and check that `weights/best.pt` exists and matches `detector.weights` in `config.yaml`.
- *Telegram test fails*: check the token, the chat id, and that you pressed Start on the bot. Details appear in the terminal.
- *Annotated video missing*: the banner under the video explains why. Run `pip install imageio-ffmpeg`, restart, and analyze again. The raw file is always saved in `outputs/<run>/annotated.mp4`.
- *"Analysis failed" message*: the full error is printed in the terminal where you launched the dashboard. Send me that text.
