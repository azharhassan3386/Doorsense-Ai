# DoorSense AI v2 — Smart Store Footfall & Dwell-Time Analytics

Counts people entering and leaving a store and measures how long each visitor stays at the entrance, from a single CCTV camera. Detection by **YOLO26**, tracking by **BoT-SORT + ReID**, counting by a **two-line virtual gate**.

![Preview](docs/preview_simulation.png)

## What's in v2

| Area | v1 | v2 |
|---|---|---|
| Detection / tracking | YOLO26 + BoT-SORT ReID | same, with ReID config included (`botsort_reid.yaml`) |
| IN / OUT counting | two-line gate | two-line gate, now with **dead-band**, **turn-back cancel**, **same-frame double-crossing handling** and **line-span margin** |
| Persistent IDs | tracker IDs | **visitor IDs (V000123)** with **ID stitching** that repairs tracker ID switches mid-frame (never merges people at the frame border) |
| Dwell time | avg / max | avg / **median** / max / **live per-person timers**, grace period for flickering detections, noise filter |
| Occupancy | – | **live "people inside"**, peak occupancy, capacity limit |
| Alerts | – | **capacity exceeded**, **loitering at the door**, optional **webhook** (Slack / Discord / n8n …) |
| Heatmap | – | **dwell heatmap** (person-seconds), persisted across restarts |
| Storage | CSV | **SQLite + CSV**, run IDs, hourly queries |
| Audit | snapshot per count | snapshot per count + **optional head-area blur (privacy)** |
| UI | OpenCV window | OpenCV HUD + **Streamlit dashboard** + **daily HTML report** |
| Setup | edit pixel coords | **click-to-calibrate tool**, resolution-independent (normalized) geometry |
| Sources | video / camera | video / webcam / **RTSP with auto-reconnect**, frame skipping, headless mode |
| Testing | – | **model-free simulator** + 23 automated tests |

## Quick start

```bash
pip install -r requirements.txt

# 1) try it with no camera and no model
python main.py --simulate --show

# 2) draw the gate lines and door zone on your own video / camera
python main.py --calibrate --source store.mp4

# 3) run
python main.py --source store.mp4 --show --save-video output/annotated.mp4
python main.py --source rtsp://user:pass@192.168.1.20/stream1 --headless --capacity 25

# 4) look at the results
streamlit run dashboard.py
python main.py --report              # output/reports/report_<today>.html
```

`yolo26n.pt` downloads automatically on first run. Use `--weights yolo26s.pt` for more accuracy, or `yolo11n.pt` if your ultralytics version predates YOLO26.

Keys in the live window: `q` quit · `h` heatmap · `z` zone · `r` reset counts · `p` pause · `s` screenshot.

## How counting works

```
        outside
  ───────────────── A   (outer line)
   ░░░ door zone ░░░    <- dwell time is measured here
  ───────────────── B   (inner line)
        inside
```

A visitor is counted only after crossing **both** lines in order: A→B is `a_to_b` (default IN), B→A is the opposite. Crossing one line and turning back counts nothing, so people hovering at the threshold don't inflate the numbers. Dwell time is the time between a visitor entering and leaving the door-zone polygon.

## Calibration and tuning

- Place lines **perpendicular to the walking direction**, roughly one body-width apart, and make them wider than the doorway.
- Keep the door zone slightly larger than the two lines so dwell covers the approach.
- `anchor: center` suits a true overhead camera; use `bottom_center` (feet) for an angled CCTV view.
- If people are counted twice, raise `gate.deadband_px`; if fast walkers are missed, lower `process_every_n` or raise `gate.margin_px`.
- Everything is documented inline in `config.yaml`.

## Output files (`output/`)

```
doorsense.db            SQLite: crossings, dwell_sessions, alerts
crossings.csv           timestamp, run_id, visitor_id, direction, occupancy, snapshot
dwell_sessions.csv      run_id, visitor_id, start, end, duration_s
alerts.csv
snapshots/IN|OUT/<date>/<time>_V<id>.jpg      one annotated image per counted crossing
heatmap.jpg / heatmap.npy
live.json  summary.json
reports/report_<date>.html
```

## Tests

```bash
pytest -q
```

The simulator scripts 20 people (straight in/out, turn-backs, loiterers, pauses inside the gate, and tracker ID switches in the middle of a crossing) and checks that counts, unique visitors, audit snapshots, alerts and the report all come out right. One test also proves the point of ID stitching: with it off, the three ID switches lose counts.

## Honest limitations

- **Camera angle matters.** COCO-pretrained YOLO models are trained mostly on side and oblique views. A true 90° top-down camera sees heads and shoulders, where accuracy drops. A mounting angle of about 30–60° from vertical works far better; for a pure overhead camera, fine-tune on top-down person data.
- **Validated on a synthetic scene and a sample photo, not on your store.** Always compare the counter against a manual count of a representative clip (15–30 minutes) and tune the lines before trusting the numbers.
- **Groups and heavy occlusion** (people walking shoulder to shoulder) can merge into one detection and under-count.
- **ID stitching is a safety net, not a re-identification system.** It only repairs short mid-frame losses; the same person leaving and returning later is a new visitor.

## Privacy

The system counts and times people; it does not recognise faces or identities. Still, snapshots are images of customers: use `--blur`, set a retention period, post CCTV/analytics notices, and check local privacy and data-protection rules before deploying.

## Layout

```
main.py                 CLI
dashboard.py            Streamlit dashboard
config.yaml             all settings
botsort_reid.yaml       tracker config (ReID on)
doorsense/              detector, gate, dwell, identity, heatmap, engine, storage, alerts, overlay, report, simulate, calibrate
tests/                  pytest suite
```
