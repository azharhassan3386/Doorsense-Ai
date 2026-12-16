"""Streamlit dashboard:  streamlit run dashboard.py"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from doorsense.storage import connect_readonly

st.set_page_config(page_title="DoorSense AI", page_icon="🚪", layout="wide")
st.title("🚪 DoorSense AI")
st.caption("Store footfall and door-zone dwell-time analytics")

out_dir = Path(st.sidebar.text_input("Output folder", "output"))
all_days = st.sidebar.checkbox("All dates", value=False)
day = st.sidebar.date_input("Date", value=date.today(), disabled=all_days)
st.sidebar.caption("Live numbers refresh every 3 s while the counter is running.")

db_path = out_dir / "doorsense.db"
if not db_path.exists():
    st.info(f"No data yet in `{out_dir}`. Run `python main.py --source <video>` or `python main.py --simulate` first.")
    st.stop()


@st.cache_data(ttl=5)
def load(db: str, day_prefix: str):
    con = connect_readonly(db)
    like = (day_prefix or "") + "%"
    cr = pd.read_sql_query("SELECT ts, visitor_id, direction, occupancy, snapshot FROM crossings WHERE ts LIKE ? ORDER BY ts", con, params=(like,))
    dw = pd.read_sql_query("SELECT visitor_id, start_ts, end_ts, duration_s FROM dwell_sessions WHERE start_ts LIKE ? ORDER BY start_ts", con, params=(like,))
    al = pd.read_sql_query("SELECT ts, kind, message FROM alerts WHERE ts LIKE ? ORDER BY ts DESC", con, params=(like,))
    con.close()
    return cr, dw, al


@st.fragment(run_every="3s")
def live_panel():
    p = out_dir / "live.json"
    if not p.exists():
        st.caption("No live feed (counter not running).")
        return
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return
    c = st.columns(5)
    c[0].metric("Inside now", d["occupancy"])
    c[1].metric("At the door", d["in_zone_now"])
    c[2].metric("IN (run)", d["in"])
    c[3].metric("OUT (run)", d["out"])
    c[4].metric("Peak inside", d["peak_occupancy"])
    st.caption(f"Last update: {d['updated']}")


st.subheader("Live")
live_panel()

cr, dw, al = load(str(db_path), "" if all_days else day.isoformat())
st.subheader("Selected period")
k = st.columns(6)
k[0].metric("Entered", int((cr.direction == "IN").sum()))
k[1].metric("Exited", int((cr.direction == "OUT").sum()))
k[2].metric("Peak occupancy", int(cr.occupancy.max()) if len(cr) else 0)
k[3].metric("Avg dwell (s)", round(dw.duration_s.mean(), 1) if len(dw) else 0)
k[4].metric("Median dwell (s)", round(dw.duration_s.median(), 1) if len(dw) else 0)
k[5].metric("Max dwell (s)", round(dw.duration_s.max(), 1) if len(dw) else 0)

if len(cr):
    left, right = st.columns(2)
    cr["ts"] = pd.to_datetime(cr["ts"])
    cr["hour"] = cr.ts.dt.hour
    hourly = cr.pivot_table(index="hour", columns="direction", values="visitor_id", aggfunc="count", fill_value=0).reindex(range(24), fill_value=0)
    for col in ("IN", "OUT"):
        if col not in hourly:
            hourly[col] = 0
    with left:
        st.markdown("**Hourly footfall**")
        st.bar_chart(hourly[["IN", "OUT"]], color=["#2e9e5b", "#e5832b"])
    with right:
        st.markdown("**Occupancy over time**")
        st.line_chart(cr.set_index("ts")["occupancy"])
else:
    st.info("No crossings in this period.")

if len(dw):
    st.markdown("**Dwell-time distribution (seconds in the door zone)**")
    bins = pd.cut(dw.duration_s, bins=[0, 2, 5, 10, 20, 30, 60, 120, 1e9],
                  labels=["<2", "2-5", "5-10", "10-20", "20-30", "30-60", "60-120", ">120"])
    st.bar_chart(bins.value_counts().sort_index())

heat = out_dir / "heatmap.jpg"
if heat.exists():
    st.markdown("**Door-zone heatmap**")
    st.image(str(heat), width="stretch")

st.markdown("**Latest counted crossings (audit snapshots)**")
snaps = cr[cr.snapshot != ""].tail(12).iloc[::-1] if len(cr) else cr
if len(snaps):
    cols = st.columns(4)
    for i, (_, r) in enumerate(snaps.iterrows()):
        f = out_dir / r.snapshot
        if f.exists():
            cols[i % 4].image(str(f), caption=f"{r.ts:%H:%M:%S} · {r.direction} · V{int(r.visitor_id):06d}")

with st.expander("Alerts"):
    st.dataframe(al, width="stretch", hide_index=True)
with st.expander("Raw data and downloads"):
    st.dataframe(cr, width="stretch", hide_index=True)
    st.dataframe(dw, width="stretch", hide_index=True)
    st.download_button("Download crossings.csv", cr.to_csv(index=False), "crossings.csv", "text/csv")
    st.download_button("Download dwell_sessions.csv", dw.to_csv(index=False), "dwell_sessions.csv", "text/csv")
