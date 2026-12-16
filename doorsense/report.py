"""Self-contained daily HTML report (no external assets, inline SVG charts)."""
from __future__ import annotations

import html
import statistics
from datetime import date as _date
from pathlib import Path

from .storage import connect_readonly


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _fmt_s(sec: float) -> str:
    return f"{sec:.1f}s" if sec < 60 else f"{int(sec // 60)}m {int(sec % 60):02d}s"


def _hourly_svg(hourly: dict[int, list[int]]) -> str:
    W, H, pad_l, pad_b, pad_t = 760, 220, 34, 26, 12
    peak = max([max(v) for v in hourly.values()] + [1])
    bw = (W - pad_l) / 24
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Hourly IN and OUT counts" style="width:100%;height:auto">']
    for i in range(0, 5):
        y = pad_t + (H - pad_b - pad_t) * i / 4
        val = round(peak * (1 - i / 4))
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="var(--muted)">{val}</text>')
    for h in range(24):
        i_, o_ = hourly[h]
        x = pad_l + h * bw
        for k, (v, c) in enumerate(((i_, "var(--in)"), (o_, "var(--out)"))):
            bh = (H - pad_b - pad_t) * v / peak
            parts.append(f'<rect x="{x + 2 + k * (bw - 4) / 2:.1f}" y="{H - pad_b - bh:.1f}" width="{(bw - 4) / 2:.1f}" height="{bh:.1f}" fill="{c}" rx="2"><title>{h:02d}:00  {"IN" if k == 0 else "OUT"} {v}</title></rect>')
        if h % 3 == 0:
            parts.append(f'<text x="{x + bw / 2:.1f}" y="{H - 8}" text-anchor="middle" font-size="10" fill="var(--muted)">{h:02d}</text>')
    parts.append("</svg>")
    return "".join(parts)


def generate_report(out_dir: str | Path, day: str | None = None) -> Path:
    out_dir = Path(out_dir)
    day = day or _date.today().isoformat()
    con = connect_readonly(out_dir / "doorsense.db")
    cr = con.execute("SELECT ts, visitor_id, direction, occupancy, snapshot FROM crossings WHERE ts LIKE ? ORDER BY ts", (day + "%",)).fetchall()
    dw = [r[0] for r in con.execute("SELECT duration_s FROM dwell_sessions WHERE start_ts LIKE ?", (day + "%",)).fetchall()]
    al = con.execute("SELECT ts, kind, message FROM alerts WHERE ts LIKE ? ORDER BY ts", (day + "%",)).fetchall()
    con.close()

    hourly = {h: [0, 0] for h in range(24)}
    for ts, _, direction, _, _ in cr:
        hourly[int(ts[11:13])][0 if direction == "IN" else 1] += 1
    n_in = sum(v[0] for v in hourly.values())
    n_out = sum(v[1] for v in hourly.values())
    busiest = max(hourly, key=lambda h: sum(hourly[h])) if cr else None
    peak_occ = max([r[3] for r in cr] + [0])

    kpis = [("Entered", n_in), ("Exited", n_out), ("Peak occupancy", peak_occ),
            ("Busiest hour", f"{busiest:02d}:00" if busiest is not None else "-"),
            ("Avg dwell", _fmt_s(sum(dw) / len(dw)) if dw else "-"),
            ("Median dwell", _fmt_s(statistics.median(dw)) if dw else "-"),
            ("90th pct dwell", _fmt_s(_pct(dw, 0.9)) if dw else "-"),
            ("Max dwell", _fmt_s(max(dw)) if dw else "-")]
    kpi_html = "".join(f'<div class="kpi"><span>{html.escape(str(k))}</span><b>{html.escape(str(v))}</b></div>' for k, v in kpis)

    snaps = [r for r in cr if r[4]][-12:]
    snap_html = "".join(
        f'<figure><img loading="lazy" src="../{html.escape(r[4])}" alt="{html.escape(r[2])} V{r[1]:06d}"><figcaption>{html.escape(r[0][11:])} · {html.escape(r[2])} · V{r[1]:06d}</figcaption></figure>'
        for r in reversed(snaps))
    alert_html = "".join(f"<tr><td>{html.escape(a[0])}</td><td>{html.escape(a[1])}</td><td>{html.escape(a[2] or '')}</td></tr>" for a in al) \
        or '<tr><td colspan="3" class="muted">No alerts</td></tr>'
    heat = "../heatmap.jpg" if (out_dir / "heatmap.jpg").exists() else ""

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DoorSense report {day}</title>
<style>
:root{{--bg:#fff;--fg:#14181f;--muted:#6b7280;--card:#f4f5f7;--grid:#e5e7eb;--in:#2e9e5b;--out:#e5832b}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e8eaed;--muted:#9aa0a6;--card:#1b1f25;--grid:#2a2f37}}}}
body{{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:900px;margin:auto}} h1{{margin:0 0 4px}} h2{{margin:28px 0 10px;font-size:18px}}
.muted{{color:var(--muted)}} .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
.kpi{{background:var(--card);border-radius:10px;padding:12px 14px}} .kpi span{{display:block;color:var(--muted);font-size:12px}} .kpi b{{font-size:24px}}
table{{border-collapse:collapse;width:100%}} td,th{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}}
.snaps{{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}} figure{{margin:0}} img{{width:100%;border-radius:8px}}
figcaption{{font-size:12px;color:var(--muted)}} .legend span{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}}
</style></head><body><main>
<h1>DoorSense AI - daily report</h1><div class="muted">{day}</div>
<h2>Summary</h2><div class="kpis">{kpi_html}</div>
<h2>Hourly footfall</h2>
<div class="legend muted"><span style="background:var(--in)"></span>IN<span style="background:var(--out)"></span>OUT</div>
{_hourly_svg(hourly)}
{"<h2>Door-zone heatmap</h2><img src='" + heat + "' alt='Heatmap'>" if heat else ""}
<h2>Alerts</h2><table><tr><th>Time</th><th>Type</th><th>Details</th></tr>{alert_html}</table>
<h2>Latest counted crossings</h2>{'<div class="snaps">' + snap_html + '</div>' if snap_html else '<p class="muted">No snapshots</p>'}
</main></body></html>"""
    path = out_dir / "reports" / f"report_{day}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--date")
    a = ap.parse_args()
    print(generate_report(a.out, a.date))
