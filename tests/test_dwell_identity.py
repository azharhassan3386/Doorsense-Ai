import numpy as np
import pytest

from doorsense.dwell import DwellTracker
from doorsense.identity import IdStitcher


def feed(d, spans, t_end, dt=0.1):
    closed, loiter = [], []
    t = 0.0
    while t <= t_end:
        inside = {vid for vid, (a, b) in spans.items() if a <= t <= b}
        c, l = d.update(inside, t)
        closed += c
        loiter += l
        t = round(t + dt, 6)
    return closed, loiter


def test_dwell_duration_uses_last_time_inside_zone():
    d = DwellTracker(exit_grace_s=1.0, min_session_s=0.5)
    closed, _ = feed(d, {1: (1.0, 4.0)}, 8.0)
    assert len(closed) == 1
    assert closed[0].duration == pytest.approx(3.0, abs=0.11)
    assert d.stats()["max_s"] == pytest.approx(3.0, abs=0.11)


def test_brief_detection_loss_does_not_split_session():
    # visitor 1 disappears for 0.5 s (< grace) and comes back -> still one session
    d = DwellTracker(1.0, 0.5)
    all_closed = []
    for t in np.arange(0, 6, 0.1):
        inside = set() if 2.0 < t < 2.5 else ({1} if t < 4 else set())
        c, _ = d.update(inside, float(t))
        all_closed += c
    assert len(all_closed) == 1
    assert all_closed[0].duration == pytest.approx(3.9, abs=0.15)   # 0.0 -> ~3.9, gap bridged

    # a loss longer than the grace period DOES split it into two sessions
    d = DwellTracker(1.0, 0.5)
    all_closed = []
    for t in np.arange(0, 8, 0.1):
        inside = {1} if (t < 2.0 or 4.0 < t < 6.0) else set()
        c, _ = d.update(inside, float(t))
        all_closed += c
    assert len(all_closed) == 2


def test_noise_sessions_are_dropped():
    d = DwellTracker(exit_grace_s=0.5, min_session_s=0.5)
    closed, _ = feed(d, {1: (1.0, 1.2)}, 5.0)
    assert closed == [] and d.stats()["sessions"] == 0


def test_loitering_fires_once():
    d = DwellTracker(exit_grace_s=1.0, min_session_s=0.5, loiter_alert_s=5.0)
    closed, loiter = feed(d, {7: (0.0, 12.0)}, 15.0)
    assert len(loiter) == 1 and loiter[0][0] == 7
    assert len(closed) == 1


def test_flush_closes_open_sessions():
    d = DwellTracker()
    d.update({3}, 0.0)
    d.update({3}, 4.0)
    out = d.flush()
    assert len(out) == 1 and out[0].duration == 4.0


def test_stitch_adopts_midframe_loss():
    s = IdStitcher(True, max_gap_s=2.0, max_dist_px=80, frame_size=(1000, 600))
    first = s.resolve_frame([(1, (500, 300))], 0.0)[1]
    again = s.resolve_frame([(9, (510, 305))], 0.5)[9]
    assert again == first and s.stitched == 1


def test_stitch_never_merges_people_at_the_border():
    s = IdStitcher(True, max_gap_s=2.0, max_dist_px=80, frame_size=(1000, 600))
    a = s.resolve_frame([(1, (500, 10))], 0.0)[1]        # leaves at the top edge
    b = s.resolve_frame([(2, (505, 12))], 0.5)[2]        # a different person enters there
    assert a != b and s.stitched == 0


def test_stitch_respects_distance_and_time():
    s = IdStitcher(True, max_gap_s=2.0, max_dist_px=80, frame_size=(1000, 600))
    a = s.resolve_frame([(1, (500, 300))], 0.0)[1]
    far = s.resolve_frame([(2, (800, 300))], 0.5)[2]
    late = s.resolve_frame([(3, (500, 300))], 5.0)[3]
    assert len({a, far, late}) == 3


def test_stitch_can_be_disabled():
    s = IdStitcher(False, frame_size=(1000, 600))
    a = s.resolve_frame([(1, (500, 300))], 0.0)[1]
    b = s.resolve_frame([(2, (505, 300))], 0.2)[2]
    assert a != b
