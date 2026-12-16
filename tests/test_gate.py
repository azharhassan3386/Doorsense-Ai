from doorsense.gate import TwoLineGate
from doorsense.geometry import Line, point_in_polygon

A = Line((0, 100), (400, 100))
B = Line((0, 200), (400, 200))


def walk(gate, xs_ys, vid=1, dt=0.1, t0=0.0):
    events = []
    for i, (x, y) in enumerate(xs_ys):
        ev = gate.update(vid, (x, y), t0 + i * dt)
        if ev:
            events.append(ev)
    return events


def path(x, y0, y1, step=10):
    n = abs(y1 - y0) // step
    s = step if y1 > y0 else -step
    return [(x, y0 + s * i) for i in range(n + 1)]


def test_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)


def test_in_then_out():
    g = TwoLineGate(A, B)
    ev = walk(g, path(200, 0, 300))
    assert [e.direction for e in ev] == ["IN"]
    ev = walk(g, path(200, 300, 0), t0=20)
    assert [e.direction for e in ev] == ["OUT"]


def test_a_to_b_can_be_flipped():
    g = TwoLineGate(A, B, a_to_b="OUT")
    assert [e.direction for e in walk(g, path(200, 0, 300))] == ["OUT"]


def test_turning_back_is_not_counted():
    g = TwoLineGate(A, B)
    assert walk(g, path(200, 0, 150) + path(200, 150, 0)) == []


def test_fast_double_crossing_in_one_frame_keeps_direction():
    g = TwoLineGate(A, B)
    assert [e.direction for e in walk(g, [(200, 50), (200, 250)])] == ["IN"]
    g = TwoLineGate(A, B)
    assert [e.direction for e in walk(g, [(200, 250), (200, 50)])] == ["OUT"]


def test_gap_timeout():
    g = TwoLineGate(A, B, max_gap_s=6.0)
    ev = walk(g, [(200, 50), (200, 150), (200, 250)], dt=10.0)   # 10 s between lines
    assert ev == []


def test_crossing_outside_line_span_ignored():
    g = TwoLineGate(A, B, margin_px=25)
    assert walk(g, path(600, 0, 300)) == []


def test_jitter_inside_deadband_ignored():
    g = TwoLineGate(A, B, deadband_px=3)
    pts = [(200, 90)] + [(200, 100 + (2 if i % 2 else -2)) for i in range(20)] + [(200, 90)]
    assert walk(g, pts) == []


def test_visitors_are_independent():
    g = TwoLineGate(A, B)
    out = []
    for i in range(31):
        t = i * 0.1
        for vid, y in ((1, i * 10), (2, 300 - i * 10)):
            ev = g.update(vid, (200, y), t)
            if ev:
                out.append((ev.visitor_id, ev.direction))
    assert sorted(out) == [(1, "IN"), (2, "OUT")]
