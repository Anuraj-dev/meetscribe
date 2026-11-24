"""Meet extension events and the mic-mute timeline the daemon gates mic speech with."""

import pytest

from meetscribe.meet import STALE_S, MeetEvent, MuteTimeline, parse_event


def raw(**fields: object) -> dict:
    event = {"v": 1, "type": "meet_state", "reason": "change", "ts": 1.7e12, "session": "tab-a", "code": "abc-defg-hij"}
    event.update(in_call=True, muted=False)
    event.update(fields)
    return event


def ev(muted: bool | None = True, in_call: bool = True, session: str = "tab-a") -> MeetEvent:
    return parse_event(raw(in_call=in_call, muted=muted, session=session))


def test_parse_event_accepts_the_extension_shape_and_future_fields():
    event = parse_event(raw(muted=True, reason="heartbeat", speakers=["Asha"]))
    assert event == MeetEvent(in_call=True, muted=True, code="abc-defg-hij", session="tab-a", ts=1.7e12, reason="heartbeat")
    # Out of a call, mute state means nothing.
    assert parse_event(raw(in_call=False, muted=True, code=None)).muted is None
    assert parse_event(raw(muted=None, reason="weird", ts=None)).reason == "change"


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ("nope", "must be an object"),
        (raw(type="speaker"), "unknown event type"),
        (raw(in_call="yes"), "in_call"),
        (raw(muted="no"), "muted"),
        (raw(ts="now"), "ts"),
        (raw(ts=True), "ts"),
        (raw(code=5), "code"),
    ],
)
def test_parse_event_rejects_bad_input(event, message):
    with pytest.raises(ValueError, match=message):
        parse_event(event)


def test_muted_report_covers_the_timeline_until_unmute():
    tl = MuteTimeline()
    assert tl.report(10.0, ev(muted=True), now=10.0)
    for t in (12.0, 14.0, 16.0):
        assert not tl.report(t, ev(muted=True), now=t)  # heartbeats change nothing visible
    assert tl.report(17.0, ev(muted=False), now=17.0)

    assert tl.muted_share(11.0, 16.5) == 1.0
    assert tl.muted_share(17.0, 20.0) == 0.0
    assert tl.muted_share(5.0, 9.0) == 0.0  # before the first report


def test_mic_on_and_no_reports_never_drop():
    assert MuteTimeline().muted_share(0.0, 100.0) == 0.0
    tl = MuteTimeline()
    tl.report(0.0, ev(muted=False), now=0.0)
    tl.report(2.0, ev(muted=None), now=2.0)  # could not read the button
    assert tl.muted_share(0.0, 10.0) == 0.0


def test_a_muted_report_goes_stale_when_heartbeats_stop():
    tl = MuteTimeline()
    tl.report(10.0, ev(muted=True), now=0.0)
    # Nothing more arrives: the span ends STALE_S after the last report.
    assert tl.muted_share(10.0, 10.0 + STALE_S) == 1.0
    assert tl.muted_share(10.0 + STALE_S, 30.0) == 0.0
    # A report after a long gap starts a new span instead of bridging the gap.
    tl.report(40.0, ev(muted=True), now=30.0)
    assert tl.muted_share(20.0, 39.0) == 0.0
    assert tl.muted_share(40.0, 41.0) == 1.0


def test_toggling_mid_chunk_drops_only_a_mostly_muted_chunk():
    tl = MuteTimeline()
    tl.report(0.0, ev(muted=False), now=0.0)
    tl.report(1.0, ev(muted=True), now=1.0)
    tl.report(3.0, ev(muted=False), now=3.0)
    assert tl.muted_share(0.5, 2.5) == 0.75  # muted 1.0-2.5
    assert tl.muted_share(2.5, 4.5) == 0.25  # unmuted at 3.0
    assert tl.muted_share(-1.0, 3.0) == 0.5


def test_leaving_the_call_ends_the_span_but_another_tab_leaving_does_not():
    tl = MuteTimeline()
    tl.report(0.0, ev(muted=True, session="tab-a"), now=0.0)
    assert not tl.report(2.0, ev(in_call=False, session="tab-b"), now=2.0)
    assert tl.current(now=2.0) == {"in_call": True, "muted": True, "code": "abc-defg-hij"}
    assert tl.report(4.0, ev(in_call=False, session="tab-a"), now=4.0)
    assert tl.current(now=4.0) is None
    assert tl.muted_share(0.0, 4.0) == 1.0
    assert tl.muted_share(4.0, 8.0) == 0.0
    # Leaving when nothing is tracked is a no-op.
    assert not MuteTimeline().report(1.0, ev(in_call=False), now=1.0)


def test_current_is_the_latest_fresh_in_call_state():
    tl = MuteTimeline()
    assert tl.current(now=0.0) is None
    tl.report(0.0, ev(muted=False), now=100.0)
    assert tl.current(now=101.0) == {"in_call": True, "muted": False, "code": "abc-defg-hij"}
    assert tl.current(now=100.0 + STALE_S + 0.1) is None


def test_tabs_that_disagree_keep_speech():
    tl = MuteTimeline()
    tl.report(0.0, ev(muted=False, session="tab-a"), now=0.0)  # the call being recorded
    tl.report(1.0, ev(muted=True, session="tab-b"), now=1.0)  # another call, muted
    for t in (2.0, 3.0, 4.0):
        tl.report(t, ev(muted=True, session="tab-b"), now=t)
        tl.report(t, ev(muted=False, session="tab-a"), now=t)
    assert tl.muted_share(0.0, 5.0) == 0.0
    assert tl.current(now=4.0)["muted"] is None
    # Once tab-a leaves, tab-b alone says muted.
    tl.report(5.0, ev(in_call=False, session="tab-a"), now=5.0)
    assert tl.muted_share(5.0, 7.0) == 1.0


def test_a_mute_ends_on_the_wall_clock_when_the_mic_stalls():
    tl = MuteTimeline()
    tl.report(10.0, ev(muted=True), now=100.0)
    # The mic delivers nothing for 11 s and no report arrives; audio resumes at 10.0 s.
    tl.expire(10.0, now=111.0)
    assert tl.muted_share(10.0, 12.0) == 0.0
    assert tl.current(now=111.0) is None


def test_a_mute_that_expires_ends_at_its_own_tabs_deadline():
    tl = MuteTimeline()
    tl.report(0.0, ev(muted=True, session="a"), now=100.0)
    tl.report(0.0, ev(muted=True, session="b"), now=100.0)
    # Tab b leaving later must not stretch tab a's mute past a's own last report + 6 s.
    tl.report(5.0, ev(in_call=False, muted=None, session="b"), now=105.0)
    tl.expire(6.5, now=106.5)
    assert tl.spans() == [(0.0, 6.0)]
