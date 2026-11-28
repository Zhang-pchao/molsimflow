import numpy as np
import pytest
from molsimflow.postprocess.interfacial_contact_events import (
    periodic_exterior_void, complete_window_centers, saved_contact_states,
)
def test_contact_ring_and_internal_hole():
    m = np.zeros((15, 15), bool);m[4:11, 4:11] = True;m[6:9, 6:9] = False
    e = periodic_exterior_void(m)
    assert e[0, 0] and not e[7, 7] and not e[m].any()
    assert np.array_equal(e, np.roll(periodic_exterior_void(np.roll(m, 7, axis=0)), -7, axis=0))
def test_periodic_crossing_finite_void_not_winding():
    m = np.ones((12, 12), bool);m[np.ix_([11, 0, 1], [11, 0, 1])] = False
    assert not periodic_exterior_void(m).any()
def test_winding_channel_and_extremes():
    m = np.ones((12, 12), bool);m[:, 3:6] = False
    assert np.array_equal(periodic_exterior_void(m), ~m)
    assert periodic_exterior_void(np.zeros((8, 8), bool)).all()
    assert not periodic_exterior_void(np.ones((8, 8), bool)).any()
def test_gain_loss_and_stable_states():
    c = np.zeros((15, 4), bool);c[7:, 0] = True;c[:7, 1] = True;c[:, 3] = True
    out = saved_contact_states(c, np.arange(15)*10, 10, persistence=3)
    assert out[7].tolist() == [1, -1, 2, 3]
    assert not out[:3].any()
    assert (out[6, :2] == 4).all()
def test_missing_time_not_joined():
    steps = np.r_[np.arange(8), np.arange(10, 18)] * 10
    c = np.zeros((16, 1), bool);c[8:] = True
    labels = saved_contact_states(c, steps, 10, persistence=3)
    assert labels[5:11].tolist() == [[0]]*6
    v = complete_window_centers(steps, 10, 2)
    assert not v[6:10].any() and v[2]
@pytest.mark.parametrize("bad", [np.zeros((3, 3), int), np.zeros((2, 3), bool), np.zeros(3, bool)])
def test_invalid_masks(bad):
    with pytest.raises(ValueError):periodic_exterior_void(bad)
def test_invalid_temporal_inputs():
    with pytest.raises(ValueError):complete_window_centers(np.array([0, 10, 10]), 10, 1)
    with pytest.raises(ValueError):saved_contact_states(np.zeros((5, 2)), np.arange(5), 1)

def test_diagonal_periodic_channel():
    m = np.ones((12, 12), bool)
    for i in range(12):
        m[i, i] = False
        m[(i+1)%12, i] = False
    assert np.array_equal(periodic_exterior_void(m), ~m)
    shifted = np.roll(np.roll(m, 4, axis=0), 7, axis=1)
    assert np.array_equal(periodic_exterior_void(shifted), ~shifted)


from molsimflow.postprocess.interfacial_contact_events import persistent_state_intervals

def test_interval_confirmation_and_long_unknown():
    states = np.array([1]*5 + [-1]*50 + [0]*5)
    runs, events = persistent_state_intervals(states, np.arange(60)*10, 10)
    assert (events[0].left, events[0].right, events[0].confirmed) == (4, 55, 59)
    assert (events[0].before, events[0].after) == (1, 0)
    assert len(runs) == 2

def test_same_state_updates_last_support_and_short_runs_stay_uncertain():
    s = np.array([1]*3 + [-1]*2 + [1]*3 + [0] + [-1]*2 + [0]*3)
    runs, e = persistent_state_intervals(s, np.arange(len(s)), 1, persistence=3)
    assert len(runs) == 3 and len(e) == 1
    assert (e[0].left, e[0].right, e[0].confirmed) == (7, 11, 13)

@pytest.mark.parametrize("gap,epoch", [(True, False), (False, True)])
def test_interval_never_crosses_native_or_explicit_boundary(gap, epoch):
    s = np.array([1]*3 + [0]*3); t = np.arange(6)*10
    if gap:t[3:] += 10
    segments = np.array([0]*3 + [int(epoch)]*3)
    _, e = persistent_state_intervals(s, t, 10, persistence=3, segments=segments)
    assert not e

def test_censored_runs_and_empty_series():
    runs, e = persistent_state_intervals(np.ones(6, int), np.arange(6), 1)
    assert len(runs) == 1 and not e
    assert persistent_state_intervals(np.array([], int), np.array([], int), 1) == ([], [])
    assert not persistent_state_intervals(np.ones(4, int), np.arange(4), 1)[0]

@pytest.mark.parametrize("s,t,k", [
    ([0,2], [0,1], 1), ([0,1], [0,0], 1), ([0,1], [0,1], 0),
    ([0.,1.], [0,1], 1),
])
def test_invalid_interval_input(s,t,k):
    with pytest.raises(ValueError):
        persistent_state_intervals(np.array(s), np.array(t), 1, persistence=k)

from molsimflow.postprocess.interfacial_contact_events import (
    sampled_approach_visits, sampled_patch_fate,
)


def test_approach_departure_confirmation_and_censoring():
    d = np.r_[9., 6., 5., 9., 9., 9., 6., 7.]
    visits = sampled_approach_visits(d, np.arange(8)*10, 10,
                                     enter=6, leave=8, departure_intervals=2)
    assert visits == [
        dict(first=1, stop=3, confirmed=5, left_censored=False, right_censored=False),
        dict(first=6, stop=8, confirmed=None, left_censored=False, right_censored=True),
    ]


def test_approach_gap_keeps_distinct_visits():
    d = np.ones(5)
    visits = sampled_approach_visits(d, np.array([0, 1, 2, 4, 5]), 1,
                                     enter=6, leave=8, departure_intervals=2)
    assert [(v["first"], v["stop"]) for v in visits] == [(0, 3), (3, 5)]
    assert all(v["right_censored"] and v["left_censored"] for v in visits)


def fate(c, entry=4, **kwargs):
    options = dict(horizon_intervals=8, window_intervals=4, return_intervals=2,
                   threshold=1/3)
    options.update(kwargs)
    return sampled_patch_fate(c, np.arange(len(c))*10, entry, 10, **options)


def test_patch_consolidation_return_and_unresolved():
    c = np.r_[np.zeros(4), np.ones(10)*0.5]
    result = fate(c)
    assert result["outcome"] == "consolidated" and result["confirmed"] == 8
    assert result["preexisting_consolidation"] is False
    c[5:] = 0
    assert fate(c)["outcome"] == "returned" and fate(c)["confirmed"] == 7
    c = np.ones(14)*0.1
    assert fate(c)["outcome"] == "unresolved"


def test_patch_gap_and_baseline_support():
    c = np.ones(8)*0.5
    result = sampled_patch_fate(c, np.array([0, 1, 2, 3, 4, 6, 7, 8]), 4, 1,
                                horizon_intervals=8, window_intervals=4,
                                return_intervals=2, threshold=1/3)
    assert result["outcome"] == "censored" and result["last_followup"] == 4
    assert result["preexisting_consolidation"] is True
    assert fate(c, entry=1)["preexisting_consolidation"] is None


def test_patch_exact_tie_returns():
    c = np.array([0., 1., 1., 0., 0., 0.])
    result = fate(c, entry=0, window_intervals=4, return_intervals=1,
                  threshold=0.4)
    assert result["outcome"] == "returned" and result["confirmed"] == 4


@pytest.mark.parametrize("c", [[np.nan]*8, [1.1]*8, [-1.]*8])
def test_patch_invalid_occupancy(c):
    with pytest.raises(ValueError):
        fate(c)


def test_patch_accepts_weighted_sum_roundoff():
    assert fate(np.ones(14)*(1+2e-16))["outcome"] == "consolidated"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_decreasing_clocks_are_rejected_by_event_consumers(dtype):
    steps = np.array([255, 0], dtype=dtype)
    with pytest.raises(ValueError):
        complete_window_centers(steps, 1, 1)
    with pytest.raises(ValueError):
        persistent_state_intervals(np.array([0, 1]), steps, 1, persistence=1)
    with pytest.raises(ValueError):
        sampled_approach_visits([1., 1.], steps, 1, enter=1, leave=2, departure_intervals=1)
    with pytest.raises(ValueError):
        sampled_patch_fate([0., 1.], steps, 0, 1, horizon_intervals=1,
                           window_intervals=1, return_intervals=1, threshold=0.5)


def test_full_signed_clock_span_is_compared_exactly():
    limits = np.iinfo(np.int64)
    steps = np.array([limits.min, limits.max], dtype=np.int64)
    span = int(limits.max) - int(limits.min)
    for cadence, expected_events in [(span, 1), (span - 1, 0), (1, 0)]:
        _, events = persistent_state_intervals([0, 1], steps, cadence, persistence=1)
        assert len(events) == expected_events


def test_patch_uses_half_weight_at_each_window_endpoint():
    options = dict(entry=0, horizon_intervals=2, window_intervals=2,
                   return_intervals=2, maximum_empty_fraction=1.)
    occupancy = [1., 0., 0.]
    assert fate(occupancy, threshold=0.25, **options)["outcome"] == "consolidated"
    assert fate(occupancy, threshold=np.nextafter(0.25, 1.), **options)["outcome"] == "unresolved"
