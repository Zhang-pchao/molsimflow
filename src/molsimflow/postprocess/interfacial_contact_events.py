"""Gas-only sampled contact events and periodic exterior classification."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label

def periodic_exterior_void(occupied: np.ndarray) -> np.ndarray:
    """Return four-neighbor void components with nonzero periodic winding.

    Label within-box components, then track integer image shifts through their
    periodic boundary connections. A nonzero cycle distinguishes winding from
    finite cavities crossing a boundary, including diagonal winding cycles.
    Supplied occupied cells are never modified or filled.
    """
    mask = np.asarray(occupied)
    if mask.ndim != 2 or mask.dtype != bool or min(mask.shape) < 3:
        raise ValueError("A boolean periodic two-dimensional grid is required")
    labels, count = label(~mask,
                         structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    neighbors = [[] for _ in range(count+1)]
    for axis in (0, 1):
        high = np.take(labels, -1, axis=axis)
        low = np.take(labels, 0, axis=axis)
        shift = np.eye(2, dtype=np.int64)[axis]
        for a, b in set(zip(high.tolist(), low.tolist())):
            if a and b:
                neighbors[a].append((b, shift))
                neighbors[b].append((a, -shift))
    visited = np.zeros(count+1, bool)
    images = np.zeros((count+1, 2), np.int64)
    is_exterior = np.zeros(count+1, bool)
    for root in range(1, count+1):
        if visited[root]:
            continue
        stack, members, winding = [root], [], False
        visited[root] = True
        while stack:
            i = stack.pop()
            members.append(i)
            for j, shift in neighbors[i]:
                target = images[i]+shift
                if visited[j]:
                    winding |= bool(np.any(target != images[j]))
                else:
                    visited[j] = True
                    images[j] = target
                    stack.append(j)
        if winding:
            is_exterior[members] = True
    return is_exterior[labels]

def _clock_gaps(steps: np.ndarray, cadence: int) -> np.ndarray:
    if (steps.ndim != 1 or steps.dtype.kind not in "iu" or cadence <= 0
            or np.any(steps[1:] <= steps[:-1])):
        raise ValueError("Strictly increasing integer steps and positive cadence required")
    # Once order is verified, every interval fits in uint64, even across signed zero.
    return np.diff(steps.astype(np.uint64, copy=False)) != cadence


def _event_gaps(steps: np.ndarray, cadence: int, sample_count: int,
                segments: np.ndarray | None) -> np.ndarray:
    if not isinstance(cadence, (int, np.integer)) or steps.shape != (sample_count,):
        raise ValueError("One timestep per sample and an integer cadence required")
    gaps = _clock_gaps(steps, cadence)
    if segments is not None:
        seg = np.asarray(segments)
        if seg.shape != steps.shape:
            raise ValueError("One explicit segment identity per sample required")
        gaps |= seg[1:] != seg[:-1]
    return gaps


def complete_window_centers(timesteps: np.ndarray, cadence: int,
                            half_window: int) -> np.ndarray:
    """Require every native sample in a symmetric window, without gap joins."""
    steps = np.asarray(timesteps)
    if half_window < 0:
        raise ValueError("Nonnegative half-window required")
    breaks = _clock_gaps(steps, cadence)
    result = np.zeros(len(steps), bool)
    if len(steps) < 2*half_window+1:
        return result
    gaps = np.r_[0, np.cumsum(breaks)]
    i = np.arange(half_window, len(steps)-half_window)
    result[i] = gaps[i+half_window] == gaps[i-half_window]
    return result

def saved_contact_states(contact: np.ndarray, timesteps: np.ndarray,
                         cadence: int, *, persistence: int = 5) -> np.ndarray:
    """Classify every center using only saved gas contact before/after it.

    Before: [t-k,t); after: [t,t+k), k=persistence.
    Codes: gain 1, loss -1, stable dry 2, stable wet 3, mixed 4, invalid 0.
    Five 5-ps samples span 20 ps; unsaved recrossings remain unresolved.
    These labels are not independent events or estimates of continuous rates.
    """
    c, steps = np.asarray(contact), np.asarray(timesteps)
    if (c.ndim != 2 or c.dtype != bool or c.shape[0] != len(steps)
            or not isinstance(persistence, (int, np.integer)) or persistence < 1):
        raise ValueError("Boolean time by identity contact and positive persistence required")
    valid = complete_window_centers(steps, cadence, persistence)
    out = np.zeros(c.shape, np.int8)
    ii = np.flatnonzero(valid)
    total = np.vstack([np.zeros(c.shape[1], np.int64), np.cumsum(c, axis=0)])
    b = total[ii]-total[ii-persistence]
    a = total[ii+persistence]-total[ii]
    labels = np.full(b.shape, 4, np.int8)
    labels[(b == 0) & (a == persistence)] = 1
    labels[(b == persistence) & (a == 0)] = -1
    labels[(b == 0) & (a == 0)] = 2
    labels[(b == persistence) & (a == persistence)] = 3
    out[ii] = labels
    return out


from dataclasses import dataclass


@dataclass(frozen=True)
class SavedStateRun:
    """A uniform known state at consecutive saved samples (inclusive indices)."""
    segment: int
    state: int
    first: int
    last: int
    confirmed: int


@dataclass(frozen=True)
class SavedStateTransition:
    """Transition bracket, not a precise time or continuous residence."""
    segment: int
    before: int
    after: int
    left: int
    right: int
    confirmed: int


def persistent_state_intervals(
    states: np.ndarray, timesteps: np.ndarray, cadence: int, *,
    persistence: int = 5, segments: np.ndarray | None = None,
) -> tuple[list[SavedStateRun], list[SavedStateTransition]]:
    """Bracket changes between persistent saved binary states.

    States are 0, 1, or unknown -1. Runs require persistence consecutive
    native samples; unknown values never extend a run. Native gaps and changes
    in explicit segment identity reset history. Consecutive qualified runs of
    the same state update the last known support. Opposite qualified runs
    bracket a transition between the previous run's last sample and the new
    run's first sample; its confirmation is a separate, later sample.

    Short opposite runs and unknown intervals remain inside the bracket.
    Unobserved recrossings are not excluded. All qualified runs are returned
    so callers can retain censored endpoints and nontransition histories.
    """
    s, t = np.asarray(states), np.asarray(timesteps)
    if (s.ndim != 1 or s.dtype.kind not in "iu" or
            np.any(~np.isin(s, [-1, 0, 1])) or
            not isinstance(persistence, (int, np.integer)) or persistence < 1):
        raise ValueError("Ordered integer samples, binary/unknown states and positive counts required")
    breaks = _event_gaps(t, cadence, len(s), segments)
    runs, transitions = [], []
    if not len(s):
        return runs, transitions
    reset = np.r_[True, breaks]
    block = np.cumsum(reset) - 1
    cuts = np.r_[0, np.flatnonzero(reset[1:] | (s[1:] != s[:-1])) + 1, len(s)]
    previous = None
    for first, stop in zip(cuts[:-1], cuts[1:]):
        if s[first] < 0 or stop-first < persistence:
            continue
        run = SavedStateRun(int(block[first]), int(s[first]), int(first),
                            int(stop-1), int(first+persistence-1))
        runs.append(run)
        if previous is not None and previous.segment == run.segment and previous.state != run.state:
            transitions.append(SavedStateTransition(
                run.segment, previous.state, run.state, previous.last,
                run.first, run.confirmed))
        previous = run
    return runs, transitions


def sampled_approach_visits(
    distance: np.ndarray, timesteps: np.ndarray, cadence: int, *,
    enter: float, leave: float, departure_intervals: int,
    segments: np.ndarray | None = None,
) -> list[dict]:
    """Bracket distance-defined visits on saved frames.

    Admission starts at distance <= enter. Departure begins with a consecutive
    distance > leave run spanning departure_intervals native intervals.
    The departure run is excluded from the visit. Gaps and segment changes
    right-censor the open visit. A first-sample admission is left-censored.
    This definition counts sampled visits and has no front-facing criterion.
    """
    d, t = np.asarray(distance, float), np.asarray(timesteps)
    if (d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0)
            or not np.isfinite([enter, leave]).all() or not 0 <= enter < leave
            or not isinstance(departure_intervals, (int, np.integer))
            or departure_intervals < 1):
        raise ValueError("Finite distances, ordered cutoffs and positive departure span required")
    reset = np.r_[True, _event_gaps(t, cadence, len(d), segments)]
    boundaries = np.r_[np.flatnonzero(reset), len(d)]
    visits = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        first, far = None, 0
        for i in range(start, stop):
            if first is None:
                if d[i] <= enter:
                    first = i
                    far = 0
                continue
            far = far + 1 if d[i] > leave else 0
            if far >= departure_intervals + 1:
                visits.append(dict(first=first, stop=i-departure_intervals,
                                   confirmed=i, left_censored=first == start,
                                   right_censored=False))
                first, far = None, 0
        if first is not None:
            visits.append(dict(first=first, stop=stop, confirmed=None,
                               left_censored=first == start, right_censored=True))
    return visits


def sampled_patch_fate(
    occupancy: np.ndarray, timesteps: np.ndarray, entry: int, cadence: int, *,
    horizon_intervals: int, window_intervals: int, return_intervals: int,
    threshold: float, maximum_empty_fraction: float = 0.2,
    segments: np.ndarray | None = None,
) -> dict:
    """Competing saved-patch consolidation and return after admitted entry.

    Consolidation uses a complete window's trapezoidal mean and the fraction
    of exactly empty saved samples. Return requires a completely empty patch
    spanning return_intervals native intervals. Earliest confirmation wins,
    with return winning an exact tie. Missing clock support right-censors
    follow-up. Baseline qualification includes the entry sample and is None
    if its full preceding window is unavailable. The caller supplies and
    retains visit eligibility, opportunity denominators and overlapping events.
    """
    c, t = np.asarray(occupancy, float), np.asarray(timesteps)
    spans = (horizon_intervals, window_intervals, return_intervals)
    if (c.ndim != 1 or not np.isfinite(c).all() or np.any((c < -1e-12) | (c > 1+1e-12))
            or not isinstance(entry, (int, np.integer)) or not 0 <= entry < len(c)
            or any(not isinstance(v, (int, np.integer)) or v < 1 for v in spans)
            or not np.isfinite([threshold, maximum_empty_fraction]).all()
            or not 0 < threshold <= 1 or not 0 <= maximum_empty_fraction <= 1):
        raise ValueError("Finite occupancy in [0,1], valid entry and positive spans required")
    c = np.clip(c, 0., 1.)
    breaks = np.flatnonzero(_event_gaps(t, cadence, len(c), segments)) + 1
    before = breaks[breaks <= entry]
    after = breaks[breaks > entry]
    start = int(before[-1]) if len(before) else 0
    stop = int(after[0]) if len(after) else len(c)
    limit = min(entry + horizon_intervals, stop - 1)

    def qualifies(first: int, last: int) -> bool:
        values = c[first:last+1]
        mean = np.sum((values[:-1] + values[1:]) * 0.5) / window_intervals
        return bool(mean >= threshold and np.mean(values == 0) <= maximum_empty_fraction)

    baseline = (qualifies(entry-window_intervals, entry)
                if entry-window_intervals >= start else None)
    consolidated = next((i for i in range(entry+window_intervals, limit+1)
                         if qualifies(i-window_intervals, i)), None)
    returned = next((i for i in range(entry+return_intervals, limit+1)
                     if not c[i-return_intervals:i+1].any()), None)
    outcome = "unresolved" if limit == entry+horizon_intervals else "censored"
    confirmed, onset = limit, None
    if consolidated is not None and (returned is None or consolidated < returned):
        outcome, confirmed = "consolidated", consolidated
        onset = consolidated-window_intervals
    elif returned is not None:
        outcome, confirmed = "returned", returned
        onset = returned-return_intervals
    return dict(outcome=outcome, confirmed=confirmed, onset=onset,
                preexisting_consolidation=baseline, last_followup=limit,
                followup_intervals=limit-entry,
                final_occupancy=float(c[limit]))
