"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
<input>/<id>.in and writes {"ranked": [...]} to /output/<id>.out:
the eligible games (under 25,000 total visits) most likely to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

Method (fitted on the kit's 12 public practice snapshots, whose
breakouts and 30-day outcomes are public):
  * Per game, a Naive Bayes score over binned features of its 14-day
    history: relative log-growth vs the platform, last-7-day slope,
    how close its last-day visits are to the daily pace it needs to
    reach 100k, level, favorites share, session length, recent
    acceleration, trend consistency (R^2), spike/fade behaviour, and
    new-launch interactions. The binned log-likelihood ratios were
    fitted on the 12 practice snapshots (2,325 eligible games,
    68 breakouts) with Laplace smoothing.
  * The kind of week is read off the platform itself, in TWO
    dimensions, by _week_stats(): the median log-growth slope of the
    established games (25,000+ visits) AND the breadth of that
    growth -- the fraction of established games whose log-growth
    slope is positive. A one-dimensional median alone misreads a
    week whose median is almost flat but whose growth is narrow:
    practice snapshot p02 (a quiet week, 2 breakouts) has median
    slope -0.0031, inside the "normal" band, so the old rule listed
    6 games and scored 0.4329 in-sample (0.303 leave-one-out, a
    fail); its breadth is only 0.427, below every true normal week
    (0.487-0.567) and far above the nothing-broke-out weeks
    (0.136-0.148). So a week only counts as normal when the median
    is flat AND the breadth is wide (>= 0.46, near the middle of
    the 0.427-0.487 gap); a flat-median, narrow-breadth week is
    quiet. Viral weeks drift up, normal weeks are flat and broad,
    quiet weeks drift down or stay narrow, and weeks where nothing
    broke out drift down hardest. The week kind sets both the prior
    odds and how many games to list: viral 10, normal 6, quiet 3,
    nothing broke out 0 (empty list, which is the only passing
    answer then).
  * The score formula rewards correct picks placed high and punishes
    extra wrong picks, so short confident lists win in quiet weeks
    while viral weeks take the full 10.

Deterministic (no randomness, no network, no clock), stdlib only,
and fast: a few milliseconds per snapshot, far inside the 2 s cap.
"""

import json
import math
import os
import statistics

# Binned log-likelihood ratios fitted on the 12 public practice
# snapshots (alpha = 4.0 Laplace smoothing). Keys are "feature|bin";
# new-launch interaction keys are "feature|is_new,bin". A bin a game
# never falls in contributes 0.
_TABLE = json.loads(
    '{"need_last|9": -2.3103, "rel|3": 0.8933, "s7|0": -1.2378,'
    ' "lm7|0": -2.4082, "favr|0": -1.3106, "sess|0": -1.1253,'
    ' "lr3|0": -1.6547, "fade|0": -1.7254, "isnew|0": -0.1931,'
    ' "ldsr|2": 0.0762, "lspike|0": -0.4281, "cons|3": 0.7781,'
    ' "lastm7|1": -1.0992, "r2|1": -1.025, "accel|0": -0.3515,'
    ' "vpm|2": 0.6953, "new_last|0,0": -2.3067, "new_favr|0,0": -1.2989,'
    ' "new_sess|0,0": -0.7991, "rel|1": -3.9712, "favr|1": -0.6137,'
    ' "sess|1": -0.4634, "lr3|1": -0.3981, "ldsr|3": 0.5744,'
    ' "r2|0": -0.7798, "accel|1": -0.0688, "new_favr|0,1": -0.4559,'
    ' "rel|0": -1.4694, "ldsr|4": -2.2129, "cons|1": -1.0126,'
    ' "vpm|4": -2.4699, "need_last|5": 0.587, "s7|1": 1.8245,'
    ' "lm7|3": 1.3049, "fade|1": -0.8525, "lspike|1": -0.2328,'
    ' "r2|3": 0.6079, "new_last|0,3": 1.5781, "s7|2": -1.5834,'
    ' "favr|2": 0.1096, "fade|2": 0.541, "isnew|1": 0.3803,'
    ' "ldsr|0": 0.8217, "cons|0": -0.6199, "lastm7|4": 0.5728,'
    ' "accel|3": -1.5293, "vpm|1": 0.4709, "new_last|1,0": -2.9598,'
    ' "new_favr|1,1": -0.0012, "new_sess|1,0": -0.5799,'
    ' "need_last|0": -2.4573, "favr|3": 0.8034, "lr3|4": 0.0967,'
    ' "fade|4": 0.746, "lspike|3": 0.1007, "new_last|0,4": 1.7689,'
    ' "new_favr|0,2": 0.3873, "need_last|3": 1.3446, "rel|8": 0.2878,'
    ' "s7|5": 0.8527, "lr3|3": 2.338, "ldsr|1": 0.1441,'
    ' "lastm7|3": 1.3548, "r2|2": -0.0114, "accel|4": 0.7342,'
    ' "new_last|1,3": 1.1986, "need_last|1": 0.8489, "lm7|4": -2.9166,'
    ' "sess|3": 0.6293, "new_sess|0,2": 0.4651, "vpm|3": -0.6715,'
    ' "lm7|1": 0.1549, "lastm7|0": -2.6999, "new_last|0,1": -1.2798,'
    ' "need_last|7": -0.0412, "lm7|2": 0.665, "sess|2": 0.1627,'
    ' "r2|4": 1.7267, "new_last|0,2": 0.4051, "new_sess|0,1": 0.1494,'
    ' "rel|2": -0.5215, "need_last|6": 0.5328, "rel|4": 1.491,'
    ' "new_last|1,1": -0.3712, "new_favr|1,0": -1.2778,'
    ' "need_last|8": -0.3253, "favr|4": 0.7535, "new_favr|0,3": 0.395,'
    ' "lastm7|2": 0.8377, "rel|7": 0.4069, "s7|3": 0.5699,'
    ' "new_sess|1,2": 1.1205, "s7|4": 0.4549, "favr|5": -0.4105,'
    ' "sess|4": 0.2135, "new_favr|1,3": 1.0926, "new_sess|1,3": 1.5275,'
    ' "accel|2": -0.7222, "new_sess|0,3": -0.5804, "cons|2": -0.9898,'
    ' "new_sess|1,1": 0.2092, "lr3|2": 1.3047, "fade|3": 2.2124,'
    ' "new_last|1,2": 0.2681, "need_last|4": 2.0559, "rel|6": -0.0781,'
    ' "lspike|2": 1.7774, "new_favr|1,2": 1.0234, "rel|5": 1.5732,'
    ' "new_last|1,4": 1.0039, "need_last|2": 2.0738, "accel|5": 0.7923,'
    ' "lm7|5": -0.7635}'
)

# Prior log-odds of a breakout per kind of week, from the practice
# snapshots (eligible games per snapshot ~200; viral ~15 breakouts,
# normal ~5.5, quiet ~2.7, none ~0). The kind prior replaces the
# global prior; the binned table carries the likelihood ratios.
_KIND_LOGODDS = {
    "viral": math.log(15.0 / 185.0),
    "normal": math.log(5.5 / 194.5),
    "quiet": math.log(2.7 / 197.3),
    "none": math.log(0.001 / 0.999),
}

# How many games to list per kind of week.
_KIND_K = {"viral": 10, "normal": 6, "quiet": 3, "none": 0}

# Breadth bar for a "normal" week: the fraction of established games
# with a positive log-growth slope must reach this, on top of a flat
# median slope. Measured on the 12 practice snapshots: quiet weeks
# 0.278-0.427, normal weeks 0.487-0.567, nothing-broke-out weeks
# 0.136-0.148. Any bar inside the quiet/normal gap (0.427-0.487)
# classifies all 12 practice weeks identically; 0.46 sits nearest
# the gap midpoint (0.457), maximising the worst-case margin
# (0.027 to the nearest normal week, 0.033 to the nearest quiet one).
_BREADTH_NORMAL = 0.46

# Bin edges per feature, in the order the fitted table expects them.
# Each entry is (table name, feature key, bin edges, whether to bin
# exp(value) instead of the value itself); "isnew" has no edges
# because it is already 0/1. The three interaction features pair the
# is_new flag with a second binned value and are listed separately.
_BIN_SPECS = [
    ("need_last", "lnl", [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0], True),
    ("rel", "rel", [0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.28, 0.4], False),
    ("s7", "s7", [0.1, 0.3, 0.7, 1.0, 1.3], False),
    ("lm7", "lm7", [4.6, 5.7, 6.4, 7.1, 7.8], False),
    ("favr", "favr", [0.03, 0.05, 0.07, 0.09, 0.13], False),
    ("sess", "sess", [0.4, 0.65, 0.9, 1.25], False),
    ("lr3", "lr3", [0.0, 0.3, 0.6, 1.0], False),
    ("fade", "fade", [0.8, 1.0, 1.3, 1.7], False),
    ("isnew", "isnew", None, False),
    ("ldsr", "ldsr", [1.0, 2.0, 3.0, 4.0], False),
    ("lspike", "lspike", [0.5, 1.0, 1.5], False),
    ("cons", "cons", [0.3, 0.6, 0.85], False),
    ("lastm7", "lm", [-0.2, 0.2, 0.5, 0.9], False),
    ("r2", "r2", [0.3, 0.6, 0.8, 0.9], False),
    ("accel", "accel", [-0.05, 0.05, 0.2, 0.5, 1.0], False),
    ("vpm", "vpm", [1.0, 2.0, 3.0, 4.0], False),
]

# Interaction features: (table name, feature holding the binned value,
# bin edges). Their table keys are "name|is_new,bin".
_INTERACTION_SPECS = [
    ("new_last", "last", [100, 300, 600, 1200]),
    ("new_favr", "favr", [0.03, 0.06, 0.09]),
    ("new_sess", "sess", [0.65, 0.9, 1.25]),
]


def _bin(value, edges):
    """First index whose edge the value is below; len(edges) if none."""
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def _log_slope(daily):
    """Slope of log1p(daily visits) against day index (least squares)."""
    n = len(daily)
    if n < 2:
        return 0.0
    ys = [math.log1p(v) for v in daily]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den


def _log_fit(daily):
    """(slope, R^2) of log1p(daily visits) against day index.

    Same least-squares fit as _log_slope, extended with the
    coefficient of determination so _features needs one pass.
    """
    n = len(daily)
    ys = [math.log1p(v) for v in daily]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    slope = (
        sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den
        if den
        else 0.0
    )
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum(
        (y - (my + slope * (x - mx))) ** 2 for x, y in zip(range(n), ys)
    )
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _week_stats(games):
    """Platform read: (median slope, breadth) of the established games.

    Established games are the ones with 25,000+ visits. The median
    slope is the platform's drift; the breadth is the fraction of
    those games whose log-growth slope is positive. Both feed
    _week_kind; with no established games the week reads as flat
    and narrow (median 0.0, breadth 0.0), i.e. quiet.
    """
    slopes = [
        _log_slope([int(v) for v in g.get("daily_visits") or [0]])
        for g in games
        if int(g.get("visits") or 0) >= 25000
    ]
    if not slopes:
        return 0.0, 0.0
    median = statistics.median(slopes)
    breadth = sum(1 for s in slopes if s > 0.0) / len(slopes)
    return median, breadth


def _features(game, plat_slope):
    """Per-game features; mirrors the fitted model's definitions."""
    d = [int(v) for v in game.get("daily_visits") or [0]]
    n = len(d)
    visits = int(game.get("visits") or 0)
    favorites = int(game.get("favorites") or 0)

    # Window means: last 7 days, first 7 days, last 3, previous 3.
    m7 = sum(d[-7:]) / min(7, n)
    mfirst = sum(d[:7]) / min(7, n)
    last3 = sum(d[-3:]) / min(3, n)
    prev3 = sum(d[-6:-3]) / min(3, max(1, n - 3)) if n >= 4 else mfirst

    # Trend: full-history fit (slope + R^2) and last-7-day slope.
    slope, r2 = _log_fit(d)
    slope7 = _log_slope(d[-7:])

    # Spike/fade: peak vs median, and last-3-days vs pre-spike peak.
    med = statistics.median(d)
    spike = (max(d) / med) if med > 0 else 0.0
    peak_early = max(d[:-3]) if n > 3 else max(d)
    fade = (last3 / peak_early) if peak_early > 0 else 1.0

    # Need: daily pace still required to reach 100k in 30 days.
    need = (100000 - visits) / 30.0
    last = d[-1]

    # New-launch flag: at least 5 leading zero days.
    zeros = 0
    for v in d:
        if v == 0:
            zeros += 1
        else:
            break

    # Consistency: share of the last 7 days above the first-week mean.
    cons = (
        sum(1 for v in d[-7:] if v > mfirst) / max(1, min(7, n))
        if mfirst > 0
        else 0.0
    )

    return {
        "rel": slope - plat_slope,
        "s7": min(max(slope7, -0.2), 1.5),
        "lnl": min(
            max(
                math.log(max(need, 1.0) / last) if last > 0 else math.log(99.0),
                -1.0,
            ),
            5.0,
        ),
        "lm7": math.log(m7 + 1.0),
        "favr": (favorites / visits) if visits else 0.0,
        "sess": float(game.get("avg_session_min") or 0) / 20.0,
        "lr3": min(
            max(math.log(last3 / prev3) if prev3 > 0 else 0.0, -1.0), 2.0
        ),
        "fade": min(max(fade, 0.0), 2.0),
        "isnew": 1 if zeros >= 5 else 0,
        "ldsr": math.log(max(1, int(game.get("days_since_release") or 1))),
        "lspike": min(max(math.log(spike) if spike > 0 else 0.0, 0.0), 3.0),
        "cons": cons,
        "lm": math.log(last / m7) if m7 > 0 and last > 0 else 0.0,
        "r2": r2,
        "accel": slope7 - slope,
        "vpm": math.log(visits / m7) if m7 > 0 and visits > 0 else 0.0,
        "last": last,
    }


def _bins(f):
    """Table keys for a game's features, exactly as fitted.

    "need_last" bins exp(lnl) -- the ratio of the pace still needed
    to the last day's visits -- while the other plain features bin
    their own value; "isnew" is already 0/1. Interaction keys pair
    the is_new flag with a second binned value.
    """
    keys = []
    for name, field, edges, use_exp in _BIN_SPECS:
        if edges is None:
            keys.append("%s|%d" % (name, f[field]))
        else:
            value = math.exp(f[field]) if use_exp else f[field]
            keys.append("%s|%d" % (name, _bin(value, edges)))
    isnew = f["isnew"]
    for name, field, edges in _INTERACTION_SPECS:
        keys.append(
            "%s|%d,%d" % (name, isnew, _bin(f[field], edges))
        )
    return keys


def _week_kind(plat_slope, breadth):
    """Kind of week from the platform's median growth slope and breadth.

    ``breadth`` is the fraction of established games (25,000+ visits)
    with a positive log-growth slope. The median alone cannot tell a
    flat-but-narrow week from a flat-and-broad one: p02's median
    (-0.0031) looks normal, but only 42.7% of its established games
    grew at all, so it is quiet. A week is normal only when the
    median is flat AND growth is broad; otherwise the median bands
    apply unchanged (viral >= 0.02, quiet >= -0.018, none below).
    """
    if plat_slope >= 0.02:
        return "viral"
    if plat_slope >= -0.005 and breadth >= _BREADTH_NORMAL:
        return "normal"
    if plat_slope >= -0.018:
        return "quiet"
    return "none"


def rank_snapshot(snapshot):
    """Rank a snapshot's eligible games, likeliest breakout first."""
    games = snapshot.get("games") or []
    plat, breadth = _week_stats(games)
    kind = _week_kind(plat, breadth)
    k = _KIND_K[kind]
    if k == 0:
        return []
    scored = []
    for game in games:
        if int(game.get("visits") or 0) >= 25000:
            continue
        f = _features(game, plat)
        score = _KIND_LOGODDS[kind] + sum(
            _TABLE.get(key, 0.0) for key in _bins(f)
        )
        scored.append((score, str(game.get("id"))))
    # Highest score first; id breaks ties so the output is byte-stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[: -len(".in")]
        out_path = os.path.join(out_dir, case_id + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
