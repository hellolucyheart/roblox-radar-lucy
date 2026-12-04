# roblox-radar-lucy

[![make.fun · Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hellolucyheart/roblox-radar-lucy/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hellolucyheart/roblox-radar-lucy/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one snapshot of Roblox game records and ranks the
undervisited games (under 25,000 total visits) most likely to pass
100,000 visits within the next 30 days, for the
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty on make.fun.

The program (`main.py`, Python standard library only) reads the snapshot
from `/input/<id>.in` and writes a ranked shortlist of at most 10 game
ids as `{"ranked": [...]}` to `/output/<id>.out`. It is deterministic,
uses no network, and runs in milliseconds — far inside the 2-second
per-case cap.

## How it works

1. **Score every eligible game with a Naive Bayes forecaster.**
   Each game gets binned features from its 14 days of daily visits:
   log-growth relative to the platform, last-7-day slope, how close its
   last-day visits are to the daily pace it needs to reach 100k, its
   level, favorites share, session length, recent acceleration, trend
   consistency (R² of the log-linear fit), spike/fade behaviour, and
   new-launch interactions (games released only days ago ramp from
   zero, so they are scored on their launch curve, not on a meaningless
   first-week average). The binned log-likelihood ratios were fitted on
   the kit's 12 public practice snapshots (2,325 eligible games,
   68 breakouts) with Laplace smoothing. In the code the bins live in
   one table (`_BIN_SPECS`, plus the three new-launch interactions in
   `_INTERACTION_SPECS`), `_log_fit()` returns a game's log-growth
   slope and R² in a single least-squares pass, and `_features()`
   turns a game's 14 daily counts into the binned values.
2. **Read the kind of week off the platform itself, in two
   dimensions.** `_week_stats()` returns the median log-growth slope
   of the established games (25,000+ visits) plus the breadth of that
   growth — the fraction of established games with a positive slope — tell whether the week is
   viral (drifting up), normal (flat and broad), quiet (drifting down
   or flat-but-narrow), or a week where nothing broke out (drifting
   down hardest). The breadth check matters: practice snapshot p02 is
   a quiet week whose median slope (-0.0031) looks normal, but only
   42.7% of its established games grew at all (true normal weeks:
   48.7–56.7%), so the median-only rule listed 6 games and failed it
   in leave-one-out (0.303); the two-dimensional rule lists 3 and
   scores 0.4693. The kind sets both the prior odds and how many games to
   list: viral 10, normal 6, quiet 3, nothing broke out 0 — an empty
   list is the only passing answer when nothing broke out.
3. **Short lists in quiet weeks, full lists in viral weeks.** The
   score rewards correct picks placed high and punishes extra wrong
   picks, so a confident 3-pick list beats a diluted 10-pick list when
   only 2–3 games break out, while a viral week with 11–18 breakouts
   takes the full 10.

## Local check

On the kit's 13 public examples (the brief's example plus 12 practice
snapshots), the fitted entry passes all 13 in-sample (8.42 of 12 on
practice, up from 8.38 before the breadth fix; p02 improved 0.4329 →
0.4693 and no other case changed). Leave-one-snapshot-out validation
with a consistently refit table scores 7.76 of 12, up from 7.71, with
11 of 12 practice cases passing the 0.4 bar; the p02 leave-one-out
failure is fixed by the shorter quiet list. Verified with the kit's own
checker:

```sh
python3 main.py   # reads /input/*.in, writes /output/*.out
```

For local runs, `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`
override `/input` and `/output`. Requires Python 3.13 and nothing
else — no third-party packages, no network, no randomness.

## Files

- `main.py` — the whole program, including its fitted weights
- `LICENSE` — MIT

<sub>Entered on [make.fun](https://make.fun/?ref=68wvraae&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
