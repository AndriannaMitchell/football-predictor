"""Pick log: the model's real, pre-kickoff predictions, graded after the games.

Backtests estimate how the model *should* do. This log records how it *actually*
does live. Every time the dashboard is built (export_web.py), each upcoming game's
pick is saved. A pick can be updated until kickoff (new injury news, new results),
then it is LOCKED and never changed again. After the final score arrives it is graded.

    python picks.py            # show the live record for both leagues
    python picks.py nfl        # one league

File: data/picks_log.csv  (one row per game; safe to open in Excel).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from safety import write_csv_atomic

LOG = Path(__file__).parent / "data" / "picks_log.csv"
COLUMNS = ["league", "game_id", "season", "week", "kickoff", "home", "away", "neutral",
           "pick", "prob", "home_margin", "line", "logged_at",
           "home_pts", "away_pts", "result"]
BUCKETS = [(50, 60), (60, 70), (70, 80), (80, 101)]


def load_log() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(LOG, dtype={"game_id": str})
    return log.reindex(columns=COLUMNS)


def save_log(log: pd.DataFrame) -> None:
    write_csv_atomic(log.sort_values(["kickoff", "league", "home"]), LOG)


def record(league: str, pred, now: pd.Timestamp, days_ahead: int = 10) -> int:
    """Save/refresh picks for games that have NOT kicked off yet. Returns rows written."""
    g = pred.games
    upcoming = g[~g.completed & (g.kickoff > now) & (g.kickoff <= now + pd.Timedelta(days=days_ahead))]
    log = load_log()
    key = log.league + "|" + log.game_id.astype(str)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    new_rows = []
    for r in upcoming.itertuples():
        p = pred.predict(r.home, r.away, bool(r.neutral))
        row = dict(league=league, game_id=str(r.game_id), season=int(r.season), week=int(r.week),
                   kickoff=r.kickoff.strftime("%Y-%m-%d %H:%M"), home=r.home, away=r.away,
                   neutral=bool(r.neutral), pick=p["winner"], prob=round(p["win_prob"] * 100, 1),
                   home_margin=round(p["home_margin"], 1),
                   line=(round(float(r.vegas_spread), 1) if pd.notna(r.vegas_spread) else None),
                   logged_at=stamp, home_pts=None, away_pts=None, result="pending")
        k = f"{league}|{r.game_id}"
        hit = key == k
        if hit.any():
            # Only overwrite while the game is still in the future (it is, by the filter above).
            for c, v in row.items():
                log.loc[hit, c] = v
        else:
            new_rows.append(row)
    if new_rows:
        log = pd.concat([log, pd.DataFrame(new_rows)], ignore_index=True) if len(log) else pd.DataFrame(new_rows)
    save_log(log)
    return len(upcoming)


def grade(league: str, games: pd.DataFrame) -> int:
    """Fill in final scores for logged games that are now completed."""
    log = load_log()
    if log.empty:
        return 0
    done = games[games.completed].set_index(games[games.completed].game_id.astype(str))
    n = 0
    for i, r in log[(log.league == league) & (log.result == "pending")].iterrows():
        if r.game_id in done.index:
            f = done.loc[r.game_id]
            hp, ap = float(f.home_pts), float(f.away_pts)
            winner = r.home if hp > ap else r.away if ap > hp else None
            log.loc[i, ["home_pts", "away_pts"]] = [hp, ap]
            log.loc[i, "result"] = "tie" if winner is None else ("correct" if winner == r.pick else "wrong")
            n += 1
    save_log(log)
    return n


def summary(league: str) -> dict:
    """Live record for the dashboard / command line."""
    log = load_log()
    log = log[log.league == league]
    graded = log[log.result.isin(["correct", "wrong"])]
    out = dict(logged=int(len(log)), graded=int(len(graded)),
               correct=int((graded.result == "correct").sum()),
               ties=int((log.result == "tie").sum()), buckets=[], recent=[],
               since=(str(log.logged_at.min())[:10] if len(log) else None))
    if len(graded):
        out["pct"] = round(out["correct"] / len(graded) * 100, 1)
        out["avg_prob"] = round(float(graded.prob.mean()), 1)
    for lo, hi in BUCKETS:
        b = graded[(graded.prob >= lo) & (graded.prob < hi)]
        if len(b):
            out["buckets"].append(dict(lo=lo, hi=min(hi, 100), n=int(len(b)),
                                       pct=round((b.result == "correct").mean() * 100, 1),
                                       expected=round(float(b.prob.mean()), 1)))
    for r in log[log.result != "pending"].sort_values("kickoff").tail(12).iloc[::-1].itertuples():
        out["recent"].append(dict(date=str(r.kickoff)[:10], home=r.home, away=r.away, pick=r.pick,
                                  prob=float(r.prob), result=r.result,
                                  score=f"{int(r.away_pts)}-{int(r.home_pts)}"))
    return out


def _print(league):
    s = summary(league)
    print(f"\n{league.upper()} live record: {s['correct']}-{s['graded'] - s['correct']}"
          + (f" ({s['pct']}%, model expected {s['avg_prob']}%)" if s["graded"] else "")
          + f"   logged {s['logged']}, ties {s['ties']}")
    for b in s["buckets"]:
        print(f"  {b['lo']}-{b['hi']}% sure: {b['pct']}% right in {b['n']} games (expected {b['expected']}%)")
    for r in s["recent"]:
        mark = {"correct": "OK  ", "wrong": "MISS", "tie": "TIE "}[r["result"]]
        print(f"  {mark} {r['date']} {r['away']} @ {r['home']} {r['score']}  pick {r['pick']} {r['prob']:.0f}%")


if __name__ == "__main__":
    for lg in (sys.argv[1:] or ["nfl", "cfb"]):
        _print(lg)
