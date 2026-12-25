"""Walk-forward backtest: predict each week using ONLY games played before it.

    python backtest.py nfl
    python backtest.py cfb --seasons 2023 2024 2025 2026
    python backtest.py nfl --tune        # grid-search the model settings

Reports: % of winners picked correctly, average miss on the point margin,
Brier score (probability accuracy; lower is better), and for the NFL a
head-to-head against the Las Vegas closing line.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_loader import load
from models import SETTINGS, Elo, ScoreModel


def elo_diffs(games, k, hfa, revert):
    done = games[games.completed].copy()
    done["elo_diff"] = Elo(k=k, hfa=hfa, revert=revert).run(done)
    return done


def score_margins(games, test, halflife, alpha, window):
    """Refit the score model before every week of the test set."""
    out = pd.Series(index=test.index, dtype=float)
    tot = pd.Series(index=test.index, dtype=float)
    for (_, _), wk in test.groupby(["season", "week"], sort=False):
        sm = ScoreModel(halflife, alpha, window).fit(games, wk.date.min())
        for i, r in wk.iterrows():
            h = sm.points(r.home, r.away, not r.neutral)
            a = sm.points(r.away, r.home, False)
            out[i], tot[i] = h - a, h + a
    return out, tot


def player_diffs(league, test):
    """Home-minus-away lineup change for each test game, using only info before kickoff."""
    from players import PlayerLayer, for_backtest_week
    layer = PlayerLayer(league, use_user_files=False)
    if not layer.ok:
        return None
    out = pd.DataFrame(0.0, index=test.index, columns=["player_diff", "qb_diff"])
    first = layer.all_games.date.min() + pd.Timedelta(days=300)   # need ~1 season of player history
    for (season, week), wk in test.groupby(["season", "week"], sort=False):
        asof = wk.date.min()
        if asof < first:
            continue
        for_backtest_week(layer, asof, season, week)
        for i, r in wk.iterrows():
            h, a = layer.team_adjustment(r.home, week=week), layer.team_adjustment(r.away, week=week)
            out.loc[i] = [h["adj"] - a["adj"], h["adj_qb"] - a["adj_qb"]]
    return out


def metrics(margin_pred, actual, sigma):
    p = norm.cdf(margin_pred / sigma)
    won = (actual > 0).astype(float)
    mask = actual != 0
    return dict(
        games=int(len(actual)),
        pick_accuracy=float(((margin_pred > 0) == (actual > 0))[mask].mean()),
        margin_mae=float(np.abs(margin_pred - actual).mean()),
        brier=float(((p - won) ** 2)[mask].mean()),
    )


def report(league, seasons, cfg):
    games = load(league)
    done = elo_diffs(games, cfg["k"], cfg["hfa"], cfg["revert"])
    test = done[done.season.isin(seasons)]
    if league == "cfb":   # judge on games involving at least one FBS team
        test = test[(test.home_div == "fbs") | (test.away_div == "fbs")]
    sm, tot = score_margins(games, test, cfg["halflife_days"], cfg["ridge_alpha"], cfg["window_years"])
    actual = (test.home_pts - test.away_pts).values
    elo_m = test.elo_diff.values / cfg["elo_per_point"]
    blend = cfg["blend"] * elo_m + (1 - cfg["blend"]) * sm.values
    rows = {
        "Elo only": metrics(elo_m, actual, cfg["sigma"]),
        "Score model only": metrics(sm.values, actual, cfg["sigma"]),
        "BLENDED (used)": metrics(blend, actual, cfg["sigma"]),
    }
    pdiff = player_diffs(league, test)
    if pdiff is not None:
        pdiff = pdiff.player_diff
        best_w = min(np.linspace(0, 1.5, 16),
                     key=lambda w: np.abs(blend + w * pdiff.values - actual).mean())
        for w in sorted({0.5, 1.0, round(float(best_w), 1)}):
            rows[f"BLENDED + players (weight {w})"] = metrics(blend + w * pdiff.values, actual, cfg["sigma"])
        rows[f"  used weight {cfg['player_weight']}"] = metrics(blend + cfg["player_weight"] * pdiff.values,
                                                              actual, cfg["sigma"])
        nz = pdiff.abs() > 1.0
        if nz.any():
            a, b0 = actual[nz.values], blend[nz.values]
            b1 = b0 + cfg["player_weight"] * pdiff.values[nz.values]
            print(f"Games with a lineup change worth >1 pt: {int(nz.sum())}. Margin miss "
                  f"{np.abs(b0 - a).mean():.2f} -> {np.abs(b1 - a).mean():.2f} with players; "
                  f"winners {((b0 > 0) == (a > 0)).mean()*100:.1f}% -> {((b1 > 0) == (a > 0)).mean()*100:.1f}%")
    if league == "nfl" and test.vegas_spread.notna().any():
        v = test.vegas_spread.notna().values
        rows["Vegas closing line"] = metrics(test.vegas_spread.values[v], actual[v], cfg["sigma"])
    df = pd.DataFrame(rows).T
    df["pick_accuracy"] = (df.pick_accuracy * 100).round(1).astype(str) + "%"
    df["margin_mae"] = df.margin_mae.astype(float).round(2)
    df["brier"] = df.brier.astype(float).round(4)
    total_mae = np.abs(tot.values - (test.home_pts + test.away_pts).values).mean()
    resid_sd = np.std(blend - actual)
    print(f"\n{league.upper()} walk-forward backtest, seasons {seasons}")
    print(df.to_string())
    print(f"Projected total points, average miss: {total_mae:.1f}")
    print(f"Std. dev. of margin error: {resid_sd:.1f} (sigma used: {cfg['sigma']})")
    # Per-season pick accuracy for the blend
    by = pd.DataFrame({"s": test.season.values, "ok": (blend > 0) == (actual > 0), "t": actual != 0})
    print("Pick accuracy by season:",
          {int(s): f"{g.ok[g.t].mean()*100:.1f}%" for s, g in by.groupby("s")})


def tune(league, seasons):
    games = load(league)
    base = SETTINGS[league]
    best_elo = None
    for k, hfa in itertools.product([15, 20, 25, 30, 40], [30, 40, 50, 60, 70]):
        done = elo_diffs(games, k, hfa, base["revert"])
        t = done[done.season.isin(seasons)]
        if league == "cfb":
            t = t[(t.home_div == "fbs") | (t.away_div == "fbs")]
        y = (t.home_pts - t.away_pts).values
        epp = float((t.elo_diff * y).sum() / (t.elo_diff ** 2).sum())   # points per Elo
        mae = np.abs(t.elo_diff.values * epp - y).mean()
        if best_elo is None or mae < best_elo[0]:
            best_elo = (mae, k, hfa, 1 / epp, t.elo_diff.values, y, t)
    mae, k, hfa, elo_pp, ed, y, t = best_elo
    print(f"Best Elo: k={k} hfa={hfa} elo_per_point={elo_pp:.1f} margin MAE={mae:.2f}")
    best = None
    for hl, alpha in itertools.product([150, 300, 500], [1.0, 3.0, 8.0]):
        sm, _ = score_margins(games, t, hl, alpha, base["window_years"])
        for b in np.linspace(0, 1, 11):
            m = b * ed / elo_pp + (1 - b) * sm.values
            e = np.abs(m - y).mean()
            if best is None or e < best[0]:
                best = (e, hl, alpha, b, np.std(m - y))
        print(f"  halflife={hl} alpha={alpha}: best so far MAE {best[0]:.2f}")
    e, hl, alpha, b, sd = best
    print(f"\nBEST for {league}: k={k}, hfa={hfa}, elo_per_point={elo_pp:.1f}, "
          f"halflife_days={hl}, ridge_alpha={alpha}, blend={b:.1f}, sigma~{sd:.1f}  (MAE {e:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("league", choices=["nfl", "cfb"])
    ap.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    tune(a.league, a.seasons) if a.tune else report(a.league, a.seasons, SETTINGS[a.league])
