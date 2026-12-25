"""Upgrade layer: extra predictive statistics + a learned combining model.

    python train.py nfl        # build features, test walk-forward, save the model
    python train.py cfb

WHAT IT ADDS ON TOP OF ELO + SCORE MODEL + PLAYERS
  eff_margin      NFL efficiency rating: offense/defense EPA per game, schedule-
                  adjusted (EPA predicts future results better than points do)
  elo_fast        a second Elo that reacts faster to recent form
  rest_diff       days of rest, home minus away (capped 3..14)
  bye / short     coming off a bye week; playing on a short week (Thursday games)
  div_game        division (NFL) / conference (college) game: rivals play closer
  early           either team has played < 3 games this season: ratings less sure
  playoff, home_field   postseason; real home field vs neutral site
HOW UPGRADES ARE CHOSEN (so we only keep what really helps)
  1. Forward selection on VALIDATION seasons: add the candidate that most reduces
     the average miss on the point margin; stop when nothing helps by 0.01+ pts.
  2. Re-test the chosen set on later TEST seasons it never saw, re-fitting every
     week with only past games.
  3. Fit on everything and save to data/meta_<league>.json for predict.py.
Re-run this each offseason (or anytime) - with more data, more upgrades may pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

from data_loader import load
from models import SETTINGS, Elo, ScoreModel

DATA = Path(__file__).parent / "data"
FIRST_FEATURE_SEASON = 2017          # 2015-16 only warm up the ratings
FAST_K = {"nfl": 45, "cfb": 45}


# ------------------------------------------------------------------ helpers
def efficiency_games(games: pd.DataFrame) -> pd.DataFrame | None:
    """Games table where 'points' are offensive EPA (NFL only)."""
    f = DATA / "nfl_team_epa.csv"
    if not f.exists() or games.league.iloc[0] != "nfl":
        return None
    epa = pd.read_csv(f)
    g = games.copy()
    e = epa.set_index(["game_id", "team"]).off_epa
    g["home_pts"] = [e.get((gid, t), np.nan) for gid, t in zip(g.game_id, g.home)]
    g["away_pts"] = [e.get((gid, t), np.nan) for gid, t in zip(g.game_id, g.away)]
    g["completed"] = g.home_pts.notna() & g.away_pts.notna()
    return g


def rest_table(games: pd.DataFrame) -> pd.DataFrame:
    """Days since each team's previous game in the same season (scheduled or played)."""
    long = pd.concat([games[["season", "date", "home"]].rename(columns={"home": "team"}).assign(side="home"),
                      games[["season", "date", "away"]].rename(columns={"away": "team"}).assign(side="away")])
    long = long.reset_index().sort_values(["team", "date"])
    long["rest"] = long.groupby(["team", "season"]).date.diff().dt.days
    long["played_before"] = long.groupby(["team", "season"]).cumcount()
    w = long.pivot_table(index="index", columns="side", values=["rest", "played_before"])
    w.columns = [f"{b}_{a}" for a, b in w.columns]
    return w.reindex(games.index)


def calendar_features(games: pd.DataFrame) -> pd.DataFrame:
    r = rest_table(games)
    hr, ar = r.home_rest.fillna(7), r.away_rest.fillna(7)
    f = pd.DataFrame(index=games.index)
    f["rest_diff"] = hr.clip(3, 14) - ar.clip(3, 14)
    f["home_bye"] = (hr >= 13).astype(float)
    f["away_bye"] = (ar >= 13).astype(float)
    f["home_short"] = (hr <= 5).astype(float)
    f["away_short"] = (ar <= 5).astype(float)
    f["home_field"] = (~games.neutral).astype(float)
    f["early"] = ((r.home_played_before.fillna(0) < 3) | (r.away_played_before.fillna(0) < 3)).astype(float)
    f["div"] = (games.home_conf.fillna("x") == games.away_conf.fillna("y")).astype(float)
    f["playoff"] = games.playoff.astype(float)
    return f


def add_interactions(f: pd.DataFrame) -> pd.DataFrame:
    f["early_x_elo"] = f.early * f.elo_margin
    f["early_x_score"] = f.early * f.score_margin
    f["div_x_elo"] = f["div"] * f.elo_margin
    f["playoff_x_elo"] = f.playoff * f.elo_margin
    return f


# ------------------------------------------------------- walk-forward builder
def build_features(league: str, verbose=True) -> pd.DataFrame:
    cfg = SETTINGS[league]
    games = load(league)
    done = games[games.completed].copy()
    f = pd.DataFrame(index=done.index)
    # Elo (slow + fast): pregame diffs come out of a single chronological pass.
    f["elo_margin"] = Elo(k=cfg["k"], hfa=cfg["hfa"], revert=cfg["revert"]).run(done) / cfg["elo_per_point"]
    f["elo_fast_margin"] = Elo(k=FAST_K[league], hfa=cfg["hfa"], revert=cfg["revert"]).run(done) / cfg["elo_per_point"]
    f = f.join(calendar_features(games).loc[done.index])
    f["score_margin"] = np.nan
    f["eff_margin"] = 0.0
    eff = efficiency_games(games)
    test = done[done.season >= FIRST_FEATURE_SEASON]
    groups = list(test.groupby(["season", "playoff", "week"], sort=False))
    for n, (_, wk) in enumerate(groups):
        asof = wk.date.min()
        sm = ScoreModel(cfg["halflife_days"], cfg["ridge_alpha"], cfg["window_years"]).fit(games, asof)
        f.loc[wk.index, "score_margin"] = [sm.points(r.home, r.away, not r.neutral) - sm.points(r.away, r.home, False)
                                          for r in wk.itertuples()]
        if eff is not None:
            em = ScoreModel(cfg["halflife_days"], cfg["ridge_alpha"], cfg["window_years"]).fit(eff, asof)
            f.loc[wk.index, "eff_margin"] = [em.points(r.home, r.away, not r.neutral, clip=False)
                                             - em.points(r.away, r.home, False, clip=False) for r in wk.itertuples()]
        if verbose and n % 40 == 0:
            print(f"  ratings: week {n+1}/{len(groups)}")
    # Player lineup changes (only seasons with player data).
    f["player_diff"] = 0.0
    f["qb_diff"] = 0.0
    f["has_players"] = 0.0
    from backtest import player_diffs
    pd_ = player_diffs(league, test)
    if pd_ is not None:
        f.loc[pd_.index, ["player_diff", "qb_diff"]] = pd_.values
        first = pd.read_csv(DATA / "players" / f"{league}_player_games.csv.gz", usecols=["date"]).date.min()
        f.loc[pd_.index, "has_players"] = (done.loc[pd_.index, "date"] >=
                                          pd.Timestamp(first) + pd.Timedelta(days=300)).astype(float)
    f = add_interactions(f)
    out = done[["season", "week", "date", "home", "away", "home_pts", "away_pts", "home_div",
                "away_div", "vegas_spread", "playoff"]].join(f.drop(columns=["playoff"]))
    out = out[out.season >= FIRST_FEATURE_SEASON]
    out["margin"] = out.home_pts - out.away_pts
    out.to_csv(DATA / f"features_{league}.csv.gz", index=False)
    return out


# ------------------------------------------------------------- the meta model
CANDIDATES = ["eff_margin", "fast_minus_slow", "rest_diff", "home_bye", "away_bye", "home_short",
              "away_short", "early_x_elo", "early_x_score", "div_x_elo", "playoff_x_elo",
              "score_margin", "elo_margin", "player_diff", "qb_diff"]
VALIDATION = {"nfl": [2019, 2020, 2021, 2022, 2023], "cfb": [2019, 2021, 2022, 2023, 2024]}
TEST = {"nfl": [2024, 2025, 2026], "cfb": [2025, 2026]}
ALPHA = 50.0          # ridge strength: keeps learned corrections small and stable
MIN_GAIN = 0.01       # a feature must cut the average miss by 0.01 pts on validation


def prep(df, league):
    if league == "cfb":
        df = df[(df.home_div == "fbs") | (df.away_div == "fbs")]
    df = df.copy()
    df["fast_minus_slow"] = df.elo_fast_margin - df.elo_margin
    df["base"] = baseline_margin(df, league)
    df["resid"] = df.margin - df.base
    return df


def fit_resid(train, feats):
    """Learn a correction to the base margin (no intercept, so home edge stays in Elo)."""
    return Ridge(alpha=ALPHA, fit_intercept=False).fit(train[feats].values, train.resid.values)


def select_features(df, league):
    """Greedy forward selection, judged season-by-season on validation seasons only."""
    def cv(feats):
        errs = []
        for s in VALIDATION[league]:
            tr, te = df[df.season < s], df[df.season == s]
            p = te.base + (fit_resid(tr, feats).predict(te[feats].values) if feats else 0)
            errs.append(np.abs(p - te.margin).values)
        return np.concatenate(errs).mean()
    chosen, best = [], cv([])
    print(f"  validation miss with no upgrades: {best:.3f}")
    while True:
        trials = [(cv(chosen + [c]), c) for c in CANDIDATES if c not in chosen]
        if not trials:
            break
        err, c = min(trials)
        if err > best - MIN_GAIN:
            break
        chosen.append(c); best = err
        print(f"  + {c:16} -> {err:.3f}")
    if not chosen:
        print("  no candidate improved validation accuracy; keeping the base model")
    return chosen


def baseline_margin(df, league):
    c = SETTINGS[league]
    return c["blend"] * df.elo_margin + (1 - c["blend"]) * df.score_margin + c["player_weight"] * df.player_diff


def evaluate(league, df, feats, sigma):
    test = df[df.season.isin(TEST[league])].copy()
    test["meta"] = test.base
    if feats:
        for _, wk in test.groupby(["season", "playoff", "week"], sort=False):
            m = fit_resid(df[df.date < wk.date.min()], feats)
            test.loc[wk.index, "meta"] = wk.base + m.predict(wk[feats].values)
    y = test.margin.values
    rows = {}
    def score(name, pred, mask=None):
        mask = np.ones(len(y), bool) if mask is None else mask
        p, a = pred[mask], y[mask]
        win = a != 0
        prob = norm.cdf(p / sigma)
        rows[name] = dict(games=int(mask.sum()),
                          pick_accuracy=f"{((p > 0) == (a > 0))[win].mean()*100:.1f}%",
                          margin_mae=round(float(np.abs(p - a).mean()), 2),
                          brier=round(float(((prob - (a > 0)) ** 2)[win].mean()), 4))
    score("Before upgrade (Elo+score+players)", test.base.values)
    score("UPGRADED" + ("" if feats else " (= same, nothing passed)"), test.meta.values)
    if test.vegas_spread.notna().any():
        v = test.vegas_spread.notna().values
        score("Las Vegas closing line", test.vegas_spread.values, mask=v)
    print(f"\n{league.upper()} test seasons {TEST[league]} (never used for choosing features)")
    print(pd.DataFrame(rows).T.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("league", choices=["nfl", "cfb"])
    ap.add_argument("--reuse", action="store_true", help="reuse saved features (skip rebuilding)")
    a = ap.parse_args()
    path = DATA / f"features_{a.league}.csv.gz"
    if a.reuse and path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        print("Building walk-forward features (1-3 minutes)...")
        df = build_features(a.league)
    df = prep(df, a.league)
    print("Choosing upgrades on validation seasons", VALIDATION[a.league])
    feats = select_features(df[df.season < min(TEST[a.league])], a.league)
    evaluate(a.league, df, feats, SETTINGS[a.league]["sigma"])
    meta = dict(features=feats, coef=[], fast_k=FAST_K[a.league],
                trained_through=str(df.date.max().date()), sigma=SETTINGS[a.league]["sigma"])
    if feats:
        m = fit_resid(df, feats)
        resid = df.margin - (df.base + m.predict(df[feats].values))
        meta.update(coef=m.coef_.round(5).tolist(), sigma=round(float(resid.std()), 2))
        print("\nLearned corrections:")
        for f_, c in zip(feats, m.coef_):
            print(f"  {f_:16} {c:+.3f}")
    (DATA / f"meta_{a.league}.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved data/meta_{a.league}.json - predict.py uses it automatically.")


if __name__ == "__main__":
    main()
