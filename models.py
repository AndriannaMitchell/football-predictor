"""The two rating models and the blended predictor.

1. Elo (margin-aware)
   Every team carries one number. After each game the winner takes points from
   the loser; bigger wins and upsets move ratings more. Ratings drift 1/3 of the
   way back toward average each off-season (rosters change).

2. Score model (offense / defense ridge regression)
   Points scored = league average + team's OFFENSE + opponent's DEFENSE + home edge.
   Solved over every game in recent seasons, with recent games weighted more
   (exponential decay). Gives a projected score for each side, so we get a total.

The predictor blends both models' point margins, turns the margin into a win
probability with a normal curve, and reports a projected final score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.linear_model import Ridge

# Tuned with backtest.py (walk-forward, no peeking at future games).
# player_weight 0.5 (NFL): chosen on 2019-23 under LIVE conditions (this week's roster
# without game-day inactives + official injury report), confirmed on 2024-26.
# 0.5 in college, where play-by-play credits are thinner.
SETTINGS = {
    # Tuned on 2019-2022 (NFL) / 2019-2023 (college); judged on later seasons.
    "nfl": dict(k=25, hfa=30, revert=1/3, elo_per_point=27.0,
                halflife_days=150, ridge_alpha=3.0, window_years=4,
                blend=0.6, sigma=13.0, player_weight=0.5),
    "cfb": dict(k=25, hfa=40, revert=1/3, elo_per_point=12.3,
                halflife_days=500, ridge_alpha=1.0, window_years=4,
                blend=0.6, sigma=16.7, player_weight=0.5,
                # Bowl/playoff games: same pick, wider uncertainty (opt-outs, transfers,
                # long layoffs). 2023-26 bowls: model expected 63%, got 59%. x1.5 improved
                # probability accuracy (Brier) on both 2023-24 and 2025-26.
                postseason_sigma_mult=1.5),
}
# Starting Elo for teams first seen in each college division.
DIV_START = {"nfl": 1500, "fbs": 1500, "fcs": 1250, "ii": 1050, "iii": 900, "other": 850}


# --------------------------------------------------------------------------- Elo
@dataclass
class Elo:
    k: float = 20
    hfa: float = 48
    revert: float = 1 / 3
    ratings: dict = field(default_factory=dict)
    division: dict = field(default_factory=dict)
    season: int | None = None

    def _start(self, team, div):
        self.division.setdefault(team, div)
        return self.ratings.setdefault(team, DIV_START.get(div, 850))

    def _new_season(self, season):
        # Regress everyone toward the starting value of their division.
        for t, r in self.ratings.items():
            base = DIV_START.get(self.division.get(t, "other"), 850)
            self.ratings[t] = r + (base - r) * self.revert
        self.season = season

    def diff(self, home, away, neutral, home_div="fbs", away_div="fbs"):
        h = self._start(home, home_div)
        a = self._start(away, away_div)
        return h - a + (0 if neutral else self.hfa)

    def update(self, row) -> float:
        """Apply one finished game; returns the PRE-game Elo difference (home view)."""
        if self.season is not None and row.season != self.season:
            self._new_season(row.season)
        self.season = row.season
        d = self.diff(row.home, row.away, row.neutral, row.home_div, row.away_div)
        p_home = 1 / (1 + 10 ** (-d / 400))
        margin = row.home_pts - row.away_pts
        actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_diff = d if margin > 0 else -d
        mov_mult = math.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2) if margin else 1.0
        change = self.k * mov_mult * (actual - p_home)
        self.ratings[row.home] += change
        self.ratings[row.away] -= change
        return d

    def run(self, games: pd.DataFrame) -> np.ndarray:
        """Process games in order; return the pre-game diff for each one."""
        out = np.empty(len(games))
        for i, row in enumerate(games.itertuples(index=False)):
            out[i] = self.update(row)
        return out


# ----------------------------------------------------------------- Score model
class ScoreModel:
    def __init__(self, halflife_days=300, alpha=2.0, window_years=4):
        self.halflife = halflife_days
        self.alpha = alpha
        self.window = window_years

    def fit(self, games: pd.DataFrame, asof: pd.Timestamp):
        g = games[games.completed & (games.date < asof) &
                  (games.date >= asof - pd.Timedelta(days=365 * self.window))]
        teams = pd.Index(sorted(set(g.home) | set(g.away)))
        self.teams = teams
        n, T = len(g), len(teams)
        hi, ai = teams.get_indexer(g.home), teams.get_indexer(g.away)
        home_flag = (~g.neutral.values).astype(float)
        rows = np.arange(2 * n)
        # Row block 1: home team scoring vs away defense. Block 2: the reverse.
        off_cols = np.concatenate([hi, ai])
        def_cols = np.concatenate([ai, hi]) + T
        X = sparse.csr_matrix(
            (np.ones(4 * n), (np.concatenate([rows, rows]), np.concatenate([off_cols, def_cols]))),
            shape=(2 * n, 2 * T))
        hcol = sparse.csr_matrix(np.concatenate([home_flag, np.zeros(n)]).reshape(-1, 1))
        X = sparse.hstack([X, hcol]).tocsr()
        y = np.concatenate([g.home_pts.values, g.away_pts.values])
        age = (asof - g.date).dt.days.values
        w = np.tile(0.5 ** (age / self.halflife), 2)
        m = Ridge(alpha=self.alpha, solver="sparse_cg", max_iter=2000).fit(X, y, sample_weight=w)
        self.intercept = m.intercept_
        self.off = pd.Series(m.coef_[:T], index=teams)
        self.dfn = pd.Series(m.coef_[T:2 * T], index=teams)   # + = allows more points (worse)
        self.home_edge = m.coef_[-1]
        return self

    def points(self, team, opp, at_home: bool, clip: bool = True) -> float:
        o = self.off.get(team, self.off.min() if len(self.off) else 0)   # unknown team = weak
        d = self.dfn.get(opp, self.dfn.max() if len(self.dfn) else 0)
        v = self.intercept + o + d + (self.home_edge if at_home else 0)
        return max(0.0, v) if clip else v


# ------------------------------------------------------------------ Predictor
class Predictor:
    def __init__(self, league: str, games: pd.DataFrame, asof: pd.Timestamp | None = None,
                 use_players: bool = True, use_meta: bool = True):
        self.league = league
        self.cfg = SETTINGS[league]
        self.games = games
        self.asof = asof or (games.loc[games.completed, "date"].max() + pd.Timedelta(days=1))
        done = games[games.completed & (games.date < self.asof)]
        self.elo = Elo(k=self.cfg["k"], hfa=self.cfg["hfa"], revert=self.cfg["revert"])
        self.elo.run(done)
        self.score = ScoreModel(self.cfg["halflife_days"], self.cfg["ridge_alpha"],
                                self.cfg["window_years"]).fit(games, self.asof)
        # Upgrades learned by train.py (validated extra statistics).
        import json
        from pathlib import Path
        mp = Path(__file__).parent / "data" / f"meta_{league}.json"
        self.meta = json.loads(mp.read_text()) if (mp.exists() and use_meta) else None
        if self.meta and self.meta["features"]:
            self.cfg = dict(self.cfg, sigma=self.meta["sigma"])
            self.elo_fast = Elo(k=self.meta["fast_k"], hfa=self.cfg["hfa"], revert=self.cfg["revert"])
            self.elo_fast.run(done)
        self.players = None
        if use_players:
            from players import PlayerLayer
            layer = PlayerLayer(league)
            self.players = layer if layer.ok else None

    def predict(self, home: str, away: str, neutral: bool = False, out=()) -> dict:
        """out = player_ids to treat as unavailable for this one prediction (what-ifs)."""
        c = self.cfg
        div = lambda t: self.elo.division.get(t, "other")
        elo_diff = self.elo.diff(home, away, neutral, div(home), div(away))
        elo_margin = elo_diff / c["elo_per_point"]
        h_pts = self.score.points(home, away, at_home=not neutral)
        a_pts = self.score.points(away, home, at_home=False)
        score_margin = h_pts - a_pts
        team_margin = c["blend"] * elo_margin + (1 - c["blend"]) * score_margin
        hp = ap = None
        player_margin = 0.0
        game0 = self.find_game(home, away)
        if self.players is not None:
            hw = game0.week if game0 is not None else self.next_week(home)
            aw = game0.week if game0 is not None else self.next_week(away)
            hp = self.players.team_adjustment(home, out, week=hw)
            ap = self.players.team_adjustment(away, out, week=aw)
            player_margin = c["player_weight"] * (hp["adj"] - ap["adj"])
        margin = team_margin + player_margin
        upgrade_margin, game = 0.0, game0
        sigma = c["sigma"]
        if game0 is not None and bool(game0.playoff):
            sigma *= c.get("postseason_sigma_mult", 1.0)
        if self.meta and self.meta["features"]:
            feats = self.live_features(home, away, neutral, game, elo_margin, score_margin,
                                       hp["adj"] - ap["adj"] if hp else 0.0,
                                       hp["adj_qb"] - ap["adj_qb"] if hp else 0.0)
            upgrade_margin = float(sum(c * feats[f] for f, c in zip(self.meta["features"], self.meta["coef"])))
            margin += upgrade_margin
        # Lineup changes move the total too (half of each side's change hits its own score).
        total = h_pts + a_pts + (c["player_weight"] * (hp["adj"] + ap["adj"]) / 2 if hp else 0)
        p_home = float(norm.cdf(margin / sigma))
        # Projected score that matches the blended margin and the model total.
        h_final, a_final = (total + margin) / 2, (total - margin) / 2
        if a_final < 0:
            h_final, a_final = h_final - a_final, 0.0
        winner, loser = (home, away) if margin >= 0 else (away, home)
        return dict(home=home, away=away, neutral=neutral,
                    winner=winner, loser=loser,
                    win_prob=max(p_home, 1 - p_home), home_win_prob=p_home,
                    margin=abs(margin), home_margin=margin,
                    home_score=h_final, away_score=a_final, total=total,
                    elo_margin=elo_margin, score_margin=score_margin,
                    team_margin=team_margin, player_margin=player_margin,
                    upgrade_margin=upgrade_margin,
                    vegas_home_spread=(float(game.vegas_spread) if game is not None
                                       and pd.notna(game.vegas_spread) else None),
                    game_date=(game.date if game is not None else None),
                    home_players=hp, away_players=ap)

    def next_week(self, team):
        """Week of this team's next scheduled game (its injury report applies)."""
        g = self.games
        n = g[~g.completed & ((g.home == team) | (g.away == team)) & (g.date >= self.asof - pd.Timedelta(days=1))]
        return int(n.sort_values("date").week.iloc[0]) if len(n) else None

    def find_game(self, home, away):
        """Next scheduled (or today's) game between these teams in the data, if any."""
        g = self.games
        m = g[~g.completed & (((g.home == home) & (g.away == away)) | ((g.home == away) & (g.away == home)))
              & (g.date >= self.asof - pd.Timedelta(days=1))]
        if m.empty:
            return None
        row = m.sort_values("date").iloc[0].copy()
        if row.home != home and pd.notna(row.vegas_spread):     # user flipped home/away
            row["vegas_spread"] = -row.vegas_spread
        return row

    def live_features(self, home, away, neutral, game, elo_margin, score_margin, player_diff, qb_diff):
        from train import calendar_features
        div = lambda t: self.elo.division.get(t, "other")
        fast = self.elo_fast.diff(home, away, neutral, div(home), div(away)) / self.cfg["elo_per_point"]
        g = self.games
        date = game.date if game is not None else self.asof
        conf = lambda t: (g[g.home == t].home_conf.dropna().tail(1).tolist()
                          + g[g.away == t].away_conf.dropna().tail(1).tolist() + [None])[0]
        row = pd.DataFrame([dict(season=int(g.season.max()), date=date, home=home, away=away,
                                 neutral=neutral, playoff=bool(game.playoff) if game is not None else False,
                                 home_conf=conf(home), away_conf=conf(away))])
        others = g[g.date < date][["season", "date", "home", "away", "neutral", "playoff", "home_conf", "away_conf"]]
        cal = calendar_features(pd.concat([others, row], ignore_index=True)).iloc[-1]
        f = dict(elo_margin=elo_margin, elo_fast_margin=fast, fast_minus_slow=fast - elo_margin,
                 score_margin=score_margin, player_diff=player_diff, qb_diff=qb_diff, eff_margin=0.0,
                 **cal.to_dict())
        f["early_x_elo"] = f["early"] * elo_margin
        f["early_x_score"] = f["early"] * score_margin
        f["div_x_elo"] = f["div"] * elo_margin
        f["playoff_x_elo"] = f["playoff"] * elo_margin
        return f

    def power_ratings(self) -> pd.DataFrame:
        """Points better than an average team on a neutral field."""
        c = self.cfg
        elo = pd.Series(self.elo.ratings)
        teams = elo.index.intersection(self.score.off.index)
        # "Average team" = average NFL team, or average FBS team in college.
        ref = [t for t in teams if self.elo.division.get(t) in ("nfl", "fbs")] or list(teams)
        e = (elo[teams] - elo[ref].mean()) / c["elo_per_point"]
        net = self.score.off[teams] - self.score.dfn[teams]
        s = net - net[ref].mean()
        off, dfn = self.score.off, self.score.dfn
        df = pd.DataFrame({
            "rating": c["blend"] * e + (1 - c["blend"]) * s,
            "elo": elo[teams].round(0),
            # Points scored / allowed against an average opponent on a neutral field.
            "off_ppg": (self.score.intercept + off[teams] + dfn[ref].mean()).round(1),
            "def_ppg_allowed": (self.score.intercept + dfn[teams] + off[ref].mean()).round(1),
            "division": [self.elo.division.get(t, "") for t in teams],
        })
        return df.sort_values("rating", ascending=False)
