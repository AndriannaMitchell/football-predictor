"""Player layer: who is on each team right now, and how much they're worth.

HOW A PLAYER GETS A VALUE (points of scoring margin per game)
  NFL     - EPA (expected points added) from nflverse box scores.
            QB gets 60% of passing EPA, the receiver 40% of receiving EPA,
            the ball carrier 100% of rushing EPA. Defenders get points for
            sacks, interceptions, forced fumbles, passes defended, TFLs and QB hits.
  College - Built from every play: yards above a baseline rate, with bonuses
            for touchdowns and penalties for interceptions, sacks and fumbles,
            converted to points (15 yards = 1 point). Same defensive scoring.
  Recent games count more (half-life 1 year). Players with few games are pulled
  toward "replacement level" (a typical backup at the position), and every value
  is expressed ABOVE replacement, so a 0 means "a backup could do this".

HOW A TEAM GETS ADJUSTED
  A team's lineup score = sum of its best players' values in each position slot
  (QB 1, RB 1, WR 3, TE 1, DL 4, LB 3, DB 4).
    baseline = lineup that actually played the team's last 10 games
               (that lineup is what the team ratings already reflect)
    current  = who is on the roster NOW, after trades/transfers you record,
               minus anyone injured or marked out
  adjustment = PLAYER_WEIGHT x (current - baseline) points.
  If a star QB gets hurt, current drops and so does the prediction. If a team
  trades for a star, current rises. Nothing changed -> adjustment ~ 0.

YOUR EDITS (both are plain CSV files you can also open in Excel)
  data/roster_moves.csv   league,player_id,player,to_team,date,note
                          to_team can be a team name, or FA / RETIRED to remove him
  data/unavailable.csv    league,player_id,player,team,reason,until
Use `python players.py --help` to edit them from the command line.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import NFL_NAMES, NFL_RELOCATIONS
from safety import clean_text, valid_date, write_csv_atomic

DATA = Path(__file__).parent / "data"
PDIR = DATA / "players"
MOVES = DATA / "roster_moves.csv"
OUTS = DATA / "unavailable.csv"
CONFIRMED = DATA / "confirmed_active.csv"   # players you say ARE playing (overrides the auto check)
AUTO_OUT_GAMES = 3     # NFL: "active" but no appearance in the team's last 3 games -> likely out
# Backtest 2024-26: applying it to QBs only raised picks 67.2% -> 67.7%; applying it to
# every position made the margin worse (it benched players returning from injury).
INJURY_OUT = ("Out", "Doubtful")
# Roster statuses that count as available. "INA" = inactive for LAST week's game only
# (often healthy or recovered); the injury report decides THIS week. RES = injured reserve.
AVAILABLE_STATUS = ("ACT", "INA")   # official report statuses counted as not playing (backtested)
AUTO_OUT_APPLY = ("QB",)   # positions where the flag is applied automatically (others: warning only)

SLOTS = {"QB": 1, "RB": 1, "WR": 3, "TE": 1, "DL": 4, "LB": 3, "DB": 4}
POS_MAP = {  # roster position -> slot group
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "DL": "DL", "DE": "DL", "DT": "DL", "NT": "DL", "EDGE": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
    "DB": "DB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "SAF": "DB",
}
HALFLIFE_DAYS = 365
SHRINK_GAMES = 4          # games of evidence needed before we trust a player's stats halfway
WINDOW_DAYS = 2 * 365     # look back two years of player stats
BASELINE_GAMES = 10       # team's last N games define the "baseline" lineup
BASELINE_SHARE = 0.3      # ...played in at least 30% of them
# Points per box-score defensive event (rough expected-points values).
DEF_POINTS = dict(sacks=1.5, ints=4.0, ff=2.5, pd=0.8, tfl=0.5, qb_hits=0.3, def_td=4.0)
NFL_ABBR_TO_NAME = {**{k: NFL_NAMES[v] for k, v in NFL_RELOCATIONS.items()}, **NFL_NAMES}


# =========================================================== building data files
def _season_from_date(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d.dt.year.where(d.dt.month >= 3, d.dt.year - 1)


def merge_write(new: pd.DataFrame, path: Path, season_of) -> pd.DataFrame:
    """Incremental build: replace only the seasons present in `new`, keep the rest.

    This lets a scheduled job download just the current season and still keep
    every earlier season (no need to re-download hundreds of MB each time).
    `season_of` maps a frame to its season numbers.
    """
    if path.exists() and len(new):
        old = pd.read_csv(path, low_memory=False, dtype={"player_id": str})
        new = new.copy()
        new["player_id"] = new.player_id.astype(str)
        keep = old[~season_of(old).isin(set(season_of(new)))]
        new = pd.concat([keep, new], ignore_index=True)
    write_csv_atomic(new, path, sanitize=False)   # machine data: keep values exactly
    return new


def build_nfl(raw_dir: Path, games_csv: Path = DATA / "nfl_games.csv"):
    """Compact the big nflverse files into data/players/nfl_*.csv.gz."""
    PDIR.mkdir(parents=True, exist_ok=True)
    dates = pd.read_csv(games_csv, usecols=["game_id", "gameday"]).set_index("game_id").gameday
    stats, rosters = [], []
    for f in sorted(raw_dir.glob("nfl_stats_week_*.csv")):
        s = pd.read_csv(f, low_memory=False)
        s = s[s.season_type.isin(["REG", "POST"])]
        def z(c, s=s):
            return s[c].fillna(0) if c in s else 0
        off = 0.6 * z("passing_epa") + 0.4 * z("receiving_epa") + z("rushing_epa")
        dfn = (DEF_POINTS["sacks"] * z("def_sacks") + DEF_POINTS["ints"] * z("def_interceptions")
               + DEF_POINTS["ff"] * z("def_fumbles_forced") + DEF_POINTS["pd"] * z("def_pass_defended")
               + DEF_POINTS["tfl"] * z("def_tackles_for_loss") + DEF_POINTS["qb_hits"] * z("def_qb_hits")
               + DEF_POINTS["def_td"] * z("def_tds"))
        stats.append(pd.DataFrame({
            "player_id": s.player_id, "player": s.player_display_name,
            "pos": s.position.map(POS_MAP).fillna(s.position_group.map(POS_MAP)),
            "team": s.team.map(NFL_ABBR_TO_NAME), "game_id": s.game_id,
            "date": s.game_id.map(dates), "value": (off + dfn).round(3)}))
    weekly = sorted(raw_dir.glob("nfl_roster_week_*.csv"))
    have = {f.stem.rsplit("_", 1)[1] for f in weekly}
    # Season-level rosters are updated daily all year; use them for a new season (offseason
    # signings, trades, draft picks) until that season's weekly rosters exist.
    season_only = [f for f in sorted(raw_dir.glob("nfl_roster_season_*.csv"))
                   if f.stem.rsplit("_", 1)[1] not in have]
    for f in weekly + season_only:
        r = pd.read_csv(f, low_memory=False, usecols=["season", "week", "team", "position", "status",
                                                       "full_name", "gsis_id"])
        if f in season_only:
            r["week"] = 0
        r = r[r.gsis_id.notna()]
        rosters.append(pd.DataFrame({
            "season": r.season, "week": r.week, "team": r.team.map(NFL_ABBR_TO_NAME),
            "player_id": r.gsis_id, "player": r.full_name, "pos": r.position.map(POS_MAP),
            "status": r.status, "available": r.status.eq("ACT")}))
    st = pd.concat(stats).dropna(subset=["team", "date"]) if stats else pd.DataFrame()
    if len(st):
        st = merge_write(st, PDIR / "nfl_player_games.csv.gz", lambda d: _season_from_date(d.date))
    if rosters:
        merge_write(pd.concat(rosters), PDIR / "nfl_rosters.csv.gz", lambda d: d.season)
    print(f"  NFL: {len(st):,} player-games, rosters built")


def build_nfl_injuries(raw_dir: Path):
    """Official NFL injury reports (nflverse) -> data/players/nfl_injuries.csv.gz."""
    files = sorted(raw_dir.glob("injuries_*.csv"))
    if not files:
        return
    d = pd.concat(pd.read_csv(f, low_memory=False) for f in files)
    d = d[d.report_status.isin(["Out", "Doubtful", "Questionable"])]
    out = pd.DataFrame({"season": d.season, "week": d.week,
                        "team": d.team.replace(NFL_RELOCATIONS).map(NFL_ABBR_TO_NAME),
                        "player_id": d.gsis_id, "player": d.full_name, "pos": d.position,
                        "status": d.report_status, "injury": d.report_primary_injury.fillna("")})
    PDIR.mkdir(parents=True, exist_ok=True)
    out = merge_write(out.dropna(subset=["player_id"]), PDIR / "nfl_injuries.csv.gz", lambda d: d.season)
    print(f"  NFL injury reports: {len(out):,} entries")


def build_cfb(raw_dir: Path, games_dir: Path = DATA / "cfb"):
    """Turn cfbfastR play-by-play player columns into per-player-game values."""
    PDIR.mkdir(parents=True, exist_ok=True)
    dates = {}
    for f in games_dir.glob("cfb_schedules_*.csv"):
        g = pd.read_csv(f, usecols=["game_id", "start_date"])
        d = pd.to_datetime(g.start_date, utc=True).dt.tz_convert("America/Chicago").dt.strftime("%Y-%m-%d")
        dates.update(dict(zip(g.game_id, d)))
    out, rosters, roles = [], [], []
    for f in sorted(raw_dir.glob("player_stats_*.csv")):
        p = pd.read_csv(f, low_memory=False)
        td = p.touchdown_player_id
        rows = []
        def add(idcol, namecol, val, role, p=p, rows=rows):
            m = p[idcol].notna()
            rows.append(pd.DataFrame({"player_id": p.loc[m, idcol].astype("int64"),
                                      "player": p.loc[m, namecol], "game_id": p.loc[m, "game_id"],
                                      "team": p.loc[m, "team"], "value": val[m], "role": role}))
        def y(c, p=p):
            return p[c].fillna(0)
        # Passer (0.6 share), receiver (0.4 share); base rates are replacement-ish yards/play.
        comp_td = p.completion_player_id.notna() & td.notna() & td.eq(p.reception_player_id)
        add("completion_player_id", "completion_player", 0.6 * (y("completion_yds") + 20 * comp_td - 5.0) / 15, "QB")
        add("incompletion_player_id", "incompletion_player", 0.6 * (-5.0) / 15 + 0 * y("completion_yds"), "QB")
        add("interception_thrown_player_id", "interception_thrown_player", 0.6 * (-45 - 5.0) / 15 + 0 * y("completion_yds"), "QB")
        add("sack_taken_player_id", "sack_taken_player", (-y("sack_taken_stat") - 7 - 5.0) / 15, "QB")
        add("reception_player_id", "reception_player", 0.4 * (y("reception_yds") + 20 * comp_td - 6.5) / 15, "WR")
        tgt_only = p.target_player_id.notna() & p.reception_player_id.isna()
        add_val = pd.Series(np.where(tgt_only, 0.4 * (-6.5) / 15, np.nan), index=p.index)
        m = tgt_only
        rows.append(pd.DataFrame({"player_id": p.loc[m, "target_player_id"].astype("int64"),
                                  "player": p.loc[m, "target_player"], "game_id": p.loc[m, "game_id"],
                                  "team": p.loc[m, "team"], "value": add_val[m], "role": "WR"}))
        rush_td = p.rush_player_id.notna() & td.eq(p.rush_player_id)
        add("rush_player_id", "rush_player", (y("rush_yds") + 20 * rush_td - 4.0) / 15, "RB")
        add("fumble_player_id", "fumble_player", -40 / 15 + 0 * y("rush_yds"), "X")
        # Defense: the file's `team` column is not reliable for defensive credits (sometimes
        # the defender's team, sometimes the offense). A defender's real team is the one that
        # appears in EVERY play he is credited on, as either `team` or `opponent`.
        drows = []
        for idc, nc, pts, role in [("sack_player_id", "sack_player", DEF_POINTS["sacks"], "DL"),
                                   ("interception_player_id", "interception_player", DEF_POINTS["ints"], "DB"),
                                   ("pass_breakup_player_id", "pass_breakup_player", DEF_POINTS["pd"], "DB"),
                                   ("fumble_forced_player_id", "fumble_forced_player", DEF_POINTS["ff"], "LB")]:
            m = p[idc].notna()
            drows.append(pd.DataFrame({"player_id": p.loc[m, idc].astype("int64"), "player": p.loc[m, nc],
                                       "game_id": p.loc[m, "game_id"], "t1": p.loc[m, "team"],
                                       "t2": p.loc[m, "opponent"], "value": pts, "role": role}))
        d = pd.concat(drows)
        both = pd.concat([d[["player_id", "t1"]].rename(columns={"t1": "t"}),
                          d[["player_id", "t2"]].rename(columns={"t2": "t"})])
        home_team = both.groupby("player_id").t.agg(lambda x: x.value_counts().index[0])
        d["team"] = d.player_id.map(home_team)
        # If a player switched teams mid-file, fall back per game to whichever side matches.
        bad = (d.team != d.t1) & (d.team != d.t2)
        d.loc[bad, "team"] = d.loc[bad, "t1"]
        rows.append(d.drop(columns=["t1", "t2"]))
        a = pd.concat(rows)
        g = a.groupby(["player_id", "game_id"], as_index=False).agg(
            player=("player", "first"), team=("team", "first"), value=("value", "sum"))
        roles.append(a[a.role != "X"][["player_id", "role"]])
        out.append(g)
    allg = pd.concat(out)
    for f in sorted(raw_dir.glob("cfb_rosters_*.csv")):
        r = pd.read_csv(f, low_memory=False)
        rosters.append(pd.DataFrame({
            "season": r.season, "week": 0, "team": r.team, "player_id": r.athlete_id,
            "player": (r.first_name.fillna("") + " " + r.last_name.fillna("")).str.strip(),
            "pos": r.position.map(POS_MAP), "available": True}))
    ro = pd.concat(rosters)
    pos = ro.dropna(subset=["pos"]).drop_duplicates("player_id", keep="last").set_index("player_id").pos
    # Players missing from roster files: use the role they play most often.
    role = pd.concat(roles).groupby("player_id").role.agg(lambda r: r.value_counts().index[0])
    allg["pos"] = allg.player_id.map(pos).fillna(allg.player_id.map(role))
    allg["date"] = allg.game_id.map(dates)
    allg = allg.dropna(subset=["date"])
    allg = merge_write(allg[["player_id", "player", "pos", "team", "game_id", "date", "value"]].round(3),
                       PDIR / "cfb_player_games.csv.gz", lambda d: _season_from_date(d.date))
    ro = merge_write(ro, PDIR / "cfb_rosters.csv.gz", lambda d: d.season)
    print(f"  College: {len(allg):,} player-games, {len(ro):,} roster rows")


# ================================================================ user edit files
def _read(path, cols):
    if path.exists():
        return pd.read_csv(path, dtype=str).fillna("")
    return pd.DataFrame(columns=cols)


def load_moves(league):
    m = _read(MOVES, ["league", "player_id", "player", "to_team", "date", "note"])
    return m[m.league == league]


def load_outs(league, asof=None):
    o = _read(OUTS, ["league", "player_id", "player", "team", "reason", "until"])
    o = o[o.league == league]
    if asof is not None and len(o):
        until = pd.to_datetime(o.until, errors="coerce")
        o = o[until.isna() | (until >= asof)]
    return o


# ===================================================================== the model
class PlayerLayer:
    def __init__(self, league: str, asof: pd.Timestamp | None = None, use_user_files: bool = True):
        self.league = league
        self.ok = (PDIR / f"{league}_player_games.csv.gz").exists()
        if not self.ok:
            return
        pg = pd.read_csv(PDIR / f"{league}_player_games.csv.gz", low_memory=False)
        pg["date"] = pd.to_datetime(pg.date)
        pg["player_id"] = pg.player_id.astype(str)
        ro = pd.read_csv(PDIR / f"{league}_rosters.csv.gz", low_memory=False)
        ro["player_id"] = ro.player_id.astype(str)
        self.asof = asof or (pg.date.max() + pd.Timedelta(days=1))
        self.all_games, self.all_rosters = pg, ro
        self.use_user_files = use_user_files
        inj = PDIR / f"{league}_injuries.csv.gz"
        self.injuries = pd.read_csv(inj, dtype={"player_id": str}) if inj.exists() else None
        self._compute_values()
        self._current_rosters()

    # ---- player values as of `asof`
    def _compute_values(self):
        pg = self.all_games
        g = pg[(pg.date < self.asof) & (pg.date >= self.asof - pd.Timedelta(days=WINDOW_DAYS))].copy()
        g["w"] = 0.5 ** ((self.asof - g.date).dt.days / HALFLIFE_DAYS)
        g["wv"] = g.w * g.value
        agg = g.groupby("player_id").agg(player=("player", "last"), pos=("pos", "last"),
                                         last_team=("team", "last"), w=("w", "sum"), wv=("wv", "sum"),
                                         games=("game_id", "nunique"))
        agg = agg[agg.pos.isin(SLOTS)]
        agg["per_game"] = agg.wv / agg.w
        # Replacement level = 20th percentile among players with real playing time at that spot.
        regular = agg[agg.w >= SHRINK_GAMES]
        self.repl = regular.groupby("pos").per_game.quantile(0.2).reindex(list(SLOTS)).fillna(0)
        r = agg.pos.map(self.repl)
        shrunk = (agg.wv + SHRINK_GAMES * r) / (agg.w + SHRINK_GAMES)
        agg["value"] = (shrunk - r).round(2)          # points per game above replacement
        self.values = agg
        self.recent = g                                # player-games in the window

    # ---- who is on each team now
    def _current_rosters(self):
        ro = self.all_rosters
        season = ro.season.max()
        if self.league == "nfl":
            # latest roster week that is before asof (approx: weeks are 7 days apart from season start)
            ro = ro[ro.season <= self._season_of(self.asof)]
            last = ro[ro.season == ro.season.max()]
            if self._asof_week is not None and last.season.iloc[0] == self._season_of(self.asof):
                wk = last[last.week <= self._asof_week]
                last = wk if len(wk) else last
            last = last[last.week == last.week.max()].copy()
            if "status" in last:
                last["available"] = last.status.isin(AVAILABLE_STATUS)
            cur = last[["player_id", "player", "team", "pos", "available"]].copy()
        else:
            s = min(season, self._season_of(self.asof))
            cur = ro[ro.season == s][["player_id", "player", "team", "pos", "available"]].copy()
            # During the season (3+ games played) count roster players who have been playing
            # for that team recently; before the season, the whole roster (catches transfers).
            this_season = self.recent[self.recent.date >= pd.Timestamp(year=self._season_of(self.asof), month=7, day=1)]
            team_games = this_season.groupby("team").game_id.nunique()
            recent_ids = set()
            for t, grp in this_season.groupby("team"):
                last = grp.sort_values("date").game_id.drop_duplicates().tail(BASELINE_GAMES)
                recent_ids |= {(t, p) for p in grp[grp.game_id.isin(last)].player_id}
            # A player's team this season is the team he has actually been playing for
            # (roster files lag behind transfers and miss some walk-ons).
            last_team = this_season.sort_values("date").groupby("player_id").team.last()
            known = cur.player_id.isin(last_team.index)
            cur.loc[known, "team"] = cur.loc[known, "player_id"].map(last_team)
            missing = last_team[~last_team.index.isin(cur.player_id)]
            if len(missing):
                info = self.values.reindex(missing.index)
                cur = pd.concat([cur, pd.DataFrame({
                    "player_id": missing.index, "player": info.player.values, "team": missing.values,
                    "pos": info.pos.values, "available": True})])
            mid = cur.team.map(team_games).fillna(0) >= 3
            played = pd.Series([(t, p) in recent_ids for t, p in zip(cur.team, cur.player_id)], index=cur.index)
            cur["available"] = cur.available & (~mid | played)
        cur = cur.drop_duplicates("player_id", keep="last").set_index("player_id")
        self.moves_applied, self.outs_applied = [], []
        self.auto_out = cur.head(0)
        self.confirmed = set()
        if self.use_user_files and CONFIRMED.exists():
            ok = _read(CONFIRMED, ["league", "player_id", "player"])
            self.confirmed = set(ok[ok.league == self.league].player_id)
        if self.league == "nfl" and AUTO_OUT_GAMES:
            # Roster status can say "active" for a player who is really hurt (e.g. traveling
            # with the team). If he hasn't appeared in ANY game since his team's 3rd-most-recent
            # game, treat him as out. Recently traded players pass (they played for the old team).
            rg = self.recent
            dates = rg.groupby("team").date.unique()
            cutoff = dates.map(lambda d: sorted(d)[-AUTO_OUT_GAMES] if len(d) >= AUTO_OUT_GAMES else pd.NaT)
            last_play = rg.groupby("player_id").date.max()
            lp = pd.Series(cur.index.map(last_play), index=cur.index)
            cut = cur.team.map(cutoff)
            flag = cur.available & lp.notna() & cut.notna() & (lp < cut)
            if self.confirmed:
                flag &= ~cur.index.isin(self.confirmed)
            self.auto_out = cur[flag]
            apply = flag & cur.pos.isin(AUTO_OUT_APPLY) if AUTO_OUT_APPLY else flag & False
            cur.loc[apply, "available"] = False
        if self.use_user_files:
            today = pd.Timestamp(dt.date.today())
            for m in load_moves(self.league).itertuples():
                if m.date and pd.to_datetime(m.date) > today:   # future-dated move: not yet
                    continue
                pid = m.player_id
                if m.to_team.upper() in ("FA", "RETIRED", "NONE", ""):
                    cur = cur.drop(index=pid, errors="ignore")
                else:
                    pos = self.values.pos.get(pid, cur.pos.get(pid) if pid in cur.index else None)
                    cur.loc[pid] = dict(player=m.player, team=m.to_team, pos=pos, available=True)
                self.moves_applied.append(m)
            for o in load_outs(self.league, today).itertuples():
                if o.player_id in cur.index:
                    cur.loc[o.player_id, "available"] = False
                    self.outs_applied.append(o)
        self.roster = cur

    _asof_week = None

    @staticmethod
    def _season_of(d):
        return d.year if d.month >= 3 else d.year - 1

    # ---- lineup math
    def _lineup_score(self, ids):
        v = self.values.reindex([i for i in ids if i in self.values.index]).dropna(subset=["pos"])
        picked, by_pos = [], {}
        for pos, n in SLOTS.items():
            top = v[v.pos == pos].sort_values("value", ascending=False).head(n)
            picked.append(top)
            by_pos[pos] = float(top.value.sum())
        return sum(by_pos.values()), pd.concat(picked) if picked else v.head(0), by_pos

    def baseline_ids(self, team):
        g = self.recent[self.recent.team == team]
        last_games = g.sort_values("date").game_id.drop_duplicates().tail(BASELINE_GAMES)
        g = g[g.game_id.isin(last_games)]
        if g.empty:
            return []
        share = g.groupby("player_id").game_id.nunique() / len(last_games)
        # College box scores only show defenders when they make a splash play, so any
        # appearance counts there; NFL box scores are complete, so require a real role.
        need = BASELINE_SHARE if self.league == "nfl" else 0.0
        return list(share[share >= need].index)

    def injury_report(self, team, week, season=None) -> pd.DataFrame:
        """Official report for this team's game in `week` (empty if not published yet)."""
        if self.injuries is None or week is None:
            return pd.DataFrame(columns=["player_id", "player", "pos", "status", "injury"])
        season = season or self._season_of(self.asof)
        i = self.injuries
        return i[(i.season == season) & (i.week == week) & (i.team == team)]

    def injured_out(self, team, week, season=None):
        rep = self.injury_report(team, week, season)
        ids = set(rep[rep.status.isin(INJURY_OUT)].player_id)
        return ids - self.confirmed

    def current_ids(self, team, extra_out=(), week=None):
        r = self.roster
        ids = r[(r.team == team) & r.available].index
        skip = set(extra_out) | self.injured_out(team, week)
        return [i for i in ids if i not in skip]

    def team_adjustment(self, team, extra_out=(), week=None) -> dict:
        if not self.ok:
            return dict(adj=0.0, adj_qb=0.0, baseline=0.0, current=0.0, lineup=None, missing=[], added=[])
        b_ids = self.baseline_ids(team)
        c_ids = self.current_ids(team, extra_out, week)
        b, b_lineup, b_pos = self._lineup_score(b_ids)
        c, c_lineup, c_pos = self._lineup_score(c_ids)
        if not b_ids:                       # no history (new team): no adjustment
            b, b_pos = c, c_pos
        adj_qb = c_pos["QB"] - b_pos["QB"]
        missing = b_lineup[~b_lineup.index.isin(c_lineup.index)]
        added = c_lineup[~c_lineup.index.isin(b_lineup.index)]
        return dict(adj=c - b, adj_qb=adj_qb, baseline=b, current=c, lineup=c_lineup,
                    injuries=self.injury_report(team, week),
                    missing=missing.sort_values("value", ascending=False),
                    added=added.sort_values("value", ascending=False))

    # ---- lookups for the CLI
    def find(self, name: str, team: str | None = None) -> pd.DataFrame:
        q = name.strip().lower()
        pool = self.values[["player", "pos", "last_team", "value", "games"]].copy()
        r = self.roster
        pool["roster_team"] = r.team.reindex(pool.index)
        extra = r[~r.index.isin(pool.index)][["player", "pos", "team"]].rename(columns={"team": "roster_team"})
        pool = pd.concat([pool, extra.assign(value=0.0, games=0)])
        hits = pool[pool.player.fillna("").str.lower() == q]
        if hits.empty:
            hits = pool[pool.player.fillna("").str.lower().str.contains(q, regex=False)]
        if team:
            t = team.lower()
            hits = hits[hits.roster_team.fillna("").str.lower().str.contains(t) |
                        hits.last_team.fillna("").str.lower().str.contains(t)]
        return hits.sort_values("value", ascending=False)


def for_backtest_week(layer: PlayerLayer, asof, season, week):
    """Re-point a loaded layer to a past date (used by backtest.py)."""
    layer.asof = asof
    layer._asof_week = week if layer.league == "nfl" else None
    layer._compute_values()
    layer._current_rosters()
    return layer


# ====================================================================== CLI
def _cli():
    import argparse
    from data_loader import load
    from predict import resolve
    ap = argparse.ArgumentParser(
        description="Look up players and record roster changes / injuries.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""examples:
  python players.py nfl team Chiefs                     # current lineup + values
  python players.py nfl find "Aaron Rodgers"
  python players.py nfl move "Aaron Rodgers" Jets       # trade / signing
  python players.py cfb move "Arch Manning" "Ohio State" --note "transfer portal"
  python players.py nfl move "Aaron Rodgers" RETIRED
  python players.py nfl out "Patrick Mahomes" --reason "ankle" --until 2027-01-05
  python players.py nfl back "Patrick Mahomes"          # cancel an out
  python players.py nfl flagged                         # players auto-flagged as likely out
  python players.py nfl in "Patrick Mahomes"            # he IS playing (overrides the auto flag)
  python players.py nfl moves                           # list your recorded changes
  python players.py nfl undo "Aaron Rodgers"            # delete his recorded move
  python players.py nfl top --pos QB --n 20             # best players by value""")
    ap.add_argument("league", choices=["nfl", "cfb"])
    ap.add_argument("action", choices=["team", "find", "move", "out", "back", "in", "moves", "undo", "top", "flagged"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--note", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--until", default="")
    ap.add_argument("--date", default="", help="date the move takes effect (default today)")
    ap.add_argument("--team", default=None, help="narrow a player search to a team")
    ap.add_argument("--pos", default=None)
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    L = PlayerLayer(a.league)
    if not L.ok:
        raise SystemExit("No player data yet - run `python fetch_data.py` first.")
    teams = sorted(set(load(a.league).home) | set(L.roster.team.dropna()))
    pd.set_option("display.width", 140)

    def pick_player(name):
        hits = L.find(name, a.team)
        if hits.empty:
            raise SystemExit(f"No player matching '{name}'.")
        if len(hits) > 1:
            exact = hits[hits.player.str.lower() == name.lower()]
            if len(exact) == 1:
                hits = exact
            else:
                print(hits.head(10)[["player", "pos", "roster_team", "last_team", "value"]].to_string())
                raise SystemExit("More than one match - add --team to narrow it down.")
        return hits.index[0], hits.iloc[0]

    if a.action == "team":
        team = resolve(" ".join(a.args), teams)
        adj = L.team_adjustment(team)
        print(f"\n{team} - current lineup (points/game above a replacement player)")
        print(adj["lineup"][["player", "pos", "value", "games"]].to_string())
        print(f"\nLineup score now {adj['current']:.1f} vs {adj['baseline']:.1f} over its last "
              f"{BASELINE_GAMES} games  ->  change {adj['adj']:+.1f}")
        if len(adj["missing"]):
            print("Missing from recent lineup:", ", ".join(f"{r.player} ({r.value:+.1f})" for r in adj["missing"].itertuples()))
        if len(adj["added"]):
            print("New in lineup:", ", ".join(f"{r.player} ({r.value:+.1f})" for r in adj["added"].itertuples()))
        auto = L.auto_out[L.auto_out.team == team]
        auto = auto[auto.index.isin(L.values.index)]
        if len(auto):
            print("Listed active but no recent games (QBs auto-set OUT; others: check the news):",
                  ", ".join(f"{r.player} ({L.values.value.get(i, 0):+.1f})" for i, r in auto.iterrows()))
        outs = L.roster[(L.roster.team == team) & ~L.roster.available]
        known_outs = outs[outs.index.isin(L.values.index)]
        if len(known_outs):
            print("Not available:", ", ".join(known_outs.player.head(12)))
    elif a.action == "find":
        print(L.find(" ".join(a.args), a.team).head(15)[["player", "pos", "roster_team", "last_team", "value", "games"]].to_string())
    elif a.action == "top":
        v = L.values if not a.pos else L.values[L.values.pos == a.pos.upper()]
        v = v.assign(roster_team=L.roster.team.reindex(v.index))
        print(v.sort_values("value", ascending=False).head(a.n)[["player", "pos", "roster_team", "value", "games"]].to_string())
    elif a.action == "move":
        *name, dest = a.args
        pid, row = pick_player(" ".join(name))
        dest = dest if dest.upper() in ("FA", "RETIRED") else resolve(dest, teams)
        m = _read(MOVES, ["league", "player_id", "player", "to_team", "date", "note"])
        m = m[~((m.league == a.league) & (m.player_id == pid))]
        new = dict(league=a.league, player_id=pid, player=row.player, to_team=dest,
                   date=valid_date(a.date) or dt.date.today().isoformat(), note=clean_text(a.note))
        write_csv_atomic(pd.concat([m, pd.DataFrame([new])]), MOVES)
        print(f"Recorded: {row.player} -> {dest}. Predictions now use this.")
    elif a.action == "out":
        pid, row = pick_player(" ".join(a.args))
        o = _read(OUTS, ["league", "player_id", "player", "team", "reason", "until"])
        o = o[~((o.league == a.league) & (o.player_id == pid))]
        new = dict(league=a.league, player_id=pid, player=row.player,
                   team=row.roster_team if isinstance(row.roster_team, str) else row.last_team,
                   reason=clean_text(a.reason), until=valid_date(a.until))
        write_csv_atomic(pd.concat([o, pd.DataFrame([new])]), OUTS)
        print(f"Marked OUT: {row.player}" + (f" until {a.until}" if a.until else " (until you run `back`)"))
    elif a.action == "flagged":
        a_ = L.auto_out[L.auto_out.index.isin(L.values.index)].copy()
        a_["value"] = L.values.value.reindex(a_.index)
        a_ = a_.sort_values("value", ascending=False)
        print(a_[["player", "team", "pos", "value"]].head(a.n).to_string() if len(a_) else "None flagged.")
        print("If any of these is actually playing: python players.py", a.league, 'in "Name"')
    elif a.action == "in":
        pid, row = pick_player(" ".join(a.args))
        c = _read(CONFIRMED, ["league", "player_id", "player"])
        c = c[~((c.league == a.league) & (c.player_id == pid))]
        write_csv_atomic(pd.concat([c, pd.DataFrame([dict(league=a.league, player_id=pid, player=row.player)])]), CONFIRMED)
        # also cancel any manual "out"
        o = _read(OUTS, ["league", "player_id", "player", "team", "reason", "until"])
        write_csv_atomic(o[~((o.league == a.league) & (o.player_id == pid))], OUTS)
        print(f"Confirmed {row.player} is playing.")
    elif a.action in ("back", "undo"):
        path = OUTS if a.action == "back" else MOVES
        f = _read(path, [])
        name = " ".join(a.args).lower()
        keep = ~((f.league == a.league) & f.player.str.lower().str.contains(name, regex=False))
        write_csv_atomic(f[keep], path)
        print(f"Removed {int((~keep).sum())} entr{'y' if (~keep).sum() == 1 else 'ies'}.")
    elif a.action == "moves":
        print("Roster moves:\n" + load_moves(a.league).to_string(index=False))
        print("\nUnavailable:\n" + load_outs(a.league).to_string(index=False))


if __name__ == "__main__":
    _cli()
