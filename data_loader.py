"""Load NFL and college games into one common table.

Every row is one game with these columns:
  league, season, week, date, home, away, home_pts, away_pts,
  neutral, playoff, completed, home_div, away_div, home_conf, away_conf, vegas_spread
`vegas_spread` (NFL only) is the closing line from the home team's view
(+3 means the home team was favored by 3).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
FIRST_SEASON = 2015          # 10 full seasons back + the current one (+1 warm-up year)

# nflverse uses the abbreviation the franchise had at the time; map moves to today's team.
NFL_RELOCATIONS = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
NFL_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
NFL_DIVISIONS = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"], "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"], "AFC West": ["DEN", "KC", "LAC", "LV"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"], "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"], "NFC West": ["ARI", "LA", "SF", "SEA"],
}
NFL_CONF = {abbr: div for div, teams in NFL_DIVISIONS.items() for abbr in teams}


def load_nfl(first_season: int = FIRST_SEASON) -> pd.DataFrame:
    g = pd.read_csv(DATA / "nfl_games.csv", low_memory=False)
    g = g[g.season >= first_season].copy()
    for col in ("home_team", "away_team"):
        g[col] = g[col].replace(NFL_RELOCATIONS).map(NFL_NAMES)
    out = pd.DataFrame({
        "league": "nfl", "game_id": g.game_id,
        "season": g.season.astype(int),
        "week": g.week.astype(int),
        "date": pd.to_datetime(g.gameday),
        "home": g.home_team, "away": g.away_team,
        "home_pts": g.home_score, "away_pts": g.away_score,
        "neutral": g.location.eq("Neutral"),
        "playoff": g.game_type.ne("REG"),
        "home_div": "nfl", "away_div": "nfl",
        "home_conf": g.home_team.map({v: NFL_CONF[k] for k, v in NFL_NAMES.items()}),
        "away_conf": g.away_team.map({v: NFL_CONF[k] for k, v in NFL_NAMES.items()}),
        "vegas_spread": g.spread_line,
        # Kickoff in US Central time (nflverse times are Eastern).
        "kickoff": pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"), errors="coerce")
                   - pd.Timedelta(hours=1),
    })
    out["completed"] = out.home_pts.notna() & out.away_pts.notna()
    return out.sort_values(["date", "home"]).reset_index(drop=True)


def load_cfb(first_season: int = FIRST_SEASON) -> pd.DataFrame:
    frames = []
    for f in sorted((DATA / "cfb").glob("cfb_schedules_*.csv")):
        season = int(f.stem.rsplit("_", 1)[1])
        if season >= first_season:
            frames.append(pd.read_csv(f, low_memory=False))
    if not frames:
        raise FileNotFoundError("No college data found - run `python fetch_data.py` first.")
    g = pd.concat(frames, ignore_index=True)
    g = g.drop_duplicates("game_id")
    # Times are UTC; night games on the west coast spill into the next UTC day, so shift.
    date = pd.to_datetime(g.start_date, utc=True).dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.normalize()
    truthy = lambda s: s.astype(str).str.upper().eq("TRUE")
    out = pd.DataFrame({
        "league": "cfb", "game_id": g.game_id.astype(str),
        "season": g.season.astype(int),
        "week": g.week.astype(int),
        "date": date,
        "home": g.home_team, "away": g.away_team,
        "home_pts": pd.to_numeric(g.home_points, errors="coerce"),
        "away_pts": pd.to_numeric(g.away_points, errors="coerce"),
        "neutral": truthy(g.neutral_site),
        "playoff": g.season_type.astype(str).str.lower().eq("postseason"),
        "home_div": g.home_division.fillna("other").str.lower(),
        "away_div": g.away_division.fillna("other").str.lower(),
        "home_conf": g.home_conference, "away_conf": g.away_conference,
        "vegas_spread": np.nan,
        "kickoff": pd.to_datetime(g.start_date, utc=True).dt.tz_convert("America/Chicago").dt.tz_localize(None),
    })
    out["completed"] = truthy(g.completed) & out.home_pts.notna() & out.away_pts.notna()
    return out.sort_values(["date", "home"]).reset_index(drop=True)


def load(league: str) -> pd.DataFrame:
    league = league.lower()
    if league == "nfl":
        return load_nfl()
    if league in ("cfb", "college", "ncaa", "ncaaf"):
        return load_cfb()
    raise ValueError("league must be 'nfl' or 'cfb'")
