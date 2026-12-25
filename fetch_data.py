"""Download / refresh all data: game results, player stats and rosters.

Sources (free, public, updated during the season and offseason):
  NFL     - nflverse  : games (nfldata), weekly player stats, weekly + daily rosters
  College - cfbfastR  : schedules/results, play-by-play player stats, rosters

Run this once a week in season (and now and then in the offseason, so trades,
free agency and the transfer portal show up on rosters automatically):
    python fetch_data.py
Moves the data sources haven't caught yet: record them with players.py.
After a refresh, `python train.py nfl` / `python train.py cfb` re-learns the upgrades
(worth doing every few weeks; it is safe to skip - the old ones keep working).
"""
import argparse
import datetime as dt
import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

DATA = Path(__file__).parent / "data"
NFL_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
CFB_BASE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/"
CFB_URL = CFB_BASE + "schedules/csv/cfb_schedules_{year}.csv"
CFB_PLAYERS = CFB_BASE + "player_stats/csv/player_stats_{year}.csv"
CFB_ROSTER = CFB_BASE + "rosters/csv/cfb_rosters_{year}.csv"
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download/"
NFL_STATS = NFLVERSE + "stats_player/stats_player_week_{year}.csv"
NFL_ROSTER_WK = NFLVERSE + "weekly_rosters/roster_weekly_{year}.csv"
NFL_ROSTER = NFLVERSE + "rosters/roster_{year}.csv"
RAW = DATA / "_raw"          # big downloads; safe to delete, rebuilt by this script
PLAYER_YEARS = {"nfl": 8, "cfb": 3}   # seasons of player stats (+ current); college files are big
NFL_TEAM = NFLVERSE + "stats_team/stats_team_week_{year}.csv"
NFL_INJ = NFLVERSE + "injuries/injuries_{year}.csv"   # official weekly injury reports


# Only these hosts may be downloaded from (guards against a mistyped or tampered URL).
ALLOWED_HOSTS = {"raw.githubusercontent.com", "github.com",
                 "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
MAX_BYTES = 400 * 1024 * 1024        # no single data file should be anywhere near this
RETRIES = 3


def _check_host(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or u.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Refusing to download from {url!r}: not an approved HTTPS host")


def download(url: str, dest: Path) -> bool:
    """Download a CSV safely: HTTPS + approved hosts only (redirects too), a size cap,
    a check that the content really is CSV, retries for brief network errors, and an
    atomic replace so a failed download never corrupts the previous good file."""
    _check_host(url)
    for attempt in range(1, RETRIES + 1):
        try:
            with requests.get(url, timeout=(15, 300), stream=True) as r:
                for hop in r.history + [r]:           # every redirect target must be approved
                    _check_host(hop.url)
                if r.status_code == 404:
                    return False                      # e.g. next season not published yet
                if r.status_code != 200:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
                size = 0
                with os.fdopen(fd, "wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise ValueError("file larger than the safety limit")
                        out.write(chunk)
            with open(tmp, "rb") as fh:
                head = fh.read(4096).lstrip()
            if not head or head.startswith((b"<", b"{")) or b"," not in head.split(b"\n", 1)[0]:
                os.remove(tmp)
                raise ValueError("response is not a CSV file")
            os.replace(tmp, dest)
            print(f"  saved {dest.relative_to(DATA.parent)} ({size // 1024} KB)")
            return True
        except (requests.RequestException, ValueError) as e:
            if "tmp" in locals() and os.path.exists(tmp):
                os.remove(tmp)
            if attempt == RETRIES or isinstance(e, ValueError):
                print(f"  ! could not download {url}: {e} (keeping the previous file)")
                return False
            time.sleep(2 * attempt)
    return False


def build_team_epa():
    import pandas as pd
    from data_loader import NFL_NAMES, NFL_RELOCATIONS
    files = sorted((RAW / "nfl_team").glob("nfl_team_week_*.csv"))
    if not files:
        return
    t = pd.concat(pd.read_csv(f, low_memory=False) for f in files)
    out = pd.DataFrame({"game_id": t.game_id,
                        "team": t.team.replace(NFL_RELOCATIONS).map(NFL_NAMES),
                        "off_epa": (t.passing_epa.fillna(0) + t.rushing_epa.fillna(0)).round(3)})
    from players import merge_write
    out["player_id"] = ""   # merge_write expects the column; unused here
    out = merge_write(out, DATA / "nfl_team_epa.csv", lambda d: d.game_id.astype(str).str[:4].astype(int))
    out = out.drop(columns="player_id")
    out.to_csv(DATA / "nfl_team_epa.csv", index=False)
    print(f"  saved data/nfl_team_epa.csv ({len(out)} team-games)")


def main():
    today = dt.date.today()
    # A football "season" starting in Aug/Sep runs into the next January.
    current_season = today.year if today.month >= 3 else today.year - 1
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=current_season - 11,
                    help="first college season to download (default: 10 yrs + current + 1 warm-up)")
    ap.add_argument("--only-current", action="store_true",
                    help="only refresh the current season (fast weekly update)")
    ap.add_argument("--no-players", action="store_true", help="skip player stats and rosters")
    args = ap.parse_args()

    print("NFL:")
    download(NFL_URL, DATA / "nfl_games.csv")
    print("College:")
    years = [current_season] if args.only_current else range(args.start, current_season + 1)
    for y in years:
        download(CFB_URL.format(year=y), DATA / "cfb" / f"cfb_schedules_{y}.csv")
    if args.no_players:
        return

    import players
    nfl_years = [current_season] if args.only_current else range(current_season - PLAYER_YEARS["nfl"], current_season + 1)
    years = [current_season] if args.only_current else range(current_season - PLAYER_YEARS["cfb"], current_season + 1)
    print("NFL team efficiency (EPA):")
    for y in range(args.start, current_season + 1) if not args.only_current else [current_season]:
        download(NFL_TEAM.format(year=y), RAW / "nfl_team" / f"nfl_team_week_{y}.csv")
    build_team_epa()
    print("NFL official injury reports:")
    for y in nfl_years:
        download(NFL_INJ.format(year=y), RAW / "nfl_inj" / f"injuries_{y}.csv")
    print("NFL players & rosters:")
    for y in nfl_years:
        download(NFL_STATS.format(year=y), RAW / "nfl" / f"nfl_stats_week_{y}.csv")
        download(NFL_ROSTER_WK.format(year=y), RAW / "nfl" / f"nfl_roster_week_{y}.csv")
    for y in (current_season, current_season + 1):        # daily-updated; next season in offseason
        download(NFL_ROSTER.format(year=y), RAW / "nfl" / f"nfl_roster_season_{y}.csv")
    print("College players & rosters (big files, be patient):")
    for y in list(years) + [current_season + 1]:
        download(CFB_PLAYERS.format(year=y), RAW / "cfb" / f"player_stats_{y}.csv")
        download(CFB_ROSTER.format(year=y), RAW / "cfb" / f"cfb_rosters_{y}.csv")
    print("Building player files...")
    players.build_nfl(RAW / "nfl")
    players.build_nfl_injuries(RAW / "nfl_inj")
    players.build_cfb(RAW / "cfb")


if __name__ == "__main__":
    main()
