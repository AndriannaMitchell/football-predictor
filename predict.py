"""Football matchup predictor - every NFL and college team.

Examples
  python predict.py nfl Chiefs Bills              # Chiefs at home vs Bills
  python predict.py nfl "49ers" Cowboys --neutral # neutral field (e.g. Super Bowl)
  python predict.py cfb "Ohio State" Michigan
  python predict.py cfb Georgia Alabama --neutral
  python predict.py nfl --rankings --top 32
  python predict.py cfb --rankings --top 25
  python predict.py nfl --upcoming                # every scheduled game in the next 8 days
  python predict.py nfl Chiefs Bills --out "Patrick Mahomes"   # what if he can't play?
  (record lasting trades/transfers/injuries with players.py - see its --help)
  python predict.py cfb --teams                   # list every team name the model knows
  python predict.py                               # interactive mode

The FIRST team is the home team unless you pass --neutral.
"""
import argparse
import difflib
import sys

import pandas as pd
from scipy.stats import norm

from data_loader import NFL_NAMES, load
from models import Predictor

ABBR = {k.lower(): v for k, v in NFL_NAMES.items()}


def resolve(name: str, teams: list[str]) -> str:
    q = name.strip().lower()
    lower = {t.lower(): t for t in teams}
    if q in lower:
        return lower[q]
    if q in ABBR and ABBR[q] in teams:
        return ABBR[q]
    # Nickname / partial match: "chiefs", "49ers", "bama" ...
    hits = [t for t in teams if t.lower().endswith(" " + q)] or [t for t in teams if q in t.lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        hits.sort(key=len)
        raise SystemExit(f"'{name}' is ambiguous: {', '.join(hits[:8])}. Use the full name.")
    # Typos: compare against full names and NFL nicknames ("Chefs" -> Chiefs).
    keys = {t.lower(): t for t in teams}
    keys.update({t.lower().split()[-1]: t for t in teams if t in NFL_NAMES.values()})
    fuzzy = difflib.get_close_matches(q, list(keys), n=5, cutoff=0.75)
    if len({keys[k] for k in fuzzy}) == 1:
        return keys[fuzzy[0]]
    close = sorted({keys[k] for k in fuzzy}) or difflib.get_close_matches(name, teams, n=5, cutoff=0.6)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise SystemExit(f"Unknown team '{name}'.{hint}")


def record(games, team, season):
    g = games[games.completed & (games.season == season) & ((games.home == team) | (games.away == team))]
    pts_for = (g.home_pts.where(g.home == team, g.away_pts))
    pts_against = (g.away_pts.where(g.home == team, g.home_pts))
    w = int((pts_for > pts_against).sum()); l = int((pts_for < pts_against).sum())
    t = int((pts_for == pts_against).sum())
    rec = f"{w}-{l}" + (f"-{t}" if t else "")
    last = []
    for (_, r), f, a in zip(g.tail(5).iterrows(), pts_for.tail(5), pts_against.tail(5)):
        opp = r.away if r.home == team else r.home
        last.append(f"{'W' if f > a else 'L' if f < a else 'T'} {int(f)}-{int(a)} {'vs' if r.home == team else '@'} {opp}")
    return rec, last


def head_to_head(games, a, b):
    g = games[games.completed & (((games.home == a) & (games.away == b)) | ((games.home == b) & (games.away == a)))]
    if g.empty:
        return "No meetings in the data window."
    a_pts = g.home_pts.where(g.home == a, g.away_pts)
    b_pts = g.away_pts.where(g.home == a, g.home_pts)
    aw, bw = int((a_pts > b_pts).sum()), int((b_pts > a_pts).sum())
    last = g.iloc[-1]
    return (f"{a} {aw}-{bw} {b} since {g.season.min()} "
            f"(avg score {a_pts.mean():.1f}-{b_pts.mean():.1f}); last: {int(last.season)} "
            f"{last.away} {int(last.away_pts)} @ {last.home} {int(last.home_pts)}")


def resolve_outs(pred: Predictor, names, teams_in_game):
    """Turn --out player names into player ids (searching only the two teams)."""
    ids = []
    if not names or pred.players is None:
        return ids
    for n in names:
        hits = pred.players.find(n)
        hits = hits[hits.roster_team.isin(teams_in_game) | hits.last_team.isin(teams_in_game)]
        if hits.empty:
            raise SystemExit(f"--out: no player named '{n}' on {' or '.join(teams_in_game)}.")
        exact = hits[hits.player.str.lower() == n.lower()]
        hits = exact if len(exact) else hits
        if len(hits) > 1:
            raise SystemExit(f"--out '{n}' matches: {', '.join(hits.player.head(6))}. Be more specific.")
        ids.append(hits.index[0])
        print(f"  (what-if: {hits.player.iloc[0]} OUT)")
    return ids


def player_section(r, home, away):
    print("\n  PLAYERS (value = points per game above a backup)")
    for t, d in ((home, r["home_players"]), (away, r["away_players"])):
        if d is None or d["lineup"] is None:
            continue
        top = d["lineup"].sort_values("value", ascending=False).head(4)
        stars = ", ".join(f"{x.player} {x.pos} {x.value:+.1f}" for x in top.itertuples())
        print(f"  {t}: lineup change {d['adj']:+.1f} pts")
        print(f"     key players: {stars}")
        if len(d["missing"]):
            print("     missing vs recent games: " + ", ".join(
                f"{x.player} ({x.value:+.1f})" for x in d["missing"].head(5).itertuples()))
        if len(d["added"]):
            print("     new to lineup: " + ", ".join(
                f"{x.player} ({x.value:+.1f})" for x in d["added"].head(5).itertuples()))
        rep = d.get("injuries")
        if rep is not None and len(rep):
            print("     injury report: " + ", ".join(
                f"{x.player} {x.pos} {x.status}" + (f" ({x.injury})" if x.injury else "")
                for x in rep.sort_values("status").itertuples()))


def show_matchup(pred: Predictor, home: str, away: str, neutral: bool, out_names=(), market=False):
    out = resolve_outs(pred, out_names, [home, away])
    r = pred.predict(home, away, neutral, out)
    pr = pred.power_ratings()
    if pred.league == "cfb":
        pr = pr[pr.division == "fbs"] if {home, away} <= set(pr[pr.division == "fbs"].index) else pr
    pr = pr.assign(rank=range(1, len(pr) + 1),
                   off_rank=pr.off_ppg.rank(ascending=False, method="min").astype(int),
                   def_rank=pr.def_ppg_allowed.rank(method="min").astype(int))
    season = int(pred.games.loc[pred.games.completed, "season"].max())
    site = "neutral field" if neutral else f"at {home}"
    bar = "=" * 64
    print(f"\n{bar}\n  {away}  vs  {home}   ({site})\n{bar}")
    print(f"  PREDICTED WINNER : {r['winner']}")
    print(f"  WIN PROBABILITY  : {r['win_prob']*100:.0f}%   ({r['loser']} {100-r['win_prob']*100:.0f}%)")
    print(f"  BY HOW MUCH      : {r['margin']:.1f} points")
    print(f"  PROJECTED SCORE  : {home} {r['home_score']:.0f} - {away} {r['away_score']:.0f}"
          f"   (total {r['total']:.0f})")
    print(f"  Model check      : Elo says {home} {r['elo_margin']:+.1f}, "
          f"score model says {home} {r['score_margin']:+.1f}, "
          f"lineups/players {r['player_margin']:+.1f}, upgrades {r['upgrade_margin']:+.1f}")
    v = r["vegas_home_spread"]
    if v is not None:
        fav = home if v > 0 else away
        print(f"  Betting line     : {fav} by {abs(v):.1f}  (ours: {r['winner']} by {r['margin']:.1f})")
        if abs(r["home_margin"] - v) >= 6:
            print("  ** BIG GAP with the line: the market may know something (injury, rest, weather). Check the news.")
        if market:
            p_home = norm.cdf(v / pred.cfg["sigma"])
            print(f"  MARKET MODE      : {fav} wins {max(p_home, 1-p_home)*100:.0f}%, by {abs(v):.1f} "
                  f"(the line has been slightly more accurate than any model here)")
    print("\n  WHY (how the teams compare)")
    hdr = f"  {'':26}{home[:18]:>19}{away[:18]:>19}"
    print(hdr)
    def line(label, f):
        print(f"  {label:26}{f(home):>19}{f(away):>19}")
    get = lambda t, c: pr.loc[t, c] if t in pr.index else None
    line("Power rank", lambda t: f"#{get(t,'rank')} of {len(pr)}" if get(t,'rank') else "n/a")
    line("Power rating (pts vs avg)", lambda t: f"{get(t,'rating'):+.1f}" if t in pr.index else "n/a")
    line("Elo", lambda t: f"{pred.elo.ratings.get(t, 0):.0f}")
    line("Offense: pts/game (rank)", lambda t: f"{get(t,'off_ppg')} (#{get(t,'off_rank')})" if t in pr.index else "n/a")
    line("Defense: allowed (rank)", lambda t: f"{get(t,'def_ppg_allowed')} (#{get(t,'def_rank')})" if t in pr.index else "n/a")
    line(f"{season} record", lambda t: record(pred.games, t, season)[0])
    print("  (offense/defense are schedule-adjusted points vs an average opponent)")
    player_section(r, home, away)
    for t in (home, away):
        print(f"\n  {t} last 5:")
        for s in record(pred.games, t, season)[1] or ["no games this season"]:
            print(f"     {s}")
    print(f"\n  Head-to-head: {head_to_head(pred.games, home, away)}")
    print(f"\n  Data through {pred.asof.date() - pd.Timedelta(days=1)}. Upsets happen: a "
          f"{r['win_prob']*100:.0f}% favorite still loses about {100-r['win_prob']*100:.0f} times in 100.\n")


def upcoming(pred: Predictor, days: int):
    g = pred.games
    start = pred.asof - pd.Timedelta(days=1)
    sched = g[~g.completed & (g.date >= start) & (g.date <= start + pd.Timedelta(days=days))]
    if sched.empty:
        print(f"No scheduled games in the next {days} days in the data.")
        return
    rows = []
    for r in sched.itertuples():
        p = pred.predict(r.home, r.away, bool(r.neutral))
        row = {"date": r.date.date(), "matchup": f"{r.away} @ {r.home}" + (" (N)" if r.neutral else ""),
               "pick": p["winner"], "win%": f"{p['win_prob']*100:.0f}%",
               "by": round(p["margin"], 1),
               "proj. score": f"{p['away_score']:.0f}-{p['home_score']:.0f}"}
        if pd.notna(r.vegas_spread):
            row["line"] = f"{(r.home if r.vegas_spread > 0 else r.away).split()[-1]} {abs(r.vegas_spread):.1f}"
            row["check"] = "BIG GAP - check news" if abs(p["home_margin"] - r.vegas_spread) >= 6 else ""
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("league", nargs="?", choices=["nfl", "cfb"])
    ap.add_argument("home", nargs="?")
    ap.add_argument("away", nargs="?")
    ap.add_argument("--neutral", action="store_true", help="game on a neutral field")
    ap.add_argument("--out", action="append", default=[], metavar="PLAYER",
                    help="what-if: treat this player as out for this prediction (repeatable)")
    ap.add_argument("--no-players", action="store_true", help="team-only model (ignore players)")
    ap.add_argument("--market", action="store_true",
                    help="NFL: also give the betting-line-based prediction when a line is posted")
    ap.add_argument("--no-upgrades", action="store_true", help="skip the train.py upgrade layer")
    ap.add_argument("--rankings", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--all-divisions", action="store_true", help="college rankings: include FCS/D-II/D-III")
    ap.add_argument("--upcoming", action="store_true")
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--teams", action="store_true", help="list team names")
    a = ap.parse_args(argv)

    if a.league is None:   # interactive
        a.league = input("League (nfl / cfb): ").strip().lower()
        if a.league not in ("nfl", "cfb"):
            sys.exit("Please type nfl or cfb.")
        a.home = input("Home team: ")
        a.away = input("Away team: ")
        a.neutral = input("Neutral field? (y/N): ").strip().lower().startswith("y")

    games = load(a.league)
    print("Building ratings from", games.loc[games.completed].shape[0], "games",
          f"({games.season.min()}-{games.season.max()})...")
    pred = Predictor(a.league, games, use_players=not a.no_players, use_meta=not a.no_upgrades)
    teams = sorted(set(pred.elo.ratings))

    if a.teams:
        pr = pred.power_ratings()
        show = pr if (a.league == "nfl" or a.all_divisions) else pr[pr.division == "fbs"]
        print("\n".join(sorted(show.index)))
    elif a.rankings:
        pr = pred.power_ratings()
        if a.league == "cfb" and not a.all_divisions:
            pr = pr[pr.division == "fbs"]
        out = pr.head(a.top).copy()
        out.insert(0, "rank", range(1, len(out) + 1))
        out["rating"] = out.rating.round(1)
        print(out.drop(columns="division").to_string())
    elif a.upcoming:
        upcoming(pred, a.days)
    elif a.home and a.away:
        show_matchup(pred, resolve(a.home, teams), resolve(a.away, teams), a.neutral, a.out, a.market)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
