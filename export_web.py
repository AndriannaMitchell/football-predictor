"""Build the web dashboard: web/index.html (one self-contained page).

    python export_web.py

Run it after `python fetch_data.py` (and `players.py` edits) to refresh the page.
The page re-implements the same prediction formula in JavaScript, so matchups and
player what-ifs update instantly in the browser; this week's games are computed
here in Python with the full model.
"""
import base64
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_loader import load
from models import Predictor
from players import SLOTS
from predict import record
import picks

DISAGREE_PTS = 6.0   # model margin vs betting line gap that triggers a "check the news" flag

ROOT = Path(__file__).parent
WEB = ROOT / "web"
UPCOMING_DAYS = {"nfl": 10, "cfb": 30}


def r1(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def team_block(pred, t, season, pr):
    sm, L = pred.score, pred.players
    row = dict(name=t, elo=r1(pred.elo.ratings.get(t)), off=r1(sm.off.get(t)), dfn=r1(sm.dfn.get(t)),
               div=pred.elo.division.get(t, ""), conf=None, gp=0, rec="", last5=[],
               rank=None, rating=None, off_ppg=None, def_ppg=None, base=0.0, players=[])
    if hasattr(pred, "elo_fast"):
        row["elo_fast"] = r1(pred.elo_fast.ratings.get(t))
    g = pred.games
    confs = pd.concat([g[g.home == t].home_conf, g[g.away == t].away_conf]).dropna()
    row["conf"] = confs.iloc[-1] if len(confs) else None
    cur = g[g.completed & (g.season == season) & ((g.home == t) | (g.away == t))]
    row["gp"] = int(len(cur))
    row["rec"], row["last5"] = record(g, t, season)
    if t in pr.index:
        row.update(rank=int(pr.index.get_loc(t)) + 1, rating=r1(pr.loc[t, "rating"]),
                   off_ppg=r1(pr.loc[t, "off_ppg"]), def_ppg=r1(pr.loc[t, "def_ppg_allowed"]))
    if L is not None:
        wk = pred.next_week(t)
        adj = L.team_adjustment(t, week=wk)
        row["base"] = r1(adj["baseline"])
        ids = L.current_ids(t, week=wk)
        rep = adj["injuries"]
        row["inj"] = [dict(n=x.player, p=x.pos, s=x.status, i=x.injury) for x in rep.sort_values("status").itertuples()
                      if x.status in ("Out", "Doubtful") or x.player_id in L.values.index]
        v = L.values.reindex([i for i in ids if i in L.values.index]).dropna(subset=["pos"])
        keep = []
        for pos, n in SLOTS.items():   # starters + a few backups so what-ifs can promote them
            keep.append(v[v.pos == pos].sort_values("value", ascending=False).head(n + 3))
        v = pd.concat(keep)
        cq = v[v.pos == "QB"].value.head(SLOTS["QB"]).sum()
        row["base_qb"] = r1(cq - adj["adj_qb"])
        row["players"] = [dict(id=str(i), n=r.player, p=r.pos, v=r1(r.value), g=int(r.games))
                          for i, r in v.iterrows()]
        fl = L.auto_out[(L.auto_out.team == t) & L.auto_out.index.isin(L.values.index)]
        row["flagged"] = [dict(n=r.player, p=r.pos, v=r1(L.values.value.get(i)), auto=r.pos in ("QB",))
                          for i, r in fl.iterrows() if (L.values.value.get(i) or 0) >= 0.2]
        row["missing"] = [dict(n=r.player, p=r.pos, v=r1(r.value)) for r in adj["missing"].head(5).itertuples()]
    return row


def confidence_table(league):
    """Backtest: accuracy when only picking games above a confidence level."""
    f = ROOT / "data" / f"features_{league}.csv.gz"
    if not f.exists():
        return None
    from models import SETTINGS
    from train import TEST, prep
    df = prep(pd.read_csv(f, parse_dates=["date"]), league)
    d = df[df.season.isin(TEST[league]) & (df.margin != 0)]
    p = norm.cdf(d.base.abs() / SETTINGS[league]["sigma"])
    ok = (d.base > 0) == (d.margin > 0)
    rows = []
    for t in range(50, 96, 5):
        s = p >= t / 100
        if s.sum() >= 10:
            rows.append(dict(t=t, n=int(s.sum()), share=round(float(s.mean()) * 100, 1),
                             acc=round(float(ok[s].mean()) * 100, 1)))
    out = dict(seasons=TEST[league], games=int(len(d)), rows=rows,
               mae=round(float(np.abs(d.base - d.margin).mean()), 2))
    if league == "nfl":
        v = d[d.vegas_spread.notna() & (d.vegas_spread != 0)]
        out["vegas"] = round(float(((v.vegas_spread > 0) == (v.margin > 0)).mean()) * 100, 1)
    return out


def export(league):
    games = load(league)
    pred = Predictor(league, games)
    season = int(games.loc[games.completed, "season"].max())
    pr = pred.power_ratings()
    if league == "cfb":
        pr = pr[pr.division == "fbs"]
        teams = [t for t, d in pred.elo.division.items() if d in ("fbs", "fcs")]
    else:
        teams = list(pred.elo.ratings)
    c = pred.cfg
    meta = pred.meta or {"features": [], "coef": []}
    blob = dict(
        league=league, season=season,
        data_through=str((pred.asof - pd.Timedelta(days=1)).date()),
        params=dict(disagree=DISAGREE_PTS, post_mult=c.get("postseason_sigma_mult", 1.0), blend=c["blend"], epp=c["elo_per_point"], hfa=c["hfa"], sigma=c["sigma"],
                    pw=c["player_weight"], icpt=r1(pred.score.intercept), home_edge=r1(pred.score.home_edge),
                    slots=SLOTS, meta=dict(features=meta["features"], coef=meta["coef"])),
        teams=sorted((team_block(pred, t, season, pr) for t in teams), key=lambda x: x["name"]),
        rankings=[dict(n=t, r=r1(r.rating), o=r1(r.off_ppg), d=r1(r.def_ppg_allowed), e=r1(r.elo))
                  for t, r in pr.head(40).iterrows()],
        accuracy=confidence_table(league),
    )
    # This week's games, computed by the full Python model. A game whose kickoff has
    # passed but has no final score yet goes to "awaiting" (not a pick anymore).
    g = games
    now = pd.Timestamp.now(tz="America/Chicago").tz_localize(None)
    open_ = g[~g.completed]
    sched = open_[(open_.kickoff > now) & (open_.kickoff <= now + pd.Timedelta(days=UPCOMING_DAYS[league]))]
    waiting = open_[(open_.kickoff <= now) & (open_.kickoff >= now - pd.Timedelta(days=4))]
    blob["built"] = now.strftime("%Y-%m-%d %H:%M")
    # Pick log: grade finished games, then save picks for games not yet started.
    picks.grade(league, games)
    picks.record(league, pred, now)
    blob["live"] = picks.summary(league)
    blob["awaiting"] = []
    for r in waiting.itertuples():
        p = pred.predict(r.home, r.away, bool(r.neutral))
        blob["awaiting"].append(dict(date=str(r.date.date()), home=r.home, away=r.away, neutral=bool(r.neutral),
                                     pick=p["winner"], prob=round(p["win_prob"] * 100, 1), by=r1(p["margin"])))
    up = []
    for r in sched.itertuples():
        p = pred.predict(r.home, r.away, bool(r.neutral))
        line = r1(r.vegas_spread) if pd.notna(r.vegas_spread) else None
        up.append(dict(date=str(r.date.date()), home=r.home, away=r.away, neutral=bool(r.neutral),
                       pick=p["winner"], prob=round(p["win_prob"] * 100, 1), by=r1(p["margin"]),
                       hs=round(p["home_score"]), as_=round(p["away_score"]), line=line,
                       gap=(r1(p["home_margin"] - line) if line is not None else None),
                       post=bool(r.playoff),
                       flag=bool(line is not None and abs(p["home_margin"] - line) >= DISAGREE_PTS)))
    blob["upcoming"] = up
    # A few exact Python predictions, used to self-check the JavaScript formula.
    pairs = up[:3] or []
    blob["check"] = [dict(home=u["home"], away=u["away"], neutral=u["neutral"], by=u["by"], pick=u["pick"])
                     for u in pairs]
    return blob


def csp_for(html: str) -> str:
    """Strict Content-Security-Policy: only this page's own inline scripts (by hash) may run;
    no network requests, no forms, no plugins; fonts/styles only from Google Fonts."""
    hashes = []
    for body in re.findall(r"<script>(.*?)</script>", html, flags=re.S):
        digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
    return ("default-src 'none'; "
            f"script-src {' '.join(hashes)}; "
            "style-src 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; img-src data:; connect-src 'none'; "
            "base-uri 'none'; form-action 'none'; object-src 'none'")


def main():
    WEB.mkdir(exist_ok=True)
    data = {lg: export(lg) for lg in ("nfl", "cfb")}
    html = (WEB / "template.html").read_text()
    # Embed the data as a JS literal. Escaping every "<" means nothing in the data
    # (a player or team name) can ever close the <script> tag or open HTML.
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    page = html.replace("/*__DATA__*/null", payload)
    (WEB / "index.html").write_text(page)
    # Public website build (GitHub Pages): same page + strict security headers in <meta>.
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    head = (f'<meta http-equiv="Content-Security-Policy" content="{csp_for(page)}">\n'
            '<meta name="referrer" content="no-referrer">\n')
    (site / "index.html").write_text(page.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n' + head, 1))
    (site / ".nojekyll").write_text("")
    kb = len(payload) // 1024
    print(f"Wrote web/index.html and site/index.html ({kb} KB of data). Open either in a browser.")


if __name__ == "__main__":
    main()
