# Football Matchup Predictor (NFL + College)

Predicts **who wins, how likely, by how many points, and the final score** for any two
NFL or college football teams, from ten years of results, player statistics, rosters and
the NFL's official injury reports. It updates itself on a schedule, grades its own
predictions in public, and was tested the honest way (only information available before
kickoff).

**Live dashboard:** https://andriannamitchell.github.io/football-predictor/

![Dashboard: matchup tool with win probability, margin, projected score and model breakdown](docs/dashboard.png)

## What it does

- **Any matchup, instantly.** Pick two teams (home, away or neutral field) and get the winner, the win
  probability, the margin, the projected score, and what each part of the model contributed.
- **Player what-ifs.** Untick a player to mark him out; his backup moves up and the prediction updates.
- **This week's picks with a confidence filter.** Only show games the model is at least X% sure about,
  with the hit rate it actually achieved at that level in testing.
- **Self-grading live record.** Every pick is saved before kickoff, locked when the game starts and
  graded after the final score.
- **Market check.** NFL picks are compared with the betting line, and big disagreements are flagged.
  They usually mean news the model hasn't seen yet, such as an injury.

![This week's picks filtered to 65%+ confidence, with the past hit rate at that level](docs/picks.png)

## Results (walk-forward testing: each week predicted using only earlier games)

| | Winners picked | Avg. miss on margin |
|---|---|---|
| NFL 2024–26, all games (790) | **66.7%** | 9.9 pts |
| NFL, only when the model is 70%+ sure (26% of games) | **80.3%** | |
| Las Vegas closing line, same NFL games | 68.0% | 9.6 pts |
| College FBS 2025–26, all games (1,843) | **75.4%** | 12.7 pts |
| College, only when the model is 75%+ sure (43% of games) | **90.1%** | |

The model is close to the betting market but doesn't beat it. The market also prices in news
this data doesn't have. Picks the model is confident about are where it's most useful.

## How it works

```mermaid
flowchart LR
  A[nflverse + cfbfastR data<br/>games, player stats, rosters,<br/>injury reports] --> B[fetch_data.py<br/>validated, incremental]
  B --> C[Elo ratings<br/>margin-aware]
  B --> D[Score model<br/>ridge regression:<br/>offense vs defense]
  B --> E[Player layer<br/>value per player,<br/>lineup changes]
  C --> F[Blend + validated upgrades<br/>train.py]
  D --> F
  E --> F
  F --> G[Win probability<br/>margin, score]
  G --> H[CLI: predict.py]
  G --> I[Dashboard: export_web.py]
  G --> J[Pick log: picks.py]
```

| Piece | Idea |
|---|---|
| **Elo** | One rating per team. Wins against good teams and bigger margins move it more; ratings drift back toward average each off-season. |
| **Score model** | Ridge regression: *points = average + team offense + opponent defense + home edge*, with recent games weighted more. Adjusts for strength of schedule and projects each team's score. |
| **Player layer** | Each player gets a value in points per game above a backup (NFL: EPA, expected points added; college: yards and touchdowns versus turnovers). A team's rating already reflects its recent lineup, so only *changes* (injuries, trades, transfers) move the prediction. |
| **Upgrades** | Extra statistics (rest days, byes, conference games, fast Elo, EPA efficiency…) are kept only if they improve accuracy on validation seasons. College kept three; the NFL kept none. |
| **Probability** | Margin → win probability with a normal curve whose width is measured from past errors. It's widened for college bowl games, where opt-outs make results less predictable. |

## What I learned (the interesting part)

1. **Data leakage hides in plain sight.** The player layer first looked great (67%+). Then a real case
   showed something was off: Drake Maye was injured but listed "active". It turned out the historical
   rosters already included game-day inactives, which aren't known before kickoff. Re-tested the way
   predictions really run, the gain shrank, and the player weight was cut in half. The README numbers
   above are the corrected ones.
2. **More features can make a model worse.** Adding every extra statistic at once lowered accuracy.
   Features are now chosen one at a time on older seasons and judged on newer ones the selection never saw.
3. **Confidence has to be calibrated, not just accuracy.** College bowl games were picked right only 59%
   of the time when the model expected 63%. Widening the uncertainty for bowls fixed the calibration
   without changing any pick.
4. **Rules that help in one place can hurt in another.** An automatic "hasn't played lately → injured"
   check helped for quarterbacks but hurt overall, because it benched stars returning from injury.
   It's now applied to quarterbacks only and shown as a warning for everyone else.

## Security

See [SECURITY.md](SECURITY.md) for the full threat model. In short:

- **Untrusted input handled safely.** Every downloaded name or note is escaped before display (tested
  with a hostile `<img onerror>` name). Data embedded in the page can't close its `<script>` tag. CSV
  files neutralize spreadsheet formula injection.
- **Strict Content-Security-Policy** on the public site: only the page's own scripts (by hash), no
  network requests, no forms.
- **Hardened downloads.** HTTPS and approved hosts only (redirects included), size limits, a content
  check, retries, and atomic replacement, so a failed download never corrupts good data.
- **Supply chain.** Exact dependency versions, `pip-audit` on every push, Dependabot updates, and GitHub
  Actions pinned to commit hashes.
- **Least privilege CI.** Workflows start with no permissions, each job asks only for what it needs, and
  no stored credentials. Workflows are scanned clean by `zizmor` (pedantic mode) and `actionlint`.
- **No secrets.** The project needs no API keys or passwords.

## Quick start

```bash
pip install -r requirements.txt
python fetch_data.py            # full download first time; later: --only-current (incremental)
python predict.py nfl Chiefs Bills                   # first team = home
python predict.py cfb "Ohio State" Michigan --neutral
python predict.py nfl --upcoming                     # this week's picks (+ betting line)
python predict.py nfl Chiefs Bills --out "Patrick Mahomes"   # what-if
python export_web.py            # dashboard -> web/index.html (local) and site/index.html (public)
python picks.py                 # live record of graded picks
```

Roster moves and injuries the data sources haven't caught yet:

```bash
python players.py nfl team Chiefs                    # lineup, values, injury report
python players.py nfl move "Aaron Rodgers" Jets      # trade / signing / transfer (--date for later)
python players.py nfl out "Patrick Mahomes" --until 2027-01-05
python players.py nfl in "Patrick Mahomes"           # he is playing (overrides auto checks)
python players.py nfl flagged                        # listed active but not playing lately
```

Model maintenance:

```bash
python backtest.py nfl --seasons 2024 2025 2026      # walk-forward accuracy
python train.py cfb                                  # rebuild features, re-select upgrades
pip install -r requirements-dev.txt && ruff check . && bandit -q -r . -x ./tests,./data,./web,./site && pytest -q
```

## Automation

`.github/workflows/update.yml` runs every morning and before each game window (Thursday, Saturday,
Sunday, Monday). It refreshes the current season, grades finished picks, saves new pre-kickoff picks,
commits the pick log, and publishes the dashboard to GitHub Pages. `ci.yml` lints, scans and tests
every push. Turn on Pages under *Settings → Pages → Source: GitHub Actions*.

## Project structure

```
fetch_data.py    downloads + validation, incremental by season
data_loader.py   one games table for NFL and college
models.py        Elo, score model, Predictor (blend, players, upgrades, probability)
players.py       player values, lineups, injury reports, roster-move CLI
train.py         walk-forward features, validated feature selection
backtest.py      walk-forward accuracy tests
picks.py         pick log: save before kickoff, lock, grade
export_web.py    builds the dashboard (+ CSP for the public site)
predict.py       command-line predictions
safety.py        CSV-injection protection, atomic writes, input validation
web/template.html  dashboard design (HTML/CSS/JS, no framework)
tests/           pytest: model sanity, JS/Python parity, pick log, security
```

## Data and license

Code: MIT License (see [LICENSE](LICENSE)). Data comes from the open-source
[nflverse](https://github.com/nflverse) and [sportsdataverse cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data)
projects and remains subject to their terms. This project is for learning and fun, not betting advice.
