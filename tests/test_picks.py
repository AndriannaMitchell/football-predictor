"""Pick log: picks lock at kickoff and are graded once, correctly."""
import pandas as pd

import picks


class FakePred:
    def __init__(self, games, winner):
        self.games, self.winner = games, winner

    def predict(self, home, away, neutral=False):
        return dict(winner=self.winner, win_prob=0.7, home_margin=3.0 if self.winner == home else -3.0)


def games(completed=False, home_pts=None, away_pts=None, kickoff="2030-01-01 12:00"):
    return pd.DataFrame([dict(game_id="G1", season=2029, week=1, home="A", away="B", neutral=False,
                              completed=completed, home_pts=home_pts, away_pts=away_pts,
                              kickoff=pd.Timestamp(kickoff), vegas_spread=float("nan"))])


def test_pick_is_saved_updated_before_kickoff_then_locked_and_graded(tmp_path, monkeypatch):
    monkeypatch.setattr(picks, "LOG", tmp_path / "log.csv")
    before = pd.Timestamp("2029-12-30 09:00")
    picks.record("nfl", FakePred(games(), "A"), before)
    picks.record("nfl", FakePred(games(), "B"), before)        # new info before kickoff: updates
    log = picks.load_log()
    assert len(log) == 1 and log.pick.iloc[0] == "B"
    after = pd.Timestamp("2030-01-01 13:00")                   # kickoff passed: no more changes
    picks.record("nfl", FakePred(games(), "A"), after)
    assert picks.load_log().pick.iloc[0] == "B"
    picks.grade("nfl", games(completed=True, home_pts=20, away_pts=24))
    s = picks.summary("nfl")
    assert (s["graded"], s["correct"]) == (1, 1)
    picks.grade("nfl", games(completed=True, home_pts=20, away_pts=24))   # grading twice is harmless
    assert picks.summary("nfl")["graded"] == 1
