"""Sanity checks on the prediction math."""
import math


def test_probability_and_scores_are_sane(nfl_pred):
    r = nfl_pred.predict("Kansas City Chiefs", "Buffalo Bills")
    assert 0.5 <= r["win_prob"] <= 1.0
    assert r["home_score"] >= 0 and r["away_score"] >= 0
    assert math.isclose(r["home_score"] - r["away_score"], r["home_margin"], abs_tol=0.01)
    assert r["winner"] in ("Kansas City Chiefs", "Buffalo Bills")


def test_neutral_field_is_symmetric(nfl_pred):
    a = nfl_pred.predict("Detroit Lions", "Green Bay Packers", neutral=True)
    b = nfl_pred.predict("Green Bay Packers", "Detroit Lions", neutral=True)
    assert math.isclose(a["home_margin"], -b["home_margin"], abs_tol=0.05)
    assert a["winner"] == b["winner"]


def test_home_field_helps_home_team(nfl_pred):
    home = nfl_pred.predict("Detroit Lions", "Green Bay Packers", neutral=False)["home_margin"]
    neutral = nfl_pred.predict("Detroit Lions", "Green Bay Packers", neutral=True)["home_margin"]
    assert home > neutral


def test_star_qb_out_hurts_team(nfl_pred):
    hits = nfl_pred.players.find("Patrick Mahomes")
    base = nfl_pred.predict("Kansas City Chiefs", "Buffalo Bills")["home_margin"]
    out = nfl_pred.predict("Kansas City Chiefs", "Buffalo Bills", out=[hits.index[0]])["home_margin"]
    assert out < base
