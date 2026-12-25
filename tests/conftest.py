import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def nfl_pred():
    from data_loader import load
    from models import Predictor
    return Predictor("nfl", load("nfl"))
