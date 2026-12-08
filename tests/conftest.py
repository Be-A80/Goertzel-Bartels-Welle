import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_ohlcv(close, start="2024-01-01", freq="1D", tz="UTC"):
    """Synthetische OHLCV-Kerzen aus einer Schlusskurs-Reihe."""
    close = np.asarray(close, dtype=float)
    idx = pd.date_range(start, periods=len(close), freq=freq, tz=tz)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": 1.0}, index=idx)


@pytest.fixture
def rng():
    return np.random.default_rng(42)
