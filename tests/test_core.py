import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
from arena import network
from arena.bco import BCO, Plant
from arena.models import ArenaNet, CNNLSTMNet, ConvLSTMNet, LSTMNet, MatchForecaster


def test_demand_and_sizing():
    d = network.demand()
    assert d["users"] == pytest.approx(7200) and d["g5"] == pytest.approx(25.2) and d["g4"] == pytest.approx(6.48)
    assert network.sizing() == dict(n4=47, n5=32, extra4=35, extra5=24)


def test_zone_check():
    z = network.zone_capacity()
    assert z["bowl"] == pytest.approx(25.46) and z["outside"] == pytest.approx(7.0)


@pytest.mark.parametrize("d,dl,ul", [(.25, 32.18, 7.99), (.55, 21.94, 12.84)])
def test_dl_ul(d, dl, ul):
    a, b = network.dl_ul(d)
    assert a == pytest.approx(dl, abs=.006) and b == pytest.approx(ul, abs=.006)


@pytest.mark.parametrize("M", [LSTMNet, CNNLSTMNet, ConvLSTMNet])
def test_vi_a_shapes(M):
    assert M(6, 20, 8)(torch.zeros(2, 6, 96)).shape == (2, 96)


def test_arena_and_forecaster_shapes():
    assert ArenaNet(3, 8, 16, 1)(torch.zeros(2, 3, 8), torch.zeros(2, 1)).shape == (2, 16)
    assert MatchForecaster(9)(torch.zeros(2, 9, 24), torch.zeros(2, 1)).shape == (2, 8, 2)


def test_bco_reduces_peak_load_without_seeing_demand():
    hot = .1 + .7 * np.exp(-((np.arange(60) / 60 - .3) / .12) ** 2)
    gains = []
    for s in range(10):
        p = Plant(np.arange(22) / 22, np.full(22, 1.15), hot)
        b = BCO(22, seed=s)
        before = p.load(b.x).max()
        for _ in range(60):
            b.step(p.measure)
        gains.append(before - p.load(b.x).max())
        assert np.all(np.abs(b.x) <= 1)
    assert np.mean(gains) > 0


def test_break_forecast_is_issued_before_the_break():
    from arena import match as M
    mins = np.arange(M.START, 285, 15)
    bi = int(np.argmax(M.phases(mins, M.FOOT)[2]))
    assert bi - 4 - M.PAST >= 0 and mins[M.PAST] < -180 <= 0
    assert 45 <= mins[bi] < 62
