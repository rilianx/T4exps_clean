"""Con profundidades desiguales el error declarado tiene que ser el error real.

Regresion de D6 (PLAN.md): `paired` hasta 0.3 (hoy "paired_k3") declaraba un error
1.5-1.7 veces menor que el real cuando unas estrategias tenian 15 evaluaciones y
otras cientos, y por eso un 98 % reportado acertaba 10 de 16 veces.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from t4exps.core import Strategy
from t4exps.estimators import ESTIMATORS, PairedEstimator, PairedEstimatorK3

N = 300
KEYS = [Strategy("s", "cmd {a}", {"a": i}).key for i in range(10)]


def _z(est, depths, reps=150):
    """(diferencia real - predicha) / sd predicha, de cada estrategia contra la primera."""
    out = []
    for r in range(reps):
        rng = np.random.default_rng(r)
        Y = rng.normal(0, .05, 10)[:, None] + rng.normal(0, .9, N) + rng.normal(0, .3, (10, N)) + 95
        s = est().draws({k: list(y[:d]) for k, y, d in zip(KEYS, Y, depths)}, N, 300, rng).sums
        for i in range(1, 10):
            if depths[i] < depths[0] or len(set(depths)) == 1:
                d = s[0] - s[i]
                out.append((Y[0].sum() - Y[i].sum() - d.mean()) / d.std())
    return float(np.std(out))


@pytest.mark.parametrize("depths", [[60] * 10, [200, 200, 200] + [15] * 7, [150] * 5 + [30] * 5])
def test_reported_spread_is_the_real_error(depths):
    assert 0.85 < _z(PairedEstimator, depths) < 1.15


def test_the_previous_default_understated_it():
    assert _z(PairedEstimatorK3, [200, 200, 200] + [15] * 7) > 1.35


def test_complete_data_is_exact():
    rng = np.random.default_rng(0)
    ev = {k: list(rng.normal(95, 1, N)) for k in KEYS[:3]}
    s = PairedEstimator().draws(ev, N, 20, rng).sums
    assert np.allclose(s, np.array([sum(v) for v in ev.values()])[:, None])


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_degenerate_data_does_not_break(scale):
    """Sin ruido residual, y con todo constante."""
    rng = np.random.default_rng(0); b = rng.normal(0, scale, N)
    for ev in ({k: list(b[:d] + i * scale) for i, (k, d) in enumerate(zip(KEYS, (100, 40, 10)))},
               {k: [scale] * d for k, d in zip(KEYS, (100, 40, 10))}):
        assert np.isfinite(PairedEstimator().draws(ev, N, 20, rng).sums).all()


def test_paired_is_the_exact_one():
    assert ESTIMATORS["paired"] is PairedEstimator is not PairedEstimatorK3
