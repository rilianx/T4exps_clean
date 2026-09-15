"""selection='lucb': avanzar la comparacion en disputa, emparejando el par.

El defecto que motiva esto: con selection='impact' el motor puede llevar una
estrategia a 1500 evaluaciones mientras su rival de comparacion sigue en 15, y
justo ahi el posterior pareado deja de estar calibrado.  Medido en el benchmark
BR: en las tres corridas que respondieron mal, el par que decidio estaba 6.0x,
6.4x y 15.4x desbalanceado; en las correctas, 1.1x.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from t4exps import Engine, Strategy, best_strategy

INSTANCES = [f"i{j}" for j in range(120)]


def solver(instance, level=0.0, noise=0.0):
    """Determinista y con efecto de instancia: nivel + dificultad de la instancia."""
    j = int(instance[1:])
    return level + (j % 7) * 0.5 + noise * ((j % 3) - 1)


def sweep():
    """Tres comparaciones encadenadas; la ultima es apretada."""
    S = Strategy("s", solver, {"level": 0.0, "noise": 0.0})
    S = best_strategy(S, S.with_theta(level=2.0))     # clara
    S = best_strategy(S, S.with_theta(level=1.0))     # clara
    S = best_strategy(S, S.with_theta(level=2.02))    # apretada
    return S.theta["level"]


def _run(selection, **kw):
    eng = Engine(sweep, INSTANCES, selection=selection, n_jobs=1, nruns=5,
                 batch=5, nsims=120, seed=0, instance_order="file", **kw)
    res = eng.run()
    counts = {k: len(v) for k, v in eng.runner.evals.items() if v}
    return res, counts


def test_lucb_terminates_and_agrees_with_impact():
    a, _ = _run("impact")
    b, _ = _run("lucb")
    assert a.output == b.output == 2.02
    assert b.likelihood >= 0.0


def test_lucb_keeps_the_contested_pair_balanced():
    """Las dos estrategias mas evaluadas -- el par en disputa -- quedan parejas."""
    _, counts = _run("lucb")
    top = sorted(counts.values(), reverse=True)[:2]
    assert top[0] / top[1] <= 1.5, f"par en disputa desbalanceado: {top}"


def test_impact_is_unchanged():
    """El default sigue siendo 'impact': mismo resultado que antes del cambio."""
    res, _ = _run("impact")
    assert res.output == 2.02 and res.runs > 0


def test_rejects_unknown_selection():
    with pytest.raises(ValueError):
        Engine(sweep, INSTANCES, selection="ucb")
