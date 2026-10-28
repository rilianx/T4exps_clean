#!/usr/bin/env python3
"""¿Está bien calibrado el posterior, comparación por comparación?

El test de calibración mira el OUTPUT (una tupla de 17 decisiones): dice que algo
falla, no dónde.  Este mira cada comparación por separado.

Para cada corrida, en su punto de parada, se reconstruye el estado y se le pide al
estimador su distribución para la diferencia de TOTALES entre dos estrategias sobre
las 1500 instancias.  La verdad se conoce (oráculo).  Entonces

    z = (verdad - media del modelo) / sd del modelo

Si el posterior está bien calibrado, z ~ N(0,1) y sd(z) = 1.  sd(z) > 1 es
sobreconfianza: el modelo declara menos incertidumbre de la que realmente tiene.
"""
import argparse, collections, csv, glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from t4exps import Strategy, order_instances
from t4exps.engine import truncate_to_ratio
from t4exps.estimators import ESTIMATORS
from stage3_full import BIN

TPL = "{INSTANCE} --alpha={a} --beta={b} --gamma={g} -p {p} -t 30"
N = 1500


def key_of(theta):
    return Strategy("bsg", f"{BIN} {TPL}",
                    theta={k: float(v) for k, v in (kv.split("=") for kv in theta.split(";"))}).key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="stage3_calauto_o{o}_c0.98_evals.csv")
    ap.add_argument("--orders", default="1-16")
    ap.add_argument("--estimator", default="paired")
    ap.add_argument("--nsims", type=int, default=2000)
    ap.add_argument("--draw-depth-ratio", type=float, default=None)
    a = ap.parse_args()
    lo, hi = map(int, a.orders.split("-"))

    pool = [l.strip() for l in open(f"{HERE}/instances_abs.txt") if l.strip()]
    oracle = collections.defaultdict(dict)
    with open(f"{HERE}/oracle_extended.csv") as fh:
        for r in csv.DictReader(fh):
            if r["value"]:
                oracle[r["theta"]].setdefault(r["instance"], float(r["value"]))
    full = {t: v for t, v in oracle.items() if len(v) >= N}     # verdad disponible
    print(f"estrategias con las {N} instancias en el oráculo: {len(full)}")

    zs, rows = [], []
    for o in range(lo, hi + 1):
        f = os.path.join(HERE, a.pattern.format(o=o))
        if not os.path.exists(f):
            continue
        inst = order_instances(pool, "stratified", seed=o)
        seen = collections.defaultdict(dict)
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["value"]:
                    seen[r["theta"]][r["instance"]] = float(r["value"])
        evals = {}
        for th, d in seen.items():
            pref = []
            for pi in inst:
                if pi not in d:
                    break
                pref.append(d[pi])
            if len(pref) >= 2:
                evals[key_of(th)] = pref
        th_of = {key_of(th): th for th in seen}
        evals = truncate_to_ratio(evals, a.draw_depth_ratio)
        draws = ESTIMATORS[a.estimator]().draws(evals, N, a.nsims, np.random.default_rng(7))
        idx = {k: i for i, k in enumerate(draws.keys)}
        cand = [k for k in draws.keys if th_of[k] in full]
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                A, B = cand[i], cand[j]
                ta, tb = th_of[A], th_of[B]
                truth = sum(full[tb][pi] - full[ta][pi] for pi in inst)
                diff = draws.sums[idx[B]] - draws.sums[idx[A]]
                mu, sd = float(diff.mean()), float(diff.std())
                if sd <= 0:
                    continue
                z = (truth - mu) / sd
                zs.append(z)
                rows.append(dict(order=o, A=ta, B=tb, z=z, sd_model=sd,
                                 n_A=len(evals[A]), n_B=len(evals[B])))
    z = np.array(zs)
    print(f"\ncomparaciones evaluadas: {len(z)}  (de {hi-lo+1} órdenes)")
    print(f"  media de z   : {z.mean():+.3f}   (0 = sin sesgo)")
    print(f"  sd de z      : {z.std(ddof=1):.3f}   (1 = calibrado; >1 = SOBRECONFIANZA)")
    print(f"  |z| > 1.96   : {(np.abs(z) > 1.96).mean():.1%}   (esperado 5%)")
    print(f"  |z| > 2.58   : {(np.abs(z) > 2.58).mean():.1%}   (esperado 1%)")
    print(f"  factor de subestimación de la sd: {z.std(ddof=1):.2f}x")
    json.dump(dict(estimator=a.estimator, n=len(z), mean_z=float(z.mean()),
                   sd_z=float(z.std(ddof=1)), frac_gt196=float((np.abs(z) > 1.96).mean()),
                   rows=rows), open(f"{HERE}/posterior_calibration_{a.estimator}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
