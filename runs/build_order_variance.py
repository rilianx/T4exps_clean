#!/usr/bin/env python3
"""¿Cuánto ayuda la estratificación, y cuánto queda irreducible?

La dificultad de una instancia está OCULTA al framework: sólo se conoce tras
evaluarla, así que no se puede estratificar por dificultad sin gastar el
presupuesto que se quiere ahorrar.  Lo único que el framework elige es el
ORDENAMIENTO.  Este script mide, sobre el oráculo y sin gastar solver, el sesgo
y la varianza de la media del prefijo para la comparación decisiva, bajo los dos
ordenamientos disponibles.
"""
import collections, csv, json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from t4exps import order_instances

A = "a=4.0;b=2.0;g=0.3;p=0.01"
B = "a=4.0;b=2.0;g=0.4;p=0.01"
TOL = 0.0116
NSEEDS = 200


def main():
    pool = [l.strip() for l in open(f"{HERE}/instances_abs.txt") if l.strip()]
    vals = collections.defaultdict(dict)
    with open(f"{HERE}/oracle_extended.csv") as fh:
        for r in csv.DictReader(fh):
            if r["value"]:
                vals[r["theta"]].setdefault(r["instance"], float(r["value"]))
    d_all = {pi: vals[B][pi] - vals[A][pi] for pi in vals[A].keys() & vals[B].keys()}
    truth, sd = st.mean(d_all.values()), st.stdev(d_all.values())
    out = dict(comparison="gamma 0.4 - 0.3", n_instances=len(d_all), truth=truth, sd=sd,
               tolerance=TOL, seeds=NSEEDS, cells=[])
    print(f"{A} vs {B}: verdad {truth:+.4f} pp, sd {sd:.4f}, n {len(d_all)}\n")
    print(f"{'orden':<12} {'N':>5} {'sesgo':>9} {'sd obs':>9} {'sd iid':>8} {'ratio':>6} {'P(signo malo)':>14}")
    for how in ("stratified", "shuffle"):
        for N in (65, 158, 300, 600):
            ms = []
            for seed in range(NSEEDS):
                pref = [d_all[pi] for pi in order_instances(pool, how, seed=seed) if pi in d_all][:N]
                if len(pref) == N:
                    ms.append(st.mean(pref))
            if not ms:
                continue
            theo = sd / N ** 0.5
            cell = dict(order=how, N=N, bias=st.mean(ms) - truth, sd_obs=st.stdev(ms),
                        sd_iid=theo, ratio=st.stdev(ms) / theo,
                        p_wrong=sum(1 for m in ms if m <= TOL) / len(ms))
            out["cells"].append(cell)
            print(f"{how:<12} {N:>5} {cell['bias']:>+9.4f} {cell['sd_obs']:>9.4f} {theo:>8.4f} "
                  f"{cell['ratio']:>6.2f} {cell['p_wrong']:>14.2f}")
    json.dump(out, open(f"{HERE}/order_variance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
