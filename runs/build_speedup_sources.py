#!/usr/bin/env python3
"""Dos fuentes de variacion del speedup, medidas por separado.

El estudio de variabilidad (runs/variability.json) varia la semilla Monte Carlo
sobre un orden de instancias FIJO.  Las replicas de calibracion varian el ORDEN.
Un usuario real enfrenta la segunda, no la primera.
"""
import glob, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
REF = [4.0, 2.0, 0.4, 0.01]
SEQ = 21000


def main():
    v = json.load(open(f"{HERE}/variability.json"))["engines"]["arreglado"]
    by_seed = sorted(v["speedups"])
    by_order = []
    for f in sorted(glob.glob(f"{HERE}/stage3_calauto_o*_c0.98_result.json")):
        d = json.load(open(f))
        by_order.append(dict(order=int(f.split("_o")[1].split("_")[0]),
                             runs=d["runs"], speedup=SEQ / d["runs"],
                             correct=d["output"] == REF))
    sp_o = sorted(x["speedup"] for x in by_order)
    def stats(xs):
        q = st.quantiles(xs, n=4)
        return dict(n=len(xs), min=min(xs), p25=q[0], median=st.median(xs), p75=q[2], max=max(xs),
                    ratio=max(xs) / min(xs), harmonic=len(xs) / sum(1 / x for x in xs))
    out = dict(sequential_runs=SEQ, confidence=0.98,
               by_mc_seed=stats(by_seed), by_instance_order=stats(sp_o),
               orders=sorted(by_order, key=lambda x: x["order"]))
    json.dump(out, open(f"{HERE}/speedup_sources.json", "w"), indent=1)
    for k in ("by_mc_seed", "by_instance_order"):
        s = out[k]
        print(f"{k:<20} n={s['n']:>2}  min {s['min']:.2f}x  mediana {s['median']:.2f}x  max {s['max']:.2f}x  "
              f"rango {s['ratio']:.2f}x  armonica {s['harmonic']:.2f}x")
    print("  por orden: " + "  ".join(f"o{x['order']}:{x['speedup']:.2f}x{'' if x['correct'] else '✗'}" for x in out["orders"]))


if __name__ == "__main__":
    main()
