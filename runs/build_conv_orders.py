#!/usr/bin/env python3
"""Trayectorias de convergencia por ORDEN de instancias (no por semilla MC).

El grafico de convergencia existente varia la semilla Monte Carlo sobre un orden
fijo; este varia el orden, que es la fuente de dispersion que enfrenta un usuario
con un benchmark.  Una linea por orden, a un umbral dado.
"""
import glob, json, os, re, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REF = [4.0, 2.0, 0.4, 0.01]
SEQ = 21000
LEVEL = sys.argv[1] if len(sys.argv) > 1 else "0.98"


def main():
    runs = []
    for f in sorted(glob.glob(f"{HERE}/stage3_calauto_o*_c{LEVEL}_result.json")):
        o = int(re.search(r"_o(\d+)_c", f).group(1))
        d = json.load(open(f))
        h = d["history"]
        step = max(1, len(h) // 140)                  # submuestreo para el grafico
        runs.append(dict(order=o, runs=d["runs"], speedup=SEQ / d["runs"],
                         L=d["likelihood"], correct=d["output"] == REF,
                         output=d["output"], misses=d.get("misses", 0),
                         zeros=sum(1 for x in h if x[1] == 0),
                         history=[[x[0], x[1]] for x in h[::step]] + [[h[-1][0], h[-1][1]]]))
    runs.sort(key=lambda r: r["order"])
    out = dict(level=float(LEVEL), sequential_runs=SEQ, ref=REF, n=len(runs), runs=runs)
    if runs:
        sp = [r["speedup"] for r in runs]
        out["summary"] = dict(correct=sum(r["correct"] for r in runs),
                              median_speedup=st.median(sp), min=min(sp), max=max(sp),
                              harmonic=len(sp) / sum(1 / x for x in sp))
    json.dump(out, open(f"{HERE}/conv_orders_{LEVEL}.json", "w"), indent=1)
    print(f"nivel {LEVEL}: {len(runs)} ordenes, {out.get('summary',{}).get('correct','-')} correctas")
    for r in runs:
        print(f"  o{r['order']:<3} {r['runs']:>6} runs {r['speedup']:>5.2f}x  L {r['L']:.3f}  "
              f"{len(r['history']):>4} pts  L=0 en {r['zeros']:>3}  {'✓' if r['correct'] else '✗'}")


if __name__ == "__main__":
    main()
