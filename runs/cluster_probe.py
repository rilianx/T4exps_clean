#!/usr/bin/env python3
"""Prueba de equivalencia de una maquina nueva (cluster) contra el oraculo.

BSG_CLP es anytime con corte por reloj: en otra CPU puede devolver otro valor.
Antes de dejar que un cluster pague los cache miss de los replays, se reevaluan
pares que YA estan en oracle_extended.csv y se comparan.

    python runs/cluster_probe.py run --jobs 2 [--shard 0/4] [--bin ...] [--inst-dir ...]
    python runs/cluster_probe.py report

Muestra: 100 instancias estratificadas x las dos estrategias de la comparacion
decisiva (4.0, 2.0, g, 0.01) con g=0.3 y g=0.4 -> 200 pares, ~100 min de CPU.
Se reanuda solo: los pares ya medidos no se repiten.  --jobs tiene que ser la
carga por nodo que se va a usar despues en los replays.

Linea base: 28 765 pares reevaluados en el Xeon entre corridas distintas
(CSV stage3_*): cambia el 4.3%, sesgo medio +0.001 pp, sd 0.048 pp, max 0.97 pp.
"""
import argparse, csv, glob, hashlib, math, os, platform, shlex, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t4exps import default_family, order_instances

BIN = "/home/iaraya/T4exps/bsg_algo/BSG_CLP"
BASE_FRAC, BASE_SD = 0.043, 0.048
GAMMAS = ("0.3", "0.4")
OUT = str(ROOT / "runs" / "cluster_probe{}.csv")
FIELDS = ["theta", "instance", "oracle", "value", "seconds", "host", "status"]


def theta(g): return f"a=4.0;b=2.0;g={g};p=0.01"


def cpu():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or "?"


def rows_done():
    done = {}
    for f in sorted(glob.glob(OUT.format("*"))):
        for r in csv.DictReader(open(f, newline="")):
            if r["status"] == "ok":
                done[r["theta"], r["instance"]] = r
    return done


def run(a):
    pool = [l.strip() for l in open(ROOT / "runs" / "instances_abs.txt") if l.strip()]
    inst = order_instances(pool, "stratified", seed=0)[: a.n]
    oracle = {(r["theta"], r["instance"]): r["value"]
              for r in csv.DictReader(open(ROOT / "runs" / "oracle_extended.csv", newline=""))}
    pairs = [(g, pi) for pi in inst for g in GAMMAS]
    missing = [x for x in pairs if (theta(x[0]), x[1]) not in oracle]
    assert not missing, f"{len(missing)} pares no estan en el oraculo"
    i, k = map(int, a.shard.split("/"))
    done = rows_done()
    todo = [x for j, x in enumerate(pairs) if j % k == i and (theta(x[0]), x[1]) not in done]
    md5 = hashlib.md5(open(a.bin, "rb").read()).hexdigest()
    host = platform.node()
    print(f"host={host}  cpu={cpu()}  nucleos={os.cpu_count()}  bin md5={md5}\n"
          f"shard {a.shard}: {len(todo)} pares por medir, jobs={a.jobs}", flush=True)
    path = OUT.format("" if k == 1 else f"_s{i}of{k}")
    new, lock = not os.path.exists(path), threading.Lock()
    with open(path, "a", newline="", buffering=1) as fh:
        w = csv.writer(fh)
        if new: w.writerow(FIELDS)

        def one(x):
            g, pi = x
            real = pi
            if a.inst_dir:
                head, _, tail = pi.partition(" ")
                real = f"{os.path.join(a.inst_dir, os.path.basename(head))} {tail}"
            # mismo comando que stage3_full.make_experiment(30)
            cmd = f"{a.bin} {real} --alpha=4.0 --beta=2.0 --gamma={g} -p 0.01 -t 30"
            t0, value, status = time.time(), "", "ok"
            try:
                p = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=300)
                if p.returncode: status = f"exit {p.returncode}"
                else: value = f"{float(p.stdout.split()[-1]):.6f}"
            except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
                status = type(e).__name__
            with lock:
                w.writerow([theta(g), pi, oracle[theta(g), pi], value, f"{time.time()-t0:.2f}", host, status])
            return status
        with ThreadPoolExecutor(a.jobs) as ex:
            st = list(ex.map(one, todo))
    bad = [s for s in st if s != "ok"]
    print(f"listo: {len(st)-len(bad)} ok, {len(bad)} con error {sorted(set(bad))}")
    sys.exit(bool(bad))


def report(a):
    R = rows_done()
    if len(R) < 2:
        sys.exit("sin datos")
    d = {k: float(r["value"]) - float(r["oracle"]) for k, r in R.items()}
    v, n = list(d.values()), len(d)
    ch, m, sd = sum(x != 0 for x in v), statistics.mean(v), statistics.stdev(v)
    sec = [float(r["seconds"]) for r in R.values()]
    print(f"pares {n}/{2*a.n}   hosts {sorted({r['host'] for r in R.values()})}")
    print(f"cambian {ch} ({ch/n:.1%}; Xeon 4.3%)   suben {sum(x>0 for x in v)}  bajan {sum(x<0 for x in v)}")
    print(f"sesgo {m:+.4f} pp (Xeon +0.001)   sd {sd:.4f} (Xeon {BASE_SD})   max |dif| {max(map(abs, v)):.3f}")
    print(f"segundos: mediana {statistics.median(sec):.1f}  max {max(sec):.1f}")
    shift = [d[theta("0.4"), pi] - d[theta("0.3"), pi] for (t, pi) in d
             if t == theta("0.3") and (theta("0.4"), pi) in d]
    if len(shift) > 1:
        print(f"corrimiento de g0.4-g0.3: {statistics.mean(shift):+.4f} pp en {len(shift)} instancias (la diferencia real es +0.024)")
    # Cotas a ~2 sd de lo que daria el propio Xeon con esta n.
    fmax = BASE_FRAC + 2 * math.sqrt(BASE_FRAC * (1 - BASE_FRAC) / n)
    mmax = 2 * BASE_SD / math.sqrt(n)
    smax = 2 * BASE_SD * math.sqrt(2) / math.sqrt(max(len(shift), 1))
    ok = ch / n <= fmax and abs(m) <= mmax and (not shift or abs(statistics.mean(shift)) <= smax)
    print(f"cotas: cambian <= {fmax:.1%}, |sesgo| <= {mmax:.4f}, |corrimiento| <= {smax:.4f}")
    print("PARCIAL: faltan pares, no decidir todavia" if n < 2 * a.n else
          "EQUIVALENTE al Xeon" if ok else "NO equivalente: revisar antes de mezclar con el oraculo")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("mode", choices=["run", "report"])
p.add_argument("--n", type=int, default=100, help="instancias (x2 estrategias)")
p.add_argument("--jobs", type=int, default=2)
p.add_argument("--shard", default="0/1", help="i/k: reparte los pares entre k trabajos")
p.add_argument("--bin", default=BIN)
p.add_argument("--inst-dir", default=None, help="carpeta de los BR*.txt si no es la del Xeon")
a = p.parse_args()
{"run": run, "report": report}[a.mode](a)
