#!/usr/bin/env python3
"""Barrido secuencial completo en amd1: referencia y oraculo base del cluster.

    python runs/amd1_sweep.py check  --jobs 15 ...   # ~7 min: jitter propio de amd1
    python runs/amd1_sweep.py sweep  --jobs 15 ...   # ~12 h: 14 estrategias x 1500
    python runs/amd1_sweep.py status                 # avance y medias

amd1 no es equivalente al Xeon (cluster_probe.py), asi que sus datos viven en
runs/amd1/ y NUNCA se mezclan con runs/stage3_* ni con oracle_extended.csv.

`sweep` se reanuda solo: relanzar el mismo comando salta lo ya medido.  Un
candado impide que dos procesos escriban a la vez.  Ninguna comparacion se
decide con pares faltantes: si algo falla dos veces, para y lo dice.
"""
import argparse, csv, fcntl, glob, hashlib, json, os, platform, shlex, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "runs"))
from t4exps import default_family, order_instances
from t4exps.core import Context, set_context
from monitor import FIELDS
from stage3_full import BIN, make_experiment

OUT = ROOT / "runs" / "amd1"
EVALS, CHECK, RESULT = OUT / "exact_evals.csv", OUT / "check_evals.csv", OUT / "exact_result.json"


def theta_of(s): return ";".join(f"{k}={v}" for k, v in sorted(s.theta.items()))


def load(path):
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path, newline="")):
            if r["status"] == "ok" and r["value"]:
                out.setdefault((r["theta"], r["instance"]), float(r["value"]))
    return out


def instances(limit=0):
    pool = [l.strip() for l in open(ROOT / "runs" / "instances_abs.txt") if l.strip()]
    inst = order_instances(pool, "stratified", seed=0)
    return inst[:limit] if limit else inst


class Solver:
    """Corre pares y los escribe a CSV con la instancia en su ruta canonica."""

    def __init__(self, a, path):
        self.a, self.done, self.lock, self.t0 = a, load(path), threading.Lock(), time.time()
        new = not path.exists()
        self.fh = open(path, "a", newline="", buffering=1)
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"otro proceso esta escribiendo {path}")
        self.w = csv.writer(self.fh)
        if new: self.w.writerow(FIELDS)

    def one(self, command, theta, pi):
        real = pi
        if self.a.inst_dir:
            head, _, tail = pi.partition(" ")
            real = f"{os.path.join(self.a.inst_dir, os.path.basename(head))} {tail}"
        cmd = command.replace(BIN, self.a.bin, 1).format(
            INSTANCE=real, **dict(x.split("=") for x in theta.split(";")))
        t0, value, status, detail = time.time(), None, "ok", ""
        try:
            p = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=300)
            if p.returncode: status, detail = "RUNERROR", f"exit {p.returncode}: {p.stderr[:150]}"
            else: value = float(p.stdout.split()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError, OSError) as e:
            status, detail = type(e).__name__, str(e)[:150]
        with self.lock:
            self.w.writerow([f"{time.time()-self.t0:.1f}", "bsg", theta, pi, default_family(pi),
                             "" if value is None else f"{value:.6f}", f"{time.time()-t0:.2f}", status, detail])
            if value is not None: self.done[theta, pi] = float(f"{value:.6f}")

    def run(self, command, pairs):
        for _ in range(2):                          # un reintento para fallos sueltos
            todo = [x for x in pairs if x not in self.done]
            if not todo: return
            with ThreadPoolExecutor(self.a.jobs) as ex:
                list(ex.map(lambda x: self.one(command, *x), todo))
        bad = [x for x in pairs if x not in self.done]
        if bad:
            sys.exit(f"PARADO: {len(bad)} pares fallaron dos veces, p.ej. {bad[0]}. Ver status != ok en el CSV.")


def banner(a):
    model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    print(f"host={platform.node()}  cpu={model}  md5={hashlib.md5(open(a.bin,'rb').read()).hexdigest()}  "
          f"jobs={a.jobs}  afinidad={sorted(os.sched_getaffinity(0))}", flush=True)


def check(a):
    """Repite los 200 pares de cluster_probe con la carga del barrido."""
    banner(a)
    old = {}
    for f in glob.glob(str(ROOT / "runs" / "cluster_probe_s*.csv")):
        for r in csv.DictReader(open(f, newline="")):
            if r["status"] == "ok": old[r["theta"], r["instance"]] = float(r["value"])
    CHECK.unlink(missing_ok=True)      # siempre se mide de nuevo
    sol = Solver(a, CHECK)
    command = make_command()
    sol.run(command, sorted(old))
    d = [sol.done[k] - v for k, v in old.items()]
    m, sd, ch = statistics.mean(d), statistics.stdev(d), sum(x != 0 for x in d)
    print(f"amd1 vs amd1, {len(d)} pares: cambian {ch} ({ch/len(d):.1%})  sesgo {m:+.4f} pp  sd {sd:.4f}  max {max(map(abs,d)):.3f}")
    ok = ch / len(d) <= 0.15 and abs(m) <= 0.015
    print("CHECK OK: lanzar sweep" if ok else "CHECK FALLA: la carga o la afinidad cambian el resultado; NO lanzar sweep")
    sys.exit(not ok)


def make_command():
    """El mismo template que usan los replays."""
    got = []
    class Peek:
        def ensure_minimum_data(self, s): got.append(s.command); raise StopIteration
    set_context(Context(mode="predict", engine=Peek()))
    try: make_experiment(30)()
    except StopIteration: pass
    finally: set_context(None)
    return got[0]


def sweep(a):
    banner(a)
    inst, sol = instances(a.limit), Solver(a, EVALS)
    path, log = [], []

    class Seq:
        n_instances, tolerance = len(inst), a.tolerance

        def ensure_minimum_data(self, s):
            th = theta_of(s)
            if th in path: return
            t0 = time.time()
            sol.run(s.command, [(th, pi) for pi in inst])
            path.append(th)
            print(f"  {len(path):>2}  {th}  media {self.mean(s):.4f}  ({(time.time()-t0)/60:.0f} min)", flush=True)

        def mean(self, s): return statistics.fmean(sol.done[theta_of(s), pi] for pi in inst)

        def compare_observed(self, s1, s2):
            if s1.key != s2.key:
                x = [sol.done[theta_of(s2), pi] - sol.done[theta_of(s1), pi] for pi in inst]
                log.append(dict(actual=theta_of(s1), retador=theta_of(s2), dif=statistics.fmean(x),
                                se=statistics.stdev(x) / len(x) ** .5, sd=statistics.stdev(x)))
            return s1 if self.mean(s1) - self.mean(s2) >= -self.tolerance else s2

    set_context(Context(mode="predict", engine=Seq()))
    try: out = make_experiment(30)()
    finally: set_context(None)
    RESULT.write_text(json.dumps(dict(output=list(out), n_instances=len(inst), tolerance=a.tolerance,
                                      path=path, comparisons=log), indent=1))
    print(f"\nREFERENCIA amd1: {out}   ({len(path)} estrategias x {len(inst)})")
    for c in log:
        print(f"  {c['retador']} vs {c['actual']}:  {c['dif']:+.4f} pp  ({c['dif']/c['se'] if c['se'] else 0:+.1f} SE)")


def status(a):
    done, n = {}, 0
    for (th, _), v in load(EVALS).items(): done.setdefault(th, []).append(v); n += 1
    bad = sum(r["status"] != "ok" for r in csv.DictReader(open(EVALS, newline=""))) if EVALS.exists() else 0
    print(f"{n}/21000 pares ({n/210:.0f}%), {bad} filas con error")
    for th, v in done.items(): print(f"  {len(v):>5}/1500  {th}  media {statistics.fmean(v):.4f}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("mode", choices=["check", "sweep", "status"])
p.add_argument("--jobs", type=int, default=15)
p.add_argument("--bin", default=BIN)
p.add_argument("--inst-dir", default=None)
p.add_argument("--tolerance", type=float, default=0.0116)
p.add_argument("--limit", type=int, default=0, help="solo para ensayos")
a = p.parse_args()
OUT.mkdir(exist_ok=True)
{"check": check, "sweep": sweep, "status": status}[a.mode](a)
