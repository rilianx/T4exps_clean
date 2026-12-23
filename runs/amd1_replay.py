#!/usr/bin/env python3
"""Base y LUCB en los 16 ordenes, sobre datos de amd1.

    python -u runs/amd1_replay.py run --jobs 15 --bin ... --inst-dir ...
    python runs/amd1_replay.py status
    python runs/amd1_replay.py report

Cada replica (brazo, orden) es un proceso que corre el Engine y toma los puntajes
de OUT (amd1_sweep.py).  Cuando a una le faltan pares, los pide y espera.  Cuando todas
esperan, o alguna lleva --patience segundos esperando, es el turno del solver: se
PAUSAN las replicas que sigan calculando y corren 15 solvers, un nucleo fisico
cada uno, igual que en el barrido.  Asi el calculo nunca compite con el solver, y
un par se mide una sola vez para todas.  El resultado no depende de los turnos:
cada replica es determinista dados los puntajes.

Se reanuda solo: relanzar el mismo comando salta las replicas terminadas y las
demas rehacen su trayectoria con lo ya medido.  No usa nada del Xeon.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"                                  # antes de importar numpy
import argparse, json, math, multiprocessing as mp, signal, statistics, sys, time, traceback
from multiprocessing.connection import wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "runs"))
from t4exps import Engine, order_instances
from t4exps.estimators import ESTIMATORS
from t4exps.runner import Runner
from amd1_sweep import EVALS, OUT, RESULT, T, Solver, banner, instances, load, make_command, theta_of
from estimator_exact import Exact
from stage3_full import BIN, make_experiment

REPLAY, LOGS = OUT / "replay_evals.csv", OUT / "logs"
# brazo -> (selection, estimator).  Los "x" usan el posterior exacto (D6 en PLAN.md)
ARMS = {"base": ("impact", "paired_k3"), "lucb": ("lucb", "paired_k3"),
        "basex": ("impact", "exact"), "lucbx": ("lucb", "exact")}
ESTIMATORS["exact"] = Exact


def result_path(arm, o): return OUT / f"replay_{arm}_o{o}.json"


def orders(txt):
    lo, _, hi = txt.partition("-")
    return range(int(lo), int(hi or lo) + 1)


class AskRunner(Runner):
    """Runner que no ejecuta: busca en la tabla y pide al padre lo que falta."""

    def __init__(self, instances, table, conn):
        super().__init__(instances)
        self.table, self.conn, self.asked = table, conn, 0

    def run(self, s, k):
        th, c = theta_of(s), self.count(s)
        todo = [(th, pi) for pi in self.instances[c:c + k]]
        missing = [x for x in todo if x not in self.table]
        if missing:
            self.asked += len(missing)
            self.conn.send(("need", missing))
            self.table.update(self.conn.recv())
        self.evals.setdefault(s.key, []).extend(self.table[x] for x in todo)
        self.total_runs += len(todo)
        return len(todo)


def replica(a, arm, o, table, conn):
    try:
        os.sched_setaffinity(0, a.cores)
        sys.stdout = open(LOGS / f"replay_{arm}_o{o}.log", "w", buffering=1)
        pool = [l.strip() for l in open(ROOT / "runs" / "instances_abs.txt") if l.strip()]
        inst = order_instances(pool, "stratified", seed=o)
        # Misma configuracion que calauto y lucb en el Xeon, salvo batch
        cfg = dict(estimator=ARMS[arm][1], honest_likelihood=True, impute_missing=True, impact_on="auto",
                   selection=ARMS[arm][0], confidence=a.confidence, tolerance=a.tolerance,
                   nsims=400, nruns=15, batch=a.batch, seed=100 + o)
        eng = Engine(make_experiment(T), inst, instance_order="file", verbose=True, **cfg)
        eng.runner = AskRunner(inst, table, conn)
        t0 = time.time()
        res = eng.run()
        out = dict(arm=arm, order=o, output=list(res.output), likelihood=res.likelihood, runs=res.runs,
                   sequential_runs=res.sequential_runs, speedup=res.speedup, wasted_runs=res.wasted_runs,
                   asked=eng.runner.asked, wall=time.time() - t0, config=cfg,
                   history=[[s.runs, s.likelihood, s.state_depth, s.alive, list(s.output)] for s in res.history])
        tmp = result_path(arm, o).with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1)); tmp.replace(result_path(arm, o))
        conn.send(("done", f"L={res.likelihood:.4f} runs={res.runs} output={res.output}"))
    except (EOFError, BrokenPipeError):
        pass                                             # el padre se fue
    except BaseException:
        conn.send(("error", traceback.format_exc()))


def run(a):
    if not RESULT.exists(): sys.exit(f"falta {RESULT}: primero tiene que terminar el barrido")
    if json.loads(RESULT.read_text())["tolerance"] != a.tolerance:
        sys.exit("la referencia se calculo con otra tolerance")
    LOGS.mkdir(exist_ok=True)
    banner(a)
    sol = Solver(a, REPLAY)                              # toma el candado
    table = {**sol.done, **load(EVALS)}
    sol.done = table
    command, ctx, live = make_command(), mp.get_context("fork"), {}
    for arm in a.arms.split(","):
        for o in orders(a.orders):
            if result_path(arm, o).exists(): continue
            mine, theirs = ctx.Pipe()
            proc = ctx.Process(target=replica, args=(a, arm, o, dict(table), theirs), daemon=True)
            proc.start(); theirs.close()
            live[mine] = (f"{arm}_o{o}", proc)
    print(f"{len(live)} replicas, {len(table)} pares conocidos", flush=True)
    waiting, failed, rnd, t0, solved, since = {}, [], 0, time.time(), 0, None
    while live:
        left = None if since is None else max(0.0, since + a.patience - time.time())
        for c in wait([c for c in live if c not in waiting], left):
            name = live[c][0]
            try: kind, body = c.recv()
            except EOFError: kind, body = "error", "el proceso murio"
            if kind == "need":
                if all(x in table for x in body): c.send({x: table[x] for x in body})
                else: waiting[c] = body; since = since or time.time()
                continue
            live.pop(c)
            print(f"  {kind:<5} {name}  {body}", flush=True)
            if kind == "error": failed.append(name)
        if waiting and (len(waiting) == len(live) or time.time() >= since + a.patience):
            rnd += 1
            pairs = sorted({x for b in waiting.values() for x in b if x not in table})
            t = time.time()
            busy = [live[c][1].pid for c in live if c not in waiting]
            for pid in busy: os.kill(pid, signal.SIGSTOP)
            try: sol.run(command, pairs)
            finally:
                for pid in busy: os.kill(pid, signal.SIGCONT)
            solved += len(pairs)
            print(f"  ronda {rnd}: {len(pairs)} pares en {time.time()-t:.0f}s  "
                  f"(total {solved}, {len(live)} replicas activas, {(time.time()-t0)/3600:.1f} h)", flush=True)
            for c, b in waiting.items(): c.send({x: table[x] for x in b})
            waiting, since = {}, None
    if failed: sys.exit(f"FALLARON: {failed}")
    # Para la perdida en pp: cada respuesta, medida en todas las instancias
    outs = {theta_of_output(json.loads(f.read_text())["output"]) for f in OUT.glob("replay_*_o*.json")}
    pairs = [(th, pi) for th in sorted(outs) for pi in instances() if (th, pi) not in table]
    print(f"completando {len(pairs)} pares de {len(outs)} respuestas", flush=True)
    sol.run(command, pairs)
    report(a)


def theta_of_output(out): return ";".join(f"{k}={v}" for k, v in zip("abgp", out))


def pbin(ps, k):
    """P(X <= k) de una Poisson-binomial."""
    d = [1.0]
    for p in ps: d = [(d[i] if i < len(d) else 0) * (1 - p) + (d[i - 1] * p if i else 0) for i in range(len(d) + 1)]
    return sum(d[:k + 1])


def report(a):
    ref = json.loads(RESULT.read_text())["output"]
    print(f"\nREFERENCIA amd1: {tuple(ref)}")
    table, inst, means = {**load(REPLAY), **load(EVALS)}, instances(), {}
    def loss(out):
        """pp que pierde la respuesta frente a la referencia en las 1500; nan si faltan pares."""
        for th in map(theta_of_output, (ref, out)):
            if th not in means:
                v = [table.get((th, pi), math.nan) for pi in inst]
                means[th] = sum(v) / len(v)
        return means[theta_of_output(ref)] - means[theta_of_output(out)]
    by = {}
    for arm in ARMS:
        R = by[arm] = {o: json.loads(result_path(arm, o).read_text()) for o in range(1, 17) if result_path(arm, o).exists()}
        if not R: continue
        n, ps, runs = len(R), [min(1.0, r["likelihood"]) for r in R.values()], [r["runs"] for r in R.values()]
        ok = sum(r["output"] == ref for r in R.values()); q, z = ok / n, 1.96
        c, h = (q + z*z/(2*n)) / (1 + z*z/n), z * math.sqrt(q*(1-q)/n + z*z/(4*n*n)) / (1 + z*z/n)
        print(f"{arm:<5} {ok}/{n} correctas  IC95 [{max(0, c-h):.2f}, {min(1, c+h):.2f}]  esperadas {sum(ps):.2f}  "
              f"P(X<=obs)={pbin(ps, ok):.4f}  ejecuciones: mediana {statistics.median(runs):.0f}, "
              f"{min(runs)}-{max(runs)}  speedup mediano {statistics.median(r['speedup'] for r in R.values()):.2f}x")
        ls = [loss(r["output"]) for r in R.values()]
        print(f"      perdida: media {statistics.fmean(ls):.4f} pp, maxima {max(ls):.4f} pp, "
              f"dentro de tolerance {sum(x <= a.tolerance for x in ls)}/{n}")
    print(f"\n{'orden':>5}" + "".join(f"{x:>42}" for x in by))
    for o in range(1, 17):
        cells = [f"{by[x][o]['runs']:>7} {'ok ' if by[x][o]['output'] == ref else 'MAL'} {str(tuple(by[x][o]['output'])):>21} {loss(by[x][o]['output']):+.4f}"
                 if o in by[x] else "-" for x in by]
        print(f"{o:>5}" + "".join(f"{x:>42}" for x in cells))


def status(a):
    for arm in ARMS:
        for o in range(1, 17):
            log = LOGS / f"replay_{arm}_o{o}.log"
            if result_path(arm, o).exists(): st = "lista"
            elif log.exists():
                st = next((l for l in reversed(log.read_text().splitlines()) if "runs] L=" in l), "partiendo")
            else: st = "-"
            print(f"  {arm}_o{o:<3} {st}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["run", "status", "report"])
    p.add_argument("--jobs", type=int, default=15)
    p.add_argument("--bin", default=BIN)
    p.add_argument("--inst-dir", default=None)
    p.add_argument("--arms", default="base,lucb")
    p.add_argument("--orders", default="1-16")
    p.add_argument("--patience", type=float, default=60, help="segundos de espera antes de pausar a las que calculan")
    p.add_argument("--batch", type=int, default=15)
    p.add_argument("--confidence", type=float, default=0.98)
    p.add_argument("--tolerance", type=float, default=0.008)
    a = p.parse_args()
    {"run": run, "status": status, "report": report}[a.mode](a)
