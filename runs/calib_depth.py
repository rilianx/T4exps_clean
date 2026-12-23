"""Calibracion de `paired` y del posterior exacto con profundidades desiguales, sobre puntajes reales."""
import sys,csv,gzip,collections,numpy as np; from pathlib import Path
R=str(Path(__file__).resolve().parents[1])+"/"; sys.path[:0]=[R,R+"runs"]
from estimator_exact import Exact; from t4exps.estimators import PairedEstimatorK3; from t4exps import order_instances
Y=collections.defaultdict(dict)
for f in("exact_evals.csv","replay_evals.csv"):
    for r in csv.DictReader(gzip.open(R+"runs/data_amd1_repair_t5/"+f+".gz","rt")):
        if r["status"]=="ok": Y[r["theta"]].setdefault(r["instance"],float(r["value"]))
P=[l.strip() for l in open(R+"runs/instances_abs.txt") if l.strip()]; F=sorted(t for t in Y if len(Y[t])==1500); print(len(F),"estrategias completas")
def test(name,depth,reps=60):
    S={"actual":[],"exacto":[]}
    for q in range(reps):
        I=order_instances(P,"stratified",seed=5000+q); rng=np.random.default_rng(q); T=[F[i] for i in rng.permutation(len(F))]
        full={t:np.array([Y[t][i] for i in I]) for t in T}; D=depth(len(T),rng); ev={t:list(full[t][:d]) for t,d in zip(T,D)}
        g=int(np.argmax(D)); 
        for nm,E in(("actual",PairedEstimatorK3()),("exacto",Exact())):
            s=E.draws(ev,1500,400,np.random.default_rng(q)).sums
            for i in range(len(T)):
                if D[i]<D[g]/3 or (max(D)==min(D) and i!=g):
                    d=s[g]-s[i]; tr=full[T[g]].sum()-full[T[i]].sum(); p=(d>0).mean()
                    S[nm].append(((tr-d.mean())/d.std(),p,tr>0,(d.mean()-tr)/1500,d.std()/1500,q))
    print(name)
    for nm,v in S.items():
        a=np.array(v,float); sure=(a[:,1]>=.98)|(a[:,1]<=.02); bad=sure&((a[:,1]>.5)!=(a[:,2]>.5))
        print(f"  {nm:7} sd de z {a[:,0].std():.2f} (ideal 1)  error real {a[:,3].std():.4f} pp vs declarado {a[:,4].mean():.4f}  | seguros>=98%: {int(sure.sum())}/{len(a)}, equivocados {bad.sum()/max(sure.sum(),1):.1%}")
if __name__ == "__main__": test("todas a 60",lambda m,r:[60]*m)
if __name__ == "__main__": test("todas a 300",lambda m,r:[300]*m)
if __name__ == "__main__": test("4 a 600, resto a 15-45",lambda m,r:[600]*4+list(15*r.integers(1,4,m-4)))
if __name__ == "__main__": test("2 a 900, 2 a 600, resto a 15-90",lambda m,r:[900,900,600,600]+list(15*r.integers(1,7,m-4)))
if __name__ == "__main__": test("mitad a 600, mitad a 30",lambda m,r:[600]*(m//2)+[30]*(m-m//2))
