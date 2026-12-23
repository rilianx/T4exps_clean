import sys,csv,gzip,collections,numpy as np,json
from pathlib import Path
R=str(Path(__file__).resolve().parents[1])+"/"; sys.path[:0]=[R]
from t4exps import order_instances
Y=collections.defaultdict(dict)
for f in("exact_evals.csv","replay_evals.csv"):
    for r in csv.DictReader(gzip.open(R+"runs/data_amd1_repair_t5/"+f+".gz","rt")):
        if r["status"]=="ok": Y[r["theta"]].setdefault(r["instance"],float(r["value"]))
P=[l.strip() for l in open(R+"runs/instances_abs.txt") if l.strip()]
G=[("a",[0.,1.,2.,4.,8.]),("b",[.5,1.,2.,4.]),("g",[.1,.2,.3,.4]),("p",[.01,.02,.03,.04])]
TH=lambda t:";".join(f"{k}={v}" for k,v in zip("abgp",t)); REF=(4.,2.,.4,.01); mr=np.mean(list(Y[TH(REF)].values()))
def loss(t):
    v=Y[TH(t)]; c=[(Y[TH(REF)][i]-x) for i,x in v.items()]; return (np.mean(c),len(c))
class Miss(Exception): pass
def vec(t,I,n):
    y=Y[TH(t)]
    try: return np.array([y[i] for i in I[:n]])
    except KeyError: raise Miss
def climb(cmp):
    s=(0.,.5,.1,.01)
    for j,(k,V) in enumerate(G):
        for v in V:
            t=s[:j]+(v,)+s[j+1:]
            if t!=s: s=cmp(s,t)
    return s
def fixed(n):
    def run(I):
        s=climb(lambda s,t: s if vec(s,I,n).mean()-vec(t,I,n).mean()>=-.008 else t); return s,14*n
    return run
def race(zc,n0=30,step=30):
    def run(I):
        cnt={}
        def cmp(s,t):
            n=n0
            while True:
                d=vec(t,I,n)-vec(s,I,n)-.008; cnt[s]=max(cnt.get(s,0),n); cnt[t]=max(cnt.get(t,0),n)
                se=d.std(ddof=1)*np.sqrt((1500-n)/1500/n)
                if n>=1500 or abs(d.mean())>zc*se: return t if d.mean()>0 else s
                n=min(n+step,1500)
        s=climb(cmp); return s,sum(cnt.values())
    return run
def ev(name,run,orders):
    out=[];miss=0
    for o in orders:
        I=ORD[o]
        try: out.append(run(I))
        except Miss: miss+=1
    ok=np.mean([s==REF for s,_ in out]); L=np.array([loss(s)[0] for s,_ in out]); r=[c for _,c in out]
    print(f"{name:28} n={len(out)} sin datos={miss}  exactas {ok:.0%}  dentro tol {np.mean(L<=.008):.0%}  perdida media {L.mean():.4f} max {L.max():.3f}  ejecuciones mediana {np.median(r):.0f} media {np.mean(r):.0f}")
ORD={o:order_instances(P,"stratified",seed=o) for o in range(1,201)}
for label,O in(("ordenes 1-16",range(1,17)),("ordenes 1-200",range(1,201))):
    print("==",label)
    for n in(100,200,300,400,533,703,1000): ev(f"N fijo {n}",fixed(n),O)
    for z in(2.,2.5,3.,3.5): ev(f"carrera simple z={z}",race(z),O)
