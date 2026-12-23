import json,math
src=open(__file__.replace("cierre.py","carrera_simple.py")).read().split('ORD={o:')[0]; exec(src)
D=R+"runs/data_amd1_repair_t5/"; ORD={o:order_instances(P,"stratified",seed=o) for o in range(1,201)}
B={a:[json.load(open(D+f"replay_{a}_o{o}.json")) for o in range(1,17)] for a in("base","lucb","basex","lucbx")}
def sign(w,n): k=min(w,n-w); return min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
bx=np.array([r["runs"] for r in B["basex"]])
print("basex: mediana",np.median(bx),"media",bx.mean())
for a,b in(("basex","base"),("lucbx","lucb"),("lucbx","basex")):
    x,y=[np.array([r["runs"] for r in B[k]]) for k in(a,b)]; print(a,"/",b,"razon mediana %.2f"%np.median(x/y),"mas barato en",int((x<y).sum()),"p signos %.3f"%sign(int((x<y).sum()),16))
for z in(3.,2.5):
    q=[race(z)(ORD[o]) for o in range(1,17)]; c=np.array([n for _,n in q])
    print(f"carrera z={z}: exactas {sum(s==REF for s,_ in q)}/16  mediana {np.median(c)} media {c.mean():.0f}  | basex/carrera: medianas {np.median(bx)/np.median(c):.2f}, medias {bx.mean()/c.mean():.2f}, razon mediana {np.median(bx/c):.2f}, basex mas barato en {int((bx<c).sum())}/16 p={sign(int((bx<c).sum()),16):.3f}")
    print("   ",[(o,int(a),int(b),"" if s==REF else s) for o,a,b,(s,_) in zip(range(1,17),bx,c,q)])
    ok=t=m=0
    for o in ORD:
        try: s,_=race(z)(ORD[o]); t+=1; ok+=s==REF
        except Miss: m+=1
    print("    200 ordenes:",ok,"exactas de",t,"; sin datos",m)
