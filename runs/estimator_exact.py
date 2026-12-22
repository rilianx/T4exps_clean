"""Posterior exacto del modelo aditivo: candidato a reemplazar a `paired` (ver PLAN.md, D6)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from t4exps.estimators import Draws, IndependentEstimator, PairedEstimatorK3
class Exact(PairedEstimatorK3):
    """Posterior exacto de y = mu_s + b_j + e, mu plano, b~N(0,s_b2). Varianzas: ANOVA con ajuste iterado."""
    def draws(self, evals, n, nsims, rng):
        keys=list(evals); m=len(keys); X=np.full((m,n),np.nan)
        if m<2 or min(map(len,evals.values()))<2: return IndependentEstimator().draws(evals,n,nsims,rng)   # igual que paired
        for i,k in enumerate(keys): X[i,:len(evals[k])]=evals[k]
        O=np.isfinite(X); Y=np.where(O,X,0.); k=O.sum(0); c=O.sum(1); J=k>0
        # minimos cuadrados de dos vias: la diferencia real con "paired"
        W=O[:,J].astype(float); kk=k[J]; Z=Y[:,J]
        L=np.diag(c.astype(float))-(W/kk)@W.T; r=Z.sum(1)-(W/kk)@Z.sum(0)
        a=np.linalg.lstsq(L,r,rcond=None)[0]; b=(Z-W*a[:,None]).sum(0)/kk
        res=(Z-W*(a[:,None]+b)); df=max(W.sum()-m-J.sum()+1,1); se2=max((res**2).sum()/df,1e-12)
        w1=kk>=1; sb2=max(b.var(ddof=1)-se2*np.mean(1/kk),1e-6)
        # mu | y
        w=sb2/(se2+kk*sb2); P=(np.diag(c.astype(float))-(W*w)@W.T)/se2; h=(Z.sum(1)-(W*w)@Z.sum(0))/se2
        C=np.linalg.inv(P); mu=rng.multivariate_normal(C@h,C,size=nsims,method="cholesky").T   # m x nsims
        v=1/(1/sb2+kk/se2); B=np.empty((n,nsims))
        B[J]=v[:,None]*(Z.sum(0)[:,None]-W.T@mu)/se2+np.sqrt(v)[:,None]*rng.standard_normal((J.sum(),nsims))
        B[~J]=np.sqrt(sb2)*rng.standard_normal(((~J).sum(),nsims))
        rem=n-c; out=Y.sum(1)[:,None]+mu*rem[:,None]+(~O).astype(float)@B+np.sqrt(se2*rem)[:,None]*rng.standard_normal((m,nsims))
        return Draws(keys,out)
