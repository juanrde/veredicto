"""Laboratorio: once formas de sacar probabilidades de las cuotas, comparadas fuera de muestra.

Se elige en 2015-16 a 2018-19 y se prueba en 2019-20 a 2025-26 (Primera y Segunda).
Necesita Matches.csv de xgabora; escribe en /tmp/q. Resultado en reports/cuant_comparacion.json.
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
m=pd.read_csv('/home/claude/ext/xg/data/Matches.csv',low_memory=False)
m['d']=pd.to_datetime(m.MatchDate); m['s']=np.where(m.d.dt.month>=7,m.d.dt.year,m.d.dt.year-1)
EU=['SP1','SP2','E0','E1','I1','I2','D1','D2','F1','F2','N1','P1','B1']
o=['OddHome','OddDraw','OddAway']; mx=['MaxHome','MaxDraw','MaxAway']
m=m[m.Division.isin(EU)&(m.s>=2007)].dropna(subset=o+mx+['Over25','Under25','FTHome','HandiSize','HandiHome','HandiAway'])
m=m[(m[o+mx+['Over25','Under25','HandiHome','HandiAway']]>1).all(axis=1)].reset_index(drop=True)
y=np.where(m.FTHome>m.FTAway,0,np.where(m.FTHome==m.FTAway,1,2))
O=m[o].values; I=1/O; prop=I/I.sum(1,keepdims=True)
def power(I):
    lo=np.ones(len(I))*.5; hi=np.ones(len(I))*2.
    for _ in range(50):
        k=(lo+hi)/2; big=(I**k[:,None]).sum(1)>1; lo=np.where(big,k,lo); hi=np.where(big,hi,k)
    q=I**k[:,None]; return q/q.sum(1,keepdims=True)
def shin(I):
    B=I.sum(1,keepdims=True); lo=np.zeros((len(I),1)); hi=np.full((len(I),1),.4)
    f=lambda z:(np.sqrt(z*z+4*(1-z)*I*I/B)-z)/(2*(1-z))
    for _ in range(50):
        z=(lo+hi)/2; big=f(z).sum(1,keepdims=True)>1; lo=np.where(big,z,lo); hi=np.where(big,hi,z)
    q=f(z); return q/q.sum(1,keepdims=True)
pw,sh=power(I),shin(I); M=1/m[mx].values; mp=power(M) 
ou=(1/m.Over25)/(1/m.Over25+1/m.Under25); ah=(1/m.HandiHome)/(1/m.HandiHome+1/m.HandiAway)
lr=lambda p:np.c_[np.log(p[:,0]/p[:,1]),np.log(p[:,2]/p[:,1])]
elo=((m.HomeElo-m.AwayElo)/100).fillna(0).values
form=(m.Form5Home-m.Form5Away).fillna(0).values
X1=np.c_[lr(pw),lr(mp)]
X2=np.c_[X1,ou,m.HandiSize,ah-.5]
X3=np.c_[X2,elo,form]; X3b=np.c_[X3,X3[:,0]*ou,(lr(pw)[:,0]-lr(pw)[:,1])**2]
es=m.Division.isin(['SP1','SP2']).values; s=m.s.values
ll=lambda p,k:-np.log(p[k,y[k]])
V=es&(s>=2015)&(s<=2018); T=es&(s>=2019)&(s<=2025)
P={'prop':prop,'power':pw,'shin':sh,'power_max':mp}
def wf(mk,X,seasons=range(2015,2026),onlyes=False):
    Q=np.full((len(y),3),np.nan)
    for ss in seasons:
        tr=(s<ss)&(s>=ss-10)&(es if onlyes else True); te=s==ss
        Q[te]=mk().fit(X[tr],y[tr]).predict_proba(X[te])
    return Q
L=lambda C:lambda:make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1000))
H=lambda:HGB(learning_rate=.03,max_iter=150,max_leaf_nodes=8,min_samples_leaf=400,l2_regularization=10)
for n,X in (('odds',X1),('odds+ou+ah',X2),('+elo+forma',X3),('+interac',X3b)): P['logit '+n]=wf(L(.1),X)
P['logit ES odds+ou+ah']=wf(L(.02),X2,onlyes=True)
P['boosting todo']=wf(H,X3)
g=lambda *k:(lambda q:q/q.sum(1,keepdims=True))(np.exp(np.mean([np.log(P[i]) for i in k],0)))
P['mezcla power+logit+boost']=g('power','logit odds+ou+ah','boosting todo')
print(len(y),V.sum(),T.sum()); rng=np.random.default_rng(1)
print(f"{'':28}{'valid':>8}{'test':>8}  dif test vs prop [95%]      SP1     SP2   aciertos/14")
for n,p in P.items():
    d=ll(p,T)-ll(prop,T); b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(1500)]
    print(f"{n:28}{ll(p,V).mean():8.4f}{ll(p,T).mean():8.4f}  {d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}] "
     +" ".join(f"{ll(p,T&(m.Division==dv).values).mean():.4f}" for dv in('SP1','SP2'))+f"  {14*(p[T].argmax(1)==y[T]).mean():.2f}")
# ---- quinielas históricas: 9 de Primera + 5 de Segunda del mismo fin de semana, modelo elegido en validación sin datos externos
Q=P['logit odds']; w=m.d.dt.to_period('W-MON'); rg=np.random.default_rng(7); f=open('/tmp/q/hist.txt','w'); k=0
for _,g0 in m[T].groupby(w[T]):
    a=g0.index[g0.Division=='SP1']; b=g0.index[g0.Division=='SP2']
    if len(a)<9 or len(b)<5: continue
    i=np.r_[rg.choice(a,9,False),rg.choice(b,5,False)]; k+=1
    f.write(' '.join(f'{v:.6f}' for v in Q[i].ravel())+' '+''.join(map(str,y[i]))+'\n')
f.close(); print('quinielas históricas',k)
# modelo final con todo lo anterior a hoy
tr=(s>=2016); md=L(.1)().fit(X1[tr],y[tr]); sc,lg=md[0],md[1]
import json; A=lg.coef_/sc.scale_; json.dump({"coef":A.tolist(),"intercept":(lg.intercept_-A@sc.mean_).tolist(),"n_train":int(tr.sum()),"desde":2016,"hasta":str(m.d.max().date()),"ligas":EU,
 "entradas":["ln(p1/pX) cuota media","ln(p2/pX) cuota media","ln(p1/pX) mejor cuota","ln(p2/pX) mejor cuota"],"margen":"método de la potencia"},open('/tmp/q/cuant.json','w'),indent=1)
json.dump({n:{"valid":float(ll(p,V).mean()),"test":float(ll(p,T).mean()),"aciertos_de_14":float(14*(p[T].argmax(1)==y[T]).mean())} for n,p in P.items()},open('/tmp/q/quant_res.json','w'),indent=1,ensure_ascii=False)
