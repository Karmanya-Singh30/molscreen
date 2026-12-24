"""Hyperparameter check for the ESOL RF: tuned only on train (5-fold scaffold-grouped CV), test touched only to report. Result: gain ~0.01 RMSE, inside noise; shipped model unchanged. Run: python scripts/tune_esol.py"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, itertools
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from src import models as M
from src.features import featurize
from src.splits import scaffold, scaffold_split
from src.standardize import standardize
def load(path):
    raw=pd.read_csv(path); mols=[];keep=[]
    for i,s in enumerate(raw.smiles):
        m,_=standardize(s)
        if m is not None: mols.append(m);keep.append(i)
    return mols, raw.iloc[keep].reset_index(drop=True)
mols,df=load("data/delaney-processed.csv"); y=df["measured log solubility in mols per litre"].values
X=np.array([featurize(m) for m in mols]); tr,te=scaffold_split(mols)
g=np.array([scaffold(mols[i]) or f"acyc{i%5}" for i in tr])
print("ESOL inner scaffold-CV on train only")
res=[]
for mf,msl in itertools.product(["sqrt",0.33,0.6,1.0],[1,2,3]):
    r=[]
    for a,b in GroupKFold(5).split(tr,groups=g):
        p=RandomForestRegressor(300,max_features=mf,min_samples_leaf=msl,n_jobs=-1,random_state=0).fit(X[tr[a]],y[tr[a]]).predict(X[tr[b]])
        r.append(M.rmse(y[tr[b]],p))
    res.append((np.mean(r),mf,msl)); print(mf,msl,round(np.mean(r),3),flush=True)
best=min(res); print("best",best)
for mf,msl in [(1.0,1),best[1:]]:
    p=RandomForestRegressor(300,max_features=mf,min_samples_leaf=msl,n_jobs=-1,random_state=0).fit(X[tr],y[tr]).predict(X[te]); print("test",mf,msl,round(M.rmse(y[te],p),3))
