"""Hyperparameter check for the Tox21 RF on an inner scaffold split of train only. Result: best +0.004 mean AUC, inside noise; shipped model unchanged. Run: python scripts/tune_tox21.py"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, itertools
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from src import models as M
from src.features import featurize
from src.splits import scaffold_split
from src.standardize import standardize
raw=pd.read_csv("data/tox21.csv.gz"); mols=[];keep=[]
for i,s in enumerate(raw.smiles):
    m,_=standardize(s)
    if m is not None: mols.append(m);keep.append(i)
tox=raw.iloc[keep].reset_index(drop=True); X=np.array([featurize(m) for m in mols])
tr,te=scaffold_split(mols)
itr,iva=scaffold_split([mols[i] for i in tr],test_frac=0.2); itr,iva=tr[itr],tr[iva]
def score(mk,a,b):
    r=[]
    for A in M.TOX_ASSAYS:
        yy=tox[A].values; ma=a[~np.isnan(yy[a])]; mb=b[~np.isnan(yy[b])]
        p=mk().fit(X[ma],yy[ma].astype(int)).predict_proba(X[mb])[:,1]; r.append(roc_auc_score(yy[mb],p))
    return np.mean(r)
cfgs={"current d12 l5 sqrt":lambda:RandomForestClassifier(100,max_depth=12,min_samples_leaf=5,class_weight="balanced",n_jobs=-1,random_state=0),
"d12 l3 sqrt 300t":lambda:RandomForestClassifier(300,max_depth=12,min_samples_leaf=3,class_weight="balanced",n_jobs=-1,random_state=0),
"d20 l3 sqrt":lambda:RandomForestClassifier(100,max_depth=20,min_samples_leaf=3,class_weight="balanced",n_jobs=-1,random_state=0),
"d12 l5 mf0.1":lambda:RandomForestClassifier(100,max_depth=12,min_samples_leaf=5,max_features=0.1,class_weight="balanced_subsample",n_jobs=-1,random_state=0),
"d12 l5 300t":lambda:RandomForestClassifier(300,max_depth=12,min_samples_leaf=5,class_weight="balanced",n_jobs=-1,random_state=0),
"ET d12 l5":lambda:ExtraTreesClassifier(300,max_depth=12,min_samples_leaf=5,class_weight="balanced",n_jobs=-1,random_state=0)}
for n,mk in cfgs.items(): print(n,"inner",round(score(mk,itr,iva),4),flush=True)
