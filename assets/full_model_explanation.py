"""Training-ranked top eight variables: stratified bootstrap permutation importance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from full_csv_analysis import EXCLUDE, fig, save
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
def run():
    raw=pd.read_csv(P/'data/icu_first24hours.csv');ix=pd.read_csv(P/'results/full_predictions_private.csv').source_row_index.to_numpy()
    x=raw.drop(columns=EXCLUDE).select_dtypes(include='number').replace([np.inf,-np.inf],np.nan);x.loc[x.age_month<0,'age_month']=np.nan;x.loc[x.weight_kg<=0,'weight_kg']=np.nan
    x=x.iloc[ix].reset_index(drop=True);y=raw.HOSPITAL_EXPIRE_FLAG.iloc[ix].to_numpy();m=joblib.load(P/'models/full_RF_missing.joblib')
    ranks=pd.read_csv(P/'tables/full_RF_importance.csv');names=[]
    for c in ranks.feature:
        c=c.removeprefix('missingindicator_')
        if c in x and c not in names:names.append(c)
        if len(names)==8:break
    rng=np.random.RandomState(42);pools=[np.flatnonzero(y==v) for v in [0,1]];draws=[np.concatenate([rng.choice(v,len(v),replace=True) for v in pools]) for _ in range(100)]
    baseline=[roc_auc_score(y[k],m.predict_proba(x.iloc[k])[:,1]) for k in draws];rows=[]
    for c in names:
        vals=[]
        for k,b in zip(draws,baseline):
            z=x.iloc[k].copy();z[c]=rng.permutation(z[c].to_numpy());vals.append(b-roc_auc_score(y[k],m.predict_proba(z)[:,1]))
        z=x.copy();z[c]=np.random.RandomState(42).permutation(z[c].to_numpy());estimate=roc_auc_score(y,m.predict_proba(x)[:,1])-roc_auc_score(y,m.predict_proba(z)[:,1]);lo,hi=np.percentile(vals,[2.5,97.5]);rows.append(dict(feature=c,AUROC_drop=estimate,low=lo,high=hi,bootstrap_repeats=100));print('permutation',c,flush=True)
    d=pd.DataFrame(rows).sort_values('AUROC_drop',ascending=False);save(d,'RF_permutation')
    z=d.iloc[::-1];plt.figure(figsize=(7,4.5));plt.hlines(range(len(z)),z.low,z.high,color='#147d64');plt.scatter(z.AUROC_drop,range(len(z)),color='#147d64');plt.yticks(range(len(z)),z.feature,fontsize=9);plt.axvline(0,color='gray',ls='--');plt.xlabel('置换后 AUROC 下降：点估计与 bootstrap 95% 区间');fig('permutation')
if __name__=='__main__':run()
