"""Fold-local GBM ranking and top-k balanced logistic regression, k=1..64."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'checks/gbm_plot_cache'))
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import hashlib,json,time,warnings
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED=42
PARAMS={'ranking':{'n_estimators':100,'max_depth':3,'min_samples_leaf':5,'learning_rate':0.1,'random_state':SEED},
        'evaluation':{'C':1.0,'class_weight':'balanced','solver':'liblinear','max_iter':3000,'intercept_scaling':100,'random_state':SEED},
        'maximum_k':64,'folds':5,'ddof':1}
EXCLUDE=['SUBJECT_ID','HADM_ID','ADMITTIME','HOSPITAL_EXPIRE_FLAG','is_early_death']

def evaluate_fold(fold,train,valid,x,y,columns):
    started=time.time()
    with threadpool_limits(limits=1):
        a=x[train];b=x[valid]
        keep=(np.mean(np.isnan(a),axis=0)<.9)
        # Equivalent to the main pipeline's nonmissing unique-value filter.
        for j in np.flatnonzero(keep):
            if np.unique(a[:,j][~np.isnan(a[:,j])]).size<=1:keep[j]=False
        names=np.asarray(columns)[keep]
        assert len(names)>=64
        imputer=SimpleImputer(strategy='median')
        a=imputer.fit_transform(a[:,keep]);b=imputer.transform(b[:,keep])
        print(f'Fold {fold} GBM ranking {a.shape[1]} retained features',flush=True)
        ranker=GradientBoostingClassifier(**PARAMS['ranking'])
        ranker.fit(a,y[train])
        # Stable descending sort gives deterministic ties.
        order=np.argsort(-ranker.feature_importances_,kind='stable')
        ranking=pd.DataFrame({'fold':fold,'rank':np.arange(1,len(order)+1),'feature':names[order],
                              'importance':ranker.feature_importances_[order]})
        scaler=StandardScaler();a=scaler.fit_transform(a);b=scaler.transform(b)
        rows=[]
        for k in range(1,65):
            chosen=order[:k]
            model=LogisticRegression(**PARAMS['evaluation'])
            model.fit(a[:,chosen],y[train])
            p=model.predict_proba(b[:,chosen])[:,1]
            rows.append(dict(fold=fold,k=k,AUROC=roc_auc_score(y[valid],p),AP=average_precision_score(y[valid],p),
                             Brier=brier_score_loss(y[valid],p),training_n=len(train),validation_n=len(valid),
                             validation_deaths=int(y[valid].sum()),retained_candidates=len(names)))
            if k%16==0:print(f'Fold {fold} completed k={k} in {time.time()-started:.1f}s',flush=True)
        return pd.DataFrame(rows),ranking

def render(curve):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':11})
    best=curve.loc[curve.AUROC_mean.idxmax()]
    fig,ax=plt.subplots(figsize=(6.8,3.8),layout='constrained')
    x=curve.k.to_numpy();mean=curve.AUROC_mean.to_numpy();sd=curve.AUROC_sd.to_numpy()
    ax.fill_between(x,np.clip(mean-sd,0,1),np.clip(mean+sd,0,1),color='#147d8d',alpha=.16,label='五折均值 ± 折间 SD')
    ax.plot(x,mean,color='#147d8d',lw=1.9,label='GBM 排序 + 平衡权重 LR')
    ax.scatter([best.k],[best.AUROC_mean],s=33,color='#a45e2b',zorder=3)
    ax.axvline(best.k,color='#a45e2b',ls='--',lw=.9)
    ax.text(.98,.04,f'描述性最高点 k={int(best.k)}，AUROC={best.AUROC_mean:.3f}',transform=ax.transAxes,ha='right',fontsize=10)
    ax.set(xlabel='保留特征数 k',ylabel='验证折 AUROC',xlim=(1,64),
           xticks=[1,8,16,24,32,40,48,56,64],
           ylim=(max(0,float(np.min(mean-sd))-.015),min(1,float(np.max(mean+sd))+.025)))
    ax.grid(axis='y',alpha=.17);ax.legend(loc='upper left',frameon=False,fontsize=9.5)
    for ext in ['pdf','png']:fig.savefig(ROOT/'figures'/f'full_gbm_topk_AUROC.{ext}',bbox_inches='tight',dpi=240)
    plt.close(fig)

def run():
    start=time.time()
    path=ROOT/'data/icu_first24hours.csv'
    raw=pd.read_csv(path);y=raw.HOSPITAL_EXPIRE_FLAG.astype(int)
    source=json.loads((ROOT/'results/full_summary.json').read_text())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==source['sha256']
    tr,te=train_test_split(np.arange(len(raw)),test_size=.2,stratify=y,random_state=SEED)
    saved=pd.read_csv(ROOT/'results/full_predictions_private.csv',usecols=['source_row_index'])
    assert np.array_equal(te,saved.source_row_index.to_numpy())
    # Do not compute any prediction or metric on the held-out test observations.
    x=raw.drop(columns=EXCLUDE).select_dtypes(include='number').replace([np.inf,-np.inf],np.nan)
    x.loc[x.age_month<0,'age_month']=np.nan
    x.loc[x.weight_kg<=0,'weight_kg']=np.nan
    columns=x.columns.tolist();train_x=x.iloc[tr].to_numpy(dtype=float);train_y=y.iloc[tr].to_numpy()
    splits=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(train_x,train_y))
    for name in ['tables','figures','results','checks']:(ROOT/name).mkdir(exist_ok=True)
    baseline_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'tables').glob('*.csv') if not p.name.startswith('full_gbm_topk')}
    print('Training-only top-k experiment',len(tr),'records',int(train_y.sum()),'deaths; test set untouched',flush=True)
    result=Parallel(n_jobs=5,backend='loky',max_nbytes='16M')(
        delayed(evaluate_fold)(fold+1,a,b,train_x,train_y,columns) for fold,(a,b) in enumerate(splits))
    folds=pd.concat([r[0] for r in result],ignore_index=True).sort_values(['k','fold'])
    rankings=pd.concat([r[1] for r in result],ignore_index=True)
    curve=folds.groupby('k').agg(AUROC_mean=('AUROC','mean'),AUROC_sd=('AUROC','std'),
                                AP_mean=('AP','mean'),AP_sd=('AP','std'),
                                Brier_mean=('Brier','mean'),Brier_sd=('Brier','std'),folds=('fold','size')).reset_index()
    assert len(curve)==64 and curve.folds.eq(5).all() and len(folds)==320
    best=curve.loc[curve.AUROC_mean.idxmax()]
    keys=sorted(set([1,4,8,16,32,64,int(best.k)]))
    tables={'folds':folds,'curve':curve,'rankings':rankings,'report':curve[curve.k.isin(keys)]}
    for name,df in tables.items():df.to_csv(ROOT/'tables'/f'full_gbm_topk_{name}.csv',index=False,encoding='utf-8-sig')
    render(curve)
    summary=dict(source=source['source'],sha256=digest,random_state=SEED,training_n=len(tr),training_deaths=int(train_y.sum()),
                 heldout_n=len(te),test_set_evaluated=False,main_models_modified=False,fold_local_ranking=True,
                 ranking_features_vary_by_fold=True,parameters=PARAMS,descriptive_peak_k=int(best.k),
                 descriptive_peak_AUROC=float(best.AUROC_mean),descriptive_peak_AUROC_sd=float(best.AUROC_sd),
                 k1_AUROC=float(curve.loc[curve.k==1,'AUROC_mean'].iloc[0]),
                 k64_AUROC=float(curve.loc[curve.k==64,'AUROC_mean'].iloc[0]),
                 elapsed_seconds=time.time()-start,
                 interval_interpretation='Fold standard deviation, not a confidence interval',
                 original_study_differences='Fold-local rankings; stratified seed-42 CV; fold-local median imputation and scaling; GBM max_depth=3 rather than 100; LR liblinear and intercept_scaling=100')
    (ROOT/'results/full_gbm_topk_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(hashlib.sha256((ROOT/'tables'/name).read_bytes()).hexdigest()==v for name,v in baseline_hashes.items())
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':run()
