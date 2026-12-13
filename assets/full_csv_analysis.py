"""Full author CSV analysis. Run python full_csv_analysis.py; no Excel input required."""
from pathlib import Path
import json, hashlib, warnings, os
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.special import logit
from scipy.stats import mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve, confusion_matrix
from statsmodels.stats.multitest import multipletests
import joblib

ROOT=Path(__file__).resolve().parent
TARGET='HOSPITAL_EXPIRE_FLAG'
SIX=['age_month','lab_5237_min','lab_5227_min','lab_5225_range','lab_5235_max','lab_5257_min']
EXCLUDE=['SUBJECT_ID','HADM_ID','ADMITTIME',TARGET,'is_early_death']
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})

class ObservedFilter(BaseEstimator,TransformerMixin):
    """Fit missingness/constant screening exclusively on the current training fold."""
    def fit(self,x,y=None):
        self.columns_=x.columns[(x.isna().mean()<.9)&(x.nunique(dropna=True)>1)].tolist()
        return self
    def transform(self,x):return x[self.columns_]

def save(df,name):
    df.to_csv(ROOT/'tables'/f'full_{name}.csv',index=False,encoding='utf-8-sig')
def fig(name):
    for ext in ['png','pdf']:plt.savefig(ROOT/'figures'/f'full_{name}.{ext}',bbox_inches='tight')
    plt.close('all')
def metric(y,p):return {'AUROC':roc_auc_score(y,p),'AP':average_precision_score(y,p),'Brier':brier_score_loss(y,p)}
def cutoff(y,p):
    f,t,c=roc_curve(y,p);k=np.flatnonzero((t>=.8)&np.isfinite(c));return float(c[k[np.argmin(f[k])]])
def boot(y,probs,groups=None):
    rng=np.random.RandomState(42);draws=[]
    if groups is None:
        pools=[np.flatnonzero(y==v) for v in [0,1]]
        for _ in range(1000):draws.append(np.concatenate([rng.choice(v,len(v),replace=True) for v in pools]))
    else:
        ids,inv=np.unique(groups,return_inverse=True);loc=[np.flatnonzero(inv==i) for i in range(len(ids))]
        while len(draws)<1000:
            ix=np.concatenate([loc[i] for i in rng.randint(len(ids),size=len(ids))])
            if len(np.unique(y[ix]))==2:draws.append(ix)
    rows=[];vals={}
    for n,p in probs.items():
        vals[n]=pd.DataFrame([metric(y[ix],p[ix]) for ix in draws])
        for m,v in metric(y,p).items():
            lo,hi=np.percentile(vals[n][m],[2.5,97.5]);rows.append(dict(model=n,metric=m,estimate=v,low=lo,high=hi))
    pairs=[]
    for n in ['LR','RF_plain','six_LR','six_RF_missing']:
        if n not in vals:continue
        for m in ['AUROC','AP','Brier']:
            lo,hi=np.percentile(vals['RF_missing'][m]-vals[n][m],[2.5,97.5])
            pairs.append(dict(reference='RF_missing',comparison=n,metric=m,estimate=metric(y,probs['RF_missing'])[m]-metric(y,probs[n])[m],low=lo,high=hi))
    return pd.DataFrame(rows),pd.DataFrame(pairs)

def run():
    for d in ['tables','figures','results','models']:(ROOT/d).mkdir(exist_ok=True)
    path=ROOT/'data/icu_first24hours.csv';raw=pd.read_csv(path)
    assert raw[TARGET].isin([0,1]).all() and raw.HADM_ID.is_unique
    x=raw.drop(columns=EXCLUDE).select_dtypes(include='number').replace([np.inf,-np.inf],np.nan)
    x.loc[x.age_month<0,'age_month']=np.nan
    x.loc[x.weight_kg<=0,'weight_kg']=np.nan
    y=raw[TARGET].astype(int);tr,te=train_test_split(np.arange(len(raw)),test_size=.2,random_state=42,stratify=y)
    source_audit={'source':'data/icu_first24hours.csv','sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n':len(raw),'deaths':int(y.sum()),'columns':raw.shape[1],'candidate_features':x.shape[1],'subjects':raw.SUBJECT_ID.nunique(),'negative_age':int((raw.age_month<0).sum()),'nonpositive_weight':int((raw.weight_kg<=0).sum()),'excluded':EXCLUDE,'training_n':len(tr),'test_n':len(te),'training_deaths':int(y.iloc[tr].sum()),'test_deaths':int(y.iloc[te].sum()),'shared_subjects':len(set(raw.SUBJECT_ID.iloc[tr])&set(raw.SUBJECT_ID.iloc[te]))}
    save(pd.DataFrame([{'feature':c,'training_missing_rate':x[c].iloc[tr].isna().mean(),'test_missing_rate':x[c].iloc[te].isna().mean(),'training_unique':x[c].iloc[tr].nunique()} for c in x]),'feature_audit')
    cv=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x.iloc[tr],y.iloc[tr]))
    cached_cv=pd.read_csv(ROOT/'tables/full_CV.csv').set_index('model') if os.environ.get('PIC_REUSE_RF') else None
    models={};pred={};cvrows=[];tests=[];cal=[]
    for name in ['LR','LR_balanced','LR_missing','RF_plain','RF_missing']:
        print('FULL train',name,flush=True)
        isrf=name.startswith('RF')
        classifier=RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=4) if isrf else LogisticRegression(max_iter=3000,solver='liblinear',intercept_scaling=100,class_weight='balanced' if name=='LR_balanced' else None,random_state=42)
        steps=[('filter',ObservedFilter()),('imputer',SimpleImputer(strategy='median',add_indicator='missing' in name))]
        if not isrf:steps.append(('scale',StandardScaler()))
        steps.append(('classifier',classifier));pipe=Pipeline(steps)
        grid={'classifier__max_depth':[5,None],'classifier__min_samples_leaf':[5,20]} if isrf else {'classifier__C':[.0001,.001,.01,.1]}
        if isrf and cached_cv is not None:
            griddata=pd.read_csv(ROOT/'tables'/f'full_grid_{name}.csv')
            search=SimpleNamespace(best_estimator_=joblib.load(ROOT/'models'/f'full_{name}.joblib'),best_index_=int(griddata.mean_test_AP.argmax()),cv_results_=griddata.to_dict('list'),best_params_=json.loads(cached_cv.loc[name,'params']))
        else:
            search=GridSearchCV(pipe,grid,scoring={'AP':'average_precision','AUROC':'roc_auc','Brier':'neg_brier_score'},refit='AP',cv=cv,n_jobs=1,error_score='raise').fit(x.iloc[tr],y.iloc[tr])
        save(pd.DataFrame(search.cv_results_).drop(columns=[c for c in search.cv_results_ if c.startswith('param_')]),'grid_'+name)
        m=search.best_estimator_;models[name]=m;idx=search.best_index_;nfeat=len(m['filter'].columns_)
        cvrows.append(dict(model=name,features=nfeat,AP=search.cv_results_['mean_test_AP'][idx],AUROC=search.cv_results_['mean_test_AUROC'][idx],Brier=-search.cv_results_['mean_test_Brier'][idx],params=json.dumps(search.best_params_)))
        oof=cross_val_predict(clone(m),x.iloc[tr],y.iloc[tr],cv=cv,method='predict_proba')[:,1];t=cutoff(y.iloc[tr],oof)
        p=m.predict_proba(x.iloc[te])[:,1];pred[name]=p;tn,fp,fn,tp=confusion_matrix(y.iloc[te],p>=t).ravel()
        tests.append(dict(model=name,**metric(y.iloc[te],p),threshold=t,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),TN=tn,FP=fp,FN=fn,TP=tp))
        fit=sm.GLM(y.iloc[te].to_numpy(),sm.add_constant(logit(np.clip(p,1e-6,1-1e-6))),family=sm.families.Binomial()).fit(cov_type='HC0');ci=fit.conf_int()
        cal.append(dict(model=name,intercept=fit.params[0],intercept_low=ci[0,0],intercept_high=ci[0,1],slope=fit.params[1],slope_low=ci[1,0],slope_high=ci[1,1]))
        joblib.dump(m,ROOT/'models'/f'full_{name}.joblib')
        save(pd.DataFrame(cvrows),'CV');save(pd.DataFrame(tests),'test');save(pd.DataFrame(cal),'calibration')
    # Refit the six-feature reference on the CSV, with its original frozen configuration.
    for name in ['LR','RF_missing']:
        if name=='LR':
            m=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('classifier',LogisticRegression(C=1,max_iter=2000,random_state=42))])
        else:
            m=Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('classifier',RandomForestClassifier(n_estimators=200,max_depth=None,min_samples_leaf=5,random_state=42,n_jobs=2))])
        m.fit(x.iloc[tr][SIX],y.iloc[tr]);pred['six_'+name]=m.predict_proba(x.iloc[te][SIX])[:,1]
    pred['Dummy']=np.full(len(te),y.iloc[tr].mean())
    print('FULL bootstrap',flush=True)
    cis,pairs=boot(y.iloc[te].to_numpy(),pred);save(cis,'test_CI');save(pairs,'paired_differences')
    cluster,cp=boot(y.iloc[te].to_numpy(),pred,raw.SUBJECT_ID.iloc[te].to_numpy());save(cluster,'cluster_CI');save(cp,'cluster_differences')
    best=max(cvrows,key=lambda r:r['AP'])['model'];source_audit['selected_model']=best;source_audit['retained_features']=len(models[best]['filter'].columns_)
    save(pd.DataFrame({'feature':models[best]['filter'].columns_}),'retained_features')
    # Training-only exploratory tests; all retained inputs, no testing-based selection.
    rows=[]
    for c in models[best]['filter'].columns_:
        a=x[c].iloc[tr];yy=y.iloc[tr];ok=a.notna();v=a[ok];z=yy[ok];iqr=v.quantile(.75)-v.quantile(.25)
        row=dict(feature=c,n=len(v),median_alive=v[z==0].median(),median_dead=v[z==1].median(),p=mannwhitneyu(v[z==0],v[z==1]).pvalue)
        if iqr>0:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    f=sm.GLM(z.to_numpy(),sm.add_constant((v-v.median()).to_numpy()/iqr),family=sm.families.Binomial()).fit(cov_type='HC0');ci=f.conf_int()[1];row.update(OR=np.exp(f.params[1]),OR_low=np.exp(ci[0]),OR_high=np.exp(ci[1]))
                except Exception:pass
        rows.append(row)
    stats=pd.DataFrame(rows);stats['q']=np.nan;valid=stats.p.notna()
    stats.loc[valid,'q']=multipletests(stats.loc[valid,'p'],method='fdr_bh')[1];save(stats,'training_statistics')
    # Group holdout and fold-internal group tuning, independently selected.
    gtr,gte=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,raw.SUBJECT_ID))
    group_cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x.iloc[gtr],y.iloc[gtr],raw.SUBJECT_ID.iloc[gtr]));gp={};gr=[]
    for n in ['LR',best]:
        if n in gp:continue
        print('FULL patient-group',n,flush=True)
        grid={'classifier__C':[.0001,.001,.01,.1]} if n.startswith('LR') else {'classifier__max_depth':[5,None],'classifier__min_samples_leaf':[5,20]}
        m=GridSearchCV(clone(models[n]),grid,scoring='average_precision',refit=True,cv=group_cv).fit(x.iloc[gtr],y.iloc[gtr]).best_estimator_
        gp[n]=m.predict_proba(x.iloc[gte])[:,1];gr.append(dict(model=n,**metric(y.iloc[gte],gp[n])))
    gc,gd=boot(y.iloc[gte].to_numpy(),gp,raw.SUBJECT_ID.iloc[gte].to_numpy());save(gc,'group_CI');save(gd,'group_differences');save(pd.DataFrame(gr),'group_test')
    source_audit.update(group_training_n=len(gtr),group_test_n=len(gte),group_test_deaths=int(y.iloc[gte].sum()),group_shared_subjects=len(set(raw.SUBJECT_ID.iloc[gtr])&set(raw.SUBJECT_ID.iloc[gte])))
    # Main RF model importance, explicitly predictive rather than causal.
    m=models['RF_missing'];names=m['imputer'].get_feature_names_out(m['filter'].columns_);imp=pd.DataFrame({'feature':names,'importance':m['classifier'].feature_importances_}).sort_values('importance',ascending=False);save(imp,'RF_importance')
    imp.head(20).iloc[::-1].plot.barh(x='feature',y='importance',legend=False,figsize=(7,6),color='#147d64');plt.xlabel('随机森林不纯度重要性（有偏，仅作描述）');fig('importance')
    f,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for n,p in pred.items():
        if n=='Dummy':continue
        a,b,_=roc_curve(y.iloc[te],p);axes[0].plot(a,b,label=n)
        a,b,_=precision_recall_curve(y.iloc[te],p);axes[1].plot(b,a,label=n)
    axes[0].set(xlabel='False positive rate',ylabel='Sensitivity');axes[1].set(xlabel='Recall',ylabel='Precision');axes[0].legend(fontsize=8);axes[1].legend(fontsize=8);fig('ROC_PR')
    f,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    from sklearn.calibration import calibration_curve
    for n,p in pred.items():
        if n.startswith('six') or n=='Dummy':continue
        a,b=calibration_curve(y.iloc[te],p,n_bins=8,strategy='quantile');ax=axes[1] if n=='LR_balanced' else axes[0];ax.scatter(b,a,label=n)
    for ax in axes:ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='Predicted probability',ylabel='Observed mortality');ax.legend(fontsize=8)
    axes[0].set(xlim=(0,.4),ylim=(0,.4));fig('calibration')
    pd.DataFrame({'source_row_index':te,'true_label':y.iloc[te],**{n+'_probability':p for n,p in pred.items()}}).to_csv(ROOT/'results/full_predictions_private.csv',index=False)
    (ROOT/'results/full_summary.json').write_text(json.dumps(source_audit,indent=2,default=int),encoding='utf-8')
    print('FULL COMPLETE',source_audit,flush=True)

if __name__=='__main__':run()
