import pandas as pd, numpy as np, json
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score
d=pd.read_csv('gold_500.csv'); y=d.label.values
FE=[c for c in d.columns if c.startswith(('rel_','w1','w2','g1','gloss','neg','affix','part','multi','len','crowd'))]
groups={'Faqat relation turi':[c for c in FE if c.startswith('rel_')],
        'Relation + crowd':[c for c in FE if c.startswith(('rel_','crowd'))],
        'Relation + leksik/izoh':[c for c in FE if not c.startswith('crowd')],
        'To\'liq (barcha belgilar)':FE}
models={'LogReg':lambda: make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,class_weight='balanced')),
        'RandomForest':lambda: RandomForestClassifier(n_estimators=400,min_samples_leaf=3,class_weight='balanced',random_state=0),
        'GradBoost':lambda: HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=200,random_state=0)}
strat=d.relation+'_'+d.label.astype(str)
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=2026)
res=[]; oof_best=None
for gname,cols in groups.items():
    for mname,mk in models.items():
        if gname=='Faqat relation turi' and mname!='LogReg': continue
        aucs=[];aps=[];f1s=[];accs=[]; oof=np.zeros(len(d)); cnt=np.zeros(len(d))
        for tr,te in cv.split(d,strat):
            m=mk().fit(d.loc[tr,cols],y[tr]); p=m.predict_proba(d.loc[te,cols])[:,1]
            aucs.append(roc_auc_score(y[te],p)); aps.append(average_precision_score(1-y[te],1-p))
            f1s.append(f1_score(1-y[te],(p<0.5).astype(int))); accs.append(accuracy_score(y[te],(p>=0.5).astype(int)))
            oof[te]+=p; cnt[te]+=1
        res.append(dict(Belgilar=gname,Model=mname,AUC=np.mean(aucs),AUC_sd=np.std(aucs),AP_xato=np.mean(aps),F1_xato=np.mean(f1s),Accuracy=np.mean(accs)))
        if gname.startswith("To'liq") and mname=='LogReg': oof_best=oof/cnt
R=pd.DataFrame(res).round(3); print(R.to_string(index=False))
# reference: Daraja as ordinal score
dar=d.Daraja.map({'High':2,'Review':1,'Low':0}); print('Daraja AUC (ma\'lumot uchun):',round(roc_auc_score(y,dar),3))
d['p_model']=oof_best; d.to_csv('gold_500_oof.csv',index=False); R.to_csv('cv_results.csv',index=False)
# tiers from OOF probability
for lo,hi in [(0.75,1.01),(0.45,0.75),(0,0.45)]:
    s=d[(d.p_model>=lo)&(d.p_model<hi)]; print(f'[{lo},{hi}) n={len(s)} precision={s.label.mean():.3f}')
# final model coefficients
m=models['LogReg']().fit(d[FE],y); coef=pd.Series(m[-1].coef_[0],index=FE).sort_values(); print(coef.round(2).to_string())
