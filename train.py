"""Validation selects the most effective classifier before test evaluation."""
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from features import DATA

def main():
    data=np.load(DATA/'features.npz')
    x, y, h=data['x'],data['labels'],data['hist']
    ids=np.arange(len(x))
    dev,test=train_test_split(ids,test_size=.15,stratify=y,random_state=42)
    fit,val=train_test_split(dev,test_size=15/85,stratify=y[dev],random_state=42)
    assert not (set(fit)&set(test) or set(val)&set(test) or set(fit)&set(val))
    pd.DataFrame({'tile':data['files'],'class':y,
        'split':np.where(np.isin(ids,test),'test',np.where(np.isin(ids,val),'validation','fit'))}).to_csv('splits.csv',index=False)
    base=ExtraTreesClassifier(n_estimators=100,n_jobs=3,random_state=42,min_samples_leaf=2)
    base.fit(h[fit],y[fit])
    score=lambda expected,pred:f1_score(expected,pred,average='macro')
    trials={}
    best=None
    for c in [.001,.01,.1,1.0]:
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500))
        pipe.fit(x[fit],y[fit])
        f=score(y[val],pipe.predict(x[val]))
        trials[str(c)]=f
        print(c,f)
        if best is None or f>best[0]:
            best=(f,c,pipe)
    f,c,model=best
    pred=model.predict(x[test])
    baseline=base.predict(h[test])
    report=classification_report(y[test],pred,output_dict=True)
    summary={'images':len(y),'classes':len(model.classes_),'fit':len(fit),'validation':len(val),
             'test':len(test),'validation_f1':trials,'selected_C':c,
             'baseline_f1':score(y[test],baseline),'accuracy':report['accuracy'],
             'macro_f1':report['macro avg']['f1-score'],'macro_precision':report['macro avg']['precision'],
             'macro_recall':report['macro avg']['recall']}
    print(summary)
    pd.DataFrame(report).T.to_csv('per_class.csv')
    pd.DataFrame(confusion_matrix(y[test],pred,labels=model.classes_),
                 index=model.classes_,columns=model.classes_).to_csv('confusion.csv')
    (DATA.parent/'metrics.json').write_text(json.dumps(summary,indent=2))
    joblib.dump(model,DATA/'head.joblib',compress=3)

if __name__=='__main__':
    main()

