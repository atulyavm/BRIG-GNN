"""Validate the saved controls and calculate paired, lesion-grouped intervals."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from summarize_three_seeds import RUNS, CODES, checked_predictions, macro_f1, bootstrap_weights

pairs = [('typed','gat'),('typed','gat_capacity'),('typed','typed_shuffle'),
         ('typed_aug','typed'),('typed_inv','typed_aug'),('typed_inv','typed_inv_untyped_pred'),
         ('typed_inv_expert','typed_inv'),('typed_inv_none','typed_inv'),
         ('typed_inv_expert','typed_inv_untyped_expert'),('typed_inv_none','typed_inv_untyped_none'),
         ('typed_inv','resnet18')]
models=sorted({m for pair in pairs for m in pair})

def table(offset):
    root=RUNS if not offset else RUNS/'three_seed'/f'offset{offset}'
    parts=[]
    for f in range(1,6):
        fold=f'fold{f}'
        d=root/fold
        controls=root/'review_controls'/fold
        assert json.loads((controls/'review_controls_complete.json').read_text())['seed']==41+f+offset
        cols=['image_id','partition_group','dx','split','lesion_id']
        frame=pd.read_csv(d/'manifest.csv')[cols]
        assert frame.equals(pd.read_csv(RUNS/fold/'manifest.csv')[cols])
        test=frame[frame.split=='test'].copy()
        test['target']=test.dx.map(CODES.index)
        test['fold']=f
        for name in models:
            folder=d if name in ('typed','gat','typed_inv','resnet18') or (offset==0 and name in ('typed_inv_expert','typed_inv_none','typed_aug')) else controls
            path=folder/f'{name}_test.csv'
            probs=checked_predictions(path,test.image_id.tolist(),test.target.to_numpy())
            test[name]=probs.argmax(1)
        parts.append(test)
    t=pd.concat(parts,ignore_index=True)
    assert len(t)==t.image_id.nunique()==10015 and t.groupby('partition_group').fold.nunique().max()==1
    return t

def run():
    results={}
    draws={}
    for offset in (0,1000,2000):
        t=table(offset)
        if offset==0:
            w=bootstrap_weights(t,1000)
        y=t.target.to_numpy()
        scores={m:f1_score(y,t[m],average='macro') for m in models}
        boot={m:macro_f1(y,t[m].to_numpy(),w) for m in models}
        results[offset]=dict(pooled_macro_f1=scores)
        for a,b in pairs:
            key=a+'_minus_'+b
            results[offset][key]=scores[a]-scores[b]
            draws.setdefault(key,[]).append(boot[a]-boot[b])
    combined={}
    for k,v in draws.items():
        x=[r[k] for r in results.values()]
        combined[k]=dict(mean=np.mean(x),sample_sd=np.std(x,ddof=1),
                         paired_ci95_conditional_on_fitted_models=np.percentile(np.mean(v,axis=0),[2.5,97.5]).tolist())
        print(k, np.round(np.array(x)*100,3),combined[k])
    (RUNS/'controls_summary.json').write_text(json.dumps(dict(schedules=results,combined=combined),indent=2,allow_nan=False))

if __name__=='__main__':
    run()
