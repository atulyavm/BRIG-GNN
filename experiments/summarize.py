"""Aggregate out-of-fold scores and paired lesion-group uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, roc_auc_score)

from prepare_folds import RUNS
from src.dataset import CODES

P_COLS=[f"p_{c}" for c in CODES]
PERT_COLS=[f"pert_{c}" for c in CODES]
MODELS=("cnn_features","pooled_attn","gat","typed","typed_aug","typed_inv","resnet18",
        "efficientnet_b0","deit_small","typed_inv_expert","typed_inv_none")
SUMMARY_KEYS=("accuracy","balanced_accuracy","macro_f1","weighted_f1","macro_ovr_auroc",
              "melanoma_ovr_auroc","melanoma_ovr_auprc","js_drift","perturbed_accuracy","flip_rate")


def load_run(folders,name):
    parts=[]
    reports=[]
    for folder in folders:
        report=folder/f"{name}.json"
        if not report.exists():
            return None, None
        reports.append(json.loads(report.read_text()))
        pred=pd.read_csv(folder/f"{name}_test.csv")
        manifest=pd.read_csv(folder/"manifest.csv")
        test=manifest.loc[manifest.split=="test",["image_id","lesion_id","partition_group","dx"]]
        assert set(pred.image_id)==set(test.image_id)
        joined=pred.merge(test,on="image_id",validate="one_to_one")
        assert np.array_equal(joined.target, joined.dx.map(CODES.index))
        parts.append(joined.assign(fold=int(folder.name.removeprefix("fold"))))
    frame=pd.concat(parts,ignore_index=True)
    assert frame.image_id.is_unique and frame.groupby("partition_group").fold.nunique().max()==1
    return frame, reports


def delong(y, p, q):
    pos=y==4
    components=[]
    for score in (p,q):
        dif=score[pos,None]-score[None,~pos]
        wins=(dif>0)+.5*(dif==0)
        components.append([wins.mean(1),wins.mean(0)])
    a,b=components
    dif_pos,dif_neg=a[0]-b[0],a[1]-b[1]
    variance=dif_pos.var(ddof=1)/len(dif_pos)+dif_neg.var(ddof=1)/len(dif_neg)
    return 1.0 if variance==0 else float(2*norm.sf(abs(dif_pos.mean())/np.sqrt(variance)))


def mcnemar(a,b):
    a,b=np.asarray(a,dtype=bool),np.asarray(b,dtype=bool)
    x,y=int((a & ~b).sum()),int((b & ~a).sum())
    return dict(a_only=x,b_only=y,p_exact=float(binomtest(x,x+y,p=.5).pvalue) if x+y else 1.0)


def bootstrap_weights(frame, reps):
    groups=frame["partition_group"].astype(str)
    codes, names=pd.factorize(groups,sort=True)
    fold_by_group=frame.assign(group_code=codes).groupby("group_code").fold.first().to_numpy()
    rng=np.random.default_rng(1387)
    draws=np.zeros((reps,len(names)),dtype=np.int16)
    for fold in np.unique(fold_by_group):
        block=np.flatnonzero(fold_by_group==fold)
        draws[:,block]=rng.multinomial(len(block),np.full(len(block),1/len(block)),size=reps)
    return draws[:,codes]


def auc_and_ap(score, pos, weights, average_precision=False):
    """Rank once, then evaluate weighted ROC/AP for replicated lesion samples."""
    order=np.argsort(score,kind="stable")
    sorted_score=score[order]
    p=pos[order]
    breaks=np.concatenate(([0],np.flatnonzero(sorted_score[1:]!=sorted_score[:-1])+1,[len(p)]))
    length=np.diff(breaks)
    lower=np.repeat(breaks[:-1],length)
    upper=np.repeat(breaks[1:],length)
    auc, aps=[], []
    for weight in np.array_split(weights, max(1,(len(weights)+63)//64)):
        w=weight[:,order].astype(np.float64)
        true=w*p
        false=w*(~p)
        true_total=true.sum(axis=1)
        false_total=false.sum(axis=1)
        neg_sum=np.pad(false.cumsum(axis=1),((0,0),(1,0)))
        below=neg_sum[:,lower]
        same=neg_sum[:,upper]-below
        auc.extend((true*(below+.5*same)).sum(axis=1)/(true_total*false_total))
        if average_precision:
            pos_sum=true_total[:,None]-np.pad(true.cumsum(axis=1),((0,0),(1,0)))[:,lower]
            total=pos_sum+false_total[:,None]-below
            precision=np.divide(pos_sum,total,out=np.zeros_like(pos_sum),where=total>0)
            aps.extend((true*precision).sum(axis=1)/true_total)
    return np.array(auc),np.array(aps)


def bootstrap_metrics(frame, weights):
    y=frame.target.to_numpy()
    pred=frame.prediction.to_numpy()
    probs=frame[P_COLS].to_numpy()
    perturbed=frame[PERT_COLS].to_numpy()
    thresholds=frame[["mel_0.8","mel_0.9"]].to_numpy(dtype=bool)
    actual=y[:,None]==np.arange(7)
    called=pred[:,None]==np.arange(7)
    pos=actual[:,4]
    from scipy.spatial.distance import jensenshannon
    drift=jensenshannon(probs,perturbed,axis=1,base=2)**2
    pert_pred=perturbed.argmax(1)
    design=np.column_stack((actual,called,actual & called,
                           pos[:,None] & thresholds,(~pos)[:,None] & (~thresholds),
                           pert_pred==y,drift,pert_pred!=pred)).astype(np.float32)
    totals=np.vstack([w.astype(np.float32) @ design for w in np.array_split(weights,max(1,(len(weights)+63)//64))]).astype(float)
    ref, estimate, hit=totals[:,:7],totals[:,7:14],totals[:,14:21]
    observed=ref.sum(axis=1)
    f1=np.divide(2*hit,ref+estimate,out=np.zeros_like(hit),where=(ref+estimate)>0)
    mel_auc, mel_ap=auc_and_ap(probs[:,4],pos,weights,True)
    other=[auc_and_ap(probs[:,i],actual[:,i],weights)[0] for i in range(7) if i!=4]
    return dict(accuracy=hit.sum(axis=1)/observed,
                balanced_accuracy=(hit/ref).mean(axis=1),
                macro_f1=f1.mean(axis=1),weighted_f1=(f1*ref).sum(axis=1)/observed,
                macro_ovr_auroc=np.column_stack([mel_auc,*other]).mean(axis=1),
                mel_auroc=mel_auc,mel_average_precision=mel_ap,
                sens_80=totals[:,21]/ref[:,4],sens_90=totals[:,22]/ref[:,4],
                spec_80=totals[:,23]/(observed-ref[:,4]),spec_90=totals[:,24]/(observed-ref[:,4]),
                perturbed_accuracy=totals[:,25]/observed,js_drift=totals[:,26]/observed,
                flip_rate=totals[:,27]/observed)


def comparisons(a,b,boot_a,boot_b):
    assert np.array_equal(a.image_id,b.image_id) and np.array_equal(a.target,b.target)
    y=a.target.to_numpy()
    pa,pb=a.prediction.to_numpy(),b.prediction.to_numpy()
    sa,sb=a.p_mel.to_numpy(),b.p_mel.to_numpy()
    da,db=a["mel_0.9"].to_numpy(dtype=bool),b["mel_0.9"].to_numpy(dtype=bool)
    pos=y==4
    allweights=np.ones((1,len(y)),dtype=np.int16)
    observed_a=bootstrap_metrics(a,allweights)
    observed_b=bootstrap_metrics(b,allweights)
    ret={}
    keys={"accuracy":"accuracy","macro_f1":"macro_f1","melanoma_auroc":"mel_auroc","sensitivity_90":"sens_90","js_drift":"js_drift"}
    for label,key in keys.items():
        ci=np.quantile(boot_a[key]-boot_b[key],[.025,.975]).tolist()
        ret[label]=dict(delta=float(observed_a[key][0]-observed_b[key][0]),ci=ci)
    ret["image_level_descriptive_tests"]=dict(
        accuracy_mcnemar=mcnemar(pa==y,pb==y),
        sensitivity_90_mcnemar=mcnemar(da[pos],db[pos]),
        auroc_delong_p=delong(y,sa,sb))
    return ret


def summarize(root, n_boot):
    folders=[f for f in sorted(root.glob("fold*")) if (f/"completed.json").is_file()]
    if not folders:
        raise FileNotFoundError("No completed folds yet")
    out=root/"summary"
    out.mkdir(exist_ok=True)
    result=dict(folds=[int(f.name[4:]) for f in folders], bootstrap_replicates=n_boot, models={})
    frames={}
    bootstrap={}
    weights=None
    reference=None
    for name in MODELS:
        frame, reports=load_run(folders,name)
        if frame is None:
            continue
        frame=frame.sort_values("image_id").reset_index(drop=True)
        if weights is None:
            weights=bootstrap_weights(frame,n_boot)
            reference=frame.image_id.to_numpy()
        assert np.array_equal(frame.image_id,reference)
        frames[name]=frame
        frame.to_csv(out/f"{name}_out_of_fold.csv",index=False)
        y=frame.target.to_numpy()
        pred=frame.prediction.to_numpy()
        p=frame[P_COLS].to_numpy()
        binary=y==4
        model=dict(
            fold_metrics={k:dict(mean=float(np.mean([r[k] for r in reports])),
                                 sd=float(np.std([r[k] for r in reports],ddof=1)) if len(reports)>1 else None)
                          for k in SUMMARY_KEYS},
            pooled=dict(n=len(y),accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),
                        macro_f1=f1_score(y,pred,average="macro"),mel_auroc=roc_auc_score(binary,p[:,4]),
                        mel_average_precision=average_precision_score(binary,p[:,4])),
            per_class=classification_report(y,pred,labels=range(7),target_names=CODES,output_dict=True,zero_division=0),
            confusion=confusion_matrix(y,pred,labels=range(7)).tolist(),
            melanoma_points={}
        )
        for target in (.8,.9):
            positive=frame[f"mel_{target:.1f}"].to_numpy(dtype=bool)
            tp,fp=int((positive & binary).sum()),int((positive & ~binary).sum())
            model["melanoma_points"][str(target)]=dict(tp=tp,fp=fp,fn=int(binary.sum())-tp,
                tn=int((~binary).sum())-fp,sensitivity=tp/int(binary.sum()),
                specificity=1-fp/int((~binary).sum()),precision=tp/max(tp+fp,1))
        boot=bootstrap_metrics(frame,weights)
        bootstrap[name]=boot
        model["out_of_fold_cluster_ci"]={k:np.quantile(v,[.025,.975]).tolist() for k,v in boot.items()}
        print("Aggregated",name,flush=True)
        result["models"][name]=model
    result["paired"]={}
    for a,b in (("pooled_attn","cnn_features"),("gat","pooled_attn"),("typed","gat"),
                ("typed_aug","typed"),("typed_inv","typed_aug"),
                ("typed_inv","resnet18"),("typed_inv_expert","typed_inv"),("typed_inv_none","typed_inv")):
        if a in frames and b in frames:
            result["paired"][f"{a}_minus_{b}"]=comparisons(frames[a],frames[b],bootstrap[a],bootstrap[b])
    seg=pd.concat([pd.read_csv(f/"segmentation_test.csv").assign(fold=int(f.name[4:])) for f in folders],ignore_index=True)
    result["segmentation"]={k:float(seg[k].mean()) for k in ("dice","iou")}
    result["segmentation"]["n"]=len(seg)
    attr=pd.concat([pd.read_csv(f/"attribution_probe.csv") for f in folders],ignore_index=True)
    result["attribution"]={k:float(attr[k].mean()) for k in attr if k!="image_id"}
    result["attribution"]["n"]=len(attr)
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    for name, stats in result["models"].items():
        print(name, stats["pooled"], stats["melanoma_points"]["0.9"], flush=True)
    print("segmentation",result["segmentation"],"attribution",result["attribution"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=RUNS)
    p.add_argument("--bootstrap",type=int,default=1000)
    args=p.parse_args()
    summarize(args.root,args.bootstrap)
