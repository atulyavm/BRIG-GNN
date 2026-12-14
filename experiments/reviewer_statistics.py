"""Compute reviewer statistics from saved held-out predictions and training logs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import bootstrap_weights

RUNS = Path(__file__).resolve().parent / "runs"


def ci(value, samples):
    return {"estimate": float(value), "ci": np.percentile(samples, [2.5, 97.5]).tolist()}


def macro_f1(target, pred, w):
    conf = np.stack([w[:, (target == i) & (pred == j)].sum(1)
                     for i in range(7) for j in range(7)], axis=1).reshape(-1, 7, 7)
    tp = np.diagonal(conf, axis1=1, axis2=2)
    denominator = conf.sum(1) + conf.sum(2)
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float),
                     where=denominator != 0).mean(1)


def compare_false_positives(a, b, weight):
    negatives = a.target.to_numpy() != 4
    fp_a = a["mel_0.9"].to_numpy(dtype=bool) & negatives
    fp_b = b["mel_0.9"].to_numpy(dtype=bool) & negatives
    observed = int(fp_a.sum() - fp_b.sum())
    resampled = weight[:, fp_a].sum(1) - weight[:, fp_b].sum(1)
    return {
        "false_positive_count_difference": ci(observed, resampled),
        "specificity_difference": ci(-observed / negatives.sum(), -resampled / weight[:, negatives].sum(1)),
    }


def run(runs):
    graph = pd.read_csv(runs / "summary/typed_inv_out_of_fold.csv").sort_values("image_id").reset_index(drop=True)
    cnn = pd.read_csv(runs / "summary/resnet18_out_of_fold.csv").sort_values("image_id").reset_index(drop=True)
    keys = ["image_id", "target", "partition_group", "fold"]
    assert graph[keys].equals(cnn[keys]) and len(graph) == graph.image_id.nunique() == 10015
    w = bootstrap_weights(graph, 1000)
    graph_mix = pd.read_csv(runs / "fusion/fusion_out_of_fold.csv").sort_values("image_id").reset_index(drop=True)
    cnn_mix = pd.read_csv(runs / "cnn_control/cnn_cnn_out_of_fold.csv").sort_values("image_id").reset_index(drop=True)
    assert graph_mix[keys].equals(graph[keys]) and cnn_mix[keys].equals(graph[keys])
    result = {
        "operating_point": {**compare_false_positives(graph, cnn, w), "by_fold": {}},
        "fusion_operating_point": compare_false_positives(graph_mix, cnn_mix, w),
        "segmentation_by_fold": {},
        "checkpoint_selection": {},
    }
    probes, ids = [], []
    for n in range(1,6):
        folder = runs / f"fold{n}"
        p = pd.read_csv(folder/"attribution_probe.csv")
        assert len(p)==100 and p.image_id.is_unique
        probes.append(p)
        ids.append(n)
        result["segmentation_by_fold"][str(n)] = json.loads((folder/"segmentation_test.json").read_text())
        result["checkpoint_selection"][str(n)] = {
            model: json.loads((folder/f"{model}.json").read_text())["history"]
            for model in ["resnet18","efficientnet_b0","deit_small","gat","typed","typed_inv"]
        }
        result["checkpoint_selection"][str(n)]["unet"] = json.loads((folder/"segmentation_history.json").read_text())
        operation = {}
        for name, f in [("brig", graph), ("resnet18", cnn), ("cnn_gnn", graph_mix), ("cnn_cnn", cnn_mix)]:
            frame=f[f.fold==n]
            operation[name]={str(q):{"tp":int((frame[f"mel_{q}"] & (frame.target==4)).sum()),
                                      "fp":int((frame[f"mel_{q}"] & (frame.target!=4)).sum()),
                                      "positive":int((frame.target==4).sum()),
                                      "negative":int((frame.target!=4).sum())} for q in (.8,.9)}
        result["operating_point"]["by_fold"][str(n)] = operation
    joined=pd.concat(probes,ignore_index=True).merge(graph[["image_id","partition_group","fold"]],on="image_id",validate="one_to_one")
    probe_w=bootstrap_weights(joined,2000)
    attribution={}
    for action in ("deletion","insertion"):
        values=joined[f"{action}_attribution"]-joined[f"{action}_random"]
        attribution[action+"_ranked_minus_random"] = ci(values.mean(), (probe_w @ values.to_numpy())/probe_w.sum(1))
    result["attribution"]=attribution
    review=runs/"review_controls"
    if all((review/f"fold{n}/review_controls_complete.json").exists() for n in ids):
        candidates=["gat_capacity","typed_shuffle","typed_inv_untyped_pred","typed_inv_untyped_expert","typed_inv_untyped_none"]
        frames={"typed":pd.read_csv(runs/"summary/typed_out_of_fold.csv"),"typed_inv":graph}
        for key in ("typed_inv_expert","typed_inv_none"):
            frames[key]=pd.read_csv(runs/f"summary/{key}_out_of_fold.csv")
        for key in candidates:
            frames[key]=pd.concat([pd.read_csv(review/f"fold{n}/{key}_test.csv").assign(fold=n)
                                   for n in ids],ignore_index=True)
        values={}
        for key, frame in frames.items():
            frame=frame.sort_values("image_id").reset_index(drop=True)
            assert frame[["image_id","fold","target"]].equals(graph[["image_id","fold","target"]])
            truth,pred=frame.target.to_numpy(),frame.prediction.to_numpy()
            pooled=macro_f1(truth,pred,np.ones((1,len(graph)),dtype=np.int8))[0]
            sims=macro_f1(truth,pred,w)
            fold_values=[macro_f1(truth[graph.fold==n],pred[graph.fold==n],
                                  np.ones((1,(graph.fold==n).sum()),dtype=np.int8))[0] for n in ids]
            values[key]=(pooled,sims,fold_values)
        result["review_controls"]={
          "variants":{key:{"pooled_macro_f1":float(value[0]),"fold_mean_macro_f1":float(np.mean(value[2])),
                           "fold_sd_macro_f1":float(np.std(value[2],ddof=1))}
                      for key,value in values.items()},
          "paired":{f"{a}_minus_{b}":ci(values[a][0]-values[b][0],values[a][1]-values[b][1])
              for a,b in [("typed","gat_capacity"),("typed","typed_shuffle"),
                          ("typed_inv","typed_inv_untyped_pred"),
                          ("typed_inv_expert","typed_inv_untyped_expert"),
                          ("typed_inv_none","typed_inv_untyped_none")]}
        }
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=RUNS)
    parser.add_argument("--output",type=Path,default=RUNS/"review_statistics.json")
    args=parser.parse_args()
    result=run(args.runs)
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
