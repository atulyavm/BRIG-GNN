"""Evaluate frozen HAM10000 checkpoints on the 200-image PH2 cohort."""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.models import resnet18

from prepare_folds import DATA, RUNS
from run_folds import GraphModel, amp, cache_graphs, graph_input, input_rgb, write_json
from src.segmentation import UNet


def load_ph2(size):
    with zipfile.ZipFile(DATA/"ph2.zip") as z:
        label_file=next(p for p in z.namelist() if p.endswith("/PH2_dataset.txt"))
        labels=dict((i,int(c)) for i,c in re.findall(r"\|\|\s*(IMD\d+)\s*\|\|[^|]*\|\|\s*([012])\s*\|\|",z.read(label_file).decode("latin-1")))
        entries={Path(p).stem:p for p in z.namelist() if "_Dermoscopic_Image/" in p and p.lower().endswith(".bmp")}
        assert set(labels)==set(entries) and len(labels)==200
        ids=sorted(labels)
        imgs=[]
        for i in ids:
            with Image.open(io.BytesIO(z.read(entries[i]))) as image:
                imgs.append(np.asarray(image.convert("RGB").resize((size,size),Image.Resampling.BILINEAR)))
    y=np.array([labels[i]==2 for i in ids])
    assert y.sum()==40
    return np.stack(imgs),ids,y


@torch.inference_mode()
def evaluate():
    dirs=[f for f in sorted(RUNS.glob("fold*")) if (f/"completed.json").exists()]
    assert len(dirs)==5
    size=json.loads((dirs[0]/"run_config.json").read_text())["size"]
    images,ids,y=load_ph2(size)
    ham=pd.read_csv(dirs[0]/"manifest.csv")
    external_hashes={hashlib.sha256(im.tobytes()).digest() for im in images}
    cache=DATA/f"cache_{size}"
    marker=cache/"image_ids.txt"
    if marker.is_file() and marker.read_text().splitlines()==ham.image_id.tolist():
        ham_images=np.load(cache/"images.npy",mmap_mode="r")
        overlaps=[image_id for image_id,arr in zip(ham.image_id,ham_images)
                  if hashlib.sha256(arr.tobytes()).digest() in external_hashes]
    else:
        overlaps=[]
        for row in ham.itertuples(index=False):
            with Image.open(row.image_path) as im:
                arr=np.asarray(im.convert("RGB").resize((size,size),Image.Resampling.BILINEAR))
            if hashlib.sha256(arr.tobytes()).digest() in external_hashes:
                overlaps.append(row.image_id)
    assert not overlaps,overlaps
    images_cuda=torch.as_tensor(images,device="cuda")
    rows=torch.arange(len(images),device="cuda")
    members={"typed_inv":[],"resnet18":[]}
    points={k:{t:[] for t in ["0.8","0.9"]} for k in members}
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    out=RUNS/"external"
    out.mkdir(exist_ok=True)
    for folder in dirs:
        model=UNet().cuda().eval().to(memory_format=torch.channels_last)
        state=torch.load(folder/"unet.pt",map_location="cuda",weights_only=True)
        model.load_state_dict(state["state"])
        with amp():
            masks=torch.cat([(model(input_rgb(images_cuda,r)).float().sigmoid()[:,0]>state["threshold"]).byte().cpu() for r in rows.split(32)]).numpy()
        synthetic_ids=[f"ISIC_{int(name[3:])}" for name in ids]
        graphs,_=cache_graphs(folder,images,images_cuda,masks,synthetic_ids,42)
        graph=GraphModel("typed_inv").cuda().eval()
        graph.load_state_dict(torch.load(folder/"typed_inv.pt",map_location="cuda",weights_only=True)["state"])
        cnn=resnet18()
        cnn.fc=torch.nn.Linear(cnn.fc.in_features,7)
        cnn=cnn.cuda().eval().to(memory_format=torch.channels_last)
        cnn.load_state_dict(torch.load(folder/"resnet18.pt",map_location="cuda",weights_only=True)["state"])
        with amp():
            scores={
                "typed_inv":torch.cat([graph(*graph_input(graphs,r)).float().softmax(1)[:,4].cpu() for r in rows.split(32)]).numpy(),
                "resnet18":torch.cat([cnn((input_rgb(images_cuda,r)-mean)/std).float().softmax(1)[:,4].cpu() for r in rows.split(32)]).numpy(),
            }
        for name,prob in scores.items():
            members[name].append(prob)
            operating=json.loads((folder/f"{name}.json").read_text())["operating_points"]
            for target in points[name]:
                points[name][target].append(prob>=operating[target]["threshold"])
    pred=pd.DataFrame(dict(image_id=ids,melanoma=y))
    report=dict(n=len(y),melanomas=int(y.sum()),exact_resized_rgb_overlap=0,
                mapping="PH2 common/atypical nevi are negatives and melanoma is positive",models={})
    rng=np.random.default_rng(42)
    positive,negative=np.flatnonzero(y),np.flatnonzero(~y)
    samples=[np.concatenate((rng.choice(positive,len(positive),replace=True),
                             rng.choice(negative,len(negative),replace=True))) for _ in range(1000)]
    auc_samples={}
    for name,score in members.items():
        score=np.mean(score,axis=0)
        auc_samples[name]=np.array([roc_auc_score(y[ix],score[ix]) for ix in samples])
        pred[f"{name}_mel_score"]=score
        metrics=dict(auroc=roc_auc_score(y,score),auroc_ci=np.quantile(auc_samples[name],[.025,.975]).tolist(),
                     average_precision=average_precision_score(y,score),thresholds={})
        for t,votes in points[name].items():
            called=np.asarray(votes).sum(0)>=3
            pred[f"{name}_mel_{t}"]=called
            metrics["thresholds"][t]=dict(sensitivity=float(called[y].mean()),specificity=float((~called[~y]).mean()))
        report["models"][name]=metrics
    report["paired_auroc_delta_brig_minus_resnet_ci"]=np.quantile(auc_samples["typed_inv"]-auc_samples["resnet18"],[.025,.975]).tolist()
    pred.to_csv(out/"ph2_predictions.csv",index=False)
    write_json(out/"ph2_metrics.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    evaluate()
