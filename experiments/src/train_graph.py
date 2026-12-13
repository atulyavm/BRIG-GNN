"""Train four matched graph variants and evaluate real HAM10000 images.

metrics are emitted ONLY after running a real dataset; no example scores are seeded.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,
                             classification_report,confusion_matrix,ConfusionMatrixDisplay,average_precision_score)
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .dataset import CODES,NAMES
from .model import BRIGNet,js_divergence

class Cached(Dataset):
    def __init__(self,path):
        v=np.load(path)
        self.x=v['x'].astype(np.float32);self.x2=v['x_intervention'].astype(np.float32)
        self.adj=v['adj'].astype(np.bool_);self.rel=v['relations'].astype(np.int64)
        self.nodes=v['nodes'].astype(np.bool_);self.y=v['y'].astype(np.int64);self.ids=v['ids'].astype(str)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        return (torch.from_numpy(self.x[i]),torch.from_numpy(self.x2[i]),torch.from_numpy(self.adj[i]),
                torch.from_numpy(self.rel[i]),torch.from_numpy(self.nodes[i]),int(self.y[i]),str(self.ids[i]))

def batch_to_dev(batch,device):
    x,x2,adj,rel,nodes,y,ids=batch
    return x.to(device),x2.to(device),adj.to(device),rel.to(device),nodes.to(device),y.to(device),ids

@torch.no_grad()
def predict(model,loader,device,use_intervention=False):
    model.eval();ys=[];probs=[];ids=[]
    for batch in loader:
        x,x2,adj,rel,nodes,y,group=batch_to_dev(batch,device)
        logits=model(x2 if use_intervention else x,adj,rel,nodes)
        ys.append(y.cpu().numpy());probs.append(logits.softmax(-1).cpu().numpy());ids.extend(group)
    return np.concatenate(ys),np.concatenate(probs),ids

def metrics(y,p):
    pred=p.argmax(1)
    result=dict(n=len(y),accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
                weighted_f1=float(f1_score(y,pred,average='weighted',zero_division=0)))
    try:result['macro_ovr_auroc']=float(roc_auc_score(y,p,multi_class='ovr',labels=list(range(7)),average='macro'))
    except ValueError:result['macro_ovr_auroc']=None
    mel=(y==CODES.index('mel')).astype(int)
    if len(np.unique(mel))==2:
        result['melanoma_ovr_auroc']=float(roc_auc_score(mel,p[:,CODES.index('mel')]))
        result['melanoma_ovr_auprc']=float(average_precision_score(mel,p[:,CODES.index('mel')]))
        result['melanoma_recall_argmax']=float(np.mean(pred[mel==1]==CODES.index('mel')))
    else:
        result.update(melanoma_ovr_auroc=None,melanoma_ovr_auprc=None,melanoma_recall_argmax=None)
    return result

def save_predictions(y,p,ids,path):
    frame=pd.DataFrame({'image_id':ids,'y_true':y,'y_pred':p.argmax(1)})
    for k,code in enumerate(CODES):frame['prob_'+code]=p[:,k]
    frame.to_csv(path,index=False)

def confusion_png(y,p,title,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7))
    ConfusionMatrixDisplay(confusion_matrix(y,p.argmax(1),labels=range(7)),display_labels=CODES).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set_title(title);fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)

def _train_one(variant,train_ds,val_ds,out,epochs,device,seed,batch,lr):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    model=BRIGNet(variant,feat_dim=train_ds.x.shape[-1]).to(device)
    tr=DataLoader(train_ds,batch_size=batch,shuffle=True,num_workers=0)
    va=DataLoader(val_ds,batch_size=batch,shuffle=False,num_workers=0)
    counts=np.bincount(train_ds.y,minlength=7)
    weights=(np.sum(counts)/(7*np.maximum(counts,1)))**.5
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device,dtype=torch.float32))
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    best=-1;history=[]
    for e in range(epochs):
        model.train();total=0;n=0
        for batch_x in tr:
            x,x2,adj,rel,nodes,y,_=batch_to_dev(batch_x,device)
            optim.zero_grad(set_to_none=True)
            logit=model(x,adj,rel,nodes)
            loss=criterion(logit,y)
            if variant in ('typed_aug','typed_inv'):
                other=model(x2,adj,rel,nodes)
                loss=.5*(loss+criterion(other,y))
                if variant=='typed_inv':loss=loss+.15*js_divergence(logit,other)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);optim.step()
            total+=float(loss.item())*len(y);n+=len(y)
        yy,pp,_=predict(model,va,device)
        mf1=float(f1_score(yy,pp.argmax(1),average='macro',zero_division=0))
        history.append({'epoch':e+1,'train_loss':total/max(1,n),'val_macro_f1':mf1})
        print(variant,history[-1],flush=True)
        if mf1>best:
            best=mf1
            torch.save({'variant':variant,'state':model.state_dict(),'feat_dim':train_ds.x.shape[-1],
                        'val_macro_f1':best,'seed':seed},out/f'{variant}_best.pt')
    (out/f'{variant}_history.json').write_text(json.dumps(history,indent=2))
    checkpoint=torch.load(out/f'{variant}_best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['state']);return model

def bootstrap_auc_difference(a,b,y,seed=42,repetitions=400):
    rng=np.random.default_rng(seed);d=[];label=(np.asarray(y)==4).astype(int)
    for _ in range(repetitions):
        ix=rng.integers(0,len(y),len(y))
        if len(set(label[ix]))<2:continue
        d.append(roc_auc_score(label[ix],a[ix,4])-roc_auc_score(label[ix],b[ix,4]))
    if not d:return None
    return {'delta_point':float(roc_auc_score(label,a[:,4])-roc_auc_score(label,b[:,4])),
            'bootstrap_95pct_ci':np.percentile(d,[2.5,97.5]).tolist(),
            'unit':'images (not independent patients)','n_bootstrap':len(d)}

def train(cache,out,epochs=5,batch=64,seed=42,lr=.001,variants=None,device=None):
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cache=Path(cache);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train_ds=Cached(cache/'graphs_train.npz');val_ds=Cached(cache/'graphs_val.npz');test_ds=Cached(cache/'graphs_test.npz')
    if variants is None:variants=['cnn_features','gat','typed','typed_aug','typed_inv']
    results=[];test_cache={}
    for variant in variants:
        model=_train_one(variant,train_ds,val_ds,out,epochs,device,seed,batch,lr)
        te=DataLoader(test_ds,batch_size=batch,num_workers=0)
        y,p,ids=predict(model,te,device)
        cy,cp,_=predict(model,te,device,use_intervention=True)
        assert np.array_equal(y,cy)
        m=metrics(y,p);corr=metrics(cy,cp)
        m['model']=variant;m['corrupted_macro_f1']=corr['macro_f1']
        m['corrupted_melanoma_auc']=corr['melanoma_ovr_auroc']
        m['prediction_drift_mae']=float(np.mean(np.abs(p-cp)))
        m['data_split']='lesion_disjoint';results.append(m);test_cache[variant]=(y,p,ids)
        save_predictions(y,p,ids,out/f'{variant}_test_predictions.csv')
        confusion_png(y,p,variant+' - held-out test',out/f'{variant}_confusion.png')
        (out/f'{variant}_metrics.json').write_text(json.dumps(m,indent=2))
        (out/f'{variant}_classification_report.txt').write_text(classification_report(y,p.argmax(1),labels=list(range(7)),target_names=NAMES,zero_division=0))
        print('HELD OUT TEST',variant,m,flush=True)
    pd.DataFrame(results).to_csv(out/'model_comparison.csv',index=False)
    if 'typed_inv' in test_cache and 'gat' in test_cache:
        y,a,_=test_cache['typed_inv'];yb,b,_=test_cache['gat'];assert np.array_equal(y,yb)
        cmp=bootstrap_auc_difference(a,b,y,seed)
        (out/'paired_auc_comparison.json').write_text(json.dumps(cmp,indent=2))
    (out/'experiment_manifest.json').write_text(json.dumps({'dataset':'HAM10000','n_train':len(train_ds),'n_val':len(val_ds),'n_test':len(test_ds),
           'variants':variants,'epochs':epochs,'seed':seed,'encoder_frozen':True,
           'test_evaluated_after_validation_selection':True,'clinical_use':False},indent=2))
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',default='outputs/cache');p.add_argument('--out',default='outputs/results')
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--variants',nargs='+',default=['cnn_features','gat','typed','typed_aug','typed_inv'])
    a=p.parse_args();train(a.cache,a.out,a.epochs,a.batch,a.seed,a.lr,a.variants)
if __name__=='__main__':main()
