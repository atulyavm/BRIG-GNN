"""Real SLIC superpixel graphs with boundary/interior/context typed edges.

Features are generated with an ImageNet-pretrained ResNet18 (frozen), while
boundary masks come ONLY from U-Net predictions. Paired background interventions
preserve pixels in the lesion plus dilated protective margin.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from skimage.segmentation import slic
from torch import nn
from torch.utils.data import Dataset,DataLoader
from tqdm.auto import tqdm
from torchvision.models import resnet18, ResNet18_Weights
from .dataset import CODES,load_img,load_mask

class FeatureEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.net=nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool,base.layer1,base.layer2)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        for p in self.parameters():p.requires_grad_(False)
    def forward(self,x):return self.net((x-self.mean)/self.std)

class GraphImages(Dataset):
    def __init__(self,df,predicted_masks,size):
        self.df=df.reset_index(drop=True);self.root=Path(predicted_masks);self.size=size
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; im=load_img(r.image_path,self.size)
        pred=self.root/(r.image_id+'.png')
        if not pred.exists(): raise FileNotFoundError(f'Missing predicted segmentation: {pred}')
        mask=load_mask(pred,self.size)
        return (torch.from_numpy(im).permute(2,0,1).float()/255,
                torch.from_numpy(mask).unsqueeze(0).float(),r.image_id)


def background_intervention(image,mask,rng):
    """Non-clinical nuisance simulation outside the protected lesion boundary."""
    h,w=image.shape[:2]
    protect=cv2.dilate((mask>0).astype(np.uint8),np.ones((9,9),np.uint8))>0
    altered=image.astype(np.float32).copy()
    strength=rng.uniform(.76,1.25); offset=rng.uniform(-12,12)
    altered=np.clip(altered*strength+offset+rng.normal(0,5,image.shape),0,255).astype(np.uint8)
    if rng.random()<.7:
        hair=np.zeros((h,w),np.uint8)
        for _ in range(rng.integers(1,4)):
            x1,x2=rng.integers(0,w,2);y1,y2=rng.integers(0,h,2)
            cv2.line(hair,(int(x1),int(y1)),(int(x2),int(y2)),255,int(rng.integers(1,3)))
        altered[(hair>0)&(~protect)]=[25,25,30]
    altered[protect]=image[protect]
    return altered


RELATION_TYPES=np.array([[0,1,5],[1,2,3],[5,3,4]],dtype=np.uint8)


def build_graph(image,seg_mask,feature_map,max_nodes=64,segments=49,seg_override=None):
    """Return fixed-shape graph arrays and original SLIC region map.

    Region type: 0=interior, 1=boundary, 2=surrounding context.
    Node features = 128-dimensional ResNet + RGB3 + xy2 + mask coverage1 + rim1.
    """
    h,w=image.shape[:2]
    seg=slic(image.astype(np.float32)/255.0,n_segments=segments,compactness=10,
             start_label=0,channel_axis=-1) if seg_override is None else seg_override
    seg=seg.astype(np.int32)
    # SLIC sometimes emits fewer/more superpixels than requested.
    if int(seg.max())+1>max_nodes:
        raise ValueError(f'SLIC produced {int(seg.max())+1} nodes, exceeds max_nodes={max_nodes}; raise cap')
    n=int(seg.max())+1
    flat=seg.reshape(-1)
    counts=np.bincount(flat,minlength=n).clip(min=1).astype(np.float32)
    bnd=(cv2.dilate(seg_mask.astype(np.uint8),np.ones((5,5),np.uint8))-
         cv2.erode(seg_mask.astype(np.uint8),np.ones((5,5),np.uint8))).clip(0,1)
    occ=np.bincount(flat,weights=seg_mask.ravel(),minlength=n)/counts
    rim=np.bincount(flat,weights=bnd.ravel(),minlength=n)/counts
    regions=np.where((rim>.06)|((occ>.15)&(occ<.85)),1,np.where(occ>=.5,0,2)).astype(np.uint8)
    y,x=np.indices((h,w))
    cx=np.bincount(flat,weights=x.ravel(),minlength=n)/counts/(w-1)
    cy=np.bincount(flat,weights=y.ravel(),minlength=n)/counts/(h-1)
    rgb=np.stack([np.bincount(flat,weights=image[:,:,c].ravel(),minlength=n)/counts/255. for c in range(3)],1)
    # A stride-8 ResNet feature map is 16x16 for 128x128 input.
    fmap=np.asarray(feature_map,np.float32)
    fh,fw=fmap.shape[1:]
    low_seg=cv2.resize(seg,(fw,fh),interpolation=cv2.INTER_NEAREST).reshape(-1)
    lowcounts=np.bincount(low_seg,minlength=n).clip(min=1).astype(np.float32)
    deep=np.zeros((n,fmap.shape[0]),dtype=np.float64)
    np.add.at(deep,low_seg,fmap.reshape(fmap.shape[0],-1).T)
    deep/=lowcounts[:,None]
    feats=np.concatenate([deep,rgb,cx[:,None],cy[:,None],occ[:,None],rim[:,None]],axis=1)
    features=np.zeros((max_nodes,feats.shape[1]),np.float32);features[:n]=feats
    nodes=np.zeros(max_nodes,np.uint8);nodes[:n]=1
    region=np.full(max_nodes,3,np.uint8);region[:n]=regions
    adj=np.zeros((max_nodes,max_nodes),np.uint8)
    ys,xs=np.where(seg[:,1:]!=seg[:,:-1]);left=seg[ys,xs];right=seg[ys,xs+1]
    ys2,xs2=np.where(seg[1:,:]!=seg[:-1,:]);up=seg[ys2,xs2];down=seg[ys2+1,xs2]
    a=np.concatenate([left,up,np.arange(n)]);b=np.concatenate([right,down,np.arange(n)])
    adj[a,b]=1;adj[b,a]=1
    rel=np.zeros((max_nodes,max_nodes),np.uint8)
    ei,ej=np.nonzero(adj[:n,:n])
    rel[ei,ej]=RELATION_TYPES[regions[ei],regions[ej]]
    return features,adj,rel,nodes,region,seg


def extract(manifest,predicted_masks,out,size=128,batch=24,max_nodes=64,segments=49,
            no_pretrained=False,device=None,seed=42):
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if size%8:raise ValueError('size must be divisible by 8')
    df=pd.read_csv(manifest)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cnn=FeatureEncoder(pretrained=not no_pretrained).to(device).eval()
    for split in ('train','val','test'):
        part=df[df.split==split].copy().reset_index(drop=True)
        label_map=dict(zip(part.image_id,part.dx))
        loader=DataLoader(GraphImages(part,predicted_masks,size),batch_size=batch,shuffle=False,num_workers=2)
        data={k:[] for k in ('x','x_intervention','adj','relations','nodes','regions','y','ids')}
        for imgs,masks,ids in tqdm(loader,desc=f'Graph cache {split}'):
            imgs=(imgs.numpy()*255).round().clip(0,255).astype(np.uint8).transpose(0,2,3,1)
            masks=masks.numpy()[:,0].astype(np.uint8)
            changed=[]
            for i,(im,ma) in enumerate(zip(imgs,masks)):
                # Avoid Python hash() randomness; image_id suffix is numeric.
                rng=np.random.default_rng(seed+int(str(ids[i]).split('_')[-1]))
                changed.append(background_intervention(im,ma,rng))
            changed=np.stack(changed)
            combined=np.concatenate([imgs,changed],axis=0)
            xx=torch.from_numpy(combined.copy()).permute(0,3,1,2).float().div_(255).to(device)
            with torch.no_grad(): fmaps=cnn(xx).cpu().numpy()
            B=len(ids)
            for i in range(B):
                clean=build_graph(imgs[i],masks[i],fmaps[i],max_nodes,segments)
                pert=build_graph(changed[i],masks[i],fmaps[B+i],max_nodes,segments,seg_override=clean[-1])
                data['x'].append(clean[0].astype(np.float16));data['x_intervention'].append(pert[0].astype(np.float16))
                data['adj'].append(clean[1]);data['relations'].append(clean[2]);data['nodes'].append(clean[3]);data['regions'].append(clean[4])
                data['y'].append(CODES.index(label_map[str(ids[i])]))
                data['ids'].append(ids[i])
        obj={k:np.stack(v) for k,v in data.items()}
        np.savez(out/f'graphs_{split}.npz',**obj)
        print(split,'images',len(part),'graph shape',obj['x'].shape,flush=True)
    torch.save(cnn.cpu().state_dict(),out/'feature_encoder.pt')
    (out/'cache_config.json').write_text(json.dumps({'size':size,'segments':segments,'max_nodes':max_nodes,'pretrained':not no_pretrained,
                'encoder':'ResNet18 layer2 ImageNet' if not no_pretrained else 'random untrained encoder -- engineering only',
                'mask_source':str(predicted_masks),'n_selected':len(df)},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='outputs/manifest.csv')
    p.add_argument('--predicted-masks',default='outputs/predicted_masks');p.add_argument('--out',default='outputs/cache')
    p.add_argument('--size',type=int,default=128);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--max-nodes',type=int,default=64);p.add_argument('--segments',type=int,default=49)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--no-pretrained',action='store_true')
    a=p.parse_args();extract(a.manifest,a.predicted_masks,a.out,a.size,a.batch,a.max_nodes,a.segments,a.no_pretrained,seed=a.seed)
if __name__=='__main__':main()
