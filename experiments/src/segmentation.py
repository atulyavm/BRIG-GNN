"""Small U-Net, split-safe training and predicted-mask inference.
Never use expert validation/test masks for classifier inference.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from .dataset import load_img,load_mask

class Conv(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),
                               nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
    def forward(self,x):return self.net(x)

class UNet(nn.Module):
    def __init__(self,base=16):
        super().__init__()
        b=base
        self.c1=Conv(3,b);self.c2=Conv(b,b*2);self.c3=Conv(b*2,b*4)
        self.up2=Conv(b*6,b*2);self.up1=Conv(b*3,b);self.head=nn.Conv2d(b,1,1)
        self.pool=nn.MaxPool2d(2)
    def forward(self,x):
        x1=self.c1(x);x2=self.c2(self.pool(x1));x3=self.c3(self.pool(x2))
        x=self.up2(torch.cat([nn.functional.interpolate(x3,size=x2.shape[-2:],mode='bilinear',align_corners=False),x2],1))
        x=self.up1(torch.cat([nn.functional.interpolate(x,size=x1.shape[-2:],mode='bilinear',align_corners=False),x1],1))
        return self.head(x)

class SegData(Dataset):
    def __init__(self,df,size,augment=False):self.df=df.reset_index(drop=True);self.size=size;self.augment=augment
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i];im=load_img(r.image_path,self.size);mask=load_mask(r.mask_path,self.size)
        if self.augment:
            if random.random()<.5:im=np.flip(im,1);mask=np.flip(mask,1)
            if random.random()<.5:im=np.flip(im,0);mask=np.flip(mask,0)
        a=torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float()/255
        b=torch.from_numpy(np.ascontiguousarray(mask))[None].float()
        return a,b

@torch.no_grad()
def dice_score(model,dl,device):
    # Threshold is selected using validation masks ONLY.
    model.eval();thresholds=(.30,.40,.50,.60,.70)
    totals=np.zeros(len(thresholds),dtype=np.float64);n=0
    for x,y in dl:
        probability=model(x.to(device)).sigmoid()
        yt=y.to(device)
        for idx,t in enumerate(thresholds):
            pred=(probability>t).float()
            d=(2*(pred*yt).sum((1,2,3))+1)/((pred+yt).sum((1,2,3))+1)
            totals[idx]+=d.sum().item()
        n+=len(y)
    i=int(np.argmax(totals))
    return float(totals[i]/max(n,1)),float(thresholds[i])

def train(manifest,out,epochs=4,batch=32,size=128,device=None):
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu');torch.manual_seed(42)
    df=pd.read_csv(manifest);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr=DataLoader(SegData(df[df.split=='train'],size,True),batch_size=batch,shuffle=True,num_workers=2)
    va=DataLoader(SegData(df[df.split=='val'],size),batch_size=batch,num_workers=2)
    model=UNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001);best=-1;hist=[]
    for epoch in range(epochs):
        model.train();sumloss=0;num=0
        for x,y in tqdm(tr,desc=f'U-Net {epoch+1}/{epochs}',leave=False):
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            logits=model(x); bce=nn.functional.binary_cross_entropy_with_logits(logits,y)
            probs=logits.sigmoid();dice=1-(2*(probs*y).sum((1,2,3))+1).div((probs+y).sum((1,2,3))+1).mean()
            loss=bce+dice;loss.backward();opt.step();sumloss+=loss.item()*len(y);num+=len(y)
        score,threshold=dice_score(model,va,device);hist.append({'epoch':epoch+1,'loss':sumloss/max(num,1),'val_dice':score,'threshold':threshold})
        print('segmentation',hist[-1],flush=True)
        if score>best:
            best=score;torch.save({'state':model.state_dict(),'size':size,'val_dice':score,'threshold':threshold,'trained_on':'train_only'},out/'segmenter.pt')
    (out/'segmentation_history.json').write_text(json.dumps(hist,indent=2))
    return out/'segmenter.pt'

@torch.no_grad()
def predict(manifest,weights,out,batch=32,device=None):
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load(weights,map_location='cpu',weights_only=False)
    size=checkpoint['size'];model=UNet().to(device);model.load_state_dict(checkpoint['state']);model.eval()
    df=pd.read_csv(manifest);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Use only images to infer masks. Expert masks are not accessed at inference.
    loader=DataLoader(SegDataImages(df,size),batch_size=batch,num_workers=2,shuffle=False)
    reports=[]
    for xs,ids in tqdm(loader,desc='Predict masks'):
        outp=(model(xs.to(device)).sigmoid()>float(checkpoint.get('threshold',.5))).byte().cpu().numpy()[:,0]
        for arr,im_id in zip(outp,ids):
            frac=float(arr.mean()); reports.append({'image_id':im_id,'fraction':frac})
            cv2.imwrite(str(out/f'{im_id}.png'),arr*255)
    pd.DataFrame(reports).to_csv(out/'coverage.csv',index=False)
    bad=sum(not (.01<=r['fraction']<=.98) for r in reports)
    (out/'mask_quality.json').write_text(json.dumps({'n':len(reports),'degenerate_masks':bad,'note':'Visual inspection and independent Dice are required.'},indent=2))
    if bad>0:print(f'WARNING: {bad} predicted masks have out-of-range coverage. Inspect before scientific use.')

class SegDataImages(Dataset):
    def __init__(self,df,size):self.df=df.reset_index(drop=True);self.size=size
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i];x=load_img(r.image_path,self.size)
        return torch.from_numpy(x).permute(2,0,1).float()/255,r.image_id

def main():
    p=argparse.ArgumentParser();q=p.add_subparsers(dest='cmd',required=True)
    a=q.add_parser('train');a.add_argument('--manifest',default='outputs/manifest.csv');a.add_argument('--out',default='outputs');a.add_argument('--epochs',type=int,default=4);a.add_argument('--batch',type=int,default=32);a.add_argument('--size',type=int,default=128)
    b=q.add_parser('predict');b.add_argument('--manifest',default='outputs/manifest.csv');b.add_argument('--weights',default='outputs/segmenter.pt');b.add_argument('--out',default='outputs/predicted_masks');b.add_argument('--batch',type=int,default=32)
    args=p.parse_args()
    if args.cmd=='train':train(args.manifest,args.out,args.epochs,args.batch,args.size)
    else:predict(args.manifest,args.weights,args.out,args.batch)
if __name__=='__main__':main()
