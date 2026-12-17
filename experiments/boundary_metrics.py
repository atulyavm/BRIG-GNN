"""Held-out contour metrics at native 128x128 evaluation resolution."""
from pathlib import Path
import json
import cv2
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor

def contour(x):
    x=(x>0).astype('uint8')
    return np.argwhere(x!=cv2.erode(x,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0))

def score(a,b):
    x,y=contour(a),contour(b)
    if not len(x) or not len(y):
        return [float(len(x)==len(y)),np.nan]
    u=cKDTree(x).query(y)[0]
    v=cKDTree(y).query(x)[0]
    p,r=(u<=2).mean(),(v<=2).mean()
    return [2*p*r/(p+r) if p+r else 0.,max(np.percentile(u,95),np.percentile(v,95))]

def evaluate(offset):
    cache=Path('data/cache_128')
    ids=(cache/'image_ids.txt').read_text().splitlines()
    truth=np.load(cache/'masks.npy',mmap_mode='r')
    root=Path('runs') if not offset else Path(f'runs/three_seed/offset{offset}')
    seen=set()
    rows=[]
    for fold in range(1,6):
        d=root/f'fold{fold}'
        m=pd.read_csv(d/'manifest.csv')
        assert ids==m.image_id.tolist() and m.groupby('lesion_id').split.nunique().max()==1
        assert json.loads((d/'completed.json').read_text())['seed']==41+fold+offset
        pred=np.load(d/'predicted_masks.npy',mmap_mode='r')
        assert pred.shape==truth.shape==(10015,128,128)
        for i in m.index[m.split=='test']:
            assert i not in seen
            seen.add(i)
            a,b=truth[i]>0,pred[i]>0
            rows.append([fold,*score(a,b),2*(a&b).sum()/(a.sum()+b.sum()),(a&b).sum()/(a|b).sum()])
    assert len(seen)==10015
    t=pd.DataFrame(rows,columns=['fold','boundary_f1_2px','hd95_px','dice','iou'])
    return dict(offset=offset,n=len(t),undefined_hd95=int(t.hd95_px.isna().sum()),means=t.iloc[:,1:].mean().to_dict(),fold_means=t.groupby('fold').mean().to_dict('index'))

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        res=list(pool.map(evaluate,[0,1000,2000]))
    Path('runs/boundary.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    for r in res: print(r['means'],r['undefined_hd95'])
