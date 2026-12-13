"""HAM10000 metadata, lesion-disjoint splits, and image/mask lookup.

The mask collection was released separately from the 2018 image dataset.
Data licensing: CC BY-NC 4.0; not bundled in this code repository.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

CODES = ['akiec','bcc','bkl','df','mel','nv','vasc']
NAMES = ['Actinic keratoses / IEC','Basal cell carcinoma','Benign keratosis',
         'Dermatofibroma','Melanoma','Melanocytic nevus','Vascular lesion']


def download(root):
    """Download two public Kaggle datasets (may require Kaggle login)."""
    import kagglehub
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    references = {
        'images': 'kmader/skin-cancer-mnist-ham10000',
        'masks': 'tschandl/ham10000-lesion-segmentations'
    }
    for name, slug in references.items():
        print(f'KaggleHub downloading {slug} ...',flush=True)
        dest = kagglehub.dataset_download(slug)
        (root/f'{name}_download_path.txt').write_text(str(dest))
        print(f'{name}: {dest}')
    print('Dataset paths saved. Pass --images-root and --masks-root to prepare.')


def load_metadata(metadata):
    path=Path(metadata)
    if not path.exists(): raise FileNotFoundError(path)
    df=pd.read_csv(path,sep='\t' if path.suffix.lower()=='.tab' else ',')
    needed={'image_id','lesion_id','dx'}
    if not needed.issubset(df): raise ValueError(f'Missing columns {needed-set(df.columns)} in {metadata}')
    if df.image_id.duplicated().any():raise ValueError('Repeated image IDs in metadata')
    if not set(df.dx).issubset(CODES): raise ValueError('Unexpected classes in metadata')
    return df


def image_index(root):
    root=Path(root)
    out={}
    for p in root.rglob('*'):
        if p.suffix.lower() not in ('.jpg','.jpeg'):continue
        if p.stem.startswith('ISIC_'):out.setdefault(p.stem,str(p))
    return out


def mask_index(root):
    root=Path(root);out={}
    for p in root.rglob('*'):
        if p.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp'):continue
        stem=p.stem
        if not stem.startswith('ISIC_'):continue
        image_id=stem.split('_')[:2]
        if len(image_id)<2:continue
        key='_'.join(image_id)
        # Prefer PNG over JPEG, and specifically named segmentation files.
        if key not in out or 'seg' in p.stem.lower(): out[key]=str(p)
    return out


def _group_splits(df,seed):
    # All images for one lesion stay together. Some lesion IDs have multiple views.
    mixed=df.groupby('lesion_id').dx.nunique()
    if mixed.max()>1:raise ValueError('Inconsistent diagnoses for same lesion; audit before proceeding')
    groups=df.groupby('lesion_id',as_index=False).agg(dx=('dx','first'))
    a,b=train_test_split(groups,test_size=.30,stratify=groups.dx,random_state=seed)
    v,t=train_test_split(b,test_size=.5,stratify=b.dx,random_state=seed)
    bins=dict(zip(a.lesion_id,['train']*len(a)))
    bins.update(dict(zip(v.lesion_id,['val']*len(v))))
    bins.update(dict(zip(t.lesion_id,['test']*len(t))))
    return df.lesion_id.map(bins)


def _subset_by_lesions(df, limit, seed):
    if limit<=0 or len(df)<=limit:return df
    rng=np.random.default_rng(seed); parts=[]
    # Sample groups within each class so split remains approximately stratified.
    for code in CODES:
        x=df[df.dx==code]
        if x.empty:continue
        target=max(1,round(limit * len(x)/len(df)))
        groups=x.lesion_id.unique().copy();rng.shuffle(groups)
        keep=[];n=0
        for lid in groups:
            rows=x[x.lesion_id==lid]
            if n>=target:break
            keep.append(rows);n+=len(rows)
        parts.extend(keep)
    out=pd.concat(parts).sort_values('image_id').copy()
    return out


def prepare(metadata,images_root,masks_root,out,seed=42,limit_train=0,limit_val=0,limit_test=0):
    df=load_metadata(metadata);ii=image_index(images_root);mm=mask_index(masks_root)
    df=df.copy()
    df['image_path']=df.image_id.map(ii); df['mask_path']=df.image_id.map(mm)
    missing_images=df.image_path.isna().sum();missing_masks=df.mask_path.isna().sum()
    if missing_images or missing_masks:
        e1=df[df.image_path.isna()].image_id.head(3).tolist()
        e2=df[df.mask_path.isna()].image_id.head(3).tolist()
        raise ValueError(f'Dataset incomplete: missing images={missing_images} example {e1}; '
                         f'missing masks={missing_masks} example {e2}. Check folders/extraction.')
    df['split']=_group_splits(df,seed)
    full_counts=df.groupby('split').size().to_dict()
    chunks=[]
    for split,limit in [('train',limit_train),('val',limit_val),('test',limit_test)]:
        part=df[df.split==split]
        chunks.append(_subset_by_lesions(part,limit,seed+{'train':1,'val':2,'test':3}[split]))
    df=pd.concat(chunks).sort_values('image_id')
    assert df.groupby('lesion_id').split.nunique().max()==1
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'manifest.csv',index=False)
    audit={'source_images':len(ii),'source_masks':len(mm),'source_metadata':len(load_metadata(metadata)),
           'full_split_counts':full_counts,'selected_split_counts':df.groupby('split').size().to_dict(),
           'selected_class_counts':{s:df[df.split==s].dx.value_counts().to_dict() for s in ['train','val','test']},
           'lesion_overlap':False,'seed':seed,'selection_limits':{'train':limit_train,'val':limit_val,'test':limit_test},
           'warning':'Patient-disjointness cannot be established from HAM10000 lesion_id alone.'}
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    return df


def load_img(path,size=128):
    return np.array(Image.open(path).convert('RGB').resize((size,size),Image.Resampling.BILINEAR))


def load_mask(path,size=128):
    x=np.array(Image.open(path).convert('L').resize((size,size),Image.Resampling.NEAREST))
    return (x>127).astype(np.uint8)


def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True)
    d=sp.add_parser('download');d.add_argument('--root',default='data')
    q=sp.add_parser('prepare');q.add_argument('--metadata',required=True);q.add_argument('--images-root',required=True)
    q.add_argument('--masks-root',required=True);q.add_argument('--out',default='outputs');q.add_argument('--seed',type=int,default=42)
    for k in ['train','val','test']:q.add_argument('--limit-'+k,type=int,default=0)
    a=p.parse_args();download(a.root) if a.cmd=='download' else prepare(
        a.metadata,a.images_root,a.masks_root,a.out,a.seed,a.limit_train,a.limit_val,a.limit_test)

if __name__=='__main__':main()
