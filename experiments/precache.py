"""Precompute resized inputs and fixed SLIC partitions before GPU training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.segmentation import slic

from prepare_folds import DATA, RUNS


def prepare(size):
    frame=pd.read_csv(RUNS/"fold1"/"manifest.csv")
    folder=DATA/f"cache_{size}"
    folder.mkdir(exist_ok=True)
    rows=len(frame)
    ids=frame.image_id.tolist()
    paths=list(zip(frame.image_path,frame.mask_path))

    def process(paths):
        photo,outline=paths
        with Image.open(photo) as im:
            x=np.asarray(im.convert("RGB").resize((size,size),Image.Resampling.BILINEAR))
        with Image.open(outline) as ma:
            y=np.asarray(ma.convert("L").resize((size,size),Image.Resampling.NEAREST))>127
        partition=slic(x.astype(np.float32)/255.0,n_segments=49,compactness=10,start_label=0,channel_axis=-1)
        if partition.max()>=64:
            raise ValueError(f"SLIC produced {partition.max()+1} superpixels for {photo}")
        return x,y,partition

    imgs=np.lib.format.open_memmap(folder/"images.npy",mode="w+",dtype=np.uint8,shape=(rows,size,size,3))
    masks=np.lib.format.open_memmap(folder/"masks.npy",mode="w+",dtype=np.uint8,shape=(rows,size,size))
    partitions=np.lib.format.open_memmap(folder/"partitions.npy",mode="w+",dtype=np.uint8,shape=(rows,size,size))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,rows,128):
            for i,(x,y,seg) in enumerate(pool.map(process,paths[start:start+128]),start):
                imgs[i]=x
                masks[i]=y
                partitions[i]=seg
            if (start+128)%2048==0 or start+128>=rows:
                print("Cached resized images, masks and SLIC",min(start+128,rows),"/",rows,flush=True)
    for m in (imgs,masks,partitions):
        m.flush()
    (folder/"image_ids.txt").write_text("\n".join(ids)+"\n",encoding="ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--size",type=int,default=128)
    prepare(p.parse_args().size)
