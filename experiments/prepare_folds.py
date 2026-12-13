"""Build audited, reproducible HAM10000 fold manifests from public archives."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.dataset import _group_splits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
SIZE = 128


def index(z, suffix):
    paths = {}
    for info in z.infolist():
        name = Path(info.filename).name
        match = re.fullmatch(fr"(ISIC_\d+){suffix}", name, re.IGNORECASE)
        if match:
            paths.setdefault(match[1], info)
    return paths


def build(archive):
    with zipfile.ZipFile(archive) as images, zipfile.ZipFile(DATA / "masks.zip") as masks:
        metadata = [n for n in images.namelist() if Path(n).name.lower() == "ham10000_metadata.csv"][0]
        df = pd.read_csv(images.open(metadata)).sort_values("image_id").reset_index(drop=True)
        photos = index(images, r"\.jpg")
        outlines = index(masks, r"(?:_segmentation)?\.png")
        assert len(df) == df.image_id.nunique() == 10015
        assert df.lesion_id.notna().all()
        assert set(df.image_id) <= photos.keys() and set(df.image_id) <= outlines.keys()
        for kind in ["images", "masks"]:
            (DATA / kind).mkdir(exist_ok=True)
        hashes = []
        for image_id in df.image_id:
            photo = images.read(photos[image_id])
            hashes.append(hashlib.sha256(photo).hexdigest())
            jpg = DATA / "images" / f"{image_id}.jpg"
            png = DATA / "masks" / f"{image_id}.png"
            if not jpg.exists():
                jpg.write_bytes(photo)
            if not png.exists():
                png.write_bytes(masks.read(outlines[image_id]))
    df["jpeg_sha256"] = hashes
    df["image_path"] = [str(DATA / "images" / f"{x}.jpg") for x in df.image_id]
    df["mask_path"] = [str(DATA / "masks" / f"{x}.png") for x in df.image_id]
    RUNS.mkdir(exist_ok=True)
    old = df.assign(split=_group_splits(df, 42))
    test = old[old.split == "test"]
    old.to_csv(RUNS / "reconstructed_seed42_manifest.csv", index=False)

    parent = {x: x for x in df.lesion_id}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    conflicts = set()
    for _, dup in df[df.jpeg_sha256.duplicated(keep=False)].groupby("jpeg_sha256"):
        ids = dup.lesion_id.unique()
        if dup.dx.nunique() > 1:
            conflicts.update(ids)
        else:
            for i in ids[1:]:
                parent[root(i)] = root(ids[0])
    df = df[~df.lesion_id.isin(conflicts)].copy().reset_index(drop=True)
    df["partition_group"] = df.lesion_id.map(root)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    audit = dict(metadata_images=len(old), mask_ids=len(outlines), matched_mask_ids=len(old),
                 retained_images=len(df), removed_conflicting_images=len(old)-len(df),
                 duplicate_images=int(old.jpeg_sha256.duplicated(keep=False).sum()),
                 original_reconstruction=dict(
                     sizes=old.split.value_counts().to_dict(),
                     melanoma_test=int((test.dx == "mel").sum()),
                     candidate_test_mask_overlap=int(test.image_id.isin(outlines).sum()),
                     train_test_jpeg_overlap=len(set(old[old.split == "train"].jpeg_sha256) & set(test.jpeg_sha256))),
                 scope="Image IDs, lesion IDs, and exact JPEG hashes; original fitted checkpoint training manifest unavailable.",
                 folds=[])
    assigned_test_ids = []
    for f, (dev, test_idx) in enumerate(outer.split(df, df.dx, df.partition_group), 1):
        part = df.iloc[dev]
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=f-1)
        tr, va = next(inner.split(part, part.dx, part.partition_group))
        fold = df.copy()
        fold["split"] = ""
        fold.loc[dev[tr], "split"] = "train"
        fold.loc[dev[va], "split"] = "val"
        fold.loc[test_idx, "split"] = "test"
        assert set(fold.split) == {"train", "val", "test"}
        for key in ["image_id", "lesion_id", "jpeg_sha256"]:
            assert fold.groupby(key).split.nunique().max() == 1, key
        training, validation, testing = [fold[fold.split == x] for x in ["train", "val", "test"]]
        assigned_test_ids.extend(testing.image_id.tolist())
        path = RUNS / f"fold{f}"
        path.mkdir(exist_ok=True)
        fold.to_csv(path / "manifest.csv", index=False)
        audit["folds"].append(dict(fold=f, sizes=fold.split.value_counts().to_dict(),
                                   classes={k: v.dx.value_counts().to_dict() for k,v in fold.groupby("split")},
                                   raw_test_mask_availability=len(testing),
                                   train_test_image_overlap=len(set(training.image_id) & set(testing.image_id)),
                                   train_test_lesion_overlap=len(set(training.lesion_id) & set(testing.lesion_id)),
                                   train_test_jpeg_overlap=len(set(training.jpeg_sha256) & set(testing.jpeg_sha256)),
                                   validation_test_image_overlap=len(set(validation.image_id) & set(testing.image_id)),
                                   validation_test_lesion_overlap=len(set(validation.lesion_id) & set(testing.lesion_id)),
                                   validation_test_jpeg_overlap=len(set(validation.jpeg_sha256) & set(testing.jpeg_sha256))))
    assert len(assigned_test_ids) == len(set(assigned_test_ids)) == len(df)
    audit["test_images_assigned_once"] = len(assigned_test_ids)
    (RUNS / "segmentation_overlap.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image-archive",type=Path,default=DATA/"ham10000.zip")
    build(parser.parse_args().image_archive)
