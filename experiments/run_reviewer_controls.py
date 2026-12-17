"""Run reviewer controls on the original held-out HAM10000 folds."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from prepare_folds import DATA, RUNS
from run_folds import cache_graphs, graph_input, replace_mask_geometry, seed_all, train_model
from src.dataset import CODES
from src.model import BRIGNet


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def capacity_control():
    """Tune width/readout size to match learned parameter count without relation inputs."""
    model = BRIGNet("gat", hidden=90)
    target = 88660
    width = 90
    layers = model.head
    hidden = width + round((target - parameter_count(model)) / (width + 8))
    model.head = nn.Sequential(nn.Linear(width, hidden), layers[1], layers[2], nn.Linear(hidden, 7))
    assert abs(parameter_count(model) - target) < 50
    return model


def shuffle_relations(graphs, seed):
    """Permute relation labels across each image's undirected edges, preserving adjacency."""
    x, changed, edges, rel, valid = graphs
    generator = np.random.default_rng(seed)
    adjacency, labels = edges.cpu().numpy(), rel.cpu().numpy()
    for edge, types in zip(adjacency, labels):
        i, j = np.nonzero(np.triu(edge))
        shuffled = generator.permutation(types[i, j])
        types[i, j] = shuffled
        types[j, i] = shuffled
    return x, changed, edges, torch.as_tensor(labels, device=rel.device), valid


def run(folds, output, offset=0):
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    cache = DATA / "cache_128"
    images, masks = [np.load(cache / f"{name}.npy") for name in ("images", "masks")]
    partitions = np.load(cache / "partitions.npy", mmap_mode="r")
    ids = (cache / "image_ids.txt").read_text().splitlines()
    images_cuda = torch.as_tensor(images, device="cuda")
    print("Parameter counts:", parameter_count(BRIGNet("typed")), parameter_count(capacity_control()), flush=True)
    root = RUNS / "three_seed" / f"offset{offset}" if offset else RUNS
    output = output or root / "review_controls"
    for fold in folds:
        original = root / f"fold{fold}"
        out = output / f"fold{fold}"
        out.mkdir(parents=True, exist_ok=True)
        manifest = pd.read_csv(original / "manifest.csv")
        assert manifest.image_id.tolist() == ids
        labels = torch.as_tensor(manifest.dx.map(CODES.index).to_numpy(copy=True), device="cuda")
        split = {s: torch.as_tensor(np.flatnonzero(manifest.split.eq(s)), device="cuda")
                 for s in ("train", "val", "test")}
        seed = 41 + fold + offset
        predicted = np.load(original / "predicted_masks.npy")
        graphs, _ = cache_graphs(out, images, images_cuda, predicted, ids, 42, partitions=partitions)

        def fit(name, build, selected_graphs, augmented=False):
            if not (out / f"{name}.json").exists():
                seed_all(seed)
                model = build().cuda()
                train_model(out, name, model,
                            lambda m, rows, altered, _: m(*graph_input(selected_graphs, rows, altered)),
                            labels, np.asarray(ids), split, seed, 5, 64, 1e-3, augmented)

        if offset:
            fit("typed_aug", lambda: BRIGNet("typed_aug"), graphs, True)
        fit("gat_capacity", capacity_control, graphs)
        fit("typed_shuffle", lambda: BRIGNet("typed"), shuffle_relations(graphs, 1024 + fold))
        fit("typed_inv_untyped_pred", lambda: BRIGNet("gat"), graphs, True)
        for source, mask in [("expert", masks), ("none", np.zeros_like(masks))]:
            alt = replace_mask_geometry(graphs, partitions, mask)
            fit(f"typed_inv_untyped_{source}", lambda: BRIGNet("gat"), alt, True)
            if offset:
                fit(f"typed_inv_{source}", lambda: BRIGNet("typed_inv"), alt, True)
            del alt
        (out / "review_controls_complete.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(1, 6)))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--offset", type=int, choices=[0,1000,2000], default=0)
    args = p.parse_args()
    run(args.folds, args.output, args.offset)
