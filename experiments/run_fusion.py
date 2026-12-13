"""Fit a fold-specific probability blend on inner validation and score saved outer predictions."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_curve
from torchvision.models import resnet18

from prepare_folds import DATA, RUNS, SIZE
from run_folds import GraphModel, amp, batches, cache_graphs, graph_input, input_rgb, write_json
from src.dataset import CODES
from src.train_graph import metrics
from summarize import P_COLS, PERT_COLS, bootstrap_metrics, bootstrap_weights, comparisons, load_run

OUT = RUNS / "fusion"
FOLDS = [RUNS / f"fold{i}" for i in range(1, 6)]


@torch.inference_mode()
def validation_predictions(folder, manifest, cache):
    indices = np.flatnonzero(manifest.split.eq("val"))
    ids = manifest.image_id.to_numpy()[indices]
    images = np.load(cache / "images.npy", mmap_mode="r")[indices]
    partitions = np.load(cache / "partitions.npy", mmap_mode="r")[indices]
    masks = np.load(folder / "predicted_masks.npy", mmap_mode="r")[indices]
    image_tensor = torch.as_tensor(images, device="cuda")
    graphs, _ = cache_graphs(folder, images, image_tensor, masks, ids, 42, partitions=partitions)
    cnn = resnet18()
    cnn.fc = torch.nn.Linear(cnn.fc.in_features, 7)
    cnn = cnn.cuda().eval().to(memory_format=torch.channels_last)
    graph = GraphModel("typed_inv").cuda().eval()
    for model, name in [(cnn, "resnet18"), (graph, "typed_inv")]:
        state = torch.load(folder / f"{name}.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state["state"])
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    rows = torch.arange(len(indices), device="cuda")
    with amp():
        pc = np.concatenate([cnn((input_rgb(image_tensor, i)-mean)/std).float().softmax(1).cpu().numpy()
                             for i in batches(rows, 32)])
        pg = np.concatenate([graph(*graph_input(graphs, i)).float().softmax(1).cpu().numpy()
                             for i in batches(rows, 64)])
    labels = manifest.dx.map(CODES.index).to_numpy()[indices]
    for scores, name in [(pc, "resnet18"), (pg, "typed_inv")]:
        actual = f1_score(labels, scores.argmax(1), labels=range(7), average="macro", zero_division=0)
        report = json.loads((folder / f"{name}.json").read_text())
        expected = max(ep["validation_macro_f1"] for ep in report["history"])
        if not np.isclose(actual, expected, atol=1e-10, rtol=0):
            raise RuntimeError(f"{folder.name} {name} validation replay differs: {actual} vs {expected}")
    frame = pd.DataFrame({"image_id": ids, "target": labels})
    for k, col in enumerate(P_COLS):
        frame[f"cnn_{col}"] = pc[:, k]
        frame[f"graph_{col}"] = pg[:, k]
    frame.to_csv(OUT / f"{folder.name}_validation_predictions.csv", index=False)
    return labels, pc.astype(float), pg.astype(float)


def operating_point(y, called):
    mel = y == CODES.index("mel")
    tp, fp = int(sum(mel & called)), int(sum(~mel & called))
    return dict(tp=tp, fp=fp, positives=int(sum(mel)), negatives=int(sum(~mel)),
                sensitivity=tp/sum(mel), specificity=1-fp/sum(~mel), precision=tp/max(tp+fp,1))


def run():
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    cnn, _ = load_run(FOLDS, "resnet18")
    graph, _ = load_run(FOLDS, "typed_inv")
    cnn = cnn.sort_values("image_id").reset_index(drop=True)
    graph = graph.sort_values("image_id").reset_index(drop=True)
    assert len(cnn) == 10015 and cnn[["image_id","target","partition_group","fold"]].equals(
        graph[["image_id","target","partition_group","fold"]])
    cache = DATA / f"cache_{SIZE}"
    cache_ids = (cache / "image_ids.txt").read_text().splitlines()
    chosen, parts = [], []
    grid = np.linspace(0, 1, 21)
    for number, folder in enumerate(FOLDS, 1):
        manifest = pd.read_csv(folder / "manifest.csv")
        assert manifest.image_id.tolist() == cache_ids
        assert manifest.groupby("partition_group").split.nunique().max() == 1
        yv, pc, pg = validation_predictions(folder, manifest, cache)
        path = [f1_score(yv, ((1-w)*pc+w*pg).argmax(1), labels=range(7), average="macro", zero_division=0)
                for w in grid]
        # Ascending grid and first maximum give preference to the CNN in a tie.
        best = int(np.argmax(path))
        w = float(grid[best])
        valid = (1-w)*pc + w*pg
        a = cnn.loc[cnn.fold.eq(number)].copy()
        b = graph.loc[graph.fold.eq(number)]
        for cols in (P_COLS, PERT_COLS):
            a[cols] = (1-w)*a[cols].to_numpy() + w*b[cols].to_numpy()
        a["prediction"] = a[P_COLS].to_numpy().argmax(1)
        _, tpr, thresholds = roc_curve(yv == CODES.index("mel"), valid[:, CODES.index("mel")])
        chosen_thresholds = {}
        for target in (0.8, 0.9):
            j = int(np.flatnonzero(tpr >= target)[0])
            chosen_thresholds[str(target)] = float(thresholds[j])
            a[f"mel_{target}"] = a.p_mel >= thresholds[j]
        a.to_csv(OUT / f"{folder.name}_test_predictions.csv", index=False)
        parts.append(a)
        chosen.append(dict(fold=number, graph_weight=w, validation_macro_f1=float(path[best]),
                           resnet_validation_macro_f1=float(path[0]), validation_grid=path,
                           melanoma_thresholds=chosen_thresholds))
        print(folder.name, "selected graph weight", w, flush=True)
    fused = pd.concat(parts).sort_values("image_id").reset_index(drop=True)
    y = fused.target.to_numpy()
    weights = bootstrap_weights(cnn, 1000)
    bs_f, bs_c = [bootstrap_metrics(f, weights) for f in (fused, cnn)]
    paired = comparisons(fused, cnn, bs_f, bs_c)
    def reported(frame):
        return dict(metrics(y, frame[P_COLS].to_numpy()),
                    melanoma_operating_point_90=operating_point(y, frame["mel_0.9"].to_numpy(bool)))
    result = dict(folds=chosen, grid=grid.tolist(), primary="pooled seven-class macro-F1",
                  n_bootstrap=1000, fusion=reported(fused), resnet18=reported(cnn),
                  paired_fusion_minus_resnet18=paired)
    fused.to_csv(OUT / "fusion_out_of_fold.csv", index=False)
    write_json(OUT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    run()
