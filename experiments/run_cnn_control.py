"""Matched image-only fusion control using frozen checkpoints and saved outer scores."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_curve
from torchvision.models import efficientnet_b0

from run_fusion import FOLDS, DATA, RUNS, SIZE, P_COLS, PERT_COLS, CODES, amp, batches, input_rgb, operating_point
from run_folds import write_json
from src.train_graph import metrics
from summarize import bootstrap_metrics, bootstrap_weights, comparisons, load_run

OUT = RUNS / "cnn_control"


@torch.inference_mode()
def efficient_validation(folder, images, ix):
    model = efficientnet_b0()
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 7)
    model.load_state_dict(torch.load(folder / "efficientnet_b0.pt", map_location="cpu", weights_only=True)["state"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    x = torch.as_tensor(images[ix], device="cuda")
    mean = torch.tensor([.485, .456, .406], device="cuda")[None,:,None,None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None,:,None,None]
    with amp():
        return np.concatenate([
            model((input_rgb(x, batch)-mean)/std).float().softmax(1).cpu().numpy()
            for batch in batches(torch.arange(len(x), device="cuda"), 32)
        ]).astype(float)


def macro(y, probabilities):
    return f1_score(y, probabilities.argmax(1), labels=range(len(CODES)), average="macro", zero_division=0)


def run():
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(exist_ok=True)
    saved = RUNS / "fusion"
    prior = json.loads((saved / "summary.json").read_text())
    grid = prior["grid"]
    cnn, _ = load_run(FOLDS, "resnet18")
    efficient, reports = load_run(FOLDS, "efficientnet_b0")
    mixed = pd.read_csv(saved / "fusion_out_of_fold.csv")
    keys = ["image_id", "target", "partition_group", "fold"]
    for frame in (cnn, efficient, mixed):
        frame.sort_values("image_id", inplace=True, ignore_index=True)
    assert cnn[keys].equals(efficient[keys]) and cnn[keys].equals(mixed[keys])
    assert len(cnn) == cnn.image_id.nunique() == 10015
    cache = DATA / f"cache_{SIZE}"
    images = np.load(cache / "images.npy", mmap_mode="r")
    ids = (cache / "image_ids.txt").read_text().splitlines()
    parts, chosen = [], []
    for n, folder in enumerate(FOLDS, 1):
        manifest = pd.read_csv(folder / "manifest.csv")
        assert manifest.image_id.tolist() == ids
        assert manifest.groupby("partition_group").split.nunique().max() == 1
        ix = np.flatnonzero(manifest.split.eq("val"))
        val = pd.read_csv(saved / f"fold{n}_validation_predictions.csv").set_index("image_id")
        val = val.loc[manifest.image_id.iloc[ix]]
        yv = manifest.dx.iloc[ix].map(CODES.index).to_numpy()
        assert np.array_equal(val.target, yv)
        pc = val[["cnn_"+key for key in P_COLS]].to_numpy()
        pe = efficient_validation(folder, images, ix)
        expected = max(ep["validation_macro_f1"] for ep in reports[n-1]["history"])
        assert np.isclose(macro(yv, pe), expected, atol=1e-10, rtol=0), (n, macro(yv, pe), expected)
        path = [macro(yv, (1-w)*pc+w*pe) for w in grid]
        best = int(np.argmax(path))
        w = grid[best]
        a = cnn.loc[cnn.fold.eq(n)].copy()
        b = efficient.loc[efficient.fold.eq(n)]
        for cols in (P_COLS, PERT_COLS):
            a[cols] = (1-w)*a[cols].to_numpy() + w*b[cols].to_numpy()
        a["prediction"] = a[P_COLS].to_numpy().argmax(1)
        valid_mel = ((1-w)*pc+w*pe)[:, CODES.index("mel")]
        _, tpr, thresholds = roc_curve(yv == CODES.index("mel"), valid_mel)
        cutoffs = {}
        for target in (.8,.9):
            j = int(np.flatnonzero(tpr >= target)[0])
            cutoffs[str(target)] = float(thresholds[j])
            a[f"mel_{target}"] = a.p_mel >= thresholds[j]
        for i, col in enumerate(P_COLS):
            val[f"efficientnet_{col}"] = pe[:, i]
        val.to_csv(OUT / f"fold{n}_validation_predictions.csv")
        a.to_csv(OUT / f"fold{n}_test_predictions.csv", index=False)
        parts.append(a)
        chosen.append(dict(fold=n, efficientnet_weight=w, validation_grid=path, melanoma_thresholds=cutoffs,
                           validation_efficientnet_macro_f1=expected))
        print(f"Fold {n} EfficientNet weight {w:.2f}", flush=True)
    control = pd.concat(parts).sort_values("image_id", ignore_index=True)
    assert control[keys].equals(cnn[keys])
    w = bootstrap_weights(cnn, prior["n_bootstrap"])
    values = {name: bootstrap_metrics(f, w) for name,f in
              [("control",control),("cnn",cnn),("mixed",mixed)]}
    def report(frame):
        y = frame.target.to_numpy()
        return dict(metrics(y, frame[P_COLS].to_numpy()),
                    melanoma_operating_point_90=operating_point(y,frame["mel_0.9"].to_numpy(bool)))
    result = dict(folds=chosen, grid=grid, primary=prior["primary"], n_bootstrap=prior["n_bootstrap"],
        cnn_cnn=report(control), cnn_gnn=report(mixed), resnet18=report(cnn),
        paired_cnn_cnn_minus_resnet18=comparisons(control,cnn,values["control"],values["cnn"]),
        paired_cnn_gnn_minus_cnn_cnn=comparisons(mixed,control,values["mixed"],values["control"]))
    control.to_csv(OUT / "cnn_cnn_out_of_fold.csv", index=False)
    write_json(OUT / "summary.json", result)


if __name__ == "__main__":
    run()
