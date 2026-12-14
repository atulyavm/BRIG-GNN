"""Fit the same validation-only fusion rule and summarize three training seed schedules."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from reviewer_statistics import macro_f1
from src.dataset import CODES
from summarize import bootstrap_weights

RUNS = Path(__file__).resolve().parent / "runs"
PROBS = [f"p_{code}" for code in CODES]
MODELS = ["gat", "typed", "typed_inv", "resnet18", "efficientnet_b0"]
CONTRASTS = {
    "typed_minus_gat": ("typed", "gat"),
    "brig_minus_resnet18": ("typed_inv", "resnet18"),
    "cnn_gnn_minus_cnn_cnn": ("cnn_gnn", "cnn_cnn"),
}
KEYS = ["image_id", "target", "fold", "partition_group"]


def checked_predictions(path, ids, truth):
    predictions = pd.read_csv(path, float_precision="round_trip").set_index("image_id")
    assert predictions.index.is_unique and set(predictions.index) == set(ids), path
    predictions = predictions.loc[ids]
    assert np.array_equal(predictions.target, truth), path
    probabilities = predictions[PROBS].to_numpy()
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1)
    return probabilities


def score(truth, probabilities):
    return f1_score(truth, probabilities.argmax(1), labels=range(len(CODES)), average="macro", zero_division=0)


def new_schedule(runs, offset):
    location = runs / "three_seed" / f"offset{offset}"
    frames, weights, seeds = [], {}, {}
    for fold in range(1, 6):
        path = location / f"fold{fold}"
        assert (path / "completed.json").exists(), (offset, fold)
        settings = json.loads((path / "completed.json").read_text())
        assert settings["seed"] == 41 + fold + offset
        seeds[str(fold)] = settings["seed"]
        m = pd.read_csv(path / "manifest.csv")
        a = pd.read_csv(runs / f"fold{fold}/manifest.csv")
        assert m[["image_id", "split", "dx", "partition_group"]].equals(
            a[["image_id", "split", "dx", "partition_group"]])
        assert m.groupby("partition_group").split.nunique().max() == 1
        val = m[m.split == "val"]
        test = m[m.split == "test"]
        y_val = val.dx.map(CODES.index).to_numpy()
        y_test = test.dx.map(CODES.index).to_numpy()
        val_probs, test_probs = {}, {}
        for model in MODELS:
            val_probs[model] = checked_predictions(path / f"{model}_validation.csv", val.image_id, y_val)
            test_probs[model] = checked_predictions(path / f"{model}_test.csv", test.image_id, y_test)
            saved = json.loads((path / f"{model}.json").read_text())
            assert np.isclose(score(y_val, val_probs[model]), max(x["validation_macro_f1"] for x in saved["history"]), atol=1e-12)
            assert np.isclose(score(y_test, test_probs[model]), saved["macro_f1"], atol=1e-12)
        weights[str(fold)] = {}
        for blend, partner in [("cnn_gnn", "typed_inv"), ("cnn_cnn", "efficientnet_b0")]:
            grid = np.linspace(0, 1, 21)
            scores = [score(y_val, (1-w)*val_probs["resnet18"]+w*val_probs[partner]) for w in grid]
            position = int(np.argmax(scores))
            best = float(grid[position])
            weights[str(fold)][blend] = {"partner_weight": best, "validation_macro_f1": scores[position]}
            test_probs[blend] = (1-best)*test_probs["resnet18"]+best*test_probs[partner]
        frame = pd.DataFrame({"image_id": test.image_id.to_numpy(), "target": y_test,
                              "fold": fold, "partition_group": test.partition_group.to_numpy()})
        for model, result in test_probs.items():
            frame[model] = result.argmax(1)
        frames.append(frame)
    table = pd.concat(frames).sort_values("image_id").reset_index(drop=True)
    table.to_csv(location / "headline_out_of_fold.csv", index=False)
    return table, weights, seeds


def original(runs):
    paths = {model: runs / "summary" / f"{model}_out_of_fold.csv" for model in MODELS}
    paths.update(cnn_gnn=runs / "fusion/fusion_out_of_fold.csv",
                 cnn_cnn=runs / "cnn_control/cnn_cnn_out_of_fold.csv")
    merged = None
    for model, path in paths.items():
        f = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)
        if merged is None:
            merged = f[KEYS].copy()
        assert merged[KEYS].equals(f[KEYS])
        merged[model] = f.prediction
    return merged


def run(runs):
    original_table = original(runs)
    assert len(original_table) == original_table.image_id.nunique() == 10015
    tables = {0: original_table}
    reports = {0: {"fold_seeds": {str(f): 41+f for f in range(1,6)}}}
    for offset in (1000,2000):
        table, selection, seeds = new_schedule(runs, offset)
        assert table[KEYS].equals(original_table[KEYS])
        tables[offset] = table
        reports[offset] = {"fold_seeds": seeds, "validation_fusion": selection}
    group_draws = bootstrap_weights(original_table, 1000)
    replicates = {k: [] for k in CONTRASTS}
    for offset, table in tables.items():
        measured = {
            model: macro_f1(table.target.to_numpy(), table[model].to_numpy(), group_draws)
            for model in table.columns if model not in KEYS
        }
        pooled = {
            model: f1_score(table.target, table[model], labels=range(len(CODES)), average="macro", zero_division=0)
            for model in measured
        }
        reports[offset]["pooled_macro_f1"] = pooled
        reports[offset]["contrasts"] = {}
        for name,(left,right) in CONTRASTS.items():
            interval = measured[left]-measured[right]
            replicates[name].append(interval)
            reports[offset]["contrasts"][name] = {
                "delta": pooled[left]-pooled[right],
                "paired_lesion_ci": np.percentile(interval,[2.5,97.5]).tolist(),
            }
    combined={}
    for name in CONTRASTS:
        effects = [reports[i]["contrasts"][name]["delta"] for i in tables]
        combined[name] = {"mean": float(np.mean(effects)),
                          "seed_sample_sd": float(np.std(effects,ddof=1)),
                          "seed_range": [float(min(effects)),float(max(effects))],
                          "paired_lesion_ci_conditional_on_three_fitted_schedules":
                              np.percentile(np.mean(replicates[name],axis=0),[2.5,97.5]).tolist()}
    return {"evaluation":"Pooled seven-class macro-F1 on the same 10,015 outer cases",
            "seed_schedules": reports, "combined": combined}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=RUNS)
    parser.add_argument("--output",type=Path,default=RUNS/"three_seed/summary.json")
    args=parser.parse_args()
    results=run(args.runs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results["combined"],indent=2))
