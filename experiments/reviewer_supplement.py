"""Build the supplementary PDF from computed reviewer statistics."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def table(axis, rows, headers):
    axis.axis("off")
    grid = axis.table(cellText=rows, colLabels=headers, cellLoc="center",
                      bbox=(0, 0, 1, 1))
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    for (row, _), cell in grid.get_celld().items():
        cell.set_edgecolor("#d2e1df")
        if row == 0:
            cell.set_facecolor("#e0eeeb")
            cell.set_text_props(weight="bold")


def render(data, path):
    ops = data["operating_point"]
    rows = []
    for fold, seg in data["segmentation_by_fold"].items():
        def result(k):
            stats = ops["by_fold"][fold][k]["0.9"]
            return [f"{stats['tp']}/{stats['positive']}", str(stats["fp"]),
                    f"{100*(1-stats['fp']/stats['negative']):.2f}%"]
        rows.append([fold, f"{seg['dice']:.3f}", f"{seg['iou']:.3f}",
                     *result("brig"), *result("resnet18")])
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.5, 11), facecolor="white")
        fig.text(.085, .925, "BRIG-GNN supplementary results", size=23, weight="bold")
        fig.text(.085, .877, "Segmentation and the 90% validation-target operating point", size=12)
        table(fig.add_axes([.085,.64,.83,.20]), rows, ["Fold","Dice","IoU","Graph TP","Graph FP",
                                                     "Graph spec.","CNN TP","CNN FP","CNN spec."])
        sensitivity = []
        for fold in ops["by_fold"]:
            for name in ["brig","resnet18"]:
                x=ops["by_fold"][fold][name]["0.8"]
                sensitivity.extend([f"{x['tp']}/{x['positive']}",str(x["fp"])])
        table(fig.add_axes([.085,.405,.83,.15]),
              [[str(i+1),*sensitivity[4*i:4*i+4]] for i in range(5)],
              ["Fold","Graph TP","Graph FP","CNN TP","CNN FP"])
        fig.text(.085,.57,"80% validation-target melanoma counts",size=12)
        fp, sp = [ops[x] for x in ("false_positive_count_difference", "specificity_difference")]
        d,i=[data["attribution"][x+"_ranked_minus_random"] for x in ("deletion","insertion")]
        lines = [
            f"90% target, graph minus ResNet-18 false positives: {fp['estimate']:.0f} "
            f"(95% CI {fp['ci'][0]:.0f} to {fp['ci'][1]:.0f}).",
            f"Specificity difference: {100*sp['estimate']:.2f} percentage points "
            f"(95% CI {100*sp['ci'][0]:.2f} to {100*sp['ci'][1]:.2f}).",
            f"Ranked minus random deletion AUC: {d['estimate']:.3f} "
            f"(95% CI {d['ci'][0]:.3f} to {d['ci'][1]:.3f}).",
            f"Ranked minus random insertion AUC: {i['estimate']:.3f} "
            f"(95% CI {i['ci'][0]:.3f} to {i['ci'][1]:.3f}).",
            "Intervals are conditional on the fitted models.",
        ]
        for j,line in enumerate(lines): fig.text(.085,.34-j*.037,line,size=10)
        pdf.savefig(fig);plt.close(fig)

        fig,axes=plt.subplots(2,3,figsize=(8.5,11),layout="constrained")
        fig.suptitle("Held-out-fold validation histories",fontsize=20)
        names={"resnet18":"ResNet-18","efficientnet_b0":"EfficientNet-B0", "deit_small":"DeiT-S/16",
               "typed":"Typed attention","typed_inv":"BRIG-GNN","unet":"U-Net"}
        for ax,(key,label) in zip(axes.flat,names.items()):
            metric="validation_dice" if key=="unet" else "validation_macro_f1"
            for fold, records in data["checkpoint_selection"].items():
                v=records[key]
                ax.plot([x["epoch"] for x in v],[x[metric] for x in v],".-",label=f"Fold {fold}",linewidth=1)
            ax.set(title=label,xlabel="Epoch",ylabel="Dice" if key=="unet" else "Macro-F1")
            ax.set_xticks(range(1,6 if key in {"typed","typed_inv"} else 5))
            ax.grid(alpha=.25)
        axes[0,0].legend(loc="lower right",fontsize=7,ncol=2)
        pdf.savefig(fig);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("statistics",type=Path)
    p.add_argument("pdf",type=Path)
    a=p.parse_args()
    render(json.loads(a.statistics.read_text(encoding="utf-8")),a.pdf)
