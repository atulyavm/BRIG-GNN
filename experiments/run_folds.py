"""Run fold-specific mask fitting, matched graph ablations, and image baselines."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import confusion_matrix, f1_score, roc_curve
from torch import nn

from prepare_folds import DATA, RUNS, SIZE
from src.dataset import CODES
from src.graph_features import RELATION_TYPES, FeatureEncoder, background_intervention, build_graph
from src.model import BRIGNet, js_divergence
from src.segmentation import UNet
from src.train_graph import metrics

VARIANTS = ("cnn_features", "pooled_attn", "gat", "typed", "typed_aug", "typed_inv")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def image_arrays(df, size):
    images = np.empty((len(df), size, size, 3), dtype=np.uint8)
    masks = np.empty((len(df), size, size), dtype=np.uint8)
    for i, row in enumerate(df.itertuples(index=False)):
        with Image.open(row.image_path) as image:
            images[i] = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        with Image.open(row.mask_path) as mask:
            masks[i] = np.asarray(mask.convert("L").resize((size, size), Image.Resampling.NEAREST)) > 127
    return images, masks


def batches(rows, size, shuffle=False):
    if shuffle:
        rows = rows[torch.randperm(len(rows), device=rows.device)]
    return rows.split(size)


def input_rgb(images, rows):
    return images[rows].permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last)


def amp(enabled=True):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


def fit_segmenter(folder, images, expert, split, seed, epochs):
    seed_all(seed)
    model = UNet().cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criteria = nn.BCEWithLogitsLoss()
    thresholds = (.3, .4, .5, .6, .7)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in batches(split["train"], 32, True):
            x, y = input_rgb(images, rows), expert[rows, None].float()
            for dim in (2, 3):
                flip = torch.rand(len(rows), device="cuda")[:, None, None, None] < .5
                x = torch.where(flip, x.flip(dim), x)
                y = torch.where(flip, y.flip(dim), y)
            optimizer.zero_grad(set_to_none=True)
            with amp():
                logits = model(x)
                bce = criteria(logits, y)
            probability = logits.float().sigmoid()
            dice = (2*(probability*y).sum((1,2,3))+1)/((probability+y).sum((1,2,3))+1)
            (bce + 1 - dice.mean()).backward()
            optimizer.step()
        model.eval()
        scores = np.zeros(len(thresholds))
        with torch.inference_mode(), amp():
            for rows in batches(split["val"], 64):
                prob = model(input_rgb(images, rows)).float().sigmoid()[:, 0]
                y = expert[rows].bool()
                for t, threshold in enumerate(thresholds):
                    pred = prob > threshold
                    scores[t] += ((2*(pred & y).sum((1,2))+1)/(pred.sum((1,2))+y.sum((1,2))+1)).sum().item()
        idx = int(scores.argmax())
        dice = float(scores[idx]/len(split["val"]))
        history.append(dict(epoch=epoch, validation_dice=dice, threshold=thresholds[idx]))
        print(folder.name, "U-Net", history[-1], flush=True)
        if dice > best:
            best, threshold = dice, thresholds[idx]
            torch.save(dict(state=model.state_dict(), threshold=threshold, epoch=epoch), folder/"unet.pt")
    write_json(folder/"segmentation_history.json", history)
    checkpoint = torch.load(folder/"unet.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    pred_masks = []
    with torch.inference_mode(), amp():
        for rows in batches(torch.arange(len(images), device="cuda"), 64):
            pred_masks.append((model(input_rgb(images, rows)).float().sigmoid()[:, 0] > checkpoint["threshold"]).cpu().numpy())
    return np.concatenate(pred_masks).astype(np.uint8), checkpoint["threshold"]


def cache_graphs(folder, images, images_cuda, masks, image_ids, seed, protect_masks=None, partitions=None, paired_images=None):
    encoder = FeatureEncoder().cuda().to(memory_format=torch.channels_last).eval()
    if protect_masks is None:
        protect_masks = masks
    perturbed = paired_images
    if perturbed is None:
        perturbed = np.stack([
            background_intervention(im, mask, np.random.default_rng(seed+int(image_id[5:])))
            for im, mask, image_id in zip(images, protect_masks, image_ids)
        ])
    clean_x, pert_x, edges, relations, nodes = [], [], [], [], []
    with torch.inference_mode(), amp():
        for start in range(0, len(images), 64):
            end = min(start+64, len(images))
            rows = torch.arange(start, end, device="cuda")
            other = torch.from_numpy(perturbed[start:end]).cuda()
            changed = input_rgb(other, torch.arange(len(other), device="cuda"))
            base = input_rgb(images_cuda, rows)
            original, changed_map = encoder(torch.cat((base, changed))).float().cpu().numpy().reshape(
                2, len(base), 128, images.shape[1]//8, images.shape[2]//8
            )
            for j, i in enumerate(range(start, end)):
                partition = None if partitions is None else partitions[i]
                graph = build_graph(images[i], masks[i], original[j], seg_override=partition)
                alt = build_graph(perturbed[i], masks[i], changed_map[j], seg_override=graph[-1])
                clean_x.append(graph[0].astype(np.float16))
                pert_x.append(alt[0].astype(np.float16))
                edges.append(graph[1])
                relations.append(graph[2])
                nodes.append(graph[3])
            if end % 2048 == 0 or end == len(images):
                print(folder.name, "cached graphs", end, "/", len(images), flush=True)
    return tuple(torch.as_tensor(np.asarray(v), device="cuda") for v in (clean_x, pert_x, edges, relations, nodes)), perturbed


def replace_mask_geometry(graphs, partitions, masks):
    """Change mask descriptors and typed edges while reusing paired appearance features."""
    clean, changed, edge, _, valid = graphs
    new_clean, new_changed = clean.clone(), changed.clone()
    n_images, n_nodes = valid.shape
    descriptors = np.zeros((n_images, n_nodes, 2), dtype=np.float16)
    types = np.full((n_images, n_nodes), 2, dtype=np.uint8)
    if np.any(masks):
        kernel = np.ones((5, 5), np.uint8)
        for i, (partition, mask) in enumerate(zip(partitions, masks)):
            flat = partition.ravel()
            n = int(flat.max()) + 1
            counts = np.bincount(flat, minlength=n).clip(min=1).astype(np.float32)
            band = cv2.dilate(mask, kernel) - cv2.erode(mask, kernel)
            occupancy = np.bincount(flat, weights=mask.ravel(), minlength=n) / counts
            rim = np.bincount(flat, weights=band.ravel(), minlength=n) / counts
            descriptors[i, :n] = np.stack((occupancy, rim), axis=1).astype(np.float32)
            boundary = (rim > .06) | ((occupancy > .15) & (occupancy < .85))
            types[i, :n] = np.where(boundary, 1, np.where(occupancy >= .5, 0, 2))
    desc = torch.as_tensor(descriptors, device=clean.device)
    new_clean[..., -2:] = desc
    new_changed[..., -2:] = desc
    node_types = torch.as_tensor(types, device=clean.device, dtype=torch.long)
    lookup = torch.as_tensor(RELATION_TYPES, device=clean.device)
    relation = lookup[node_types[:, :, None], node_types[:, None, :]].masked_fill(~edge.bool(), 0)
    return new_clean, new_changed, edge, relation, valid


class GraphModel(BRIGNet):
    """Additional learned-pooling control with the same readout as GAT."""
    def __init__(self, variant):
        super().__init__("cnn_features" if variant == "pooled_attn" else variant)
        self.learned_pool_only = variant == "pooled_attn"
        if self.learned_pool_only:
            self.gate = nn.Linear(self.hidden, 1)

    def forward(self, x, adj, rel, nodes):
        if not self.learned_pool_only:
            return super().forward(x, adj, rel, nodes)
        h = self.proj(x)
        scores = self.gate(h).squeeze(-1).masked_fill(~nodes.bool(), -1e4)
        return self.head((h*scores.softmax(1).unsqueeze(-1)).sum(1))


def graph_input(graphs, rows, altered=False):
    x, change, edges, relations, nodes = graphs
    return (change if altered else x)[rows].float(), edges[rows], relations[rows].long(), nodes[rows]


def train_model(folder, name, model, forward, labels, ids, split, seed, epochs, batch, lr, augment_graph=False, save_validation=False):
    seed_all(seed)
    path = folder / f"{name}.pt"
    counts = torch.bincount(labels[split["train"]], minlength=7)
    loss_fn = nn.CrossEntropyLoss(weight=(len(split["train"])/(7*counts.clamp(min=1))).sqrt())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best = -1
    history = []

    @torch.inference_mode()
    def predict(rows, altered=False):
        model.eval()
        with amp():
            return np.concatenate([forward(model, part, altered, False).float().softmax(1).cpu().numpy()
                                   for part in batches(rows, batch)])

    for epoch in range(1, epochs+1):
        model.train()
        for rows in batches(split["train"], batch, True):
            optimizer.zero_grad(set_to_none=True)
            with amp():
                scores = forward(model, rows, False, True)
                loss = loss_fn(scores, labels[rows])
                if augment_graph:
                    other = forward(model, rows, True, True)
                    loss = .5*(loss + loss_fn(other, labels[rows]))
                    if name.startswith("typed_inv"):
                        loss = loss + .15*js_divergence(scores.float(), other.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        pred = predict(split["val"])
        f1 = float(f1_score(labels[split["val"]].cpu().numpy(), pred.argmax(1), labels=range(7), average="macro", zero_division=0))
        history.append(dict(epoch=epoch, validation_macro_f1=f1))
        print(folder.name, name, history[-1], flush=True)
        if f1 > best:
            best = f1
            torch.save(dict(state=model.state_dict(), epoch=epoch), path)
    ck = torch.load(path, map_location="cuda", weights_only=True)
    model.load_state_dict(ck["state"])
    valid_p = predict(split["val"])
    if save_validation:
        validation_idx = split["val"].cpu().numpy()
        validation_frame = pd.DataFrame(valid_p, columns=[f"p_{code}" for code in CODES])
        validation_frame.insert(0, "target", labels[split["val"]].cpu().numpy())
        validation_frame.insert(0, "image_id", ids[validation_idx])
        validation_file = folder / f"{name}_validation.csv"
        validation_frame.to_csv(validation_file.with_suffix(".tmp"), index=False)
        validation_file.with_suffix(".tmp").replace(validation_file)
    test_p = predict(split["test"])
    pert_p = predict(split["test"], True)
    test_idx = split["test"].cpu().numpy()
    test_y = labels[split["test"]].cpu().numpy()
    valid_y = labels[split["val"]].cpu().numpy()
    fpr, tpr, thresholds = roc_curve(valid_y==4, valid_p[:,4])
    results = metrics(test_y, test_p)
    results.update(name=name, best_epoch=ck["epoch"], history=history,
                   perturbed_accuracy=float((pert_p.argmax(1)==test_y).mean()),
                   js_drift=float(np.mean(jensenshannon(test_p.astype(np.float64), pert_p.astype(np.float64), axis=1, base=2)**2)),
                   flip_rate=float((test_p.argmax(1)!=pert_p.argmax(1)).mean()),
                   confusion=confusion_matrix(test_y, test_p.argmax(1), labels=range(7)).tolist())
    out = pd.DataFrame(dict(image_id=ids[test_idx], target=test_y, prediction=test_p.argmax(1)))
    for i, code in enumerate(CODES):
        out[f"p_{code}"] = test_p[:,i]
        out[f"pert_{code}"] = pert_p[:,i]
    results["operating_points"] = {}
    for target in (.8, .9):
        j = int(np.flatnonzero(tpr >= target)[0])
        threshold = float(thresholds[j])
        predicted = test_p[:,4] >= threshold
        out[f"mel_{target:.1f}"] = predicted
        tp = int(np.sum(predicted & (test_y==4)))
        fp = int(np.sum(predicted & (test_y!=4)))
        results["operating_points"][str(target)] = dict(threshold=threshold, validation_sensitivity=float(tpr[j]), validation_fpr=float(fpr[j]), tp=tp, fp=fp, positives=int(sum(test_y==4)), negatives=int(sum(test_y!=4)))
    out.to_csv(folder/f"{name}_test.csv", index=False)
    write_json(folder/f"{name}.json", results)
    return model


def attribution_probe(folder, graphs, split, seed, ids):
    model = GraphModel("typed_inv").cuda().eval()
    checkpoint = torch.load(folder/"typed_inv.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    rng = np.random.default_rng(seed)
    test_ids = split["test"].cpu().numpy()
    selected = rng.choice(test_ids, min(100, len(test_ids)), replace=False)
    fractions = np.linspace(0, 1, 11)
    records = []
    for row in selected:
        x, edges, relations, nodes = graph_input(graphs, torch.tensor([row],device="cuda"))
        x.requires_grad_(True)
        logits = model(x, edges, relations, nodes)
        target = int(logits.detach()[0].argmax())
        gradient = torch.autograd.grad(logits[0,target],x)[0]
        count = int(nodes.sum())
        importance = (x*gradient).sum(-1).abs().detach()[0,:count].cpu().numpy()
        ranks = [np.argsort(-importance), rng.permutation(count)]
        suffixes = ["attribution", "random"]
        record = {"image_id":ids[row]}
        with torch.no_grad():
            for suffix, ranking in zip(suffixes, ranks):
                selected_nodes = torch.as_tensor(np.argsort(ranking), device="cuda")
                cut = torch.as_tensor(np.rint(fractions*count), device="cuda").unsqueeze(1)
                keep = x.detach().repeat(len(fractions),1,1)
                restore = keep.clone()
                take = selected_nodes < cut
                keep[:,:count,:] *= (~take).unsqueeze(-1)
                restore[:,:count,:] *= take.unsqueeze(-1)
                e = edges.expand(len(fractions),-1,-1)
                r = relations.expand_as(e)
                n = nodes.expand(len(fractions),-1)
                deletion = model(keep,e,r,n).softmax(-1)[:,target].cpu().numpy()
                insertion = model(restore,e,r,n).softmax(-1)[:,target].cpu().numpy()
                record[f"deletion_{suffix}"] = float(np.trapezoid(deletion,fractions))
                record[f"insertion_{suffix}"] = float(np.trapezoid(insertion,fractions))
        records.append(record)
    pd.DataFrame(records).to_csv(folder/"attribution_probe.csv",index=False)


def run(folds, size, seg_epochs, graph_epochs, image_epochs, mask_controls=False, image_models=("resnet18",), graph_models=VARIANTS, seed_offset=0, save_validation=False):
    from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    df = pd.read_csv(RUNS/"fold1"/"manifest.csv")
    cache = DATA/f"cache_{size}"
    marker = cache/"image_ids.txt"
    partitions = None
    if marker.is_file() and marker.read_text().splitlines() == df.image_id.tolist():
        images, masks = [np.load(cache/f"{name}.npy") for name in ("images", "masks")]
        partitions = np.load(cache/"partitions.npy", mmap_mode="r")
    else:
        images, masks = image_arrays(df, size)
    images_cuda = torch.as_tensor(images, device="cuda")
    expert = torch.as_tensor(masks, device="cuda")
    labels = torch.as_tensor(df.dx.map(CODES.index).to_numpy(), device="cuda")
    ids = df.image_id.to_numpy()
    mean = torch.tensor([.485,.456,.406], device="cuda")[None,:,None,None]
    std = torch.tensor([.229,.224,.225], device="cuda")[None,:,None,None]
    for f in folds:
        folder = RUNS/f"fold{f}"
        manifest = pd.read_csv(folder/"manifest.csv")
        assert np.array_equal(ids, manifest.image_id)
        split = {s:torch.as_tensor(np.flatnonzero(manifest.split==s),device="cuda") for s in ["train","val","test"]}
        seed = 41+f+seed_offset
        config = dict(size=size, seed=seed, segmentation_epochs=seg_epochs, graph_epochs=graph_epochs, image_epochs=image_epochs,
                      graph_batch=64, image_batch=32, image_models=list(image_models), graph_models=list(graph_models),
                      mask_controls=mask_controls)
        if save_validation:
            config["save_validation"] = True
        old_config = folder/"run_config.json"
        if old_config.exists() and json.loads(old_config.read_text()) != config:
            raise ValueError(f"Run configuration differs in {folder}")
        write_json(old_config, config)
        if (folder/"completed.json").exists():
            continue
        if (folder/"predicted_masks.npy").exists() and (folder/"segmentation_test.json").exists():
            predicted = np.load(folder/"predicted_masks.npy")
        else:
            predicted, threshold = fit_segmenter(folder, images_cuda, expert, split, seed, seg_epochs)
            ix = split["test"].cpu().numpy()
            pred, truth = predicted[ix].astype(bool), masks[ix].astype(bool)
            intersection = (pred & truth).sum((1,2))
            union = (pred | truth).sum((1,2))
            denom = pred.sum((1,2)) + truth.sum((1,2))
            ds = np.divide(2*intersection, denom, out=np.ones(len(ix)), where=denom>0)
            iou = np.divide(intersection, union, out=np.ones(len(ix)), where=union>0)
            pd.DataFrame(dict(image_id=ids[ix],dice=ds,iou=iou)).to_csv(folder/"segmentation_test.csv",index=False)
            np.save(folder/"predicted_masks.npy", predicted)
            write_json(folder/"segmentation_test.json",dict(dice=float(ds.mean()),iou=float(iou.mean()),threshold=threshold,n=len(ix)))
        graphs, perturbed = cache_graphs(folder,images,images_cuda,predicted,ids,42,partitions=partitions)
        for name in graph_models:
            if (folder/f"{name}.json").exists():
                continue
            seed_all(seed)
            train_model(folder,name,GraphModel(name).cuda(),lambda m,r,a,t:m(*graph_input(graphs,r,a)),
                        labels,ids,split,seed,graph_epochs,64,1e-3,name in ("typed_aug","typed_inv"), save_validation=save_validation)
        if "typed_inv" in graph_models and not (folder/"attribution_probe.csv").exists():
            attribution_probe(folder, graphs, split, seed, ids)
        if not mask_controls or partitions is None:
            del graphs
        other_cuda = torch.as_tensor(perturbed, device="cuda")

        def forward_image(model, rows, altered, training):
            im = input_rgb(other_cuda if altered else images_cuda, rows)
            if training:
                for dim in (2,3):
                    flip = torch.rand(len(rows),device="cuda")[:,None,None,None]<.5
                    im = torch.where(flip,im.flip(dim),im)
            return model((im-mean)/std)

        for name in image_models:
            if (folder/f"{name}.json").exists():
                continue
            seed_all(seed)
            if name=="resnet18":
                baseline=resnet18(weights=ResNet18_Weights.DEFAULT)
                baseline.fc=nn.Linear(baseline.fc.in_features,7)
            elif name=="efficientnet_b0":
                baseline=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
                baseline.classifier[1]=nn.Linear(baseline.classifier[1].in_features,7)
            else:
                import timm
                baseline=timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True, img_size=size, num_classes=7)
            train_model(folder,name,baseline.cuda().to(memory_format=torch.channels_last),forward_image,labels,ids,
                        split,seed,image_epochs,32,1e-4,save_validation=save_validation)
        del other_cuda
        if mask_controls:
            for source, alt_masks in [("expert", masks), ("none", np.zeros_like(masks))]:
                name = f"typed_inv_{source}"
                if (folder/f"{name}.json").exists():
                    continue
                if partitions is None:
                    alternate, _ = cache_graphs(folder, images, images_cuda, alt_masks, ids, 42, paired_images=perturbed)
                else:
                    alternate = replace_mask_geometry(graphs, partitions, alt_masks)
                seed_all(seed)
                train_model(folder,name,GraphModel("typed_inv").cuda(),lambda m,r,a,t:m(*graph_input(alternate,r,a)),
                            labels,ids,split,seed,graph_epochs,64,1e-3,True)
                del alternate
            if partitions is not None:
                del graphs
        write_json(folder/"completed.json",config)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folds",type=int,nargs="+",default=list(range(1,6)))
    p.add_argument("--size",type=int,default=SIZE)
    p.add_argument("--seg-epochs",type=int,default=4)
    p.add_argument("--graph-epochs",type=int,default=5)
    p.add_argument("--image-epochs",type=int,default=4)
    p.add_argument("--mask-controls",action="store_true")
    p.add_argument("--image-models",nargs="+",default=["resnet18","efficientnet_b0","deit_small"])
    p.add_argument("--graph-models",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    p.add_argument("--output-root",type=Path,default=RUNS)
    p.add_argument("--seed-offset",type=int,default=0)
    p.add_argument("--save-validation",action="store_true")
    args=p.parse_args()
    if args.seed_offset and args.output_root.resolve()==RUNS.resolve():
        p.error("Use a separate output root for a new seed")
    if args.output_root.resolve()!=RUNS.resolve():
        import shutil
        for index in range(1,6):
            target=args.output_root/f"fold{index}"
            target.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(RUNS/f"fold{index}"/"manifest.csv",target/"manifest.csv")
        RUNS=args.output_root
    run(args.folds,args.size,args.seg_epochs,args.graph_epochs,args.image_epochs,args.mask_controls,args.image_models,args.graph_models,args.seed_offset,args.save_validation)
