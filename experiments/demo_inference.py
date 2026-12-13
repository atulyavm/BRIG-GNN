"""Run the paper's fold-1 graph checkpoints on a single dermoscopic image."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.segmentation import mark_boundaries

from src.dataset import CODES
from src.graph_features import FeatureEncoder, build_graph
from src.model import BRIGNet
from src.segmentation import UNet

CHECKPOINTS = Path(__file__).resolve().parent / "demo_checkpoints"


def predict(image_path):
    """Return scores and same-grid evidence from the frozen fold-1 pipeline."""
    # Keep the training resize, normalization and segmenter threshold.
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)).copy()
    tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
    segmenter = UNet().eval()
    mask_checkpoint = torch.load(CHECKPOINTS / "unet.pt", map_location="cpu", weights_only=True)
    segmenter.load_state_dict(mask_checkpoint["state"])
    encoder = FeatureEncoder().eval()
    with torch.no_grad():
        mask = (segmenter(tensor).sigmoid()[0, 0] > mask_checkpoint["threshold"]).numpy().astype(np.uint8)
        fmap = encoder(tensor)[0].numpy()
    features, edges, relations, nodes, _, partition = build_graph(image, mask, fmap)
    model = BRIGNet("typed_inv").eval()
    graph_checkpoint = torch.load(CHECKPOINTS / "typed_inv.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(graph_checkpoint["state"])
    x = torch.from_numpy(features)[None].float().requires_grad_(True)
    inputs = (torch.from_numpy(edges)[None], torch.from_numpy(relations)[None].long(),
              torch.from_numpy(nodes)[None])
    logits = model(x, *inputs)[0]
    prediction = int(logits.argmax().item())
    gradient = torch.autograd.grad(logits[prediction], x)[0]
    # The fold probe ranks nodes by the magnitude of summed Gradient × Input.
    importance = (x * gradient).sum(-1).abs().detach().numpy()[0]
    heatmap = importance[partition]
    heatmap /= max(float(heatmap.max()), 1e-8)
    scores = dict(zip(CODES, logits.softmax(0).detach().tolist()))
    return scores, image, mask, partition, heatmap


def make_evidence(image_path, output):
    scores, image, mask, partition, heatmap = predict(image_path)
    marked = (mark_boundaries(image, partition, color=(0.2, 1, 0.65)) * 255).astype(np.uint8)
    color = np.stack([np.ones_like(heatmap), .35 * np.ones_like(heatmap),
                      .12 * np.ones_like(heatmap)], axis=-1) * 255
    alpha = .67 * heatmap[..., None]
    overlay = ((1 - alpha) * image + alpha * color).astype(np.uint8)
    canvas = Image.new("RGB", (1070, 365), "#f0f5f5")
    draw = ImageDraw.Draw(canvas)
    titles = ("Input", "Predicted mask", "SLIC superpixels", "Gradient x Input")
    for i, (panel, title) in enumerate(zip((image, mask * 255, marked, overlay), titles)):
        x = 16 + i * 264
        canvas.paste(Image.fromarray(panel).convert("RGB").resize((246, 246)), (x, 56))
        draw.text((x, 36), title, fill="#172c37", font_size=16)
    draw.text((16, 10), "BRIG-GNN fold-1 checkpoint demonstration", fill="#172c37", font_size=19)
    ranks = sorted(scores, key=scores.get, reverse=True)
    draw.text((16, 315), "Model scores  " + "   ".join(f"{key} {scores[key]:.1%}" for key in ranks),
              fill="#172c37", font_size=14)
    draw.text((16, 340), "Educational research output. Scores describe model predictions.", fill="#465d65", font_size=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("demo-output.png"))
    args = parser.parse_args()
    print(json.dumps(make_evidence(args.image, args.output), indent=2))
