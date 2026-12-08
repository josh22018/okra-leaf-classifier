"""Grad-CAM heatmaps showing which leaf regions drove a prediction."""

import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps

from model import eval_transform


def grad_cam(model, image: Image.Image, device, class_idx: int | None = None, alpha: float = 0.45):
    """Return (overlay PIL image, class_idx used) for the given image."""
    feats, grads = [], []
    layer = model.features[-1]

    def fwd(m, i, o):
        feats.append(o)
        o.register_hook(lambda g: grads.append(g))

    h1 = layer.register_forward_hook(fwd)
    try:
        x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
        model.zero_grad()
        with torch.enable_grad():
            out = model(x)
            idx = int(out.argmax(1)) if class_idx is None else class_idx
            out[0, idx].backward()
    finally:
        h1.remove()

    weights = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feats[0]).sum(1))[0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Same framing the model saw: resize 256, center-crop 224.
    w, h = image.size
    s = 256 / min(w, h)
    base = image.convert("RGB").resize((round(w * s), round(h * s)))
    left, top = (base.width - 224) // 2, (base.height - 224) // 2
    base = base.crop((left, top, left + 224, top + 224))
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
    heat_rgb = (colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255).astype(np.uint8)
    overlay = (np.asarray(base) * (1 - alpha) + heat_rgb * alpha).astype(np.uint8)
    return Image.fromarray(overlay), idx
