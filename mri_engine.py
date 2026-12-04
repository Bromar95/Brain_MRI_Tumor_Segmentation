"""
mri_engine.py
Finds the tumor (FLAIR abnormality) on one brain MRI slice with the final U-Net.
Used by the web app and checked in the notebook (Cell 26).
"""
import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from skimage.exposure import rescale_intensity
from skimage.transform import resize

from unet import UNet

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "unet_final_fp16.pt"
IMAGE_SIZE = 256
THRESHOLD = 0.5
CLEANUP = False  # keeping only the largest region lowered validation Dice in Cell 26

_model = None


def load_model(path=MODEL_PATH, device="cpu"):
    """Load the half-size weights back into a full-precision U-Net."""
    state = torch.load(path, map_location="cpu")
    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval()


def get_model():
    """Load the model once, the first time the app needs it."""
    global _model
    if _model is None:
        torch.set_num_threads(1)
        _model = load_model()
    return _model


def preprocess_slice(image):
    """Same steps as the notebook, for one (H, W, 3) slice: crop to the brain, pad to square,
    resize to 256 x 256, then normalize. Returns the model input and what is needed to map back."""
    work = image.astype(np.float32)
    work[work < work.max() * 0.1] = 0
    ys = np.nonzero(work.max(axis=(1, 2)))[0]
    xs = np.nonzero(work.max(axis=(0, 2)))[0]
    if len(ys) == 0:
        raise ValueError("The image is blank.")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = work[y0:y1, x0:x1]

    h, w = crop.shape[:2]
    side = max(h, w)
    pad_y = ((side - h) // 2, side - h - (side - h) // 2)
    pad_x = ((side - w) // 2, side - w - (side - w) // 2)
    padded = np.pad(crop, (pad_y, pad_x, (0, 0)), mode="constant", constant_values=0)

    resized = resize(padded, (IMAGE_SIZE, IMAGE_SIZE, 3), order=2, mode="constant", cval=0,
                     anti_aliasing=False)
    p10, p99 = np.percentile(resized, 10), np.percentile(resized, 99)
    scaled = rescale_intensity(resized, in_range=(p10, p99))
    normalized = (scaled - scaled.mean(axis=(0, 1))) / (scaled.std(axis=(0, 1)) + 1e-8)

    info = {"box": (y0, y1, x0, x1), "pad": (pad_y, pad_x), "side": side,
            "shape": image.shape[:2], "brain_pixels": int((work.max(axis=2) > 0).sum())}
    return normalized.transpose(2, 0, 1).astype(np.float32), info


def predict_slice(image, model, device="cpu"):
    """Tumor probability for every pixel of the original slice, shape (H, W)."""
    try:
        x, info = preprocess_slice(image)
    except ValueError:  # an all-black slice has no brain to segment
        return np.zeros(image.shape[:2], dtype=np.float32), {"brain_pixels": 0}
    with torch.no_grad():
        prob = model(torch.from_numpy(x)[None].to(device))[0, 0].cpu().numpy()

    side = info["side"]
    (pt, pb), (pl, pr) = info["pad"]
    prob = resize(prob, (side, side), order=1, preserve_range=True, anti_aliasing=False)
    prob = prob[pt:side - pb, pl:side - pr]
    full = np.zeros(info["shape"], dtype=np.float32)
    y0, y1, x0, x1 = info["box"]
    full[y0:y1, x0:x1] = prob
    return full, info


def largest_region(mask):
    """Keep only the largest connected region of a 0/1 slice."""
    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return (labels == np.argmax(sizes) + 1).astype(np.uint8)


def to_mask(prob, cleanup=CLEANUP, threshold=THRESHOLD):
    mask = (prob > threshold).astype(np.uint8)
    return largest_region(mask) if cleanup else mask


def _to_base64(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _edge(mask):
    """Outline 2 pixels wide, so it shows up at web size."""
    m = mask.astype(bool)
    return m & ~ndimage.binary_erosion(m, iterations=2)


def analyze(pil_image, truth=None):
    """Segment one slice for the web app and return the images and numbers to show.
    truth (optional): the radiologist's 0/1 mask, used for the example slices."""
    image = np.asarray(pil_image.convert("RGB"))
    prob, info = predict_slice(image, get_model())
    mask = to_mask(prob)

    flair = image[:, :, 1].astype(np.float32)  # channel 1 is FLAIR
    flair = (flair / max(flair.max(), 1) * 255).astype(np.uint8)
    gray = np.stack([flair] * 3, axis=-1)

    overlay = gray.astype(np.float32)
    overlay[mask == 1] = 0.55 * overlay[mask == 1] + 0.45 * np.array([255, 40, 40])
    if truth is None:
        overlay[_edge(mask)] = [255, 0, 0]
    else:  # examples: red fill = model, green line = radiologist, so both stay visible
        overlay[_edge(truth)] = [60, 230, 60]

    tumor_pixels = int(mask.sum())
    result = {
        "found": tumor_pixels > 0,
        "tumor_pixels": tumor_pixels,
        "brain_percent": 100 * tumor_pixels / max(info["brain_pixels"], 1),
        "max_probability": float(prob.max()),
        "image": _to_base64(gray),
        "overlay": _to_base64(overlay.astype(np.uint8)),
        "dice": None,
    }
    if truth is not None:
        total = int(mask.sum() + truth.sum())
        result["dice"] = 1.0 if total == 0 else 2 * int((mask & truth).sum()) / total
        result["truth_pixels"] = int(truth.sum())
    return result