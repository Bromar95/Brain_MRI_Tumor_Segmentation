"""Helper functions for the brain MRI segmentation project."""
import os

import numpy as np
from skimage.exposure import rescale_intensity
from skimage.io import imread
from skimage.transform import resize


def read_patient(patient_dir):
    """Read one patient's slices in order. Drop the first and last slice.
    Return the volume (slices, H, W, 3) and a 0/1 mask (slices, H, W)."""
    files = sorted(
        (f for f in os.listdir(patient_dir) if f.endswith(".tif") and "_mask" not in f),
        key=lambda f: int(f.split("_")[4].split(".")[0]),
    )
    images = [imread(os.path.join(patient_dir, f)) for f in files]
    masks = [imread(os.path.join(patient_dir, f.replace(".tif", "_mask.tif"))) for f in files]
    volume = np.stack(images[1:-1])
    mask = (np.stack(masks[1:-1]) > 0).astype(np.uint8)  # 0/255 becomes 0/1
    return volume, mask


def crop_sample(x):
    """Crop a volume and its mask to the smallest box that contains the brain."""
    volume, mask = x
    volume = volume.copy()  # do not change the caller's array
    volume[volume < volume.max() * 0.1] = 0
    z = np.nonzero(volume.max(axis=(1, 2, 3)))[0]
    y = np.nonzero(volume.max(axis=(0, 2, 3)))[0]
    x_ = np.nonzero(volume.max(axis=(0, 1, 3)))[0]
    zs = slice(z.min(), z.max() + 1)
    ys = slice(y.min(), y.max() + 1)
    xs = slice(x_.min(), x_.max() + 1)
    return volume[zs, ys, xs], mask[zs, ys, xs]


def pad_sample(x):
    """Pad the shorter side with zeros so every slice is square."""
    volume, mask = x
    a, b = volume.shape[1], volume.shape[2]
    if a == b:
        return volume, mask
    diff = abs(a - b) / 2.0
    pad = (int(np.floor(diff)), int(np.ceil(diff)))
    padding = ((0, 0), (0, 0), pad) if a > b else ((0, 0), pad, (0, 0))
    mask = np.pad(mask, padding, mode="constant", constant_values=0)
    volume = np.pad(volume, padding + ((0, 0),), mode="constant", constant_values=0)
    return volume, mask


def resize_sample(x, size=256):
    """Resize every slice to size x size. The mask uses nearest neighbor so it stays 0/1."""
    volume, mask = x
    n = volume.shape[0]
    mask = resize(mask, (n, size, size), order=0, preserve_range=True,
                  anti_aliasing=False).astype(np.uint8)
    volume = resize(volume, (n, size, size, volume.shape[3]), order=2,
                    mode="constant", cval=0, anti_aliasing=False)
    return volume.astype(np.float32), mask


def normalize_volume(volume):
    """Clip to the 10th to 99th percentile, then scale each channel to mean 0, std 1."""
    p10 = np.percentile(volume, 10)
    p99 = np.percentile(volume, 99)
    volume = rescale_intensity(volume, in_range=(p10, p99))
    m = volume.mean(axis=(0, 1, 2))
    s = volume.std(axis=(0, 1, 2))
    return ((volume - m) / s).astype(np.float32)


def save_preprocessed(data, path):
    """Save {patient: (volume, mask)} into one compressed .npz file."""
    arrays = {}
    for pid, (volume, mask) in data.items():
        arrays[f"{pid}__volume"] = volume
        arrays[f"{pid}__mask"] = mask
    np.savez_compressed(path, **arrays)


def load_preprocessed(path):
    """Load the file written by save_preprocessed back into {patient: (volume, mask)}."""
    with np.load(path) as f:
        patients = sorted({key.split("__")[0] for key in f.files})
        return {pid: (f[f"{pid}__volume"], f[f"{pid}__mask"]) for pid in patients}



def dsc(y_pred, y_true):
    """Dice similarity coefficient between two 0/1 arrays (1.0 = perfect overlap)."""
    y_pred = np.round(y_pred).astype(int)
    y_true = np.round(y_true).astype(int)
    total = y_pred.sum() + y_true.sum()
    if total == 0:
        return 1.0  # both empty: nothing to find and nothing predicted
    return 2.0 * (y_pred * y_true).sum() / total


def dsc_per_volume(pred_list, true_list, patient_slice_index):
    """Group slice predictions back into patients and return one Dice per patient."""
    num_slices = np.bincount([p for p, _ in patient_slice_index])
    scores, index = [], 0
    for n in num_slices:
        scores.append(dsc(np.array(pred_list[index:index + n]),
                          np.array(true_list[index:index + n])))
        index += n
    return scores