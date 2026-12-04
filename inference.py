"""Inference helpers: rebuild patient volumes, clean predictions and score them."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


def postprocess_per_volume(pred_list, true_list, patient_slice_index, patients,
                           threshold=0.5, lcc=False):
    """Join slice predictions into one 3D volume per patient.
    Return {patient: (0/1 prediction, 0/1 truth)}, each shaped (slices, H, W)."""
    volumes = {}
    num_slices = np.bincount([p for p, _ in patient_slice_index])
    index = 0
    for p, n in enumerate(num_slices):
        pred = (np.array(pred_list[index:index + n])[:, 0] > threshold).astype(np.uint8)
        true = np.array(true_list[index:index + n])[:, 0].astype(np.uint8)
        if lcc:
            pred = largest_connected_component(pred)
        volumes[patients[p]] = (pred, true)
        index += n
    return volumes


def largest_connected_component(volume):
    """Keep only the largest connected 3D region of a 0/1 volume."""
    labels, n = ndimage.label(volume)
    if n == 0:
        return volume
    sizes = ndimage.sum(volume, labels, range(1, n + 1))
    return (labels == np.argmax(sizes) + 1).astype(np.uint8)


def segmentation_metrics(pred, true):
    """Overlap metrics between a predicted and a true 0/1 volume."""
    tp = int(np.sum((pred == 1) & (true == 1)))
    fp = int(np.sum((pred == 1) & (true == 0)))
    fn = int(np.sum((pred == 0) & (true == 1)))
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "true_pixels": tp + fn,
        "pred_pixels": tp + fp,
    }


def plot_dsc(dsc_dist, path, title="Dice per patient"):
    """Bar chart of Dice per patient, with the mean (red) and median (green) marked."""
    items = sorted(dsc_dist.items(), key=lambda kv: kv[1])
    labels = ["_".join(k.split("_")[1:-1]) for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(values) + 1.5))
    ax.barh(range(len(values)), values, color="skyblue")
    ax.set_yticks(range(len(values)), labels)
    ax.axvline(np.mean(values), color="tomato", linewidth=2, label=f"Mean {np.mean(values):.3f}")
    ax.axvline(np.median(values), color="forestgreen", linewidth=2,
               label=f"Median {np.median(values):.3f}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Dice coefficient")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()