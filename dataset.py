"""PyTorch Dataset that serves 2D slices from preprocessed patient volumes."""
import numpy as np
import torch
from torch.utils.data import Dataset


class BrainSegmentationDataset(Dataset):
    """Brain MRI dataset for FLAIR abnormality segmentation."""

    in_channels = 3
    out_channels = 1

    def __init__(self, data, patients, transform=None, random_sampling=True):
        self.patients = list(patients)
        self.volumes = [data[p] for p in self.patients]  # (float16 volume, 0/1 mask)
        self.transform = transform
        self.random_sampling = random_sampling

        # Slices with more tumor are picked more often; every slice keeps some chance (+10%)
        self.slice_weights = []
        for _, mask in self.volumes:
            s = mask.sum(axis=(1, 2)).astype(np.float64)
            self.slice_weights.append((s + s.sum() * 0.1 / len(s)) / (s.sum() * 1.1))

        # Global index: item number -> (patient number, slice number)
        self.patient_slice_index = [
            (p, s) for p, (volume, _) in enumerate(self.volumes) for s in range(volume.shape[0])
        ]

    def __len__(self):
        return len(self.patient_slice_index)

    def __getitem__(self, idx):
        p, s = self.patient_slice_index[idx]
        if self.random_sampling:
            p = np.random.randint(len(self.volumes))
            s = np.random.choice(len(self.slice_weights[p]), p=self.slice_weights[p])

        volume, mask = self.volumes[p]
        image = volume[s].astype(np.float32)     # (H, W, 3)
        target = mask[s][..., np.newaxis]        # (H, W, 1)

        if self.transform is not None:
            image, target = self.transform((image, target))

        # PyTorch wants channels first: (C, H, W)
        image = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        target = np.ascontiguousarray(target.transpose(2, 0, 1), dtype=np.float32)
        return torch.from_numpy(image), torch.from_numpy(target)