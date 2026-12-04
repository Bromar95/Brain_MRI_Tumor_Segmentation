"""Data augmentation for 2D MRI slices and their masks.
Each transform takes an (image, mask) pair of (H, W, C) arrays and returns a new pair."""
import numpy as np
from skimage.transform import rescale, rotate
from torchvision.transforms import Compose


def transforms(scale=None, angle=None, flip_prob=None):
    """Build the training augmentation: random scale, then rotation, then horizontal flip."""
    transform_list = []
    if scale is not None:
        transform_list.append(Scale(scale))
    if angle is not None:
        transform_list.append(Rotate(angle))
    if flip_prob is not None:
        transform_list.append(HorizontalFlip(flip_prob))
    return Compose(transform_list)


class Scale:
    """Zoom in or out by a random factor between 1 - scale and 1 + scale, keeping the size."""

    def __init__(self, scale):
        self.scale = scale

    def __call__(self, sample):
        image, mask = sample
        img_size = image.shape[0]
        factor = np.random.uniform(1.0 - self.scale, 1.0 + self.scale)

        # Shift so the background is 0, so new border pixels match the background
        background = image.min(axis=(0, 1))
        image = rescale(image - background, factor, channel_axis=-1,
                        preserve_range=True, mode="constant", anti_aliasing=False)
        mask = rescale(mask, factor, order=0, channel_axis=-1,
                       preserve_range=True, mode="constant", anti_aliasing=False)

        if factor < 1.0:
            diff = (img_size - image.shape[0]) / 2.0
            padding = ((int(np.floor(diff)), int(np.ceil(diff))),) * 2 + ((0, 0),)
            image = np.pad(image, padding, mode="constant", constant_values=0)
            mask = np.pad(mask, padding, mode="constant", constant_values=0)
        else:
            start = (image.shape[0] - img_size) // 2
            image = image[start:start + img_size, start:start + img_size, :]
            mask = mask[start:start + img_size, start:start + img_size, :]

        return image + background, mask


class Rotate:
    """Rotate by a random angle between -angle and +angle degrees."""

    def __init__(self, angle):
        self.angle = angle

    def __call__(self, sample):
        image, mask = sample
        angle = np.random.uniform(-self.angle, self.angle)
        background = image.min(axis=(0, 1))
        image = rotate(image - background, angle, resize=False,
                       preserve_range=True, mode="constant") + background
        mask = rotate(mask, angle, resize=False, order=0,
                      preserve_range=True, mode="constant")
        return image, mask


class HorizontalFlip:
    """Mirror left to right with probability flip_prob."""

    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, sample):
        image, mask = sample
        if np.random.rand() > self.flip_prob:
            return image, mask
        return np.fliplr(image).copy(), np.fliplr(mask).copy()