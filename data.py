"""PanCollection arrays in NCHW order and sensor digital-number units."""
from pathlib import Path

import h5py
import numpy as np
import pywt
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

SENSORS = {"wv3": (8, 2047.), "gf2": (4, 1023.), "qb": (4, 2047.)}


class Scenes(Dataset):
    def __init__(self, path, sensor, require_gt=False):
        self.path = Path(path)
        self.bands, self.scale = SENSORS[sensor]
        self.is_h5 = h5py.is_hdf5(self.path)
        self.arrays = None
        if self.is_h5:
            with h5py.File(self.path, "r") as handle:
                self._check(handle, require_gt)
        else:
            self.arrays = loadmat(self.path, variable_names=["pan", "lms", "gt"])
            self._check(self.arrays, require_gt)

    def _check(self, handle, require_gt):
        if not {"lms", "pan"} <= set(handle):
            raise ValueError("Input requires lms and pan arrays.")
        sizes = handle["lms"].shape
        if len(sizes) != 4 or sizes[1] != self.bands or not sizes[0]:
            raise ValueError(f"Expected nonempty NCHW lms with {self.bands} bands, got {sizes}")
        n, _, h, w = sizes
        if h % 8 or w % 8 or handle["pan"].shape != (n, 1, h, w):
            raise ValueError("Expected aligned NCHW PAN/LMS arrays with H and W divisible by 8.")
        self.length = n
        self.has_gt = "gt" in handle
        if (require_gt and not self.has_gt) or (self.has_gt and handle["gt"].shape != sizes):
            raise ValueError("Training requires gt with the same dimensions as lms.")

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.arrays is None:
            self.arrays = h5py.File(self.path, "r")
        lms = np.asarray(self.arrays["lms"][i], dtype=np.float64)
        pan = np.asarray(self.arrays["pan"][i], dtype=np.float64)
        if self.has_gt:
            lms = lms.clip(1., self.scale)
        ll, _ = pywt.dwt2(lms, "db1", axes=(-2, -1))
        _, (horizontal, vertical, diagonal) = pywt.dwt2(pan, "db1", axes=(-2, -1))
        wave = np.concatenate([ll, horizontal, diagonal, vertical])
        item = {"lms": lms, "pan": pan, "wave": wave}
        if self.has_gt:
            item["gt"] = self.arrays["gt"][i]
        return {k: torch.from_numpy(np.asarray(v, dtype=np.float32) / self.scale)
                for k, v in item.items()}
