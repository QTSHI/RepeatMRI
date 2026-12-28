"""Verify the held-out complex background estimates from HDF5 by a separate CPU reconstruction."""

from pathlib import Path
import json, h5py, numpy as np
from scipy.fft import fftshift, ifftshift, ifft2

root = Path(__file__).resolve().parent
test = next(
    json.loads(r[6:])["test"]
    for r in (root / "setup.log").read_text().splitlines()
    if r.startswith("Split ")
)
probe = np.load(root / "cov_test.npy")
maxabs = 0.0
for k, person in enumerate(test):
    for j, contrast in enumerate(("T1", "T2")):
        stamps = []
        for rep in (1, 2, 3):
            with h5py.File(root / "repeats" / f"{person}_{contrast}0{rep}.h5") as h:
                raw = h["kspace"][:].astype("complex128")
            z = fftshift(ifft2(ifftshift(raw, axes=(-2, -1)), norm="ortho", workers=1), axes=(-2, -1))
            if rep == 2:
                v = np.sqrt((np.abs(z) ** 2).sum(1)).ravel()
                m = round(0.999 * len(v)) - 1
                g = np.partition(v, m)[m]
            corner = np.r_[:16, 240:256]
            stamps.append(
                z[:, :, corner][:, :, :, corner]
                .reshape(18, 4, 2, 16, 2, 16)
                .transpose(0, 2, 4, 1, 3, 5)
                .reshape(72, 4, 256)
            )
        a, b, c = stamps
        for method, noise in enumerate(((a - c) / (np.sqrt(2) * g), b / g)):
            matrix = np.mean([np.cov(t) for t in noise], axis=0)
            maxabs = max(maxabs, np.max(np.abs(matrix - probe[k, j, method])))
print(
    "Independent", json.dumps(dict(people=len(test), measurements=4 * len(test), max_abs=float(maxabs)))
)
assert maxabs < 1.0e-8
