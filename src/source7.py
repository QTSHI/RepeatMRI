import h5py
from scipy.fft import ifftshift, ifft2, fftshift

base = Path(".")
while not (base / "test.ready").exists():
    time.sleep(4)
out = base / "semi"
out.mkdir(exist_ok=True)
ix = np.array([6, 9, 12])
edge = np.minimum(np.arange(256), np.arange(255, -1, -1)) < 16
corners = edge[:, None] & edge[None, :]
for k, pid in enumerate(testids):
    for seq in ["T1", "T2"]:
        f = base / "repeats" / (pid + "_" + seq + "02.h5")
        with h5py.File(f) as h:
            a = h["kspace"][:]
        z = fftshift(ifft2(ifftshift(a, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
        mag = np.linalg.norm(z, axis=1)
        i = round(mag.size * 0.999) - 1
        gain = np.partition(mag.ravel(), i)[i]
        coils = z[ix] / gain
        x = mag[ix] / gain
        ref = torch.load(base / "stacks" / (pid + seq + ".pt"), map_location="cpu", weights_only=True)[
            1, ix
        ].numpy()
        err = float(abs(np.clip(x, 0, 1) - ref).max())
        assert err < 0.0001, err
        roi = masks(torch.from_numpy(ref))[0].numpy()
        roi[:, :12] = roi[:, -12:] = False
        roi[:, :, :12] = roi[:, :, -12:] = False
        eta = float(np.sqrt(np.mean(abs(coils[:, :, corners]) ** 2) / 2))
        latent = gaussian_filter(coils, (0, 0, 1, 1))
        truth = np.linalg.norm(latent, axis=1)
        assert np.isfinite(eta) and eta > 0 and roi.sum() > 0
        w = np.full(roi.sum(), 1.0 / roi.sum())
        np.savez(out / f"{k:02}_{seq}.npz", clean=truth, signal=latent, mask=roi, w=w, sigma=eta)
        emit(
            "Base",
            index=k,
            contrast=seq,
            hash=hashlib.sha256(f.read_bytes()).hexdigest(),
            rms=eta,
            discrepancy=err,
            roi=int(roi.sum()),
            overlap=int(roi[:, corners].sum()),
            gain=float(gain),
            corners=float(np.sqrt(np.mean(truth[:, corners] ** 2))),
            p99=float(np.percentile(truth[roi], 99)),
        )
