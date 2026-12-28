"""Make the controlled training pairs and the adjacent-slice evaluation set on Colab."""

import h5py
from scipy.fft import fftshift, ifftshift, ifft2
from scipy.special import gamma, hyp1f1
from scipy.stats import ncx2
from threadpoolctl import threadpool_limits

threadpool_limits(1)
dest = root / "control"
dest.mkdir(exist_ok=True)
edge = np.minimum(np.arange(256), np.arange(255, -1, -1)) < 16
corners = edge[:, None] & edge[None, :]


def mean_rss(t, sigma):
    return (
        sigma
        * np.sqrt(2)
        * gamma(4.5)
        / gamma(4)
        * hyp1f1(-0.5, 4, -0.5 * (t.astype(np.float64) / sigma) ** 2)
    )


# Check the noncentral chi mean by integrating the density of its square.
check = []
for u in (0.0, 0.25, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0):
    d = ncx2(8, u * u)
    check.append(
        abs(mean_rss(np.array(u), 1.0) - d.expect(np.sqrt, lb=d.ppf(1e-13), ub=d.ppf(1 - 1e-13)))
    )
emit("MeanCheck", maxerr=float(max(check)))
assert max(check) < 1e-7
t0 = time.time()
for group, ids, offset in [
    ("train", trainids, 0),
    ("validation", validids, len(trainids)),
    ("test", testids, 0),
]:
    while not (root / (group + ".ready")).exists():
        if (root / "setup.err").exists():
            raise RuntimeError("Check setup")
        time.sleep(3)
    for i, pid in enumerate(ids):
        for q, seq in enumerate(("T1", "T2")):
            k = 2 * (offset + i) + q
            with h5py.File(root / "repeats" / f"{pid}_{seq}02.h5") as f:
                a = f["kspace"][:]
            z = fftshift(ifft2(ifftshift(a, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
            mag = np.linalg.norm(z, axis=1)
            j = round(mag.size * 0.999) - 1
            gain = np.partition(mag.ravel(), j)[j]
            z /= gain
            r = torch.load(root / "stacks" / (pid + seq + ".pt"), map_location="cpu", weights_only=True)[
                1
            ].numpy()
            err = float(abs(np.clip(mag / gain, 0, 1) - r).max())
            assert err < 0.0001
            if group == "test":
                ix = np.array([5, 8, 11])
                sig = gaussian_filter(z[ix], (0, 0, 1, 1))
                truth = np.linalg.norm(sig, axis=1)
                roi = masks(torch.from_numpy(r[ix]))[0].numpy()
                roi[:, :12] = roi[:, -12:] = roi[:, :, :12] = roi[:, :, -12:] = False
                eta = float(np.sqrt(np.mean(abs(z[ix][:, :, corners]) ** 2) / 2))
                assert roi.sum() > 0 and eta > 0
                np.savez(
                    dest / f"adj{i:02}_{seq}.npz",
                    signal=sig,
                    clean=truth,
                    sigma=eta,
                    mask=roi,
                    w=np.full(roi.sum(), 1 / roi.sum()),
                )
                emit("Adjacent", k=k, sd=eta, n=int(roi.sum()), err=err)
                continue
            sd = float(np.sqrt(np.mean(abs(z[[6, 9, 12]][:, :, corners]) ** 2) / 2))
            sig = gaussian_filter(z, (0, 0, 1, 1))
            truth = np.linalg.norm(sig, axis=1)
            gen = np.random.default_rng(8120000 + k)

            def observe():
                eps = gen.standard_normal((*sig.shape, 2), dtype=np.float32).view(np.complex64)[..., 0]
                return np.linalg.norm(sig + sd * eps, axis=1)

            x = observe()
            noisy = (observe() + observe()) * 0.5
            offset_rss = mean_rss(truth, sd) - truth
            centred = (noisy - offset_rss).astype(np.float32)
            delta = float(np.max(abs(centred.astype(float) - noisy + offset_rss)))
            assert 0 < sd and np.isfinite(centred).all() and delta < 1e-6
            batch = np.stack([x, noisy, centred, truth], axis=1)
            np.save(dest / f"{pid}{seq}.npy", batch)
            emit(
                "Controlled",
                k=k,
                split=group,
                contrast=seq,
                sigma=sd,
                shift=float(offset_rss.mean()),
                residual=float((centred - truth).mean()),
                negative=float((centred < 0).mean()),
                err=err,
                same_noise=delta,
                sha=hashlib.sha256(batch).hexdigest(),
                seconds=round(time.time() - t0, 1),
            )
    (root / (group + ".prepared")).touch()
