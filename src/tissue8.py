"""Fully paired analysis of the three digital tissue strata. No natural scan labels are inferred."""

stats = []
original = []
with torch.inference_mode():
    for k, path in enumerate(sorted(root.glob("digital*.npz"))):
        with np.load(path) as d:
            a, sd, coils, mask, w = (d[n] for n in ["clean", "sigma", "coils", "mask", "w"])
        sd = float(sd)  # Same scalar precision and input dtype as the main digital evaluation.
        signal = a[:, None] * coils
        offset = mean8(a, sd) - a
        regions = np.load(root / ("tissues" + path.stem[-2:] + ".npy"))
        allmask = np.ones(a.shape, dtype=bool)
        f = []
        for rep in range(3):
            gen = np.random.default_rng(7260000 + 10 * k + rep)
            eps = gen.standard_normal((4, 3, 4, 256, 256, 2), dtype=np.float32).view(np.complex64)[
                ..., 0
            ]
            x = rss(signal + sd * eps[0])
            ref = rss(signal + sd * eps[1:]).astype(float).mean(0)
            pred = (
                predict(x, torch.from_numpy(allmask).cuda())
                .cpu()
                .numpy()
                .reshape((len(models),) + a.shape)
            )
            delta = pred - a
            f.append((delta[:, mask] ** 2) @ w * 1e6)
            obs = []
            for roi in regions:
                errors = delta[:, roi]
                obs.append(
                    [
                        roi.sum(),
                        sd,
                        a[roi].astype(float).mean(),
                        offset[roi].mean(),
                        (ref[roi] - a[roi]).mean(),
                        *errors.mean(1),
                        *(errors**2).mean(1),
                    ]
                )
            stats.append(obs)
        original.append(f)
        emit("Tissues", k=k, sid=path.stem[-2:], seconds=round(time.time() - t0, 1))
validation = np.load(root / "digital8.npy")[:, 0, :, 0]
err = float(np.max(abs(validation - original)))
emit("Recheck", maxerr=err)
assert err < 1.0e-6
output("tissue8", np.asarray(stats).reshape(20, 3, 3, -1))
