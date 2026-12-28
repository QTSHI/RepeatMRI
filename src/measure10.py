"""Fixed draws, real scores first. The colored-noise panel has no independent-coil mean column."""

c = np.load(root / "cov_train.npy")[:, :, 0].mean((0, 1))
c *= 4 / c.trace().real
factor = np.linalg.cholesky(c).astype(np.complex64)
emit("Shape", trace=float(c.trace().real), error=float(np.max(np.abs(factor @ factor.conj().T - c))))
with torch.inference_mode():
    colored = []
    tissue = []
    for ds, where, seed in [
        ("digital", root, 7260000),
        ("native", root / "semi", 7360000),
        ("risk", root / "risk", 9480000),
    ]:
        digital = ds == "digital"
        paths = sorted(where.glob("digital*.npz" if digital else "*.npz"))
        assert len(paths) == (20 if digital else 50)
        records = []
        for k, path in enumerate(paths):
            with np.load(path) as d:
                t, mask, w, sd0 = (d[j] for j in ["clean", "mask", "w", "sigma"])
                if digital:
                    coils, later = d["coils"], d["later"]
                    s = t[:, None] * coils
                    fixed = [r[mask] for m in (1, 2) for r in correct(later[m], m == 2)]
                    regions = np.load(root / ("tissues" + path.stem[-2:] + ".npy"))
                else:
                    s = d["signal"]
            roi = torch.from_numpy(mask).cuda()
            wt = torch.as_tensor(w, dtype=torch.float64, device="cuda")
            levels = []
            for level, sd in enumerate([float(sd0), 0.025] if digital else [float(sd0)]):
                draws = []
                estimates = []
                for rep in range(3):
                    rng = np.random.default_rng(seed + 10 * k + rep)
                    eps = rng.standard_normal((4, 3, 4, 256, 256, 2), dtype=np.float32).view(
                        np.complex64
                    )[..., 0]
                    x = rss(s + sd * eps[0])
                    if digital and level == 0:
                        pred = predict(x, torch.ones_like(roi)).reshape((len(models),) + t.shape)
                        p = pred[:, roi]
                        errs = (pred - torch.as_tensor(t, device="cuda")) ** 2
                        tissue.append(
                            torch.stack(
                                [
                                    errs[:, r].mean(1) * 1e6
                                    for r in torch.as_tensor(regions, device="cuda")
                                ]
                            )
                            .cpu()
                            .numpy()
                        )
                        e = np.einsum("ij,rsjhw->rsihw", factor, eps, optimize=True)
                        col_pred = predict(rss(s + sd * e[0]), roi)
                        obs = rss(s + sd * e[1:]).astype(float)
                        est = float(np.sqrt(np.mean(obs[:, :, corners] ** 2) / 8))
                        y = torch.as_tensor(obs[:, mask], device="cuda")
                        truth = torch.as_tensor(t[mask], device="cuda")
                        vals = [
                            (col_pred - truth).square() @ wt * 1e6,
                            (col_pred - y.mean(0)).square() @ wt * 1e6,
                        ]
                        for noise in (sd, est):
                            vals.append(
                                torch.cat(
                                    [
                                        (nce(q[None], y[:, None], noise) @ wt).mean(0)
                                        for q in col_pred.split(18)
                                    ]
                                )
                            )
                        colored.append(torch.stack(vals).cpu().numpy())
                        emit("Covariance", k=k, draw=rep, sd=sd, estimated=est)
                    else:
                        p = predict(x, roi)
                    scores, h, err = stationary(p, s, t, mask, w, sd, eps[1:])
                    estimates.append(h)
                    if digital:
                        moving = []
                        for m in (1, 2):
                            target = rss(later[m][:, None] * coils + sd * eps[1:]).astype(float).mean(0)
                            moving.extend(r[mask] for r in correct(target, m == 2))
                        targets = torch.as_tensor(np.stack(moving + fixed), device="cuda")
                        gap = torch.stack([(p - v).square() @ wt for v in targets]) * 1.0e6
                        scores = torch.cat([scores, gap])
                    draws.append(scores.cpu().numpy())
                levels.append(draws)
                emit(
                    "Score",
                    dataset=ds,
                    k=k,
                    level=level,
                    sd=sd,
                    estimated=estimates,
                    n=int(mask.sum()),
                    sec=round(time.time() - t0, 2),
                    identity=err,
                )
            records.append(levels)
        output(ds + "10", np.array(records))
        if digital:
            output("colored10", np.array(colored).reshape(20, 3, 4, len(models)))
            output("tissue10", np.array(tissue).reshape(20, 3, 3, len(models)))
