with torch.inference_mode():
    for dataset in datasets:
        phantom = dataset == "digital"
        paths = sorted(
            root.glob("digital*.npz")
            if phantom
            else (root / "semi").glob("*.npz")
            if dataset == "native"
            else (root / "risk").glob("*.npz")
            if dataset == "risk"
            else (root / "control").glob("adj*.npz")
        )
        assert len(paths) == (20 if phantom else 50)
        results = []
        strata = []
        for k, path in enumerate(paths):
            with np.load(path) as d:
                t, mask, w, sigma = (d[n] for n in ["clean", "mask", "w", "sigma"])
                if phantom:
                    coils, later = d["coils"], d["later"]
                    s = t[:, None] * coils
                    moved0 = [r[mask] for m in (1, 2) for r in correct(later[m], m == 2)]
                else:
                    s = d["signal"]
            roi = torch.from_numpy(mask).cuda()
            weights_gpu = torch.as_tensor(w, dtype=torch.float64, device="cuda")
            levels = []
            for level, sd in enumerate([float(sigma), 0.025] if phantom else [float(sigma)]):
                scales = [sd]
                if dataset == "native":
                    with np.load(paths[k ^ 1]) as other:
                        sd2 = float(other["sigma"])
                    scales += [math.sqrt((sd**2 + sd2**2) / 2), sd2]
                if not phantom:
                    tt = t[mask].astype(float)
                    shift = mean8(tt, sd) - tt
                    a, b = np.quantile(tt / sd, [0.25, 0.75])
                    groups = [(tt / sd <= a), (tt / sd >= b)]
                observed = []
                shats = []
                error = 0.0
                for rep in range(3):
                    rng = np.random.default_rng(
                        dict(digital=7260000, native=7360000, adjacent=8460000, risk=9480000)[dataset]
                        + 10 * k
                        + rep
                    )
                    eps = rng.standard_normal((4, 3, 4, 256, 256, 2), dtype=np.float32).view(
                        np.complex64
                    )[..., 0]
                    x = rss(s + sd * eps[0])
                    p = predict(x, roi)
                    rules = []
                    estimates = []
                    for u in scales:
                        scores, h, err = stationary(p, s, t, mask, w, u, eps[1:])
                        estimates.append(h)
                        error = max(error, err)
                        if phantom:
                            moving = []
                            for l in (1, 2):
                                target = (
                                    rss(later[l][:, None] * coils + sd * eps[1:]).astype(float).mean(0)
                                )
                                moving.extend(r[mask] for r in correct(target, l == 2))
                            vals = torch.as_tensor(np.stack(moving + moved0), device="cuda")
                            interpolated = (
                                torch.stack([(p - v).square() @ weights_gpu for v in vals]) * 1.0e6
                            )
                            scores = torch.cat([scores, interpolated])
                        rules.append(scores.cpu().numpy())
                    if not phantom:
                        # SNR quartiles use only the template signal in each of the two constructed sets.
                        residual = p.cpu().numpy() - tt
                        strata.append(
                            [
                                [
                                    k,
                                    rep,
                                    g,
                                    int(group.sum()),
                                    sd,
                                    tt[group].mean(),
                                    shift[group].mean(),
                                    *residual[:, group].mean(1),
                                    *((residual[:, group] ** 2).mean(1)),
                                ]
                                for g, group in enumerate(groups)
                            ]
                        )
                    observed.append(rules)
                    shats.append(estimates)
                levels.append(observed)
                emit(
                    "Score",
                    dataset=dataset,
                    k=k,
                    level=level,
                    ref=scales,
                    estimated=shats,
                    voxels=int(mask.sum()),
                    identity=error,
                    elapsed=round(time.time() - t0, 2),
                    peak=torch.cuda.max_memory_allocated() // 1048576,
                )
            results.append(levels)
        output(dataset + "8", np.asarray(results)[:, :, :, 0] if phantom else np.asarray(results)[:, 0])
        if strata:
            output("strata_" + dataset, np.asarray(strata).reshape(50, 3, 2, -1))
