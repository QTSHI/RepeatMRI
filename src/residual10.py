"""Signed residuals and output clipping on the same test inputs. Fixed E and L fits only."""

c = np.load(root / "cov_train.npy")[:, :, 0].mean((0, 1))
factor = np.linalg.cholesky(4 * c / c.trace().real).astype(np.complex64)
with torch.inference_mode():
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
                t, mask, w, sd = (d[j] for j in ["clean", "mask", "w", "sigma"])
                if digital:
                    s = t[:, None] * d["coils"]
                    labels10 = np.load(root / ("tissues" + path.stem[-2:] + ".npy"))
                else:
                    s = d["signal"]
            full = torch.ones(t.shape, dtype=torch.bool, device="cuda")
            truth = torch.as_tensor(t, dtype=torch.float64, device="cuda")
            roi = torch.from_numpy(mask).cuda()
            weight = torch.as_tensor(w, dtype=torch.float64, device="cuda")
            unit = []
            for rep in range(3):
                rng = np.random.default_rng(seed + 10 * k + rep)
                e = rng.standard_normal((4, 3, 4, 256, 256, 2), dtype=np.float32).view(np.complex64)[
                    ..., 0
                ]
                inputs = [s + float(sd) * e[0]]
                if digital:
                    ed = np.einsum("ij,rsjhw->rsihw", factor, e, optimize=True)
                    inputs.extend([s + 0.025 * e[0], s + float(sd) * ed[0]])
                groups = []
                for j, v in enumerate(inputs):
                    p = predict(rss(v), full).reshape((len(models),) + t.shape)
                    r = p - truth
                    fields = torch.stack([r, r.square(), (p == 0).double(), (p == 1).double()])
                    groups.append(fields[:, :, roi] @ weight)
                    if digital and j == 0:
                        groups.extend(
                            fields[:, :, a].mean(2) for a in torch.as_tensor(labels10, device="cuda")
                        )
                unit.append(torch.stack(groups).cpu().numpy())
            records.append(unit)
            emit("Residual", dataset=ds, k=k, seconds=round(time.time() - t0, 2))
        output("residual_" + ds, np.asarray(records))
