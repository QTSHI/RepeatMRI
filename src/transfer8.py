@torch.inference_mode()
def predictions(nets, x, roi):
    h, w = x.shape[-2:]
    # Symmetric reflection to the next multiple of sixteen on both external grids.
    u, v = (-h) % 16, (-w) % 16
    x = F.pad(x[:, None], (v // 2, v - v // 2, u // 2, u - u // 2), mode="reflect")
    batch = 3 if len(nets) == 1 else 10
    return torch.stack(
        [
            torch.cat([m(t)[:, 0, u // 2 : u // 2 + h, v // 2 : v // 2 + w] for t in x.split(batch)])[
                roi
            ].clamp(0, 1)
            for m in nets
        ]
    )


"""Use the same padded inference as in the preceding study."""
scores = []
for i in range(23):
    for site in ("HFC", "HFE"):
        for seq in ("T1", "T2"):
            with np.load(root / "external" / f"{i}_{seq}_{site}.npz") as d:
                x, roi, y = [torch.from_numpy(d[k]).cuda() for k in ("x", "roi", "y")]
            p = torch.cat([predictions(models, x, roi), x[roi][None]])
            losses = torch.stack([(p - r).square().mean(1, dtype=torch.float64) * 1e6 for r in y])
            scores.append(losses.cpu().numpy())
    emit("Transfer", person=i, sec=round(time.time() - t0, 1))
output(transfer_key, scores)
