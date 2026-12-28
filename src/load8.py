"""Load the ordered models in this scoring group. Archive names and digests with each scoring stage."""

from threadpoolctl import threadpool_limits

threadpool_limits(1)
models = []
labels = []
for arm, kinds in candidates.items():
    for i, j in pairs8 if arm in "SC" else pairs8[:3]:
        for arch in kinds:
            name = f"{prefix}{arm}_{arch}_{i}_{j}"
            path = root / (name + ".pt")
            m = build10(arch)
            m.load_state_dict(torch.load(path, weights_only=True))
            models.append(m.eval())
            labels.append(name)
            emit("Model", name=name, sha=hashlib.sha256(path.read_bytes()).hexdigest())


def output(name, records):
    a = np.asarray(records)
    assert np.isfinite(a).all()
    path = root / (prefix + name + ".npy")
    np.save(path, a)
    emit(
        "Output", file=path.name, sha=hashlib.sha256(path.read_bytes()).hexdigest(), shape=list(a.shape)
    )


def mean8(t, sigma):
    return (
        sigma
        * np.sqrt(2)
        * gamma(4.5)
        / gamma(4)
        * hyp1f1(-0.5, 4, -0.5 * (t.astype(np.float64) / sigma) ** 2)
    )


def predict(x, roi):
    v = torch.from_numpy(x[:, None]).cuda()
    return torch.stack([m(v)[:, 0][roi] for m in models]).clamp(0, 1).double()


def rss(z):
    return np.linalg.norm(z, axis=-3)


edge = np.minimum(np.arange(256), np.arange(255, -1, -1)) < 16
corners = edge[:, None] & edge[None, :]
t0 = time.time()
