"""Background measurements. Only training people determine the stress-test covariance."""

import h5py

dest = root / "observed"
dest.mkdir(exist_ok=True)


def covariance(z):
    x = torch.stack([z[:, :, :16, :16], z[:, :, :16, -16:], z[:, :, -16:, :16], z[:, :, -16:, -16:]], 2)
    x = x.permute(1, 0, 2, 3, 4).cpu().numpy().astype(np.complex128).reshape(4, 72, 256)
    x -= x.mean(2, keepdims=True)
    x = x.reshape(4, -1)
    return x @ x.conj().T / (72 * 255)


def coil(p, seq, j):
    with h5py.File(root / "repeats" / f"{p}_{seq}0{j}.h5") as f:
        k = torch.as_tensor(f["kspace"][:], device="cuda")
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )


def mag(z):
    return z.abs().square().sum(1).sqrt()


for group, ids in [("train", trainids), ("validation", validids), ("test", testids)]:
    cov = []
    for i, p in enumerate(ids):
        for seq in ("T1", "T2"):
            a, x, b = [coil(p, seq, j) for j in (1, 2, 3)]
            r = mag(x)
            scale = r.flatten().kthvalue(round(r.numel() * 0.999)).values
            stack = torch.stack([mag(a), r, mag(b)]) / scale
            assert torch.equal(stack.clamp(0, 1), get_stack4(p, seq)[:3])
            delta = (a - b) / (np.sqrt(2.0) * scale)
            cov.append([covariance(delta), covariance(x / scale)])
            if group != "test":
                stacks = stack[[0, 2]].cpu().numpy()
                np.save(dest / f"{p}{seq}.npy", stacks)
            emit(
                "Coil",
                split=group,
                index=i,
                seq=seq,
                gain=float(scale),
                above_one=float((stack[[0, 2]] > 1).float().mean()),
            )
    arr = np.array(cov).reshape(len(ids), 2, 2, 4, 4)
    target = root / ("cov_" + group + ".npy")
    np.save(target, arr)
    emit(
        "Output",
        file=target.name,
        sha=hashlib.sha256(target.read_bytes()).hexdigest(),
        shape=list(arr.shape),
    )
