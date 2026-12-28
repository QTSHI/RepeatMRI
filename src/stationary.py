"""Paired reference interventions. MSE columns in millionths. Last dimension indexes fitted models."""

validate_nce()


def stationary(p, s, t, mask, w, u, eps):
    # Input remains fixed and only the independently generated reference scale u varies.
    z = s + u * eps
    stack = rss(z).astype(float)
    h = float(np.sqrt(np.mean(stack[:, :, corners] ** 2) / 8))
    y = stack[:, mask]
    b = t[mask].astype(float)
    mu = mean8(b, u)
    sh = s.transpose(1, 0, 2, 3)[:, mask].astype(np.complex128)
    unit = sh / np.where(b > 0, b, 1.0)
    unit[0, b == 0] = 1.0
    zbar = z.mean(0).transpose(1, 0, 2, 3)[:, mask]
    proj = (unit.conj() * zbar).sum(0).real
    power = np.sqrt(np.maximum(0, (y * y).mean(0) - 8 * h**2))
    targets = torch.as_tensor(np.stack([b, y.mean(0), mu, proj, power]), device="cuda")
    weights = torch.as_tensor(w, dtype=torch.float64, device="cuda")
    mses = torch.stack([(p - v).square() @ weights for v in targets]) * 1.0e6
    yg = torch.as_tensor(y, device="cuda")
    likelihoods = []
    for sigma in (u, h):
        parts = [(nce(x[None], yg[:, None], sigma) @ weights).mean(0) for x in p.split(18)]
        likelihoods.append(torch.cat(parts))
    # Check the actual vector projection directly, for all model pairs against the first fit.
    covariance = 2.0e6 * ((p - p[:1]) @ ((targets[2] - targets[0]) * weights))
    shifts = mses[2] - mses[0]
    err = float(abs((shifts - shifts[0]) + covariance).max())
    assert err < 1e-7, err
    return torch.cat([mses, torch.stack(likelihoods)]), h, err
