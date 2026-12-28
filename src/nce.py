"""Per-observation noncentral chi error for four independent equal-variance coils."""

from scipy.stats import ncx2
from scipy.special import gamma, hyp1f1
import math


def logscaled(z):
    # log(exp(-z) I3(z)/z^3) by recurrence, with the continuous limit at 0.
    u = torch.where(z < 4, 4.0, z)
    i3e = (1 + 8 / u.square()) * torch.special.i1e(u) - (4 / u) * torch.special.i0e(u)
    high = i3e.log() - 3 * u.log()
    v = z.clamp_max(4).square() / 4
    s = 1.0
    for j in range(16, 0, -1):
        s = 1 + s * v / (j * (j + 3))
    return torch.where(z < 4, s.log() - math.log(48.0) - z, high)


def nce(x, y, sd):
    v = sd * sd
    return 0.5 * (x - y).square() / v + logscaled(y.square() / v) - logscaled(x * y / v)


def validate_nce():
    rng = np.random.default_rng(71215)
    x = rng.uniform(0, 1, 4096)
    x[:12] = 0
    y = rng.uniform(0.0001, 1.4, 4096)
    xg, yg = [torch.as_tensor(a, device="cuda") for a in [x, y]]
    errs = []
    for sd in [0.01, 0.025, 0.06, 0.1]:
        direct = ncx2.logpdf((y / sd) ** 2, 8, (y / sd) ** 2) - ncx2.logpdf(
            (y / sd) ** 2, 8, (x / sd) ** 2
        )
        tested = nce(xg, yg, sd).cpu().numpy()
        errs.append(float(abs(tested - direct).max()))
    assert max(errs) < 1.0e-8, errs
    emit("NCEtest", n=4 * len(x), maxerr=max(errs))
