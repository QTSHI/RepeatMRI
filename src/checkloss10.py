"""NCE implementation and gradient at zero, both sides of the series switch and high SNR."""

from scipy.special import ive

validate_nce()
rng = np.random.default_rng(10261228)
x = rng.uniform(0.0001, 1.25, 8192)
y = rng.uniform(0.0001, 1.4, len(x))
sd = rng.uniform(0.009, 0.115, len(x))
sd[:9] = 0.05
y[:9] = 0.10
x[:9] = np.array([0.0, 1e-9, 0.02, 1.0, 3.99999, 4.0, 4.00001, 7.0, 40.0]) * sd[:9] ** 2 / y[:9]
u = x * y / sd**2
xg, yg, sg = [torch.tensor(d, device="cuda", dtype=torch.float64) for d in (x, y, sd)]
xg.requires_grad_()
ell = 2 * sg.square() * nce(xg, yg, sg)
grad = torch.autograd.grad(ell.sum(), xg)[0].cpu().numpy()
ratio = np.divide(ive(4, u), ive(3, u), out=np.zeros_like(x), where=u > 0)
want = 2 * (x - y * ratio)
err = abs(grad - want).max()
target = (
    2
    * sd**2
    * (ncx2.logpdf((y / sd) ** 2, 8, (y / sd) ** 2) - ncx2.logpdf((y / sd) ** 2, 8, (x / sd) ** 2))
)
diff = np.max(abs(target - ell.detach().cpu().numpy()))
emit("Gradient", n=len(x), value_error=float(diff), gradient_error=float(err), at_zero=float(grad[0]))
assert diff < 1e-8 and err < 1e-8
for kind in ("UNet", "NAF", "MDTA", "Narrow"):
    torch.manual_seed(101)
    m = build10(kind)
    param = sum(p.numel() for p in m.parameters())
    assert param == dict(UNet=468228, NAF=27012, MDTA=41034, Narrow=41469)[kind]
    batch = torch.rand(24, 1, 64, 64, device="cuda")
    pred = m(batch)
    assert torch.equal(pred, batch)
    emit("Architecture", kind=kind, parameters=param)
