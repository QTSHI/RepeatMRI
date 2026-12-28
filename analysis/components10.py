"""Explain test MSE by the squared unit-level mean residual and remaining spread."""

from scoreio import *

z = ZipFile("run10.zip")
models = measured(z, "residual10")
components = []
per_unit = []
for group in ("digital", "native", "risk"):
    values = read(z, "residual_" + group).mean(1)
    if group == "digital":
        labels = ("matched", "CSF", "GM", "WM", "low", "colored")
    else:
        labels = ("primary" if group == "native" else "risk",)
        values = values.reshape(25, 2, 1, 4, 24).mean(1)
    for k, region in enumerate(labels):
        for net in nets:
            for arm in ("E", "L"):
                x = values[:, k][..., index(models, arm, net)].mean(-1)
                signed = x[:, 0] * 1e3
                square = signed**2
                mse = x[:, 1] * 1e6
                data = np.column_stack([signed, square, mse - square, mse, x[:, 2:] * 100])
                components.append([region, names[net], arm, len(x), *data.mean(0)])
                per_unit.extend([region, names[net], arm, i + 1, *row] for i, row in enumerate(data))
cols = "signed_1e3 squared_mean_1e6 spread_1e6 mse_1e6 percent_zero percent_one"
write("components10", "test model arm n " + cols, components)
write("component_units10", "test model arm unit " + cols, per_unit)
for region in ("matched", "GM", "WM", "primary", "risk"):
    chosen = np.array([row[4:] for row in components if row[0] == region])
    print(region, "max percent zero, max percent one", np.round(chosen[:, -2:].max(0), 6))
