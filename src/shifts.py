from scipy.ndimage import shift, distance_transform_edt

weights = np.sinc(np.arange(-2, 4) - 0.5) * np.sinc((np.arange(-2, 4) - 0.5) / 3)
weights /= weights.sum()


def correct(a, diag):
    disp = (0, -0.5 if diag else 0, -0.5)
    f = np.fft.fftfreq(256)
    phase = np.exp(1j * np.pi * (f[None, :] + int(diag) * f[:, None]))
    ft = np.fft.ifft2(np.fft.fft2(a) * phase).real
    w = a
    for axis in [-1, -2] if diag else [-1]:
        w = sum(v * np.roll(w, -j, axis) for v, j in zip(weights, range(-2, 4)))
    return [shift(a, disp, order=1, mode="mirror"), shift(a, disp, order=3, mode="mirror"), w, ft]
