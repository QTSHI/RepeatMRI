"""Sensitivity study. Estimate every transform again after common volume scaling."""


def refit():
    import SimpleITK as sitk

    assert sitk.Version_VersionString() == "2.5.3"
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

    def image(arr, stride=1):
        if stride > 1:
            arr = gaussian_filter(arr, (0.4, 2, 2))[:, ::stride, ::stride]
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing([240 / 256 * stride, 240 / 256 * stride, 6.0])
        return im

    def align(fixed, moving):
        tx = sitk.Euler3DTransform()
        tx.SetCenter((119.53125, 119.53125, 51.0))
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsCorrelation()
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1.0,
            minStep=0.01,
            numberOfIterations=60,
            relaxationFactor=0.6,
            gradientMagnitudeTolerance=1.0e-7,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetInitialTransform(tx, inPlace=True)
        reg.Execute(fixed, moving)
        return tx, dict(
            theta=tx.GetParameters(), cost=reg.GetMetricValue(), steps=reg.GetOptimizerIteration()
        )

    def matrix(t):
        m = np.eye(4)
        m[:3, :3] = np.array(t.GetMatrix()).reshape(3, 3) * pitch[None, :] / pitch[:, None]
        m[:3, 3] = center + np.array(t.GetTranslation()) / pitch - m[:3, :3] @ center
        return m

    pitch = np.array([0.9375, 0.9375, 6.0])
    center = np.array([127.5, 127.5, 8.5])
    for pid in testids:
        for seq in ["T1", "T2"]:
            z = get_stack4(pid, seq).cpu().numpy()
            small = [image(t, 4) for t in z]
            tx, _ = align(small[1], small[0])
            link = matrix(tx)
            maps = []
            for j in range(3, 6):
                direct = matrix(align(small[1], small[j])[0])
                via = matrix(align(small[0], small[j])[0])
                maps.append([direct.tolist(), via.tolist()])
            emit("Maps", pid=pid, seq=seq, link=link.tolist(), maps=maps)


refit()
