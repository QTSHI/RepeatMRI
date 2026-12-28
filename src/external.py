"""Independent scanner stress test, no adaptation to paired images."""

from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
import itertools
from threadpoolctl import threadpool_limits

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
threadpool_limits(1)
start = time.time()
folder = Path("./external")
folder.mkdir(exist_ok=True)
base = "https://s3.amazonaws.com/openneuro.org/ds006557/"
meta = json.loads(urlopen(base + "dataset_description.json", timeout=60).read())
assert meta["License"] == "CC0" and meta["DatasetDOI"].endswith("v1.0.2")
emit("Dataset", doi=meta["DatasetDOI"], sitk=sitk.Version_VersionString(), nib=nib.__version__)


def fetch(item):
    pid, seq, site = item
    sub = f"sub-HYPE{pid:02}"
    name = f"{sub}_ses-{site}_acq-axi_{seq}w.nii.gz"
    file = folder / name
    if not file.exists():
        with urlopen(base + f"{sub}/ses-{site}/anat/{name}", timeout=90) as req:
            file.write_bytes(req.read())
    return file


sites = ["HFC", "HFE"]
keys = list(itertools.product(range(23), ["T1", "T2"]))
with ThreadPoolExecutor(4) as pool:
    files = list(pool.map(fetch, [(p, s, h) for p, s in keys for h in sites]))
manifest = hashlib.sha256()
for f in files:
    manifest.update((f.name + " " + hashlib.sha256(f.read_bytes()).hexdigest() + "\n").encode())
emit("Files", count=len(files), sha=manifest.hexdigest())
assert manifest.hexdigest() == "d39d69e9f499614c591fd41f15c5d00f25cd76472cabd00b8490364a41da6044"


def read(p):
    img = nib.load(p)
    v = np.asarray(img.dataobj, dtype=np.float32).T.copy()
    assert nib.aff2axcodes(img.affine) == ("R", "A", "S") and v.shape[0] == 40 and np.isfinite(v).all()
    v = np.clip(v / np.percentile(v, 99.9), 0, 1).astype(np.float32)
    im = sitk.GetImageFromArray(v)
    a = img.affine
    sp = np.linalg.norm(a[:3, :3], axis=0)
    im.SetSpacing(sp.tolist())
    im.SetDirection((a[:3, :3] / sp).ravel().tolist())
    im.SetOrigin(a[:3, 3].tolist())
    return v, im, a


def lanczos(v, p):
    # Normalized, separable radius-three kernel at interior z,y,x points.
    base = np.floor(p).astype(int)
    taps = np.arange(-2, 4)
    z = p[:, None] - base[:, None] - taps[None, :, None]
    a = np.sinc(z) * np.sinc(z / 3)
    a /= a.sum(1, keepdims=True)
    ix = base[:, None] + taps[None, :, None]
    out = np.zeros(len(p[0]))
    for i, j in itertools.product(range(6), repeat=2):
        row = v[ix[0, i], ix[1, j], ix[2]]
        out += (row * a[2]).sum(0) * a[0, i] * a[1, j]
    return out


for n, (pid, seq) in enumerate(keys):
    scans = [read(f) for f in files[2 * n : 2 * n + 2]]
    for i, site in enumerate(sites):
        fixed, im, af = scans[i]
        moving, mob, am = scans[1 - i]
        tx = sitk.Euler3DTransform(
            sitk.CenteredTransformInitializer(
                im, mob, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
            )
        )
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsCorrelation()
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=2.0, minStep=0.02, numberOfIterations=80, relaxationFactor=0.6
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([2, 1])
        reg.SetSmoothingSigmasPerLevel([2.0, 0.0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(tx, inPlace=True)
        reg.Execute(im, mob)
        t = np.eye(4)
        t[:3, :3] = np.array(tx.GetMatrix()).reshape(3, 3)
        t[:3, 3] = tx.TransformPoint((0.0, 0.0, 0.0))
        mat = np.linalg.inv(am) @ t @ af
        roi = masks(torch.from_numpy(fixed))[0].numpy()
        roi[:10] = roi[30:] = False
        roi[:, :6] = roi[:, -6:] = False
        roi[:, :, :6] = roi[:, :, -6:] = False
        pts = np.array(np.where(roi))
        xyz = mat[:3, :3] @ pts[::-1] + mat[:3, 3:]
        p = xyz[::-1]
        valid = ((p >= 2) & (p < np.array(moving.shape)[:, None] - 3)).all(0)
        roi[tuple(pts[:, ~valid])] = False
        p = p[:, valid]
        values = [map_coordinates(moving, p, order=q, mode="mirror") for q in [1, 3]]
        values.append(lanczos(moving, p))
        y = np.clip(np.stack(values), 0, 1).astype(np.float32)
        pre = np.corrcoef(fixed[roi], moving[roi])[0, 1]
        post = np.corrcoef(fixed[roi], y[0])[0, 1]
        np.savez(folder / f"{pid}_{seq}_{site}.npz", x=fixed[10:30], roi=roi[10:30], y=y)
        emit(
            "Registration",
            pid=pid,
            seq=seq,
            site=site,
            pre=pre,
            post=post,
            fg=int(roi.sum()),
            retained=valid.mean(),
            matrix=mat.tolist(),
            seconds=round(time.time() - start, 2),
        )
