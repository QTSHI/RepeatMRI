# RepeatMRI

Which denoising model looks best when the reference MRI scan is itself noisy? RepeatMRI compares training targets and scoring references using paired repeat scans, simulated signals and fixed model comparisons.

重复扫描 MRI 去噪中，参考图像本身也有噪声。这个项目比较不同训练目标和评分参照下的模型选择结果。可先在本机离线检查实验脚本。

This repository contains code and operating instructions only. It contains no scan list, measured transform, image, model weight, score, execution log or article. The programs read the official split at runtime and refit the rigid maps. Keep the output directory private. Downloaded metadata and logs there can contain dataset identifiers.

## Offline check

Use Python 3.12 or 3.13 from the repository root. Only the standard library is needed. Both commands can run offline with no data, weights or GPU.

~~~sh
python run.py check
python run.py list
~~~

The first command should print `28 jobs and 13 analyses compiled. No data accessed.` The second lists the stage names. These checks cover script generation and syntax. Recomputing scores requires the experiments below.

The [R10 source snapshot](https://github.com/QTSHI/RepeatMRI/tree/02e7c55fc928a37723274d71fc84ccf8b5c21a86) fixes the original code and setup notes. Use that commit when referring to the original pipeline.

## Full GPU experiment

Start in a fresh Google Colab GPU runtime with the repository checked out. The commands below download inputs, train networks and recompute selection decisions. Keep all working files outside the checkout.

The original GPU environment used a Tesla T4 (15 GiB), Python 3.13, PyTorch 2.14.1 with CUDA 13.0, NumPy 2.4.6, SciPy 1.16.3, h5py 3.14.0, OpenCV 4.14.0 and NiBabel 5.5.0. Use a CUDA-compatible CuPy build, requests and threadpoolctl. Install SimpleITK in the remote runtime. Check dataset terms before downloading. Allow several hours and ample temporary disk space (at least 60 GiB recommended).

~~~sh
python -m pip install SimpleITK==2.5.3
python run.py prepare
python run.py main
python run.py extend
python run.py archive
python run.py analyse
~~~

The equivalent single command is **python run.py all**. Experiment outputs default to **/content/repeatmri-run**. To change it pass the same **--work /absolute/path** outside the checkout on every command. Start each independent run in a fresh directory. To repeat one completed or interrupted step use **python run.py job STAGE** with a name shown by **list**. A rerun overwrites that step's local output. Rerun all dependent steps afterward. No files are sent to a tracking service.

## What runs

| Group | Work |
| --- | --- |
| prepare | Check likelihood values and derivatives, read the manifest, verify downloads, build digital and scan-derived signals, measure coil covariance, refit rigid registrations. |
| main | Train three networks on paired simulated targets and on two acquired targets. Refit the diagonal cells separately. Score stationary, displaced and registered references, tissue masks and the scanner transfer set. |
| extend | Train the narrower U-Net under four targets. Compare squared loss with scaled noncentral chi loss in all four networks. Score the fixed covariance sensitivity test and evaluate the two acquired training losses in both directions at 64 mT. |
| archive | Build two local score archives for the analysis code. The archives omit weights and image volumes. |
| analyse | Write derived CSV and compressed CSV tables to **findings/** in the work directory. Only NumPy and the Python standard library are needed for this step given the two archives. |

**study.py** assembles the Python sources in **src/** into one standalone program per stage. Each program runs in a new process, so the generator state, initialization and model order are explicit. Its source and log remain in the working directory. The initialization and sampling labels are crossed for the controlled targets. All fits use the final epoch. Independent GPU runs can differ even with matching seeds.

### Reading the output

- **summary.csv** compares architectures separately by target. **training_choice.csv** holds architecture fixed. **joint.csv** allows both to vary. The candidate losses are averaged over fits before taking a minimum.
- **motion.csv** counts two displacements of each digital brain. **observed.csv** describes preferences on real acquisitions, where a clean amplitude is unavailable.
- **roi_mse.csv** records absolute tissue errors and a separate removal of the lowest signal quartile on constructed templates. **coil_matrices.csv** contains covariance and correlation estimates.
- **components10.csv** separates the squared mean residual, dispersion and frequency of predictions at the clipping limits. **target10.csv** compares the acquired training losses within each architecture. **choices10.csv** includes the width substitution. **real10.csv** describes acquired-image preferences on each of two paths at 0.3 T and two device directions at 64 mT. In the test column, **colored** denotes digital noise transformed by the training-set covariance.
- S and C use ordinary and conditionally centered simulated targets. R and P use clipped repeat and power targets. E and L use the same two unclipped target observations and the positive part of the prediction. E uses their mean for squared error. L evaluates a four-coil likelihood on each observation before averaging. The noise model is an approximation for acquired data.

The code covers the main experiment, its fixed-label repeat and the additional controls. Earlier pilot studies are outside this pipeline.

## Public input sources and methods

- [M4Raw Brain v1.6.0](https://huggingface.co/datasets/mylyu/M4Raw_brain/tree/v1.6.0) provides the repeat scans. The code reconstructs and normalizes these data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Lyu and colleagues](https://doi.org/10.1038/s41597-023-02181-4).
- [BrainWeb](https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html) supplies the digital label volumes. The source lists the public atlas aliases, slab centers and integrity checks for these files.
- [OpenNeuro ds006557 v1.0.2](https://doi.org/10.18112/openneuro.ds006557.v1.0.2) supplies the 64 mT transfer data under CC0.
- The networks implement [U-Net](https://doi.org/10.1007/978-3-319-24574-4_28), [NAFNet blocks](https://doi.org/10.1007/978-3-031-20071-7_2) and [MDTA blocks](https://doi.org/10.1109/CVPR52688.2022.00564). The magnitude scores follow [Wang, An and Haldar](https://doi.org/10.1002/mrm.30100). See also [likelihood-based training on magnitude observations](https://doi.org/10.58530/2024/1766).
