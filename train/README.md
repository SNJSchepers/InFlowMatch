# Training

Everything needed to train the two models, on our LES data or on your own.

| Script | Purpose |
|---|---|
| `convert.py` | sampled LES planes (OpenFOAM `boundaryData`) -> training cache |
| `fit_mean_law.py` | fit the analytic mean-profile law to one LES |
| `fit_rms_law.py` | fit the analytic rms envelope to one LES |
| `train_plane.py` | train the plane model |
| `train_ar.py` | train the autoregressive model |
| `train_P4.sh` | the released models: both, on all five conditions |

Install with the training extras: `pip install ".[train]"`.

## Data

The training data are wall-resolved LES of channel flow at five conditions
(Zenodo, DOI *to follow*):

| Cache | U_b [m/s] | h [mm] | Re_tau | Sparse planes | Bursts (frames) |
|---|---|---|---|---|---|
| `U10` | 10.000 | 8.75 | 317 | 2000, every 1140 us | 80 x 62, every 76 us |
| `H0.67` | 20.000 | 5.83 | 409 | 2000, every 300 us | 80 x 62, every 20 us |
| `U20` | 19.998 | 8.75 | 584 | 2302, every 330 us | 80 x 62, every 22 us |
| `U30` | 29.998 | 8.75 | 836 | 2116, every 165 us | 52 x 63, every 11 us |
| `H1.5` | 19.999 | 13.125 | 834 | 1977, every 375 us | 50 x 63, every 25 us |

All in air, nu = 1.569e-5 m^2/s, span L_z = 3h. Each condition has two
streams of planes on the inlet plane of a precursor channel:

* the **sparse stream**, planes about one decorrelation time apart, for the
  plane model;
* the **bursts**, short sequences at 1.54 viscous time units (the generator's
  step), for the autoregressive model.

One Zenodo record holds both forms, one archive per condition:

* `<name>_cache.tar` (17 GB in all): the converted caches, ready to train.
  Extract them into `data/` at the repository root (`data/U20`, ...); the
  metadata carries U_b and nu, so the training scripts need nothing else.
* `<name>_raw.tar` (about 19 GB): the sampled planes in OpenFOAM
  `boundaryData` layout, `<name>/inletSparse/inlet` and `<name>/burstNNN/inlet`,
  with the velocity stored as float32 (converting them gives the caches bit
  for bit).  Convert each condition with

```bash
python train/convert.py --sparse <raw>/U20/inletSparse/inlet --bursts <raw>/U20 \
                        --u-bulk 19.998 --nu 1.569e-5 --out data/U20
```

For U30 and H1.5 add `--dt-rtol 0.4`: their sparse stream is stitched from two
restarted runs, with one interval at the restart off the sampling grid (by 9%
and 33%).

## Training the released models

```bash
train/train_P4.sh
```

trains the plane model (`runs/plane/final.pt`, 45000 steps, 3.3 h) and the
autoregressive model (`runs/ar/best.pt`, 30000 steps, 5.7 h) on an NVIDIA RTX
4060 Ti. Use them with

```bash
inflowmatch generate ... --plane runs/plane/final.pt --ar runs/ar/best.pt
```

Notes:

* **Monitoring.** Every few thousand steps both scripts generate planes at
  every condition and compare them with held-out data. The plane model uses the
  final weights: the error in the peak of u_rms+ levels off early, while the
  outer layer keeps improving. The autoregressive model keeps the step with the
  smallest error in the peak and in the large-scale correlation between
  consecutive planes (`best.pt`); its outer statistics no longer change over
  the last quarter of training.
* **Splits.** Training and validation planes are contiguous in time, with a
  gap of one eddy turnover between them, never random: neighbouring planes are
  strongly correlated, and a random split would make the validation data a
  copy of the training data.
* **Memory.** The autoregressive model scales the batch per condition to the
  number of grid points of the 20 m/s grid; this keeps every step within 4 GB.
* **Resuming.** `train_ar.py --resume` continues from `runs/ar/state.pt`.

## Training on your own data

1. Run the precursor LES of `cases/precursor` at each condition
   (`configure.py`, then `./Allrun.pre`, `./Allrun init` and `./Allrun campaign`). It builds the
   mesh at the generator's resolution in wall units (first point at 2, centre
   and spanwise spacing at 10 viscous units) and writes the two streams.
2. Convert each condition with `convert.py`.
3. Optionally refit the laws with `fit_mean_law.py` and `fit_rms_law.py`,
   enter the constants in `inflowmatch/correlations.py`, and check with the
   tests. The released constants are effective values for low-Re channel LES;
   refitting matters for another flow family.
4. Train with `train_plane.py` and `train_ar.py` on your caches.

The first cache given to a training script is the reference of the
checkpoint (its grid and time step in viscous units are recorded); conditions
are otherwise treated alike.
