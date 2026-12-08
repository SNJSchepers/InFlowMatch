# Using InFlowMatch

## What it generates

A sequence of velocity planes `u(y, z, t)` for the inlet of a plane channel,
periodic in the spanwise direction, with walls at `y0` and `y0 + 2h`. The
mean bulk velocity of every plane equals `U_b` exactly, and the velocity is
exactly zero at the walls.

The time step between planes is fixed in viscous units, `dt = 1.536 nu/u_tau^2`
(the step the autoregressive model was trained on). In seconds it depends on
the condition, e.g. 22 us for air at 20 m/s and h = 8.75 mm. The friction
velocity `u_tau` is not an input: it follows from the analytic mean profile
law at the requested bulk velocity, and is printed with the other derived
quantities before generation starts.

## Inputs

| Option | Meaning |
|---|---|
| `--u-bulk` | bulk velocity [m/s] |
| `--h` | channel **half**-height [m] |
| `--nu` | kinematic viscosity [m^2/s] |
| `--lz` | spanwise width of the inlet [m], default `3h` |
| `--end-time` or `--frames` | duration: cover `t = 0 .. end-time`, or a number of planes |

Only `Re_tau = u_tau h / nu` matters to the models: air and water at the same
`U_b h / nu` give the same planes in wall units.

The span must be periodic in the LES as well. The models were trained on a
span of `3h`; a span of `6h` changes the rms by less than 2%. Spans much
narrower than `3h` cut off the largest motions of the flow.

## Output

`--case <dir>` writes `<dir>/constant/boundaryData/<patch>/`:

* `points`: the face centres of the inlet patch, read from `<dir>/0/C`
  (written by `postProcess -func writeCellCentres -time 0`), or from
  `--centres` (an OpenFOAM `C` field, a `.npy` array or a three-column text file);
* `<t>/U`: the velocity at every face centre, one folder per plane, `t = k dt`.

The planes are generated on the generator's own grid (wall-resolved:
first point at 2 viscous units from the wall, 10 at the centre and in the
spanwise direction) and interpolated bilinearly onto your face centres. Your
mesh does not need to match that grid. A coarser mesh receives a smoothed
inflow, which is what it can represent.

By default the channel is centred on your face centres (lower wall
`y0 = centre - h`) and the inlet starts half a face before the first face
centre in z. Use `--y0` and `--z0` if your mesh differs. The command
stops if the face centres lie outside the channel or are wider than `--lz`.

Each plane takes about 24 bytes per face: for a 242 x 180 inlet that is
1 MB per plane, so long runs need tens of GB of disk.

`--npy <dir>` writes the planes on the generator grid instead (or as well):
`U.npy` (frames, ny, nz, 3) in m/s, `grid.npz` (y, z, lz, t) and `info.txt`.

## Cost

Each plane takes 80 network evaluations of the autoregressive model (40
midpoint steps). At
Re_tau = 584 (243 x 181 points), one plane takes 1.8 s on an NVIDIA A100 and
4.0 s on an RTX 4060 Ti. The cost grows as Re_tau^2 per plane: 0.8 s at
Re_tau = 317 and 9.5 s at Re_tau = 840 on the RTX 4060 Ti. A CPU works, but is
much slower. The first 500 planes are a spin-up and are not written; another
128 independent planes from the plane model set the target stresses (see below).

## What happens to each plane

Three corrections are applied to every written plane. The chain itself
continues from the uncorrected plane, so its dynamics are the trained ones.

* **Mass flux**: the bulk velocity is restored to `U_b` by adding a multiple
  of the mean profile (zero at the walls, uniform in z).
* **Stress anchoring** (`--anchor N`, default 128, `0` = off): independent
  draws of the plane model reproduce the LES stresses, but the chain settles
  at a lower Reynolds shear stress in the outer layer. Every plane is mapped
  onto the stresses of `N` plane-model draws at the same condition.
* **Mean anchoring** (`--no-mean-anchor` to switch off): every plane is
  shifted by the difference between the analytic mean profile and the running
  mean of the chain.

## Range of validity

The released models were trained on wall-resolved LES of channel flow at five
conditions between Re_tau = 317 and 836, at three channel heights.

* **Within Re_tau = 317 to 840**: the generated statistics match the LES to
  within a few percent, including at conditions that were not trained on.
* **Above the range**: the near-wall peaks of the rms and shear stress stay
  within 4% and 7% of their accuracy at the training conditions up to
  Re_tau = 2000. The outer layer degrades: at Re_tau = 980 the outer shear
  stress is 10% low, at Re_tau = 2000 about half the DNS value. Expect a longer
  development length downstream of the inlet.
* **Below the range**: not tested.

The models are trained on LES, not DNS, and inherit the small differences
between the two (e.g. a near-wall rms peak a few percent below the DNS).

## Options for experts

| Option | Default | Meaning |
|---|---|---|
| `--n-steps` | 40 | midpoint ODE steps per plane |
| `--spinup` | 500 | planes generated before the first written one |
| `--envelope` | `hybrid` | rms law given to the models: `hybrid` is the trained law up to Re_tau = 840 and follows the DNS trend above it; `law` extrapolates the trained power laws (v' +45%, w' +27% at Re_tau = 2000) |
| `--plane`, `--ar` | released | other model weights |
| `--seed` | 0 | random seed; the same seed and device give the same planes |
| `--device` | `cuda` if available | `cuda` or `cpu` |
