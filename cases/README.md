# OpenFOAM cases

Two templates, set up for any condition from the bulk velocity, the viscosity
and the half-height, on the mesh recipe of the training LES (first cell 2,
centre and spanwise cells 10 viscous units; `channel.py`).  Run with
OpenFOAM v2506 (openfoam.com).  Wall-resolved LES, WALE, second-order
central schemes, `pimpleFoam`.  `configure.py` needs only Python 3; the
inlet tools need numpy and the `inflowmatch` package.

| Folder | What it is |
|---|---|
| `precursor/` | periodic channel at constant mass flow: the training data of InFlowMatch, or inlet planes for a precursor-driven inlet |
| `developing_channel/` | channel with an inlet and an advective (convective) outlet, one of four inlets: `inflowmatch`, `precursor`, `fsm` (digital filter), `dfsem` (synthetic eddies) |

Copy a template folder together with `channel.py` (`cp -r cases/channel.py cases/precursor <run dir>/`) and run it there.  Every case has a `slurm.example` job script.  The scripts launch MPI with
`mpirun -np <ranks>`; set `LAUNCH=srun` under Slurm.  `configure.py --help`
lists all options.

The serial steps (`Allrun.pre`, `Allrun.decompose`) are separate from the
parallel runs on purpose: on a large mesh `decomposePar` takes hours, and inside
a parallel job it would hold every rank idle.  Run them as a small serial job
(see `slurm.example`).  They end by writing `.decomposed`, and the parallel
scripts refuse to start without it, so an interrupted decomposition is never
mistaken for a complete one.

## Precursor: training data

```bash
cd precursor
python3 configure.py --u-bulk 20 --nu 1.569e-5 --h 0.00875 --np 192
./Allrun.pre         # serial: mesh, perturbed laminar start, decomposition
./Allrun init        # 100 flow-throughs to developed turbulence
./Allrun campaign    # sparse stream + bursts in postProcessing/
python ../../train/convert.py --sparse postProcessing/inletSparse/inlet \
    --bursts postProcessing --u-bulk 20 --nu 1.569e-5 --out ../../data/U20
```

The box is 6h x 2h x 3h.  The campaign writes one plane per decorrelation
time (23 viscous time units) for at least 2000 planes and 90 eddy turnovers,
plus 80 bursts of 64 planes at 1.54 viscous time units.  At the defaults this
reproduces the data of the released models: at U_b = 20 m/s, 15.9M cells,
~5 days on 192 cores for both stages.

## Developing channel

```bash
cd developing_channel
python3 configure.py --u-bulk 20 --nu 1.569e-5 --h 0.00875 --inlet inflowmatch --np 960
./Allrun.pre         # mesh, inlet face centres (0/C)
# inlet data, as configure.py prints it, for example:
inflowmatch generate --u-bulk 20 --h 0.00875 --nu 1.569e-05 --lz 0.02625 --end-time 0.1785 --case .
./Allrun.decompose   # serial: checks the inlet data, initial field, decomposition
./Allrun             # the parallel run
./Allpost            # time-averaged profiles every h/2, wall shear stress
```

The inlet data per `--inlet`:

* `inflowmatch`: `inflowmatch generate ... --case .` (no other data needed);
* `precursor`: run `../precursor` with `--inflow-time <endTime>` through
  `./Allrun.pre`, `./Allrun init` and `./Allrun inflow`, then
  `python3 precursor_inflow.py --planes <precursor>/postProcessing/inflowPlanes/inlet`;
* `fsm`, `dfsem`: `python3 synthetic_inputs.py --cache <cache>`, the mean,
  Reynolds stresses and integral scales of a periodic LES at the same
  condition (the synthetic methods' best case).

The mapped inlets (`inflowmatch`, `precursor`) give the planes exactly on the
inlet face centres with `mapMethod nearest`.  Do not switch to
`planarInterpolation`: on this stretched grid it misplaces values.

Defaults are the comparison of the paper: 30h long (79M cells at U_b = 20 m/s),
statistics from 3 flow-throughs on, 13.6 in all; instantaneous planes at
x/h = 0 ... 25 in `postProcessing/stations/` (same format as the precursor, so
`train/convert.py` and `inflowmatch.evaluation` read them).
