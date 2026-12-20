# Industrial problems for learned iterative solvers

An extension of Frontier's learned-solver SDK (`frontier.solvers`) and of the Neural
Deformation Optimizer (`frontier-nedo`). It adds the `frontier.problems` collection
`industrial`: composite draping, elastomer seals, brittle fracture in drop tests, structural
relaxation in a topology-optimisation loop, magnetic actuation, membranes under wind, and a
framed sail panel coupled to a trained pressure surrogate (hybrid fluid-structure
interaction). Apache-2.0.

## Install

Into the Python environment of a Frontier runtime:

```bash
pip install git+https://github.com/DimensionLab/frontier-nedo-industrial
```

It needs `frontier-nedo` and the Frontier SDK. The FSI data generator and the packaged
surrogate use `frontier-data` and `frontier-deploy`, which every Frontier runtime has.

## Scenarios

| Area | Scenarios (`industrial/<name>`) | Physics |
|---|---|---|
| Composite draping | `drape_hemisphere`, `drape_double_dome`, `drape_battery_cover` | Woven fabric (fibre tension, trellis shear with locking), hinge bending, blank holder, tool contact with friction |
| Elastomer seals | `seal_oring`, `seal_lip`, `seal_door` | Mooney-Rivlin solid, plane-strain hold, plate and groove contact, self contact; force, contact pressure, leak path |
| Brittle fracture | `drop_glass`, `drop_ceramic`, `drop_glass_foam` | Stable Neo-Hookean solid, principal-stress element erosion, floor and foam contact |
| Structures | `simp_cantilever` | SIMP densities on a voxel solid; design loop in `simp.py` with moving loads and supports |
| Magnetics | `mae_beam`, `magnetic_rod`, `relay_arm`, `busbar_pair` | Hard-magnetic solids and rods, Lorentz and Ampère forces, gap reluctance |
| Membranes | `membrane_wind` | Prestressed membrane under flat-plate wind pressure |
| Hybrid FSI | `sail_panel` | Prestressed membrane under a panel-method or surrogate pressure, coupled per load step |
| Hybrid FSI | `solar_tracker` | Tracker table on a torsionally flexible tube at a stow angle, panel-method or stalled-plate wind |
| Hybrid FSI | `soft_gripper` | Fibre-reinforced silicone finger inflated by gas, curling onto an object |

Material data and sources are in each scenario module's docstring. All units are SI.

## Use

As a Frontier job (`task: learned_solver`), with one of the packaged configs in
`src/frontier_nedo_industrial/configs/` (`composites`, `seals`, `fracture`, `structures`,
`magnetics`, `membrane`, `mixed`, `sail`):

```bash
frontier run train --config <path to configs/seals.yaml>
```

Evaluate a trained solver on a config's cases, with the classical baseline at the same
iteration budget and, optionally, verification against the converged float64 solution:

```bash
python -m frontier_nedo_industrial.evaluate --checkpoint runs/seals/best.pt --config seals \
  --out runs/seals/eval --reference --reference-steps 12
```

Stiff static scenarios (structures, magnetics, membranes, the sail) set
`meta["reference"] = "newton"`: the float64 reference is then a Newton solve, because L-BFGS
does not converge on them.

## Hybrid fluid-structure interaction

A field surrogate predicts the pressure on the deforming structure, and the learned solver
finds the structural equilibrium under that pressure. They alternate in each load step
(partitioned coupling, `coupling.py`):

1. The pressure is evaluated on a load shape `s` and frozen, so the structural step has a
   potential (`frontier_nedo.pressure.SurfacePressureLoad`).
2. The structure is solved (learned solver, float64 reference, or baseline).
3. `s <- s + omega (x - s)` with Aitken's dynamic `omega`, until the largest vertex change
   `|x - s|` (the interface residual) is below 0.1 mm. One-way coupling stops after step 2
   with `s` = the undeformed shape.

The pressure model of `sail_panel` is chosen by parameter:

- `pressure: panel`: a vortex-lattice panel method (`fsi/panel.py`) on the current shape.
  It is steady, inviscid, attached potential flow: no separation, no stall, no thickness.
  It is valid below about 10 to 15 degrees of incidence. Its lift slope is 2 to 6 % below
  Helmbold's formula for aspect ratios 1 to 6 (tested).
- `pressure: flat_plate`: the shape-independent flat-plate model.
- `_pressure_model: <object>`: any model, for example the trained surrogate below.

`solar_tracker` uses the panel method up to 12 degrees of stow and, above that, a strip
model of a stalled flat plate (`pressure: separated`). Its normal force follows Lindenburg's
flat-plate relation; its centre of pressure moves from a quarter chord to mid-chord as
`0.5 - 0.25 cos(alpha)`, an assumed interpolation that is not fitted to data.

`soft_gripper` couples the chamber gas, not an outer flow. With a metered gas charge
(`supply: mass`) the pressure falls as the chamber grows; with a regulated supply
(`supply: pressure`) it holds, and only the follower direction couples. `coupling:
monolithic` puts the gas into the energy instead, so one Newton solve gives the strongly
coupled answer, which the converged partitioned run must reproduce.

All three cases run through the same study:

```bash
python -m frontier_nedo_industrial.fsi.study --checkpoint runs/sail/best.pt --out runs/fsi \
  --cases tracker-stow-5deg,tracker-stow-30deg,gripper-mass
```

### The surrogate

```bash
# 1. Training data: 1000 bulged panels with panel-method pressure, Frontier dataset format
python -m frontier_nedo_industrial.fsi.dataset --out datasets/sail-panel-vlm --samples 1000
# 2. Train Transolver-lite (Frontier's surface model) on the pressure-jump coefficient
python -m frontier_train train --config <path to configs/sail_surrogate.yaml> \
  --data datasets/sail-panel-vlm --allow-ungated
# 3. Package it: the face normals become an input of the ONNX graph (package format 1.1)
python -m frontier_deploy package --checkpoint runs/sail-surrogate/best.pt \
  --dataset datasets/sail-panel-vlm --name sail-surrogate --out sail-surrogate-pkg
# 4. Run the study with the package
python -m frontier_nedo_industrial.fsi.study --surrogate sail-surrogate-pkg \
  --checkpoint runs/sail/best.pt --out runs/fsi-study
```

The surrogate learns from panel-method data, so it can only be as right as the panel method.
Its inputs are face centroids, face normals and the incidence; its output is the
pressure-jump coefficient `dcp` per face, and `dp = 1/2 rho U^2 dcp`.

`SurrogatePressure.from_package` reads the package through `frontier_deploy.runtime` on ONNX
Runtime, so the structural side never imports the training code. It feeds the face normals
(and the face areas, for a model trained with `point_features: [normals, area]`) and takes
the conditions and their valid ranges from the package's envelope. To run the surrogate some
other way, `--surrogate-loader MODULE:FUNCTION` names a function in your own code that loads
`--surrogate PATH` and returns `predict(centroids, normals, conditions, areas)`.

Package against checkpoint, measured on a CPU laptop with a small surrogate (300 panels,
60 epochs, validation rel-L2 0.129): the package's build parity is 3.9e-5 relative L2. On
the study panel (288 faces), rest and bulged, at 4, 8 and 12 degrees, the packaged `dcp`
differs from the checkpoint's by at most 8.3e-7 (relative L2 3.4e-7). The study's sail case
gives the same deflection, lift and load through the package as through a checkpoint loader
(largest relative difference 1.3e-7, two-way and one-way).

The solar tracker and the soft gripper surrogates are packaged the same way (`--case tracker`
or `--case gripper` for the data, `configs/tracker_surrogate.yaml` or
`configs/gripper_surrogate.yaml` to train). The tracker's package reads face normals; the
gripper's reads face normals and face areas (two feature inputs after `points` and `cond`) and
predicts `p_kPa`. The hybrid study runs any of the three from its package:

```bash
python -m frontier_nedo_industrial.fsi.hybrid --out runs/hybrid \
  --surrogate tracker=tracker-surrogate-pkg --surrogate gripper=gripper-surrogate-pkg \
  --calibration-samples 1000
```

`--calibration-samples` is the sample count of the surrogate's dataset (seed 0): its last
tenth is the held-out set that calibrates the uncertainty bound.

Package against checkpoint for these two, measured on the same CPU laptop with small
surrogates, through `--surrogate FAMILY=PACKAGE` and through `--surrogate FAMILY=best.pt
--surrogate-loader` with the same checkpoint:

| Surrogate | Training (CPU) | Val rel-L2 | Build parity (rel L2) | Per call, 20 deformed shapes (max / rel L2) | Hybrid study, package against loader |
|---|---|---|---|---|---|
| tracker | 60 tables, 30 epochs, dim 48, depth 2 | 0.068 | 8.1e-7 | 6.0e-7 / 4.5e-7 | 5 and 30 deg stow, surrogate+reference, low and high: twist, load and hinge moment within 5.2e-7; same fluid calls; delta and fluid residual within 4.5e-6 |
| gripper | 200 fingers, 80 epochs, dim 64, depth 3 | 0.23 | 4.4e-7 | 2.0e-6 / 6.6e-7 | surrogate+reference, low and high: bend within 3.3e-4, chamber pressure within 2.6e-4, grip force within 1.4e-2 (see below); delta and fluid residual within 1.1e-5 |

The "per call" column is the largest difference of the packaged field from the checkpoint's
over the field's largest magnitude, on bent, twisted and inflated shapes from the data
generator (seed 7). On the tracker only the side reaction, which is near zero (about
0.03 N), differs by more (relative 1e-5).

Per call, the gripper package agrees with its checkpoint as closely as the tracker's. In the
coupled study the difference grows: the chamber coupling stops when its interface residual
falls below 10 um, and a 1e-6 change in pressure can move that stop by one coupling
iteration. That happened twice: 223 against 224 surrogate calls in surrogate+reference (bend
29.87 deg both ways, grip force 0.8645 against 0.8654 N), and 244 against 234 in the high
bound. The grip force is a stiff contact penalty, so it is the most sensitive output. Where
both ran the same iterations (the low bound) everything agrees within 1.2e-6. The differences
are below what the coupling tolerance resolves, and well below the surrogate's own error
(bend -2.6 % from the truth, 30.66 deg).

## Results

Hardware: Apple M-series laptop, CPU and MPS, shared with other work. The learned solvers
are the checkpoints trained on RunPod for the earlier `learned_solver` branches (30 000
steps each), loaded unchanged into `NeDO`.

### Composites, seals, fracture (#137 checkpoints, 20 solver iterations per step)

Residual ratio = gradient norm after the solver over the norm before, per step, median.
The baseline is the SDK's 20-iteration L-BFGS from the same start.

| Case | Learned | Baseline | Note |
|---|---|---|---|
| Hemisphere draping, 0 deg | 0.020 | 0.200 | |
| Hemisphere draping, 45 deg | 0.025 | 0.204 | |
| Double dome | 0.013 | 0.196 | |
| Battery cover | 0.043 | 0.191 | in-plane collapse at corners |
| O-ring, 25 % squeeze | 0.036 | 0.377 | force 4.84 N/mm |
| O-ring, 12 % squeeze | 0.059 | 0.555 | |
| Lip seal | 0.045 | 0.342 | |
| Door seal | 0.081 | 0.270 | outputs invalid above about 16 % compression |
| Glass, corner drop | 0.396 | 0.627 | not converged |
| Glass, flat drop | 0.426 | 0.751 | not converged |
| Ceramic tile | 0.429 | 0.484 | not converged |
| Glass on foam | 0.441 | 0.791 | not credible |

### Structures, magnetics, wind membrane (#139 checkpoint, Newton reference, 4 steps)

| Case | Learned | Baseline | Error vs reference, p50 |
|---|---|---|---|
| SIMP bracket | 1.64 | 1.00 | 8.2 mm (void voxels dominate) |
| MAE beam | 1.02 | 1.43 | 0.68 mm |
| Magnetic rod | 1.15 | 1.08 | 9.3 mm |
| Relay armature | 1.04 | 1.00 | 0.11 mm |
| Busbar | 1.19 | 1.00 | 1.03 mm |
| Wind membrane, 20 m/s | 0.93 | 1.00 | 1.27 mm (deflection 30.2 mm, load 1842 N) |

A ratio near or above 1 means the learned solver does not reduce the residual: these
stiff parts are not learned. This confirms what #139 found.

### Panel method

Lift slope per radian of a flat rectangular panel against Helmbold's formula:

| Aspect ratio | Panel method | Helmbold |
|---|---|---|
| 1 | 1.50 to 1.54 | 1.48 |
| 2 | 2.54 to 2.60 | 2.60 |
| 4 | 3.69 to 3.76 | 3.88 |
| 6 | 4.30 to 4.37 | 4.53 |

### Pressure surrogate

Transolver-lite, 301 682 parameters, 40 epochs on MPS (46 min), 1000 panel-method samples
(800/100/100). On the 100 test samples the relative L2 error of `dcp` is 0.079 per sample
(0.074 pooled), largest pointwise error 0.115. The drag-coefficient head is not used.

### Hybrid FSI: sail panel

2 m x 2 m panel, Et = 2e5 N/m, 20 m/s, 8 deg incidence, 6 load steps. Truth is the
Newton reference coupled two-way with the panel method (interface residual below 0.1 mm,
2.5 coupling iterations per step). Learned structure = the #139 checkpoint, 20 iterations.

| Structure | Load | Coupling | Deflection | CL | Load | Shape error | Coupling its | Wall |
|---|---|---|---|---|---|---|---|---|
| Reference | panel | two-way | 25.84 mm | 0.2404 | 237.2 N | (truth) | 2.50 | 191 s |
| Reference | panel | one-way | 20.90 mm | 0.2157 | 213.5 N | 6.0 mm | 1 | 82 s |
| Learned | panel | two-way | 25.87 mm | 0.2405 | 237.3 N | 0.05 mm | 3.83 | 18.5 s |
| Learned | panel | one-way | 21.00 mm | 0.2157 | 213.5 N | 5.8 mm | 1 | 8.2 s |
| Reference | surrogate | two-way | 25.78 mm | 0.2357 | 232.6 N | 0.82 mm | 2.50 | 112 s |
| Reference | surrogate | one-way | 20.98 mm | 0.2173 | 215.1 N | 5.8 mm | 1 | 69 s |
| Learned | surrogate | two-way | 25.81 mm | 0.2358 | 232.6 N | 0.79 mm | 3.33 | 12.3 s |
| Learned | surrogate | one-way | 21.10 mm | 0.2173 | 215.1 N | 5.7 mm | 1 | 4.7 s |

- One-way coupling (pressure from the flat panel only) is 19 % low on deflection and 10 %
  low on lift; the interface residual it leaves is 21 mm. Two-way coupling closes it to
  below 0.01 mm.
- Learned structure + surrogate load, two-way: deflection within 0.1 %, lift and load 1.9 %
  low (the surrogate's error).
- The learned solver's own residual ratio is 0.56 to 0.93 (median per step): it lands close
  to the reference shape because each load step starts near equilibrium, not because it
  converges the residual. A step it cannot handle would show here first.
- Wall times are from a shared, heavily loaded machine; compare them with each other only.
- One case only. The surrogate errors are measured against the panel method, which is
  itself an attached-flow model.

### Hybrid FSI: solar tracker at stow

Table 2 m (chord) x 4 m, glass-glass plate (D = 1.6 kN m, E t = 450 MN/m), tube and drive
k_theta = 30 kN m/rad, wind 25 m/s horizontal, 3 load steps. Truth = Newton reference coupled
two-way (interface residual below 0.1 mm, 3 coupling iterations per step). Panel method at
5 and 10 degrees, stalled-plate strips at 30 and 60 degrees.

| Stow | Coupling | Twist | Hinge moment | Load | Shape error | Wall |
|---|---|---|---|---|---|---|
| 5 deg | two-way (truth) | 0.799 deg | 418 N m | 785 N | (truth) | 160 s |
| 5 deg | one-way | 0.677 deg | 354 N m | 690 N | 2.4 mm | 53 s |
| 10 deg | two-way (truth) | 1.558 deg | 816 N m | 1537 N | (truth) | 234 s |
| 10 deg | one-way | 1.333 deg | 698 N m | 1361 N | 4.5 mm | 83 s |
| 30 deg | two-way (truth) | 1.917 deg | 1004 N m | 2390 N | (truth) | 168 s |
| 30 deg | one-way | 1.878 deg | 984 N m | 2297 N | 0.9 mm | 95 s |
| 60 deg | two-way (truth) | 1.500 deg | 785 N m | 3326 N | (truth) | 200 s |
| 60 deg | one-way | 1.557 deg | 815 N m | 3297 N | 1.0 mm | 61 s |

- At low stow the centre of pressure is ahead of the tube, so the twist raises the incidence
  and the load: one-way coupling is 14 to 15 % low on twist and moment and 11 to 12 % low on load. The
  coupled twist matches the rigid-table divergence formula `theta = M0 / (k - dM/dtheta)`
  within 3 % (tested).
- At 30 degrees the difference is 2 %. At 60 degrees the strip model's centre of pressure
  moves aft as the tilt rises, so two-way coupling lowers the twist by 4 %: one-way is
  conservative there, but only as far as the assumed centre-of-pressure law holds.
- **The learned solver does not move this structure.** The #139 checkpoint leaves the twist
  at 0.002 to 0.009 degrees (residual ratio 0.9 to 3.9, shape error 16 to 38 mm), and at
  60 degrees two-way it drifts off (219 mm, 30 coupling iterations without converging).
  The glass plate is as stiff as the parts #139 did not learn. Use the Newton reference.

### Hybrid FSI: soft gripper

Finger R = 10 mm, L = 100 mm, wall E t = 1.2 kN/m, 50 kPa gauge charge, dead volume 2 x the
chamber, object radius 15 mm, 4 load steps. Truth = Newton on the monolithic gas energy.

| Supply | Coupling | Pressure | Bend | Tip | Grip force | Shape error | Coupling its | Wall |
|---|---|---|---|---|---|---|---|---|
| metered charge | monolithic (truth) | 44.7 kPa | 30.7 deg | 22.2 mm | 1.00 N | (truth) | — | 358 s |
| metered charge | partitioned two-way | 44.7 kPa | 30.7 deg | 22.2 mm | 1.00 N | 0.39 mm | 24.8 | 2404 s |
| metered charge | one-way | 50.0 kPa | 4.9 deg | 6.5 mm | 0 | 20.0 mm | 1 | 191 s |
| regulated | monolithic (truth) | 50.0 kPa | 32.9 deg | 23.0 mm | 1.21 N | (truth) | — | 135 s |
| regulated | partitioned two-way | 50.0 kPa | 32.9 deg | 23.0 mm | 1.21 N | 0.42 mm | 32.5 | 2819 s |
| regulated | one-way | 50.0 kPa | 4.9 deg | 6.5 mm | 0 | 21.0 mm | 1 | 192 s |

- One-way coupling keeps the pressure on the undeformed surface, so it misses the follower
  load that curls the finger: 5 degrees instead of 31, and the finger never reaches the
  object. Two-way coupling is not optional here.
- With a metered charge the chamber grows 8 % and the pressure falls 11 % below the charge
  pressure; one-way coupling cannot see this either.
- Partitioned two-way coupling reproduces the monolithic answer (pressure, bend and grip
  force within 0.1 %, largest vertex difference 0.4 mm at a 10 um interface tolerance), but
  converges slowly, about 0.8 per coupling iteration with Aitken relaxation, and costs 7 to
  21 times the monolithic solve. A closed chamber is the known weak case of partitioned
  coupling; when the fluid is a lumped gas, put it in the energy.
- **The learned solver is not usable here.** The #139 checkpoint bends the finger 0.2 to
  1 degree in one solve (residual ratio 0.7 to 0.9) and reaches 22 to 24 degrees after 60
  coupling iterations without converging (shape error 10 mm, no contact). The gripper needs
  its own training run (`configs/gripper.yaml`).

### Hybrid FSI with trained surrogates: all three cases

`python -m frontier_nedo_industrial.fsi.hybrid` runs each case four or five ways and writes one JSON
file per case plus a Markdown table:

- **truth**: Newton reference with the physics load (panel method, stalled-plate strips or
  the lumped gas), coupled two-way; for the gripper, Newton on the monolithic gas energy.
- **surrogate+reference**: the trained field surrogate as the fluid, Newton as the structure.
- **surrogate+learned**: the surrogate with the learned solver alone.
- **surrogate+hybrid**: the surrogate with the learned solver, and Newton for every step
  whose residual ratio is above 1e-2 or not finite (a structural fallback).
- **surrogate+krylov** (with `--preconditioner FAMILY=ic0`): the surrogate with the Newton
  reference whose linear systems are solved by preconditioned conjugate gradients (see the
  frontier-nedo README). The learned preconditioner is a separate package. Write to
  hello@dimensionlab.org for access.

Outside its training range (`hybrid.FAMILIES[...]["valid"]`) the surrogate hands the step
to the physics model (a fluid fallback). The uncertainty bound is the surrogate+hybrid
pairing run again with the load scaled by `1 - delta` and `1 + delta`, where `delta` is the
split-conformal 90 % quantile of the surrogate's area-weighted relative-L2 field error on
100 held-out samples. The fluid residual compares the surrogate's pressure with the physics
model's on the truth's final shape.

| Surrogate | Data | Val rel-L2 | Held-out median / mean | delta (90 %) |
|---|---|---|---|---|
| sail (`sail_surrogate.yaml`) | 1000 bulged panels, panel method | 0.076 | 0.061 / 0.079 | 0.148 |
| tracker (`tracker_surrogate.yaml`) | 1000 twisted tables, stow 0 to 70 deg | 0.036 | 0.012 / 0.043 | 0.154 |
| gripper (`gripper_surrogate.yaml`) | 1000 inflated fingers, lumped gas | 0.056 | 0.028 / 0.116 | 0.159 |

All three are Transolver-lite (`frontier_train`, surface task), trained on a laptop GPU (MPS).
The learned solvers for the tracker and the gripper are new runs of `configs/tracker.yaml`
and `configs/gripper.yaml`, 20,000 steps each on one cloud GPU (47 and 73 minutes, staging included); the
sail uses the #139 checkpoint.

| Case | Output | Truth | Surrogate + Newton | vs truth | 90 % bound | Covers | Coupling its/step | Structural fallbacks | Fluid fallbacks | Fluid residual (field, resultant) |
|---|---|---|---|---|---|---|---|---|---|---|
| sail 8 deg | deflection | 25.84 mm | 25.78 mm | -0.2 % | 22.13 to 29.28 mm | yes | 2.5 | 15/15 | 0/21 | 0.054, 0.015 |
| sail 16 deg | deflection | 38.33 mm | 38.33 mm | 0.0 % | 34.09 to 42.21 mm | yes | 2.5 | 15/15 | 21/21 | 0, 0 |
| tracker 5 deg | twist | 0.799 deg | 0.905 deg | +13.3 % | 0.755 to 1.061 deg | yes | 3.0 | 9/9 | 0/12 | 0.251, 0.185 |
| tracker 10 deg | twist | 1.558 deg | 1.991 deg | +27.8 % | 1.634 to 2.377 deg | **no** | 3.3 | 10/10 | 0/13 | 0.272, 0.112 |
| tracker 30 deg | twist | 1.917 deg | 1.924 deg | +0.3 % | 1.624 to 2.225 deg | yes | 3.0 | 9/9 | 0/12 | 0.010, 0.010 |
| tracker 60 deg | twist | 1.500 deg | 1.523 deg | +1.5 % | 1.292 to 1.753 deg | yes | 3.0 | 9/9 | 0/12 | 0.009, 0.005 |
| gripper | bend | 30.66 deg | 30.44 deg | -0.7 % | 27.24 to 33.64 deg | yes | 32.5 | 130/130 | 0/134 | 0.024, 0.000 |

Coupling iterations, fallbacks and bounds are those of the surrogate+hybrid run; because
every structural step fell back, it equals surrogate+reference. The gripper's grip force
(1.00 N truth, 0.96 N, bound 0.70 to 1.25 N) and pressure (44.69 kPa truth, 44.75 kPa,
bound 44.17 to 45.34 kPa) are covered too.

- **Every structural step falls back.** The learned residual ratio is 1.8 (sail), 3.5 to
  5.9 (tracker) and 62 (gripper) against the 1e-2 threshold. Alone, the learned solver is
  right on the sail (deflection within 0.1 %), 45 to 69 % low on the tracker twist, and
  diverges on the gripper (bend -80 deg after 60 coupling iterations). The new tracker and
  gripper checkpoints beat their own baselines on step error (13.0 against 14.2 mm, 4.3
  against 5.1 mm) but not to convergence (evaluation residual ratio 1.4 to 2.3). The
  hybrid run is therefore as accurate as Newton and no faster.
- **The surrogates are where the speed would come from, and they hold up** where the data
  is dense: within 0.7 % at the sail, at 30 and 60 degrees stow and on the gripper, with
  bounds that cover the truth.
- **The tracker surrogate is weak at low stow.** Below 12 degrees the data comes from the
  vortex lattice (attached flow), about a sixth of the samples, and the error there is
  near the tail of the held-out distribution (field 0.25 to 0.27 against a median of 0.012).
  At 10 degrees the twist is 28 % high and the 90 % bound misses the truth. More low-stow
  samples or a separate model per regime is the fix; until then, trust the tracker surrogate
  from 12 degrees up.
- **The sail at 16 degrees** is outside the surrogate's 2 to 14 degree data, so every fluid
  evaluation falls back to the panel method and the answer equals the truth by construction.
- **Fluid references.** The panel method agrees with Helmbold's lifting-surface slope within
  6 % for aspect ratio 1 (sail) and 2 % for aspect ratio 2 (tracker at 5 and 10 degrees),
  but is 10 to 17 % below Torres and Mueller's low-aspect-ratio measurements (no vortex lift).
  At 89 degrees the strip model's normal force is 1 % from ESDU 70015's flat-plate drag; at
  30 and 60 degrees there is no independent check, and its centre of pressure sits ahead of
  the mid-chord measured by Ortiz, Rival and Wood (2015), so its hinge moment is on the high
  side. `python -m frontier_nedo_industrial.fsi.fluid_check` prints these comparisons. No
  CFD (OpenFOAM) reference was run for these cases.

## Limits

- **Stiff parts are not learned.** On the SIMP bracket, the magnetic actuator, the relay
  and the busbars the learned solver hardly moves the structure (residual ratio about 1 or
  above). Use the Newton reference or a fallback for these.
- **Door seal.** The hollow bulb snaps through; the learned rollout loses plate contact and
  the outputs above about 16 % compression are not valid.
- **Battery cover.** The fabric collapses in its plane at the corners; strains and shear
  there are not physical. The wrinkle indicator is the useful output.
- **Glass on foam.** The coarse foam stops the tile instead of cushioning it; not credible.
- **Fracture.** A residual ratio of 0.4 after 20 iterations is not converged; errors are
  small only because the time steps are small. Strength is design-level, crack paths follow
  the mesh, failed elements keep their mass, so fragment counts are indicative.
- **Seal stiffness.** Linear tetrahedra lock in volume: the O-ring force is 31 to 59 %
  above Lindley's measured relation for bulk/shear ratios 20 to 100.
- **Panel method.** Attached potential flow only, valid below stall. The sail panel is
  framed on all four edges; a real sail has a free leech, which this model does not have.
- **Surrogates.** Each is only as right as the physics model it learned from. Sail:
  panel-method data for incidences 2 to 14 degrees, chord 1 to 3 m, span/chord 0.5 to 2
  and bulges up to about 7 % of the chord. Tracker: stow 0 to 70 degrees, chord 2 to 4.5 m,
  weak below 12 degrees. Gripper: charge 0.2 to 1 of the supply, 20 to 80 kPa, dead volume
  1 to 5 times the chamber.
- **Solar tracker.** One table on a rotational spring: no tube bending, no row-to-row
  sheltering, no ground effect, no dynamic effects (galloping, vortex shedding), no gravity.
  Above 12 degrees the centre-of-pressure law is assumed, not measured.
- **Soft gripper.** The gas is lumped (one pressure, adiabatic), the silicone and fibre
  stiffnesses are assumed design values, contact is frictionless, the caps are thin
  membranes made 20 times stiffer.
- **Learned solvers.** The tracker and gripper checkpoints do not converge (residual ratio
  1.4 to 2.3 in evaluation, above 1 in the coupled runs); in the hybrid pairing every step
  falls back to Newton.

## Test

```bash
python -m pytest tests
```
