# Neutronics geometry simplification using contributons

Code accompanying the paper *Neutronics geometry simplification using contributons*.

The method computes the contributon field (forward × adjoint scalar flux) with OpenMC's random ray solver, keeps the axis-aligned bounding box of the region where the field is at least *p*% of its maximum, removes the geometry outside it, and validates each simplified geometry with a forward-only rerun.

Further data is available on request.

## Requirements

- OpenMC 0.16.0 or later (local adjoint for random ray). The paper's results used the development branch at commit `09ee8308`.
- DAGMC 3.2.4, MOAB 5.5.1
- Python 3.12, `numpy`, `scipy`, `h5py`, `vtk`, `cadquery`, `cad_to_dagmc`, `paramak` (Case 3 plasma only)
- ENDF/B-VII.1 HDF5 cross sections, with `OPENMC_CROSS_SECTIONS` set
- Coreform Cubit (Case 3 geometry preparation and timing only)

Run each script from its own case folder. All scripts accept `--help`.

Thresholds: the cutting scripts take the threshold as a fraction of the maximum, so `--min_threshold 0.01` is *p* = 1%.

## Case 1: Kobayashi duct (CSG, 2D)

Geometry and multigroup cross sections are defined in `kobayashi_common.py` and `mgxs.h5`; there is no CAD input.

```
python case_1_method.py --run --batches 40 --inactive 10
python case1_cutting.py
python case_1_validation.py --run --batches 40 --inactive 10
python case_1_comparison.py
```

1. `case_1_method.py`: forward run and one adjoint run per detector position
2. `case1_cutting.py`: contributon field, bounding box per threshold, plots
3. `case_1_validation.py`: forward run on each simplified domain
4. `case_1_comparison.py`: detector flux error, volume change, energy-group breakdown

## Case 2: two-storey building (DAGMC)

Input geometry: `parametric_house_v3.stp` (mm). Room 1 in the paper is `air_0_reception`; Room 4 is `air_1_bedroom2`.

1. `step_to_dagmc.py`: STEP to DAGMC
   ```
   python step_to_dagmc.py -i parametric_house_v3.stp -o dagmc --parse_step_names --scale_factor 0.1
   ```
2. `case2_method.py`: base forward run, and one adjoint run per room, on the fixed domain (settings in the script docstring)
3. `case2_export_vti.py`: contributon field from the forward and adjoint statepoints
   ```
   python case2_export_vti.py --fwd results/base/forward/statepoint.200.h5 \
       --adj results/base/adjoint/air_1_bedroom2/statepoint.200.h5 --out results/base/plots/bedroom2
   ```
4. `case2_cutting.py`: intersects each solid with the bounding box, writing a cut STEP file
   ```
   python case2_cutting.py --vti results/base/plots/bedroom2/contributon.vti \
       --step parametric_house_v3.stp --min_threshold 0.01 --out step/cut/bedroom2_bbox_1percent.step
   ```
5. `step_to_dagmc.py` on the cut STEP files
   ```
   python step_to_dagmc.py -i step/cut -o dagmc/cut --parse_step_names --scale_factor 0.1
   ```
6. `case2_method_autobounds.py --stage forward`: validation run on each cut geometry, with the vacuum boundary just outside the simplified geometry
7. `case2_comparison.py`: detector flux error and runtimes; `compute_step_volumes.py`: solid volume change
   ```
   python case2_comparison.py --results_root results --boundary autobounds \
       --out compare/case2_autobounds.csv --plot compare/case2_flux_by_energy.png
   ```

The values reported in the paper are in `compare/case2_autobounds.csv`.

## Case 3: ST-FNSF tokamak (DAGMC)

The ST-FNSF CAD model is not redistributed and is not included here. The scripts document the procedure.

1. `generate_paramak_plasma.py`: plasma volume used as the forward source region
2. Geometry preparation in Cubit (imprint, merge, defect removal, meshing), as described in the paper
3. `run_openmc_fnsf_autobounds.py`: base forward and adjoint runs on the fixed domain (`--no_auto_bounds`), and forward validation runs on each cut geometry with the boundary just outside the geometry. The adjoint source is a single point at (150, 49, 307) cm
   ```
   python run_openmc_fnsf_autobounds.py --dagmc dagmc/dagmc_cubit_with_plasma_v2.h5m \
       --output results/base --no_auto_bounds --adjoint_only --run \
       --batches 200 --inactive 50 --rays 1000000 --inactive_length 2000.0 --active_length 20000.0 \
       --mgxs_particles 100000 --mesh_res 2.0 \
       --adj_lower 150 49 307 --adj_upper 150 49 307 --adj_n_points 1
   ```
   The forward runs use `--forward_only --rays 500000` with the same other settings; the validation runs drop `--no_auto_bounds`.
4. `export_vtk_fnsf.py`: writes the forward, adjoint and contributon fields to `flux.vti`
   ```
   python export_vtk_fnsf.py --fwd results/base/forward/statepoint.200.h5 \
       --adj results/base/adjoint/statepoint.200.h5 --out results/base/plots
   ```
5. `get_cut_geom_combined.py`: intersects each solid with the bounding box. The field is in cm and the STEP files in mm, hence `--scale 10`; the same cut is applied to the plasma STEP
   ```
   python get_cut_geom_combined.py --vti results/base/plots/flux.vti --step step/fnsf_renamed.step \
       --min_threshold 0.0001 --method bbox --scale 10 --no_graveyard --out step/fnsf_cut_min0.0001.step
   ```
6. `case_3_comparison.py`: detector flux error, energy-group breakdown and runtimes; `case_3_collect_output.py` reshapes its output for the energy figure
7. `check_results.py`, `check_detector.py`: per-run tally uncertainty and detector diagnostics

The values reported in the paper are in `case3_error_volume.csv`, `case3_flux_by_group.csv` and `case3_autobounds.csv`.

### Geometry preparation timing

`timing/` reproduces the Cubit timing table. `run_case3_timing.py` replays each journal in `timing/journal_scripts_tagged/` through `cubit_timing_runner.py`, three times each, and `aggregate_timings.py` writes `timing/report/`. Run from a working directory containing the geometry in `step/`, an empty `dagmc/`, and the `assign_blocks*.jou` files from `timing/journal_scripts_tagged/`. The journal paths recorded in `timing/results/*.json` are from the original machine.

## Licence

Copyright (C) 2026  Raska Soemantoro

This library is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License (LGPL) as published by the Free Software Foundation; either version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License along with this library (`LICENSE`); if not, see <https://www.gnu.org/licenses/>.

Contact: raska_soemantoro@outlook.com
