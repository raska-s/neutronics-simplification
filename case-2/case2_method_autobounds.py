"""
Case 2 (two-storey building): forward runs on simplified geometries
===================================================================
As case2_method.py, except the vacuum boundary (and the mesh built on it) is
placed just outside the DAGMC geometry instead of at the fixed box. Without
this, neutrons could stream through the empty space left by the cut and
re-enter the retained region, bypassing material that exists in the base
geometry.

The derived bounds are snapped outward onto the base-run voxel lattice
(anchored at REF_ORIGIN), so voxel positions and sizes match the base run;
only the mesh dimensions differ. The script stops if this alignment fails.

Usage
-----
  # dry run: prints the derived bounds and alignment check
  python case2_method_autobounds.py \
      --dagmc dagmc/cut/bedroom2_bbox_1percent/dagmc.h5m --stage forward

  # validation run on a cut geometry
  python case2_method_autobounds.py \
      --dagmc dagmc/cut/bedroom2_bbox_1percent/dagmc.h5m \
      --stage forward --particles 200000 --batches 200 --inactive 50 \
      --inactive_length 1500 --active_length 15000 --mesh_res 25 \
      --output results/autobounds/bedroom2/bbox_1percent --run
"""
import openmc
import openmc.mgxs
import numpy as np
import os
import sys
import argparse
import uuid

# ============================================================
# ENERGY STRUCTURE (tally filter + MGXS groups + adjoint spectrum)
# ============================================================
ENERGY_EDGES = [0.0, 1.0e5, 1.0e6, 5.0e6, 20.0e6]  # eV
ADJ_SRC_ENERGIES = [5.0e4, 5.5e5, 3.0e6, 1.25e7]
ADJ_SRC_WEIGHTS = [0.25, 0.25, 0.25, 0.25]

# ============================================================
# DETECTOR BOUNDS (cm)
# ============================================================
DETECTOR_BOUNDS = {
    "air_1_bedroom2":  {"lower": (135.0, 455.0, 285.0), "upper": (475.0, 875.0, 535.0)},
    "air_0_reception": {"lower": (135.0, 25.0,  0.0),   "upper": (475.0, 445.0, 260.0)},
}

# ============================================================
# GEOMETRY / SOURCE BOUNDS (cm)
# Defaults; replaced at runtime by the derived bounds unless --no_auto_bounds.
# ============================================================
GEOM_LOWER = (-100.0, -350.0, -100.0)
GEOM_UPPER = (600.0, 1250.0, 700.0)

# ------------------------------------------------------------
# Voxel lattice anchor: the base-run GEOM_LOWER. Must match the base run.
# ------------------------------------------------------------
REF_ORIGIN = (-100.0, -350.0, -100.0)

SRC_LOWER = (200.0, -300.0, 0.0)
SRC_UPPER = (300.0, -200.0, 100.0)
SOURCE_MATERIAL = "air_source"

# ============================================================
# DEFAULT RUN PARAMETERS
# ============================================================
NUM_PARTICLES       = 200000
BATCHES             = 200
INACTIVE_BATCHES    = 50
INACTIVE_RAY_LENGTH = 1500.0
ACTIVE_RAY_LENGTH   = 15000.0
MGXS_PARTICLES      = 100000
MESH_RES            = 25.0
SOURCE_SHAPE        = "linear"
PAD_CELLS           = 1  # mesh elements of vacuum padding per face

VOID_TAGS = ("vacuum", "Graveyard")

CROSS_SECTIONS = os.environ.get(
    "OPENMC_CROSS_SECTIONS",
    os.path.expanduser("~/endfb-vii.1-hdf5/cross_sections.xml"),
)


# ============================================================
# AUTO-BOUNDS
# ============================================================
def compute_domain_bounds(dagmc_file, mesh_res, pad_cells, ref_origin):
    """Bounds from the DAGMC bounding box, padded by `pad_cells` mesh
    elements per face and snapped outward onto the (ref_origin, mesh_res)
    lattice.
    """
    bb = openmc.DAGMCUniverse(filename=dagmc_file).bounding_box
    lo = np.asarray(bb.lower_left, dtype=float)
    hi = np.asarray(bb.upper_right, dtype=float)
    ref = np.asarray(ref_origin, dtype=float)
    pad = float(pad_cells) * mesh_res

    lower = ref + np.floor((lo - pad - ref) / mesh_res) * mesh_res
    upper = ref + np.ceil((hi + pad - ref) / mesh_res) * mesh_res

    dims = np.rint((upper - lower) / mesh_res).astype(int)
    phase = (lower - ref) / mesh_res
    extent = np.rint((upper - lower) / mesh_res) * mesh_res

    # Stop if the bounds are not on the lattice
    if not np.allclose(phase, np.rint(phase)):
        raise RuntimeError(
            f"Voxel phase misaligned: {phase}. Derived bounds do not sit on the "
            f"(REF_ORIGIN={ref_origin}, mesh_res={mesh_res}) lattice, so the tally "
            f"voxels would not coincide with the fixed-bounds base run.")
    if not np.allclose(extent, upper - lower):
        raise RuntimeError(
            f"Domain extent {upper - lower} is not an exact multiple of "
            f"mesh_res={mesh_res}.")
    if not (np.all(lower <= lo - pad + 1e-9) and np.all(upper >= hi + pad - 1e-9)):
        raise RuntimeError(
            f"Padding not satisfied: geometry {lo}->{hi} vs bounds {lower}->{upper}.")

    print("\n[auto-bounds] domain derived from DAGMC extent")
    print(f"  DAGMC file        : {dagmc_file}")
    print(f"  DAGMC extent      : {lo}  ->  {hi}")
    print(f"  requested pad     : {pad_cells} element(s) = {pad} cm per face")
    print(f"  realised pad      : lo {lo - lower}   hi {upper - hi}")
    print(f"  derived bounds    : {lower}  ->  {upper}")
    print(f"  mesh dims         : {tuple(dims)} = {np.prod(dims, dtype=np.int64):,} voxels")
    print(f"  voxel phase       : {np.rint(phase).astype(int)}  (integer -> ALIGNED)")
    print(f"  index offset      : a point's mesh index shifts by "
          f"{tuple(np.rint(phase).astype(int))} vs the fixed-bounds runs")
    print(f"  voxel size        : {mesh_res} cm  (unchanged)")

    return tuple(float(v) for v in lower), tuple(float(v) for v in upper)


# ============================================================
# MATERIALS
# ============================================================
def get_material_prefix(tag):
    if tag.startswith("wood"):       return "wood"
    elif tag.startswith("concrete"): return "concrete"
    elif tag.startswith("glass"):    return "glass"
    elif tag.startswith("brick"):    return "brick"
    elif tag.startswith("air"):      return "air"
    else:
        print(f"  WARNING: Unknown tag '{tag}', defaulting to void")
        return "void"


def make_material_with_name(tag):
    prefix = get_material_prefix(tag)
    m = openmc.Material(name=tag)
    if prefix == "wood":
        m.add_element("C", 0.4650, percent_type="wo")
        m.add_element("H", 0.0620, percent_type="wo")
        m.add_element("O", 0.4430, percent_type="wo")
        m.add_element("N", 0.0030, percent_type="wo")
        m.set_density("g/cm3", 0.50)
    elif prefix == "concrete":
        m.add_element("H",  0.0100, percent_type="wo")
        m.add_element("C",  0.0010, percent_type="wo")
        m.add_element("O",  0.5320, percent_type="wo")
        m.add_element("Na", 0.0290, percent_type="wo")
        m.add_element("Mg", 0.0020, percent_type="wo")
        m.add_element("Al", 0.0340, percent_type="wo")
        m.add_element("Si", 0.3370, percent_type="wo")
        m.add_element("K",  0.0130, percent_type="wo")
        m.add_element("Ca", 0.0440, percent_type="wo")
        m.add_element("Fe", 0.0140, percent_type="wo")
        m.set_density("g/cm3", 2.30)
    elif prefix == "glass":
        m.add_element("O",  0.4598, percent_type="wo")
        m.add_element("Na", 0.0964, percent_type="wo")
        m.add_element("Si", 0.3365, percent_type="wo")
        m.add_element("Ca", 0.0714, percent_type="wo")
        m.add_element("Mg", 0.0359, percent_type="wo")
        m.set_density("g/cm3", 2.50)
    elif prefix == "brick":
        m.add_element("O",  0.4945, percent_type="wo")
        m.add_element("Si", 0.2810, percent_type="wo")
        m.add_element("Al", 0.0825, percent_type="wo")
        m.add_element("Fe", 0.0525, percent_type="wo")
        m.add_element("Ca", 0.0455, percent_type="wo")
        m.add_element("Mg", 0.0165, percent_type="wo")
        m.add_element("K",  0.0190, percent_type="wo")
        m.add_element("Na", 0.0085, percent_type="wo")
        m.set_density("g/cm3", 1.80)
    elif prefix == "air":
        m.add_element("N",  0.7809, percent_type="wo")
        m.add_element("O",  0.2095, percent_type="wo")
        m.add_element("Ar", 0.0093, percent_type="wo")
        m.set_density("g/cm3", 0.001225)
    return m


def define_materials(dagmc_file):
    dag_temp = openmc.DAGMCUniverse(filename=dagmc_file, auto_geom_ids=True)
    mat_list = []
    for tag in dag_temp.material_names:
        if tag in VOID_TAGS:
            print(f"  Material: {tag:30s} -> (void, handled by DAGMC)")
            continue
        m = make_material_with_name(tag)
        mat_list.append(m)
        print(f"  Material: {tag:30s} -> {get_material_prefix(tag)}")
    materials = openmc.Materials(mat_list)
    materials.cross_sections = CROSS_SECTIONS
    return materials


# ============================================================
# GEOMETRY
# ============================================================
def define_geometry(dagmc_file):
    """Wrap the DAGMC universe in a vacuum box at GEOM_LOWER/GEOM_UPPER.

    Returns the root cell, used as the source-region domain.
    """
    dag_universe = openmc.DAGMCUniverse(filename=dagmc_file, auto_geom_ids=True)
    bound = openmc.model.RectangularParallelepiped(
        GEOM_LOWER[0], GEOM_UPPER[0],
        GEOM_LOWER[1], GEOM_UPPER[1],
        GEOM_LOWER[2], GEOM_UPPER[2],
        boundary_type="vacuum",
    )
    root_cell = openmc.Cell(region=-bound, fill=dag_universe)
    root_universe = openmc.Universe(cells=[root_cell])
    geometry = openmc.Geometry(root_universe)
    return geometry, dag_universe, root_cell


def print_bounds_sanity_check(dagmc_file, mesh, auto_bounds, stage, detector):
    dag_temp = openmc.DAGMCUniverse(filename=dagmc_file, auto_geom_ids=True)
    bb = dag_temp.bounding_box
    print("=" * 68)
    print("BOUNDS SANITY CHECK")
    print("=" * 68)
    print(f"  Bounds mode         : {'AUTO (lattice-snapped)' if auto_bounds else 'FIXED'}")
    print(f"  DAGMC bounding box  : {tuple(bb.lower_left)} -> {tuple(bb.upper_right)}")
    print(f"  Vacuum boundary     : {GEOM_LOWER} -> {GEOM_UPPER}")
    print(f"  Shared mesh (tally  : {tuple(mesh.lower_left)} -> {tuple(mesh.upper_right)}")
    print(f"    and FSR)  dims    : {tuple(mesh.dimension)}")
    print(f"  Lattice anchor      : {REF_ORIGIN}")
    bl = np.array(GEOM_LOWER); bu = np.array(GEOM_UPPER)
    print(f"  Domain volume [m^3] : {np.prod(bu - bl) / 1e6:.1f}")
    print(f"  SRC_LOWER/UPPER     : {SRC_LOWER} -> {SRC_UPPER}")

    src_inside = (np.all(np.array(SRC_LOWER) >= bl) and np.all(np.array(SRC_UPPER) <= bu))
    if not src_inside:
        print("  ERROR: forward source box is not fully inside the domain — "
              "the cut geometry no longer contains the source region.")

    for name, b in DETECTOR_BOUNDS.items():
        inside = (np.all(np.array(b["lower"]) >= bl) and np.all(np.array(b["upper"]) <= bu))
        flag = "" if inside else "   <-- OUTSIDE DOMAIN"
        print(f"  {name:20s}: {b['lower']} -> {b['upper']}{flag}")

    # The detector must lie fully inside the domain
    relevant = [detector] if (stage == "adjoint" and detector) else list(DETECTOR_BOUNDS)
    for name in relevant:
        b = DETECTOR_BOUNDS[name]
        if not (np.all(np.array(b["lower"]) >= bl) and np.all(np.array(b["upper"]) <= bu)):
            print(f"  WARNING: detector {name} is not fully inside the domain — "
                  f"voxel counts will not match the base run for this room. "
                  f"Increase --pad_cells or use the fixed-bounds script.")
    print("=" * 68)
    if not src_inside:
        sys.exit(1)


# ============================================================
# SOURCE / MESH / TALLY
# ============================================================
def define_forward_source():
    s = openmc.IndependentSource()
    s.space = openmc.stats.Box(SRC_LOWER, SRC_UPPER)
    s.angle = openmc.stats.Isotropic()
    s.energy = openmc.stats.Discrete([14.1e6], [1.0])
    s.particle = "neutron"
    return s


def _mesh(mesh_res):
    """Mesh used for both the flux tally and the source regions."""
    nx = int(np.ceil((GEOM_UPPER[0] - GEOM_LOWER[0]) / mesh_res))
    ny = int(np.ceil((GEOM_UPPER[1] - GEOM_LOWER[1]) / mesh_res))
    nz = int(np.ceil((GEOM_UPPER[2] - GEOM_LOWER[2]) / mesh_res))
    m = openmc.RegularMesh()
    m.lower_left = GEOM_LOWER
    m.upper_right = GEOM_UPPER
    m.dimension = (nx, ny, nz)
    return m


def make_tally(mesh_res):
    mesh = _mesh(mesh_res)
    t = openmc.Tally(name="mesh_flux")
    t.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter(ENERGY_EDGES)]
    t.scores = ["flux"]
    return t, mesh


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Case 2 house — TRRM run with auto-derived, lattice-snapped bounds",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dagmc", type=str, required=True)
    parser.add_argument("--stage", type=str, required=True, choices=["forward", "adjoint"])
    parser.add_argument("--detector", type=str, default=None,
                        help=f"Required for --stage adjoint. Known: {list(DETECTOR_BOUNDS.keys())}")
    parser.add_argument("--batches",         type=int,   default=BATCHES)
    parser.add_argument("--inactive",        type=int,   default=INACTIVE_BATCHES)
    parser.add_argument("--particles",       type=int,   default=NUM_PARTICLES)
    parser.add_argument("--inactive_length", type=float, default=INACTIVE_RAY_LENGTH)
    parser.add_argument("--active_length",   type=float, default=ACTIVE_RAY_LENGTH)
    parser.add_argument("--mgxs_particles",  type=int,   default=MGXS_PARTICLES)
    parser.add_argument("--mesh_res",        type=float, default=MESH_RES)
    parser.add_argument("--source_shape",    type=str,   default=SOURCE_SHAPE,
                        choices=["flat", "linear"])
    parser.add_argument("--source_material", type=str, default=SOURCE_MATERIAL)
    parser.add_argument("--no_auto_bounds", action="store_false", dest="auto_bounds",
                        default=True,
                        help="Disable auto-bounds and use the fixed GEOM_LOWER/GEOM_UPPER "
                             "(equivalent to case2_method.py; provided for A/B testing "
                             "within this one script)")
    parser.add_argument("--pad_cells", type=int, default=PAD_CELLS,
                        help="Vacuum padding around the DAGMC extent, in mesh elements per face")
    parser.add_argument("--ref_origin", type=float, nargs=3, default=list(REF_ORIGIN),
                        metavar=("X", "Y", "Z"),
                        help="Voxel lattice anchor; must match the base run")
    parser.add_argument("--run",    action="store_true", default=False)
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--workdir", type=str, default=None)
    args = parser.parse_args()

    DAGMC_FILE = os.path.abspath(args.dagmc)
    SOURCE_MATERIAL = args.source_material
    REF_ORIGIN = tuple(float(v) for v in args.ref_origin)

    if args.stage == "adjoint":
        if args.detector not in DETECTOR_BOUNDS:
            print(f"ERROR: Unknown detector '{args.detector}'. Known: {list(DETECTOR_BOUNDS.keys())}")
            sys.exit(1)
        ADJ_LOWER = DETECTOR_BOUNDS[args.detector]["lower"]
        ADJ_UPPER = DETECTOR_BOUNDS[args.detector]["upper"]

    # Replace the module-level bounds before anything reads them
    if args.auto_bounds:
        GEOM_LOWER, GEOM_UPPER = compute_domain_bounds(
            DAGMC_FILE, args.mesh_res, args.pad_cells, REF_ORIGIN)
        bounds_mode = f"auto (DAGMC extent + {args.pad_cells} element, lattice-snapped)"
    else:
        bounds_mode = "fixed (hardcoded GEOM_LOWER/GEOM_UPPER)"

    print("=" * 68)
    print(f"PARAMETRIC HOUSE CASE 2 (AUTOBOUNDS) — RANDOM RAY — stage: {args.stage.upper()}")
    print("=" * 68)
    print(f"  Geometry          : DAGMC — {DAGMC_FILE}")
    print(f"  Cross sections    : {CROSS_SECTIONS}")
    print(f"  Batches           : {args.batches} ({args.inactive} inactive)")
    print(f"  Particles/batch   : {args.particles}")
    print(f"  Inactive length   : {args.inactive_length} cm")
    print(f"  Active length     : {args.active_length} cm")
    print(f"  MGXS particles    : {args.mgxs_particles}")
    print(f"  Mesh resolution   : {args.mesh_res} cm")
    print(f"  Bounds mode       : {bounds_mode}")
    print(f"  Source shape      : {args.source_shape}")
    print(f"  Energy bins       : {len(ENERGY_EDGES) - 1}")
    print(f"  Forward source    : {SOURCE_MATERIAL}, 14.1 MeV isotropic neutron")
    if args.stage == "adjoint":
        print(f"  Adjoint detector  : {args.detector}")
    print("=" * 68)

    print_bounds_sanity_check(DAGMC_FILE, _mesh(args.mesh_res), args.auto_bounds,
                              args.stage, args.detector)

    if not args.run:
        print("\nDry run (bounds check only). Pass --run to execute.")
        sys.exit(0)

    # ---- working / output dirs ----
    if args.workdir:
        work_dir = os.path.abspath(args.workdir)
    else:
        work_dir = os.path.abspath(os.path.join(args.output, f"_work_{uuid.uuid4().hex[:8]}"))
    if args.stage == "forward":
        run_dir = os.path.abspath(os.path.join(args.output, "forward"))
    else:
        run_dir = os.path.abspath(os.path.join(args.output, "adjoint", args.detector))
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)
    os.chdir(work_dir)
    print(f"  Working directory : {work_dir}")

    # ---- build base model (identical code path for both stages) ----
    print("\n[Step 1] Building model...")
    materials = define_materials(DAGMC_FILE)
    geometry, dag_universe, root_cell = define_geometry(DAGMC_FILE)
    fwd_source = define_forward_source()

    model = openmc.Model()
    model.geometry = geometry
    model.materials = materials
    model.settings = openmc.Settings()
    model.settings.run_mode = "fixed source"
    model.settings.batches = args.batches
    model.settings.particles = args.particles
    model.settings.source = [fwd_source]
    model.settings.inactive = args.inactive

    print("\n[Step 2] Generating MGXS...")
    energy_groups = openmc.mgxs.EnergyGroups(ENERGY_EDGES)
    model.convert_to_multigroup(
        groups=energy_groups,
        nparticles=args.mgxs_particles,
        overwrite_mgxs_library=True,
    )

    print("\n[Step 3] Converting to random ray...")
    model.convert_to_random_ray()
    model.settings.random_ray['distance_inactive'] = args.inactive_length
    model.settings.random_ray['distance_active']   = args.active_length
    model.settings.random_ray['source_shape']      = args.source_shape

    # find source / detector cells after conversion
    all_cells = model.geometry.root_universe.get_all_cells()
    source_cell = None
    adjoint_cell = None
    for cid, cell in sorted(all_cells.items()):
        name = getattr(cell.fill, 'name', None)
        if name == SOURCE_MATERIAL:
            source_cell = cell
        if args.stage == "adjoint" and name == args.detector:
            adjoint_cell = cell

    if source_cell is None:
        print(f"  ERROR: source cell '{SOURCE_MATERIAL}' not found — this cut "
              f"geometry does not retain the source region.")
        sys.exit(1)
    if args.stage == "adjoint" and adjoint_cell is None:
        print(f"  ERROR: detector cell '{args.detector}' not found.")
        sys.exit(1)

    model.settings.source[0].space = openmc.stats.Box(SRC_LOWER, SRC_UPPER)
    model.settings.source[0].constraints = {'domains': [source_cell]}

    # Source-region mesh: the tally mesh, applied to the root cell
    model.settings.random_ray['source_region_meshes'] = [
        (_mesh(args.mesh_res), [root_cell])
    ]
    model.settings.particles = args.particles

    if args.stage == "forward":
        print("\n[Step 4] Running random ray forward...")
        tally_fwd, tally_mesh = make_tally(args.mesh_res)
        model.tallies = openmc.Tallies([tally_fwd])
        sp = model.run(cwd=run_dir)
        print(f"  Forward statepoint: {sp}")
    else:
        print(f"\n[Step 4] Running random ray adjoint (detector: {args.detector})...")
        model.settings.random_ray['adjoint'] = True
        model.settings.random_ray['adjoint_source'] = openmc.IndependentSource(
            energy=openmc.stats.Discrete(ADJ_SRC_ENERGIES, ADJ_SRC_WEIGHTS),
            space=openmc.stats.Box(ADJ_LOWER, ADJ_UPPER),
            constraints={'domains': [adjoint_cell]},
        )
        tally_adj, tally_mesh = make_tally(args.mesh_res)
        model.tallies = openmc.Tallies([tally_adj])
        sp = model.run(cwd=run_dir)
        print(f"  Adjoint statepoint: {sp}")

    print("\n" + "=" * 68)
    print("RUN COMPLETE")
    print(f"  Stage       : {args.stage}")
    print(f"  Bounds mode : {bounds_mode}")
    print(f"  Domain      : {GEOM_LOWER} -> {GEOM_UPPER}")
    print(f"  Mesh        : {tuple(tally_mesh.dimension)} (tally and FSR)")
    print(f"  Results     : {run_dir}/")
    print("=" * 68)