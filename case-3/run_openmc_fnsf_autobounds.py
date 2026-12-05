"""
Case 3 (ST-FNSF): random ray forward and adjoint runs
=====================================================
The vacuum boundary, and the mesh used for both the source regions and the
flux tally, are placed just outside the DAGMC geometry. On a cut geometry this
stops neutrons streaming through the space left by the cut and re-entering
the retained region. The bounds are snapped outward onto a fixed voxel
lattice anchored at REF_ORIGIN, so voxels line up between the base and cut
runs. --no_auto_bounds uses the fixed +/-360 / +/-410 cm box instead.

Usage
    python run_openmc_fnsf_autobounds.py \
        --dagmc dagmc/dagmc_case3_cut_min0.001.h5m \
        --output results/autobound/cut_min0.001 --forward_only --run \
        --batches 200 --inactive 50 --rays 500000 \
        --inactive_length 2000.0 --active_length 20000.0 \
        --mgxs_particles 100000 --mesh_res 2.0

Pipeline:
  1. Build continuous-energy model (DAGMC geometry)
  2. Generate multi-group cross sections (convert_to_multigroup)
  3. Convert to random ray (convert_to_random_ray)
  4. Run forward flux          (skipped with --adjoint_only)
  5. Run adjoint flux          (skipped with --forward_only,
                                requires adjoint source shape args)
Forward source:  uniform over DAGMC plasma cell (material domain, 14.1 MeV DT)
Adjoint source:  box or cylinder of point sources (one per FSR mesh cell by default,
                 or N-point structured grid with --adj_n_points N)
                 Box      : --adj_lower X Y Z --adj_upper X Y Z
                 Cylinder : --adj_cyl_centre X Y Z --adj_cyl_radius R
                            --adj_cyl_half_height H [--adj_cyl_axis x|y|z]
                            [--adj_cyl_inner_radius r]
                            inner_radius=0 (default) -> solid cylinder
                            inner_radius>0           -> annular shell (e.g. divertor ring)
Geometry:        DAGMC h5m from Cubit, including the plasma volume
"""
import openmc
import openmc.mgxs
import numpy as np
import os
import sys
import argparse
import shutil
import uuid
# ============================================================
# PATHS
# ============================================================
DAGMC_FILE_DEFAULT = "dagmc/dagmc_cubit_with_plasma_v2.h5m"
CROSS_SECTIONS = os.environ.get("OPENMC_CROSS_SECTIONS")
# ============================================================
# ENERGY GROUP STRUCTURE (4-group)
# ============================================================
ENERGY_EDGES     = [0.0, 1.0e5, 1.0e6, 5.0e6, 20.0e6]  # eV
ADJ_SRC_ENERGIES = [5.0e4, 5.5e5, 3.0e6, 1.25e7]        # group midpoints
ADJ_SRC_WEIGHTS  = [0.25, 0.25, 0.25, 0.25]              # uniform over groups
# ============================================================
# GEOMETRY BOUNDS (cm)
# ============================================================
# Defaults; overwritten at runtime when --auto_bounds is active (the default).
GEOM_LOWER = (-360.0, -360.0, -410.0)
GEOM_UPPER = ( 360.0,  360.0,  410.0)
# Voxel lattice anchor; must be the same for every run being compared.
REF_ORIGIN = (-360.0, -360.0, -410.0)
# ============================================================
# RANDOM RAY PARAMETERS
# ============================================================
INACTIVE_RAY_LENGTH = 2000.0
ACTIVE_RAY_LENGTH   = 20000.0
NUM_RAYS            = 100000
BATCHES             = 200
INACTIVE_BATCHES    = 50
MGXS_PARTICLES      = 100000
MESH_RES            = 5.0
# ============================================================
# MATERIALS
# ============================================================
MATERIAL_COMPOSITIONS = {
    "steel": {
        "elements": [("Fe", 0.695), ("Cr", 0.180), ("Ni", 0.105), ("Mn", 0.020)],
        "density": 7.93,
    },
    "cu":    {"elements": [("Cu", 1.0)],  "density": 8.96},
    "w":     {"elements": [("W",  1.0)],  "density": 19.30},
    "li":    {"elements": [("Li", 1.0)],  "density": 0.534},
    "plasma": {
        "elements": [("H", 1.0)],
        "density": 1.0e-4,   # near-vacuum but finite — 1e-10 underflows MGXS solver
    },
    "void":  {
        "elements": [("N", 0.7809), ("O", 0.2095), ("Ar", 0.0093)],
        "density": 0.001225,
    },
}
def get_material_prefix(tag):
    for prefix in ["steel", "cu", "plasma", "w_", "w", "li_", "li"]:
        if tag.startswith(prefix):
            return prefix.rstrip("_")
    print(f"  WARNING: Unknown tag '{tag}', defaulting to void")
    return "void"
def make_material(tag):
    prefix = get_material_prefix(tag)
    comp = MATERIAL_COMPOSITIONS.get(prefix, MATERIAL_COMPOSITIONS["void"])
    m = openmc.Material(name=tag)
    for elem, frac in comp["elements"]:
        m.add_element(elem, frac, percent_type="wo")
    m.set_density("g/cm3", comp["density"])
    return m
def define_materials(dagmc_file):
    dag_temp = openmc.DAGMCUniverse(filename=dagmc_file, auto_geom_ids=True)
    mat_list = []
    for tag in dag_temp.material_names:
        m = make_material(tag)
        mat_list.append(m)
        print(f"  Material: {tag:30s} -> {get_material_prefix(tag)}")
    materials = openmc.Materials(mat_list)
    materials.cross_sections = CROSS_SECTIONS
    return materials
# ============================================================
# AUTO-BOUNDS
# ============================================================
def compute_domain_bounds(dagmc_file, mesh_res, pad_cells=1, ref_origin=REF_ORIGIN):
    """Bounds from the DAGMC bounding box, padded by `pad_cells` mesh
    elements per face and snapped outward onto the (ref_origin, mesh_res)
    lattice. Returns (lower, upper).
    """
    bb  = openmc.DAGMCUniverse(filename=dagmc_file).bounding_box
    lo  = np.asarray(bb.lower_left,  dtype=float)
    hi  = np.asarray(bb.upper_right, dtype=float)
    ref = np.asarray(ref_origin,     dtype=float)
    pad = float(pad_cells) * mesh_res

    lower = ref + np.floor((lo - pad - ref) / mesh_res) * mesh_res
    upper = ref + np.ceil( (hi + pad - ref) / mesh_res) * mesh_res

    dims   = np.rint((upper - lower) / mesh_res).astype(int)
    phase  = (lower - ref) / mesh_res
    extent = np.rint((upper - lower) / mesh_res) * mesh_res

    # Stop if the bounds are not on the lattice
    if not np.allclose(phase, np.rint(phase)):
        raise RuntimeError(
            f"Voxel phase misaligned: {phase}.  Derived bounds do not sit on the "
            f"(REF_ORIGIN={ref_origin}, MESH_RES={mesh_res}) lattice, so the tally "
            f"voxels would not coincide with the existing runs.")
    if not np.allclose(extent, upper - lower):
        raise RuntimeError(
            f"Domain extent {upper - lower} is not an exact multiple of "
            f"MESH_RES={mesh_res}.")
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
          f"{tuple(np.rint(phase).astype(int))} vs the fixed-domain runs")
    print(f"  voxel size        : {mesh_res} cm  (unchanged)")

    return tuple(float(v) for v in lower), tuple(float(v) for v in upper)
# ============================================================
# GEOMETRY
# ============================================================
def define_geometry(dagmc_file):
    dag_universe = openmc.DAGMCUniverse(filename=dagmc_file, auto_geom_ids=True)
    bound = openmc.model.RectangularParallelepiped(
        GEOM_LOWER[0], GEOM_UPPER[0],
        GEOM_LOWER[1], GEOM_UPPER[1],
        GEOM_LOWER[2], GEOM_UPPER[2],
        boundary_type="vacuum",
    )
    root_cell     = openmc.Cell(region=-bound, fill=dag_universe)
    root_universe = openmc.Universe(cells=[root_cell])
    geometry      = openmc.Geometry(root_universe)
    return geometry, dag_universe, root_cell
# ============================================================
# FORWARD SOURCE
# ============================================================
def define_plasma_source(materials):
    """14.1 MeV source, uniform over the plasma material (name starting 'plasma')."""
    plasma_mat = next(
        (m for m in materials if m.name.startswith("plasma")),
        None,
    )
    if plasma_mat is None:
        raise RuntimeError(
            "No material with name starting 'plasma' found in materials list.\n"
            "  Check: Cubit block 372 is named 'plasma_plasma_plasma_1' and "
            "  dagmc_cubit_with_plasma.h5m was exported with the plasma volume."
        )
    source = openmc.IndependentSource(
        energy=openmc.stats.Discrete([14.1e6], [1.0]),
        angle=openmc.stats.Isotropic(),
        particle="neutron",
        constraints={'domains': [plasma_mat]},
    )
    print(f"  Plasma source: cell-bounded uniform, material='{plasma_mat.name}'")
    return [source]
# ============================================================
# ADJOINT SOURCE
# ============================================================
def _make_sources(points):
    """Build a normalised list of IndependentSource objects from a list of (x,y,z) points."""
    total = len(points)
    if total == 0:
        raise ValueError(
            "No adjoint source points generated — check shape parameters vs geometry bounds"
        )
    sources = []
    for pt in points:
        s = openmc.IndependentSource()
        s.space    = openmc.stats.Point(pt)
        s.angle    = openmc.stats.Isotropic()
        s.energy   = openmc.stats.Discrete(ADJ_SRC_ENERGIES, ADJ_SRC_WEIGHTS)
        s.particle = "neutron"
        s.strength = 1.0 / total
        sources.append(s)
    return sources
def _box_points(lower, upper, mesh_res, geom_lower, n_points):
    """Point list for a box adjoint source."""
    if n_points is None:
        d = mesh_res
        ix_min = int(np.floor((lower[0] - geom_lower[0]) / d))
        ix_max = int(np.floor((upper[0] - geom_lower[0]) / d))
        iy_min = int(np.floor((lower[1] - geom_lower[1]) / d))
        iy_max = int(np.floor((upper[1] - geom_lower[1]) / d))
        iz_min = int(np.floor((lower[2] - geom_lower[2]) / d))
        iz_max = int(np.floor((upper[2] - geom_lower[2]) / d))
        points = [
            (geom_lower[0] + (ix + 0.5) * d,
             geom_lower[1] + (iy + 0.5) * d,
             geom_lower[2] + (iz + 0.5) * d)
            for ix in range(ix_min, ix_max + 1)
            for iy in range(iy_min, iy_max + 1)
            for iz in range(iz_min, iz_max + 1)
        ]
        mode = f"one per {mesh_res} cm mesh cell"
    else:
        n = max(1, int(round(n_points ** (1 / 3))))
        xs = np.linspace(lower[0], upper[0], n)
        ys = np.linspace(lower[1], upper[1], n)
        zs = np.linspace(lower[2], upper[2], n)
        points = [(x, y, z) for x in xs for y in ys for z in zs]
        mode = f"{n}x{n}x{n} grid"
    shape_desc = f"{list(lower)} -> {list(upper)}"
    return points, mode, shape_desc
def _cyl_points(cyl_centre, cyl_radius, cyl_inner_radius, cyl_half_height, cyl_axis,
                mesh_res, geom_lower, n_points):
    """
    Point list for a cylinder or annular shell adjoint source.
      cyl_inner_radius=0  -> solid cylinder
      cyl_inner_radius>0  -> annular shell (hollow cylinder)
    The axis of the cylinder is aligned with cyl_axis ('x', 'y', or 'z').
    """
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    ai  = axis_map[cyl_axis]
    ri  = [i for i in range(3) if i != ai]
    ctr = np.array(cyl_centre, dtype=float)
    def in_shell(p):
        axial_ok    = abs(p[ai] - ctr[ai]) <= cyl_half_height
        r_from_axis = np.sqrt((p[ri[0]] - ctr[ri[0]]) ** 2 +
                              (p[ri[1]] - ctr[ri[1]]) ** 2)
        radial_ok   = cyl_inner_radius <= r_from_axis <= cyl_radius
        return axial_ok and radial_ok
    if n_points is None:
        d = mesh_res
        bb_lo = ctr.copy()
        bb_lo[ai]    -= cyl_half_height
        bb_lo[ri[0]] -= cyl_radius
        bb_lo[ri[1]] -= cyl_radius
        bb_hi = ctr.copy()
        bb_hi[ai]    += cyl_half_height
        bb_hi[ri[0]] += cyl_radius
        bb_hi[ri[1]] += cyl_radius
        def idx_range(k):
            lo = int(np.floor((bb_lo[k] - geom_lower[k]) / d))
            hi = int(np.floor((bb_hi[k] - geom_lower[k]) / d))
            return range(lo, hi + 1)
        candidates = [
            np.array([
                geom_lower[0] + (ix + 0.5) * d,
                geom_lower[1] + (iy + 0.5) * d,
                geom_lower[2] + (iz + 0.5) * d,
            ])
            for ix in idx_range(0)
            for iy in idx_range(1)
            for iz in idx_range(2)
        ]
        points = [tuple(p) for p in candidates if in_shell(p)]
        mode = (f"one per {mesh_res} cm mesh cell, "
                f"{'annular ' if cyl_inner_radius > 0 else ''}cyl "
                f"r={cyl_inner_radius}-{cyl_radius} h={2*cyl_half_height} axis={cyl_axis}")
    else:
        nr   = max(1, int(round((n_points / (2 * np.pi)) ** (1 / 3))))
        nphi = max(1, int(round(2 * np.pi * nr)))
        nz   = max(1, int(round(n_points / (nr * nphi))))
        r_edges = np.linspace(cyl_inner_radius, cyl_radius, nr + 1)
        rs      = 0.5 * (r_edges[:-1] + r_edges[1:])
        phis    = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        axs     = np.linspace(-cyl_half_height, cyl_half_height, nz)
        points  = []
        for r in rs:
            for phi in phis:
                for ax in axs:
                    p = ctr.copy()
                    p[ai]    += ax
                    p[ri[0]] += r * np.cos(phi)
                    p[ri[1]] += r * np.sin(phi)
                    points.append(tuple(p))
        mode = (f"{nr}r x {nphi}phi x {nz}z "
                f"{'annular ' if cyl_inner_radius > 0 else ''}cyl grid, axis={cyl_axis}")
    shape_desc = (
        f"{'annular ' if cyl_inner_radius > 0 else ''}cylinder "
        f"centre={list(cyl_centre)} "
        f"r={cyl_inner_radius}-{cyl_radius} "
        f"h={2*cyl_half_height} axis={cyl_axis}"
    )
    return points, mode, shape_desc
def define_adjoint_source(
    geom_lower, mesh_res,
    lower=None, upper=None,
    cyl_centre=None, cyl_radius=None, cyl_inner_radius=0.0,
    cyl_half_height=None, cyl_axis='z',
    n_points=None,
):
    if cyl_centre is not None:
        if cyl_radius is None or cyl_half_height is None:
            raise ValueError(
                "Cylinder source requires --adj_cyl_radius and --adj_cyl_half_height"
            )
        if cyl_inner_radius >= cyl_radius:
            raise ValueError(
                f"--adj_cyl_inner_radius ({cyl_inner_radius}) must be less than "
                f"--adj_cyl_radius ({cyl_radius})"
            )
        points, mode, shape_desc = _cyl_points(
            cyl_centre, cyl_radius, cyl_inner_radius, cyl_half_height, cyl_axis,
            mesh_res, geom_lower, n_points,
        )
    elif lower is not None and upper is not None:
        points, mode, shape_desc = _box_points(
            lower, upper, mesh_res, geom_lower, n_points,
        )
    else:
        raise ValueError(
            "Must specify either (--adj_lower + --adj_upper) or "
            "(--adj_cyl_centre + --adj_cyl_radius + --adj_cyl_half_height)"
        )
    sources = _make_sources(points)
    print(f"  Adjoint source: {len(sources)} pts ({mode}) in {shape_desc}")
    return sources
# ============================================================
# MESH / TALLY
# ============================================================
def make_fsr_mesh():
    m = openmc.RegularMesh()
    m.lower_left  = GEOM_LOWER
    m.upper_right = GEOM_UPPER
    nx = int(np.ceil((GEOM_UPPER[0] - GEOM_LOWER[0]) / MESH_RES))
    ny = int(np.ceil((GEOM_UPPER[1] - GEOM_LOWER[1]) / MESH_RES))
    nz = int(np.ceil((GEOM_UPPER[2] - GEOM_LOWER[2]) / MESH_RES))
    m.dimension = (nx, ny, nz)
    return m
def make_tally():
    mesh = openmc.RegularMesh()
    mesh.lower_left  = GEOM_LOWER
    mesh.upper_right = GEOM_UPPER
    nx = int(np.ceil((GEOM_UPPER[0] - GEOM_LOWER[0]) / MESH_RES))
    ny = int(np.ceil((GEOM_UPPER[1] - GEOM_LOWER[1]) / MESH_RES))
    nz = int(np.ceil((GEOM_UPPER[2] - GEOM_LOWER[2]) / MESH_RES))
    mesh.dimension = (nx, ny, nz)
    mesh_filter = openmc.MeshFilter(mesh)
    energy_filter = openmc.EnergyFilter(ENERGY_EDGES)
    tally = openmc.Tally(name="mesh_flux")
    tally.filters = [mesh_filter, energy_filter]
    tally.scores = ["flux"]
    return tally, mesh
def make_mesh_and_tally():
    """Mesh used for both the source regions and the flux tally."""
    mesh = openmc.RegularMesh()
    mesh.lower_left  = GEOM_LOWER
    mesh.upper_right = GEOM_UPPER
    nx = int(np.ceil((GEOM_UPPER[0] - GEOM_LOWER[0]) / MESH_RES))
    ny = int(np.ceil((GEOM_UPPER[1] - GEOM_LOWER[1]) / MESH_RES))
    nz = int(np.ceil((GEOM_UPPER[2] - GEOM_LOWER[2]) / MESH_RES))
    mesh.dimension = (nx, ny, nz)
    tally = openmc.Tally(name="mesh_flux")
    energy_filter = openmc.EnergyFilter(ENERGY_EDGES)
    tally.filters = [openmc.MeshFilter(mesh), energy_filter]
    tally.scores  = ["flux"]
    return mesh, tally
# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OpenMC random ray forward/adjoint flux - FNSF (auto bounds)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dagmc",           type=str,   default=DAGMC_FILE_DEFAULT)
    parser.add_argument("--batches",         type=int,   default=BATCHES)
    parser.add_argument("--inactive",        type=int,   default=INACTIVE_BATCHES)
    parser.add_argument("--rays",            type=int,   default=NUM_RAYS)
    parser.add_argument("--inactive_length", type=float, default=INACTIVE_RAY_LENGTH)
    parser.add_argument("--active_length",   type=float, default=ACTIVE_RAY_LENGTH)
    parser.add_argument("--mgxs_particles",  type=int,   default=MGXS_PARTICLES)
    parser.add_argument("--mesh_res",        type=float, default=MESH_RES)
    parser.add_argument("--output",          type=str,   default="results")
    parser.add_argument("--workdir",         type=str,   default=None)
    parser.add_argument("--run",             action="store_true", default=False)
    parser.add_argument("--forward_only",  action="store_true", default=False)
    parser.add_argument("--adjoint_only",  action="store_true", default=False)
    # --- auto-bounds options ---
    parser.add_argument("--no_auto_bounds", action="store_false", dest="auto_bounds",
                        default=True,
                        help="use the fixed +/-360 / +/-410 cm domain")
    parser.add_argument("--pad_cells", type=int, default=1,
                        help="vacuum-boundary padding around the DAGMC extent, "
                             "in mesh elements per face")
    parser.add_argument("--ref_origin", type=float, nargs=3, default=list(REF_ORIGIN),
                        metavar=('X', 'Y', 'Z'),
                        help="voxel lattice anchor; must match across compared runs")
    # --- adjoint source shape options ---
    parser.add_argument("--adj_lower", type=float, nargs=3, default=None, metavar=('X','Y','Z'))
    parser.add_argument("--adj_upper", type=float, nargs=3, default=None, metavar=('X','Y','Z'))
    parser.add_argument("--adj_cyl_centre", type=float, nargs=3, default=None, metavar=('X','Y','Z'))
    parser.add_argument("--adj_cyl_radius", type=float, default=None)
    parser.add_argument("--adj_cyl_inner_radius", type=float, default=0.0)
    parser.add_argument("--adj_cyl_half_height", type=float, default=None)
    parser.add_argument("--adj_cyl_axis", type=str, default='z', choices=['x','y','z'])
    parser.add_argument("--adj_n_points", type=int, default=None)
    args = parser.parse_args()
    if CROSS_SECTIONS is None:
        print("ERROR: OPENMC_CROSS_SECTIONS not set")
        sys.exit(1)
    if args.forward_only and args.adjoint_only:
        print("ERROR: --forward_only and --adjoint_only are mutually exclusive")
        sys.exit(1)
    has_box = args.adj_lower is not None and args.adj_upper is not None
    has_cyl = args.adj_cyl_centre is not None
    if has_box and has_cyl:
        print("ERROR: specify either a box or a cylinder, not both")
        sys.exit(1)
    if args.adjoint_only and not has_box and not has_cyl:
        print("ERROR: --adjoint_only requires either "
              "(--adj_lower + --adj_upper) or "
              "(--adj_cyl_centre + --adj_cyl_radius + --adj_cyl_half_height)")
        sys.exit(1)
    run_forward = not args.adjoint_only
    run_adjoint = not args.forward_only and (has_box or has_cyl)
    DAGMC_FILE          = os.path.abspath(args.dagmc)
    BATCHES             = args.batches
    INACTIVE_BATCHES    = args.inactive
    NUM_RAYS            = args.rays
    INACTIVE_RAY_LENGTH = args.inactive_length
    ACTIVE_RAY_LENGTH   = args.active_length
    MGXS_PARTICLES      = args.mgxs_particles
    MESH_RES            = args.mesh_res
    # Replace the module-level bounds before anything reads them
    if args.auto_bounds:
        GEOM_LOWER, GEOM_UPPER = compute_domain_bounds(
            DAGMC_FILE, MESH_RES, args.pad_cells, tuple(args.ref_origin))
        bounds_mode = f"auto (DAGMC extent + {args.pad_cells} element, lattice-snapped)"
    else:
        bounds_mode = "fixed (hardcoded)"
    mode_str = ("forward + adjoint" if (run_forward and run_adjoint)
                else "forward only" if run_forward
                else "adjoint only")
    print("=" * 60)
    print("FNSF - Random Ray Flux")
    print("=" * 60)
    print(f"  Mode              : {mode_str}")
    print(f"  DAGMC file        : {DAGMC_FILE}")
    print(f"  Cross sections    : {CROSS_SECTIONS}")
    print(f"  Batches           : {BATCHES} ({INACTIVE_BATCHES} inactive)")
    print(f"  Rays per batch    : {NUM_RAYS}")
    print(f"  Inactive length   : {INACTIVE_RAY_LENGTH} cm")
    print(f"  Active length     : {ACTIVE_RAY_LENGTH} cm")
    print(f"  MGXS particles    : {MGXS_PARTICLES}")
    print(f"  Mesh resolution   : {MESH_RES} cm")
    print(f"  Bounds mode       : {bounds_mode}")
    print(f"  Domain lower      : {GEOM_LOWER}")
    print(f"  Domain upper      : {GEOM_UPPER}")
    print(f"  Lattice anchor    : {tuple(args.ref_origin)}")
    print(f"  Energy groups     : {len(ENERGY_EDGES)-1}")
    if run_forward:
        print(f"  Fwd source        : DAGMC plasma cell (uniform, cell-bounded, 14.1 MeV)")
    if run_adjoint:
        n_adj = args.adj_n_points
        adj_mode = f"{n_adj} pts (structured grid)" if n_adj else "one per mesh cell"
        if has_cyl:
            r_desc = (f"r={args.adj_cyl_inner_radius}-{args.adj_cyl_radius}"
                      if args.adj_cyl_inner_radius > 0
                      else f"r={args.adj_cyl_radius}")
            adj_shape = (f"{'annular ' if args.adj_cyl_inner_radius > 0 else ''}cylinder "
                         f"centre={args.adj_cyl_centre} {r_desc} "
                         f"h={2*args.adj_cyl_half_height if args.adj_cyl_half_height else '?'} "
                         f"axis={args.adj_cyl_axis}")
        else:
            adj_shape = f"{args.adj_lower} -> {args.adj_upper}"
        print(f"  Adj source        : {adj_mode} in {adj_shape}")
        # The adjoint region must lie inside the domain
        if has_box:
            if not (np.all(np.asarray(args.adj_lower) >= np.asarray(GEOM_LOWER)) and
                    np.all(np.asarray(args.adj_upper) <= np.asarray(GEOM_UPPER))):
                print("ERROR: adjoint box lies partly outside the domain bounds "
                      "-- widen --pad_cells or use --no_auto_bounds")
                sys.exit(1)
    print("=" * 60)
    if not args.run:
        print("\nDry run. Pass --run to execute.")
        sys.exit(0)
    if args.workdir:
        work_dir = os.path.abspath(args.workdir)
    else:
        work_dir = os.path.abspath(
            os.path.join(args.output, f"_work_{uuid.uuid4().hex[:8]}")
        )
    os.makedirs(work_dir, exist_ok=True)
    os.chdir(work_dir)
    print(f"  Working directory : {work_dir}")
    # ----------------------------------------------------------
    # Step 1: Build CE model
    # ----------------------------------------------------------
    print("\n[Step 1] Building CE model...")
    materials = define_materials(DAGMC_FILE)
    geometry, dag_universe, root_cell = define_geometry(DAGMC_FILE)
    model = openmc.Model()
    model.geometry   = geometry
    model.materials  = materials
    model.settings   = openmc.Settings()
    model.settings.run_mode  = "fixed source"
    model.settings.batches   = BATCHES
    model.settings.inactive  = INACTIVE_BATCHES
    model.settings.particles = NUM_RAYS
    model.settings.source = [openmc.IndependentSource(
        space=openmc.stats.Box(GEOM_LOWER, GEOM_UPPER),
        energy=openmc.stats.Discrete([14.1e6], [1.0]),
        angle=openmc.stats.Isotropic(),
        particle="neutron",
    )]
    # ----------------------------------------------------------
    # Step 2: Generate MGXS
    # ----------------------------------------------------------
    print("\n[Step 2] Generating MGXS...")
    energy_groups = openmc.mgxs.EnergyGroups(ENERGY_EDGES)
    _batches  = model.settings.batches
    _inactive = model.settings.inactive
    model.settings.batches  = 5
    model.settings.inactive = 0
    model.convert_to_multigroup(
        groups=energy_groups,
        nparticles=MGXS_PARTICLES,
        overwrite_mgxs_library=True,
    )
    model.settings.batches  = _batches
    model.settings.inactive = _inactive
    # ----------------------------------------------------------
    # Step 3: Convert to random ray
    # ----------------------------------------------------------
    print("\n[Step 3] Converting to random ray...")
    model.convert_to_random_ray()
    model.settings.random_ray['distance_inactive'] = INACTIVE_RAY_LENGTH
    model.settings.random_ray['distance_active']   = ACTIVE_RAY_LENGTH
    model.settings.random_ray['source_shape']      = 'linear'
    model.settings.random_ray['volume_normalized_flux_tallies'] = True
    shared_mesh, tally = make_mesh_and_tally()
    print(f"  FSR/tally mesh    : {shared_mesh.dimension} over "
          f"{shared_mesh.lower_left} -> {shared_mesh.upper_right}")
    model.settings.random_ray['source_region_meshes'] = [
        (shared_mesh, [model.geometry.root_universe])
    ]
    model.settings.particles = NUM_RAYS
    model.settings.source = define_plasma_source(model.materials)
    model.tallies = openmc.Tallies([tally])
    model.settings.output = {'tallies': False}
    # ----------------------------------------------------------
    # Step 4: Run forward
    # ----------------------------------------------------------
    if run_forward:
        fwd_dir = os.path.abspath(os.path.join(args.output, "forward"))
        os.makedirs(fwd_dir, exist_ok=True)
        print("\n[Step 4] Running forward simulation...")
        sp_fwd = model.run(cwd=fwd_dir)
        print(f"  Forward statepoint: {sp_fwd}")
    # ----------------------------------------------------------
    # Step 5: Run adjoint
    # ----------------------------------------------------------
    if run_adjoint:
        adj_dir = os.path.abspath(os.path.join(args.output, "adjoint"))
        os.makedirs(adj_dir, exist_ok=True)
        print("\n[Step 5] Running adjoint simulation...")
        # Local adjoint source (OpenMC PR #3717); the forward source is unchanged
        model.settings.random_ray['adjoint_source'] = define_adjoint_source(
            geom_lower       = GEOM_LOWER,
            mesh_res         = MESH_RES,
            lower            = args.adj_lower,
            upper            = args.adj_upper,
            cyl_centre       = args.adj_cyl_centre,
            cyl_radius       = args.adj_cyl_radius,
            cyl_inner_radius = args.adj_cyl_inner_radius,
            cyl_half_height  = args.adj_cyl_half_height,
            cyl_axis         = args.adj_cyl_axis,
            n_points         = args.adj_n_points,
        )
        model.settings.random_ray['adjoint'] = True
        sp_adj = model.run(cwd=adj_dir)
        print(f"  Adjoint statepoint: {sp_adj}")
    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    if run_forward:
        fwd_dir = os.path.abspath(os.path.join(args.output, "forward"))
        print(f"  Forward : {fwd_dir}/")
    if run_adjoint:
        adj_dir = os.path.abspath(os.path.join(args.output, "adjoint"))
        print(f"  Adjoint : {adj_dir}/")
    print("=" * 60)
    print(f"\n  Cleaning up working directory: {work_dir}")
    shutil.rmtree(work_dir)