"""
Shared configuration, geometry and helpers for Case 1 (Kobayashi Problem 3).

The energy group structure, source energies and tally structure are common
to all three cases.

Used by case_1_method.py, case1_cutting.py, case_1_validation.py and
case_1_comparison.py.
"""
import numpy as np
import openmc
import openmc.mgxs

# =============================================================================
# DOMAIN
# =============================================================================
X_MAX = 100
Y_MAX = 60
PITCH = 0.5
NX = int(X_MAX / PITCH)
NY = int(Y_MAX / PITCH)

# =============================================================================
# ENERGY GROUPS AND SOURCES
# =============================================================================
ENERGY_EDGES = [0.0, 1.0e5, 1.0e6, 5.0e6, 20.0e6]  # eV
N_GROUPS = len(ENERGY_EDGES) - 1

# Adjoint source: one representative energy per group, equal weights
ADJ_SRC_ENERGIES = [5.0e4, 5.5e5, 3.0e6, 1.25e7]
ADJ_SRC_WEIGHTS = [0.25, 0.25, 0.25, 0.25]

# Forward source: 14.1 MeV, bounded to the source cell
SRC_BOX_LL = [0, 0, -5]
SRC_BOX_UR = [10, 10, 5]
SRC_ENERGY = 14.1e6  # eV

# =============================================================================
# ADJOINT SOURCE POSITIONS (Case 1)
# =============================================================================
ADJOINT_POSITIONS = [(55, 50), (95, 35), (75, 5), (30, 30)]

# =============================================================================
# THRESHOLDS (percent of the maximum contributon value)
# =============================================================================
THRESHOLDS_PCT = [0.1, 1.0, 10.0]  # percent
THRESHOLDS_FRAC = [p / 100.0 for p in THRESHOLDS_PCT]

# Source cell footprint, used only for the source-containment warning.
SOURCE_FOOTPRINT = (0.0, 10.0, 0.0, 10.0)  # xlo, xhi, ylo, yhi


def check_source_footprint(cut_bbox, position=None, threshold_pct=None, group=None):
    """Warn if the source footprint is not fully inside the retained bbox.

    Returns True if it is contained.
    """
    xlo, xhi, ylo, yhi = cut_bbox
    sx_lo, sx_hi, sy_lo, sy_hi = SOURCE_FOOTPRINT
    contained = (xlo <= sx_lo and xhi >= sx_hi and ylo <= sy_lo and yhi >= sy_hi)
    if not contained:
        context = ""
        if position is not None:
            context += f" position={position}"
        if group is not None:
            context += f" group={group}"
        if threshold_pct is not None:
            context += f" threshold={threshold_pct}%"
        print(
            f"  WARNING: source footprint {SOURCE_FOOTPRINT} is NOT fully "
            f"contained in retained bbox {cut_bbox} —{context} the source "
            f"region falls (partly) outside the kept area for this "
            f"threshold/position combination."
        )
    return contained


def check_detector_containment(cut_bbox, position, threshold_pct=None, group=None):
    """Warn if the detector position lies outside the retained bbox.

    Returns True if it is contained.
    """
    xlo, xhi, ylo, yhi = cut_bbox
    px, py = position
    contained = (xlo <= px <= xhi and ylo <= py <= yhi)
    if not contained:
        context = f" position={position}"
        if group is not None:
            context += f" group={group}"
        if threshold_pct is not None:
            context += f" threshold={threshold_pct}%"
        print(
            f"  WARNING: detector position {position} is NOT contained "
            f"in retained bbox {cut_bbox} —{context} the detector falls "
            f"outside the kept area; validation flux here reads from a "
            f"void cell and should not be trusted."
        )
    return contained

# =============================================================================
# RANDOM RAY PARAMETERS
# =============================================================================
MGXS_PARTICLES_DEFAULT = 100000

# Inactive/active ray lengths (cm)
DISTANCE_INACTIVE_DEFAULT = 300.0
DISTANCE_ACTIVE_DEFAULT = 3000.0


# =============================================================================
# MATERIAL
# =============================================================================
def make_material():
    mat = openmc.Material(name='Fe')
    mat.add_element('Fe', 1.0)
    mat.set_density('g/cm3', 7.874)
    return mat


# =============================================================================
# GEOMETRY
# =============================================================================
def _base_planes():
    """Shared plane definitions for the Kobayashi Problem 3 domain."""
    x0 = openmc.XPlane(x0=0, boundary_type='reflective')
    x10 = openmc.XPlane(x0=10)
    x50 = openmc.XPlane(x0=50)
    x60 = openmc.XPlane(x0=60)
    x100 = openmc.XPlane(x0=100, boundary_type='vacuum')

    y0 = openmc.YPlane(y0=0, boundary_type='reflective')
    y10 = openmc.YPlane(y0=10)
    y30 = openmc.YPlane(y0=30)
    y40 = openmc.YPlane(y0=40)
    y60 = openmc.YPlane(y0=60, boundary_type='vacuum')

    z_min = openmc.ZPlane(z0=-5, boundary_type='reflective')
    z_max = openmc.ZPlane(z0=5, boundary_type='reflective')
    z_region = +z_min & -z_max

    return dict(x0=x0, x10=x10, x50=x50, x60=x60, x100=x100,
                y0=y0, y10=y10, y30=y30, y40=y40, y60=y60,
                z_region=z_region)


def make_geometry(mat, cut_bbox=None, warn_source_cut=True):
    """
    Build the Kobayashi Problem 3 geometry.

    The source cell is void. If cut_bbox = (xlo, xhi, ylo, yhi) is given,
    each material cell is split into a piece inside the bbox (kept) and a
    piece outside it (set to void).

    Returns (geometry, source_cell, all_cells).
    """
    p = _base_planes()
    z_region = p['z_region']

    source_cell = openmc.Cell(
        name='source', fill=None,
        region=+p['x0'] & -p['x10'] & +p['y0'] & -p['y10'] & z_region,
    )
    void_2a = openmc.Cell(
        name='void_2a', fill=None,
        region=+p['x10'] & -p['x60'] & +p['y0'] & -p['y10'] & z_region,
    )
    void_2b = openmc.Cell(
        name='void_2b', fill=None,
        region=+p['x50'] & -p['x60'] & +p['y10'] & -p['y40'] & z_region,
    )
    void_2c = openmc.Cell(
        name='void_2c', fill=None,
        region=+p['x60'] & -p['x100'] & +p['y30'] & -p['y40'] & z_region,
    )

    mat_regions = {
        'mat_3a': +p['x0'] & -p['x50'] & +p['y10'] & -p['y60'] & z_region,
        'mat_3b': +p['x50'] & -p['x100'] & +p['y40'] & -p['y60'] & z_region,
        'mat_3c': +p['x60'] & -p['x100'] & +p['y0'] & -p['y30'] & z_region,
    }

    all_cells = [source_cell, void_2a, void_2b, void_2c]

    if cut_bbox is None:
        for name, region in mat_regions.items():
            all_cells.append(openmc.Cell(name=name, fill=mat, region=region))
    else:
        xlo, xhi, ylo, yhi = cut_bbox
        bx_lo = openmc.XPlane(x0=xlo)
        bx_hi = openmc.XPlane(x0=xhi)
        by_lo = openmc.YPlane(y0=ylo)
        by_hi = openmc.YPlane(y0=yhi)
        bbox_region = +bx_lo & -bx_hi & +by_lo & -by_hi & z_region

        for name, region in mat_regions.items():
            all_cells.append(openmc.Cell(
                name=f'{name}_kept', fill=mat, region=region & bbox_region,
            ))
            all_cells.append(openmc.Cell(
                name=f'{name}_cut', fill=None, region=region & ~bbox_region,
            ))

        if warn_source_cut:
            check_source_footprint(cut_bbox)

    root = openmc.Universe(cells=all_cells)
    geometry = openmc.Geometry(root)
    return geometry, source_cell, all_cells


# =============================================================================
# SOLID VOLUME (for volume-change reporting)
# Material regions as (xlo, xhi, ylo, yhi); must match make_geometry().
# =============================================================================
MAT_RECTS = {
    'mat_3a': (0.0, 50.0, 10.0, 60.0),
    'mat_3b': (50.0, 100.0, 40.0, 60.0),
    'mat_3c': (60.0, 100.0, 0.0, 30.0),
}
Z_THICKNESS = 10.0  # z from -5 to 5 (see _base_planes)

ORIGINAL_SOLID_AREA = sum((xhi - xlo) * (yhi - ylo)
                          for xlo, xhi, ylo, yhi in MAT_RECTS.values())
ORIGINAL_SOLID_VOLUME = ORIGINAL_SOLID_AREA * Z_THICKNESS


def _rect_intersection_area(rect, bbox):
    """Overlap area (cm^2) between two axis-aligned (xlo,xhi,ylo,yhi)
    rectangles. 0.0 if they don't overlap."""
    xlo, xhi, ylo, yhi = rect
    bxlo, bxhi, bylo, byhi = bbox
    ix_lo, ix_hi = max(xlo, bxlo), min(xhi, bxhi)
    iy_lo, iy_hi = max(ylo, bylo), min(yhi, byhi)
    if ix_hi <= ix_lo or iy_hi <= iy_lo:
        return 0.0
    return (ix_hi - ix_lo) * (iy_hi - iy_lo)


def retained_solid_area(cut_bbox):
    """Solid area (cm^2) retained inside cut_bbox; None for the uncut geometry."""
    if cut_bbox is None:
        return ORIGINAL_SOLID_AREA
    return sum(_rect_intersection_area(rect, cut_bbox)
               for rect in MAT_RECTS.values())


def retained_solid_volume(cut_bbox):
    """Retained solid volume (cm^3) = retained_solid_area(cut_bbox) * Z_THICKNESS."""
    return retained_solid_area(cut_bbox) * Z_THICKNESS


# =============================================================================
# MESH / TALLY
# =============================================================================
def make_fsr_mesh():
    fsr_mesh = openmc.RegularMesh()
    fsr_mesh.dimension = (NX, NY, 1)
    fsr_mesh.lower_left = (0, 0, -5)
    fsr_mesh.upper_right = (X_MAX, Y_MAX, 5)
    return fsr_mesh


def make_tally():
    mesh = openmc.RegularMesh(name='flux_mesh')
    mesh.dimension = (NX, NY, 1)
    mesh.lower_left = (0, 0, -5)
    mesh.upper_right = (X_MAX, Y_MAX, 5)

    tally = openmc.Tally(name='flux_mesh')
    tally.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter(ENERGY_EDGES)]
    tally.scores = ['flux']
    return tally, mesh


# =============================================================================
# SOURCES
# =============================================================================
def make_forward_source(source_cell):
    source = openmc.IndependentSource()
    source.space = openmc.stats.Box(SRC_BOX_LL, SRC_BOX_UR)
    source.angle = openmc.stats.Isotropic()
    source.energy = openmc.stats.Discrete([SRC_ENERGY], [1.0])
    source.constraints = {'domains': [source_cell]}
    return source


def make_adjoint_source(position):
    """Point adjoint source at (x, y)."""
    x, y = position
    return openmc.IndependentSource(
        energy=openmc.stats.Discrete(ADJ_SRC_ENERGIES, ADJ_SRC_WEIGHTS),
        space=openmc.stats.Point((x, y, 0)),
    )


# =============================================================================
# MODEL BUILD (shared boilerplate: materials, MGXS, random ray conversion)
# =============================================================================
def build_base_model(cut_bbox=None, particles=100000, batches=10, inactive=5,
                      mgxs_particles=MGXS_PARTICLES_DEFAULT,
                      distance_inactive=DISTANCE_INACTIVE_DEFAULT,
                      distance_active=DISTANCE_ACTIVE_DEFAULT,
                      warn_source_cut=True):
    """Build the (optionally cut) model, converted to multigroup random ray,
    with the forward source and flux tally set.

    Returns (model, source_cell, all_cells, mesh).
    """
    mat = make_material()
    geometry, source_cell, all_cells = make_geometry(
        mat, cut_bbox=cut_bbox, warn_source_cut=warn_source_cut,
    )

    model = openmc.Model()
    model.geometry = geometry
    model.materials = openmc.Materials([mat])

    model.settings.run_mode = 'fixed source'
    model.settings.source = [make_forward_source(source_cell)]
    model.settings.batches = batches
    model.settings.inactive = inactive
    model.settings.particles = particles

    energy_groups = openmc.mgxs.EnergyGroups(ENERGY_EDGES)
    model.convert_to_multigroup(
        groups=energy_groups, nparticles=mgxs_particles,
        overwrite_mgxs_library=True,
    )
    model.convert_to_random_ray()
    model.settings.random_ray['distance_inactive'] = distance_inactive
    model.settings.random_ray['distance_active'] = distance_active
    model.settings.random_ray['source_region_meshes'] = [(make_fsr_mesh(), all_cells)]
    # Report flux (cm^-2) rather than track length (cm)
    model.settings.random_ray['volume_normalized_flux_tallies'] = True
    model.settings.particles = particles

    tally, mesh = make_tally()
    model.tallies = openmc.Tallies([tally])

    return model, source_cell, all_cells, mesh


# =============================================================================
# FLUX EXTRACTION
# =============================================================================
def extract_flux(sp_path, mesh):
    """Return (flux_by_group, flux_total) from a statepoint.

    flux_by_group maps group number (1 = lowest energy) to an (nx, ny) array;
    flux_total is the sum over groups.
    """
    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='flux_mesh')
        nx, ny, nz = mesh.dimension
        values = tally.get_values(scores=['flux']).flatten().reshape(nx * ny * nz, N_GROUPS)

        flux_by_group = {}
        for g in range(1, N_GROUPS + 1):
            flux_by_group[g] = values[:, g - 1].reshape(ny, nx).T

        flux_total = sum(flux_by_group.values())
        return flux_by_group, flux_total


def extract_flux_with_std(sp_path, mesh):
    """As extract_flux, plus standard deviations.

    Returns (flux_by_group, flux_total, std_by_group, std_total); std_total
    is the quadrature sum over groups.
    """
    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='flux_mesh')
        nx, ny, nz = mesh.dimension
        mean_vals = tally.get_values(scores=['flux'], value='mean') \
            .flatten().reshape(nx * ny * nz, N_GROUPS)
        std_vals = tally.get_values(scores=['flux'], value='std_dev') \
            .flatten().reshape(nx * ny * nz, N_GROUPS)

        flux_by_group, std_by_group = {}, {}
        for g in range(1, N_GROUPS + 1):
            flux_by_group[g] = mean_vals[:, g - 1].reshape(ny, nx).T
            std_by_group[g] = std_vals[:, g - 1].reshape(ny, nx).T

        flux_total = sum(flux_by_group.values())
        std_total = np.sqrt(sum(s**2 for s in std_by_group.values()))
        return flux_by_group, flux_total, std_by_group, std_total


def std_at_position(std_array, position):
    """Same lookup as flux_at_position, for a std_dev array."""
    i, j = mesh_indices_for_position(position)
    return float(std_array[i, j])


# =============================================================================
# GEOMETRY CLASSIFICATION (for plot overlays / masking)
# =============================================================================
def point_in_region(x, y):
    if 0 <= x <= 10 and 0 <= y <= 10:
        return 'source'
    if 10 < x <= 60 and 0 <= y <= 10:
        return 'void'
    if 50 < x <= 60 and 10 < y <= 40:
        return 'void'
    if 60 < x <= 100 and 30 <= y <= 40:
        return 'void'
    return 'material'


def pos_tag(position):
    """Filesystem-safe tag for a position tuple, e.g. (55, 50) -> 'pos_55_50'."""
    x, y = position
    return f"pos_{x:g}_{y:g}".replace('.', 'p')


def pct_tag(pct):
    """Filesystem-safe tag for a threshold percentage, e.g. 0.1 -> 'thr_0p1pct'."""
    return f"thr_{pct:g}pct".replace('.', 'p')


def group_tag(g):
    """Filesystem-safe tag for an energy group number, e.g. 1 -> 'group_g1'."""
    return f"group_g{g}"


def _format_energy_ev(ev):
    """Human-readable energy value, picking eV/keV/MeV by magnitude."""
    if ev >= 1e6:
        return f"{ev / 1e6:g} MeV"
    if ev >= 1e3:
        return f"{ev / 1e3:g} keV"
    return f"{ev:g} eV"


def group_energy_label(g):
    """
    Human-readable energy range for group g, e.g. '5 MeV - 20 MeV',
    derived directly from ENERGY_EDGES (g=1 is the lowest-energy bin,
    matching the ascending convention used by extract_flux's dict keys).
    """
    lo = ENERGY_EDGES[g - 1]
    hi = ENERGY_EDGES[g]
    return f"{_format_energy_ev(lo)} - {_format_energy_ev(hi)}"


def mesh_indices_for_position(position):
    """(x, y) physical position -> (i, j) mesh cell indices, clamped to bounds."""
    x, y = position
    i = int(x / PITCH)
    j = int(y / PITCH)
    i = min(max(i, 0), NX - 1)
    j = min(max(j, 0), NY - 1)
    return i, j


def flux_at_position(flux_array, position):
    """Flux value (from a (nx, ny) array as returned by extract_flux) at (x, y)."""
    i, j = mesh_indices_for_position(position)
    return float(flux_array[i, j])


# =============================================================================
# PLOTTING HELPERS
# =============================================================================
def add_geometry_overlay(ax):
    """Draw the Kobayashi Problem 3 region boundaries on a Matplotlib axis."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0, 0), 10, 10, facecolor=(0, 1, 0, 0.3),
                            edgecolor='lime', lw=2, linestyle='--',
                            label='source (void)'))
    ax.add_patch(Rectangle((10, 0), 50, 10, fill=False, edgecolor='blue', lw=1.5))
    ax.add_patch(Rectangle((50, 10), 10, 30, fill=False, edgecolor='blue', lw=1.5))
    ax.add_patch(Rectangle((60, 30), 40, 10, fill=False, edgecolor='blue', lw=1.5))
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, Y_MAX)
    ax.set_xlabel('X (cm)')
    ax.set_ylabel('Y (cm)')


# Void duct segments as (x, y, width, height)
DUCT_RECTS_XYWH = [
    (10, 0, 50, 10),   # void_2a
    (50, 10, 10, 30),  # void_2b
    (60, 30, 40, 10),  # void_2c
]


def add_void_shading(ax):
    """Shade the duct and source regions. Call before add_geometry_overlay."""
    from matplotlib.patches import Rectangle
    for i, (x, y, w, h) in enumerate(DUCT_RECTS_XYWH):
        ax.add_patch(Rectangle(
            (x, y), w, h, facecolor='lightsteelblue', edgecolor='none',
            alpha=0.45, zorder=0,
            label=None,
        ))
    ax.add_patch(Rectangle(
        (0, 0), 10, 10, facecolor='lightsteelblue', edgecolor='none',
        alpha=0.45, zorder=0,
    ))


def add_solid_shading(ax):
    """Shade the solid material regions."""
    from matplotlib.patches import Rectangle
    for xlo, xhi, ylo, yhi in MAT_RECTS.values():
        ax.add_patch(Rectangle(
            (xlo, ylo), xhi - xlo, yhi - ylo,
            facecolor='lightgray', edgecolor='none', alpha=0.6, zorder=0,
        ))