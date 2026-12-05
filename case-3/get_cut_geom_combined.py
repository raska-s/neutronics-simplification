"""
Cut STEP geometry using the contributon field
=============================================
Methods:
  bbox  - intersect each solid with the axis-aligned bounding box of the
          voxels at or above the threshold (used in the paper)
  voxel - per-voxel intersection

By default a 'graveyard' solid covering the removed region is also written;
--no_graveyard leaves it out. --scale rescales the mesh coordinates to the
STEP units (e.g. --scale 10 for a cm mesh and a mm STEP file). Solid names
are read via XCAF and preserved.

Usage:
    python get_cut_geom_combined.py --vti contributon.vti --step geometry.step --min_threshold 0.1 --method bbox
    python get_cut_geom_combined.py --vti contributon.vti --step geometry.step --min_threshold 0.1 --method voxel --scale 10

    # Check what solid names are actually in the STEP file
    python get_cut_geom_combined.py --step geometry.step --list_names
"""
import argparse
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLImageDataReader
import cadquery as cq
import re
from multiprocessing import Pool
import os
import tempfile
import time

# ============================================================
# LOAD VTI
# ============================================================
def load_vti(vti_path, scale=1.0):
    reader = vtkXMLImageDataReader()
    reader.SetFileName(vti_path)
    reader.Update()
    image = reader.GetOutput()
    point_data = image.GetCellData()
    contrib = point_data.GetArray("contributon_flux_normalized")
    if contrib is None:
        raise ValueError("Array 'contributon_normalized' not found in VTI")
    n_cells = contrib.GetNumberOfTuples()
    contrib_np = np.array([contrib.GetValue(i) for i in range(n_cells)])
    dims = image.GetDimensions()
    origin = image.GetOrigin()
    spacing = image.GetSpacing()
    if scale != 1.0:
        origin = tuple(o * scale for o in origin)
        spacing = tuple(s * scale for s in spacing)
        print(f"  Applied scale factor {scale}: origin={origin}, spacing={spacing}")
    return image, contrib_np, dims, origin, spacing

# ============================================================
# BBOX METHOD
# ============================================================
def compute_aabb(contrib_np, dims, origin, spacing, min_threshold, max_threshold):
    mask = (contrib_np >= min_threshold) & (contrib_np <= max_threshold)
    cell_indices = np.where(mask)[0]
    if len(cell_indices) == 0:
        raise ValueError(f"No cells in range [{min_threshold}, {max_threshold}]")
    print(f"Found {len(cell_indices)} cells in range [{min_threshold}, {max_threshold}]")
    nx, ny, nz = dims[0] - 1, dims[1] - 1, dims[2] - 1
    coords = np.unravel_index(cell_indices, (nx, ny, nz), order='F')
    i_min, i_max = coords[0].min(), coords[0].max()
    j_min, j_max = coords[1].min(), coords[1].max()
    k_min, k_max = coords[2].min(), coords[2].max()
    x_min = origin[0] + i_min * spacing[0]
    x_max = origin[0] + (i_max + 1) * spacing[0]
    y_min = origin[1] + j_min * spacing[1]
    y_max = origin[1] + (j_max + 1) * spacing[1]
    z_min = origin[2] + k_min * spacing[2]
    z_max = origin[2] + (k_max + 1) * spacing[2]
    bbox = (x_min, y_min, z_min, x_max, y_max, z_max)
    print(f"AABB: ({x_min:.2f}, {y_min:.2f}, {z_min:.2f}) to ({x_max:.2f}, {y_max:.2f}, {z_max:.2f})")
    return bbox

def create_box(bbox):
    x_min, y_min, z_min, x_max, y_max, z_max = bbox
    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min
    box = cq.Workplane().box(dx, dy, dz)
    box = box.translate((x_min + dx/2, y_min + dy/2, z_min + dz/2))
    return box

def intersect_geometry_bbox(named_solids, bbox_cq):
    """named_solids: list of (cq.Shape, name)."""
    print(f"  Processing {len(named_solids)} solids")
    result_solids = []
    graveyard_pieces = []
    for solid, name in named_solids:
        solid_cq = cq.Workplane().add(solid)
        try:
            intersected = solid_cq.intersect(bbox_cq)
            if intersected.val().isNull():
                print(f"  Skipping {name} (empty intersection)")
                # whole solid becomes graveyard
                graveyard_pieces.append(solid)
                continue
            result_solids.append((intersected.val(), name))
            print(f"  Kept: {name}")
            # graveyard = original - intersected
            try:
                grave = solid_cq.cut(bbox_cq)
                if not grave.val().isNull():
                    graveyard_pieces.append(grave.val())
            except Exception:
                pass
        except Exception as e:
            print(f"  Skipping {name} ({e})")
            graveyard_pieces.append(solid)
            continue
    if not result_solids:
        raise ValueError("No solids remain after intersection")
    return result_solids, graveyard_pieces

# ============================================================
# VOXEL METHOD
# ============================================================
def compute_voxel_boxes(contrib_np, dims, origin, spacing, min_threshold, max_threshold):
    mask = (contrib_np >= min_threshold) & (contrib_np <= max_threshold)
    cell_indices = np.where(mask)[0]
    if len(cell_indices) == 0:
        raise ValueError(f"No cells in range [{min_threshold}, {max_threshold}]")
    print(f"Found {len(cell_indices)} cells in range [{min_threshold}, {max_threshold}]")
    nx, ny, nz = dims[0] - 1, dims[1] - 1, dims[2] - 1
    coords = np.unravel_index(cell_indices, (nx, ny, nz), order='F')
    boxes = []
    for idx in range(len(cell_indices)):
        i, j, k = coords[0][idx], coords[1][idx], coords[2][idx]
        x_min = origin[0] + i * spacing[0]
        x_max = origin[0] + (i + 1) * spacing[0]
        y_min = origin[1] + j * spacing[1]
        y_max = origin[1] + (j + 1) * spacing[1]
        z_min = origin[2] + k * spacing[2]
        z_max = origin[2] + (k + 1) * spacing[2]
        boxes.append((x_min, y_min, z_min, x_max, y_max, z_max))
    return boxes

def merge_adjacent_voxels(boxes, spacing):
    if not boxes:
        return []
    origin_x = min(b[0] for b in boxes)
    origin_y = min(b[1] for b in boxes)
    origin_z = min(b[2] for b in boxes)
    sx, sy, sz = spacing
    def to_grid(box):
        return (
            int(round((box[0] - origin_x) / sx)),
            int(round((box[1] - origin_y) / sy)),
            int(round((box[2] - origin_z) / sz)),
        )
    grid_set = set(to_grid(b) for b in boxes)
    visited = set()
    components = []
    for start in grid_set:
        if start in visited:
            continue
        component = []
        queue = [start]
        while queue:
            cell = queue.pop()
            if cell in visited:
                continue
            visited.add(cell)
            component.append(cell)
            i, j, k = cell
            for di, dj, dk in [
                (1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)
            ]:
                nb = (i+di, j+dj, k+dk)
                if nb in grid_set and nb not in visited:
                    queue.append(nb)
        components.append(component)
    print(f"  Merged {len(boxes)} voxels into {len(components)} connected components")
    merged_boxes = []
    for component in components:
        voxel_solids = []
        for c in component:
            x0 = origin_x + c[0] * sx
            y0 = origin_y + c[1] * sy
            z0 = origin_z + c[2] * sz
            voxel_solids.append((float(x0), float(y0), float(z0),
                                  float(x0 + sx), float(y0 + sy), float(z0 + sz)))
        merged_boxes.append(voxel_solids)
    return merged_boxes

def process_solid_voxel(args):
    solid, name, component_groups, spacing, tmp_dir = args
    t_total = time.time()
    solid_cq = cq.Workplane().add(solid)
    bb = solid_cq.val().BoundingBox()
    fragments = []
    component_solids_built = []  # for graveyard computation
    for g_idx, group in enumerate(component_groups):
        filtered = [
            vbox for vbox in group
            if vbox[3] >= bb.xmin and vbox[0] <= bb.xmax
            and vbox[4] >= bb.ymin and vbox[1] <= bb.ymax
            and vbox[5] >= bb.zmin and vbox[2] <= bb.zmax
        ]
        print(f"  [{name}] group {g_idx} size={len(group)} -> filtered={len(filtered)}")
        if not filtered:
            continue
        t_union = time.time()
        component_solid = create_box(filtered[0])
        for vbox in filtered[1:]:
            try:
                component_solid = component_solid.union(create_box(vbox))
            except Exception:
                continue
        t_union = time.time() - t_union
        component_solids_built.append(component_solid)
        try:
            intersected = solid_cq.intersect(component_solid)
            val = intersected.val()
            if val is not None and not val.isNull():
                fragments.append(val)
        except Exception:
            pass
        print(f"  [{name}] union={t_union:.2f}s")

    if not fragments:
        print(f"  [{name}] no fragments | total={time.time()-t_total:.2f}s")
        # whole solid is graveyard
        grave_path = os.path.join(tmp_dir, name + "_grave.step")
        solid_cq.export(grave_path)
        return name, None, grave_path

    unioned = cq.Workplane().add(fragments[0])
    for frag in fragments[1:]:
        try:
            unioned = unioned.union(cq.Workplane().add(frag))
        except Exception:
            continue

    tmp_path = os.path.join(tmp_dir, name + ".step")
    unioned.export(tmp_path)

    # graveyard = original - kept
    grave_path = None
    try:
        grave = solid_cq.cut(unioned)
        if not grave.val().isNull():
            grave_path = os.path.join(tmp_dir, name + "_grave.step")
            grave.export(grave_path)
    except Exception:
        pass

    print(f"  [{name}] total={time.time()-t_total:.2f}s")
    return name, tmp_path, grave_path

def intersect_geometry_voxels(named_solids, voxel_boxes, spacing):
    print("  Processing " + str(len(named_solids)) + " solids")
    print("  Processing " + str(len(voxel_boxes)) + " voxel boxes per solid...")
    t_merge = time.time()
    component_groups = merge_adjacent_voxels(voxel_boxes, spacing)
    print("  merge_adjacent_voxels took " + str(round(time.time() - t_merge, 2)) + "s")
    print("  Using " + str(len(component_groups)) + " component groups for intersection")
    tmp_dir = tempfile.mkdtemp()
    n_workers = min(len(named_solids), os.cpu_count())
    print("  Using " + str(n_workers) + " parallel workers")
    args = [(solid, name, component_groups, spacing, tmp_dir)
            for solid, name in named_solids]
    t_pool = time.time()
    with Pool(n_workers) as pool:
        results = pool.map(process_solid_voxel, args)
    print("  Pool total time: " + str(round(time.time() - t_pool, 2)) + "s")
    result_solids = []
    graveyard_pieces = []
    for name, tmp_path, grave_path in results:
        if tmp_path is None:
            print("  Skipping " + name + " (no overlap)")
        else:
            print("  Kept: " + name)
            loaded = cq.importers.importStep(tmp_path)
            result_solids.append((loaded.val(), name))
            os.remove(tmp_path)
        if grave_path is not None and os.path.exists(grave_path):
            loaded_grave = cq.importers.importStep(grave_path)
            for s in loaded_grave.val().Solids():
                graveyard_pieces.append(s)
            os.remove(grave_path)
    os.rmdir(tmp_dir)
    if not result_solids:
        raise ValueError("No solids remain after voxel intersection")
    return result_solids, graveyard_pieces

# ============================================================
# NAME READING
# ============================================================
# Placeholder names written by the STEP exporter for unnamed solids
_BOILERPLATE_NAME_RE = re.compile(r"open cascade|step translator", re.IGNORECASE)

def get_solid_names_from_step(step_path):
    """Fallback: read PRODUCT() names, matched to solids by order."""
    with open(step_path, 'r') as f:
        content = f.read()
    matches = re.findall(r"PRODUCT\('([^']+)','[^']*','[^']*'", content)
    names = []
    for m in matches:
        if not m.strip():
            continue
        if _BOILERPLATE_NAME_RE.search(m):
            continue
        names.append(m)
    return names


def _read_named_solids_xcaf(step_path):
    """Read (cq.Shape, name) pairs for every solid via XCAF."""
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TDF import TDF_LabelSequence
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TopoDS import TopoDS
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.XCAFApp import XCAFApp_Application

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    app.InitDocument(doc)

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(step_path)
    if status != IFSelect_RetDone:
        raise ValueError(f"STEPCAFControl_Reader failed to read {step_path}")
    reader.Transfer(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def label_name(label):
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return attr.Get().ToExtString()
        return None

    results = []

    def explode_to_solids(shape, name):
        explorer = TopExp_Explorer(shape, TopAbs_SOLID)
        while explorer.More():
            solid = TopoDS.Solid_s(explorer.Current())
            results.append((cq.Shape.cast(solid), name))
            explorer.Next()

    def walk(label, inherited_name=None):
        name = label_name(label) or inherited_name
        if shape_tool.IsAssembly_s(label):
            sub_labels = TDF_LabelSequence()
            shape_tool.GetComponents_s(label, sub_labels)
            for i in range(1, sub_labels.Length() + 1):
                walk(sub_labels.Value(i), name)
        else:
            shape = shape_tool.GetShape_s(label)
            if shape is not None and not shape.IsNull():
                explode_to_solids(shape, name or "unnamed")

    top_labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(top_labels)
    for i in range(1, top_labels.Length() + 1):
        walk(top_labels.Value(i))

    if not results:
        raise ValueError("XCAF read produced no solids")

    return results


def get_named_solids(step_path):
    """XCAF name reading, with a positional fallback."""
    try:
        named_solids = _read_named_solids_xcaf(step_path)
        print(f"  Read {len(named_solids)} named solids via XCAF")
        return named_solids
    except Exception as e:
        print(f"  WARNING: XCAF name reading failed ({e})")
        print(f"  Falling back to regex PRODUCT-name matching by position — "
              f"this can mislabel or miss names in assemblies. Fix the XCAF "
              f"path above before trusting names in the output.")
        geom_cq = cq.importers.importStep(step_path)
        solids = geom_cq.val().Solids()
        names = get_solid_names_from_step(step_path)
        return [(s, names[i] if i < len(names) else f"solid_{i}")
                for i, s in enumerate(solids)]

def build_graveyard_solid(graveyard_pieces):
    if not graveyard_pieces:
        return None
    print(f"  Building graveyard from {len(graveyard_pieces)} pieces...")
    graveyard = cq.Workplane().add(graveyard_pieces[0])
    for piece in graveyard_pieces[1:]:
        try:
            graveyard = graveyard.union(cq.Workplane().add(piece))
        except Exception:
            continue
    return graveyard.val()

def export_step_with_names(result_solids, out_path):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    combined = cq.Workplane().add(result_solids[0][0])
    for solid, name in result_solids[1:]:
        combined = combined.add(solid)
    combined.export(out_path)
    print(f"  Exported {len(result_solids)} solids, patching names...")
    exported = cq.importers.importStep(out_path)
    exported_solids = exported.val().Solids()
    print(f"  Re-imported {len(exported_solids)} solids from output")
    name_map = {}
    for exp_solid in exported_solids:
        exp_vol = exp_solid.Volume()
        best_name = "unknown"
        best_ratio = 0
        for orig_solid, orig_name in result_solids:
            try:
                common = BRepAlgoAPI_Common(exp_solid.wrapped, orig_solid.wrapped)
                common.Build()
                if common.IsDone():
                    common_shape = cq.Shape(common.Shape())
                    if not common_shape.isNull():
                        common_vol = common_shape.Volume()
                        ratio = common_vol / exp_vol if exp_vol > 0 else 0
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_name = orig_name
            except Exception:
                continue
        name_map[id(exp_solid)] = best_name
        print(f"  Matched exported solid (vol={exp_vol:.2f}) -> {best_name} (overlap={best_ratio:.3f})")
    with open(out_path, 'r') as f:
        content = f.read()
    matches = list(re.finditer(
        r"(^#\d+ = PRODUCT\(')([^']*)(',\s*\n?\s*')([^']*)'",
        content, re.MULTILINE
    ))
    print(f"  Found {len(matches)} PRODUCT entries")
    matched_names = [name_map[id(s)] for s in exported_solids]
    for i, (match, name) in enumerate(zip(matches[1:], matched_names), start=1):
        print(f"  PRODUCT {i}: file='{match.group(2)}' -> mapped='{name}'")
    for i, match in reversed(list(enumerate(matches))):
        if i == 0:
            continue
        if i - 1 < len(matched_names):
            name = matched_names[i - 1]
            content = (
                content[:match.start(2)] + name +
                content[match.end(2):match.start(4)] + name +
                content[match.end(4):]
            )
    with open(out_path, 'w') as f:
        f.write(content)
    print(f"  Names patched.")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cut STEP geometry based on contributon field",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vti", default=None, help="Path to contributon.vti")
    parser.add_argument("--step", required=True, help="Path to geometry.step")
    parser.add_argument("--min_threshold", type=float, default=None,
                        help="Min contributon threshold (0-1, e.g. 0.1 for 10%%) "
                             "(not required with --list_names)")
    parser.add_argument("--max_threshold", type=float, default=1.0,
                        help="Max contributon threshold (0-1, default 1.0)")
    parser.add_argument("--method", type=str, default="bbox", choices=["bbox", "voxel"],
                        help="Cutting method: bbox (fast AABB) or voxel (per-cell)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Scale factor applied to the VTI mesh coordinates "
                             "(origin & spacing) before cutting, to align it with "
                             "the STEP file's coordinate system. E.g. if the "
                             "neutronics mesh was built at 1/10 scale relative to "
                             "the real CAD model, pass --scale 10.")
    parser.add_argument("--out", default=None, help="Output STEP file")
    parser.add_argument("--no_graveyard", action="store_true", default=False,
                        help="Skip graveyard solid generation")
    parser.add_argument("--list_names", action="store_true", default=False,
                        help="List the solid names found in --step and exit "
                             "(no --vti/--min_threshold needed)")
    args = parser.parse_args()

    if args.list_names:
        print(f"Reading STEP: {args.step}")
        named_solids = get_named_solids(args.step)
        print(f"Found {len(named_solids)} solids:")
        for i, (solid, name) in enumerate(named_solids):
            print(f"  [{i}] {name}")
        raise SystemExit(0)

    if args.vti is None or args.min_threshold is None:
        parser.error("--vti and --min_threshold are required unless --list_names is given")

    if args.out is None:
        args.out = f"geometry_{args.method}_min{args.min_threshold}.step"

    print(f"Loading VTI: {args.vti}")
    t0 = time.time()
    image, contrib_np, dims, origin, spacing = load_vti(args.vti, scale=args.scale)
    print(f"  load_vti took {time.time()-t0:.2f}s")

    print(f"Loading STEP: {args.step}")
    t0 = time.time()
    named_solids = get_named_solids(args.step)
    print(f"  get_named_solids took {time.time()-t0:.2f}s")

    if args.method == "bbox":
        print(f"Computing AABB...")
        t0 = time.time()
        bbox = compute_aabb(contrib_np, dims, origin, spacing,
                            args.min_threshold, args.max_threshold)
        print(f"  compute_aabb took {time.time()-t0:.2f}s")
        print(f"Intersecting geometry (bbox method)...")
        t0 = time.time()
        bbox_cq = create_box(bbox)
        result_solids, graveyard_pieces = intersect_geometry_bbox(named_solids, bbox_cq)
        print(f"  intersect took {time.time()-t0:.2f}s")
    else:
        print(f"Computing voxel boxes...")
        t0 = time.time()
        voxel_boxes = compute_voxel_boxes(contrib_np, dims, origin, spacing,
                                          args.min_threshold, args.max_threshold)
        print(f"  compute_voxel_boxes took {time.time()-t0:.2f}s")
        print(f"Intersecting geometry (voxel method)...")
        t0 = time.time()
        result_solids, graveyard_pieces = intersect_geometry_voxels(
            named_solids, voxel_boxes, spacing)
        print(f"  intersect_geometry_voxels took {time.time()-t0:.2f}s")

    # Add graveyard solid
    if not args.no_graveyard and graveyard_pieces:
        print(f"Building graveyard solid...")
        t0 = time.time()
        graveyard_solid = build_graveyard_solid(graveyard_pieces)
        if graveyard_solid is not None:
            result_solids.append((graveyard_solid, 'Graveyard'))
            print(f"  Graveyard added ({time.time()-t0:.2f}s)")
    elif args.no_graveyard:
        print(f"Skipping graveyard (--no_graveyard)")
    else:
        print(f"No graveyard pieces found")

    print(f"Writing output: {args.out}")
    t0 = time.time()
    export_step_with_names(result_solids, args.out)
    print(f"  export_step_with_names took {time.time()-t0:.2f}s")
    print("Done!")