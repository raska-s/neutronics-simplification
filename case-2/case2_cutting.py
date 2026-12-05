"""
Case 2 (two-storey building): threshold and bounding-box cut
============================================================
Intersects each solid with the axis-aligned bounding box of the region where
the contributon field is at least --min_threshold of its maximum. Solids
outside the box are dropped; names are preserved (read via XCAF).

--min_threshold is a fraction: 0.001, 0.01 and 0.1 give p = 0.1, 1 and 10 %.

Usage
-----
  python case2_cutting.py --vti results/base/plots/bedroom2/contributon.vti \
      --step parametric_house_v3.stp --min_threshold 0.01 \
      --out step/cut/bedroom2_bbox_1percent.step

  # list solid names in the STEP file without cutting
  python case2_cutting.py --step parametric_house_v3.stp --list_names
"""
import argparse
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLImageDataReader
import cadquery as cq
import re
import time

# ============================================================
# LOAD VTI
# ============================================================
def load_vti(vti_path):
    reader = vtkXMLImageDataReader()
    reader.SetFileName(vti_path)
    reader.Update()
    image = reader.GetOutput()
    point_data = image.GetCellData()
    contrib = point_data.GetArray("contributon_normalized")
    if contrib is None:
        raise ValueError("Array 'contributon_normalized' not found in VTI")
    n_cells = contrib.GetNumberOfTuples()
    contrib_np = np.array([contrib.GetValue(i) for i in range(n_cells)])
    dims = image.GetDimensions()
    origin = image.GetOrigin()
    spacing = image.GetSpacing()
    return contrib_np, dims, origin, spacing

# ============================================================
# AABB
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
    box = box.translate((x_min + dx / 2, y_min + dy / 2, z_min + dz / 2))
    return box

def intersect_geometry_bbox(named_solids, bbox_cq):
    """named_solids: list of (cq.Shape, name). No graveyard: solids with an
    empty intersection are simply dropped."""
    print(f"  Processing {len(named_solids)} solids")
    result_solids = []
    for solid, name in named_solids:
        solid_cq = cq.Workplane().add(solid)
        try:
            intersected = solid_cq.intersect(bbox_cq)
            if intersected.val().isNull():
                print(f"  Dropping {name} (empty intersection, no material outside bbox)")
                continue
            result_solids.append((intersected.val(), name))
            print(f"  Kept: {name}")
        except Exception as e:
            print(f"  Skipping {name} ({e})")
            continue
    if not result_solids:
        raise ValueError("No solids remain after intersection")
    return result_solids

# ============================================================
# NAME READING (XCAF)
# ============================================================
_BOILERPLATE_NAME_RE = re.compile(r"open cascade|step translator", re.IGNORECASE)

def get_solid_names_from_step(step_path):
    """Fallback: match PRODUCT() names to solids by order."""
    with open(step_path, 'r') as f:
        content = f.read()
    matches = re.findall(r"PRODUCT\('([^']+)','[^']*','[^']*'", content)
    names = []
    for m in matches:
        if not m.strip() or _BOILERPLATE_NAME_RE.search(m):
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
        print("  Falling back to regex PRODUCT-name matching by position — "
              "this can mislabel or miss names in assemblies.")
        geom_cq = cq.importers.importStep(step_path)
        solids = geom_cq.val().Solids()
        names = get_solid_names_from_step(step_path)
        return [(s, names[i] if i < len(names) else f"solid_{i}")
                for i, s in enumerate(solids)]

# ============================================================
# EXPORT (name-preserving)
# ============================================================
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
    matched_names = [name_map[id(s)] for s in exported_solids]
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
    print("  Names patched.")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Case 2 house — threshold + AABB cut (bbox only, no graveyard)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vti", default=None, help="Path to contributon.vti")
    parser.add_argument("--step", required=True, help="Path to geometry.step")
    parser.add_argument("--min_threshold", type=float, default=None,
                        help="Min contributon threshold as a fraction of max "
                             "(0.001=0.1%%, 0.01=1%%, 0.1=10%%). Not required with --list_names.")
    parser.add_argument("--max_threshold", type=float, default=1.0)
    parser.add_argument("--out", default=None, help="Output STEP file")
    parser.add_argument("--list_names", action="store_true", default=False)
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
        args.out = f"geometry_bbox_min{args.min_threshold}.step"

    print(f"Loading VTI: {args.vti}")
    t0 = time.time()
    contrib_np, dims, origin, spacing = load_vti(args.vti)
    print(f"  took {time.time()-t0:.2f}s")

    print(f"Loading STEP: {args.step}")
    t0 = time.time()
    named_solids = get_named_solids(args.step)
    print(f"  took {time.time()-t0:.2f}s")

    print("Computing AABB...")
    t0 = time.time()
    bbox = compute_aabb(contrib_np, dims, origin, spacing, args.min_threshold, args.max_threshold)
    print(f"  took {time.time()-t0:.2f}s")

    print("Intersecting geometry (bbox, no graveyard)...")
    t0 = time.time()
    bbox_cq = create_box(bbox)
    result_solids = intersect_geometry_bbox(named_solids, bbox_cq)
    print(f"  took {time.time()-t0:.2f}s")

    print(f"Writing output: {args.out}")
    t0 = time.time()
    export_step_with_names(result_solids, args.out)
    print(f"  took {time.time()-t0:.2f}s")
    print("Done!")
