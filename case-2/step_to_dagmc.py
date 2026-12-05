"""
STEP to DAGMC h5m converter
============================
Converts STEP files to DAGMC .h5m using cad_to_dagmc.

Usage:
    python step_to_dagmc.py -i <input_step_or_directory> -o <output_directory>
    python step_to_dagmc.py -i geometry.step -o ./dagmc --parse_step_names
    python step_to_dagmc.py -i geometry.step -o ./dagmc --material_tags mat1 mat2
"""

from cad_to_dagmc import CadToDagmc
import argparse
import os
import sys
import signal
import time
import random
import re


# Timeout
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Conversion timed out.")

signal.signal(signal.SIGALRM, timeout_handler)


# ============================================================
# STEP FILE PARSER
# ============================================================

def parse_step_material_tags(step_file_path):
    """
    Parse a STEP file to extract material tags from the assembly structure.

    Handles both SpaceClaim and paramak/CadQuery STEP formats:

    SpaceClaim: NAUO has the material name directly.
    Paramak:    NAUO has a number; real name is in PRODUCT via
                child_pd -> PDF -> PRODUCT chain.

    Automatically detects whether CadQuery merges BREP solids into
    fewer volumes and adjusts tag count accordingly.

    Returns a list of material tag strings, one per CadQuery volume.
    Returns None if parsing fails.
    """
    try:
        with open(step_file_path, 'r') as f:
            content = f.read()
    except Exception as e:
        print(f"  WARNING: Could not read STEP file: {e}")
        return None

    # Parse all entities
    entity_dict = {}
    for match in re.finditer(r'#(\d+)\s*=\s*(.+?);', content, re.DOTALL):
        eid = int(match.group(1))
        entity_dict[eid] = match.group(2).strip()

    # --- PRODUCT: eid -> name ---
    products = {}
    for eid, line in entity_dict.items():
        m = re.match(r"PRODUCT\s*\(\s*'([^']*)'", line)
        if m:
            products[eid] = m.group(1)

    # --- PDF: eid -> product_eid ---
    pdf_to_product = {}
    for eid, line in entity_dict.items():
        if 'PRODUCT_DEFINITION_FORMATION' in line:
            refs = re.findall(r'#(\d+)', line)
            for ref in refs:
                ref_id = int(ref)
                if ref_id in products:
                    pdf_to_product[eid] = ref_id
                    break

    # --- PD: eid -> product_eid (via PDF) ---
    pd_to_product = {}
    for eid, line in entity_dict.items():
        if re.match(r"PRODUCT_DEFINITION\s*\(", line):
            refs = re.findall(r'#(\d+)', line)
            for ref in refs:
                ref_id = int(ref)
                if ref_id in pdf_to_product:
                    pd_to_product[eid] = pdf_to_product[ref_id]
                    break

    # --- NAUO: get child_pd ---
    nauo_entries = []
    for eid, line in entity_dict.items():
        if 'NEXT_ASSEMBLY_USAGE_OCCURRENCE' in line:
            refs = re.findall(r'#(\d+)', line)
            if len(refs) >= 2:
                child_pd = int(refs[1])
                nauo_entries.append((eid, child_pd))

    if not nauo_entries:
        print(f"  WARNING: No NEXT_ASSEMBLY_USAGE_OCCURRENCE found")
        return None

    # --- Resolve real name for each child_pd ---
    nauo_with_names = []
    for nauo_eid, child_pd in nauo_entries:
        # Try PRODUCT chain: child_pd -> pd_to_product -> products
        real_name = None
        if child_pd in pd_to_product:
            product_eid = pd_to_product[child_pd]
            real_name = products.get(product_eid)

        # Fallback: NAUO's own name string
        if real_name is None:
            line = entity_dict[nauo_eid]
            m = re.match(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\s*\(\s*'([^']*)'", line)
            real_name = m.group(1) if m else f"unknown_{nauo_eid}"

        nauo_with_names.append((nauo_eid, real_name, child_pd))
        print(f"    NAUO #{nauo_eid}: name='{real_name}', child_pd=#{child_pd}")

    # --- PD_SHAPE: child_pd -> pd_shape_eid ---
    pd_to_pdshape = {}
    for eid, line in entity_dict.items():
        m = re.match(r"PRODUCT_DEFINITION_SHAPE\s*\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*#(\d+)\s*\)", line)
        if m:
            label1, label2 = m.group(1), m.group(2)
            pd_ref = int(m.group(3))
            if label1 in ('NONE', '') and label2 in ('NONE', ''):
                pd_to_pdshape[pd_ref] = eid

    # --- SDR: pd_shape -> shape_rep ---
    pdshape_to_rep = {}
    for eid, line in entity_dict.items():
        if re.match(r"SHAPE_DEFINITION_REPRESENTATION\s*\(", line):
            refs = [int(r) for r in re.findall(r'#(\d+)', line)]
            if len(refs) >= 2:
                pdshape_to_rep[refs[0]] = refs[1]

    # --- ADVANCED_BREP: count solids ---
    brep_solid_counts = {}
    for eid, line in entity_dict.items():
        if 'ADVANCED_BREP_SHAPE_REPRESENTATION' in line:
            tuple_match = re.search(r',\s*\(\s*(#[^)]+)\s*\)', line)
            if tuple_match:
                solid_refs = re.findall(r'#(\d+)', tuple_match.group(1))
                brep_solid_counts[eid] = len(solid_refs)
                print(f"    BREP #{eid}: {len(solid_refs)} solid(s)")

    def find_brep_for_rep(rep_eid):
        if rep_eid in brep_solid_counts:
            return rep_eid
        for offset in range(1, 6):
            candidate = rep_eid + offset
            if candidate in brep_solid_counts:
                return candidate
        return None

    # --- Chain: NAUO -> child_pd -> PD_SHAPE -> SDR -> BREP ---
    component_materials = []

    for nauo_eid, name, child_pd in sorted(nauo_with_names, key=lambda x: x[0]):
        if child_pd not in pd_to_pdshape:
            print(f"    WARNING: child PD #{child_pd} has no matching PD_SHAPE")
            continue

        pdshape_eid = pd_to_pdshape[child_pd]
        if pdshape_eid not in pdshape_to_rep:
            print(f"    WARNING: PD_SHAPE #{pdshape_eid} has no SDR link")
            continue

        rep_eid = pdshape_to_rep[pdshape_eid]
        brep_eid = find_brep_for_rep(rep_eid)
        if brep_eid is None:
            print(f"    WARNING: No ADVANCED_BREP found near #{rep_eid}")
            continue

        count = brep_solid_counts[brep_eid]
        component_materials.append((brep_eid, name, count))

    if not component_materials:
        print(f"  WARNING: STEP parser found no material-solid mappings")
        return None

    component_materials.sort(key=lambda x: x[0])

    # --- Match CadQuery volume count ---
    try:
        import cadquery as cq
        shape = cq.importers.importStep(step_file_path)
        cq_vol_count = len(shape.val().Solids())
    except Exception as e:
        print(f"  WARNING: Could not count CadQuery volumes: {e}")
        cq_vol_count = None

    total_brep_solids = sum(c for _, _, c in component_materials)
    n_components = len(component_materials)

    print(f"\n  STEP components: {n_components}")
    print(f"  Total BREP solids: {total_brep_solids}")
    if cq_vol_count is not None:
        print(f"  CadQuery volumes: {cq_vol_count}")

    # Decide tag strategy
    if cq_vol_count is not None and cq_vol_count == n_components:
        # CadQuery merges solids per component
        print(f"  Strategy: 1 tag per component (CadQuery merged solids)")
        tags = []
        print(f"  STEP material mapping:")
        for brep_eid, mat_name, count in component_materials:
            print(f"    BREP #{brep_eid}: '{mat_name}' ({count} BREP solids -> 1 CQ volume)")
            tags.append(mat_name)
    elif cq_vol_count is not None and cq_vol_count == total_brep_solids:
        # One tag per BREP solid
        print(f"  Strategy: 1 tag per BREP solid")
        tags = []
        print(f"  STEP material mapping:")
        for brep_eid, mat_name, count in component_materials:
            print(f"    BREP #{brep_eid}: '{mat_name}' x {count} solid(s)")
            tags.extend([mat_name] * count)
    else:
        # Fallback
        print(f"  WARNING: Could not determine strategy, using 1 tag per BREP solid")
        tags = []
        for brep_eid, mat_name, count in component_materials:
            print(f"    BREP #{brep_eid}: '{mat_name}' x {count} solid(s)")
            tags.extend([mat_name] * count)

    print(f"  Total material tags: {len(tags)}")
    return tags


# ============================================================
# HELPERS
# ============================================================

def collect_step_file_paths(directory):
    files = os.listdir(directory)
    stepformats = [".STEP", ".step", ".STP", ".stp"]
    return [os.path.join(directory, file) for file in files if file.endswith(tuple(stepformats))]


def parse_input_mode(step_input_path):
    stepformats = [".STEP", ".step", ".STP", ".stp"]
    if os.path.isdir(step_input_path):
        print('Directory conversion - checking for STEP files...')
        step_file_paths = collect_step_file_paths(step_input_path)
        if step_file_paths:
            print('Found', str(len(step_file_paths)), 'STEP files - starting conversion...')
            return step_file_paths
        else:
            sys.exit('No STEP files found!')
    elif os.path.isfile(step_input_path):
        if step_input_path.endswith(tuple(stepformats)):
            print('Single conversion - starting conversion...')
            return [step_input_path]
        else:
            sys.exit('Input path specified is not a STEP file!')
    else:
        sys.exit('Input path does not exist!')


def get_object_title_from_path(input_file_path):
    return os.path.basename(input_file_path).split('.')[0]


def make_output_path(output_dir, input_file_path, suffix=""):
    geometry_object_name = get_object_title_from_path(input_file_path)
    if suffix:
        geometry_object_name = f"{geometry_object_name}{suffix}"
    out_dir = os.path.join(output_dir, geometry_object_name)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "dagmc.h5m")

def conversion_already_done(output_h5m_path):
    return os.path.exists(output_h5m_path)


def count_volumes_in_step(step_file_path):
    try:
        import cadquery as cq
        shape = cq.importers.importStep(step_file_path)
        return len(shape.val().Solids())
    except Exception as e:
        print(f"  WARNING: Could not count volumes: {e}")
        return None


def resolve_material_tags(step_file_path, material_tags_arg, use_assembly_names,
                          use_assembly_materials, parse_step_names):
    if use_assembly_names:
        return "assembly_names"
    if use_assembly_materials:
        return "assembly_materials"
    if material_tags_arg:
        return material_tags_arg
    if parse_step_names:
        tags = parse_step_material_tags(step_file_path)
        if tags:
            return tags
        print(f"  WARNING: STEP name parsing failed, falling back to generic tags")

    num_vols = count_volumes_in_step(step_file_path)
    if num_vols is None or num_vols == 0:
        print(f"  WARNING: Could not determine volume count, using ['mat1'] as fallback")
        return ["mat1"]

    tags = [f"mat{i+1}" for i in range(num_vols)]
    print(f"  Auto-assigned {num_vols} material tag(s): {tags}")
    return tags


def run_dagmc_conversion(step_file_path, output_h5m_path, material_tags,
                         scale_factor=1.0, max_mesh_size=None, min_mesh_size=None,
                         meshing_backend="gmsh", imprint=True, mesh_algorithm=None):
    model = CadToDagmc()
    model.add_stp_file(
        filename=step_file_path,
        material_tags=material_tags,
        scale_factor=scale_factor,
    )

    export_kwargs = {"filename": output_h5m_path, "imprint": imprint}
    if max_mesh_size is not None:
        export_kwargs["max_mesh_size"] = max_mesh_size
    if min_mesh_size is not None:
        export_kwargs["min_mesh_size"] = min_mesh_size
    if meshing_backend is not None:
        export_kwargs["meshing_backend"] = meshing_backend
    if mesh_algorithm is not None:
        export_kwargs["mesh_algorithm"] = mesh_algorithm

    model.export_dagmc_h5m_file(**export_kwargs)

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="STEP to DAGMC h5m",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", action="store")
    parser.add_argument("-o", "--output", action="store")
    parser.add_argument("--shuffle_input", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--material_tags", nargs="+", default=None)
    parser.add_argument("--use_assembly_names", action="store_true", default=False)
    parser.add_argument("--use_assembly_materials", action="store_true", default=False)
    parser.add_argument("--parse_step_names", action="store_true", default=False)
    parser.add_argument("--scale_factor", type=float, default=1.0)
    parser.add_argument("--max_mesh_size", type=float, default=None)
    parser.add_argument("--min_mesh_size", type=float, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--meshing_backend", type=str, default="gmsh",
                        help="Meshing backend: 'gmsh', 'cadquery' (default: gmsh)")
    parser.add_argument("--no_imprint", action="store_true", default=False)
    parser.add_argument("--mesh_algorithm", type=int, default=None,
                    help="GMSH mesh algorithm (1=MeshAdapt, 2=Auto, 5=Delaunay, 6=Frontal-Delaunay)")
    parser.add_argument("--graveyard_as_void", action="store_true", default=False,
                    help="Retag any 'graveyard' material tag as 'void' so the "
                         "exported h5m has no DAGMC graveyard (transmissive "
                         "surfaces; rely on a CSG box for the boundary).")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output

    if input_path is None:
        sys.exit('No input specified!')
    if output_path is None:
        output_path = '../output/dagmc'

    step_input_file_list = parse_input_mode(input_path)

    if args.shuffle_input:
        random.shuffle(step_input_file_list)

    failed_files = []
    problematic_files = []
    skipped_files = []

    for step_input_file_path in step_input_file_list:
        title = get_object_title_from_path(step_input_file_path)
        suffix = "_void" if args.graveyard_as_void else ""
        output_h5m_path = make_output_path(output_path, step_input_file_path, suffix)
        if conversion_already_done(output_h5m_path):
            print(f"Skipping file: {title} (conversion already exists)")
            skipped_files.append(title)
            continue

        try:
            print(f"Processing file: {title}")
            signal.alarm(args.timeout)

            material_tags = resolve_material_tags(
                step_input_file_path,
                args.material_tags,
                args.use_assembly_names,
                args.use_assembly_materials,
                args.parse_step_names,
            )
            if args.graveyard_as_void:
                if isinstance(material_tags, list):
                    n = sum(1 for t in material_tags if t.lower() == "graveyard")
                    material_tags = ["void" if t.lower() == "graveyard" else t
                                     for t in material_tags]
                    print(f"  --graveyard_as_void: retagged {n} graveyard tag(s) -> void")
                    if n == 0:
                        print("  WARNING: no 'graveyard' tag found to retag")
                else:
                    print("  WARNING: --graveyard_as_void needs a tag list "
                          "(--parse_step_names or --material_tags), skipping")
            start_time = time.time()
            print(f"  Starting DAGMC conversion at {time.strftime('%H:%M:%S')}")

            run_dagmc_conversion(
                step_file_path=step_input_file_path,
                output_h5m_path=output_h5m_path,
                material_tags=material_tags,
                scale_factor=args.scale_factor,
                max_mesh_size=args.max_mesh_size,
                min_mesh_size=args.min_mesh_size,
                meshing_backend=args.meshing_backend,
                imprint=not args.no_imprint,
                mesh_algorithm=args.mesh_algorithm,
            )

            end_time = time.time()
            signal.alarm(0)
            print(f"  Completed at {time.strftime('%H:%M:%S')} ({end_time - start_time:.2f}s)")
            print(f"  Saved to {output_h5m_path}")

        except TimeoutException:
            print(f"  Timeout error for file {title}. Skipping.")
            failed_files.append(title)
        except Exception as e:
            signal.alarm(0)
            error_msg = str(e)
            if "no solid selected to translate" in error_msg.lower():
                print(f"  File {title} skipped: no solids found.")
                problematic_files.append(title)
            else:
                print(f"  Error processing file {title}: {e}")
                failed_files.append(title)

    # Summary
    print("\n" + "=" * 60)
    print("DAGMC CONVERSION SUMMARY")
    print("=" * 60)

    total = len(step_input_file_list)
    succeeded = total - len(failed_files) - len(problematic_files) - len(skipped_files)
    print(f"  Total files  : {total}")
    print(f"  Succeeded    : {succeeded}")
    print(f"  Skipped      : {len(skipped_files)}")
    print(f"  Problematic  : {len(problematic_files)}")
    print(f"  Failed       : {len(failed_files)}")

    if skipped_files:
        print("\nSkipped (already converted):")
        for f in skipped_files:
            print(f"  - {f}")
    if problematic_files:
        print("\nProblematic (no solids / unsupported geometry):")
        for f in problematic_files:
            print(f"  - {f}")
    if failed_files:
        print("\nFailed:")
        for f in failed_files:
            print(f"  - {f}")
        print("\nConversion completed with errors.")
    else:
        print("\nConversion completed successfully for all files.")