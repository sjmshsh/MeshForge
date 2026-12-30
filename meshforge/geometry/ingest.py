"""Static multi-format conversion and Blender entry point for geometry jobs.

File axes are handled by Blender's format-specific importers. The canonical
Blender frame is Z-up, grounded and radius one, exported as glTF Y-up.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_FORMATS = {"glb", "gltf", "obj", "fbx", "ply", "stl", "usd", "usda", "usdc", "usdz"}


def source_format(path: str | Path) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    if ext not in _FORMATS:
        raise ValueError(f"Unsupported mesh format: {ext!r}")
    return "usd" if ext.startswith("usd") else ext


def ingest_mesh(path: str | Path, output_dir: str | Path, **config) -> dict:
    """Convert a static asset into a new per-job directory and return its metrics."""
    from meshforge.contracts import AssetRecord
    from meshforge.geometry import IngestOp

    record = AssetRecord(asset_id=Path(path).stem, mesh_path=str(path))
    with IngestOp(output_dir=output_dir, **config) as op:
        return op.process(record).extra["ingest"]


def _import(path, options):
    import bpy

    if not path.is_file():
        raise FileNotFoundError(path)
    fmt = source_format(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    wm = bpy.ops.wm
    importer = {
        "glb": bpy.ops.import_scene.gltf,
        "gltf": bpy.ops.import_scene.gltf,
        "obj": wm.obj_import,
        "fbx": bpy.ops.import_scene.fbx,
        "ply": wm.ply_import,
        "stl": wm.stl_import,
        "usd": wm.usd_import,
    }[fmt]
    kwargs = {"filepath": str(path)}
    if fmt in {"glb", "gltf"}:
        kwargs["merge_vertices"] = True
    elif fmt in {"obj", "stl", "ply"} and options.get("up_axis"):
        up = options["up_axis"].upper()
        kwargs.update(up_axis=up, forward_axis="NEGATIVE_Z" if up == "Y" else "Y")
    if "FINISHED" not in importer(**kwargs):
        raise RuntimeError(f"{fmt} import cancelled")
    bpy.context.view_layer.update()


def _flatten(lib, normalize=True, join=False):
    """Freeze the evaluated frame (including transforms, instances and skins)."""
    import bpy

    scene = bpy.context.scene
    original = list(scene.objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pieces = []
    for instance in depsgraph.object_instances:
        obj = instance.object
        if obj.type != "MESH" or not obj.data.polygons:
            continue
        data = bpy.data.meshes.new_from_object(
            obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        data.transform(instance.matrix_world)
        if instance.matrix_world.to_3x3().determinant() < 0:
            data.flip_normals()
        for index, slot in enumerate(obj.material_slots):
            if slot.link == "OBJECT":
                data.materials[index] = slot.material
        pieces.append(bpy.data.objects.new("Surface", data))
    if not pieces:
        raise ValueError("No renderable mesh faces")
    bpy.data.batch_remove(original)
    for obj in pieces:
        scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    if join and len(pieces) > 1:
        lib._active(pieces[0])
        # Blender joins UV layers by name. Retain explicit material references
        # to the active UV map when different source objects use different names.
        shared_uv = next(
            (o.data.uv_layers.active.name for o in pieces if o.data.uv_layers.active), None
        )
        for obj in pieces:
            obj.select_set(True)
            active = obj.data.uv_layers.active
            if active and active.name != shared_uv:
                old_name = active.name
                active.name = shared_uv
                for material in obj.data.materials:
                    if material and material.use_nodes:
                        for node in material.node_tree.nodes:
                            if getattr(node, "uv_map", None) == old_name:
                                node.uv_map = active.name
        bpy.ops.object.join()
        bpy.context.view_layer.update()
    geometries = lib._geometry()
    _, _, _, radius = lib._bounds(geometries)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid mesh extent")
    if normalize:
        lib._normalize(geometries)
        bpy.context.view_layer.update()
    return pieces[0]


def _convert(lib, path, output, config):
    import bpy

    start = time.perf_counter()
    result = {
        "input_format": None,
        "materials_found": 0,
        "textures_packed": 0,
        "errors": [],
        "output_glb": None,
    }
    try:
        result["input_format"] = source_format(path)
        _import(path, config)
        _flatten(lib)
        bpy.data.orphans_purge(do_recursive=True)
        bpy.ops.file.pack_all()
        result["materials_found"] = len(bpy.data.materials)
        textures = [im for im in bpy.data.images if im.source in {"FILE", "TILED"}]
        result["textures_packed"] = sum(bool(im.packed_file) for im in textures)
        missing = [im.name for im in textures if not im.packed_file and not im.has_data]
        if missing:
            raise ValueError(f"Missing texture data: {missing}")
        target = output / "canonical.glb"
        lib._export(target)
        result["output_glb"] = str(target)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        result["errors"].append(str(error))
    result["elapsed_s"] = time.perf_counter() - start
    return result


def _run(lib, request):
    mode, path = request["mode"], Path(request["mesh_path"])
    output = Path(request["output_dir"]) if request["output_dir"] else None
    config = request["config"]
    if mode == "ingest":
        return _convert(lib, path, output, config)
    if mode == "raw_v1":
        _import(path, config)
        return {"render": lib._render(output, config)}
    if mode == "fused_v1":
        from audit_v1 import _audit

        _import(path, config)
        _flatten(lib, normalize=False, join=True)
        result = _audit(lib, config)
        # L1A compares glTF texture bindings before and after mesh edits.
        # Keep the source bytes intact for formats with external materials.
        reference = path
        if source_format(path) not in {"glb", "gltf"}:
            reference = output / "imported.glb"
            lib._export(reference)
        options = {**config, "max_intersection_faces": result["audit"]["face_count"]}
        repair = lib._repair(reference, output, options, result["audit"])
        if repair["tier_applied"] == "discarded":
            raise ValueError(f"Discarded geometry: {repair['post_audit']['defects']}")
        if not repair.get("repaired_mesh_path"):
            # A failed texture gate must also roll back the scene being rendered.
            _import(reference, config)
            repair["post_audit"] = result["audit"]
        result.update(repair=repair, render=lib._render(output, config))
        return result
    if mode == "gbuffer":
        from gbuffer_render import _render

        _import(path, config)
        return _render(lib, output, config)
    if mode == "audit":
        from audit_v1 import _audit, _unreadable

        try:
            _import(path, config)
            _flatten(lib, normalize=False, join=True)
        except (OSError, RuntimeError, ValueError) as error:
            return _unreadable(str(error))
        return _audit(lib, config)
    if mode == "bake":
        from watertight_bake import _bake

        start = time.perf_counter()
        _import(path, config)
        source = _flatten(lib, join=True)
        result = _bake(lib, source, output, config)
        result["elapsed_s"] = time.perf_counter() - start
        return result
    raise ValueError(f"Unsupported geometry job: {mode}")


def _main():
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root), str(root.parent / "ops")]
    import _blender_fused_worker as lib

    for line in sys.stdin:
        try:
            payload = json.dumps(_run(lib, json.loads(line)), allow_nan=False)
        except Exception:  # noqa: BLE001 - report failures across the Blender process boundary
            payload = json.dumps({"worker_error": traceback.format_exc()})
        print(lib._RESULT_PREFIX + payload, flush=True)


if __name__ == "__main__":
    _main()
