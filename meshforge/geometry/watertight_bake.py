"""L1B voxel retopology, selected-to-active Cycles transfer and round-trip quality gate."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def bake_mesh(path: str | Path, output_dir: str | Path, **config) -> dict:
    """Bake one asset. Only a passed candidate replaces the mesh in recipe mode."""
    from meshforge.contracts import AssetRecord
    from meshforge.geometry import WatertightBakeOp

    with WatertightBakeOp(output_dir=output_dir, **config) as op:
        asset = op.process(AssetRecord(asset_id=Path(path).stem, mesh_path=str(path)))
        return getattr(asset, "watertight_bake", None) or asset.extra["watertight_bake"]


def _box_mean(values, width):
    integral = np.pad(values, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    return (
        integral[width:, width:]
        - integral[:-width, width:]
        - integral[width:, :-width]
        + integral[:-width, :-width]
    ) / width**2


def visual_metrics(before, after):
    """RGB PSNR (capped at 120 dB) and channel-averaged local SSIM on [0,1] pixels."""
    x, y = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if x.shape != y.shape or x.ndim != 3 or x.shape[2] != 3 or min(x.shape) < 1:
        raise ValueError("Expected two equally sized nonempty RGB images")
    width = min(11, *x.shape[:2])
    mx, my = _box_mean(x, width), _box_mean(y, width)
    vx = _box_mean(x * x, width) - mx * mx
    vy = _box_mean(y * y, width) - my * my
    cov = _box_mean(x * y, width) - mx * my
    ssim = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx**2 + my**2 + 0.01**2) * (vx + vy + 0.03**2))
    )
    return -10 * math.log10(max(1e-12, np.mean((x - y) ** 2))), float(ssim.mean())


def _remesh(lib, source, target_faces, options):
    import bmesh
    import bpy

    target = bpy.data.objects.new("Watertight", source.data.copy())
    bpy.context.scene.collection.objects.link(target)
    lib._active(target)
    mesh = target.data
    mesh.materials.clear()
    area = sum(f.area for f in mesh.polygons)
    span = max(source.dimensions)
    # Oversample for the silhouette before reducing to the requested triangle budget.
    size = float(
        options.get(
            "voxel_size", np.clip(math.sqrt(area / target_faces) * 0.4, span / 320, span / 96)
        )
    )
    if not np.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be positive")
    mesh.remesh_voxel_size = size
    mesh.remesh_voxel_adaptivity = 0
    mesh.use_remesh_preserve_volume = False
    mesh.use_remesh_preserve_attributes = False
    mesh.use_remesh_fix_poles = False
    # Give open scans a closed interior before voxelization. Do not weld the
    # source, whose distinct vertices can carry different material and UV data.
    if options.get("fill_boundaries", True):
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=size * 0.001)
            rim = [e for e in bm.edges if e.is_boundary]
            if rim:
                bmesh.ops.holes_fill(bm, edges=rim, sides=0)
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.to_mesh(mesh)
                mesh.update()
        finally:
            bm.free()
    if "FINISHED" not in bpy.ops.object.voxel_remesh() or not mesh.polygons:
        raise RuntimeError("Voxel remesh produced no surface")
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles) > target_faces:
        mod = target.modifiers.new("Triangle budget", "DECIMATE")
        mod.ratio = target_faces / len(mesh.loop_triangles)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        # Decimate can collapse an isolated shell to two coincident opposing
        # triangles. GLB reimport would drop one of them, opening a boundary.
        bm.verts.index_update()
        faces = list(bm.faces)
        indices = np.array([[v.index for v in face.verts] for face in faces], dtype=int)
        if not len(indices):
            raise ValueError("No faces survived retopology")
        groups = lib._groups(indices, len(bm.verts))
        debris = np.flatnonzero(np.bincount(groups)[groups] < 4)
        if len(debris):
            bmesh.ops.delete(bm, geom=[faces[i] for i in debris], context="FACES")
        if not bm.faces:
            raise ValueError("No volumetric components survived retopology")
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        if bm.calc_volume(signed=True) < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    bpy.ops.object.shade_smooth()
    return target, size


def _atlas_uv(vertices, indices, resolution, padding):
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.reshape(-1, 3), indices.reshape(-1, 3).astype("uint32"))
    pack = xatlas.PackOptions()
    pack.resolution, pack.padding = resolution, padding + 1
    atlas.generate(pack_options=pack)
    _, triangles, coords = atlas[0]
    if atlas.atlas_count != 1:
        raise ValueError("Expected one UV atlas")
    return coords[triangles].astype(np.float32).ravel()


def _atlas_from_host(python, vertices, indices, resolution, padding):
    # Blender often embeds a different Python ABI. Pass only arrays across the
    # boundary instead of adding incompatible site-packages to Blender's path.
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        np.savez(folder / "input.npz", vertices=vertices, indices=indices)
        subprocess.run(
            [python, __file__, directory, str(resolution), str(padding)],
            check=True,
            timeout=120,
            stdin=subprocess.DEVNULL,
        )
        return np.load(folder / "uv.npy", allow_pickle=False)


def _unwrap(lib, target, resolution, padding):
    mesh = target.data
    while mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[0])
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.vertices.foreach_get("co", vertices)
    mesh.loops.foreach_get("vertex_index", indices)
    try:
        python = os.getenv("MESHFORGE_XATLAS_PYTHON")
        if python:
            uv = _atlas_from_host(python, vertices, indices, resolution, padding)
        else:
            uv = _atlas_uv(vertices, indices, resolution, padding)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        _smart_project(lib, target, resolution, padding)
        return "smart_project"
    layer = mesh.uv_layers.new(name="BakedUV")
    layer.data.foreach_set("uv", uv)
    mesh.update()
    return "xatlas"


def _smart_project(lib, target, resolution, padding):
    import bmesh
    import bpy
    from mathutils import Vector

    mesh = target.data
    lib._active(target)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        margin = min(0.02, (padding + 1) / resolution)
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=margin)
        # A projection can fold over within one island. Detach overlapping
        # faces before packing so each keeps its original relative scale.
        bpy.ops.uv.select_overlap(extend=False)
        bm = bmesh.from_edit_mesh(mesh)
        uv = bm.loops.layers.uv.active
        for face in bm.faces:
            if all(loop[uv].select for loop in face.loops):
                center = sum((loop[uv].uv for loop in face.loops), start=Vector((0, 0))) / len(
                    face.loops
                )
                for loop in face.loops:
                    loop[uv].uv = loop[uv].uv.lerp(center, 0.005)
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(margin=margin, shape_method="CONVEX")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _materials(obj):
    import bpy

    if not obj.data.materials:
        obj.data.materials.append(bpy.data.materials.new("Source"))
    for slot in obj.material_slots:
        if not slot.material:
            slot.material = bpy.data.materials.new("Source")
    for material in set(obj.data.materials):
        material.use_nodes = True
        tree = material.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        yield tree, shader


@contextmanager
def _source_pass(source, channel):
    """Temporarily remove metal attenuation or expose a socket through emission."""
    restore = []
    try:
        for tree, shader in _materials(source):
            output = tree.get_output_node("CYCLES")
            if output is None:
                continue
            metal = shader.inputs["Metallic"] if shader else None
            if channel == "albedo" and metal:
                link = metal.links[0] if metal.is_linked else None
                restore.append(
                    (tree, metal, link.from_socket if link else None, metal.default_value, None)
                )
                if link:
                    tree.links.remove(link)
                metal.default_value = 0
            elif channel == "metallic":
                surface = output.inputs["Surface"]
                old = surface.links[0].from_socket if surface.is_linked else None
                emit = tree.nodes.new("ShaderNodeEmission")
                restore.append((tree, surface, old, None, emit))
                if metal and metal.is_linked:
                    tree.links.new(metal.links[0].from_socket, emit.inputs["Color"])
                else:
                    value = metal.default_value if metal else 0
                    emit.inputs["Color"].default_value = (value, value, value, 1)
                tree.links.new(emit.outputs[0], surface)
        yield
    finally:
        for tree, socket, previous, value, emit in restore:
            if emit:
                tree.nodes.remove(emit)
            if previous:
                tree.links.new(previous, socket)
            if value is not None:
                socket.default_value = value


def _transfer(lib, source, target, output, resolution, extrusion, distance, padding):
    import bpy

    material = bpy.data.materials.new("Rebaked PBR")
    material.use_nodes = True
    target.data.materials.clear()
    target.data.materials.append(material)
    tree = material.node_tree
    nodes = {}
    paths = {}
    lib._active(target)
    source.select_set(True)
    for name, kind in (
        ("albedo", "DIFFUSE"),
        ("normal", "NORMAL"),
        ("roughness", "ROUGHNESS"),
        ("metallic", "EMIT"),
    ):
        image = bpy.data.images.new(
            f"Transfer {name}",
            width=resolution,
            height=resolution,
            alpha=False,
            is_data=name != "albedo",
        )
        image.colorspace_settings.name = "sRGB" if name == "albedo" else "Non-Color"
        image.file_format = "PNG"
        image.filepath_raw = str(output / f"{name}.png")
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        nodes[name] = node
        tree.nodes.active = node
        with _source_pass(source, name):
            extra = {"pass_filter": {"COLOR"}} if kind == "DIFFUSE" else {}
            status = bpy.ops.object.bake(
                type=kind,
                use_selected_to_active=True,
                use_cage=True,
                cage_extrusion=extrusion,
                max_ray_distance=distance,
                normal_space="TANGENT",
                margin=padding,
                margin_type="EXTEND",
                use_clear=True,
                **extra,
            )
            if "FINISHED" not in status:
                raise RuntimeError(f"Cycles {name} bake cancelled")
        image.save()
        image.pack()
        paths[name] = image.filepath_raw

    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    for name, socket in (
        ("albedo", "Base Color"),
        ("roughness", "Roughness"),
        ("metallic", "Metallic"),
    ):
        tree.links.new(nodes[name].outputs["Color"], bsdf.inputs[socket])
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.space = "TANGENT"
    tree.links.new(nodes["normal"].outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    return paths


def _views(lib, obj, output, label, center, radius, options):
    """Render the same four calibrated views before and after the GLB round trip."""
    import bpy

    scene = bpy.context.scene
    lib._gpu(scene, options.get("backend", "OPTIX").upper())
    width = int(options.get("comparison_resolution", 384))
    scene.render.resolution_x = scene.render.resolution_y = width
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.cycles.samples = int(options.get("comparison_samples", 8))
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    for other in scene.objects:
        if other.type == "MESH":
            other.hide_render = other != obj
    if scene.camera is None:
        lib._lighting(scene, center, radius, options)
        scene.camera = lib._object(bpy.data.cameras.new("Comparison"), center, center)
        scene.camera.data.sensor_fit = "HORIZONTAL"
    paths = []
    for i in range(4):
        lib._camera_view(scene.camera, center, radius, i, 4, width, width)
        path = output / f"{label}_{i}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        paths.append(str(path))
    return paths


def _composite(lib, path):
    rgba = lib._read_pixels(Path(path))
    alpha = rgba[:, :, 3:]
    if not (alpha > 0.5).any():
        raise ValueError("Comparison render contains no visible surface")
    return rgba[:, :, :3] * alpha + 0.5 * (1 - alpha)


def _bake(lib, source, output, options):
    import bpy
    from audit_v1 import _audit

    pre = _audit(lib, options)["audit_v1"]
    faces = int(options.get("target_faces", 20000))
    resolution = int(options.get("bake_resolution", 2048))
    if faces < 4 or resolution < 16:
        raise ValueError("target_faces must be >= 4 and bake_resolution >= 16")
    result = {
        "triggered": False,
        "status": "skipped",
        "method": "voxel_decimate_cycles_cage",
        "pre_watertight": pre["is_watertight"],
        "post_watertight": None,
        "pre_self_intersection_ratio": pre["self_intersection_ratio"],
        "post_self_intersection_ratio": None,
        "target_faces": faces,
        "actual_faces": None,
        "bake_resolution": resolution,
        "baked_maps": {},
        "psnr_vs_pre": None,
        "ssim_vs_pre": None,
        "output_glb": None,
        "pre_audit_v1": pre,
    }
    if pre["is_watertight"] and not pre["self_intersection_ratio"] and not options.get("force"):
        return result
    result.update(triggered=True, status="needs_review")
    backend = options.get("backend", "OPTIX").upper()
    scene = bpy.context.scene
    result["device"] = lib._gpu(scene, backend)
    try:
        _bake_candidate(lib, source, output, options, result)
    except (RuntimeError, ValueError, OSError) as error:
        result["review_reasons"] = [str(error)]
    return result


def _bake_candidate(lib, source, output, options, result):
    import bpy
    from audit_v1 import _audit

    scene = bpy.context.scene
    faces, resolution = result["target_faces"], result["bake_resolution"]
    scene.cycles.samples = int(options.get("bake_samples", 4))
    scene.cycles.use_denoising = False
    _, _, center, radius = lib._bounds(lib._geometry())
    target, size = _remesh(lib, source, faces, options)
    padding = int(options.get("bake_margin", max(2, resolution // 512)))
    unwrap = _unwrap(lib, target, resolution, padding)
    extrusion = float(options.get("cage_extrusion", 2.5 * size))
    distance = float(options.get("max_ray_distance", 3 * extrusion))
    result.update(
        unwrap=unwrap, voxel_size=size, cage_extrusion=extrusion, max_ray_distance=distance
    )
    result["baked_maps"] = _transfer(
        lib, source, target, output, resolution, extrusion, distance, padding
    )
    lib._active(target)
    lib._normalize([g for g in lib._geometry() if g.obj == target])
    bpy.ops.file.pack_all()
    glb = output / "watertight.glb"
    status = bpy.ops.export_scene.gltf(
        filepath=str(glb),
        export_format="GLB",
        use_selection=True,
        export_animations=False,
        export_tangents=True,
    )
    if "FINISHED" not in status or not glb.exists():
        raise RuntimeError("GLB export failed")
    result["output_glb"] = str(glb)
    views = {"original": _views(lib, source, output, "original", center, radius, options)}
    if options.get("render_blind"):
        bpy.context.view_layer.material_override = bpy.data.materials.new("Blind")
        views["blind"] = _views(lib, target, output, "blind", center, radius, options)
        bpy.context.view_layer.material_override = None

    lib._load(glb)
    post = _audit(lib, options)
    metrics = post["audit_v1"]
    target = lib._geometry()[0].obj
    views["rebaked"] = _views(lib, target, output, "rebaked", center, radius, options)
    scores = [
        visual_metrics(_composite(lib, a), _composite(lib, b))
        for a, b in zip(views["original"], views["rebaked"], strict=True)
    ]
    psnr, ssim = np.mean(scores, axis=0).tolist()
    result.update(
        post_audit=post["audit"],
        post_audit_v1=metrics,
        comparison_views=views,
        actual_faces=metrics["face_count"],
        post_watertight=metrics["is_watertight"],
        post_self_intersection_ratio=metrics["self_intersection_ratio"],
        psnr_vs_pre=psnr,
        ssim_vs_pre=ssim,
    )
    checks = {
        "not_watertight": metrics["is_watertight"] and not metrics["non_manifold_edges"],
        "missing_texture": metrics["texture_present"] and metrics["uv_present"],
        "uv_overlap": metrics["uv_overlap_ratio"] <= float(options.get("max_uv_overlap", 0.001)),
        "low_psnr": psnr >= float(options.get("min_psnr", 20)),
        "low_ssim": ssim >= float(options.get("min_ssim", 0.8)),
    }
    result["review_reasons"] = [reason for reason, passed in checks.items() if not passed]
    if not result["review_reasons"]:
        result["status"] = "passed"


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    with np.load(folder / "input.npz", allow_pickle=False) as arrays:
        uv = _atlas_uv(arrays["vertices"], arrays["indices"], int(sys.argv[2]), int(sys.argv[3]))
    np.save(folder / "uv.npy", uv, allow_pickle=False)
