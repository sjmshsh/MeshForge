"""Optional single-render, seven-channel Cycles passes using the persistent GPU pool.

Importing this operator also registers the geometry recipe stages. Blender
itself imports the file as a standalone module, without MeshForge or Pydantic.
"""

from __future__ import annotations

import json
import time

import numpy as np

CHANNELS = ("rgb", "depth", "normal", "albedo", "roughness", "metallic", "mask")


if __package__:
    from meshforge.contracts import RenderBundle, SalvageTier
    from meshforge.geometry import GeometryPool, _effective_path, _enrich
    from meshforge.ops.base import register_op

    @register_op("gbuffer_render")
    class GBufferRenderOp(GeometryPool):
        """Use gbuffer=False for the original fused fast path, without extra passes."""

        mode = "gbuffer"

        def _process(self, record):
            if not self.config.get("gbuffer", True):
                return super()._process(record)
            if record.repair and record.repair.tier_applied == SalvageTier.DISCARDED:
                return record.model_copy(update={"render": None})
            mesh = record.model_copy(update={"mesh_path": _effective_path(record)})
            result = self._job(mesh)
            return _enrich(
                record,
                render=RenderBundle.model_validate(result["render"]),
                gbuffer_bundle=result["gbuffer_bundle"],
            )


def _aovs(layer, geometries):
    """Evaluate linked textures and scalar defaults in the same shader invocation as RGB."""
    import bpy

    names = {"roughness": "MF_Roughness", "metallic": "MF_Metallic"}
    for name in names.values():
        aov = layer.aovs.add()
        aov.type = "VALUE"
        aov.name = name
    seen = set()
    for geom in geometries:
        obj = geom.obj
        if not obj.material_slots:
            obj.data.materials.append(bpy.data.materials.new("Default Surface"))
        for slot in obj.material_slots:
            if not slot.material:
                slot.material = bpy.data.materials.new("Default Surface")
            material = slot.material
            if material in seen:
                continue
            seen.add(material)
            material.use_nodes = True
            tree = material.node_tree
            shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            for key, name in names.items():
                output = tree.nodes.new("ShaderNodeOutputAOV")
                output.aov_name = name
                value = output.inputs["Value"]
                if shader is None:
                    value.default_value = getattr(material, key)
                    continue
                socket = shader.inputs[key.title()]
                if socket.is_linked:
                    tree.links.new(socket.links[0].from_socket, value)
                else:
                    value.default_value = socket.default_value
    layer.update_render_passes()
    return names


def _masked_uint8(pixels, mask, *, srgb=False):
    values = np.clip(pixels, 0, 1)
    if srgb:
        values = np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)
    values[~mask] = 0
    return np.rint(values * 255).astype(np.uint8)


def _geometry_passes(position, normal, mask, view):
    """Project world positions onto the optical axis rather than storing ray distance."""
    z_axis = np.asarray(view["R"][2], dtype=np.float32)
    depth = np.einsum("ijk,k->ij", position, z_axis) + np.float32(view["T"][2])
    depth[~mask] = 0.0
    lengths = np.linalg.norm(normal, axis=-1, keepdims=True)
    normals = np.divide(normal, lengths, out=np.zeros_like(normal), where=lengths > 0)
    normals[~mask] = 0
    return depth.astype(np.float32), normals.astype(np.float32)


def _render(lib, output, config):
    import bpy

    start = time.perf_counter()
    width, height = map(int, config.get("resolution", (512, 512)))
    count, samples = int(config.get("num_views", 6)), int(config.get("samples", 32))
    if min(width, height, count, samples) <= 0:
        raise ValueError("Resolution, number of views and samples must be positive")
    scene = bpy.context.scene
    backend = config.get("backend", "OPTIX").upper()
    device = lib._gpu(scene, backend)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.render.compositor_device = "CPU"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = bool(config.get("denoise", True))
    scene.view_settings.view_transform = "AgX"
    scene.frame_set(1)
    geometries = lib._geometry()
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    for geom in geometries:
        geom.obj.pass_index = 1
    _, _, center, radius = lib._bounds(geometries)
    lighting = lib._lighting(scene, center, radius, config)
    camera = lib._object(bpy.data.cameras.new("MeshForge camera"), center, center)
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.clip_start = max(radius * 0.001, 1e-6)
    camera.data.clip_end = max(radius * 30, camera.data.clip_start * 2)
    scene.camera = camera
    layer = bpy.context.view_layer
    layer.use_pass_position = layer.use_pass_normal = layer.use_pass_object_index = True
    layer.use_pass_diffuse_color = True
    passes = {
        "position": "Position",
        "normal": "Normal",
        "index": "IndexOB",
        "albedo": "DiffCol",
        **_aovs(layer, geometries),
    }
    intermediate = output / "_passes"
    lib._compositor(scene, intermediate, passes)

    paths = {key: [] for key in CHANNELS}
    views = []
    for i in range(count):
        view = lib._camera_view(camera, center, radius, i, count, width, height)
        folder = output / f"view_{i:02d}"
        folder.mkdir()
        for key in CHANNELS:
            suffix = "npy" if key in {"depth", "normal"} else "png"
            path = folder / f"{key}.{suffix}"
            paths[key].append(str(path))
            view[key] = str(path.relative_to(output))
        scene.render.filepath = paths["rgb"][-1]
        bpy.ops.render.render(write_still=True)
        mask = lib._consume_pass(intermediate, "index")[:, :, 0] >= 0.5
        if not mask.any() or not (folder / "rgb.png").exists():
            raise RuntimeError(f"No visible geometry in view {i}")
        lib._write_png(folder / "mask.png", mask.astype(np.uint8) * 255)
        depth, normal = _geometry_passes(
            lib._consume_pass(intermediate, "position")[:, :, :3],
            lib._consume_pass(intermediate, "normal")[:, :, :3],
            mask,
            view,
        )
        np.save(folder / "depth.npy", depth, allow_pickle=False)
        np.save(folder / "normal.npy", normal, allow_pickle=False)
        lib._write_png(folder / "normal.png", _masked_uint8(normal * 0.5 + 0.5, mask))
        for key in ("albedo", "roughness", "metallic"):
            pixels = lib._consume_pass(intermediate, key)
            pixels = pixels[:, :, :3] if key == "albedo" else pixels[:, :, 0]
            lib._write_png(folder / f"{key}.png", _masked_uint8(pixels, mask, srgb=key == "albedo"))
        views.append(view)
    intermediate.rmdir()
    meta = output / "cameras.json"
    meta.write_text(
        json.dumps(
            {
                "coordinate_system": "OpenCV right, down, forward in Blender Z-up world",
                "pixel_coordinates": "Origin at top-left corner, centers at half integers",
                "depth_convention": "Optical-axis z in scene meters, zero outside mask",
                "normal_convention": "World XYZ float32 unit vectors, zero outside mask",
                "material_convention": "sRGB DiffCol, linear roughness and metallic, all 8-bit",
                "resolution": [width, height],
                "lighting": lighting,
                "backend": backend,
                "device": device,
                "views": views,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "gbuffer_bundle": {**paths, "camera_meta": str(meta)},
        "render": {
            "output_dir": str(output),
            "resolution": [width, height],
            "backend": backend,
            "num_views": count,
            "cameras_json_path": str(meta),
            "render_time_sec": time.perf_counter() - start,
            **{f"{k}_paths": paths[k] for k in ("rgb", "depth", "normal", "mask")},
        },
    }
