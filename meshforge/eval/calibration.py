"""Controlled single-factor tests and source-clustered judge diagnostics.

The geometry and statistics functions run on CPU. The rendering entry point
runs inside Blender with the checkout's geometry and ops directories on
sys.path. All texture distances are in texels of the supplied working atlas.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

DEFECTS = {
    "topology_holes": (0.005, 0.02, 0.08),
    "topology_flipped_normals": (0.005, 0.02, 0.08),
    "topology_self_intersection": (0.005, 0.02, 0.08),
    "texture_uv_shift": (1, 4, 16),
    "texture_blur": (1, 2, 4),
    "material_baked_shadow": (0.1, 0.3, 0.6),
    "pose_extrinsic_error": (5, 15, 45),
    "semantic_caption_drift": ("attribute", "part", "category"),
}


def uv_jacobian_ratio(triangles, uv):
    """Per-face singular-value ratio of the tangent plane to UV map.

    Use texel coordinates for rectangular atlases. A collapsed UV triangle
    has infinite ratio. A zero-area *source* face has no tangent plane (NaN).
    """
    xyz = np.asarray(triangles, float)
    uv = np.asarray(uv, float)
    if xyz.shape != (len(xyz), 3, 3) or uv.shape != (len(xyz), 3, 2):
        raise ValueError("Expected matched triangle and per-corner UV arrays")
    edges = xyz[:, 1:] - xyz[:, :1]
    length = np.linalg.norm(edges[:, 0], axis=1)
    cross = np.linalg.norm(np.cross(*edges.transpose(1, 0, 2)), axis=1)
    valid = cross > 0
    basis = np.zeros((valid.sum(), 2, 2))
    basis[:, 0, 0] = length[valid]
    basis[:, 1, 0] = np.einsum("ij,ij->i", *edges[valid].transpose(1, 0, 2)) / length[valid]
    basis[:, 1, 1] = cross[valid] / length[valid]
    jacobian = np.linalg.solve(basis, (uv[:, 1:] - uv[:, :1])[valid])
    high, low = np.linalg.svd(jacobian, compute_uv=False).T
    out = np.full(len(xyz), np.nan)
    out[valid] = np.divide(high, low, out=np.full_like(low, np.inf), where=low > 0)
    return out


def surface_patch(triangles, fraction, anchor):
    """Local nearest-centroid patch with a measured (not requested) area."""
    if not 0 < fraction < 1:
        raise ValueError("Invalid patch fraction")
    p = np.asarray(triangles, float)
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    order = np.argsort(np.linalg.norm(p.mean(1) - anchor, axis=1), kind="stable")
    target = area.sum() * fraction
    mask = np.zeros(len(area), bool)
    total = 0.0
    for i in order:
        if total + area[i] <= target * 1.002 and area[i] > 0:
            mask[i] = True
            total += area[i]
        if total >= target * 0.999:
            break
    if total < target * 0.95:
        # A single oversized first triangle should not censor an otherwise
        # feasible tier. Try alternative local patches around nearby faces.
        best = abs(target - total)
        for start in range(1, min(32, len(order))):
            candidates = order[start:]
            sums = area[candidates].cumsum()
            stop = int(np.argmin(abs(sums - target)))
            if abs(sums[stop] - target) < best:
                mask[:] = False
                mask[candidates[: stop + 1]] = True
                total = sums[stop]
                best = abs(total - target)
    if not total or abs(total - target) > target * 0.05:
        return None
    return mask, float(total / area.sum())


def topology_perturbation(vertices, faces, uv, mask, defect):
    """Copy input arrays. Added closed tetrahedra straddle selected faces.

    Each tetrahedron encloses the original triangle centroid and has the
    same total surface area as that triangle. This avoids introducing open
    edges as a side effect of the intersection test.
    """
    v, f, u = (np.array(x, copy=True) for x in (vertices, faces, uv))
    mask = np.asarray(mask, bool)
    if defect == "topology_holes":
        return v, f[~mask], u[~mask]
    if defect == "topology_flipped_normals":
        f[mask] = f[mask, ::-1]
        u[mask] = u[mask, ::-1]
        return v, f, u
    if defect != "topology_self_intersection":
        raise ValueError("Unknown topology perturbation")
    p = v[f[mask]]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    added = p.mean(1)[:, None] + corners * np.sqrt(area / (8 * np.sqrt(3)))[:, None, None]
    sides = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    extra = sides + (len(v) + 4 * np.arange(len(p)))[:, None, None]
    return (
        np.vstack((v, added.reshape(-1, 3))),
        np.vstack((f, extra.reshape(-1, 3))),
        np.vstack((u, np.repeat(u[mask], 4, axis=0))),
    )


def prepare_atlas(image, directory):
    """Write the three exact Gaussian kernels on the clean RGB atlas."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    rgb = np.asarray(image.convert("RGB"), np.float32)
    for tier, sigma in enumerate(DEFECTS["texture_blur"], 1):
        blurred = gaussian_filter(rgb, (sigma, sigma, 0), mode="wrap")
        Image.fromarray(blurred.round().astype("uint8")).save(
            Path(directory) / f"blur{tier}.png", compress_level=1
        )


def prepare_source(path, directory, *, y_up=False, atlas_limit=1024):
    """Extract a single textured mesh, retaining the unmodified source file.

    The working copy is centered, normalized to unit radius and put on Z=0.
    Use y_up for glTF inputs. Reject multi-instance/multi-atlas meshes rather
    than edit one part of a scene and silently leave the others unchanged.
    """
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    if len(scene.graph.nodes_geometry) != 1:
        raise ValueError("Expected one mesh instance")
    transform, name = scene.graph[scene.graph.nodes_geometry[0]]
    mesh = scene.geometry[name]
    if mesh.visual.kind != "texture" or mesh.visual.uv is None:
        raise ValueError("Missing texture coordinates")
    material = mesh.visual.material
    texture = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if texture is None:
        raise ValueError("Missing base color")
    image = texture.convert("RGB")
    image.thumbnail((atlas_limit, atlas_limit))
    v = trimesh.transform_points(mesh.vertices, transform)
    if y_up:
        v = v[:, [0, 2, 1]] * [1, -1, 1]
    v -= (v.max(0) + v.min(0)) * 0.5
    radius = np.linalg.norm(v, axis=1).max()
    uv = mesh.visual.uv[mesh.faces]
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(uv).all():
        raise ValueError("Invalid surface or UV atlas")
    v /= radius
    v[:, 2] -= v[:, 2].min()
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "clean.npz", v=v, f=mesh.faces, uv=uv)
    image.save(dest / "clean.png")
    prepare_atlas(image, dest)


def _blender_mesh(obj, material, vertices, faces, uv):
    import bpy

    mesh = bpy.data.meshes.new("sample")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.materials.append(material)
    mesh.uv_layers.new().data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    mesh.update()
    old = obj.data
    obj.data = mesh
    bpy.data.meshes.remove(old)
    bpy.context.view_layer.update()


def render_controls(source, output, *, resolution=256, samples=8, seed=120, controls_only=False):
    """Render six fixed views in Cycles OptiX, plus two novel light directions.

    Input contains clean.npz (v, f, uv), clean.png and prepare_atlas outputs.
    Shadows use the fixed geometric normal at the surface to modulate the
    diffuse albedo independently of illumination. Camera metadata never
    enters the material or the image encoder.
    """
    import json

    import _blender_fused_worker as lib
    import bpy
    from mathutils import Vector

    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lib._clear_scene()
    scene = bpy.context.scene
    lib._gpu(scene, "OPTIX")
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("ambient")
    scene.world.color = (0.55,) * 3
    material = bpy.data.materials.new("diffuse")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(source / "clean.png"))
    shader = nodes.new("ShaderNodeBsdfDiffuse")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = (0.6, -0.8, 0)
    link(nodes.new("ShaderNodeNewGeometry").outputs["True Normal"], dot.inputs[0])
    dark = nodes.new("ShaderNodeMath")
    dark.operation = "LESS_THAN"
    link(dot.outputs["Value"], dark.inputs[0])
    dark.inputs[1].default_value = 0
    mask = nodes.new("ShaderNodeMath")
    mask.operation = "MULTIPLY"
    link(dark.outputs[0], mask.inputs[0])
    mask.inputs[1].default_value = 0
    mix = nodes.new("ShaderNodeMixRGB")
    link(mask.outputs[0], mix.inputs[0])
    link(tex.outputs[0], mix.inputs[1])
    mix.inputs[2].default_value = (0, 0, 0, 1)
    link(mix.outputs[0], shader.inputs[0])
    surface = nodes.get("Material Output").inputs[0]
    link(shader.outputs[0], surface)
    obj = bpy.data.objects.new("asset", bpy.data.meshes.new("empty"))
    scene.collection.objects.link(obj)
    with np.load(source / "clean.npz") as data:
        v, f, uv = data["v"], data["f"], data["uv"]
    _blender_mesh(obj, material, v, f, uv)
    _, _, center, radius = lib._bounds(lib._geometry())
    camera = lib._object(bpy.data.cameras.new("view"), center, center)
    scene.camera = camera
    sun = lib._object(bpy.data.lights.new("key", "SUN"), (3, -4, 5), center)
    sun.data.energy = 2.5
    sun.data.angle = 0

    def render(name):
        cameras = []
        for j in range(6):
            cameras.append(lib._camera_view(camera, center, radius, j, 6, resolution, resolution))
            scene.render.filepath = str(output / f"{name}_{j}.png")
            bpy.ops.render.render(write_still=True)
        return cameras

    lights = ((-3, 1, 4), (1, 4, 2))

    def seam_control():
        _blender_mesh(obj, material, v[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), uv)
        mask.inputs[1].default_value = 0
        sun.rotation_euler = (Vector(center) - sun.location).to_track_quat("-Z", "Y").to_euler()
        cameras = render("seam")
        for light, direction in enumerate(lights):
            sun.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
            render(f"relight{light}_seam")
        measured = intervention_magnitudes(uv, tex.image.size[0], cameras, center)
        (output / "intervention.json").write_text(json.dumps(measured, allow_nan=False))
        return cameras

    if controls_only:
        return seam_control()
    cameras = render("clean")
    texture = tex.image
    for tier, shift in enumerate(DEFECTS["texture_uv_shift"], 1):
        moved = uv + [shift / texture.size[0], 0]
        obj.data.uv_layers.active.data.foreach_set("uv", moved.astype(np.float32).ravel())
        obj.data.update()
        render(f"shift{tier}")
    obj.data.uv_layers.active.data.foreach_set("uv", uv.astype(np.float32).ravel())
    obj.data.update()
    for tier in range(1, 4):
        tex.image = bpy.data.images.load(str(source / f"blur{tier}.png"))
        render(f"blur{tier}")
    tex.image = texture
    mono = nodes.new("ShaderNodeRGBToBW")
    link(tex.outputs[0], mono.inputs[0])
    link(mono.outputs[0], shader.inputs[0])
    render("monochrome")
    gray = nodes.new("ShaderNodeRGB")
    gray.outputs[0].default_value = (0.4, 0.4, 0.4, 1)
    link(gray.outputs[0], shader.inputs[0])
    render("clay")
    link(mix.outputs[0], shader.inputs[0])
    blend = nodes.new("ShaderNodeMixShader")
    blend.inputs[0].default_value = 0.55
    link(shader.outputs[0], blend.inputs[1])
    link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], blend.inputs[2])
    link(blend.outputs[0], surface)
    render("transparent")
    link(shader.outputs[0], surface)
    for tier, fraction in enumerate(DEFECTS["material_baked_shadow"], 1):
        mask.inputs[1].default_value = fraction
        render(f"shadow{tier}")
    for light, direction in enumerate(lights):
        sun.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
        for tier, fraction in enumerate((0, *DEFECTS["material_baked_shadow"])):
            mask.inputs[1].default_value = fraction
            render(f"relight{light}_{tier}")
    mask.inputs[1].default_value = 0
    sun.rotation_euler = (Vector(center) - sun.location).to_track_quat("-Z", "Y").to_euler()
    data = _geometry_controls(obj, material, v, f, uv, cameras, center, resolution, render)
    (output / "audit.json").write_text(json.dumps(data, allow_nan=False))
    seam_control()
    return cameras


def intervention_magnitudes(uv, width, cameras, center):
    """Measure quantized coordinate displacement, finite-kernel SD and rotation.

    Blender stores UVs and mix factors as single precision. The Gaussian
    filter truncates each discrete kernel at four standard deviations.
    """
    shifts, blur, angles = [], [], []
    u = np.asarray(uv, float)[..., 0]
    for step in DEFECTS["texture_uv_shift"]:
        delta = (u + step / width).astype(np.float32) - u.astype(np.float32)
        shifts.append(float(delta.astype(float).mean() * width))
    for sigma in DEFECTS["texture_blur"]:
        x = np.arange(-4 * sigma, 4 * sigma + 1)
        blur.append(float(np.sqrt(np.average(x**2, weights=np.exp(-0.5 * (x / sigma) ** 2)))))
    for angle in DEFECTS["pose_extrinsic_error"]:
        measured = []
        for camera in cameras[1::2]:
            rotation = np.array(corrupt_extrinsic(camera, center, angle)["R"])
            relative = rotation @ np.linalg.inv(camera["R"])
            measured.append(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
        angles.append(float(np.mean(measured)))
    return {
        "texture_uv_shift": shifts,
        "texture_blur": blur,
        "pose_extrinsic_error": angles,
        "material_baked_shadow": [float(np.float32(v)) for v in DEFECTS["material_baked_shadow"]],
    }


def gif_sheet(path):
    """Four equally spaced frames, preserving the GIF's compositing semantics."""
    from PIL import Image

    sheet = Image.new("RGB", (448, 448), "white")
    with Image.open(path) as gif:
        if gif.n_frames < 4:
            raise ValueError("Expected at least four turntable frames")
        for i in range(4):
            gif.seek(gif.n_frames * i // 4)
            frame = gif.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
            sheet.paste(frame, (i % 2 * 224, i // 2 * 224))
    return sheet


def db3dme_pairs(cache, *, seed=120, fetch=None):
    """Yield the stratified 200-prompt DB-3DME sample and four-frame sheets.

    Stream just the files used by the study. Decoding an LFS pointer is a
    failed fetch, never an empty example. Replace it within the same stratum
    before looking at any model output. For offline use, fetch can instead
    map a dataset-relative filename to a previously cached local path.
    """
    import csv
    import random
    import re
    from collections import defaultdict
    from itertools import combinations

    if fetch is None:
        from functools import partial

        from huggingface_hub import hf_hub_download

        fetch = partial(
            hf_hub_download,
            "nsjia/DB-3DME",
            repo_type="dataset",
            local_dir=cache,
            revision="cb4849f79beb3e98df01b2395698df48fb780321",
        )
    groups = defaultdict(list)
    with Path(fetch("metadata.csv")).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["file_name"]
            if not re.fullmatch(r"GIFs/output-\d+\.gif", name):
                raise ValueError("Unexpected DB-3DME filename")
            groups[row["Prompt"].strip().lower()].append(
                {
                    "file": name,
                    "geometry": int(row["Geometry Rating"]),
                    "alignment": int(row["Prompt Adherence Rating"]),
                }
            )
    quotas = {(True, True): 120, (True, False): 36, (False, True): 32, (False, False): 12}
    primary = set()
    for round_index, sizes in enumerate(
        (quotas.copy(), dict(zip(quotas, (110, 48, 42, 18), strict=True)))
    ):
        rng = random.Random(seed + round_index)
        strata = defaultdict(list)
        for prompt, entries in groups.items():
            if prompt in primary or len(entries) < 2:
                continue
            pairs = list(combinations(entries, 2))
            rng.shuffle(pairs)
            a, b = max(pairs, key=lambda pair: sum(pair[0][k] != pair[1][k] for k in AXES))
            key = tuple(a[k] != b[k] for k in AXES)
            strata[key].append((key, prompt, rng.sample([a, b], 2)))
        chosen = []
        for key, n in sizes.items():
            chosen.extend(rng.sample(strata[key], min(n, len(strata[key]))))
        rng.shuffle(chosen)
        for key, prompt, entries in chosen:
            primary.add(prompt)
            if not quotas[key]:
                continue
            try:
                sheets = [gif_sheet(fetch(item["file"])) for item in entries]
            except (OSError, EOFError, ValueError):
                continue
            quotas[key] -= 1
            yield prompt, entries, sheets
    if any(quotas.values()):
        raise ValueError(f"Insufficient decodable DB-3DME pairs by stratum: {quotas}")


def anchor_questions(prompt, images):
    """Return two independent ordinal judgements and two blind A/B orders."""
    single = (
        f'Four views of one 3D mesh generated for "{prompt}". Rate geometry '
        "(1 broken or implausible, 2 plausible with flaws, 3 clean and coherent) "
        "and prompt adherence (1 mismatch, 2 partial, 3 strong match). "
        "Reply with just two digits separated by a space, geometry first. "
        "Use U for unjudgeable."
    )
    pair = (
        f'Two 3D meshes generated for "{prompt}". The first four-view sheet is A '
        "and the second is B. Which has cleaner, more plausible and coherent 3D "
        "geometry? Which matches the prompt better? Reply with just two letters "
        "separated by a space, geometry first. For each answer use A, B, T for "
        "tie or U for unjudgeable."
    )
    a, b = images
    return [([a], single), ([b], single), ([a, b], pair), ([b, a], pair)]


class ImageJudge:
    """Greedy batched inference from local checkpoints, with no evaluator labels.

    InternVL requires the reviewed model code shipped with its checkpoint.
    The caller must explicitly allow this code when loading that backend.
    """

    def __init__(self, model_path, *, internvl=False, trust_remote_code=False, device="cuda"):
        import torch
        from transformers import (
            AutoModel,
            AutoProcessor,
            AutoTokenizer,
            Qwen2_5_VLForConditionalGeneration,
        )

        self.device = device
        self.internvl = internvl
        opts = {"local_files_only": True, "torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
        if internvl:
            self.model = AutoModel.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, use_flash_attn=False, **opts
            )
            self.processor = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **opts)
            self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
            self.processor.tokenizer.padding_side = "left"
        self.model.eval().to(device)

    def __call__(self, requests):
        import torch

        options = {"max_new_tokens": 8, "do_sample": False, "num_beams": 1}
        with torch.inference_mode():
            if self.internvl:
                tiles = np.stack([np.asarray(im) for images, _ in requests for im in images])
                pixels = torch.as_tensor(tiles, device=self.device).float() / 255
                pixels = (pixels - pixels.new_tensor([0.485, 0.456, 0.406])) / pixels.new_tensor(
                    [0.229, 0.224, 0.225]
                )
                return self.model.batch_chat(
                    self.processor,
                    pixels.permute(0, 3, 1, 2).contiguous().bfloat16(),
                    ["<image>\n" + question for _, question in requests],
                    options,
                    num_patches_list=[len(images) for images, _ in requests],
                )
            prompts = []
            for images, question in requests:
                content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
                prompts.append(
                    self.processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            batch = self.processor(
                text=prompts,
                images=[image for images, _ in requests for image in images],
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            answer = self.model.generate(**batch, **options)
            return self.processor.batch_decode(
                answer[:, batch.input_ids.shape[1] :], skip_special_tokens=True
            )


def corrupt_extrinsic(camera, center, degrees):
    """Orbit a calibrated camera around world Z without modifying its RGB."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    r = np.array(camera["R"])
    position = -r.T @ camera["T"]
    new_r = r @ rot.T
    new_t = -new_r @ (center + rot @ (position - center))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = new_r, new_t
    return dict(
        camera,
        R=new_r.tolist(),
        T=new_t.tolist(),
        world_to_camera=transform.tolist(),
        camera_to_world=np.linalg.inv(transform).tolist(),
    )


def project(points, camera):
    """Pixel coordinates of points in front of an undistorted pinhole camera."""
    xyz = (np.asarray(points) @ np.array(camera["R"]).T + camera["T"]) @ np.array(camera["K"]).T
    if np.any(xyz[:, 2] <= 0):
        raise ValueError("Correspondence behind camera")
    return xyz[:, :2] / xyz[:, 2:]


def reprojection_residual(points, pixels, camera, visible):
    """Mean L2 error in pixels on independently visibility-checked matches."""
    visible = np.asarray(visible, bool)
    if not visible.any():
        return None
    residuals = project(np.asarray(points)[visible], camera) - np.asarray(pixels)[visible]
    return float(np.linalg.norm(residuals, axis=1).mean())


def _visibility(v, f, cameras, center, resolution, step=4):
    """Raycast foreground support and reject occlusions in the target view.

    Freeze clean correspondences before injecting any error. Recomputing
    visibility under the corrupted pose can censor the worst mismatches.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    grid = np.arange(step / 2, resolution, step)
    pixels = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    indices, matches = [], []
    for i, camera in enumerate(cameras):
        rot = np.array(camera["R"])
        origin = Vector(-rot.T @ camera["T"])
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(camera["K"]).T @ rot
        hits = [
            (p, j)
            for ray in rays
            if (hit := tree.ray_cast(origin, Vector(ray)))[0] is not None
            for p, _, j, _ in [hit]
        ]
        indices.extend(j for p, j in hits)
        if i % 2 or not hits:
            continue
        target = cameras[i + 1]
        eye = Vector(-np.array(target["R"]).T @ target["T"])
        points = np.array([tuple(p) for p, j in hits])
        xy = project(points, target)
        visible = []
        for point, pixel in zip(points, xy, strict=True):
            first = tree.ray_cast(eye, Vector(point) - eye)[0]
            visible.append(
                first is not None
                and (first - Vector(point)).length < 1e-4
                and np.all((pixel >= 0) & (pixel < resolution))
            )
        if any(visible):
            matches.append((points[visible], xy[visible], target))
    errors = []
    for angle in (0, *DEFECTS["pose_extrinsic_error"]):
        values = [
            reprojection_residual(
                p, xy, corrupt_extrinsic(cam, center, angle), np.ones(len(p), bool)
            )
            for p, xy, cam in matches
        ]
        errors.append(
            float(np.average(values, weights=[len(p) for p, _, _ in matches])) if values else None
        )
    return np.bincount(indices, minlength=len(f)), sum(len(p) for p, _, _ in matches), errors


def _geometry_controls(obj, material, v, f, uv, cameras, center, resolution, render):
    import _blender_fused_worker as lib
    import audit_v1

    size = np.array(
        next(node.image.size[:] for node in material.node_tree.nodes if node.type == "TEX_IMAGE")
    )

    def measure(vertices, faces, coords):
        _blender_mesh(obj, material, vertices, faces, coords)
        scores = audit_v1._audit(lib, {})["audit_v1"]
        points = vertices[faces]
        area = np.linalg.norm(
            np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
        )
        ratios = uv_jacobian_ratio(points, coords * size)
        scores["uv_anisotropic_fraction"] = float(area[ratios > 2].sum() / area.sum())
        return scores

    counts, n, errors = _visibility(v, f, cameras, center, resolution)
    if not counts.sum():
        raise ValueError("Empty foreground")
    data = {
        "foreground": int(counts.sum()),
        "anchor_face": int(counts.argmax()),
        "correspondences": n,
        "residual_px": errors,
        "clean": measure(v, f, uv),
    }
    points = v[f]
    anchor = points[counts.argmax()].mean(0)
    for tier, fraction in enumerate(DEFECTS["topology_holes"], 1):
        patch = surface_patch(points, fraction, anchor)
        for defect in ("topology_holes", "topology_flipped_normals", "topology_self_intersection"):
            name = defect + str(tier)
            if patch is None:
                data[name] = None
                continue
            mask, magnitude = patch
            args = topology_perturbation(v, f, uv, mask, defect)
            data[name] = {
                "magnitude": magnitude,
                "affected": float(counts[mask].sum() / counts.sum()),
                "metrics": measure(*args),
            }
            render(name)
    data["seam_split"] = measure(points.reshape(-1, 3), np.arange(f.size).reshape(f.shape), uv)
    data["anisotropic"] = measure(v, f, uv * [2, 0.5])
    for tier, shift in enumerate(DEFECTS["texture_uv_shift"], 1):
        data[f"shift{tier}"] = measure(v, f, uv + [shift / size[0], 0])
    return data


def caption_variants(attribute, name, part, other_attribute, wrong_category):
    """Independent edits from the same clean text, not cumulative damage.

    The ordering is a hypothesis. Keep subtype accuracy separate until
    human ordering is available. A part contradiction explicitly denies
    the same component the clean caption names.
    """
    if not all(s.strip() for s in (attribute, name, part, other_attribute, wrong_category)):
        raise ValueError("Caption interventions need nonempty annotations")
    if attribute == other_attribute or name == wrong_category:
        raise ValueError("A semantic edit must change its target")
    return [
        f"{attribute} {name} with {part}",
        f"{other_attribute} {name} with {part}",
        f"{attribute} {name} without {part}",
        f"{attribute} {wrong_category}",
    ]


def visual_question(sheet, caption=None):
    if caption is not None:
        task = (
            f'How accurately does "{caption}" describe the object? Check category, '
            "visible attributes and parts including any explicit negation. "
            "1 completely wrong, 2 major contradiction, 3 partially correct, "
            "4 minor discrepancy, 5 accurate."
        )
    else:
        task = (
            "Rate the visible quality of this 3D asset including surface continuity, "
            "unintended holes, intersections, misplaced or blurry texture and baked "
            "lighting. 1 severely defective, 2 major issues, 3 visible flaws, "
            "4 small issues, 5 clean."
        )
    return [sheet], "Four views of one object. " + task + " Reply with one digit or U if uncertain."


VLMS = ("Qwen2.5-VL-7B", "InternVL3-8B")
STYLES = ("clay", "monochrome", "transparent")
AXES = ("geometry", "alignment")
TEXTURES = {"texture_uv_shift": "shift", "texture_blur": "blur", "material_baked_shadow": "shadow"}


def _render_names(root):
    import json

    audit = json.loads((root / "audit.json").read_text())
    names = ["clean"]
    for defect in DEFECTS:
        if defect.startswith("topology_") or defect in TEXTURES:
            for tier in (1, 2, 3):
                key = TEXTURES.get(defect, defect) + str(tier)
                if audit.get(key, True) is not None:
                    names.append(key)
    return names


def cache_visual_judge(directory, captions, name, judge):
    """Run one VLM independently, keeping the original response for audit."""
    import json

    from PIL import Image

    from meshforge.synth.sim2real import rgb

    root = Path(directory)
    requests = {}
    for key in _render_names(root):
        sheet = Image.new("RGB", (448, 448), "white")
        for i, view in enumerate((0, 1, 3, 4)):
            image = rgb(root / f"{key}_{view}.png").resize((224, 224), Image.Resampling.LANCZOS)
            sheet.paste(image, (i % 2 * 224, i // 2 * 224))
        requests[key] = visual_question(sheet)
        if key == "clean":
            for i, caption in enumerate(captions):
                requests[f"cap{i}"] = visual_question(sheet, caption)
    answers = judge(list(requests.values()))
    if name not in VLMS:
        raise ValueError("Unregistered VLM family")
    (root / f"{name}.json").write_text(json.dumps(dict(zip(requests, answers, strict=True))))


def cache_view_features(directory, alignment, aesthetic, *, batch_size=36):
    """Score all six views using AlignDedupOp and AestheticOp instances."""
    import torch

    from meshforge.ops.align_dedup import _view_metrics
    from meshforge.synth.sim2real import rgb

    root = Path(directory)
    names = _render_names(root)
    names[1:1] = STYLES
    images = [rgb(root / f"{key}_{i}.png") for key in names for i in range(6)]
    sig, processor = alignment._clip
    dino, preprocess = alignment._dino
    siglip_views, dino_views, pick = [], [], []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            pick.append(aesthetic.score_views(batch))
            pixels = processor(images=batch, return_tensors="pt").to(alignment._device)
            enc = sig.get_image_features(**pixels)
            views = torch.nn.functional.normalize(getattr(enc, "pooler_output", enc), dim=-1)
            siglip_views.append(views.float().cpu().numpy())
            pixels = preprocess(images=batch, return_tensors="pt").to(alignment._device)
            dino_views.append(dino(**pixels).pooler_output.float().cpu().numpy())
    features = np.concatenate(dino_views).reshape(len(names), 6, -1)
    np.savez(
        root / "features.npz",
        names=names,
        D=features,
        PickScore=np.concatenate(pick).reshape(-1, 6),
        S=np.concatenate(siglip_views).reshape(len(names), 6, -1),
        consistency=[_view_metrics(x)[0] for x in features],
    )


def _colored_samples(v, f, uv, texture, shadow, seed):
    """Sample the same surface distribution under each intervention."""
    rng = np.random.default_rng(seed)
    tri = v[f]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(norm, axis=1)
    index = rng.choice(len(tri), 10000, p=area / area.sum())
    weights = rng.dirichlet([1.0, 1.0, 1.0], len(index))
    xyz = np.einsum("ij,ijk->ik", weights, tri[index])
    xyz -= xyz.mean(0)
    xyz /= np.linalg.norm(xyz, axis=1).max()
    px = np.einsum("ij,ijk->ik", weights, uv[index]) % 1
    colors = texture[
        -1 - (px[:, 1] * texture.shape[0]).astype(int), (px[:, 0] * texture.shape[1]).astype(int)
    ]
    if shadow:
        colors = colors * (1 - shadow * ((norm[index] @ [0.6, -0.8, 0]) < 0))[:, None] ** (1 / 2.2)
    return np.column_stack((xyz, colors)).astype(np.float32)


def cache_semantics(source, directory, captions, trimodal, *, seed=120):
    """Encode using TriModalOp. Pass the returned kwargs to controlled_records."""
    import json

    import torch
    from PIL import Image
    from torch.nn.functional import normalize

    source, root = Path(source), Path(directory)
    audit = json.loads((root / "audit.json").read_text())
    with np.load(source / "clean.npz") as mesh:
        v, f, uv = mesh["v"], mesh["f"], mesh["uv"]
    anchor = v[f[audit["anchor_face"]]].mean(0)
    tex = np.asarray(Image.open(source / "clean.png"), float) / 255
    eva, _, tokenize = trimodal._eva
    sig, processor = trimodal.aux._clip
    values = {}
    with torch.inference_mode():
        tokens = processor(
            text=captions, padding="max_length", truncation=True, return_tensors="pt"
        )
        out = sig.get_text_features(**tokens.to(trimodal.device))
        text = normalize(getattr(out, "pooler_output", out), dim=-1)
        target = normalize(eva.encode_text(tokenize(captions).to(trimodal.device)).float(), dim=-1)

        def encode(key, v, f, uv, image=tex, shadow=0):
            samples = _colored_samples(v, f, uv, image, shadow, seed)
            embeddings = trimodal._point(torch.from_numpy(samples).to(trimodal.device))
            values[key] = (normalize(embeddings, dim=-1) @ target.T)[0].tolist()

        encode("clean", v, f, uv)
        for tier, fraction in enumerate(DEFECTS["topology_holes"], 1):
            patch = surface_patch(v[f], fraction, anchor)
            if patch is not None:
                for defect in ("topology_holes", "topology_self_intersection"):
                    encode(defect + str(tier), *topology_perturbation(v, f, uv, patch[0], defect))
                # Winding is absent from XYZRGB. Reuse the exact clean points.
                values[f"topology_flipped_normals{tier}"] = values["clean"]
            shift = DEFECTS["texture_uv_shift"][tier - 1] / tex.shape[1]
            encode(f"shift{tier}", v, f, uv + [shift, 0])
            encode(
                f"blur{tier}",
                v,
                f,
                uv,
                np.asarray(Image.open(source / f"blur{tier}.png"), float) / 255,
            )
            encode(f"shadow{tier}", v, f, uv, shadow=DEFECTS["material_baked_shadow"][tier - 1])
    (root / "uni3d.json").write_text(json.dumps(values))
    return {
        "siglip_text": text.cpu().numpy(),
        "scale": sig.logit_scale.exp().item(),
        "bias": sig.logit_bias.item(),
    }


def _score(value, reason="refusal"):
    from meshforge.eval.replay import Metric

    if value is None:
        return Metric(status="failed", reason=reason)
    return Metric(value=float(value))


def anchor_records(pair_id, ratings, responses, pick_scores, *, seed, arm):
    """Two records per prompt. Store votes relative to the displayed first item.

    ratings is a pair of geometry/adherence mappings, responses maps each VLM
    to its two single scores followed by AB and BA. Invalid outputs are
    separately coded, including partial refusals.
    """
    from meshforge.eval.replay import AssetEvalRecord

    def parsed(answer, axis, choices):
        parts = answer.strip().upper().split()
        token = parts[axis] if len(parts) == 2 else ""
        return _score(choices.get(token), "refusal" if token == "U" else "invalid_output")

    for i in range(2):
        metrics = {"PickScore": _score(pick_scores[i])}
        for model, answers in responses.items():
            for j, axis in enumerate(AXES):
                metrics[f"{model}_{axis}"] = parsed(answers[i], j, {"1": 1, "2": 2, "3": 3})
                metrics[f"{model}_vote_{axis}"] = parsed(
                    answers[2 + i], j, {"A": 1, "T": 0, "B": -1}
                )
        yield AssetEvalRecord(
            study="anchor",
            item_id=f"{pair_id}-{i}",
            source_id=pair_id,
            arm=arm,
            seed=seed,
            source="DB-3DME",
            condition="AB" if i == 0 else "BA",
            predictions={k: ratings[i][k] for k in AXES},
            metrics=metrics,
        )


def _image_change(base, variant):
    """Mean absolute RGB error and changing foreground fraction over all views."""
    mask = (base[..., 3] > 127) | (variant[..., 3] > 127)
    if not np.any(mask):
        raise ValueError("No visible foreground")
    delta = np.abs(base[..., :3].astype(float) - variant[..., :3]) / 255
    return float(delta[mask].mean()), float((delta.max(axis=-1)[mask] > 1 / 255).mean())


def controlled_records(
    directory, *, source_id, source, category, role, split, seed, arm, siglip_text, scale, bias
):
    """Package six-view measurements and independent controls as typed records.

    The cache contains render_controls outputs, a features.npz with per-view
    SigLIP/DINO/PickScore predictions, Uni3D cosines and blind VLM answers.
    No image, raw caption, path or source metadata enters the replay log.
    """
    import json

    from PIL import Image
    from scipy.special import expit

    from meshforge.eval.replay import AssetEvalRecord, Metric

    root = Path(directory)
    audit = json.loads((root / "audit.json").read_text())
    measured = json.loads((root / "intervention.json").read_text())
    uni = json.loads((root / "uni3d.json").read_text())
    vlm = {k: json.loads((root / f"{k}.json").read_text()) for k in VLMS}
    with np.load(root / "features.npz", allow_pickle=False) as file:
        features = dict(file)
    names = features["names"].tolist()

    def views(name):
        return np.stack(
            [np.asarray(Image.open(root / f"{name}_{i}.png").convert("RGBA")) for i in range(6)]
        )

    def wrap(condition, tier=0, **kwargs):
        return AssetEvalRecord(
            item_id=f"{source_id}-{condition}-{tier}",
            source_id=source_id,
            source=source,
            category=category,
            role=role,
            split=split,
            study="controlled",
            arm=arm,
            seed=seed,
            condition=condition,
            tier=tier,
            **kwargs,
        )

    def vlm_score(model, key):
        answer = vlm[model][key].strip()
        return _score(
            int(answer) if answer in list("12345") else None,
            "refusal" if answer == "U" else "invalid_output",
        )

    clean = views("clean")
    relit = [views(f"relight{i}_0") for i in range(2)]
    for defect in ("clean", *DEFECTS):
        for tier in [0] if defect == "clean" else [1, 2, 3]:
            pose = defect == "pose_extrinsic_error"
            semantic = defect == "semantic_caption_drift"
            name = (
                "clean" if not tier or pose or semantic else f"{TEXTURES.get(defect, defect)}{tier}"
            )
            geo = audit["clean"]
            magnitude = (
                tier if semantic else (measured[defect][tier - 1] if defect in measured else 0)
            )
            visible = None
            if defect.startswith("topology_"):
                change = audit[name]
                if change is None:
                    yield wrap(defect, tier, status="not_applicable", reason="infeasible_area")
                    continue
                magnitude, visible, geo = change["magnitude"], change["affected"], change["metrics"]
            if defect == "texture_uv_shift":
                geo = audit[name]
            index = names.index(name)
            vectors = features["S"][index]
            probs = expit((vectors @ siglip_text[tier if semantic else 0]) * scale + bias)
            cos = uni[name][tier if semantic else 0]
            metrics = {k: _score(v) for k, v in geo.items()}
            pick = features["PickScore"][index]
            metrics.update(
                SigLIP=_score(probs.mean()),
                Uni3D=_score(cos),
                PickScore=_score(pick.mean()),
                DINOv2=_score(features["consistency"][index]),
            )
            for model in VLMS:
                metrics[model] = vlm_score(model, name)
                if semantic or not tier:
                    metrics[model + "_caption"] = vlm_score(model, f"cap{tier}")
            predictions = {"pick_views": pick.tolist(), "siglip_views": probs.tolist()}
            if not semantic and not pose:
                mae, fraction = _image_change(clean, clean if not tier else views(name))
                metrics["masked_rgb_mae"] = _score(mae)
                predictions["changed_pixels"] = fraction
                if visible is None:
                    visible = fraction
            if not tier or pose:
                residual = audit["residual_px"][tier]
                metrics["reprojection_px"] = (
                    _score(residual)
                    if residual is not None
                    else Metric(status="not_applicable", reason="occluded")
                )
                predictions.update(
                    correspondences=audit["correspondences"], foreground=audit["foreground"]
                )
                if pose:
                    # Three of six camera records are corrupted. The pixels are unchanged.
                    visible = 0
                    predictions["affected_views"] = 3
            if not tier or defect == "material_baked_shadow":
                errors = [
                    _image_change(base, views(f"relight{i}_{tier}"))[0]
                    for i, base in enumerate(relit)
                ]
                predictions["relight_errors"] = errors
                metrics["relight_mae"] = _score(np.mean(errors))
            pooled = {}
            if (not tier and role != "extra") or (
                tier == 3 and role == "test" and defect in TEXTURES
            ):
                vector = vectors.mean(axis=0)
                pooled = {
                    "siglip": (vector / np.linalg.norm(vector)).tolist(),
                    "dino": features["D"][index].mean(axis=0).tolist(),
                }
            yield wrap(
                defect,
                tier,
                magnitude=magnitude,
                visible_area=visible,
                metrics=metrics,
                predictions=predictions,
                features=pooled,
            )
    seam = {k: _score(v) for k, v in audit["seam_split"].items()}
    mae, fraction = _image_change(clean, views("seam"))
    seam["masked_rgb_mae"] = _score(mae)
    errors = [_image_change(base, views(f"relight{i}_seam"))[0] for i, base in enumerate(relit)]
    seam["relight_mae"] = _score(np.mean(errors))
    yield wrap(
        "seam_split", metrics=seam, visible_area=fraction, predictions={"relight_errors": errors}
    )
    yield wrap("anisotropic", metrics={k: _score(v) for k, v in audit["anisotropic"].items()})
    for name in STYLES:
        pick = features["PickScore"][names.index(name)]
        yield wrap(
            name,
            metrics={"PickScore": _score(pick.mean())},
            predictions={"pick_views": pick.tolist()},
        )


def rank_diagnostics(scores, *, higher_is_better=False):
    """Within-object monotonicity. Keep ties separate and constants undefined.

    Clean is tier zero. A severe miss means no directional degradation vs.
    clean. This is deliberately distinct from passing a deployment threshold.
    """
    x = np.asarray(scores, float)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError("Expected clean and three finite tier scores")
    if higher_is_better:
        x = -x
    delta = np.diff(x)
    result = {
        "adjacent_inversion": float((delta < 0).mean()),
        "adjacent_tie": float((delta == 0).mean()),
        "severe_miss": float(x[-1] <= x[0]),
        "constant": float(np.ptp(x) == 0),
    }
    if result["constant"]:
        return dict(**result, spearman=None, kendall_b=None)
    # Average ranks, followed by the tie-adjusted concordance denominator.
    signs = np.sign(x[:, None] - x)
    ranks = signs.sum(axis=1) / 2
    target = np.arange(4) - 1.5
    rho = (ranks @ target) / (np.linalg.norm(ranks) * np.linalg.norm(target))
    pairs = signs[np.tril_indices(4, -1)]
    tau = pairs.sum() / np.sqrt(len(pairs) * np.count_nonzero(pairs))
    return dict(**result, spearman=float(np.clip(rho, -1, 1)), kendall_b=float(tau))


def _higher(name, defect):
    return name in {
        *VLMS,
        "PickScore",
        "SigLIP",
        "DINOv2",
        "Uni3D",
        "is_watertight",
        "uv_present",
        "texture_present",
        "bounds_canonical",
        "front_axis_aligned",
    } or (defect == "topology_holes" and name in {"face_count", "vertex_count"})


def _value(row, name):
    if row is None or row.status != "ok":
        return None
    metric = row.metrics.get(name)
    return metric.value if metric else None


def _series(objects, defect, name):
    metric = name + "_caption" if name in VLMS and defect == "semantic_caption_drift" else name
    return [
        (
            source,
            [
                _value(rows.get(key), metric)
                for key in [("clean", 0), *((defect, i) for i in (1, 2, 3))]
            ],
        )
        for source, rows in objects.items()
    ]


def _matrix(objects, dev, options):
    from meshforge.eval.replay import cluster_means

    matrix = {}
    for defect in DEFECTS:
        names = {
            name
            for rows in objects.values()
            for (key, _), row in rows.items()
            if key == defect
            for name in row.metrics
            if not name.endswith("_caption")
        }
        matrix[defect] = {}
        for name in sorted(names):
            high = _higher(name, defect)
            sign = -1 if high else 1
            reference = [sign * x[0] for _, x in _series(dev, defect, name) if x[0] is not None]
            cutoff = float(np.quantile(reference, 0.95, method="higher")) if reference else None
            stats = []
            for source, x in _series(objects, defect, name):
                complete = None not in x
                scores = (
                    rank_diagnostics(x, higher_is_better=high)
                    if complete
                    else {
                        "spearman": None,
                        "kendall_b": None,
                        "adjacent_inversion": None,
                        "adjacent_tie": None,
                        "severe_miss": None,
                        "constant": None,
                    }
                )
                scores["complete"] = int(complete)
                for j in range(1, 4):
                    if x[0] is not None and x[j] is not None:
                        scores[f"tier{j}_delta"] = x[j] - x[0]
                        scores[f"tier{j}_worse"] = int(sign * (x[j] - x[0]) > 0)
                        scores[f"tier{j}_tie"] = int(x[j] == x[0])
                if x[0] is not None and x[-1] is not None:
                    scores["severe_miss"] = int(sign * (x[-1] - x[0]) <= 0)
                if cutoff is not None:
                    if x[0] is not None:
                        scores["baseline_alert"] = int(sign * x[0] > cutoff)
                    if x[-1] is not None:
                        scores["severe_pass"] = int(sign * x[-1] <= cutoff)
                stats.append((source, scores))
            summaries = cluster_means(stats, **options)
            n = sum(row["complete"] for _, row in stats)
            constants = sum(row["constant"] or 0 for _, row in stats)
            flag = (
                "no_complete_series"
                if not n
                else "constant"
                if constants == n
                else "mostly_constant"
                if constants >= n / 2
                else "variable"
            )
            matrix[defect][name] = {
                "objects": len(stats),
                "complete": n,
                "constants": int(constants),
                "sensitivity": flag,
                "alert_if": "below" if high else "above",
                "dev_cutoff": sign * cutoff if cutoff is not None else None,
                "statistics": summaries,
                "by_object": {source: [row[k] for k in OBJECT_COLUMNS] for source, row in stats},
            }
    return matrix


OBJECT_COLUMNS = (
    "spearman",
    "kendall_b",
    "adjacent_inversion",
    "adjacent_tie",
    "severe_miss",
    "constant",
)


def _controls(objects, options, matrix):
    from meshforge.eval.replay import cluster_means

    data = []
    for source, rows in objects.items():
        clean = rows["clean", 0]
        scores = {}
        base = _value(clean, "PickScore")
        for metric in ("masked_rgb_mae", "relight_mae"):
            scores["seam_split_" + metric] = _value(rows.get(("seam_split", 0)), metric)
        for key in ("clean", *STYLES):
            score = _value(rows.get((key, 0)), "PickScore")
            if score is not None:
                scores[key + "_reject"] = int(score < 0.3)
                if base is not None:
                    scores[key + "_score_delta"] = score - base
                    scores[key + "_reject_delta"] = int(score < 0.3) - int(base < 0.3)
                    if base >= 0.3:
                        scores[key + "_new_reject"] = int(score < 0.3)
        for key in ("seam_split", "anisotropic"):
            for metric in ("uv_anisotropic_fraction", "uv_stretch_ratio"):
                a, b = _value(clean, metric), _value(rows.get((key, 0)), metric)
                if a is not None and b is not None:
                    scores[key + "_" + metric + "_increase"] = int(b - a > 1e-6)
                    scores[key + "_" + metric + "_delta"] = b - a
                    limit = matrix["texture_uv_shift"].get(metric, {}).get("dev_cutoff")
                    if limit is not None:
                        scores[key + "_" + metric + "_alert"] = int(b > limit)
        for metric in (
            "open_boundary_edges",
            "non_manifold_edges",
            "flipped_normal_ratio",
            "self_intersection_ratio",
        ):
            for key in (
                "clean",
                "topology_holes",
                "topology_flipped_normals",
                "topology_self_intersection",
            ):
                x = _value(rows.get((key, 0 if key == "clean" else 3)), metric)
                if x is not None:
                    scores[key + "_" + metric + "_positive"] = int(x > 0)
        data.append((source, scores))
    return cluster_means(data, **options)


def _coverage(objects):
    from collections import Counter

    result = {}
    for defect in DEFECTS:
        result[defect] = {}
        for tier in (1, 2, 3):
            rows = [x[defect, tier] for x in objects.values()]
            data = dict(Counter(row.status for row in rows))
            for key in ("magnitude", "visible_area"):
                vals = [getattr(row, key) for row in rows if getattr(row, key) is not None]
                data[key] = (
                    {
                        "n": len(vals),
                        "min": min(vals),
                        "median": float(np.median(vals)),
                        "max": max(vals),
                    }
                    if vals
                    else None
                )
            result[defect][str(tier)] = data
    return result


def operating_points(objects, *, replicates=1000, seed=120):
    """Explicit engineering tolerances, separate from baseline quantiles.

    RGB and relighting require matched, nominally identical references.
    A one-pixel pose tolerance assumes independent pixel correspondences
    and the study resolution. No threshold is fitted on held-out scores.
    """
    from meshforge.eval.replay import cluster_means

    proposals = {
        "topology_holes": ("open_boundary_edges", 0),
        "topology_self_intersection": ("self_intersection_ratio", 0),
        "topology_flipped_normals": ("flipped_normal_ratio", 0),
        "texture_uv_shift": ("masked_rgb_mae", 1 / 255),
        "texture_blur": ("masked_rgb_mae", 1 / 255),
        "material_baked_shadow": ("relight_mae", 1 / 255),
        "pose_extrinsic_error": ("reprojection_px", 1.0),
    }
    result = {}
    for defect, (metric, threshold) in proposals.items():
        trials = []
        for source, scores in _series(objects, defect, metric):
            if metric in {"masked_rgb_mae", "relight_mae"}:
                scores[0] = _value(objects[source].get(("seam_split", 0)), metric)
            alerts = {
                f"tier{i}": None if value is None else int(value > threshold)
                for i, value in enumerate(scores)
            }
            trials.append((source, alerts))
        result[defect] = {
            "metric": metric,
            "threshold": threshold,
            "alerts": cluster_means(trials, replicates=replicates, seed=seed),
        }
    return result


def _ordinal_interval(labels, scores, replicates, seed):
    """Tau-b on pooled items, resampling complete prompt pairs."""
    from scipy.stats import kendalltau

    from meshforge.sequence.paired_eval import _interval

    x, y = np.asarray(labels, float), np.asarray(scores, float)

    def tau(indices):
        a, b = x[indices].ravel(), y[indices].ravel()
        keep = np.isfinite(b)
        if keep.sum() < 2 or not np.ptp(a[keep]) or not np.ptp(b[keep]):
            return np.nan
        return kendalltau(a[keep], b[keep], variant="b").statistic

    rng = np.random.default_rng(seed)
    draws = rng.integers(len(x), size=(replicates, len(x)))
    vals = np.array([tau(np.arange(len(x))), *(tau(row) for row in draws)])
    return dict(n=int(np.isfinite(y).sum()), **_interval(vals))


def human_anchor(rows, *, replicates=1000, seed=120):
    """Raw ordinal and direct paired evaluations are intentionally separate.

    For strict human wins, score valid orders (ties count as misses) and
    report the rate where *both* orders chose the human winner. A flip is
    a changed asset preference after mapping BA back to AB, including tie
    transitions. Abstention never counts as agreement.
    """
    from collections import defaultdict

    from meshforge.eval.replay import cluster_means

    groups = defaultdict(dict)
    for row in rows:
        if row.condition in groups[row.source_id]:
            raise ValueError("Duplicate prompt orientation")
        groups[row.source_id][row.condition] = row
    if any(set(g) != {"AB", "BA"} for g in groups.values()):
        raise ValueError("Every prompt needs both orders")
    output = {"prompts": len(groups), "items": len(rows), "judges": {}}
    for model in (*VLMS, "PickScore"):
        output["judges"][model] = {}
        for axis in AXES:
            labels, scores, obs = [], [], []
            strict = 0
            for prompt, pair in sorted(groups.items()):
                a, b = pair["AB"], pair["BA"]
                truth = [r.predictions[axis] for r in (a, b)]
                if not all(x in (1, 2, 3) for x in truth):
                    raise ValueError("Anchor labels must use the 1–3 scale")
                labels.append(truth)
                key = model if model == "PickScore" else f"{model}_{axis}"
                x, y = (_value(row, key) for row in (a, b))
                scores.append([x, y])
                target = np.sign(truth[0] - truth[1])
                strict += int(target != 0)

                def rate(metric, reason, records=(a, b)):
                    return (
                        sum(
                            r.metrics[metric].reason == reason
                            for r in records
                            if metric in r.metrics
                        )
                        / 2
                    )

                stats = {
                    "ordinal_refusal": rate(key, "refusal"),
                    "ordinal_invalid": rate(key, "invalid_output"),
                    "ordinal_coverage": 1 - [x, y].count(None) / 2,
                }
                if target and None not in (x, y):
                    stats["ordinal_pair_accuracy"] = int(np.sign(x - y) == target)
                if model == "PickScore":
                    ab = np.sign(x - y) if None not in (x, y) else None
                    ba = None if ab is None else -ab
                else:
                    ab, ba = (_value(row, f"{model}_vote_{axis}") for row in (a, b))
                stats["pair_refusal"] = rate(f"{model}_vote_{axis}", "refusal")
                stats["pair_invalid"] = rate(f"{model}_vote_{axis}", "invalid_output")
                valid = ab is not None and ba is not None
                stats["pair_coverage"] = int(valid)
                if target:
                    stats["strict_coverage"] = int(valid)
                if valid:
                    stats["flip"] = int(ab != -ba)
                    stats["strict_reversal"] = int(ab == ba and ab != 0)
                    stats["tie_rate"] = (int(ab == 0) + int(ba == 0)) / 2
                    if model != "PickScore":
                        stats["first_position"] = (int(ab == 1) + int(ba == 1)) / 2
                    if target:
                        stats["pair_accuracy"] = (int(ab == target) + int(-ba == target)) / 2
                        stats["both_correct"] = int(ab == target and -ba == target)
                obs.append((prompt, stats))
            estimates = cluster_means(obs, replicates=replicates, seed=seed)
            tau = _ordinal_interval(labels, scores, replicates, seed)
            accuracy = estimates.get("pair_accuracy", {}).get("ci95")
            flip = estimates.get("flip", {}).get("estimate")
            coverage = estimates.get("strict_coverage", {}).get("estimate")
            output["judges"][model][axis] = {
                "tau_b": tau,
                "strict_human_pairs": strict,
                "human_ties": len(groups) - strict,
                "deterministic_order": model == "PickScore",
                "statistics": estimates,
                "passes_gate": bool(
                    accuracy
                    and accuracy[0] > 0.60
                    and flip is not None
                    and flip <= 0.10
                    and coverage is not None
                    and coverage >= 0.90
                ),
            }
    return output


def _distance_draws(siglip, dino, x, y, bandwidth):
    """Paired empirical distances via Gram matrices, including singular FID.

    x and y index rows of the same stacked feature bank. Each row of x/y
    gives one equal-size comparison. Use exact off-diagonal U-statistics.
    """
    n = x.shape[1]

    def block(matrix, a, b):
        return matrix[a[:, :, None], b[:, None, :]]

    result = {}
    k = siglip @ siglip.T
    dist = np.maximum(0, k.diagonal()[:, None] + k.diagonal() - 2 * k)
    for key, sigma in (("default", 10.0), ("tuned", bandwidth)):
        kernel = np.exp(dist / (-2 * sigma**2))
        within = (block(kernel, x, x).sum((1, 2)) + block(kernel, y, y).sum((1, 2)) - 2 * n) / (
            n * (n - 1)
        )
        result[key] = 1000 * (within - 2 * block(kernel, x, y).mean((1, 2)))
    gram = dino @ dino.T
    xy = block(gram, x, y)
    a, b = block(gram, x, x).mean((1, 2)), block(gram, y, y).mean((1, 2))
    ab = xy.mean((1, 2))
    trace = (gram.diagonal()[x].sum(1) + gram.diagonal()[y].sum(1) - n * (a + b)) / (n - 1)
    centered = xy - xy.mean(1, keepdims=True) - xy.mean(2, keepdims=True) + ab[:, None, None]
    root = np.linalg.svd(centered, compute_uv=False).sum(1) / (n - 1)
    result["fid"] = np.maximum(0, a + b - 2 * ab + trace - 2 * root)
    return result


def distribution_curves(dev, reference, blank, test, *, replicates=1000, seed=120):
    """Matched clean controls and progressive replacement with severe variants.

    Each row in the three held-out populations has a unique source_id.
    Input test values are dictionaries keyed by condition, with 'clean'
    plus one or more corruptions. A matched triplet (not a camera) is the
    bootstrap unit. Reuse draws across metrics, levels and controls.
    """
    from scipy.spatial.distance import pdist

    from meshforge.sequence.paired_eval import _interval

    n = len(reference)
    if n < 2 or n != len(blank) or n != len(test) or len(dev) < 2 or replicates < 1:
        raise ValueError("Need equal held-out groups, independent dev data and positive replicates")
    conditions = sorted(set(test[0]) - {"clean"})
    if not conditions or any(set(r) != {"clean", *conditions} for r in test):
        raise ValueError("Incomplete contamination series")
    cohorts = [
        reference,
        blank,
        [r["clean"] for r in test],
        *[[r[k] for r in test] for k in conditions],
    ]
    ids = [row.source_id for rows in (dev, *cohorts[:3]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Source reused across distribution cohorts")

    def key(r):
        return r.source, r.category, r.source_id

    cohorts = [sorted(c, key=key) for c in cohorts]
    ids_ref = cohorts[2]
    for cohort in cohorts:
        if sorted(key(r)[:2] for r in cohort) != sorted(key(r)[:2] for r in reference):
            raise ValueError("Category or source composition mismatch")
    if any(c[i].source_id != ids_ref[i].source_id for c in cohorts[3:] for i in range(n)):
        raise ValueError("Perturbations must retain test source identity")
    bandwidth = float(np.median(pdist([r.features["siglip"] for r in dev])))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Collapsed development embeddings")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    bank = [cohort[i] for cohort in cohorts for i in order]
    sig, dino = (np.asarray([r.features[k] for r in bank], float) for k in ("siglip", "dino"))
    if not np.allclose(np.linalg.norm(sig, axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit SigLIP embeddings")
    levels = np.unique(np.rint(np.linspace(0, n, 5)).astype(int))
    # Resample within each randomized increment so a duplicated object
    # never appears both clean and damaged at the same contamination level.
    draws = np.vstack(
        (
            np.arange(n),
            np.column_stack(
                [
                    rng.integers(start, stop, size=(replicates, stop - start))
                    for start, stop in itertools.pairwise(levels)
                ]
            ),
        )
    )

    def distances(indices):
        return _distance_draws(sig, dino, indices, draws, bandwidth)

    def level_interval(values):
        # Repeated observations change the finite-sample U-statistic and
        # covariance rank. Expose shifts of the bootstrap distribution.
        return {**_interval(values), "bootstrap_bias": float(values[1:].mean() - values[0])}

    null = distances(draws + n)
    output = {
        "n": n,
        "dev_n": len(dev),
        "sigma": bandwidth,
        "default_sigma": 10.0,
        "levels": levels.tolist(),
        "blank": {k: level_interval(v) for k, v in null.items()},
        "curves": {},
        "metric_disagreement": {},
    }
    for index, condition in enumerate(conditions):
        all_scores = []
        for level in levels:
            # The empirical order is fixed. Each bootstrap draw contains
            # exactly 'level' damaged slots and the same reference slots.
            indices = draws + 2 * n
            indices[:, :level] += (1 + index) * n
            all_scores.append(distances(indices))
        outputs = {}
        ranks = {}
        for k in null:
            values = np.column_stack([s[k] for s in all_scores])
            adjacent = np.diff(values, axis=1)
            i, j = np.triu_indices(len(levels), 1)
            order_sign = np.sign(values[:, j] - values[:, i])
            ranks[k] = order_sign
            comparable = order_sign[0] != 0
            flip = (
                np.mean(order_sign[1:, comparable] * order_sign[0, comparable] < 0)
                if comparable.any()
                else None
            )
            outputs[k] = {
                "curve": [level_interval(v) for v in values.T],
                "change_vs_clean": _interval(values[:, -1] - values[:, 0]),
                "change_vs_blank": _interval(values[:, -1] - null[k]),
                "adjacent_inversion": _interval((adjacent < 0).mean(1)),
                "rank_flip": float(flip) if flip is not None else None,
            }
        output["curves"][condition] = outputs
        output["metric_disagreement"][condition] = {
            f"{a}_vs_{b}": _interval((ranks[a] * ranks[b] < 0).mean(1))
            for a, b in itertools.combinations(ranks, 2)
        }
    return output


def calibration_summary(rows, *, replicates=1000, seed=120):
    """Rebuild controlled, external-human and distribution tables offline."""
    from collections import Counter, defaultdict

    options = {"replicates": replicates, "seed": seed}
    result = {}
    anchor = [r for r in rows if r.study == "anchor"]
    if anchor:
        result["anchor"] = human_anchor(anchor, **options)
    splits = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row.study != "controlled":
            continue
        obj = splits[row.split][row.source_id]
        key = (row.condition, row.tier)
        if key in obj:
            raise ValueError("Duplicate intervention on source object")
        obj[key] = row
    if not splits:
        return result
    result["object_columns"] = list(OBJECT_COLUMNS)
    required = {("clean", 0), *((name, tier) for name in DEFECTS for tier in (1, 2, 3))}
    cohorts = defaultdict(list)
    for split, objects in splits.items():
        for obj in objects.values():
            if not required.issubset(obj):
                raise ValueError("Incomplete design: insert explicit missing conditions")
            clean = obj["clean", 0]
            if clean.role == "test":
                cohorts["test"].append(
                    {
                        "clean": clean,
                        **{
                            d: obj[d, 3]
                            for d in ("texture_uv_shift", "texture_blur", "material_baked_shadow")
                        },
                    }
                )
            elif clean.role in ("dev", "reference", "blank"):
                cohorts[clean.role].append(clean)
        matrix = _matrix(objects, splits.get("dev", {}), options)
        result[split] = {
            "objects": len(objects),
            "sources": dict(Counter(x["clean", 0].source for x in objects.values())),
            "coverage": _coverage(objects),
            "matrix": matrix,
            "controls": _controls(objects, options, matrix),
            "operating_points": operating_points(objects, **options),
        }
    if any(k in cohorts for k in ("reference", "blank", "test")):
        result["distribution"] = distribution_curves(
            cohorts["dev"], cohorts["reference"], cohorts["blank"], cohorts["test"], **options
        )
    return result
