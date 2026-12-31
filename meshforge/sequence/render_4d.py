"""Persistent Cycles sequence rendering, one Blender interpreter per GPU.

With SequenceRenderer(output_dir, hdri_path=..., num_gpus=4) as pool, call
pool.render_pair(sequence, intervention) for successive pairs. Each worker
builds one scene per sequence and renders whole timestamps, with the same
cameras, actors, lighting and seed for all four variants.

Outputs live under <pair>/<variant>/<frame index>/<camera>/. Pixel centers
are half integers, depth is optical-axis Z (sky = 0). The manifest maps
track keys to uint32 labels, reserving 0 for the environment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    # Run directly inside Blender without requiring the project dependencies.
    sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "ops")]
    import _blender_fused_worker as passes
    import bpy
    import vehicles
    from mathutils import Matrix

VARIANTS = ("A", "B", "AA", "color_ctrl")
CV_TO_BLENDER = np.diag([1.0, -1.0, -1.0, 1.0])


def pinhole(K, width, height):
    """Horizontal-fit sensor with principal offsets in image units."""
    k = np.asarray(K, dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(width, height) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1]
        or k[1, 0]
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Expected a finite, zero-skew pinhole and positive resolution")
    fx, fy = k[0, 0], k[1, 1]
    return {
        "lens_mm": fx * 36 / width,
        "aspect": fx / fy,
        "shift_x": (k[0, 2] - width / 2) / width,
        "shift_y": -(k[1, 2] - height / 2) / height,
    }


def _calibrate(scene, sensor):
    cam = scene.camera.data
    render = scene.render
    w, h = sensor["width"], sensor["height"]
    values = pinhole(sensor["K"], w, h)
    render.resolution_x, render.resolution_y = w, h
    ratio = values["aspect"]
    render.pixel_aspect_x = max(1, 1 / ratio)
    render.pixel_aspect_y = max(1, ratio)
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36
    cam.lens = values["lens_mm"]
    # Blender shifts the film gate (opposite sign), with both axes
    # normalized by sensor width, including pixel aspect on the Y axis.
    cam.shift_x = -values["shift_x"]
    cam.shift_y = -values["shift_y"] * ratio * h / w
    scene.camera.matrix_world = Matrix(
        (np.asarray(sensor["T_world_sensor"]) @ CV_TO_BLENDER).tolist()
    )
    bpy.context.view_layer.update()
    return np.array(
        scene.camera.calc_matrix_camera(
            bpy.context.evaluated_depsgraph_get(),
            x=w,
            y=h,
            scale_x=render.pixel_aspect_x,
            scale_y=render.pixel_aspect_y,
        )
    ) @ np.array(scene.camera.matrix_world.inverted())


def box_corners(lwh_m):
    """Eight local corners for a ground-anchored actor, in stable order."""
    return np.array([(x, y, z) for z in (0, 1) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]) * lwh_m


def _measure(projection, sensor, obj, dimensions):
    # Use Blender's actual projection and object, independent of K [R | t].
    points = box_corners(dimensions)
    clip = (
        np.column_stack([points, np.ones(len(points))])
        @ (projection @ np.array(obj.matrix_world)).T
    )
    if np.any(clip[:, 3] <= 0.01):
        return None
    ndc = clip[:, :2] / clip[:, 3:4]
    return ((ndc * [1, -1] + 1) * [sensor["width"] / 2, sensor["height"] / 2]).tolist()


def _material(name, color=None):
    finish = vehicles.FINISHES[name]
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    inputs = material.node_tree.nodes["Principled BSDF"].inputs
    rgb = finish.color if color is None else color
    inputs["Base Color"].default_value = (*rgb, 1)
    inputs["Roughness"].default_value = finish.roughness
    inputs["Metallic"].default_value = finish.metallic
    inputs["Coat Weight"].default_value = finish.coat
    return material


def _mesh(name, parts, palette, index):
    vertices, faces, labels = [], [], []
    for part in parts:
        offset = len(vertices)
        vertices.extend(part.vertices.tolist())
        faces.extend(tuple(i + offset for i in face) for face in part.faces)
        labels.extend(part.materials)
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    slots = {}
    for key in dict.fromkeys(labels):
        slots[key] = len(data.materials)
        data.materials.append(palette[key])
    data.polygons.foreach_set("material_index", np.array([slots[k] for k in labels], np.int32))
    data.update()
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.pass_index = index
    return ob


def _tread_points(objects):
    """Measure the four tire bottoms on the actual imported/built mesh."""
    vertices = np.array([v.co[:] for obj in objects for v in obj.data.vertices])
    points = []
    for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        quadrant = vertices[(vertices[:, 0] * x > 0) & (vertices[:, 1] * y > 0)]
        tread = quadrant[quadrant[:, 2] <= quadrant[:, 2].min() + 1e-6]
        points.append(tread.mean(axis=0))
    return np.array(points)


def _build_scene(job):
    passes._clear_scene()
    scene = bpy.context.scene
    config = job["config"]
    device = passes._gpu(scene, config["backend"])
    passes._lighting(scene, np.zeros(3), 10, config)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.compositor_device = "CPU"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 12
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 4
    scene.cycles.seed = job["seed"]
    scene.cycles.use_animated_seed = False
    scene.view_settings.view_transform = "AgX"
    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_object_index = True
    scene.camera = passes._object(bpy.data.cameras.new("Pinhole"), (0, 0, 0), np.array([1, 0, 0]))
    scene.camera.data.clip_start = 0.01
    scene.camera.data.clip_end = 2000
    passes._compositor(scene, Path(job["passes"]), {"id": "IndexOB", "z": "Depth"})

    palette = {key: _material(key) for key in vehicles.FINISHES}
    roads, markings = [], []
    for spec in job["roads"]:
        part = vehicles.build_road_proxy(**spec)
        if part.name == "lane_line":
            markings.append(part)
            continue
        road = _mesh(part.name, [part], palette, 0)
        if part.name == "road":
            roads.append(road)
    if markings:
        _mesh("lane lines", markings, palette, 0)
    actors, contacts = {}, {}
    for key, spec in job["actors"].items():
        index = spec["pass_index"]
        if "glb" in spec:
            actors[key] = vehicles.bind_glb(
                spec["glb"],
                spec["lwh_m"],
                license=spec["license"],
                forward_axis=spec.get("forward_axis", "+X"),
            )
            for mesh in actors[key]:
                mesh.pass_index = index
            contacts[key] = _tread_points(actors[key])
            continue
        colors = {**palette, "paint": _material("paint", spec.get("color"))}
        if key == job["occluder_id"]:
            low, high = vehicles.build_vehicle_pair(spec["lwh_m"], job["height_delta_m"])
            actors[key] = [
                _mesh(key, low.parts[:-1], colors, index),
                _mesh("roof A", low.parts[-1:], colors, index),
                _mesh("roof B", high.parts[-1:], colors, index),
            ]
            paint = colors["paint"].node_tree.nodes["Principled BSDF"].inputs["Base Color"]
        else:
            vehicle = vehicles.build_vehicle(spec["lwh_m"])
            actors[key] = [_mesh(key, vehicle.parts, colors, index)]
        contacts[key] = _tread_points(actors[key][:1])
    return scene, device, roads, actors, contacts, paint


def _ground_residuals(actors, contacts, roads):
    result = []
    for key, points in contacts.items():
        matrix = np.array(actors[key][0].matrix_world)
        for p in points @ matrix[:3, :3].T + matrix[:3, 3]:
            hits = [road.ray_cast(p + [0, 0, 10], (0, 0, -1)) for road in roads]
            distances = [abs(p[2] - hit.z) for ok, hit, *_ in hits if ok]
            result.append(float(min(distances)) if distances else None)
    return result


def _passes(scene, temp, labels, rgb=None):
    if rgb is not None:
        scene.render.filepath = str(rgb)
    bpy.ops.render.render(write_still=rgb is not None)
    indices = passes._consume_pass(temp, "id")[:, :, 0]
    # The perspective Depth pass in Cycles is camera-space Z in scene units,
    # including off-axis points. Both data passes are unfiltered.
    z = passes._consume_pass(temp, "z")[:, :, 0].copy()
    if not np.all((indices >= 0) & (indices < len(labels)) & (indices == np.floor(indices))):
        raise RuntimeError("Invalid or filtered object-index pass")
    z[z >= scene.camera.data.clip_end] = 0
    return labels[indices.astype(np.int32)], z


def _outside_count(scene, sensor, corners, temp, labels, target):
    """Count missing silhouette pixels using an integer-aligned overscan.

    Retain the original target-only render. Never substitute box area for
    projected area. Near-plane crossings and unsafe overscans fail closed.
    """
    if corners is None:
        return None
    w, h = sensor["width"], sensor["height"]
    x0, y0 = np.floor(np.min(corners, axis=0)).astype(int)
    x1, y1 = np.ceil(np.max(corners, axis=0)).astype(int)
    if x0 >= 0 and x1 <= w and y0 >= 0 and y1 <= h:
        return 0
    x0, y0, x1, y1 = x0 - 4, y0 - 4, x1 + 4, y1 + 4
    if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h or (x1 - x0) * (y1 - y0) > 16 * w * h:
        return None
    K = np.array(sensor["K"], dtype=float)
    K[:2, 2] -= [x0, y0]
    _calibrate(scene, {**sensor, "K": K, "width": int(x1 - x0), "height": int(y1 - y0)})
    ids, _ = _passes(scene, temp, labels)
    ids[max(0, -y0) : h - y0, max(0, -x0) : w - x0] = 0
    return int(np.count_nonzero(ids == target))


def _render_shard(job):
    scene, device, roads, actors, contacts, paint = _build_scene(job)
    base = tuple(paint.default_value)
    _, low, high = actors[job["occluder_id"]]
    target = job["target_id"]
    labels = np.zeros(len(actors) + 1, np.uint32)
    for spec in job["actors"].values():
        labels[spec["pass_index"]] = spec["instance_id"]
    target_label = job["actors"][target]["instance_id"]
    non_target = [ob for ob in scene.objects if ob.type == "MESH" and ob not in actors[target]]
    temp = Path(job["passes"])
    views = []
    need_reference = job["config"].get("unoccluded_reference", False)
    environment = [ob for ob in non_target if ob.pass_index == 0]
    for frame in job["frames"]:
        for key, objects in actors.items():
            for ob in objects:
                if key in frame["poses"]:
                    ob.matrix_world = Matrix(frame["poses"][key])
        bpy.context.view_layer.update()
        active = {key: contacts[key] for key in frame["poses"] if key in contacts}
        residuals = _ground_residuals(actors, active, roads)
        for name, sensor in frame["cameras"].items():
            for variant in job["variants"]:
                start = time.perf_counter()
                root = Path(job["output"]) / variant / f"{frame['index']:06d}" / name
                root.mkdir(parents=True, exist_ok=True)
                for ob in non_target:
                    ob.hide_render = False
                for key in actors.keys() - frame["poses"].keys():
                    for ob in actors[key]:
                        ob.hide_render = True
                low.hide_render, high.hide_render = variant == "B", variant != "B"
                paint.default_value = (0.68, 0.055, 0.02, 1) if variant == "color_ctrl" else base
                projection = _calibrate(scene, sensor)
                corners = {}
                for key in frame["poses"]:
                    dimensions = list(job["actors"][key]["lwh_m"])
                    if key == job["occluder_id"] and variant == "B":
                        dimensions[2] += job["height_delta_m"]
                    corners[key] = _measure(projection, sensor, actors[key][0], dimensions)
                scene.cycles.samples = job["config"]["samples"]
                scene.cycles.use_denoising = job["config"]["denoise"]
                ids, z = _passes(scene, temp, labels, root / "rgb.png")
                np.save(root / "instance_id.npy", ids, allow_pickle=False)
                np.save(root / "z_depth_m.npy", z, allow_pickle=False)
                passes._write_png(
                    root / "visible_mask.png", (ids == target_label).astype(np.uint8) * 255
                )

                # Repeat the isolated render independently for every variant.
                for ob in non_target:
                    ob.hide_render = True
                scene.cycles.samples = 1
                scene.cycles.use_denoising = False
                isolated, _ = _passes(scene, temp, labels)
                full = isolated == target_label
                passes._write_png(root / "amodal_mask.png", full.astype(np.uint8) * 255)
                outside = _outside_count(scene, sensor, corners[target], temp, labels, target_label)
                reference = False
                if need_reference and variant == "A" and outside is not None:
                    area = np.count_nonzero(full)
                    if area >= 256 * full.size / (960 * 540) and area >= 4 * outside:
                        # A real road-plus-target control even for clips whose
                        # projected actors never separate. Keep its own ID mask.
                        _calibrate(scene, sensor)
                        for ob in environment:
                            ob.hide_render = False
                        ids_ref, _ = _passes(scene, temp, labels)
                        passes._write_png(
                            root / "reference_mask.png",
                            (ids_ref == target_label).astype(np.uint8) * 255,
                        )
                        reference = True
                        need_reference = False
                views.append(
                    {
                        "index": frame["index"],
                        "timestamp_ns": frame["timestamp_ns"],
                        "camera": name,
                        "variant": variant,
                        "path": str(root.relative_to(job["output"])),
                        "outside_pixels": outside,
                        "unoccluded_reference": reference,
                        "blender_corners": corners,
                        "contact_residuals_m": residuals,
                        "seconds": time.perf_counter() - start,
                    }
                )
    return {"device": device, "pid": os.getpid(), "views": views}


def _identifier(value):
    name = str(value)
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("Invalid path component")
    return name


def _rigid(matrix):
    pose = np.asarray(matrix, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Expected a rigid right-handed transform")
    return pose


def _sensor(sample):
    k = sample.get("intrinsics", {})
    if sample.get("camera_model", "pinhole") != "pinhole" or any(k.get("distortion", ())):
        raise ValueError("Rectified pinhole calibration required")
    K = sample.get("K")
    if K is None:
        K = [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]
    w, h = sample["width"], sample["height"]
    pinhole(K, w, h)
    pose = sample.get("T_world_sensor")
    if "T_ego_sensor" in sample:
        derived = _rigid(sample["T_world_ego"]) @ _rigid(sample["T_ego_sensor"])
        if pose is not None and not np.allclose(pose, derived, atol=1e-5, rtol=0):
            raise ValueError("Inconsistent camera poses")
        pose = derived if pose is None else pose
    return {
        "K": np.asarray(K).tolist(),
        "width": w,
        "height": h,
        "T_world_sensor": _rigid(pose).tolist(),
    }


def _record(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    return dict(value)


def _map_proxies(elements):
    """Accept explicit centerlines and the paired boundaries in metric fixtures."""
    kinds = {"3d_lanes": "lane_line", "3d_road_boundaries": "curb", "3d_poles": "pole"}
    roads = []
    boundaries = []
    for element in elements:
        source = element.get("kind", element.get("type", "road"))
        kind = kinds.get(source, source)
        if kind not in ("road", "pole", "curb", "lane_line"):
            continue
        points = element.get("points", element.get("points_m", element.get("vertices")))
        for line in element.get("polylines", [points]):
            line = np.asarray(line, dtype=float)
            if source == "3d_road_boundaries":
                boundaries.append(line)
            roads.append(
                {
                    "kind": kind,
                    "points": line.tolist(),
                    "width_m": element.get("width_m"),
                    "height_m": element.get("height_m"),
                }
            )
    if len(boundaries) == 2 and not any(r["kind"] == "road" for r in roads):
        a, b = boundaries
        if a.shape == b.shape:
            widths = np.linalg.norm(a - b, axis=1)
            if np.allclose(widths, widths[0]) and widths[0] > 0:
                roads.append(
                    {"kind": "road", "points": ((a + b) / 2).tolist(), "width_m": float(widths[0])}
                )
    return roads


def prepare_pair(sequence, intervention):
    """Normalize SequenceRecord/InterventionPair or equivalent flat dictionaries.

    Camera rows accept K or scalar intrinsics. Track rows may also supply
    instance_id, linear RGB color, or a local CC glb, license and forward_axis.
    Visibility labels are kept lossless even beyond Blender's pass-index range.
    """
    seq, pair = _record(sequence), _record(intervention)
    if (
        pair.get("status") == "rejected"
        or pair.get("sequence_id", seq["sequence_id"]) != seq["sequence_id"]
    ):
        raise ValueError("Rejected or mismatched intervention")
    target = str(pair.get("target_track_id", pair.get("target_id")))
    occluder = str(pair.get("occluder_track_id", pair.get("occluder_id")))
    delta = pair["height_delta_m"]
    if target == occluder or delta not in (0.4, 0.8):
        raise ValueError("Invalid intervention")
    cameras = [_record(c) for c in seq["cameras"]]
    times = list(pair.get("window_timestamps_ns", sorted({c["timestamp_ns"] for c in cameras})))
    names = set(pair.get("camera_ids", [c["sensor_id"] for c in cameras]))
    if not names or not times or times != sorted(set(times)):
        raise ValueError("Expected a nonempty, strictly increasing time grid")
    frames = {
        t: {"index": i, "timestamp_ns": t, "cameras": {}, "poses": {}} for i, t in enumerate(times)
    }
    for c in cameras:
        ts, key = c["timestamp_ns"], _identifier(c["sensor_id"])
        if ts not in frames or key not in names:
            continue
        if key in frames[ts]["cameras"]:
            raise ValueError("Duplicate camera sample")
        camera = _sensor(c)
        if "K" not in c and seq.get("world_frame") == "local_flu":
            # SensorSample uses integer pixel centers. The film gate starts
            # half a pixel earlier, so its center coordinates are +0.5.
            camera["K"][0][2] += 0.5
            camera["K"][1][2] += 0.5
        frames[ts]["cameras"][key] = camera
    actors = {}
    for row in seq["tracks"]:
        state = _record(row)
        ts, key = state["timestamp_ns"], str(state["track_id"])
        if ts not in frames or not state.get("validity", True):
            continue
        dims = np.asarray(state["lwh_m"], dtype=float)
        if dims.shape != (3,) or not np.isfinite(dims).all() or min(dims) <= 0:
            raise ValueError("Invalid lwh_m")
        matrix = _rigid(state["T_world_object"]).copy()
        anchor = state.get("origin_convention", "bottom_center")
        if anchor == "box_center":
            matrix[:3, 3] -= matrix[:3, 2] * (dims[2] / 2)
        elif anchor != "bottom_center":
            raise ValueError("Unknown anchor")
        if key in frames[ts]["poses"]:
            raise ValueError("Duplicate track sample")
        frames[ts]["poses"][key] = matrix.tolist()
        spec = {"lwh_m": dims.tolist()}
        for attr in ("instance_id", "color", "glb", "license", "forward_axis"):
            if state.get(attr) is not None:
                spec[attr] = state[attr]
        if "glb" in spec:
            if key == occluder:
                raise ValueError("Nested intervention requires the procedural occluder")
            spec["glb"] = str(Path(spec["glb"]).resolve())
        if actors.setdefault(key, spec) != spec:
            raise ValueError("Changing track geometry or materials within a sequence")
    for frame in frames.values():
        if names != frame["cameras"].keys() or not {target, occluder} <= frame["poses"].keys():
            raise ValueError("Unsynchronized camera or missing pair actor")
    if len(actors) > 32767:
        raise ValueError("Too many objects for the Blender index pass")
    if "base_binding" in pair or "variant_binding" in pair:
        if not {"base_binding", "variant_binding"} <= pair.keys():
            raise ValueError("Both intervention bindings are required")
        low = _record(pair["base_binding"])
        high = _record(pair["variant_binding"])
        if (
            any(
                not np.array_equal(low.get(k), high.get(k))
                for k in ("anchor_convention", "forward_axis", "unit_scale", "transform_4x4")
            )
            or not np.allclose(low["dimensions_m"], actors[occluder]["lwh_m"], rtol=0)
            or not np.allclose(
                np.subtract(high["dimensions_m"], low["dimensions_m"]), [0, 0, delta], rtol=0
            )
        ):
            raise ValueError("Asset binding disagrees with roof intervention")
    used = [s["instance_id"] for s in actors.values() if "instance_id" in s]
    if len(set(used)) != len(used) or any(
        type(i) is not int or not 0 < i <= 0xFFFFFFFF for i in used
    ):
        raise ValueError("Instance labels must be unique nonzero uint32 values")
    reserved = set(used)
    available = (i for i in range(1, 2 * len(actors) + 1) if i not in reserved)
    for i, key in enumerate(sorted(actors), 1):
        actors[key]["pass_index"] = i
        if "instance_id" not in actors[key]:
            actors[key]["instance_id"] = next(available)
    return {
        "sequence_id": seq["sequence_id"],
        "pair_id": _identifier(pair["pair_id"]),
        "target_id": target,
        "occluder_id": occluder,
        "height_delta_m": delta,
        "seed": int(pair.get("seed", seq.get("seed", 0))),
        "actors": actors,
        "frames": list(frames.values()),
        "roads": _map_proxies(seq.get("map_elements", ())),
    }


def _serve():
    for line in sys.stdin:
        directory = Path(json.loads(line))
        try:
            job = json.loads((directory / "job.json").read_text())
            reply = json.dumps(_render_shard(job), allow_nan=False)
        except Exception:  # noqa: BLE001 - return tracebacks across the process boundary
            reply = json.dumps({"error": traceback.format_exc()})
        tmp = directory / "result.tmp"
        tmp.write_text(reply)
        tmp.replace(directory / "result.json")


class _Worker:
    """Small on-disk RPC keeps large frame tables out of limited pipe buffers."""

    def __init__(self, gpu, blender, threads, timeout):
        self.gpu = gpu
        self.args = [
            str(blender),
            "-b",
            "--factory-startup",
            "--threads",
            str(threads),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
        ]
        self.timeout = timeout
        self.process = None
        self.log = None

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None

    def request(self, job):
        if self.process is None:
            env = os.environ.copy()
            if self.gpu is not None:
                env["MESHFORGE_GPU_PCI_BUS_ID"] = self.gpu
            self.log = tempfile.TemporaryFile()  # noqa: SIM115 - owned until worker.close()
            self.process = subprocess.Popen(
                self.args,
                env=env,
                stdin=subprocess.PIPE,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        with tempfile.TemporaryDirectory(dir=job["output"]) as work:
            directory = Path(work)
            result = directory / "result.json"
            (directory / "job.json").write_text(
                json.dumps({**job, "passes": work}, allow_nan=False)
            )
            self.process.stdin.write(json.dumps(work) + "\n")
            self.process.stdin.flush()
            deadline = time.monotonic() + self.timeout
            while not result.is_file():
                if self.process.poll() is not None:
                    self.log.seek(max(0, self.log.tell() - 3000))
                    raise RuntimeError(
                        "Blender exited: " + self.log.read().decode(errors="replace")
                    )
                if time.monotonic() >= deadline:
                    self.process.kill()
                    raise TimeoutError("Blender sequence timed out")
                time.sleep(0.05)
            response = json.loads(result.read_text())
            if "error" in response:
                raise RuntimeError(response["error"])
            self.log.seek(0)
            self.log.truncate()
            return response

    def run(self, job):
        for attempt in range(2):
            try:
                return self.request(job)
            except (RuntimeError, OSError):
                self.close()
                if attempt:
                    raise


class SequenceRenderer:
    """Serialize pairs, parallelize synchronized frames across persistent GPUs."""

    def __init__(
        self,
        output_dir,
        *,
        hdri_path,
        blender_path=None,
        num_gpus=1,
        gpu_ids=None,
        samples=8,
        denoise=True,
        timeout_sec=900,
        blender_threads=6,
        backend="OPTIX",
        hdri_strength=0.8,
        unoccluded_reference=False,
    ):
        from meshforge.ops.render_pool import _gpu_slots

        self.root = Path(output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not Path(hdri_path).is_file():
            raise FileNotFoundError(hdri_path)
        if min(samples, timeout_sec, blender_threads, num_gpus) <= 0:
            raise ValueError("Invalid render settings")
        self.config = {
            "hdri_path": str(Path(hdri_path).resolve()),
            "samples": samples,
            "backend": backend,
            "hdri_strength": hdri_strength,
            "denoise": denoise,
            "unoccluded_reference": unoccluded_reference,
        }
        devices = _gpu_slots({"backend": backend, "num_gpus": num_gpus, "gpu_ids": gpu_ids})
        blender = blender_path or os.getenv("BLENDER_EXECUTABLE", "blender")
        self.workers = [_Worker(gpu, blender, blender_threads, timeout_sec) for gpu in devices]

    def render_pair(self, sequence, intervention, *, variants=VARIANTS) -> Path:
        job = prepare_pair(sequence, intervention)
        if not variants or len(set(variants)) != len(variants) or set(variants) - set(VARIANTS):
            raise ValueError("Invalid variants")
        final = self.root / job["pair_id"]
        if final.exists():
            raise FileExistsError(final)
        stage = Path(tempfile.mkdtemp(dir=self.root, prefix=".staging-"))
        try:
            start = time.perf_counter()
            n = min(len(self.workers), len(job["frames"]))
            with ThreadPoolExecutor(max_workers=n) as pool:
                pending = [
                    pool.submit(
                        worker.run,
                        {
                            **job,
                            "config": self.config,
                            "variants": variants,
                            "output": str(stage),
                            "frames": job["frames"][i::n],
                        },
                    )
                    for i, worker in enumerate(self.workers[:n])
                ]
                shards = [future.result() for future in pending]
            views = [v for shard in shards for v in shard.pop("views")]
            views.sort(key=lambda v: (v["index"], v["camera"], v["variant"]))
            expected = {
                (f["index"], c, v) for f in job["frames"] for c in f["cameras"] for v in variants
            }
            if (
                len(views) != len(expected)
                or {(v["index"], v["camera"], v["variant"]) for v in views} != expected
            ):
                raise RuntimeError("Incomplete view set")
            for view in views:
                directory = stage / view["path"]
                for name in (
                    "rgb.png",
                    "z_depth_m.npy",
                    "instance_id.npy",
                    "visible_mask.png",
                    "amodal_mask.png",
                ):
                    if not (directory / name).stat().st_size:
                        raise RuntimeError(f"Empty output channel {name}")
            config = {**self.config, "hdri_path": Path(self.config["hdri_path"]).name}
            manifest = {
                **job,
                "views": views,
                "workers": shards,
                "config": config,
                "variants": variants,
                "seconds": time.perf_counter() - start,
            }
            (stage / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
            stage.rename(final)
            return final
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def close(self):
        for worker in self.workers:
            worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    _serve()
