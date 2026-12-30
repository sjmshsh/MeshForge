"""Blender background entry point and in-process geometry/render implementation.

Only Blender's bundled Python dependencies are needed inside the worker.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import traceback
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

_RESULT_PREFIX = "MESHFORGE_RESULT "


@dataclass
class Geometry:
    vertices: np.ndarray
    triangles: np.ndarray
    material_indices: np.ndarray
    obj: bpy.types.Object


def _clear_scene() -> None:
    scene = bpy.context.scene
    scene.render.use_persistent_data = False
    scene.world = None
    if hasattr(scene, "compositing_node_group"):
        scene.compositing_node_group = None
    else:
        if scene.use_nodes and scene.node_tree is not None:
            scene.node_tree.nodes.clear()
        scene.use_nodes = False
    bpy.data.batch_remove(list(bpy.data.objects))
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def _geometry() -> list[Geometry]:
    result = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.data.polygons:
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", vertices)
        matrix = np.asarray(obj.matrix_world, dtype=np.float64)
        world = vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        material_indices = np.empty(len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("material_index", material_indices)
        result.append(Geometry(world, triangles.reshape(-1, 3), material_indices, obj))
    return result


def _load(path: Path) -> None:
    _clear_scene()
    if path.suffix.lower() not in {".glb", ".gltf"}:
        raise ValueError(f"Expected a glTF mesh file, got {path.suffix!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    result = bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
    if "FINISHED" not in result:
        raise ValueError("glTF import cancelled")
    bpy.context.view_layer.update()


def _groups(triangles: np.ndarray, vertex_count: int) -> np.ndarray:
    """Return one component label per face via union-find over shared vertices."""
    parent = list(range(vertex_count))
    size = [1] * vertex_count

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for first, second, third in triangles.tolist():
        for other in (second, third):
            left, right = root(first), root(other)
            if left == right:
                continue
            if size[left] < size[right]:
                left, right = right, left
            parent[right] = left
            size[left] += size[right]
    return np.fromiter((root(int(first)) for first in triangles[:, 0]), dtype=np.int32)


def _triangle_stats(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, ...]:
    # glTF can index equal positions separately because normals and UVs are
    # per-vertex. Count topology using equal positions instead of vertex IDs.
    unique_vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
    topology = inverse[triangles]
    points = vertices[triangles]
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    return unique_vertices, topology, areas


def _weld_distance(vertices: np.ndarray, options: dict) -> float:
    span = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    return span * float(options.get("weld_relative_distance", 1e-6))


def _has_weld_candidates(vertices: np.ndarray, distance: float) -> bool:
    if len(vertices) < 2 or distance <= 0:
        return False
    tree = KDTree(len(vertices))
    points = vertices.tolist()
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return any(len(tree.find_range(point, distance)) > 1 for point in points)


def _winding(
    vertices: np.ndarray, triangles: np.ndarray, groups: np.ndarray
) -> tuple[int, int, int, np.ndarray]:
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    directions = edges[:, 0] < edges[:, 1]
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    face_indices = np.tile(np.arange(len(triangles)), 3)
    oriented = np.bincount(inverse, weights=directions, minlength=len(counts))
    inconsistent = (counts == 2) & ((oriented == 0) | (oriented == 2))
    flipped = np.zeros(len(triangles), dtype=bool)
    # A bad edge only identifies a disagreeing pair. Propagate orientations
    # over manifold edges and report the minimum corrections for each shell
    # unless the shell is closed, in which case signed volume fixes polarity.
    if np.any(inconsistent):
        paired = counts[inverse] == 2
        uses = np.flatnonzero(paired)
        uses = uses[np.argsort(inverse[uses], kind="stable")].reshape(-1, 2)
        neighbors = [[] for _ in triangles]
        for left, right in uses.tolist():
            a, b = face_indices[left], face_indices[right]
            differs = directions[left] == directions[right]
            neighbors[a].append((b, differs))
            neighbors[b].append((a, differs))
        visited = np.zeros(len(triangles), dtype=bool)
        for face in range(len(triangles)):
            if visited[face]:
                continue
            visited[face] = True
            stack = [face]
            shell = []
            while stack:
                current = stack.pop()
                shell.append(current)
                for other, differs in neighbors[current]:
                    if not visited[other]:
                        visited[other] = True
                        flipped[other] = flipped[current] ^ differs
                        stack.append(other)
            if np.count_nonzero(flipped[shell]) * 2 > len(shell):
                flipped[shell] = ~flipped[shell]

    open_groups = np.unique(groups[face_indices[counts[inverse] != 2]])
    closed = ~np.isin(groups, open_groups)
    if np.any(closed):
        points = vertices[triangles] - vertices[triangles[0, 0]]
        volumes = np.einsum("ij,ij->i", points[:, 0], np.cross(points[:, 1], points[:, 2]))
        volumes[flipped] *= -1
        signed = np.bincount(groups[closed], weights=volumes[closed], minlength=len(vertices))
        flipped[closed] ^= signed[groups[closed]] < 0
    return (
        len(counts),
        int(np.count_nonzero(counts > 2)),
        int(np.count_nonzero(counts == 1)),
        flipped,
    )


def _opposed_corner_normals(geom: Geometry) -> np.ndarray:
    mesh = geom.obj.data
    face_count = len(geom.triangles)
    if not mesh.has_custom_normals:
        return np.zeros(face_count, dtype=bool)
    loops = np.empty(face_count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    normals = np.empty(len(mesh.corner_normals) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals)
    corners = normals.reshape(-1, 3)[loops.reshape(-1, 3)]
    geometric = np.empty(face_count * 3, dtype=np.float32)
    mesh.loop_triangles.foreach_get("normal", geometric)
    alignment = np.einsum("fci,fi->fc", corners, geometric.reshape(-1, 3))
    return np.count_nonzero(alignment < -0.1, axis=1) >= 2


def _materials(geometries: list[Geometry]) -> tuple[bool, int, bool, bool]:
    materials = set()
    missing = False
    has_uv = True
    has_textures = False
    for geom in geometries:
        obj = geom.obj
        has_uv &= bool(obj.data.uv_layers)
        for index in np.unique(geom.material_indices):
            material = (
                obj.material_slots[index].material if index < len(obj.material_slots) else None
            )
            if material is None:
                missing = True
                continue
            materials.add(material.name)
            if material.use_nodes:
                has_textures |= any(
                    node.type == "TEX_IMAGE" and node.image for node in material.node_tree.nodes
                )
    return has_uv, len(materials), bool(has_textures), missing


def _intersection_ratio(vertices: list[np.ndarray], faces: list[np.ndarray]) -> float:
    if not faces:
        return 0.0
    points = np.concatenate(vertices)
    triangles = np.concatenate(faces)
    tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    intersecting = set()
    for first, second in tree.overlap(tree):
        if first < second and not set(triangles[first]).intersection(triangles[second]):
            intersecting.update((first, second))
    return len(intersecting) / len(triangles)


def _bounds(geometries: list[Geometry]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    vertices = np.concatenate([g.vertices[np.unique(g.triangles)] for g in geometries])
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    center = (low + high) * 0.5
    radius = float(np.max(np.linalg.norm(vertices - center, axis=1)))
    return low, high, center, radius


def _is_canonical(low: np.ndarray, center: np.ndarray, radius: float) -> bool:
    return abs(radius - 1.0) <= 0.01 and abs(low[2]) <= 0.01 and np.linalg.norm(center[:2]) <= 0.01


def _audit(geometries: list[Geometry], options: dict) -> dict:
    begin = time.perf_counter()
    vertices = sum(len(geom.vertices) for geom in geometries)
    faces = sum(len(geom.triangles) for geom in geometries)
    if not faces or any(not np.isfinite(geom.vertices).all() for geom in geometries):
        return {
            "vertex_count": vertices,
            "face_count": faces,
            "defects": ["empty_geometry" if not faces else "non_finite_geometry"],
            "recommended_tier": "discarded",
            "audit_time_sec": time.perf_counter() - begin,
        }

    low, high, center, radius = _bounds(geometries)
    extents = high - low
    nonzero = extents[extents > np.max(extents) * 1e-10]
    aspect = float(max(nonzero) / min(nonzero)) if nonzero.size else 1.0
    edges = non_manifold = boundary = flipped = degenerate = 0
    weld_candidates = False
    loose_vertices = any(len(np.unique(geom.triangles)) < len(geom.vertices) for geom in geometries)
    area_groups = []
    group_bounds = []
    bvh_vertices, bvh_faces = [], []
    check_intersections = faces <= int(options.get("max_intersection_faces", 100_000))
    offset = 0
    for geom in geometries:
        unique, topology, areas = _triangle_stats(geom.vertices, geom.triangles)
        valid = areas > max(float(np.max(areas)) * 1e-12, np.finfo(float).tiny)
        degenerate += int(np.count_nonzero(~valid))
        if not np.any(valid):
            continue
        topology = topology[valid]
        _, groups = np.unique(_groups(topology, len(unique)), return_inverse=True)
        areas_by_group = np.bincount(groups, weights=areas[valid])
        area_groups.extend(areas_by_group.tolist())
        z = unique[topology, 2]
        minimum = np.full(len(areas_by_group), np.inf)
        maximum = np.full(len(areas_by_group), -np.inf)
        np.minimum.at(minimum, groups, z.min(axis=1))
        np.maximum.at(maximum, groups, z.max(axis=1))
        group_bounds.extend(zip(minimum, maximum))
        total, bad, open_edges, reversed_faces = _winding(unique, topology, groups)
        edges += total
        non_manifold += bad
        boundary += open_edges
        flipped += int(np.count_nonzero(reversed_faces | _opposed_corner_normals(geom)[valid]))
        # Only search for near-coincident positions on open shells. Closed
        # surfaces can intentionally contain arbitrarily short edges.
        weld_candidates |= open_edges > 0 and (
            len(unique) < len(geom.vertices)
            or _has_weld_candidates(unique, _weld_distance(geom.vertices, options))
        )
        if check_intersections:
            bvh_vertices.append(unique)
            bvh_faces.append(topology + offset)
            offset += len(unique)

    area = sum(area_groups)
    threshold = float(options.get("remove_tiny_islands_ratio", 0.01))
    largest = max(area_groups, default=0.0)
    tiny_ratio = (
        sum(value for value in area_groups if value < largest and value / area < threshold) / area
        if area
        else 0.0
    )
    intersections = _intersection_ratio(bvh_vertices, bvh_faces)
    has_uv, materials, has_textures, missing_material = _materials(geometries)
    defects, l2 = [], []
    if not area:
        defects.append("empty_surface")
    if degenerate:
        defects.append("degenerate_faces")
    if flipped:
        defects.append("flipped_normals")
    if weld_candidates:
        defects.append("coincident_vertices")
    if loose_vertices:
        defects.append("loose_vertices")
    if tiny_ratio:
        defects.append("tiny_islands")
    if not has_uv:
        defects.append("missing_uv")
    if non_manifold:
        defects.append("non_manifold_edges")
        if non_manifold / edges > float(options.get("max_non_manifold_ratio", 0.02)):
            l2.append("non_manifold_edges")
    if boundary:
        defects.append("open_boundary")
        if options.get("require_watertight") or options.get("watertight_remesh"):
            l2.append("open_boundary")
    if check_intersections and intersections:
        defects.append("self_intersections")
        if intersections > float(options.get("max_self_intersection_ratio", 0.05)):
            l2.append("self_intersections")
    if not check_intersections:
        l2.append("self_intersection_unchecked")
    if missing_material:
        l2.append("missing_material")
    if any(geom.obj.modifiers or geom.obj.data.shape_keys for geom in geometries):
        l2.append("deformed_mesh")
    if aspect > float(options.get("max_aspect_ratio", 30)):
        l2.append("extreme_aspect_ratio")
    if not int(options.get("min_faces", 4)) <= faces <= int(options.get("max_faces", 500_000)):
        l2.append("face_count_out_of_range")
    if str(options.get("expected_up_axis", "Z")).upper() not in {"Z", "+Z"}:
        l2.append("wrong_orientation")
    if options.get("canonicalize_unit_sphere", True) and not _is_canonical(low, center, radius):
        defects.append("non_canonical_bounds")
    if area:
        _, main_top = group_bounds[area_groups.index(largest)]
        if any(
            value / area >= threshold and bottom > main_top + 0.02 * radius
            for value, (bottom, _) in zip(area_groups, group_bounds, strict=True)
        ):
            l2.append("floating_parts")
    defects.extend(name for name in l2 if name not in defects)
    actionable = {
        "degenerate_faces",
        "flipped_normals",
        "coincident_vertices",
        "tiny_islands",
        "missing_uv",
        "non_canonical_bounds",
        "loose_vertices",
    }
    tier = "pass_clean"
    if not area:
        tier = "discarded"
    elif l2:
        tier = "l2_agent_queue"
    elif actionable.intersection(defects):
        tier = "l1_fixed"
    return {
        "vertex_count": vertices,
        "face_count": faces,
        "component_count": len(area_groups),
        "tiny_island_ratio": tiny_ratio,
        "is_watertight": bool(edges and not (boundary or non_manifold or degenerate)),
        "non_manifold_edge_ratio": non_manifold / max(edges, 1),
        "degenerate_face_ratio": degenerate / faces,
        "flipped_normal_ratio": flipped / faces,
        "self_intersection_ratio": intersections,
        "has_uv": has_uv,
        "has_textures": has_textures,
        "material_count": materials,
        "bbox_extents": extents.tolist(),
        "aspect_ratio_max": aspect,
        "ground_offset_z": float(low[2]),
        "defects": defects,
        "recommended_tier": tier,
        "audit_time_sec": time.perf_counter() - begin,
    }


def _gltf_data(path: Path) -> tuple[dict, bytes]:
    if path.suffix.lower() == ".gltf":
        return json.loads(path.read_text(encoding="utf-8")), b""
    with path.open("rb") as stream:
        magic, version, _ = struct.unpack("<4sII", stream.read(12))
        if magic != b"glTF" or version != 2:
            raise ValueError("Expected a glTF 2.0 binary")
        length, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"JSON":
            raise ValueError("GLB is missing its JSON chunk")
        doc = json.loads(stream.read(length))
        header = stream.read(8)
        if not header:
            return doc, b""
        length, kind = struct.unpack("<I4s", header)
        return doc, stream.read(length) if kind == b"BIN\x00" else b""


def _uri_bytes(uri: str, directory: Path) -> bytes:
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    return (directory / unquote(uri)).read_bytes()


def _texture_signature(path: Path) -> Counter:
    """Fingerprint the original encoded images and their material bindings."""
    doc, binary = _gltf_data(path)
    hashes = {}

    def image_hash(index: int) -> str:
        if index in hashes:
            return hashes[index]
        image = doc["images"][index]
        if "uri" in image:
            data = _uri_bytes(image["uri"], path.parent)
        else:
            view = doc["bufferViews"][image["bufferView"]]
            buffer = doc["buffers"][view["buffer"]]
            payload = _uri_bytes(buffer["uri"], path.parent) if "uri" in buffer else binary
            start = view.get("byteOffset", 0)
            data = payload[start : start + view["byteLength"]]
        hashes[index] = hashlib.sha256(data).hexdigest()
        return hashes[index]

    def bindings(value: dict, prefix: tuple = ()):
        for key, item in sorted(value.items()):
            if not isinstance(item, dict):
                continue
            role = (*prefix, key)
            if not key.endswith("Texture") or "index" not in item:
                yield from bindings(item, role)
                continue
            texture = doc["textures"][item["index"]]
            sampler = doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
            transform = item.get("extensions", {}).get("KHR_texture_transform", {})
            extensions = texture.get("extensions", {})
            images = [image_hash(texture["source"])] if "source" in texture else []
            images.extend(
                image_hash(extension["source"])
                for extension in extensions.values()
                if "source" in extension
            )
            yield (
                role,
                tuple(sorted(set(images))),
                transform.get("texCoord", item.get("texCoord", 0)),
                tuple(transform.get("offset", [0, 0])),
                tuple(transform.get("scale", [1, 1])),
                transform.get("rotation", 0),
                item.get("scale", 1),
                item.get("strength", 1),
                sampler.get("wrapS", 10497),
                sampler.get("wrapT", 10497),
                sampler.get("minFilter", 9987),
                sampler.get("magFilter", 9729),
            )

    used_materials = {
        primitive["material"]
        for mesh in doc.get("meshes", [])
        for primitive in mesh.get("primitives", [])
        if "material" in primitive
    }
    return Counter(
        signature
        for index in used_materials
        if (signature := tuple(bindings(doc["materials"][index])))
    )


def _face_uvs(face: bmesh.types.BMFace, layers: list) -> tuple:
    return tuple(
        sorted(
            (tuple(loop.vert.co), *(tuple(loop[layer].uv) for layer in layers))
            for loop in face.loops
        )
    )


def _uvs_preserved(before: tuple, after: tuple, distance: float) -> bool:
    """Allow welded corner positions to move while their loop UVs stay fixed."""
    return len(before) == len(after) and all(
        uv_before[1:] == uv_after[1:] and math.dist(uv_before[0], uv_after[0]) <= distance
        for uv_before, uv_after in zip(
            sorted(before, key=lambda item: item[1:]),
            sorted(after, key=lambda item: item[1:]),
            strict=True,
        )
    )


def _face_islands(bm: bmesh.types.BMesh) -> list[tuple[float, list]]:
    unvisited = set(bm.faces)
    islands = []
    # Start from mesh order so equal-area components are treated deterministically.
    for face in bm.faces:
        if face not in unvisited:
            continue
        unvisited.remove(face)
        stack = [face]
        group = []
        while stack:
            current = stack.pop()
            group.append(current)
            for vertex in current.verts:
                for neighbor in vertex.link_faces:
                    if neighbor in unvisited:
                        unvisited.remove(neighbor)
                        stack.append(neighbor)
        islands.append((sum(item.calc_area() for item in group), group))
    return islands


def _active(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _smart_uv(obj: bpy.types.Object) -> None:
    _active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(island_margin=0.02)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _normalize(geometries: list[Geometry]) -> bool:
    low, _, center, radius = _bounds(geometries)
    if not radius or _is_canonical(low, center, radius):
        return False
    offset = np.array([center[0], center[1], low[2]])
    for geom in geometries:
        mesh = geom.obj.data
        vertices = ((geom.vertices - offset) / radius).astype(np.float32)
        mesh.vertices.foreach_set("co", vertices.ravel())
        mesh.update()
    return True


def _edit_geometry(geometries: list[Geometry], options: dict, pre: dict) -> tuple[list[str], bool]:
    actions = []
    uv_preserved = True
    baked = []
    # Snapshot every world matrix first, since mesh objects can parent other meshes.
    matrices = [(geom, geom.obj.matrix_world.copy()) for geom in geometries]
    for geom, _ in matrices:
        obj = geom.obj
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
    for geom, matrix in matrices:
        obj = geom.obj
        obj.data.transform(matrix)
        obj.data.update()
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        layers = list(bm.loops.layers.uv.values())
        original_uvs = [(face, _face_uvs(face, layers)) for face in bm.faces] if layers else []
        distance = _weld_distance(geom.vertices, options)
        previous = len(bm.verts)
        if distance > 0:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=distance)
        if len(bm.verts) < previous and "weld_coincident_vertices" not in actions:
            actions.append("weld_coincident_vertices")
        max_area = max((face.calc_area() for face in bm.faces), default=0.0)
        degenerate = [face for face in bm.faces if face.calc_area() <= max_area * 1e-12]
        if degenerate:
            bmesh.ops.delete(bm, geom=degenerate, context="FACES")
            if "remove_degenerate_faces" not in actions:
                actions.append("remove_degenerate_faces")
        baked.append((obj, bm, _face_islands(bm), original_uvs, distance))

    all_areas = [area for _, _, islands, _, _ in baked for area, _ in islands]
    total_area, largest = sum(all_areas), max(all_areas, default=0.0)
    threshold = float(options.get("remove_tiny_islands_ratio", 0.01))
    for obj, bm, islands, original_uvs, distance in baked:
        tiny = [
            face
            for area, group in islands
            if area < largest and area / total_area < threshold
            for face in group
        ]
        if tiny:
            bmesh.ops.delete(bm, geom=tiny, context="FACES")
            if "remove_tiny_islands" not in actions:
                actions.append("remove_tiny_islands")
        if not bm.faces:
            bm.free()
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        loose = [vertex for vertex in bm.verts if not vertex.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            if "remove_loose_vertices" not in actions:
                actions.append("remove_loose_vertices")
        if pre["flipped_normal_ratio"] or pre["degenerate_face_ratio"]:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            if "recalculate_normals" not in actions:
                actions.append("recalculate_normals")
        layers = list(bm.loops.layers.uv.values())
        uv_preserved &= all(
            _uvs_preserved(uvs, _face_uvs(face, layers), distance + 1e-10)
            for face, uvs in original_uvs
            if face.is_valid
        )
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        if pre["flipped_normal_ratio"] and obj.data.has_custom_normals:
            _active(obj)
            bpy.ops.mesh.customdata_custom_splitnormals_clear()

    bpy.context.view_layer.update()
    edited = _geometry()
    canonicalize = options.get("canonicalize_unit_sphere", True)
    if edited and canonicalize and _normalize(edited):
        actions.append("center_scale_and_ground")

    if (
        edited
        and options.get("watertight_remesh", False)
        and not _audit(_geometry(), options)["is_watertight"]
    ):
        if pre["has_textures"] or any(geom.obj.data.uv_layers for geom in edited):
            actions.append("skip_voxel_remesh_to_preserve_uvs")
        else:
            voxel_size = float(options.get("voxel_size", 0.025))
            if not math.isfinite(voxel_size) or voxel_size <= 0:
                raise ValueError("voxel_size must be finite and positive")
            for geom in edited:
                _active(geom.obj)
                geom.obj.data.remesh_voxel_size = voxel_size
                bpy.ops.object.voxel_remesh()
            actions.append("voxel_remesh")
            remeshed = _geometry()
            normalized = remeshed and canonicalize and _normalize(remeshed)
            if normalized and "center_scale_and_ground" not in actions:
                actions.append("center_scale_and_ground")
    if options.get("auto_uv_if_missing", True):
        for geom in _geometry():
            if not geom.obj.data.uv_layers:
                _smart_uv(geom.obj)
                if "smart_uv_project" not in actions:
                    actions.append("smart_uv_project")
    bpy.context.view_layer.update()
    return actions, uv_preserved


def _export(path: Path) -> None:
    result = bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        export_animations=False,
    )
    if "FINISHED" not in result or not path.is_file():
        raise RuntimeError("GLB export did not produce a file")


def _repair(path: Path, output: Path, options: dict, pre: dict) -> dict:
    begin = time.perf_counter()
    result = {
        "tier_applied": pre["recommended_tier"],
        "pre_audit": pre,
        "post_audit": pre,
        "textures_preserved": True,
        "actions": [],
    }
    if pre["recommended_tier"] == "discarded":
        return result
    signature = _texture_signature(path)
    actions, uv_preserved = [], True
    needs_repair = pre["recommended_tier"] != "pass_clean" or (
        options.get("watertight_remesh") and not pre["is_watertight"]
    )
    if needs_repair and "deformed_mesh" not in pre["defects"]:
        actions, uv_preserved = _edit_geometry(_geometry(), options, pre)
    post = _audit(_geometry(), options)
    result.update(post_audit=post, actions=actions)
    if post["recommended_tier"] == "discarded":
        result.update(
            tier_applied="discarded",
            textures_preserved=not (signature or pre["has_uv"]),
            repair_time_sec=time.perf_counter() - begin,
        )
        return result
    repaired_path = output / "clean.glb"
    _export(repaired_path)
    preserved = uv_preserved and signature == _texture_signature(repaired_path)
    result["textures_preserved"] = preserved
    if not preserved:
        post["defects"].append("texture_preservation_failed")
        post["recommended_tier"] = "l2_agent_queue"
        actions.append("reject_export_with_changed_textures_or_uvs")
        repaired_path.unlink()
    else:
        result["repaired_mesh_path"] = str(repaired_path)
    if post["recommended_tier"] == "pass_clean":
        result.update(tier_applied="l1_fixed" if actions else "pass_clean", salvage_success=True)
    else:
        post["recommended_tier"] = "l2_agent_queue"
        result["tier_applied"] = "l2_agent_queue"
    result["repair_time_sec"] = time.perf_counter() - begin
    return result


def _gpu(scene: bpy.types.Scene, backend: str) -> str:
    scene.render.engine = "CYCLES"
    if backend == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    if backend not in {"CUDA", "OPTIX"}:
        raise ValueError(f"Unsupported Blender backend {backend!r}")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    devices = prefs.get_devices_for_type(backend)
    pci = os.environ.get("MESHFORGE_GPU_PCI_BUS_ID")
    match = re.search(r"([0-9a-f]{2}:[0-9a-f]{2})\.[0-9]$", pci.lower()) if pci else None
    bus = match.group(1) if match else None
    chosen = next(
        (
            device
            for device in devices
            if device.type == backend
            and (
                pci is None
                or (bus and re.search(rf":{bus}(?:\.[0-9])?(?:_optix)?$", device.id.lower()))
            )
        ),
        None,
    )
    if chosen is None:
        raise RuntimeError(f"No {backend} device for PCI bus {pci!r}")
    for device in devices:
        device.use = device.id == chosen.id
    scene.cycles.device = "GPU"
    return chosen.id


def _object(
    data: bpy.types.ID, location: tuple | np.ndarray, target: np.ndarray
) -> bpy.types.Object:
    obj = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    return obj


def _lighting(scene: bpy.types.Scene, center: np.ndarray, radius: float, config: dict) -> str:
    world = bpy.data.worlds.new("MeshForge studio")
    world.use_nodes = True
    scene.world = world
    nodes = world.node_tree.nodes
    background = nodes.get("Background")
    hdri = config.get("hdri_path")
    if hdri:
        image = nodes.new("ShaderNodeTexEnvironment")
        image.image = bpy.data.images.load(hdri, check_existing=True)
        world.node_tree.links.new(image.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = float(config.get("hdri_strength", 0.8))
        return "hdri"
    background.inputs["Color"].default_value = (0.32, 0.32, 0.32, 1)
    background.inputs["Strength"].default_value = 0.4
    for name, vector, energy, size in (
        ("key", (3, -4, 5), 850, 4),
        ("fill", (-4, -2, 2), 450, 3),
        ("rim", (1, 4, 4), 1000, 3),
    ):
        data = bpy.data.lights.new(f"MeshForge {name}", type="AREA")
        data.energy = energy * radius**2
        data.shape, data.size = "DISK", size * radius
        _object(data, center + np.asarray(vector) * radius, center)
    return "studio"


def _write_png(path: Path, pixels: np.ndarray) -> None:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload))
        )

    height, width = pixels.shape[:2]
    kind = 0 if pixels.ndim == 2 else 2
    header = struct.pack(">IIBBBBB", width, height, 8, kind, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in pixels)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 3))
        + chunk(b"IEND", b"")
    )


def _read_pixels(path: Path) -> np.ndarray:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if image.is_float:
            image.alpha_mode = "CHANNEL_PACKED"
        width, height = image.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return np.ascontiguousarray(pixels.reshape(height, width, 4)[::-1])
    finally:
        bpy.data.images.remove(image)


def _compositor(scene: bpy.types.Scene, intermediate: Path, names: dict[str, str]) -> None:
    if not names:
        return
    if hasattr(scene, "compositing_node_group"):
        tree = bpy.data.node_groups.new("MeshForge passes", "CompositorNodeTree")
        scene.compositing_node_group = tree
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        passes = tree.nodes.new("CompositorNodeRLayers")
        composite = tree.nodes.new("NodeGroupOutput")
        tree.links.new(passes.outputs["Image"], composite.inputs["Image"])
        for alias, name in names.items():
            files = tree.nodes.new("CompositorNodeOutputFile")
            files.directory = str(intermediate)
            files.file_name = alias + "_"
            files.format.media_type = "IMAGE"
            files.format.file_format = "OPEN_EXR"
            files.format.color_mode = "RGB"
            files.format.color_depth = "32"
            item = files.file_output_items.new("RGBA", "Image")
            item.save_as_render = False
            socket = "Object Index" if name == "IndexOB" else name
            tree.links.new(passes.outputs[socket], files.inputs["Image"])
        return
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    passes = tree.nodes.new("CompositorNodeRLayers")
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(passes.outputs["Image"], composite.inputs["Image"])
    files = tree.nodes.new("CompositorNodeOutputFile")
    files.base_path = str(intermediate)
    files.format.file_format = "OPEN_EXR"
    files.format.color_mode = "RGB"
    files.format.color_depth = "32"
    files.file_slots.clear()
    for alias, name in names.items():
        destination = files.file_slots.new(alias + "_")
        tree.links.new(passes.outputs[name], destination)


def _consume_pass(directory: Path, alias: str) -> np.ndarray:
    files = list(directory.glob(f"{alias}_*.exr"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one {alias} compositor pass, found {len(files)}")
    path = files[0]
    pixels = _read_pixels(path)
    path.unlink()
    return pixels


def _camera_view(
    camera: bpy.types.Object,
    center: np.ndarray,
    radius: float,
    index: int,
    views: int,
    width: int,
    height: int,
) -> dict:
    azimuth = 2 * math.pi * index / views
    elevation = math.radians(18 if index % 2 == 0 else 30)
    direction = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    # The same angular field along the shorter sensor dimension fits a unit sphere.
    focal = min(width, height) * 1.4
    camera.data.lens = focal * camera.data.sensor_width / width
    camera.location = center + direction * (3.4 * radius)
    rotation = (Vector(center) - camera.location).to_track_quat("-Z", "Y")
    camera.rotation_euler = rotation.to_euler()
    r = np.diag([1, -1, -1]) @ np.asarray(rotation.to_matrix(), dtype=np.float64).T
    t = -r @ np.asarray(camera.location, dtype=np.float64)
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = r
    world_to_camera[:3, 3] = t
    return {
        "view": index,
        "K": [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
        "R": r.tolist(),
        "T": t.tolist(),
        "world_to_camera": world_to_camera.tolist(),
        "camera_to_world": np.linalg.inv(world_to_camera).tolist(),
    }


def _contact_sheet(images: list[Path], path: Path) -> None:
    tiles = []
    for image in images:
        rgba = _read_pixels(image)
        alpha = rgba[:, :, 3:]
        rgb = rgba[:, :, :3] * alpha + 0.19 * (1 - alpha)
        tiles.append(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    columns = min(3, len(tiles))
    blank = np.full_like(tiles[0], 48)
    rows = [
        np.concatenate(
            (tiles[start : start + columns] + [blank] * max(0, start + columns - len(tiles))),
            axis=1,
        )
        for start in range(0, len(tiles), columns)
    ]
    _write_png(path, np.concatenate(rows, axis=0))


def _render(output: Path, config: dict) -> dict:
    start = time.perf_counter()
    width, height = map(int, config.get("resolution", [512, 512]))
    views = int(config.get("num_views", 6))
    samples = int(config.get("samples", 32))
    if min(width, height, views, samples) < 1:
        raise ValueError("Resolution, num_views and samples must be positive")
    scene = bpy.context.scene
    backend = str(config.get("backend", "OPTIX")).upper()
    device = _gpu(scene, backend)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    # Pass output uses the CPU compositor on headless machines. This also
    # avoids allocating a graphics context on a different GPU than Cycles.
    scene.render.compositor_device = "CPU"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = bool(config.get("denoise", True))
    scene.view_settings.view_transform = "AgX"
    scene.frame_set(1)

    geometries = _geometry()
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    for geom in geometries:
        geom.obj.pass_index = 1
    _, _, center, radius = _bounds(geometries)
    lighting = _lighting(scene, center, radius, config)
    camera = _object(bpy.data.cameras.new("MeshForge camera"), center, center)
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.clip_start = max(radius * 0.001, 1e-6)
    camera.data.clip_end = max(radius * 30, camera.data.clip_start * 2)
    scene.camera = camera

    layer = bpy.context.view_layer
    layer.use_pass_normal = bool(config.get("export_normal", True))
    layer.use_pass_position = bool(config.get("export_depth", True))
    layer.use_pass_object_index = bool(
        layer.use_pass_normal or layer.use_pass_position or config.get("export_mask", True)
    )
    render_passes = {}
    if layer.use_pass_normal:
        render_passes["normal"] = "Normal"
    if layer.use_pass_position:
        render_passes["position"] = "Position"
    if layer.use_pass_object_index:
        render_passes["index"] = "IndexOB"
    intermediate = output / "_passes"
    _compositor(scene, intermediate, render_passes)

    paths = {f"{key}_paths": [] for key in ("rgb", "depth", "normal", "mask")}
    cameras = []
    for index in range(views):
        view = _camera_view(camera, center, radius, index, views, width, height)
        stem = f"view_{index:02d}"
        rgb = output / f"{stem}.png"
        scene.render.filepath = str(rgb)
        bpy.ops.render.render(write_still=True)
        if not rgb.is_file():
            raise RuntimeError("Cycles did not produce RGB output")
        paths["rgb_paths"].append(str(rgb))
        if layer.use_pass_object_index:
            depth_mask = _consume_pass(intermediate, "index")[:, :, 0] >= 0.5
            if config.get("export_mask", True):
                mask = output / f"{stem}_mask.png"
                _write_png(mask, depth_mask.astype(np.uint8) * 255)
                paths["mask_paths"].append(str(mask))
        if layer.use_pass_position:
            position = _consume_pass(intermediate, "position")[:, :, :3]
            rotation = np.asarray(view["R"][2], dtype=np.float32)
            depth = (np.einsum("ijk,k->ij", position, rotation) + view["T"][2]).astype(np.float32)
            depth = np.where(depth_mask, depth, 0)
            depth_path = output / f"{stem}_depth.npy"
            np.save(depth_path, depth, allow_pickle=False)
            paths["depth_paths"].append(str(depth_path))
        if layer.use_pass_normal:
            normal = _consume_pass(intermediate, "normal")[:, :, :3].copy()
            lengths = np.linalg.norm(normal, axis=-1, keepdims=True)
            np.divide(normal, lengths, out=normal, where=lengths > 0)
            normal[~depth_mask] = 0
            normal_path = output / f"{stem}_normal.npy"
            np.save(normal_path, normal, allow_pickle=False)
            paths["normal_paths"].append(str(normal_path))
        view["rgb"] = rgb.name
        cameras.append(view)

    if intermediate.exists():
        intermediate.rmdir()
    cameras_path = output / "cameras.json"
    cameras_path.write_text(
        json.dumps(
            {
                "coordinate_system": "OpenCV camera axes: right, down, forward; Blender world: Z-up",
                "pixel_coordinates": "Top-left image corner at (0,0); pixel centers at half-integers",
                "depth_convention": "Optical-axis z depth in scene meters; zero where masked",
                "normal_convention": "XYZ unit shading normals in Blender world space; zero where masked",
                "resolution": [width, height],
                "lighting": lighting,
                "backend": backend,
                "device": device,
                "views": cameras,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    contact_sheet = None
    if config.get("save_contact_sheet", True):
        contact_sheet = output / "contact_sheet.png"
        _contact_sheet([Path(path) for path in paths["rgb_paths"]], contact_sheet)
    return {
        "output_dir": str(output),
        "num_views": views,
        "resolution": [width, height],
        **paths,
        "contact_sheet_path": str(contact_sheet) if contact_sheet else None,
        "cameras_json_path": str(cameras_path),
        "render_time_sec": time.perf_counter() - start,
        "fused_in_process": True,
        "backend": backend,
    }


def _run(request: dict) -> dict:
    path = Path(request["mesh_path"])
    mode = request["mode"]
    config = request["config"]
    if mode == "render":
        _load(path)
        render = _render(Path(request["output_dir"]), config)
        render["fused_in_process"] = False
        return {"render": render}
    audit_options = {**config, **config.get("audit_config", {}), **config.get("repair_config", {})}
    try:
        begin = time.perf_counter()
        _load(path)
        audit = _audit(_geometry(), audit_options)
        audit["audit_time_sec"] = time.perf_counter() - begin
    except (OSError, RuntimeError, ValueError) as exc:
        audit = {
            "loadable": False,
            "error": str(exc),
            "defects": ["load_error"],
            "recommended_tier": "discarded",
        }
    result = {"audit": audit}
    if mode == "audit":
        return result
    output = Path(request["output_dir"])
    result["repair"] = _repair(path, output, audit_options, audit)
    if mode == "fused" and result["repair"]["post_audit"]["recommended_tier"] != "discarded":
        result["render"] = _render(output, config)
    return result


def _main() -> None:
    for line in sys.stdin:
        try:
            payload = json.dumps(_run(json.loads(line)), allow_nan=False)
        except Exception:  # noqa: BLE001 - Convert Blender job failures to protocol responses.
            payload = json.dumps({"worker_error": traceback.format_exc()})
        print(_RESULT_PREFIX + payload, flush=True)


if __name__ == "__main__":
    _main()
