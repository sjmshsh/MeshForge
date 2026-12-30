"""Settle complete glTF assets with Bullet and verify the exported geometry.

Units are metres. Default layouts drop separated props on a passive slab. Supply
centres and initial Euler rotations for custom piles. Contacts are checked against
the convex envelopes even in MESH mode (conservative for concave objects).
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

_BULLET = """
import bpy,json,sys
from pathlib import Path
from mathutils import Vector
job=json.loads(Path(sys.argv[-1]).read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.frame_start=1
scene.frame_end=job["frames"]
scene.render.fps=24
bodies=[]
def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj

def body(obj,passive=False):
    activate(obj)
    bpy.ops.rigidbody.object_add()
    rb=obj.rigid_body
    rb.type="PASSIVE" if passive else "ACTIVE"
    rb.collision_shape="BOX" if passive else job["shape"]
    rb.friction=0.8
    rb.restitution=0
    rb.use_margin=True
    rb.collision_margin=0.0
    if not passive:
        rb.linear_damping=0.75
        rb.angular_damping=0.93
        rb.use_deactivation=True
        rb.mass=max(0.01,obj.dimensions.x*obj.dimensions.y*obj.dimensions.z*100)

radius=max(max(abs(x),abs(y)) for x,y,z in job["centers"])+job["size"]*4
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-0.1))
ground=bpy.context.object
ground.dimensions=(radius*2,radius*2,0.2)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
body(ground,True)
for i,path in enumerate(job["assets"]):
    previous=set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=path,merge_vertices=True)
    imported=set(scene.objects)-previous
    meshes=sorted((o for o in imported if o.type=="MESH" and o.data.polygons),key=lambda o:o.name)
    if not meshes:
        raise ValueError("empty rigid body")
    activate(meshes[0])
    for obj in meshes:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.join()
    ob=bpy.context.object
    ob.name=f"body_{i}"
    for other in list(scene.objects):
        if other not in previous and other!=ob:
            bpy.data.objects.remove(other,do_unlink=True)
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY",center="BOUNDS")
    scale=job["size"]/max(ob.dimensions)
    ob.scale=(scale,)*3
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    ob.location=job["centers"][i]
    ob.rotation_euler=job["rotations"][i]
    bpy.context.view_layer.update()
    body(ob)
    bodies.append(ob)
world=scene.rigidbody_world
world.substeps_per_frame=20
world.solver_iterations=40
world.point_cache.frame_start=1
world.point_cache.frame_end=job["frames"]
for frame in range(1,job["frames"]+1):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    if frame==job["frames"]-1:
        previous=[o.matrix_world.copy() for o in bodies]
final=[o.matrix_world.copy() for o in bodies]
reports=[]
for i,(obj,matrix) in enumerate(zip(bodies,final)):
    activate(obj)
    bpy.ops.rigidbody.object_remove()
    obj.matrix_world=matrix
    points=[matrix @ v.co for v in obj.data.vertices]
    floor=min(v.z for v in points)
    correction=-floor if abs(floor)<=job["tolerance"] else 0.0
    obj.location.z+=correction
    drift=max(((matrix @ Vector(v))-(previous[i] @ Vector(v))).length for v in obj.bound_box)
    reports.append(dict(name=obj.name,final=list(obj.location),raw_ground_gap=floor,
                        ground_correction=correction,final_frame_motion=drift))
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
for ob in bodies:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=job["result"],export_format="GLB",use_selection=True,
    export_apply=True,export_animations=False)
# Re-import the product so verification includes export transforms and quantization.
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=job["result"],merge_vertices=True)
bpy.context.view_layer.update()
import numpy as np
for i,r in enumerate(reports):
    obj=bpy.data.objects[r["name"]]
    vs=np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    np.save(Path(job["result"]).parent/f"{i}.npy",vs,allow_pickle=False)
Path(job["data"]).write_text(json.dumps(reports,allow_nan=False))
"""


def _clearance(a: np.ndarray, b: np.ndarray) -> float:
    """Negative for overlapping hull interiors, zero at contact.

    Magnitude is twice the radius of the largest ball in the intersection, not
    the minimum translation distance. A positive result means separation.
    """
    planes = np.vstack((ConvexHull(a).equations, ConvexHull(b).equations))
    fit = linprog(
        [0, 0, 0, -1],
        A_ub=np.column_stack((planes[:, :3], np.ones(len(planes)))),
        b_ub=-planes[:, 3],
        bounds=(None, None),
        method="highs",
    )
    if not fit.success:
        raise ValueError("Could not certify separation of rigid bodies")
    return float(-2 * fit.x[3])


def verify_contacts(points: list[np.ndarray], tolerance: float = 0.002) -> list[dict]:
    """Reachability from the ground prevents groups floating together passing the gate."""
    if not points or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Require nonempty bodies and positive tolerance")
    low = np.array([np.min(p, axis=0) for p in points])
    high = np.array([np.max(p, axis=0) for p in points])
    if low.shape != (len(points), 3) or not np.isfinite([low, high]).all():
        raise ValueError("Invalid world coordinates")
    adjacency = [set() for _ in points]
    depths = np.maximum(0.0, -low[:, 2])
    for i, a in enumerate(points):
        for j, b in enumerate(points[:i]):
            if np.any(low[i] > high[j] + tolerance) or np.any(low[j] > high[i] + tolerance):
                continue
            gap = _clearance(a, b)
            if gap <= tolerance:
                adjacency[i].add(j)
                adjacency[j].add(i)
                depths[i] = max(depths[i], -gap)
                depths[j] = max(depths[j], -gap)
    connected = set(np.flatnonzero(abs(low[:, 2]) <= tolerance).tolist())
    todo = list(connected)
    while todo:
        i = todo.pop()
        todo.extend(adjacency[i] - connected)
        connected.update(adjacency[i])
    return [
        {
            "ground_gap": float(low[i, 2]),
            "touching_floor": bool(abs(low[i, 2]) <= tolerance),
            "contacts": sorted(adjacency[i]),
            "floating": i not in connected,
            "penetration_m": float(depths[i]),
            "penetrating": bool(depths[i] > tolerance),
        }
        for i in range(len(points))
    ]


def settle(
    assets: list[Path],
    output: Path,
    *,
    blender: str = "blender",
    frames: int = 60,
    size: float = 0.5,
    centers: list[tuple[float, float, float]] | None = None,
    rotations: list[tuple[float, float, float]] | None = None,
    collision_shape: str = "CONVEX_HULL",
    tolerance: float = 0.002,
    timeout: float = 180,
) -> dict:
    """Run 1..frames inclusive. Publish settled.glb only if all contacts and rest pass."""
    if not assets or frames < 2 or collision_shape not in {"CONVEX_HULL", "MESH"}:
        raise ValueError("Need assets, at least two frames and a supported collision shape")
    if not 0 < tolerance < size or not math.isfinite(size):
        raise ValueError("Invalid tolerance or object size")
    count = len(assets)
    if centers is None:
        cols = math.ceil(math.sqrt(count))
        centers = [
            (i % cols * size * 1.6, i // cols * size * 1.6, size * (1 + 0.1 * (i % 3)))
            for i in range(count)
        ]
    if rotations is None:
        rotations = [(0.0, 0.0, 0.0)] * count
    if any(np.shape(v) != (count, 3) or not np.isfinite(v).all() for v in (centers, rotations)):
        raise ValueError("Need a finite XYZ centre and rotation for every object")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as root:
        tmp = Path(root)
        job = {
            "assets": [str(Path(p).resolve()) for p in assets],
            "frames": frames,
            "size": size,
            "shape": collision_shape,
            "centers": centers,
            "rotations": rotations,
            "tolerance": tolerance,
            "result": str(tmp / "candidate.glb"),
            "data": str(tmp / "bodies.json"),
        }
        config = tmp / "config.json"
        config.write_text(json.dumps(job, allow_nan=False))
        args = [
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "4",
            "--python-exit-code",
            "1",
            "--python-expr",
            _BULLET,
            "--",
            str(config),
        ]
        proc = subprocess.run(
            args, check=False, capture_output=True, text=True, errors="replace", timeout=timeout
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout[-3000:])
        rows = json.loads((tmp / "bodies.json").read_text())
        contacts = verify_contacts(
            [np.load(tmp / f"{i}.npy", allow_pickle=False) for i in range(count)], tolerance
        )
        for i, (r, contact) in enumerate(zip(rows, contacts, strict=True)):
            displacement = np.subtract(r["final"], centers[i])
            r.update(
                contact,
                asset=job["assets"][i],
                start=centers[i],
                displacement=displacement.tolist(),
                distance=float(np.linalg.norm(displacement)),
                stable=r["final_frame_motion"] <= tolerance,
            )
        passed = all(r["stable"] and not r["floating"] and not r["penetrating"] for r in rows)
        path = output / "settled.glb"
        report = {
            "verified": passed,
            "objects": rows,
            "frames": frames,
            "collision_shape": collision_shape,
            "tolerance": tolerance,
            "mesh_path": str(path) if passed else None,
        }
        if passed:
            (tmp / "candidate.glb").replace(path)
        (output / "contacts.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report
