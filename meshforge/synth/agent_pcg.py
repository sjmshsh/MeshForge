"""Prompt → blueprint → restricted Blender program → blind multi-view critique.

BlenderSandbox requires Linux user namespaces and bubblewrap. Use the actual Blender
binary (not a launch script) and provide any extra shared library directories via
library_dirs. Generated code cannot import/export files; only the driver does I/O.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image
from pydantic import BaseModel, Field

from meshforge.contracts import AssetRecord, AssetSource, AuditReport, RenderBundle
from meshforge.ops.render_pool import run_blender_job


class Chat(Protocol):
    def __call__(self, prompt: str, image: Path | None = None) -> str: ...


@dataclass
class OpenAIChat:
    """Works with local vLLM or a remote chat completions endpoint."""

    model: str
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int = 3072
    timeout: float = 180

    def __call__(self, prompt: str, image: Path | None = None) -> str:
        url = self.base_url or os.environ["OPENAI_BASE_URL"]
        key = self.api_key or os.getenv("OPENAI_API_KEY")
        content = [{"type": "text", "text": prompt}]
        if image:
            png = base64.b64encode(image.read_bytes()).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}
            )
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.1,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            url.rstrip("/") + "/chat/completions", json.dumps(data).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as result:
            return json.load(result)["choices"][0]["message"]["content"]


class HFChat:
    """Local Qwen2.5-Coder / Qwen2.5-VL adapter. Reuse between assets."""

    def __init__(
        self,
        model: str,
        *,
        vision: bool = False,
        device: str = "cuda",
        max_tokens: int = 2048,
        temperature: float = 0,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        self.vision, self.max_tokens = vision, max_tokens
        self.temperature = temperature
        cls = AutoModelForCausalLM
        if vision:
            from transformers import Qwen2_5_VLForConditionalGeneration

            cls = Qwen2_5_VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(model)
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = cls.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map=device, use_safetensors=True
        ).eval()

    def __call__(self, prompt: str, image: Path | None = None) -> str:
        import torch

        if image is not None and not self.vision:
            raise ValueError("Select a vision backend for image input")
        if self.vision:
            parts = [{"type": "image"}] if image else []
            parts.append({"type": "text", "text": prompt})
            chat = self.processor.apply_chat_template(
                [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True
            )
            pictures = None
            if image:
                with Image.open(image) as im:
                    pictures = [im.convert("RGB")]
            inputs = self.processor(text=[chat], images=pictures, return_tensors="pt")
        else:
            chat = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([chat], return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            sampling = (
                {"do_sample": False}
                if not self.temperature
                else {"do_sample": True, "temperature": self.temperature}
            )
            tokens = self.model.generate(**inputs, **sampling, max_new_tokens=self.max_tokens)
        return self.tokenizer.decode(
            tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )


class Part(BaseModel):
    name: str = Field(min_length=1)
    dimensions: tuple[float, float, float]
    center: tuple[float, float, float]
    material: str


class Material(BaseModel):
    rgb: tuple[float, float, float]
    roughness: float = Field(ge=0, le=1)
    metallic: float = Field(ge=0, le=1)


class Blueprint(BaseModel):
    dimensions: tuple[float, float, float]
    parts: list[Part] = Field(min_length=2)
    materials: dict[str, Material] = Field(min_length=1)


class Rubric(BaseModel):
    silhouette: float = Field(ge=0, le=10)
    proportions: float = Field(ge=0, le=10)
    part_completeness: float = Field(ge=0, le=10)
    materials: float = Field(ge=0, le=10)
    overall: float = Field(ge=0, le=10)
    critique: str = Field(min_length=1)


def structured(model: Chat, prompt: str, schema: type[BaseModel], image: Path | None = None):
    for retry in range(2):
        response = model(prompt, image)
        try:
            return schema.model_validate_json(
                response[response.index("{") : response.rindex("}") + 1]
            )
        except ValueError:
            if retry:
                raise
            prompt += "\nReturn a single valid JSON object with all requested fields."


def judge(model: Chat, prompt: str, image: Path) -> Rubric:
    """No code, history, scores, file names or geometry hints in the judge input."""
    return structured(
        model,
        "Evaluate these six views of one object against the target description "
        + json.dumps(prompt)
        + ". Rate only visible evidence. Penalize missing or detached parts, wrong "
        "proportions, implausible materials and poor resemblance. Give numeric scores from 0 (absent) "
        "to 10 (excellent). Return only JSON with keys silhouette, proportions, part_completeness, "
        "materials, overall, critique (string with specific visible problems and suggested improvements).",
        Rubric,
        image,
    )


class UnsafeScript(ValueError):
    """A generated program exceeded the allowed Blender modelling surface."""


def _symbols(names: str) -> set[str]:
    return set(names.split())


_MODULES = {"bpy", "math", "mathutils", "bmesh"}
_BUILTINS = _symbols(
    "abs all any bool dict enumerate float int len list max min range reversed round set sorted str sum tuple zip"
)
_ATTRIBUTES = _symbols(
    """
pi sin cos tan asin acos atan atan2 exp log sqrt pow degrees radians floor ceil tau hypot copysign
Vector Matrix Quaternion Euler Rotation Translation Scale Identity Diagonal to_3x3 to_4x4
to_euler to_quaternion to_track_quat inverted normalized normalize length length_squared angle
cross dot lerp rotate x y z w xy xyz copy translation
append extend insert clear index count reverse sort items values keys get lower upper startswith
endswith split strip replace join add remove discard
context scene view_layer active_object selected_objects collection active update
data objects meshes materials curves collections link unlink
name type parent children children_recursive matrix_parent_inverse matrix_world matrix_local
location scale dimensions rotation_euler rotation_mode rotation_quaternion bound_box
hide_viewport hide_render select_set select_get
material_slots active_material material material_index diffuse_color use_nodes node_tree nodes
links inputs outputs default_value metallic roughness base_color specular_intensity
new use_smooth vertices polygons edges loops normals co normal verts faces ensure_lookup_table
from_pydata from_mesh to_mesh free normal_update transform validate modifiers apply
resolution_u bevel_depth bevel_resolution fill_mode use_fill_caps splines dimensions
points bezier_points handle_left_type handle_right_type use_cyclic_u radius
uv_layers uv width segments limit_method angle_limit offset operation object
ops mesh primitive_cube_add primitive_ico_sphere_add primitive_uv_sphere_add primitive_cylinder_add
primitive_cone_add primitive_torus_add primitive_plane_add select_all delete mode_set
transform_apply origin_set shade_smooth modifier_apply convert normals_make_consistent
remove_doubles merge_by_distance select_non_manifold recalc_face_normals triangulate
delete_loose dissolve_degenerate smart_project cube_project
"""
)
_FORBIDDEN_NAMES = _symbols(
    """
eval exec compile input open print globals locals vars dir getattr setattr delattr hasattr type
object super help breakpoint memoryview exit quit importlib os sys subprocess socket pathlib urllib
"""
)


def validate_script(source: str) -> None:
    """Fail closed on new syntax, dynamic imports, reflection, or unaudited RNA APIs."""
    if not source.strip() or len(source) > 48000:
        raise UnsafeScript("Empty or oversized script")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise UnsafeScript(f"{exc.msg} line {exc.lineno}: {exc.text}") from exc
    allowed = (
        ast.Module,
        ast.Import,
        ast.ImportFrom,
        ast.alias,
        ast.FunctionDef,
        ast.arguments,
        ast.arg,
        ast.Return,
        ast.Assign,
        ast.AugAssign,
        ast.Expr,
        ast.For,
        ast.If,
        ast.Break,
        ast.Continue,
        ast.Pass,
        ast.Name,
        ast.Load,
        ast.Store,
        ast.Constant,
        ast.Dict,
        ast.Set,
        ast.List,
        ast.Tuple,
        ast.Attribute,
        ast.Subscript,
        ast.Slice,
        ast.Call,
        ast.keyword,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.IfExp,
        ast.ListComp,
        ast.DictComp,
        ast.SetComp,
        ast.GeneratorExp,
        ast.comprehension,
        ast.Starred,
        ast.JoinedStr,
        ast.FormattedValue,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.MatMult,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Not,
        ast.And,
        ast.Or,
        ast.cmpop,
    )
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(tree):
        error = None
        if not isinstance(n, allowed):
            error = type(n).__name__
        elif isinstance(n, ast.Import):
            if any(a.name not in _MODULES or a.asname for a in n.names):
                error = "only import bpy, bmesh, math, mathutils without aliases"
        elif isinstance(n, ast.ImportFrom):
            if (
                n.level
                or n.module not in {"math", "mathutils"}
                or any(a.name not in _ATTRIBUTES or a.asname for a in n.names)
            ):
                error = "unsupported from import"
        elif isinstance(n, ast.Attribute):
            if n.attr not in _ATTRIBUTES:
                error = "." + n.attr
        elif isinstance(n, ast.Name):
            if (n.id.startswith("_") and n.id != "_") or n.id in _FORBIDDEN_NAMES:
                error = n.id
        elif isinstance(n, ast.FunctionDef):
            if n.decorator_list or n.name.startswith("_") or n.name in _FORBIDDEN_NAMES:
                error = n.name
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                if n.func.id not in functions | _BUILTINS | _ATTRIBUTES | _HELPERS:
                    error = "unknown function " + n.func.id
            elif not isinstance(n.func, ast.Attribute):
                error = "indirect call"
        if error:
            raise UnsafeScript(f"line {getattr(n, 'lineno', 0)}: forbidden {error}")


def extract_script(reply: str) -> str:
    match = re.search(r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}", reply, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else reply).strip()


# This small generic modelling library is included verbatim in the saved .py file.
# No category-specific geometry or selection by prompt.
_HELPERS = {
    "material",
    "box",
    "rod",
    "ball",
    "ring",
    "tube",
    "lathe",
    "finish",
    "canonicalize",
    "snap_contacts",
}
_LIBRARY = '''
import bpy, math, mathutils, bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from math import sin, cos, pi, radians, sqrt

def material(name, rgb, metallic=0.0, roughness=0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    # Models may emit either unit components or an 8-bit palette.
    divisor=255.0 if max(rgb[:3])>1 else 1.0
    mat.diffuse_color = tuple(channel/divisor for channel in rgb[:3])+(1.0,)
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 90
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.002
    links.new(noise.outputs["Fac"],bump.inputs["Height"])
    links.new(bump.outputs["Normal"],bsdf.inputs["Normal"])
    return mat

def finish(obj, mat, bevel=0.0, smooth=True):
    obj.data.materials.append(mat)
    if obj.type == "MESH":
        for face in obj.data.polygons:
            face.use_smooth = smooth
        if bevel:
            mod = obj.modifiers.new("Edge highlights","BEVEL")
            mod.width = bevel
            mod.segments = 3
            mod.limit_method = 'ANGLE'
    return obj

def box(center, size, mat, bevel=0.01, rotation=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(size=1,location=center)
    obj=bpy.context.object
    obj.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.rotation_euler=rotation
    return finish(obj,mat,min(bevel,min(size)*0.12),False)

def rod(a,b,r,mat,r2=None):
    delta = Vector(b)-Vector(a)
    if delta.length < 1e-7 or r <= 0:
        raise ValueError("rod needs distinct endpoints and a positive radius")
    bpy.ops.mesh.primitive_cone_add(vertices=48,radius1=r,radius2=r if r2 is None else r2,
        depth=delta.length,location=(Vector(a)+Vector(b))/2)
    obj=bpy.context.object
    obj.rotation_euler=delta.to_track_quat("Z","Y").to_euler()
    return finish(obj,mat,min(r,delta.length)*0.035)

def ball(center,radii,mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40,ring_count=24,location=center)
    obj=bpy.context.object
    obj.scale=(radii,)*3 if isinstance(radii,(int,float)) else radii
    return finish(obj,mat)

def ring(center,major,minor,mat,rotation=(0,0,0)):
    bpy.ops.mesh.primitive_torus_add(location=center,major_radius=major,minor_radius=minor,rotation=rotation)
    return finish(bpy.context.object,mat)

def tube(points,r,mat):
    # A planar profile uses (x,z) coordinates in the front plane.
    points=[(p[0],0,p[1]) if len(p)==2 else p for p in points]
    curve=bpy.data.curves.new("Path","CURVE")
    curve.dimensions="3D"
    curve.bevel_depth=r
    curve.bevel_resolution=4
    curve.use_fill_caps=True
    spline=curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points)-1)
    for p,co in zip(spline.bezier_points,points):
        p.co=co
        p.handle_right_type=p.handle_left_type="AUTO"
    obj=bpy.data.objects.new("Tube",curve)
    bpy.context.collection.objects.link(obj)
    return finish(obj,mat)

def lathe(center,profile,mat,segments=64):
    if len(profile)<2 or segments<3 or min(r for r,z in profile)<0:
        raise ValueError("lathe needs at least two (radius, height) pairs")
    verts=[]
    rows=[]
    for r,z in profile:
        count=segments if r else 1
        rows.append([len(verts)+i for i in range(count)])
        verts.extend((r*cos(i*2*pi/segments),r*sin(i*2*pi/segments),z) for i in range(count))
    faces=[]
    for lower,upper in zip(rows,rows[1:]):
        for i in range(segments):
            face=(lower[i%len(lower)],lower[(i+1)%len(lower)],
                  upper[(i+1)%len(upper)],upper[i%len(upper)])
            faces.append(tuple(dict.fromkeys(face)))
    if len(rows[0])>1:
        faces.append(tuple(reversed(rows[0])))
    if len(rows[-1])>1:
        faces.append(tuple(rows[-1]))
    mesh=bpy.data.meshes.new("Turned profile")
    mesh.from_pydata(verts,[],faces)
    obj=bpy.data.objects.new("Lathe",mesh)
    bpy.context.collection.objects.link(obj)
    obj.location=center
    return finish(obj,mat)

def snap_contacts(max_fraction=0.35):
    """Optionally close gaps. Preserve touching assemblies as rigid groups."""
    bpy.context.view_layer.update()
    objects=[o for o in bpy.context.scene.objects if o.type in {"MESH","CURVE"}]
    if not 1<len(objects)<=80 or any(o.parent for o in objects):
        return
    points=[]
    faces=[]
    deps=bpy.context.evaluated_depsgraph_get()
    for o in objects:
        ev=o.evaluated_get(deps)
        mesh=ev.to_mesh()
        points.append([o.matrix_world @ v.co for v in mesh.vertices])
        faces.append([tuple(p.vertices) for p in mesh.polygons])
        ev.to_mesh_clear()
    span=max(max(v[k] for group in points for v in group)-
             min(v[k] for group in points for v in group) for k in range(3))
    # Prim's algorithm on the original surfaces. Translating components before
    # measuring all neighboring gaps can strand a chain of individually close parts.
    trees=[BVHTree.FromPolygons(p,f) for p,f in zip(points,faces)]
    root=min(range(len(objects)),key=lambda i:min(v.z for v in points[i]))
    offsets={root:Vector((0,0,0))}
    pending=set(range(len(objects)))-{root}
    edges={}
    parent=root
    while pending:
        for child in sorted(pending):
            best=edges.get(child,(float("inf"),None))[0]
            if best==0:
                continue
            if trees[child].overlap(trees[parent]):
                edges[child]=(0,offsets[parent])
                continue
            for a,b,sign in ((child,parent,1),(parent,child,-1)):
                for v in points[a][::max(1,len(points[a])//100)]:
                    q,_,_,dist=trees[b].find_nearest(v)
                    if q is not None and dist<best and dist<=span*min(0.4,max_fraction):
                        delta=(q-v)*sign
                        if dist>0:
                            delta+=delta.normalized()*min(dist*0.01,span*0.0001)
                        edges[child]=(dist,offsets[parent]+delta)
                        best=dist
        if not edges:
            break
        parent=min(edges,key=lambda i:(edges[i][0],i))
        offsets[parent]=edges.pop(parent)[1]
        pending.remove(parent)
    for i,delta in offsets.items():
        objects[i].location+=delta
    bpy.context.view_layer.update()

def canonicalize():
    bpy.context.view_layer.update()
    points=[o.matrix_world @ v.co for o in bpy.context.scene.objects if o.type=="MESH" for v in o.data.vertices]
    low=Vector([min(v[i] for v in points) for i in range(3)])
    high=Vector([max(v[i] for v in points) for i in range(3)])
    center=(low+high)/2
    radius=max((v-center).length for v in points)
    offset=center.copy()
    offset.z=low.z
    transform=Matrix.Scale(1/radius,4) @ Matrix.Translation(-offset)
    for ob in bpy.context.scene.objects:
        if not ob.parent:
            ob.matrix_world = transform @ ob.matrix_world
    bpy.context.view_layer.update()
'''

_FINISH = """
if bpy.context.object and bpy.context.object.mode != "OBJECT":
    bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.select_all(action="DESELECT")
for obj in list(bpy.context.scene.objects):
    if obj.type in {"MESH","CURVE","SURFACE","FONT"}:
        obj.select_set(True)
        bpy.context.view_layer.objects.active=obj
if not bpy.context.selected_objects:
    raise ValueError("empty mesh")
bpy.ops.object.convert(target="MESH")
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=False,rotation=True,scale=True)
canonicalize()
bpy.ops.object.join()
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
obj=bpy.context.object
if not obj.data.uv_layers:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project()
    bpy.ops.object.mode_set(mode="OBJECT")
"""

# This trusted driver is run in its own mount/user/network namespace. Only the
# specific input GLB, modelling library, and a fresh output directory are exposed.
_DRIVER = """
import bpy, bmesh, builtins, json, math, mathutils, resource, sys
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,)*2)
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,)*2)
bpy.ops.wm.read_factory_settings(use_empty=True)
mode=sys.argv[-1]
if mode!="pcg":
    bpy.ops.import_scene.gltf(filepath="/input.glb",merge_vertices=True)
    bpy.context.view_layer.update()

def hierarchy():
    result=[]
    for obj in bpy.context.scene.objects:
        corners=[obj.matrix_world @ mathutils.Vector(v) for v in obj.bound_box]
        result.append(dict(name=obj.name,type=obj.type,parent=obj.parent.name if obj.parent else None,
            bounds=[[round(fn(p[i] for p in corners),5) for i in range(3)] for fn in (min,max)],
            vertices=len(obj.data.vertices) if obj.type=="MESH" else 0,
            materials=[s.name for s in obj.material_slots]))
    return result

def geometry_gate():
    mesh=bpy.context.object.data
    points=np.empty(3*len(mesh.vertices),dtype=np.float32)
    mesh.vertices.foreach_get("co",points)
    if not mesh.polygons or not np.isfinite(points).all():
        raise ValueError("empty mesh or non-finite coordinates")
    verts=points.reshape(-1,3)
    span=float(np.linalg.norm(np.ptp(verts,axis=0)))
    bad=sum(p.area<=span**2*1e-13 for p in mesh.polygons)
    if bad:
        raise ValueError(f"degenerate faces: {bad}")
    # Connected shells joined into one object still need actual surface contact.
    adj=[[] for v in verts]
    for e in mesh.edges:
        a,b=e.vertices
        adj[a].append(b)
        adj[b].append(a)
    labels=[-1]*len(verts)
    groups=[]
    for v in range(len(verts)):
        if labels[v]!=-1 or not adj[v]:
            continue
        stack=[v]
        labels[v]=len(groups)
        while stack:
            for n in adj[stack.pop()]:
                if labels[n]==-1:
                    labels[n]=len(groups)
                    stack.append(n)
        groups.append([])
    for p in mesh.polygons:
        groups[labels[p.vertices[0]]].append(tuple(p.vertices))
    if not groups:
        raise ValueError("empty mesh")
    if len(groups)>512:
        raise ValueError("more than 512 disconnected components")
    trees=[]
    bounds=[]
    clouds=[]
    eps=span*0.0005
    for group in groups:
        if not group:
            raise ValueError("loose edges without faces")
        ids=sorted(set(i for face in group for i in face))
        index={v:i for i,v in enumerate(ids)}
        vs=verts[ids]
        clouds.append(vs)
        trees.append(BVHTree.FromPolygons(vs.tolist(),[[index[v] for v in face] for face in group],epsilon=eps))
        bounds.append((vs.min(0),vs.max(0)))
    grounded={i for i,(lo,hi) in enumerate(bounds) if lo[2]<=eps}
    queue=list(grounded)
    while queue:
        i=queue.pop()
        for j,(lo,hi) in enumerate(bounds):
            if j in grounded or np.any(bounds[i][0]>hi+eps) or np.any(bounds[i][1]<lo-eps):
                continue
            # Coplanar end caps, tangent contacts and seam-split vertices can
            # coincide without a triangle crossing. Confirm surface proximity.
            a,b=(i,j) if len(clouds[i])<=len(clouds[j]) else (j,i)
            if trees[i].overlap(trees[j]) or any(
                trees[dst].find_nearest(p,eps)[0] is not None
                for src,dst in ((a,b),(b,a)) for p in clouds[src]
            ):
                grounded.add(j)
                queue.append(j)
    floating=[np.round((lo+hi).astype(float)/2,4).tolist() for i,(lo,hi) in enumerate(bounds) if i not in grounded]
    if floating:
        raise ValueError(f"floating disconnected parts: {len(floating)}, normalized centers {floating[:12]}")

if mode=="inspect":
    Path("/out/hierarchy.json").write_text(json.dumps(hierarchy(),allow_nan=False))
else:
    scope={}
    exec(compile(Path("/library.py").read_text(),"library.py","exec"),scope)
    modules={"bpy":bpy,"math":math,"mathutils":mathutils,"bmesh":bmesh}
    def safe_import(name,*args):
        return modules[name]
    scope["__builtins__"]={key:getattr(builtins,key) for key in SAFE_NAMES}
    scope["__builtins__"]["__import__"]=safe_import
    exec(compile(Path("/program.py").read_text(),"program.py","exec"),scope)
    if mode=="pcg":
        exec(compile(Path("/finish.py").read_text(),"finish.py","exec"),scope)
        geometry_gate()
    bpy.ops.export_scene.gltf(filepath="/out/candidate.glb",export_format="GLB",export_apply=True,
        export_cameras=False,export_lights=False,export_yup=True)
""".replace("SAFE_NAMES", repr(sorted(_BUILTINS)))


@dataclass
class BlenderSandbox:
    blender: str = "blender"
    bwrap: str = "bwrap"
    library_dirs: tuple[str, ...] = ()
    timeout: int = 90

    def run(
        self, code: str, output: Path, *, source: Path | None = None, inspect: bool = False
    ) -> Path:
        if not inspect:
            validate_script(code)
        if inspect and source is None:
            raise ValueError("inspection needs a source")
        mode = "inspect" if inspect else ("surgery" if source else "pcg")
        executable = shutil.which(self.blender)
        if not executable or not shutil.which(self.bwrap):
            raise RuntimeError("Need Blender executable and bubblewrap for isolated execution")
        blender = Path(executable).resolve()
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "out").mkdir()
            args = [
                self.bwrap,
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/usr",
                "/usr",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--chdir",
                "/tmp",
                "--bind",
                str(stage / "out"),
                "/out",
            ]
            for folder in ("lib", "lib64", "bin", "etc/fonts", "etc/ld.so.cache"):
                p = Path("/") / folder
                if p.exists():
                    args += ["--ro-bind", str(p), str(p)]
            if not blender.is_relative_to("/usr"):
                args += ["--ro-bind", str(blender.parent), str(blender.parent)]
            libraries = [str(blender.parent / "lib")]
            for i, folder in enumerate(self.library_dirs):
                args += ["--ro-bind", str(Path(folder).resolve()), f"/extra{i}"]
                libraries.append(f"/extra{i}")
            for name, content in (
                ("library", _LIBRARY),
                ("finish", _FINISH),
                ("program", code),
                ("driver", _DRIVER),
            ):
                script = stage / f"{name}.py"
                script.write_text(content, encoding="utf-8")
                args += ["--ro-bind", str(script), "/" + script.name]
            if source:
                args += ["--ro-bind", str(source.resolve()), "/input.glb"]
            args += [
                "--setenv",
                "LD_LIBRARY_PATH",
                ":".join(libraries),
                str(blender),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--threads",
                "4",
                "--python-exit-code",
                "1",
                "--python",
                "/driver.py",
                "--",
                mode,
            ]
            result = subprocess.run(
                args,
                check=False,
                env={"PATH": os.defpath, "HOME": "/tmp", "LANG": "C.UTF-8"},
                capture_output=True,
                timeout=self.timeout,
                text=True,
                errors="replace",
                stdin=subprocess.DEVNULL,
            )
            name = "hierarchy.json" if inspect else "candidate.glb"
            product = stage / "out" / name
            if result.returncode or product.is_symlink() or not product.is_file():
                raise RuntimeError(result.stderr + "\n" + result.stdout)
            shutil.copyfile(product, output / name)
        return output / name


def inspect_asset(
    mesh: Path, output: Path, config: dict, *, asset_id: str = "candidate"
) -> AssetRecord:
    """Audit and render the actual exported GLB (also used for rollback decisions)."""
    options = {
        "resolution": [320, 320],
        "samples": 8,
        "export_mask": False,
        "export_depth": False,
        "export_normal": False,
        **config,
        "output_dir": str(output),
        "num_views": 6,
        "save_contact_sheet": True,
    }
    record = AssetRecord(asset_id=asset_id, mesh_path=str(mesh))
    audit = AuditReport.model_validate(run_blender_job(record, options, mode="audit")["audit"])
    if not audit.loadable or not audit.face_count or audit.recommended_tier == "discarded":
        raise ValueError("Geometry gate: " + audit.model_dump_json())
    render = RenderBundle.model_validate(run_blender_job(record, options, mode="render")["render"])
    if render.num_views != 6 or not render.contact_sheet_path:
        raise ValueError("Missing six-view sheet")
    return record.model_copy(update={"audit": audit, "render": render})


_PLAN = """Design a coherent, buildable model of the following object with 5 to 9 key parts.
Use Cartesian XYZ dimensions (full sizes), centers and unit RGB, metallic and roughness.
Z points up, -Y is front, place bottom at Z=0. All pieces must physically touch. Give the
shape and direction in each part name. Use realistic, distinct colors. Overall height is 2.
Output ONLY compact JSON with exactly this structure:
{"dimensions":[width,depth,height],"parts":[{"name":"part","dimensions":[width,depth,height],"center":[x,y,z],"material":"name"}],
"materials":{"name":{"rgb":[r,g,b],"metallic":number,"roughness":number}}}
Replace every placeholder with real values.
Target: """

_CODE = """Write executable Blender 4.5 Python to model the target. Return ONLY Python, no prose.
The scene starts empty. Write and call a parameterized build() function using these already
defined bpy helpers. Do NOT redefine helpers. Use positional arguments. No external files,
rendering, cameras, lights, saving, printing, scene clearing, or imports. bpy, math, Vector,
Matrix, pi, sin, cos, radians, sqrt are already imported. Helpers return Blender objects:
material(name, rgb, metallic=0.0, roughness=0.45) returns a Principled noise-bump material
box(center, size, mat, bevel=0.01, rotation=(0,0,0)) full dimensions, Euler radians
rod(a, b, r, mat, r2=None) cylinder between XYZ endpoints, optional end radius
ball(center, radii, mat) sphere or ellipsoid with XYZ radii
ring(center, major, minor, mat, rotation=(0,0,0)) torus in XY plane
tube(points, r, mat) curved tube through list of XYZ points
lathe(center, profile, mat) revolved list of (positive radius, local height) bottom to top.
Use only actual material variables as mat. All points including center are triples.
snap_contacts() at the end closes small air gaps between nearby pieces.
Z up, -Y front. Automatic smoothing, bevels, UVs, origin and grounding on export.
Make the silhouette recognizable. Ensure each part visibly intersects a support, overlap
ends slightly. No detached decorations. Aim for 20 to 40 lines of precise code.
The blueprint is only a sketch. Correct its dimensions and positions to match the target.
Use straight rods for straight mechanical parts. Use lathe for any rotationally symmetric
shape; its local Z values are relative to center. Use tube ONLY for thin curved paths.
For a vertical support centered on height h with length L, the endpoints are h-L/2 and h+L/2.
Do not model everything with boxes. Use explicit numeric coordinates and material calls. There is NO
blueprint variable, no JSON and no input to parse. Start with def build(scale=1.0):
then create the materials, model all the parts and call build() and snap_contacts().
"""


@dataclass
class AgentPCG:
    coder: Chat
    critic: Chat
    sandbox: BlenderSandbox
    max_fix_retries: int = 2
    rounds: int = 2

    def generate(
        self, prompt: str, output: Path, *, render_config: dict | None = None
    ) -> AssetRecord:
        """Keep every attempt on disk, return only the highest blind-scoring valid round."""
        if not prompt.strip() or self.rounds < 1 or self.max_fix_retries < 0:
            raise ValueError("Need a prompt, positive rounds and non-negative retries")
        start = time.monotonic()
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        plan = structured(self.coder, _PLAN + json.dumps(prompt), Blueprint)
        (output / "plan.json").write_text(plan.model_dump_json(indent=2))
        task = _CODE + "\nTarget: " + json.dumps(prompt) + "\nBlueprint: " + plan.model_dump_json()
        best = None
        best_score = -1.0
        refine = ""
        history = []
        for number in range(1, self.rounds + 1):
            begin = time.monotonic()
            folder = output / f"r{number:02d}"
            folder.mkdir(exist_ok=True)
            attempts = []
            feedback = ""
            item = {"round": number, "attempts": attempts}
            history.append(item)
            for index in range(self.max_fix_retries + 1):
                code = extract_script(self.coder(task + refine + feedback))
                script = folder / f"attempt{index}.py"
                script.write_text(code)
                attempt = {"script": str(script), "ast_pass": False}
                attempts.append(attempt)
                try:
                    validate_script(code)
                    attempt["ast_pass"] = True
                    mesh = self.sandbox.run(code, folder)
                    record = inspect_asset(mesh, folder, render_config or {}, asset_id=output.name)
                    if (
                        record.audit.degenerate_face_ratio
                        or "non_finite_geometry" in record.audit.defects
                    ):
                        raise ValueError("Geometry gate: " + record.audit.model_dump_json())
                except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    attempt["diagnostics"] = str(exc)
                    feedback = (
                        "\nFix this previous program:\n"
                        + code
                        + "\nExact execution diagnostics:\n"
                        + str(exc)
                        + "\nRegenerate complete corrected Python. Do not repeat the failed code. "
                        "Remove or attach floating parts and use intersecting endpoints. "
                        "End with snap_contacts(0.4) after calling build()."
                    )
                    continue
                sheet = Path(record.render.contact_sheet_path)
                score = judge(self.critic, prompt, sheet)
                standalone = folder / "model.py"
                standalone.write_text(
                    _LIBRARY
                    + "\nbpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    + code
                    + "\n"
                    + _FINISH
                )
                item.update(
                    rubric=score.model_dump(),
                    mesh_path=str(mesh),
                    sheet=str(sheet),
                    script=str(standalone),
                    recovered=bool(index),
                )
                if score.overall > best_score:
                    best, best_score = record, score.overall
                    refine = (
                        "\nImprove this working program based on the visual critique. "
                        "Keep its successful parts. Return the entire revised program.\n"
                        + code
                        + "\nCritique: "
                        + score.critique
                    )
                break
            item["seconds"] = time.monotonic() - begin
            (output / "rounds.json").write_text(json.dumps(history, indent=2))
            if best is None:
                refine = feedback
        if best is None:
            raise RuntimeError("No valid candidate. " + history[-1]["attempts"][-1]["diagnostics"])
        return best.model_copy(
            update={
                "source": AssetSource.GAP_SYNTH,
                "extra": {
                    "prompt": prompt,
                    "rounds": history,
                    "best_score": best_score,
                    "seconds": time.monotonic() - start,
                },
            }
        )
