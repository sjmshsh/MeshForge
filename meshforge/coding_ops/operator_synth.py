"""Cluster-level synthesis and shadow replay. No generated Python is imported or executed.

Predicates are scalar expressions. Transforms compose bounded mesh operations or
define a per-vertex coordinate map. The worker receives only JSON scalars and a
copy of the geometry. It has no model credentials, filenames or evaluator objects.
The host reimports every staged branch and retains the original on any failure.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import trimesh

from meshforge.coding_ops.cluster_miner import (
    AXIS,
    COUNTEREXAMPLES,
    DEBRIS,
    DUPLICATE,
    FAMILIES,
    INDEX_COUNTS,
    INDEX_LIMIT,
    NORMALS,
    REPEATED,
    UV,
    ZERO_AREA,
    ClusterKey,
    ClusterSplit,
    mechanism_allowed,
    surviving_audit,
)
from meshforge.contracts import AssetRecord, RepairResult
from meshforge.eval.calibration import uv_jacobian_ratio
from meshforge.ops.base import BaseOp

_FIELDS = frozenset(
    [
        "is_watertight",
        "component_count",
        "winding_consistent",
        "solid_single_sided",
        "signed_volume",
        "self_intersection_ratio",
        "area_fraction",
        "volume_fraction",
        "disconnected",
        "nonfunctional_debris",
        "duplicate_export",
        "translated_match",
        "axis_mapping_verified",
        "axis_mismatch",
        "has_uv",
        "unique_source_binding",
        "binding_mismatch",
        "texture_digest_match",
        "face_count",
        "vertex_count",
        "flipped_normal_ratio",
        "tiny_island_ratio",
        "has_textures",
        "material_count",
        "indexed_static",
        *INDEX_COUNTS.values(),
    ]
).union(*COUNTEREXAMPLES.values())
_ACTIONS = {
    NORMALS: "flip_winding",
    UV: "restore_binding",
    AXIS: "undo_axis",
    DEBRIS: "drop_shell",
    DUPLICATE: "drop_shell",
    ZERO_AREA: "drop_zero_area",
    REPEATED: "deduplicate_triangles",
}
_IMPORTS = {
    "math": {"isfinite", "fabs", "sqrt"},
    "numpy": {"isfinite", "abs", "sqrt"},
    "trimesh": set(),
    "bpy": set(),
}


def _program(code: str, *, transform=False):
    """Translate a closed subset of the AST to JSON instructions. Imports only
    declare aliases. Neither native modules nor Python objects are exposed.
    """
    if type(code) is not str or len(code.encode()) > 4096:
        raise ValueError("invalid program size")
    try:
        tree = ast.parse(code)
    except (RecursionError, SyntaxError, ValueError) as exc:
        raise ValueError("invalid syntax") from exc
    if len(list(ast.walk(tree))) > 160:
        raise ValueError("program too complex")
    aliases = {}
    body = tree.body[:]
    while body and isinstance(body[0], ast.Import):
        for item in body.pop(0).names:
            name = item.asname or item.name
            if (
                item.name not in _IMPORTS
                or name.startswith("_")
                or name in aliases
                or name in _FIELDS
                or name in _ACTIONS.values()
            ):
                raise ValueError("forbidden import")
            aliases[name] = item.name

    def expression(node, coords=False):
        def sub(x):
            return expression(x, coords)

        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (bool, int, float)
            and abs(node.value) <= 1e12
        ):
            return ["literal", node.value]
        if isinstance(node, ast.Name) and (
            node.id in _FIELDS or coords and node.id in ("x", "y", "z")
        ):
            return ["field", node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
            return [type(node.op).__name__, sub(node.operand)]
        if isinstance(node, ast.BoolOp):
            return [type(node.op).__name__, *map(sub, node.values)]
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
        ):
            return [type(node.ops[0]).__name__, sub(node.left), sub(node.comparators[0])]
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            return [type(node.op).__name__, sub(node.left), sub(node.right)]
        if isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1:
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                module = aliases.get(func.value.id)
                if module and func.attr in _IMPORTS[module]:
                    return [func.attr, sub(node.args[0])]
        raise ValueError("forbidden expression")

    if not body or not all(isinstance(stmt, ast.Expr) for stmt in body):
        raise ValueError("only expressions are allowed")
    if not transform:
        if len(body) != 1:
            raise ValueError("expected one predicate")
        return expression(body[0].value)
    plan = []
    for stmt in body:
        call = stmt.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords:
            raise ValueError("forbidden transform")
        name = call.func.id
        if name == "map_vertices" and len(call.args) == 3:
            plan.append([name, *(expression(arg, True) for arg in call.args)])
        elif name in _ACTIONS.values() and not call.args:
            plan.append([name])
        else:
            raise ValueError("unknown transform or arguments")
    if len(plan) > 4:
        raise ValueError("at most four transforms")
    return plan


@dataclass(frozen=True)
class SynthesizedOperatorSpec:
    operator_id: str
    target_cluster: ClusterKey
    trigger_predicate_code: str
    reject_predicate_code: str
    transform_code: str
    max_vertex_displacement: float
    max_face_change_ratio: float
    code_sha256: str = ""
    version: str = "1"

    def __post_init__(self):
        for value in (self.operator_id, self.version):
            if not isinstance(value, str) or not re.fullmatch("[A-Za-z0-9_.-]{1,96}", value):
                raise ValueError("invalid identity")
        if (
            not isinstance(self.target_cluster, ClusterKey)
            or self.target_cluster.defect_signature not in FAMILIES
        ):
            raise ValueError("unknown cluster")
        for limit in (self.max_vertex_displacement, self.max_face_change_ratio):
            if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
                raise ValueError("invalid mutation limit")
        if self.max_face_change_ratio > 1:
            raise ValueError("invalid face ratio")
        self.program()
        payload = asdict(self)
        del payload["code_sha256"]
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if self.code_sha256 and self.code_sha256 != digest:
            raise ValueError("code digest mismatch")
        object.__setattr__(self, "code_sha256", digest)

    def program(self):
        return [
            _program(self.trigger_predicate_code),
            _program(self.reject_predicate_code),
            _program(self.transform_code, transform=True),
        ]

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, "target_cluster": ClusterKey(*data["target_cluster"])})


def reference_operator(target: ClusterKey | str) -> SynthesizedOperatorSpec:
    """Expert rules, subject to the same independent verification as generated code."""
    if isinstance(target, str):
        target = ClusterKey("*", target, "*", "*")
    family = target.defect_signature
    trigger = {
        NORMALS: "is_watertight and winding_consistent and component_count == 1 and signed_volume < 0 and solid_single_sided and self_intersection_ratio == 0",
        UV: "unique_source_binding and has_uv and binding_mismatch and texture_digest_match",
        DUPLICATE: "duplicate_export and translated_match",
        AXIS: "axis_mismatch and axis_mapping_verified",
        DEBRIS: "nonfunctional_debris and disconnected and area_fraction < 0.0001 and volume_fraction < 0.0001",
        **{
            k: f"indexed_static and {v} > 0 and {v} <= face_count * {INDEX_LIMIT}"
            for k, v in INDEX_COUNTS.items()
        },
    }[family]
    return SynthesizedOperatorSpec(
        "expert." + family,
        target,
        trigger,
        " or ".join(COUNTEREXAMPLES[family]),
        _ACTIONS[family] + "()",
        2.0 if family == AXIS else 0.0,
        INDEX_LIMIT if family in INDEX_COUNTS else 0.5 if family in (DUPLICATE, DEBRIS) else 0.0,
    )


@dataclass(frozen=True)
class MockBackend:
    """Deterministic offline completion for testing the same prompt/parse path."""

    response: Mapping

    def __call__(self, prompt: str) -> str:
        return json.dumps(dict(self.response))


def openai_backend(model: str, **options):
    from meshforge.synth import OpenAIChat

    return OpenAIChat(model, **options)


def local_qwen_backend(model="Qwen/Qwen2.5-Coder-7B-Instruct", **options):
    from meshforge.synth import HFChat

    return HFChat(model, **options)


def synthesize_operator(
    split: ClusterSplit, backend: Callable[[str], str]
) -> SynthesizedOperatorSpec:
    """One completion for a frozen cluster. Never send identifiers, paths or held-out rows."""
    cluster = split.cluster
    key = cluster.key
    if not cluster.verified or key.defect_signature not in FAMILIES:
        raise ValueError("unverified target")
    if not all(re.fullmatch("[a-zA-Z0-9_+.-]{1,96}", field) for field in key):
        raise ValueError("invalid cluster labels")
    examples = [_scalars(sample.telemetry) for sample in split.examples]
    prompt = {
        "task": "Return one JSON object only. Synthesize a deterministic idempotent repair.",
        "fields": [
            "operator_id",
            "version",
            "trigger_predicate_code",
            "reject_predicate_code",
            "transform_code",
            "max_vertex_displacement",
            "max_face_change_ratio",
        ],
        "target": key._asdict(),
        "positive_examples": examples,
        "must_reject": COUNTEREXAMPLES[key.defect_signature],
        "grammar": "Boolean scalar Python expressions with and/or/not, comparisons, + - * /, optional math.isfinite, math.sqrt, math.fabs after import math. No attributes, assignments, loops or I/O. Use the listed actions as statements, at most four. map_vertices accepts scalar expressions of x,y,z. Bounds are absolute world distance and absolute face count delta divided by initial count.",
        "telemetry": sorted(_FIELDS),
        "actions": [
            "flip_winding()",
            "restore_binding()",
            "undo_axis()",
            "drop_shell()",
            "map_vertices(x,y,z)",
        ],
    }
    if key.defect_signature in INDEX_COUNTS:
        prompt.update(
            task=(
                "Return a single JSON object, no markdown. Write an idempotent Python "
                "operator for the target across different mesh sizes. operator_id and version "
                "are short ASCII identifier strings. Use two boolean expression strings with "
                "bare field names. trigger_predicate_code must require positive evidence. "
                "reject_predicate_code must reject ANY listed counterexample. transform_code "
                "must be one allowed Python call as a string. Both limits are JSON numbers."
            ),
            rules=(
                "Only edit indexed static geometry, remove at most 1 percent of total faces, "
                "zero displacement. Never touch a positive-area sliver, an opposite winding, "
                "a different UV seam or a different primitive. Zero area is proved exactly. "
                "Repetition requires identical oriented indices in the same primitive. "
                "Never merge transparent layers. Do not match individual example counts."
            ),
            telemetry=sorted(set.intersection(*(set(e) for e in examples))),
            actions=[_ACTIONS[f] + "()" for f in INDEX_COUNTS],
        )
    answer = backend(json.dumps(prompt, sort_keys=True, allow_nan=False))
    if not isinstance(answer, str) or len(answer) > 16384:
        raise ValueError("invalid completion")
    # Local chat templates often enclose the entire object in one JSON fence.
    # Never search arbitrary surrounding text for a usable program.
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer.strip(), re.DOTALL)
    data = json.loads(fenced[1] if fenced else answer)
    if not isinstance(data, dict) or set(data) != set(prompt["fields"]):
        raise ValueError("unexpected completion schema")
    return SynthesizedOperatorSpec(target_cluster=key, **data)


def _scalars(facts):
    return {
        k: v
        for k, v in facts.items()
        if k in _FIELDS and type(v) in (bool, int, float) and math.isfinite(v)
    }


def _worker():
    # Standalone trusted driver, run with -I -S. Never concatenate candidate text
    # into the driver. The candidate sees only typed numbers and fixed operations.
    import json
    import math
    import operator
    import resource
    import signal
    import sys

    cap = int(sys.argv[1])
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))

    def check_memory(*_):
        # Darwin doesn't implement RLIMIT_AS. ru_maxrss is in bytes there.
        # On Linux use RLIMIT_AS, avoiding any inherited pre-exec RSS peak.
        if sys.platform == "darwin" and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > cap:
            raise MemoryError

    if sys.platform == "darwin":
        signal.signal(signal.SIGALRM, check_memory)
        signal.setitimer(signal.ITIMER_REAL, 0.005, 0.005)

    def audit(event, args):
        if event in ("open", "exec", "compile", "import") or event.startswith(
            ("os.", "socket.", "subprocess.", "ctypes.", "sys.set", "shutil.")
        ):
            raise PermissionError(event)

    sys.addaudithook(audit)
    check_memory()
    trigger, reject, actions, fields, params, mesh = json.load(sys.stdin)
    binary = {
        "Add": operator.add,
        "Sub": operator.sub,
        "Div": operator.truediv,
        "Mult": operator.mul,
        "Lt": operator.lt,
        "LtE": operator.le,
        "Gt": operator.gt,
        "GtE": operator.ge,
        "Eq": operator.eq,
        "NotEq": operator.ne,
    }
    unary = {
        "Not": operator.not_,
        "USub": operator.neg,
        "abs": abs,
        "fabs": math.fabs,
        "sqrt": math.sqrt,
        "isfinite": math.isfinite,
    }

    def value(expr):
        op, *args = expr
        if op == "literal":
            return args[0]
        if op == "field":
            return fields[args[0]]
        if op == "And":
            return all(map(value, args))
        if op == "Or":
            return any(map(value, args))
        if op in unary:
            return unary[op](value(args[0]))
        result = binary[op](value(args[0]), value(args[1]))
        if abs(result) > 1e15 or not math.isfinite(result):
            raise ValueError("numeric limit")
        return result

    def predicate(expr):
        result = value(expr)
        if type(result) is not bool:
            raise ValueError("nonboolean predicate")
        return result

    def transform(step):
        name, *args = step
        if name == "flip_winding":
            for face in mesh["f"]:
                face[1], face[2] = face[2], face[1]
            for normal in mesh.get("n", []):
                normal[:] = [-a for a in normal]
            for tangent in mesh.get("t", []):
                tangent[3] *= -1
        elif name == "restore_binding":
            mesh["binding"] = params["binding"]
        elif name == "undo_axis":
            for attr in ("v", "n", "t"):
                for p in mesh.get(attr, []):
                    p[:3] = [sum(i * j for i, j in zip(row, p)) for row in params["rotation"]]
        elif name == "map_vertices":
            for p in mesh["v"]:
                fields.update(zip("xyz", p))
                p[:] = [value(expr) for expr in args]
        elif name == "drop_shell":
            drop = set(params["remove"])
            faces = [f for i, f in enumerate(mesh["f"]) if i not in drop]
            ids = sorted({i for f in faces for i in f})
            index = {v: i for i, v in enumerate(ids)}
            mesh["f"] = [[index[i] for i in f] for f in faces]
            for attr in ("v", "ids", "n", "t"):
                if attr in mesh:
                    mesh[attr] = [mesh[attr][i] for i in ids]
        elif name in ("drop_zero_area", "deduplicate_triangles"):
            for i, rows in enumerate(params[name]):
                drop = set(rows)
                part = mesh["primitives"][i]
                mesh["primitives"][i] = [f for j, f in enumerate(part) if j not in drop]
        else:
            raise ValueError("invalid step")

    if predicate(reject):
        status = "reject_predicate"
    elif not predicate(trigger):
        status = "not_triggered"
    else:
        status = "triggered"
        for action in actions:
            transform(action)
    check_memory()
    json.dump([status, mesh], sys.stdout, allow_nan=False, separators=(",", ":"))
    check_memory()


_DRIVER = (
    inspect.getsource(_worker)
    + """
import signal
try:
    _worker()
except MemoryError:
    raise SystemExit(42)
except Exception as exc:
    import sys
    print(type(exc).__name__,str(exc)[:128],file=sys.stderr)
    raise SystemExit(43)
finally:
    # CPython restores default signal handlers during shutdown.
    signal.setitimer(signal.ITIMER_REAL, 0)
"""
)


def _run(spec, facts, params, mesh, stage, timeout, memory_mb):
    # A JSON mesh, never a pickle or a source path, crosses this boundary.
    fields = dict.fromkeys(_FIELDS, False)
    fields.update(_scalars(facts))
    payload = json.dumps(
        [*spec.program(), fields, params, mesh], allow_nan=False, separators=(",", ":")
    ).encode()
    cap = memory_mb * 1024**2
    # Reserve interpreter startup memory even on systems where a newly applied
    # address-space limit does not evict already resident pages.
    if memory_mb < 8 or len(payload) > cap // 4:
        raise ValueError("memory_limit")
    with stage.open("wb") as stream:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", _DRIVER, str(cap)],
            env={},
            cwd=stage.parent,
            input=payload,
            stdout=stream,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    if result.returncode == 42:
        raise ValueError("memory_limit")
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()[:180]
        raise ValueError(f"worker_error[{result.returncode}] {detail}")
    status, out = json.loads(stage.read_bytes())
    if status not in ("triggered", "not_triggered", "reject_predicate"):
        raise ValueError("invalid_worker_status")
    return status, out


def _digest(blob):
    return hashlib.sha256(blob).hexdigest()


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass
class _Surface:
    mesh: dict
    encode: Callable[[dict], bytes]
    uv: dict
    textures: tuple = ()
    double_sided: bool = False
    color: np.ndarray | None = None


def _glb_chunks(data):
    magic, version, total, size, kind = struct.unpack_from("<4sIII4s", data)
    _require((magic, version, total, kind) == (b"glTF", 2, len(data), b"JSON"), "invalid_glb")
    doc = json.loads(data[20 : 20 + size])
    length, kind = struct.unpack_from("<I4s", data, 20 + size)
    binary = memoryview(data)[28 + size :]
    _require(kind == b"BIN\0" and length == len(binary), "invalid_glb_buffer")
    return doc, binary


def _read_surface(data, suffix):
    """Lossless subset. Reject complex scenes instead of flattening them or
    resolving external material, buffer or texture URIs in the evaluator.
    """
    if suffix == ".obj":
        v, f = [], []
        for line in data.decode().splitlines():
            tokens = line.partition("#")[0].split()
            if not tokens:
                continue
            name, *args = tokens
            _require(name in ("v", "f") and len(args) == 3, "unsupported_obj_channels")
            if name == "v":
                v.append(list(map(float, args)))
            else:
                f.append([int(i) - 1 for i in args])

        def write_obj(out):
            verts = ("v " + " ".join(map(str, p)) for p in out["v"])
            faces = ("f " + " ".join(str(i + 1) for i in tri) for tri in out["f"])
            return ("\n".join(verts) + "\n" + "\n".join(faces) + "\n").encode()

        return _Surface({"v": v, "f": f, "ids": list(range(len(v)))}, write_obj, {})

    _require(suffix == ".glb", "unsupported_format")
    doc, binary = _glb_chunks(data)
    _require(
        len(doc["buffers"]) == len(doc["meshes"]) == 1
        and all("uri" not in x for x in doc["buffers"] + doc.get("images", []))
        and not any(
            doc.get(k) for k in ("skins", "animations", "extensionsUsed", "extensionsRequired")
        )
        and [n["mesh"] for n in doc["nodes"] if "mesh" in n] == [0]
        and not any(
            set(n) & {"matrix", "rotation", "scale", "translation", "skin"} for n in doc["nodes"]
        ),
        "unsupported_scene",
    )
    (primitive,) = doc["meshes"][0]["primitives"]
    _require(
        primitive.get("mode", 4) == 4 and not primitive.get("targets"), "unsupported_primitive"
    )
    channels = {**primitive["attributes"], "indices": primitive["indices"]}
    _require(len(set(channels.values())) == len(channels), "shared_accessors")
    arrays = {}
    for name, index in channels.items():
        _require(
            name in ("POSITION", "NORMAL", "TANGENT", "indices", "COLOR_0")
            or re.fullmatch("TEXCOORD_[0-9]+", name),
            "unsupported_attribute",
        )
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        _require(
            not a.get("sparse") and not a.get("normalized") and view["buffer"] == 0,
            "unsupported_accessor",
        )
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        stride = view.get("byteStride", width * dtype.itemsize)
        offset = a.get("byteOffset", 0)
        _require(
            (name == "indices") == (dtype.kind == "u")
            and 0 < a["count"] <= 3_000_000
            and stride >= width * dtype.itemsize
            and offset >= 0
            and offset + (a["count"] - 1) * stride + width * dtype.itemsize <= view["byteLength"],
            "invalid_accessor",
        )
        arrays[name] = np.ndarray(
            (a["count"], width),
            dtype,
            buffer=binary,
            offset=view.get("byteOffset", 0) + offset,
            strides=(stride, dtype.itemsize),
        )
    vertices = arrays["POSITION"]
    _require(
        all(
            len(a) == len(vertices) and np.isfinite(a).all()
            for k, a in arrays.items()
            if k != "indices"
        ),
        "invalid_attributes",
    )
    mesh = {
        "v": vertices.tolist(),
        "f": arrays["indices"].reshape(-1, 3).tolist(),
        "ids": list(range(len(vertices))),
    }
    for name, k in (("NORMAL", "n"), ("TANGENT", "t")):
        if name in arrays:
            mesh[k] = arrays[name].tolist()
    uv = {int(k[9:]): v for k, v in arrays.items() if k.startswith("TEXCOORD_")}
    _require(all(u.shape[1] == 2 for u in uv.values()), "invalid_uv")
    material = doc["materials"][primitive["material"]] if "material" in primitive else {}
    slot = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    textures = []
    for tex in doc.get("textures", []):
        image = doc["images"][tex["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        pos = view.get("byteOffset", 0)
        _require(0 <= pos < pos + view["byteLength"] <= len(binary), "bad_image_view")
        textures.append(_digest(binary[pos : pos + view["byteLength"]]))
    if slot is not None:
        mesh["binding"] = [slot["index"], slot.get("texCoord", 0)]
        _require(0 <= slot["index"] < len(textures) and mesh["binding"][1] in uv, "invalid_binding")

    def write_glb(out):
        # Append changed views, preserving all untouched attributes and embedded images.
        buf = bytearray(binary)
        ids = out["ids"]
        for name, index in channels.items():
            values = arrays[name]
            field = {"indices": "f", "POSITION": "v", "NORMAL": "n", "TANGENT": "t"}.get(name)
            replacement = (
                np.asarray(out[field], dtype=values.dtype).reshape(-1, values.shape[1])
                if field
                else values[ids]
            )
            if np.array_equal(replacement, values):
                continue
            a = doc["accessors"][index]
            view = {"buffer": 0, "byteOffset": len(buf), "byteLength": replacement.nbytes}
            a.update(
                count=len(replacement),
                bufferView=len(doc["bufferViews"]),
                byteOffset=0,
                min=replacement.min(axis=0).tolist(),
                max=replacement.max(axis=0).tolist(),
            )
            doc["bufferViews"].append(view)
            buf.extend(replacement.tobytes())
            buf.extend(b"\0" * (-len(buf) % 4))
        if slot is not None:
            slot["index"], slot["texCoord"] = out["binding"]
        doc["buffers"][0]["byteLength"] = len(buf)
        head = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        head += b" " * (-len(head) % 4)
        return (
            struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(buf), len(head), b"JSON")
            + head
            + struct.pack("<I4s", len(buf), b"BIN\0")
            + buf
        )

    return _Surface(
        mesh,
        write_glb,
        uv,
        tuple(textures),
        material.get("doubleSided", False),
        arrays.get("COLOR_0"),
    )


def _collinear(triangle):
    """Prove exact collinearity of the original finite float32 coordinates."""
    p, q, r = [list(map(Fraction, xyz.tolist())) for xyz in triangle]
    a = [x - y for x, y in zip(q, p)]
    b = [x - y for x, y in zip(r, p)]
    return all(a[i] * b[i - 1] == b[i] * a[i - 1] for i in range(3))


def _index_rows(vertices, faces):
    # The floating filter only nominates candidates. A rounded zero can be
    # a positive-area sliver, so confirm with rational arithmetic.
    p, q, r = vertices[faces].astype(float).transpose(1, 0, 2)
    candidates = np.flatnonzero(~np.cross(q - p, r - p).any(axis=1))
    _require(len(candidates) <= 8192, "zero_area_budget")
    zero = [int(i) for i in candidates if _collinear(vertices[faces[i]])]
    # Rotate to the lowest corner without reversing winding. Never compare
    # indices from different primitives, even when the material is identical.
    rotated = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
    oriented = np.take_along_axis(faces, rotated, axis=1)
    keys = np.ascontiguousarray(oriented).view(f"V{3 * faces.itemsize}")
    repeated = np.ones(len(faces), dtype=bool)
    repeated[np.unique(keys, return_index=True)[1]] = False
    repeated[zero] = False
    return zero, np.flatnonzero(repeated).tolist()


class _IndexedScene:
    """Static indexed GLB. Keep node transforms, instances and primitive boundaries.

    A shared buffer view can be read, but a changed accessor must have a
    unique owner. Relocate its payload rather than editing another channel.
    """

    def __init__(self, data):
        self.doc, binary = _glb_chunks(data)
        doc, n = self.doc, len(binary)
        _require(
            len(doc["buffers"]) == 1
            and 0 <= n - doc["buffers"][0]["byteLength"] <= 3
            and not any("uri" in x for x in doc["buffers"] + doc.get("images", []))
            and not any(doc.get(k) for k in ("skins", "animations"))
            and all(
                k.startswith("KHR_materials_") or k == "KHR_texture_transform"
                for k in doc.get("extensionsUsed", []) + doc.get("extensionsRequired", [])
            ),
            "unsupported_scene",
        )
        self.views = []
        for view in doc["bufferViews"]:
            pos = view.get("byteOffset", 0)
            end = pos + view["byteLength"]
            _require(view["buffer"] == 0 and 0 <= pos < end <= n, "invalid_view")
            self.views.append(binary[pos:end])
        # Bound amplification if many views point at the same bytes.
        _require(sum(map(len, self.views)) <= 2 * n, "view_budget")
        for image in doc.get("images", []):
            _require(0 <= image["bufferView"] < len(self.views), "bad_image_view")
        self.parts = [p for m in doc["meshes"] for p in m["primitives"]]
        _require(0 < len(self.parts) <= 4096, "invalid_primitive_count")
        self.arrays = {}
        self.faces = []
        self.rows = {ZERO_AREA: [], REPEATED: []}
        count = vertices = 0
        unsafe = blended = empty = False
        for part in self.parts:
            _require(
                part.get("mode", 4) == 4
                and "indices" in part
                and not part.get("targets")
                and not part.get("extensions"),
                "unsupported_primitive",
            )
            attrs = part["attributes"]
            _require(
                len(attrs) <= 32
                and all(
                    re.fullmatch("POSITION|NORMAL|TANGENT|(?:TEXCOORD|COLOR)_[0-9]+", k)
                    for k in attrs
                ),
                "unsupported_attribute",
            )
            xyz = self._array(attrs["POSITION"])
            indices = self._array(part["indices"])
            count += len(indices) // 3
            vertices += len(xyz)
            _require(
                xyz.shape[1] == 3
                and xyz.dtype.kind == "f"
                and indices.shape[1] == 1
                and indices.dtype.kind == "u"
                and len(indices) % 3 == 0
                and indices.max() < len(xyz)
                and count <= 500_000
                and vertices <= 1_500_000,
                "invalid_index_budget",
            )
            for key, i in attrs.items():
                if key != "POSITION":
                    _require(len(self._array(i)) == len(xyz), "invalid_attribute_count")
            mat = {}
            if "material" in part:
                _require(0 <= part["material"] < len(doc["materials"]), "invalid_material")
                mat = doc["materials"][part["material"]]
            blended |= mat.get("alphaMode", "OPAQUE") != "OPAQUE" or any(
                key in mat.get("extensions", {})
                for key in ("KHR_materials_transmission", "KHR_materials_volume")
            )
            faces = indices.reshape(-1, 3)
            self.faces.append(faces)
            zero, repeated = _index_rows(xyz, faces)
            self.rows[ZERO_AREA].append(zero)
            self.rows[REPEATED].append(repeated)
            empty |= len(zero) == len(faces)
            # Compact only newly orphaned attributes. Refuse pre-existing
            # loose vertices so they cannot be silently deleted as collateral.
            unsafe |= len(np.unique(faces)) != len(xyz)
        self.facts = {
            "indexed_static": True,
            "face_count": count,
            "vertex_count": vertices,
            "material_count": len(doc.get("materials", [])),
            "has_textures": bool(doc.get("textures")),
            "has_uv": any("TEXCOORD_0" in p["attributes"] for p in self.parts),
            "empty_primitive": empty,
            "unsafe_compaction": unsafe,
            "blended_material": blended,
            "dynamic_geometry": False,
            **{field: sum(map(len, self.rows[k])) for k, field in INDEX_COUNTS.items()},
        }

    def _array(self, i):
        _require(type(i) is int and i >= 0 and i not in self.arrays, "shared_accessors")
        a = self.doc["accessors"][i]
        j = a["bufferView"]
        _require(
            0 <= j < len(self.views)
            and not a.get("sparse")
            and not (a.get("normalized") and a["type"] == "SCALAR"),
            "unsupported_accessor",
        )
        dt = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        stride = self.doc["bufferViews"][j].get("byteStride", dt.itemsize * width)
        offset = a.get("byteOffset", 0)
        _require(
            0 < a["count"] <= 1_500_000
            and offset >= 0
            and stride >= width * dt.itemsize
            and offset + (a["count"] - 1) * stride + dt.itemsize * width <= len(self.views[j]),
            "invalid_accessor",
        )
        arr = np.ndarray((a["count"], width), dt, self.views[j], offset, (stride, dt.itemsize))
        _require(np.isfinite(arr).all(), "nonfinite_channel")
        self.arrays[i] = arr
        return arr

    @property
    def mesh(self):
        return {"primitives": [f.tolist() for f in self.faces]}

    @property
    def params(self):
        return {_ACTIONS[k]: v for k, v in self.rows.items()}

    def encode(self, proposal):
        doc = copy.deepcopy(self.doc)
        views = list(self.views)
        owners = Counter(a.get("bufferView") for a in doc["accessors"] + doc.get("images", []))

        def write(i, values):
            a = doc["accessors"][i]
            j = a["bufferView"]
            if owners[j] > 1 or len(views[j]) != self.arrays[i].nbytes:
                a["bufferView"] = j = len(views)
                doc["bufferViews"].append({"buffer": 0})
                views.append(None)
                a.pop("byteOffset", None)
            doc["bufferViews"][j].pop("byteStride", None)
            views[j] = values.tobytes()
            a["count"] = len(values)
            for key, fn in (("min", np.min), ("max", np.max)):
                if key in a:
                    a[key] = fn(values, axis=0).tolist()

        for p, old, raw in zip(self.parts, self.faces, proposal["primitives"], strict=True):
            f = np.asarray(raw)
            _require(
                f.ndim == 2
                and f.shape[1] == 3
                and f.dtype.kind in "iu"
                and f.min() >= 0
                and f.max() <= old.max(),
                "invalid_proposed_faces",
            )
            if np.array_equal(f, old):
                continue
            if len(np.unique(f)) < len(np.unique(old)):
                ids, inv = np.unique(f, return_inverse=True)
                for i in p["attributes"].values():
                    write(i, self.arrays[i][ids])
                f = inv.reshape(-1, 3)
            write(p["indices"], f.astype(old.dtype).reshape(-1, 1))
        buf = bytearray()
        for view, payload in zip(doc["bufferViews"], views, strict=True):
            view.update(byteOffset=len(buf), byteLength=len(payload))
            buf.extend(payload)
            buf.extend(b"\0" * (-len(buf) % 4))
        doc["buffers"][0]["byteLength"] = len(buf)
        head = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        head += b" " * (-len(head) % 4)
        return (
            struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(buf), len(head), b"JSON")
            + head
            + struct.pack("<I4s", len(buf), b"BIN\0")
            + buf
        )

    def verify(self, after, spec):
        """Check retained *ordered corners* in every channel on reimport.

        Identical positions and corner attributes imply identical UV Jacobians
        and projected positions on all retained faces, including open surfaces.
        """
        family = spec.target_cluster.defect_signature
        n = self.facts["face_count"]
        delta = self.facts[INDEX_COUNTS[family]]
        _require(delta / n <= spec.max_face_change_ratio, "face_change_limit")
        _require(after.facts[INDEX_COUNTS[family]] == 0, "target_unresolved")
        for key in ("nodes", "scenes", "meshes", "materials", "textures", "samplers", "images"):
            _require(self.doc.get(key) == after.doc.get(key), "scene_regression")
        for image in self.doc.get("images", []):
            j = image["bufferView"]
            _require(self.views[j] == after.views[j], "texture_regression")
        for part, f, g, rows in zip(
            self.parts, self.faces, after.faces, self.rows[family], strict=True
        ):
            retained = np.delete(f, rows, axis=0)
            ids = np.unique(retained)
            compacted = len(ids) < len(np.unique(f))
            _require(np.array_equal(ids[g] if compacted else g, retained), "unexpected_faces")
            for i in part["attributes"].values():
                expected = self.arrays[i][ids] if compacted else self.arrays[i]
                _require(np.array_equal(expected, after.arrays[i]), "attribute_regression")
        return {"removed_faces": delta, "retained_faces": n - delta, "max_reprojection_error": 0.0}


def audit_indexed_glb(data: bytes) -> dict:
    """Audit the surviving branch without image decoding, URI resolution or scene flattening."""
    return _IndexedScene(data).facts


def _intersections(vertices, faces):
    """Fraction of faces in non-adjacent triangle intersections. Sweep AABBs
    then apply the separating-axis test, including in-plane coplanar axes.
    Exhausting the work budget invalidates the metric.
    """
    triangles = vertices[faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    order = low[:, 0].argsort()
    ends = low[order, 0].searchsorted(high[order, 0], side="right")
    _require(np.sum(ends - np.arange(len(order))) <= 50_000_000, "intersection_budget")
    hit = np.zeros(len(faces), bool)
    for j, i in enumerate(order):
        others = order[j + 1 : ends[j]]
        others = others[((low[others] <= high[i]) & (high[others] >= low[i])).all(axis=1)]
        others = others[~(faces[others, :, None] == faces[i]).any(axis=(1, 2))]
        for start in range(0, len(others), 1024):
            ids = others[start : start + 1024]
            a, b = triangles[i], triangles[ids]
            x, y = np.roll(a, -1, axis=0) - a, np.roll(b, -1, axis=1) - b
            n, m = np.cross(x[0], x[1]), np.cross(y[:, 0], y[:, 1])
            axes = np.concatenate(
                [
                    np.broadcast_to(n, (len(b), 1, 3)),
                    m[:, None, :],
                    np.cross(x[None, :, None, :], y[:, None, :, :]).reshape(len(b), 9, 3),
                    np.broadcast_to(np.cross(x, n), (len(b), 3, 3)),
                    np.cross(y, m[:, None, :]),
                ],
                axis=1,
            )
            left, right = axes @ a.T, axes @ b.transpose(0, 2, 1)
            separated = (left.max(2) < right.min(2)) | (right.max(2) < left.min(2))
            collisions = ids[~separated.any(1)]
            if len(collisions):
                hit[i] = True
                hit[collisions] = True
    return float(hit.mean())


def _geometry(surface):
    mesh = surface.mesh
    v = np.asarray(mesh["v"], dtype=float)
    f = np.asarray(mesh["f"])
    _require(
        v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all() and len(v) > 0, "invalid_vertices"
    )
    _require(
        f.ndim == 2
        and f.shape[1] == 3
        and len(f) > 0
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < len(v),
        "invalid_faces",
    )
    for k, width in (("n", 3), ("t", 4)):
        if k in mesh:
            a = np.asarray(mesh[k])
            _require(a.shape == (len(v), width) and np.isfinite(a).all(), "invalid_normals")
    # Weld by exact position for topology only. Keep the original corner indices for UVs.
    points, index = np.unique(v, axis=0, return_inverse=True)
    faces = index.reshape(-1)[f]
    obj = trimesh.Trimesh(points, faces, process=False)
    _require(np.all(obj.area_faces > 0) and np.isfinite(obj.area_faces).all(), "degenerate_faces")
    components = trimesh.graph.connected_components(
        obj.face_adjacency, nodes=np.arange(len(f)), min_len=1
    )
    components = sorted((np.sort(g) for g in components), key=lambda g: g[0])
    intersection = _intersections(points, faces)
    return {
        "is_watertight": bool(obj.is_watertight),
        "winding_consistent": bool(obj.is_winding_consistent),
        "component_count": len(components),
        "signed_volume": float(obj.volume) if obj.is_watertight else 0.0,
        "self_intersection_ratio": intersection,
        "has_uv": bool(surface.uv),
        "has_textures": bool(surface.textures),
        "face_count": len(f),
        "vertex_count": len(v),
    }, components


def _shell(surface, groups, family, evidence, facts, params):
    facts.update(disconnected=False, translated_match=False, area_fraction=1.0, volume_fraction=1.0)
    target = evidence.get("remove_component")
    if len(groups) != 2 or type(target) is not int or target not in (0, 1):
        return
    v, f = np.asarray(surface.mesh["v"]), np.asarray(surface.mesh["f"])
    removed, kept = groups[target], groups[1 - target]
    parts = []
    for ids in (removed, kept):
        xyz, local = np.unique(v[f[ids]].reshape(-1, 3), axis=0, return_inverse=True)
        parts.append(trimesh.Trimesh(xyz, local.reshape(-1, 3), process=False))
    if not all(p.is_volume for p in parts) or facts["self_intersection_ratio"]:
        return
    a, b = parts
    if not np.any((a.bounds[0] > b.bounds[1]) | (b.bounds[0] > a.bounds[1])):
        return  # no overlapping bounds, nested cavities or contacting parts
    facts.update(
        disconnected=True,
        area_fraction=float(a.area / (a.area + b.area)),
        volume_fraction=float(a.volume / (a.volume + b.volume)),
    )
    if family == DUPLICATE and len(removed) == len(kept):
        src, dst = f[kept], f[removed]
        delta = v[dst] - v[src]
        match = np.allclose(delta, delta[0, 0], atol=1e-7, rtol=1e-6)
        channels = [
            *surface.uv.values(),
            surface.color,
            surface.mesh.get("n"),
            surface.mesh.get("t"),
        ]
        facts["translated_match"] = bool(
            match
            and all(
                np.array_equal(np.asarray(c)[src], np.asarray(c)[dst])
                for c in channels
                if c is not None
            )
        )
    params["remove"] = removed.tolist()


def _binding(surface, evidence, facts, params):
    facts.update(binding_mismatch=False, texture_digest_match=False)
    layer = evidence.get("source_texcoord")
    digest = evidence.get("texture_sha256")
    if (
        "binding" not in surface.mesh
        or type(layer) is not int
        or layer not in surface.uv
        or surface.textures.count(digest) != 1
    ):
        return
    for index in {layer, surface.mesh["binding"][1]}:
        uv = surface.uv[index]
        corners = uv[np.asarray(surface.mesh["f"])]
        a, b = (corners[:, 1:] - corners[:, :1]).transpose(1, 0, 2)
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        facts["tiled_uv"] = bool(facts.get("tiled_uv") or uv.min() < 0 or uv.max() > 1)
        facts["mirrored_uv"] = bool(facts.get("mirrored_uv") or (det <= 0).any())
    params["binding"] = [surface.textures.index(digest), layer]
    facts.update(
        texture_digest_match=True, binding_mismatch=surface.mesh["binding"] != params["binding"]
    )


def _measure(surface, family, evidence, axis_target=None):
    facts = dict(evidence)
    measured, groups = _geometry(surface)
    facts.update(measured)
    facts["double_sided"] = bool(surface.double_sided or facts.get("double_sided"))
    params = {}
    if family == UV:
        _binding(surface, evidence, facts, params)
    elif family == AXIS:
        matrix = np.asarray(evidence.get("axis_correction", []), dtype=float)
        valid = (
            matrix.shape == (3, 3)
            and np.isin(matrix, (-1, 0, 1)).all()
            and np.array_equal(matrix.T @ matrix, np.eye(3))
            and np.linalg.det(matrix) == 1
            and not np.array_equal(matrix, np.eye(3))
        )
        facts.update(axis_mapping_verified=bool(valid), axis_mismatch=False)
        if valid:
            params["rotation"] = matrix.tolist()
            vertices = np.asarray(surface.mesh["v"])
            if axis_target is None:
                axis_target = vertices @ matrix.T
            facts["axis_mismatch"] = not np.array_equal(vertices, axis_target)
    elif family in (DEBRIS, DUPLICATE):
        _shell(surface, groups, family, evidence, facts, params)
    return facts, params


def _uv_ratio(surface, layer, selected):
    faces = np.asarray(surface.mesh["f"])[selected]
    ratios = uv_jacobian_ratio(np.asarray(surface.mesh["v"])[faces], surface.uv[layer][faces])
    _require(np.isfinite(ratios).all(), "missing_uv_jacobian")
    return ratios


def _verify(before, after, spec, facts, post, params, ids):
    """Host-only checks on the reloaded file. No candidate-supplied measurements."""
    a, b = before.mesh, after.mesh
    family = spec.target_cluster.defect_signature
    v, w = np.asarray(a["v"]), np.asarray(b["v"])
    f, g = np.asarray(a["f"]), np.asarray(b["f"])
    _require(abs(len(f) - len(g)) / len(f) <= spec.max_face_change_ratio, "face_change_limit")
    retained = np.ones(len(f), bool)
    if family in (DUPLICATE, DEBRIS):
        retained[params["remove"]] = False
        expected_ids = np.unique(f[retained])
    else:
        expected_ids = np.arange(len(v))
    _require(np.array_equal(ids, expected_ids) and len(ids) == len(w), "unexpected_vertices")
    _require(
        np.linalg.norm(w - v[ids], axis=1).max() <= spec.max_vertex_displacement,
        "displacement_limit",
    )
    _require(not facts["is_watertight"] or post["is_watertight"], "watertight_regression")
    _require(
        post["self_intersection_ratio"] <= facts["self_intersection_ratio"],
        "self_intersection_regression",
    )
    _require(not facts["winding_consistent"] or post["winding_consistent"], "winding_regression")
    expected = f[retained]
    if family == NORMALS:
        expected = expected[:, [0, 2, 1]]
        _require(post["signed_volume"] > 0 and post["is_watertight"], "inversion_unresolved")
    if family in (DEBRIS, DUPLICATE):
        _require(post["component_count"] == 1, "shell_unresolved")
    _require(np.array_equal(expected, expected_ids[g]), "unexpected_faces")

    # Three orthographic views of retained landmarks. Axis repairs are compared
    # in the known source frame, never against a PCA orientation.
    reference = v[ids]
    if family == AXIS:
        reference = reference @ np.asarray(params["rotation"]).T
    delta = w - reference
    error = max(
        float(np.linalg.norm(delta[:, pair], axis=1).max()) for pair in ((0, 1), (1, 2), (2, 0))
    )
    _require(error <= 1e-7 and np.array_equal(reference, w), "reprojection_regression")
    for k in ("n", "t"):
        if k in a:
            expected = np.asarray(a[k])[ids].copy()
            if family == AXIS:
                expected[:, :3] = expected[:, :3] @ np.asarray(params["rotation"]).T
            if family == NORMALS:
                expected *= -1 if k == "n" else [1, 1, 1, -1]
            _require(np.array_equal(expected, b.get(k)), "normal_or_tangent_regression")
    binding = params["binding"] if family == UV else a.get("binding")
    _require(
        b.get("binding") == binding and before.textures == after.textures, "binding_regression"
    )
    _require(before.uv.keys() == after.uv.keys(), "missing_uv_set")
    if before.color is not None:
        _require(np.array_equal(before.color[ids], after.color), "color_regression")
    stretch = None
    for layer, uv in before.uv.items():
        _require(np.array_equal(uv[ids], after.uv[layer]), "corner_uv_regression")
        old = _uv_ratio(before, layer, retained)
        new = _uv_ratio(after, layer, slice(None))
        _require(np.all(new <= old * (1 + 1e-6)), "uv_jacobian_regression")
        stretch = max(stretch or 0.0, float(new.max()))
    if family == UV:
        # Also compare *active* coordinate sets. Merely preserving both arrays
        # would miss a switch to a more distorted material binding.
        old = _uv_ratio(before, a["binding"][1], retained)
        new = _uv_ratio(after, binding[1], slice(None))
        _require(np.all(new <= old * (1 + 1e-6)), "active_uv_jacobian_regression")
    return {
        "watertight": post["is_watertight"],
        "self_intersection_ratio": post["self_intersection_ratio"],
        "max_uv_jacobian_ratio": stretch,
        "max_reprojection_error": error,
    }


def _external_metrics(check, source, stage):
    """Optional independent renderer or domain-specific audit, supplied by the host."""
    old, new = check(source), check(stage)
    for key in ("self_intersection_ratio", "uv_jacobian_ratio", "reprojection_error"):
        for metrics in (old, new):
            x = metrics.get(key)
            _require(type(x) in (float, int) and math.isfinite(x) and x >= 0, f"missing_{key}")
        _require(new[key] <= old[key], key + "_regression")
    _require(
        type(old.get("watertight")) is type(new.get("watertight")) is bool, "missing_watertight"
    )
    _require(not old["watertight"] or new["watertight"], "watertight_regression")


class SynthesizedOperator(BaseOp):
    """Shadow operator. No registry side effects and no overwrite of input paths.

    Supply trusted evidence in record.extra["operator_evidence"]. Non-geometric
    authorizations must include source_sha256 for the exact input branch. The
    verifier supports static single-primitive embedded GLB and triangle-only OBJ.
    Index-only repairs also support multiple independent embedded GLB primitives.
    Optional independent_check(path) runs on both files and must return watertight,
    self_intersection_ratio, uv_jacobian_ratio and reprojection_error.
    """

    op_name = "coding_to_operator"

    def __init__(
        self,
        spec: SynthesizedOperatorSpec,
        output_dir,
        *,
        timeout_s=5.0,
        memory_mb=256,
        independent_check: Callable[[Path], Mapping] | None = None,
    ):
        super().__init__()
        _require(
            math.isfinite(timeout_s) and timeout_s > 0 and type(memory_mb) is int and memory_mb > 0,
            "invalid_worker_limits",
        )
        self.spec = replace(spec)  # recheck the digest and syntax at admission
        self.output_dir = Path(output_dir)
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.independent_check = independent_check

    def process(self, record: AssetRecord, *, negative_control=False) -> AssetRecord:
        spec = self.spec
        event = {
            "operator_id": spec.operator_id,
            "version": spec.version,
            "code_sha256": spec.code_sha256,
            "triggered": False,
            "changed": False,
            "negative_control": negative_control,
            "attempted_mutation": False,
            "rolled_back": True,
        }
        result = record.model_copy(deep=True)
        result.extra["coding_operator"] = event
        try:
            source = Path(
                (record.repair and record.repair.repaired_mesh_path)
                or record.extra.get("effective_mesh_path")
                or record.mesh_path
            )
            suffix = source.suffix.lower()
            _require(spec.target_cluster.source_format in ("*", suffix[1:]), "format_mismatch")
            data = source.read_bytes()
            digest = _digest(data)
            event["source_sha256"] = digest
            supplied = record.extra.get("effective_sha256") or (
                record.sha256 if source == Path(record.mesh_path) else None
            )
            _require(not supplied or supplied.lower() == digest, "source_digest_mismatch")
            family = spec.target_cluster.defect_signature
            evidence = surviving_audit(record.to_dict())
            branch = evidence.get("source_sha256")
            _require(branch is None or branch == digest, "stale_provenance")
            indexed = family in INDEX_COUNTS
            if indexed:
                _require(suffix == ".glb", "unsupported_format")
                before = _IndexedScene(data)
                facts, params = before.facts.copy(), before.params
                for key in COUNTEREXAMPLES[family]:
                    facts[key] |= bool(evidence.get(key))
            else:
                before = _read_surface(data, suffix)
                facts, params = _measure(before, family, evidence)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.output_dir) as folder:
                temp = Path(folder)

                def replay(facts, params, mesh):
                    return _run(
                        spec,
                        facts,
                        params,
                        mesh,
                        temp / "candidate.json",
                        self.timeout_s,
                        self.memory_mb,
                    )

                original = before.mesh
                status, proposal = replay(facts, params, original)
                event["triggered"] = status == "triggered"
                event["attempted_mutation"] = proposal != original
                _require(status == "triggered", status)
                _require(event["attempted_mutation"], "no_change")
                _require(not negative_control, "negative_control_mutation")
                _require(
                    not (record.score and record.score.accepted)
                    and record.extra.get("decision") != "accepted",
                    "already_accepted",
                )
                _require(indexed or family == NORMALS or branch == digest, "missing_provenance")
                _require(mechanism_allowed(family, facts), "unverified_target")
                stage = temp / ("branch" + suffix)
                staged = before.encode(proposal)
                stage.write_bytes(staged)
                if indexed:
                    after = _IndexedScene(stage.read_bytes())
                    post, next_params = after.facts, after.params
                else:
                    after = _read_surface(stage.read_bytes(), suffix)
                    axis_target = None
                    if family == AXIS:
                        axis_target = (
                            np.asarray(before.mesh["v"]) @ np.asarray(params["rotation"]).T
                        )
                    post, next_params = _measure(after, family, evidence, axis_target)
                reloaded = after.mesh
                _, second = replay(post, next_params, reloaded)
                _require(second == reloaded, "not_idempotent")
                event["idempotent"] = True
                _require(not mechanism_allowed(family, post), "target_unresolved")
                event["metrics"] = (
                    before.verify(after, spec)
                    if indexed
                    else _verify(before, after, spec, facts, post, params, proposal["ids"])
                )
                if self.independent_check is not None:
                    _external_metrics(self.independent_check, source, stage)
                _require(stage.read_bytes() == staged, "stage_changed")
                _require(_digest(source.read_bytes()) == digest, "source_changed")
                new_digest = _digest(staged)
                dest = self.output_dir / (new_digest + suffix)
                # Link into a fresh branch atomically. Never replace an existing file.
                try:
                    os.link(stage, dest)
                except FileExistsError:
                    _require(
                        not dest.is_symlink() and dest.read_bytes() == staged, "branch_conflict"
                    )
                event.update(
                    rolled_back=False, changed=True, reason="verified", output_sha256=new_digest
                )
                result.extra.update(effective_mesh_path=str(dest), effective_sha256=new_digest)
                result.repair = RepairResult(
                    repaired_mesh_path=str(dest),
                    pre_audit=record.audit,
                    actions=[spec.operator_id],
                    tier_applied="l1_fixed",
                    salvage_success=True,
                )
                # A verified branch still needs independent publication scoring.
                result.audit = result.score = result.render = None
                result.alignment = result.annotation = None
                result.repr_paths = {}
                result.trimodal_scores = {}
                result.watertight_bake = {}
                result.part_segmentation = {}
                result.aesthetic_score = None
                result.extra.pop("decision", None)
        except subprocess.TimeoutExpired:
            event["reason"] = "timeout"
        except Exception as exc:  # noqa: BLE001 - reject even unexpected verifier failures
            event["reason"] = (
                str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            )
        return result


def evaluate_cohort(
    operator: SynthesizedOperator, split: ClusterSplit, records: Mapping[str, AssetRecord]
):
    """Replay only the locked test and independent negatives. Treat *any*
    attempted negative edit as harmful, even when the host rolls it back.
    No per-asset branch from this shadow trial persists.
    """
    _require(
        split.cluster.verified and split.cluster.key == operator.spec.target_cluster,
        "wrong_cluster",
    )
    events = {}
    with tempfile.TemporaryDirectory() as work:
        trial = SynthesizedOperator(
            operator.spec,
            work,
            timeout_s=operator.timeout_s,
            memory_mb=operator.memory_mb,
            independent_check=operator.independent_check,
        )
        for negative, cohort in ((False, split.locked_test), (True, split.negative_controls)):
            for sample in cohort:
                record = records[sample.asset_id]
                _require(record.asset_id == sample.asset_id, "identity_mismatch")
                if sample.source_sha256:
                    _require(record.sha256 == sample.source_sha256, "frozen_source_mismatch")
                out = trial.process(record, negative_control=negative)
                events[sample.asset_id] = out.extra["coding_operator"]
    pos = [e for e in events.values() if not e["negative_control"]]
    neg = [e for e in events.values() if e["negative_control"]]
    tp = sum(e["triggered"] for e in pos)
    fp = sum(e["triggered"] for e in neg)
    harmful = sum(e["attempted_mutation"] for e in neg)
    passed = sum(e["changed"] for e in pos)
    skipped = ("reject_predicate", "not_triggered")
    checked = sum(e["reason"] in skipped for e in neg)
    valid = all(e["changed"] or e["reason"] in skipped for e in pos)
    return {
        "events": events,
        "positives": len(pos),
        "controls": len(neg),
        "precision": Fraction(tp, tp + fp) if tp + fp else None,
        "recall": Fraction(tp, len(pos)),
        "verified_repairs": passed,
        "harmful_mutations": harmful,
        "gate_passed": valid and passed > 0 and passed == tp and checked == 300 and not harmful,
    }


def paired_acceptance(baseline: Mapping[str, bool], candidate: Mapping[str, bool]):
    """Compare one decision per independent lineage on identical locked IDs.

    The two discordant cell probabilities have marginal binomial intervals.
    Subtract simultaneous 97.5% Clopper-Pearson bounds for a conservative
    paired 95% interval, including trials with no discordances.
    """
    from scipy.stats import beta

    _require(bool(baseline) and baseline.keys() == candidate.keys(), "unmatched_lineage")
    _require(
        all(type(x) is bool for arm in (baseline, candidate) for x in arm.values()),
        "missing_decision",
    )
    n = len(baseline)
    wins = sum(candidate[k] and not old for k, old in baseline.items())
    losses = sum(old and not candidate[k] for k, old in baseline.items())

    def bounds(k):
        return (
            0.0 if not k else float(beta.ppf(0.0125, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(0.9875, k + 1, n - k)),
        )

    low, high = bounds(wins)
    left, right = bounds(losses)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "gain_pp": 100 * (wins - losses) / n,
        "ci95_pp": (100 * (low - right), 100 * (high - left)),
    }


def cost_ledger(fixed, per_asset, replay, net_unique: Mapping[int, tuple[int, int]]):
    """Exact costs. For each N give (operator, per-asset L2) net accepted
    unique counts after subtracting baseline-only wins. None means no benefit.
    """
    fixed, a, b = (Fraction(str(x)) for x in (fixed, per_asset, replay))
    _require(min(fixed, a, b) >= 0, "negative_cost")
    rows = {}
    equal = True
    for n in (50, 100, 500):
        op, l2 = net_unique[n]
        _require(all(type(i) is int and abs(i) <= n for i in (op, l2)), "invalid_net_count")
        equal &= op == l2 and op > 0
        total, baseline = fixed + b * n, a * n
        rows[n] = {
            "operator_total": total,
            "l2_total": baseline,
            "operator_per_input": total / n,
            "l2_per_input": a,
            "operator_net": op,
            "l2_net": l2,
            "operator_per_net": total / op if op > 0 else None,
            "l2_per_net": baseline / l2 if l2 > 0 else None,
        }
    crossing = fixed / (a - b) if a > b else None
    return {
        "input_break_even": crossing,
        "break_even": crossing if equal else None,
        "scenarios": rows,
    }
