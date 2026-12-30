"""Generate Blender assets for explicit category × complexity × material deficits."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from meshforge.contracts import (
    AnnotationRecord,
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
)
from meshforge.ops._isp_postprocess import ISPConfig, postprocess_file
from meshforge.ops.base import BaseOp, register_op
from meshforge.ops.l2_salvage import (
    _bundle,
    _contact_sheet,
    _render_options,
    _run_blender,
    _save_json,
    _visible_views,
    _workdir,
)

_COMPLEXITIES = {"easy": 0, "medium": 1, "hard": 2}
_ALIASES = {
    "pipe_flange": ("flange", "pipe coupling", "pipe fitting"),
    "valve": ("valve", "stopcock"),
    "stool": ("stool", "ottoman", "plant stand"),
    "robot_gripper": ("gripper", "robot hand", "end effector", "robot claw"),
    "traffic_cone": ("traffic cone", "road cone", "safety cone", "bollard"),
    "road_barrier": ("traffic barrier", "road barrier", "barricade", "guardrail"),
}
_MATERIAL_LABELS = {
    "metal": ("metal", "aluminum", "aluminium", "steel", "iron", "brass", "copper"),
    "wood": ("wood", "timber", "plywood", "bamboo", "oak", "pine"),
    "rubber": ("rubber", "elastomer"),
    "plastic": ("plastic", "polymer", "pvc", "abs", "polycarbonate", "nylon"),
    "ceramic": ("ceramic", "porcelain", "stone", "concrete"),
    "glass": ("glass",),
    "fabric": ("fabric", "textile", "cloth", "canvas", "leather"),
    "neutral": ("neutral", "unknown", "unspecified"),
}


@dataclass(frozen=True)
class Gap:
    category: str
    complexity: str
    material: str
    deficit: int
    generator: str | None = None

    def __post_init__(self) -> None:
        for key in ("category", "complexity", "material"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip() or len(value) > 160:
                raise ValueError(f"invalid gap {key}")
            object.__setattr__(self, key, " ".join(value.lower().split()))
        if self.complexity not in _COMPLEXITIES:
            raise ValueError(f"unsupported complexity {self.complexity!r}")
        if type(self.deficit) is not int or self.deficit < 0:
            raise ValueError("gap deficit must be a nonnegative integer")
        if self.generator is not None and self.generator not in _ALIASES:
            raise ValueError(f"unsupported generator {self.generator!r}")


def load_gaps(source: str | Path | Mapping) -> list[Gap]:
    """Read the distribution analyzer's gaps list and reject ambiguous duplicate cells."""
    data = source if isinstance(source, Mapping) else json.loads(
        Path(source).read_text(encoding="utf-8")
    )
    if not isinstance(data, Mapping) or not isinstance(data.get("gaps"), list):
        raise ValueError("gap report must contain a gaps list")  # noqa: TRY004
    gaps = []
    seen = set()
    for item in data["gaps"]:
        if not isinstance(item, dict) or "category" not in item or "deficit" not in item:
            raise ValueError("gap entries require category and deficit")
        gap = Gap(
            category=item["category"], complexity=item.get("complexity", "medium"),
            material=item.get("material", "neutral"), deficit=item["deficit"],
            generator=item.get("generator"),
        )
        cell = (gap.category, gap.complexity, gap.material)
        if cell in seen:
            raise ValueError(f"duplicate gap cell {cell}")
        seen.add(cell)
        if gap.deficit:
            gaps.append(gap)
    return sorted(gaps, key=lambda gap: (-gap.deficit, gap.category, gap.complexity, gap.material))


def sample_gaps(gaps: list[Gap], maximum: int) -> list[tuple[Gap, int]]:
    """Prioritize largest deficits and interleave cells on each pass."""
    if type(maximum) is not int or maximum < 0:
        raise ValueError("maximum must be a nonnegative integer")
    active = sorted(gaps, key=lambda gap: (-gap.deficit, gap.category, gap.complexity, gap.material))
    picks = []
    index = 0
    while active and len(picks) < maximum:
        active = [gap for gap in active if gap.deficit > index]
        for gap in active[:maximum - len(picks)]:
            picks.append((gap, index))
        index += 1
    return picks


def _matches(label: str, alias: str) -> bool:
    label = re.sub(r"[_/-]", " ", label)
    return bool(re.search(rf"(?<!\w){re.escape(alias)}(?:s|es)?(?!\w)", label))


def _generator(gap: Gap) -> str | None:
    return gap.generator or next(
        (key for key, aliases in _ALIASES.items()
         if any(_matches(gap.category, alias) for alias in aliases)), None,
    )


def validate_geometry_program(value: str | list) -> list[dict]:
    """Validate optional LLM-generated declarative solid modeling instructions."""
    if isinstance(value, str):
        if len(value.encode()) > 16_384:
            raise ValueError("geometry program is too large")
        value = json.loads(value)
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError("geometry program requires 1 to 32 modeling instructions")
    lengths = {"box": 3, "cylinder": 2, "frustum": 3}
    normalized = []
    for index, command in enumerate(value):
        if not isinstance(command, dict) or not {"kind", "at", "size"} <= command.keys() or (
            command.keys() - {"kind", "at", "size", "operation", "accent"}
        ):
            raise ValueError("unknown modeling instruction fields")
        kind = command["kind"]
        at, size = command["at"], command["size"]
        operation = command.get("operation", "union")
        accent = command.get("accent", False)
        if not isinstance(kind, str) or kind not in lengths or operation not in (
            "union", "difference"
        ) or (index == 0 and operation != "union") or type(accent) is not bool:
            raise ValueError("invalid geometry primitive")
        for name, coordinates, length, lower, upper in (
            ("at", at, 3, -4, 4), ("size", size, lengths[kind], 0.005, 4),
        ):
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) != length or any(
                type(number) not in (int, float) or not lower <= number <= upper
                for number in coordinates
            ):
                raise ValueError(f"invalid primitive {name}")
        normalized.append({
            "kind": kind, "at": list(at), "size": list(size),
            "operation": operation, "accent": accent,
        })
    return normalized


def geometry_gate(
    audit: AuditReport, *, min_faces: int = 20, max_faces: int = 80_000,
    min_dimension: float = 0.015, max_dimension: float = 8.0,
    ground_tolerance: float = 1e-4,
) -> list[str]:
    reasons = []
    if not audit.loadable or audit.vertex_count <= 0:
        reasons.append("empty_mesh")
    if audit.component_count != 1:
        reasons.append("disconnected_geometry")
    if not audit.is_watertight or audit.non_manifold_edge_ratio != 0:
        reasons.append("non_manifold_geometry")
    if not math.isfinite(audit.degenerate_face_ratio) or audit.degenerate_face_ratio > 0.001:
        reasons.append("degenerate_geometry")
    if not min_faces <= audit.face_count <= max_faces:
        reasons.append("face_count_out_of_range")
    if len(audit.bbox_extents) != 3 or any(
        not math.isfinite(value) or not min_dimension <= value <= max_dimension
        for value in audit.bbox_extents
    ):
        reasons.append("dimensions_out_of_range")
    if not math.isfinite(audit.ground_offset_z) or abs(audit.ground_offset_z) > ground_tolerance:
        reasons.append("off_ground")
    return reasons


def _identity(gap: Gap, index: int, seed: int) -> tuple[str, int]:
    data = (gap.category, gap.complexity, gap.material, gap.generator, index, seed)
    digest = hashlib.blake2b(repr(data).encode("utf-8"), digest_size=10).hexdigest()
    name = re.sub(r"[^a-z0-9]+", "-", gap.category).strip("-")[:50] or "asset"
    return f"synth-{name}-{digest}", int(digest[:8], 16)


def _blind_payload(paths: list[str]) -> tuple[bytes, ...]:
    frames = []
    for path in paths:
        with Image.open(path) as image, io.BytesIO() as buffer:
            image.convert("RGBA").save(buffer, format="PNG")
            frames.append(buffer.getvalue())
    return tuple(frames)


@register_op("gap_driven_synth")
class GapDrivenSynthOp(BaseOp):
    """Generate a batch once per report, or materialize one explicit synthesis job.

    Optional `code_generator(gap, seed)` returns a declarative solid modeling
    program, with deterministic built-ins available as fallback. The optional
    `blind_judge(png_bytes)` returns a number in [0, 1], with no source labels.
    `hdri_dir` and `cc0_pbr_dir` are user-supplied libraries of CC0 assets.
    """

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self.options = _render_options(config)
        self.output_dir = Path(config.get("output_dir", "outputs/gap_synth")).resolve()
        self.report = config.get("gap_report", config.get("gap_report_path", "gap_report.json"))
        self.limit = config.get("max_synth_assets", 300)
        self.seed = int(config.get("seed", 0))
        self.judge = config.get("blind_judge")
        self.judge_min = float(config.get("min_blind_score", 0.60))
        if not 0 <= self.judge_min <= 1:
            raise ValueError("min_blind_score must be in [0, 1]")
        self.code_generator = config.get("code_generator")
        self.gate = dict(config.get("geometry_gate", {}))
        isp = dict(config.get("isp", {}))
        isp.setdefault("enabled", config.get("enable_isp_postprocess", True))
        self.isp = ISPConfig(**isp)
        hdri_dir = config.get("hdri_dir")
        self.hdris = sorted(
            path.resolve() for path in Path(hdri_dir).glob("*")
            if path.is_file() and path.suffix.lower() in {".hdr", ".exr"}
        ) if hdri_dir else []
        self.pbr_dir = Path(config["cc0_pbr_dir"]).resolve() if config.get("cc0_pbr_dir") else None

    def _program(self, gap: Gap, seed: int, details: dict) -> tuple[str | None, list | None]:
        profile = _generator(gap)
        program = None
        if self.code_generator:
            try:
                program = validate_geometry_program(self.code_generator(gap, seed))
            except Exception as exc:  # noqa: BLE001
                details["code_generator_error"] = str(exc)
        if profile is None and program is None:
            raise ValueError(f"no generator for category {gap.category!r}")
        return profile, program

    def _pbr_textures(self, family: str) -> dict[str, str]:
        if self.pbr_dir is None:
            return {}
        root = self.pbr_dir / family
        textures = {}
        for channel in ("base_color", "roughness", "metallic", "normal"):
            for suffix in (".png", ".jpg", ".jpeg", ".exr"):
                path = root / f"{channel}{suffix}"
                if path.is_file():
                    textures[channel] = str(path.resolve())
                    break
        return textures

    def process(self, record: AssetRecord) -> AssetRecord:
        if not self.config.get("enabled", True) or not record.extra.get("gap_target"):
            return record
        gap = Gap(**record.extra["gap_target"])
        variant = int(record.extra.get("gap_variant", 0))
        _, seed = _identity(gap, variant, self.seed)
        workdir = _workdir(self.output_dir, record.asset_id)
        details = {"diagnostic_dir": str(workdir), "seed": seed, "isp_enabled": self.isp.enabled}
        result = report = render = None
        reasons = []
        blend_path = workdir / "asset.blend"
        try:
            profile, program = self._program(gap, seed, details)
            family = next(
                (key for key, aliases in _MATERIAL_LABELS.items()
                 if any(_matches(gap.material, alias) for alias in aliases)), None,
            )
            if family is None:
                raise ValueError(f"no material preset for {gap.material!r}")
            hdri = str(self.hdris[seed % len(self.hdris)]) if self.hdris else None
            request = {
                "mode": "synth", "seed": seed, "profile": profile, "program": program,
                "complexity": _COMPLEXITIES[gap.complexity], "material": family,
                "hdri": hdri, "textures": self._pbr_textures(family), "output": str(blend_path),
                "output_dir": str(workdir / "raw"), "render": {**self.options, "seed": seed},
                "production_passes": self.config.get("production_passes", False),
                "vary_proportions": self.config.get("vary_proportions", False),
            }
            details.update(generator="program" if program else profile, material_family=family)
            if hdri:
                details["hdri_license"] = "CC0-1.0"
            if request["textures"]:
                details["pbr_texture_license"] = "CC0-1.0"
            try:
                result = _run_blender(self.config, workdir, "generate", request, _SYNTH_RUNTIME)
                report = AuditReport(**result["audit"])
                reasons = geometry_gate(report, **self.gate)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                if program is None or profile is None:
                    raise
                reasons = [str(exc)]
            if reasons and program is not None and profile is not None:
                details["program_gate_failures"] = reasons
                details["generator"] = profile
                result = _run_blender(
                    self.config, workdir, "fallback", {**request, "program": None}, _SYNTH_RUNTIME
                )
                report = AuditReport(**result["audit"])
                reasons = geometry_gate(report, **self.gate)
            if not reasons and result:
                render, visual_reasons = self._finish_views(result, workdir, seed, details)
                reasons.extend(visual_reasons)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            details["error"] = str(exc)
            reasons.append("generation_failed")

        score = details.get("blind_score", 0.0)
        accepted = not reasons
        output = record.model_copy(update={
            "source": AssetSource.GAP_SYNTH, "mesh_path": str(blend_path) if accepted else "",
            "license": self.config.get("asset_license"),
            "audit": report, "render": render,
            "annotation": AnnotationRecord(category=gap.category, materials=[gap.material]),
            "score": QualityScore(
                geometry_score=float(report is not None and not geometry_gate(report, **self.gate)),
                aesthetic_render_score=score, overall_score=score, accepted=accepted,
                reject_reasons=reasons, difficulty_bucket=gap.complexity,
            ),
            "extra": {**record.extra, "gap_synth": details},
        })
        _save_json(workdir / "record.json", output.model_dump(mode="json"))
        return output

    def _finish_views(self, result, workdir, seed, details):
        raw = result["views"]
        if not _visible_views(raw):
            return None, ["invisible_render"]
        paths = raw
        rows = [("ISP off", raw)]
        if self.isp.enabled:
            directory = workdir / "isp"
            directory.mkdir()
            paths = []
            for index, source in enumerate(raw):
                destination = directory / Path(source).name
                postprocess_file(source, destination, self.isp, seed=seed + index)
                paths.append(str(destination))
            rows.append(("ISP on", paths))
        sheet = workdir / "isp_comparison.png"
        _contact_sheet(rows, sheet)
        contact = workdir / "contact_sheet.png"
        _contact_sheet([("Rendered views", paths)], contact)
        details.update(raw_rgb_paths=raw, comparison=str(sheet))
        reasons = []
        if self.judge:
            try:
                score = float(self.judge(_blind_payload(paths)))
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("blind judge score must be in [0, 1]")
                details["blind_score"] = score
                if score < self.judge_min:
                    reasons.append("blind_score_below_threshold")
            except Exception as exc:  # noqa: BLE001
                details["blind_judge_error"] = str(exc)
                reasons.append("blind_judge_failed")
        camera_path = Path(result["cameras_path"])
        camera_data = json.loads(camera_path.read_text(encoding="utf-8"))
        camera_path = workdir / "cameras.json"
        if isinstance(camera_data, dict):
            for camera, image in zip(camera_data["views"], paths, strict=True):
                camera["rgb"] = os.path.relpath(image, workdir)
        else:
            for camera, image in zip(camera_data, paths, strict=True):
                camera["image"] = image
        _save_json(camera_path, camera_data)
        bundle = _bundle(
            workdir, {**result, "views": paths, "cameras_path": str(camera_path)},
            self.options, contact, result["render_time"],
        )
        for field in ("depth_paths", "normal_paths", "mask_paths"):
            setattr(bundle, field, result.get(field, []))
        return bundle, reasons

    def generate(
        self, report: str | Path | Mapping | None = None, *, exclude_ids: set[str] | None = None,
    ) -> list[AssetRecord]:
        """Return accepted assets. Each rejection remains in its per-asset record.json."""
        if not self.config.get("enabled", True) or self.limit == 0:
            return []
        gaps = load_gaps(self.report if report is None else report)
        accepted = []
        for gap, index in sample_gaps(gaps, self.limit):
            asset_id, _ = _identity(gap, index, self.seed)
            if exclude_ids and asset_id in exclude_ids:
                continue
            output = self.process(AssetRecord(
                asset_id=asset_id, mesh_path="", source=AssetSource.GAP_SYNTH,
                extra={"gap_target": asdict(gap), "gap_variant": index},
            ))
            if output.score and output.score.accepted:
                accepted.append(output)
        return accepted

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        if any(record.extra.get("gap_target") and not record.mesh_path for record in records):
            return [self.process(record) if not record.mesh_path else record for record in records]
        return [*records, *self.generate(exclude_ids={record.asset_id for record in records})]


_SYNTH_RUNTIME = r'''
import random


def solid(kind, at, size, accent=False, operation="union"):
    return {"kind": kind, "at": at, "size": size, "accent": accent, "operation": operation}


def flange_program(level):
    pieces = [
        solid("cylinder", (0, 0, 0.12), (0.62, 0.24)),
        solid("cylinder", (0, 0, 0.28), (0.34, 0.38), True),
        solid("cylinder", (0, 0, 0.22), (0.18, 0.70), operation="difference"),
    ]
    bolts = (4, 6, 8)[level]
    for index in range(bolts):
        angle = 2 * math.pi * index / bolts
        x, y = 0.48 * math.cos(angle), 0.48 * math.sin(angle)
        pieces.append(solid("cylinder", (x, y, 0.12), (0.048, 0.44), operation="difference"))
    if level == 2:
        pieces.append(solid("cylinder", (0, 0, 0.45), (0.38, 0.10)))
        pieces.append(solid("cylinder", (0, 0, 0.45), (0.18, 0.20), operation="difference"))
    return pieces


def valve_program(level):
    pieces = [
        solid("cylinder", (0, 0, 0.10), (0.44, 0.20)),
        solid("frustum", (0, 0, 0.25), (0.39, 0.24, 0.27), True),
        solid("cylinder", (0, 0, 0.41), (0.13, 0.25)),
        solid("cylinder", (0, 0, 0.53), (0.29, 0.075), True),
    ]
    if level:
        for index in range(2 + level):
            angle = 2 * math.pi * index / (2 + level)
            x, y = 0.20 * math.cos(angle), 0.20 * math.sin(angle)
            pieces.append(solid("cylinder", (x, y, 0.54), (0.055, 0.14), operation="difference"))
    return pieces


def stool_program(level):
    pieces = [solid("box", (0, 0, 0.83), (1.25, 0.94, 0.17), True)]
    for x in (-0.46, 0.46):
        for y in (-0.32, 0.32):
            pieces.append(solid("cylinder", (x, y, 0.40), (0.067, 0.80)))
            if level == 2:
                pieces.append(solid("cylinder", (x, y, 0.04), (0.083, 0.08), True))
    if level:
        for y in (-0.32, 0.32):
            pieces.append(solid("box", (0, y, 0.26), (0.95, 0.068, 0.062)))
    return pieces


def gripper_program(level):
    pieces = [
        solid("box", (0, 0, 0.16), (0.90, 0.58, 0.28)),
        solid("cylinder", (0, 0, 0.072), (0.25, 0.14), True),
    ]
    for direction in (-1, 1):
        x = direction * 0.355
        pieces.extend([
            solid("box", (x, 0, 0.48), (0.175, 0.32, 0.45)),
            solid("box", (x - direction * 0.092, 0, 0.66), (0.25, 0.295, 0.12), True),
        ])
        for index in range(level):
            y = (index - (level - 1) / 2) * 0.12
            pieces.append(solid("cylinder", (x, y, 0.72), (0.036, 0.069), True))
    return pieces


def cone_program(level):
    pieces = [
        solid("box", (0, 0, 0.055), (0.94, 0.94, 0.11)),
        solid("frustum", (0, 0, 0.57), (0.39, 0.065, 1.0)),
        solid("frustum", (0, 0, 0.64), (0.24, 0.184, 0.15), True),
    ]
    if level:
        pieces.append(solid("frustum", (0, 0, 0.85), (0.16, 0.121, 0.105), True))
    if level == 2:
        pieces.append(solid("cylinder", (0, 0, 1.05), (0.038, 0.12), operation="difference"))
    return pieces


def barrier_program(level):
    pieces = [
        solid("box", (0, 0, 0.08), (1.54, 0.50, 0.16)),
        solid("box", (0, 0, 0.63), (1.48, 0.13, 0.23), True),
    ]
    for x in (-0.59, 0.59):
        pieces.insert(1, solid("box", (x, 0, 0.33), (0.16, 0.19, 0.55)))
    if level:
        pieces.append(solid("box", (0, 0, 0.41), (1.22, 0.10, 0.08)))
    if level == 2:
        for x in (-0.46, 0, 0.46):
            pieces.append(solid("box", (x, -0.07, 0.63), (0.16, 0.06, 0.13)))
    return pieces


def build_mesh(program, finish, level, scale):
    base = None
    for index, command in enumerate(program):
        at = [coordinate * scale for coordinate in command["at"]]
        size = [dimension * scale for dimension in command["size"]]
        kind = command["kind"]
        if kind == "box":
            bpy.ops.mesh.primitive_cube_add(size=1, location=at)
            part = bpy.context.object
            part.scale = size
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        else:
            radius, depth = size[0], size[-1]
            top = size[1] if kind == "frustum" else radius
            bpy.ops.mesh.primitive_cone_add(
                vertices=(24, 36, 56)[level], radius1=radius, radius2=top, depth=depth,
                location=at, end_fill_type="NGON",
            )
            part = bpy.context.object
            for polygon in part.data.polygons:
                polygon.use_smooth = len(polygon.vertices) == 4
        part.data.materials.append(finish[command["accent"]])
        if index == 0:
            base = part
            continue
        modifier = base.modifiers.new("Combine solids", "BOOLEAN")
        modifier.operation = command["operation"].upper()
        modifier.solver = "EXACT"
        modifier.material_mode = "TRANSFER"
        modifier.object = part
        bpy.context.view_layer.objects.active = base
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        bpy.data.objects.remove(part, do_unlink=True)
    if not base.data.polygons:
        raise ValueError("the modeling program produced no faces")

    bpy.context.view_layer.objects.active = base
    bpy.ops.object.select_all(action="DESELECT")
    base.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh = bmesh.new()
    try:
        mesh.from_mesh(base.data)
        bmesh.ops.remove_doubles(mesh, verts=list(mesh.verts), dist=1e-6)
        bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
        mesh.to_mesh(base.data)
    finally:
        mesh.free()
    base.data.update()
    base.name = "Synthesized asset"
    ground([base])
    bpy.context.view_layer.update()
    return base


def material_finish(family, textures, rng):
    palette = {
        "metal": ((0.27, 0.34, 0.41), (0.62, 0.66, 0.70), 0.77, 0.36),
        "wood": ((0.22, 0.102, 0.045), (0.48, 0.24, 0.103), 0.0, 0.53),
        "rubber": ((0.04, 0.047, 0.050), (0.17, 0.20, 0.21), 0.0, 0.78),
        "plastic": ((0.72, 0.15, 0.035), (0.8, 0.76, 0.59), 0.0, 0.39),
        "ceramic": ((0.27, 0.44, 0.45), (0.75, 0.73, 0.61), 0.0, 0.41),
        "glass": ((0.31, 0.57, 0.63), (0.65, 0.78, 0.83), 0.0, 0.21),
        "fabric": ((0.23, 0.25, 0.43), (0.37, 0.43, 0.59), 0.0, 0.85),
        "neutral": ((0.26, 0.34, 0.40), (0.46, 0.59, 0.66), 0.13, 0.46),
    }
    primary, accent, metallic, roughness = palette[family]
    finish = []
    for index, color in enumerate((primary, accent)):
        color = tuple(min(0.95, channel * rng.uniform(0.88, 1.12)) for channel in color)
        mat = pbr_material(f"{family.title()} {('body', 'detail')[index]}", color, metallic, roughness)
        tree = mat.node_tree
        nodes, links = tree.nodes, tree.links
        shader = nodes.get("Principled BSDF")
        if family == "glass":
            shader.inputs["Transmission Weight"].default_value = 0.85
        elif family == "fabric":
            shader.inputs["Sheen Weight"].default_value = 0.25
        coords = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        mapping = nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY"
        mapping.inputs[1].default_value = (1.0, 10.0, 6.0) if family == "wood" else (1.0, 1.0, 1.0)
        links.new(coords.outputs["Generated"], mapping.inputs[0])
        links.new(mapping.outputs[0], noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = 21 if family == "wood" else 55
        ramp = nodes.new("ShaderNodeValToRGB")
        variation = 0.31 if family == "wood" else 0.11
        ramp.color_ramp.elements[0].color = (*(v * (1 - variation) for v in color), 1)
        ramp.color_ramp.elements[1].color = (*(v * (1 + variation) for v in color), 1)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
        contrast = nodes.new("ShaderNodeMapRange")
        contrast.inputs["To Min"].default_value = roughness - 0.09
        contrast.inputs["To Max"].default_value = min(1, roughness + 0.12)
        links.new(noise.outputs["Fac"], contrast.inputs["Value"])
        links.new(contrast.outputs["Result"], shader.inputs["Roughness"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.18 if family == "wood" else 0.10
        bump.inputs["Distance"].default_value = 0.013
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        if index == 0:
            sockets = {"base_color": "Base Color", "roughness": "Roughness", "metallic": "Metallic"}
            for channel, file in textures.items():
                texture = nodes.new("ShaderNodeTexImage")
                texture.image = bpy.data.images.load(file, check_existing=False)
                if channel != "base_color":
                    texture.image.colorspace_settings.name = "Non-Color"
                links.new(coords.outputs["UV"], texture.inputs["Vector"])
                if channel == "normal":
                    normal = nodes.new("ShaderNodeNormalMap")
                    links.new(texture.outputs["Color"], normal.inputs["Color"])
                    links.new(normal.outputs["Normal"], shader.inputs["Normal"])
                else:
                    links.new(texture.outputs["Color"], shader.inputs[sockets[channel]])
        finish.append(mat)
    return finish


def synthesize(request):
    fresh_scene()
    rng = random.Random(request["seed"])
    profiles = {
        "pipe_flange": flange_program, "valve": valve_program, "stool": stool_program,
        "robot_gripper": gripper_program, "traffic_cone": cone_program, "road_barrier": barrier_program,
    }
    level = request["complexity"]
    program = request["program"] or profiles[request["profile"]](level)
    finish = material_finish(request["material"], request["textures"], rng)
    obj = build_mesh(program, finish, level, rng.uniform(0.78, 1.26))
    if request.get("vary_proportions"):
        obj.scale = [rng.uniform(0.76, 1.24) for _ in range(3)]
        bpy.context.view_layer.update()
        ground([obj])
    if request["hdri"]:
        scene = bpy.context.scene
        scene.world = bpy.data.worlds.new("CC0 studio environment")
        scene.world.use_nodes = True
        tree = scene.world.node_tree
        environment = tree.nodes.new("ShaderNodeTexEnvironment")
        environment.image = bpy.data.images.load(request["hdri"], check_existing=True)
        background = tree.nodes.get("Background")
        background.inputs["Strength"].default_value = 0.42
        tree.links.new(environment.outputs["Color"], background.inputs["Color"])
    geometry = audit([obj])
    save_blend(request["output"])
    if request.get("production_passes"):
        result = _render(Path(request["output_dir"]), {
            **request["render"], "hdri_path": request["hdri"], "hdri_strength": 0.42,
        })
        return {
            **result, "audit": geometry, "views": result["rgb_paths"],
            "cameras_path": result["cameras_json_path"], "render_time": result["render_time_sec"],
        }
    return {"audit": geometry, **render_scene([obj], request["output_dir"], request["render"])}
'''
