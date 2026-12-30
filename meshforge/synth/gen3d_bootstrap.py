"""Generate raw GLBs with SDXL-Turbo and Hunyuan3D-2mini, then evaluate both stages.

Run generation in an isolated torch/diffusers/hy3dgen environment. Without an
alpha channel, pass a U²-Netp ONNX path for foreground extraction. The purification
stage can run in another process using only the saved reference and raw GLB.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from meshforge.contracts import AssetRecord, AssetSource, QualityScore, RepairResult
from meshforge.ops.render_pool import run_blender_job
from meshforge.synth.agent_pcg import inspect_asset


@dataclass
class Hunyuan3DGenerator:
    model: str = "tencent/Hunyuan3D-2mini"
    studio: str = "stabilityai/sdxl-turbo"
    mask_model: str | None = None
    device: str = "cuda"
    steps: int = 30
    resolution: int = 256

    def _reference(self, prompt: str, reference: Path | None, seed: int) -> Image.Image:
        if reference:
            with Image.open(reference) as source:
                image = source.convert("RGBA")
        else:
            import torch
            from diffusers import StableDiffusionXLPipeline

            if not hasattr(self, "t2i"):
                self.t2i = StableDiffusionXLPipeline.from_pretrained(
                    self.studio, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
                ).to(self.device)
            image = (
                self.t2i(
                    "Studio product photograph of a single "
                    + prompt
                    + ", three-quarter view, full object centered, white background, generous margins, "
                    "soft studio lighting, sharp focus",
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    generator=torch.Generator(device=self.device).manual_seed(seed),
                )
                .images[0]
                .convert("RGBA")
            )
        if image.getchannel("A").getextrema()[0] < 255:
            return image
        if not self.mask_model:
            raise ValueError("Provide an RGBA reference with transparency or a U2Netp ONNX file")
        if not hasattr(self, "masker"):
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.masker = ort.InferenceSession(
                self.mask_model, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        rgb = np.asarray(image.convert("RGB").resize((320, 320)), dtype=np.float32) / 255
        x = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("float32")
        mask = self.masker.run(
            None, {self.masker.get_inputs()[0].name: x.transpose(2, 0, 1)[None]}
        )[0][0, 0]
        mask = (mask - mask.min()) / max(float(np.ptp(mask)), 1e-8)
        alpha = Image.fromarray(np.where(mask > 0.25, mask * 255, 0).astype("uint8"))
        image.putalpha(alpha.resize(image.size))
        return image

    def generate(
        self, prompt: str, output: Path, *, reference: Path | None = None, seed: int = 0
    ) -> AssetRecord:
        import torch
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        start = perf_counter()
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        image = self._reference(prompt, reference, seed)
        if not image.getchannel("A").getbbox():
            raise ValueError("Empty foreground")
        ref = output / "reference.png"
        image.save(ref)
        split = perf_counter()
        if not hasattr(self, "shape"):
            self.shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                self.model,
                subfolder="hunyuan3d-dit-v2-mini",
                device=self.device,
                variant="fp16",
                use_safetensors=True,
            )
        mesh = self.shape(
            image=image,
            num_inference_steps=self.steps,
            octree_resolution=self.resolution,
            num_chunks=20000,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )[0]
        if mesh is None or mesh.is_empty or not np.isfinite(mesh.vertices).all():
            raise ValueError("Generator returned no finite surface")
        path = output / "raw.glb"
        mesh.export(str(path))
        end = perf_counter()
        return AssetRecord(
            asset_id=output.name,
            mesh_path=str(path),
            source=AssetSource.GAP_SYNTH,
            extra={
                "prompt": prompt,
                "seed": seed,
                "reference": str(ref),
                "shape_model": self.model,
                "studio_model": None if reference else self.studio,
                "steps": self.steps,
                "octree_resolution": self.resolution,
                "reference_seconds": split - start,
                "shape_seconds": end - split,
            },
        )


def project_pbr(
    raw: Path, reference: Path, output: Path, *, face_budget: int = 35000, yaw_degrees: float = 0
) -> Path:
    """Prepare Y-up glTF for Blender's Z-up conversion and -Y front.

    The image-conditioned model is front-aligned. Apply a supplied yaw correction
    before orthographic XY projection. This simple texture transfer repeats on
    the rear surface and is not an estimate of unseen texture.
    """
    import trimesh
    from scipy.ndimage import distance_transform_edt

    mesh = trimesh.load(str(raw), force="mesh", process=True)
    mesh.process(validate=True)
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("No usable surface")
    if len(mesh.faces) > face_budget:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=face_budget,
            preservetopology=True,
            preservenormal=True,
            preserveboundary=True,
        )
        result = ms.current_mesh()
        mesh = trimesh.Trimesh(result.vertex_matrix(), result.face_matrix(), validate=True)
    mesh.fix_normals(multibody=True)
    rotation = trimesh.transformations.rotation_matrix(np.radians(yaw_degrees), [0, 1, 0])
    mesh.apply_transform(rotation)
    with Image.open(reference) as image:
        image = image.convert("RGBA")
        bounds = image.getchannel("A").point(lambda x: 255 if x > 127 else 0).getbbox()
        if not bounds:
            raise ValueError("Empty reference alpha mask")
        pixels = np.array(image.crop(bounds))
    # Extend foreground at the silhouette instead of stretching the background onto edges.
    nearest = distance_transform_edt(
        pixels[..., 3] < 128, return_distances=False, return_indices=True
    )
    color = Image.fromarray(pixels[nearest[0], nearest[1], :3])
    uv = (mesh.vertices[:, :2] - mesh.bounds[0, :2]) / np.maximum(mesh.extents[:2], 1e-8)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=color, metallicFactor=0.05, roughnessFactor=0.55
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    mesh.export(str(output))
    return output


def rejection_reasons(record: AssetRecord, alignment: float, minimum: float) -> list[str]:
    audit = record.audit
    reasons = []
    if (
        not audit
        or not audit.loadable
        or not audit.face_count
        or audit.recommended_tier != "pass_clean"
    ):
        reasons.append("geometry_audit")
    if (
        not audit
        or not audit.is_watertight
        or audit.degenerate_face_ratio
        or audit.flipped_normal_ratio
        or audit.self_intersection_ratio
    ):
        reasons.append("invalid_surface")
    if not audit or audit.component_count != 1:
        reasons.append("disconnected_surface")
    if not audit or not audit.has_textures or not audit.has_uv:
        reasons.append("missing_appearance")
    if not np.isfinite(alignment) or alignment < minimum:
        reasons.append("visual_alignment")
    return reasons


@dataclass
class BootstrapFunnel:
    """Audit and gate both raw and cleaned models. Pass a unit-normalized SigLIP encoder."""

    encoder: Callable[[Sequence[str]], np.ndarray]
    min_alignment: float = 0.55
    prompt_fidelity: Callable[[str, list[str]], float] | None = None
    min_prompt_fidelity: float = 0.01

    def __post_init__(self):
        if not -1 <= self.min_alignment <= 1 or not 0 <= self.min_prompt_fidelity <= 1:
            raise ValueError("Invalid image or text alignment threshold")

    def purify(
        self,
        raw: AssetRecord,
        output: Path,
        *,
        render_config: dict | None = None,
        yaw_degrees: float = 0,
    ) -> AssetRecord:
        start = perf_counter()
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        config = {
            **(render_config or {}),
            "output_dir": str(output),
            "canonicalize_unit_sphere": True,
        }
        ref = Path(raw.extra["reference"])
        before = inspect_asset(
            Path(raw.mesh_path), output / "before", config, asset_id=raw.asset_id
        )
        prepared = project_pbr(
            Path(raw.mesh_path), ref, output / "projected.glb", yaw_degrees=yaw_degrees
        )
        staged = raw.model_copy(update={"mesh_path": str(prepared)})
        repair = RepairResult.model_validate(
            run_blender_job(staged, config, mode="repair")["repair"]
        )
        if not repair.repaired_mesh_path or not repair.textures_preserved:
            raise ValueError(
                "L1 failed to preserve the projected texture: " + repair.model_dump_json()
            )
        after = inspect_asset(
            Path(repair.repaired_mesh_path), output / "after", config, asset_id=raw.asset_id
        )
        features = self.encoder([str(ref), *before.render.rgb_paths, *after.render.rgb_paths])
        if features.ndim != 2 or len(features) != 13 or not np.isfinite(features).all():
            raise ValueError("Expected 13 finite SigLIP embeddings")
        if not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-4):
            raise ValueError("Expected unit-normalized SigLIP embeddings")
        scores = features[1:] @ features[0]
        stages = {}
        for label, record, views in (("before", before, scores[:6]), ("after", after, scores[6:])):
            mean = float(np.mean(views))
            reasons = rejection_reasons(record, mean, self.min_alignment)
            fidelity = None
            if self.prompt_fidelity is not None:
                fidelity = self.prompt_fidelity(raw.extra["prompt"], record.render.rgb_paths)
                if not np.isfinite(fidelity) or fidelity < self.min_prompt_fidelity:
                    reasons.append("prompt_mismatch")
            stages[label] = {
                "alignment": mean,
                "prompt_alignment": fidelity,
                "view_alignment": views.tolist(),
                "accepted": not reasons,
                "reasons": reasons,
                "audit": record.audit.model_dump(mode="json"),
                "render": record.render.model_dump(mode="json"),
            }
        final = stages["after"]
        score = QualityScore(
            accepted=final["accepted"],
            reject_reasons=final["reasons"],
            alignment_score=final["alignment"],
        )
        return raw.model_copy(
            update={
                "mesh_path": after.mesh_path,
                "audit": after.audit,
                "repair": repair,
                "render": after.render,
                "score": score,
                "extra": {
                    **raw.extra,
                    "raw_mesh": raw.mesh_path,
                    "stages": stages,
                    "min_alignment": self.min_alignment,
                    "min_prompt_fidelity": self.min_prompt_fidelity
                    if self.prompt_fidelity
                    else None,
                    "yaw_degrees": yaw_degrees,
                    "purification_seconds": perf_counter() - start,
                },
            }
        )

    def bootstrap(
        self,
        generator: Hunyuan3DGenerator,
        prompt: str,
        output: Path,
        *,
        reference: Path | None = None,
        seed: int = 0,
        render_config: dict | None = None,
    ) -> AssetRecord:
        raw = generator.generate(prompt, output, reference=reference, seed=seed)
        return self.purify(raw, output, render_config=render_config)


def training_assets(records: list[AssetRecord]) -> list[AssetRecord]:
    """Recheck eligibility against the current audit, including cached records."""
    eligible = []
    for record in records:
        if (
            record.source not in {AssetSource.GAP_SYNTH, AssetSource.GEN3D_BOOTSTRAP}
            or not record.score or not record.score.accepted
        ):
            continue
        stages = record.extra.get("stages", {})
        after = stages.get("after", {})
        if not stages.get("before") or after.get("accepted") is not True or after.get("reasons"):
            continue
        alignment = after.get("alignment")
        minimum = record.extra.get("min_alignment")
        if alignment is None or minimum is None or rejection_reasons(record, alignment, minimum):
            continue
        prompt_minimum = record.extra.get("min_prompt_fidelity")
        prompt_score = after.get("prompt_alignment")
        if prompt_minimum is not None and (
            prompt_score is None or not np.isfinite(prompt_score) or prompt_score < prompt_minimum
        ):
            continue
        eligible.append(record)
    return eligible
