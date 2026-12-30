"""Paired Cycles ablations and exact empirical feature distances.

DINOv2-FID uses unnormalized pooled features. CMMD here uses unit SigLIP
embeddings, the off-diagonal (unbiased) MMD² estimator and the CMMD paper's
sigma=10, scale=1000. Small-sample negative estimates are intentionally retained.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist


def _features(x, y) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.shape[1]
        or a.shape[1] != b.shape[1]
        or min(len(a), len(b)) < 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Need two finite, equally wide feature matrices with at least two rows")
    return a, b


def dinov2_fid(synthetic, real) -> float:
    """Fréchet distance with sample covariances (ddof=1), including singular cases."""
    x, y = _features(synthetic, real)
    dx = x.mean(0) - y.mean(0)
    x = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    y = (y - y.mean(0)) / np.sqrt(len(y) - 1)
    # The nonzero singular values of X Y^T are the square roots of the
    # nonzero eigenvalues of (X^T X)(Y^T Y). Thin QR caps dimensions at d.
    if len(x) > x.shape[1]:
        x = np.linalg.qr(x, mode="r")
    if len(y) > y.shape[1]:
        y = np.linalg.qr(y, mode="r")
    cross = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    return max(0.0, float(dx @ dx + (x * x).sum() + (y * y).sum() - 2 * cross))


def cmmd(synthetic, real, *, sigma: float = 10.0, scale: float = 1000.0) -> float:
    """RBF U-statistic on supplied embeddings. No paired-sample assumption."""
    x, y = _features(synthetic, real)
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("sigma and scale must be positive and finite")

    def mean(a, b, *, within=False):
        total = 0.0
        for i in range(0, len(a), 512):
            total += np.exp(cdist(a[i : i + 512], b, "sqeuclidean") / (-2 * sigma**2)).sum()
        if within:
            return (total - len(a)) / (len(a) * (len(a) - 1))
        return total / (len(a) * len(b))

    return float(scale * (mean(x, x, within=True) + mean(y, y, within=True) - 2 * mean(x, y)))


def rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        out = Image.new("RGB", rgba.size, (235, 235, 235))
        out.paste(rgba, mask=rgba.getchannel("A"))
        return out


class VisionEncoder:
    """Use the same frozen encoder and alpha background for both populations."""

    def __init__(
        self, model: str, *, siglip: bool = False, device: str = "cuda", batch_size: int = 12
    ):
        from transformers import AutoImageProcessor, Dinov2Model, SiglipVisionModel

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        cls = SiglipVisionModel if siglip else Dinov2Model
        self.model = cls.from_pretrained(model, use_safetensors=True).to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.device, self.batch_size, self.siglip = device, batch_size, siglip

    def __call__(self, paths: Sequence[str | Path]) -> np.ndarray:
        import torch

        chunks = []
        with torch.inference_mode():
            for i in range(0, len(paths), self.batch_size):
                images = [rgb(p) for p in paths[i : i + self.batch_size]]
                batch = self.processor(images=images, return_tensors="pt").to(self.device)
                pooled = self.model(**batch).pooler_output.float()
                if self.siglip:
                    pooled = torch.nn.functional.normalize(pooled, dim=-1)
                chunks.append(pooled.cpu().numpy())
        return np.concatenate(chunks)


def evaluate_tiers(
    tiers: Sequence[Sequence[Path]], real: Sequence[Path], *, dino: Callable, siglip: Callable
) -> dict:
    """Measure a fixed three-tier cohort. Never reorder tiers by observed scores."""
    if len(tiers) != 3 or len({len(t) for t in tiers}) != 1 or min(len(tiers[0]), len(real)) < 2:
        raise ValueError("Three matched tiers and at least two examples per population required")
    references = {Path(p).resolve() for p in real}
    if any(Path(p).resolve() in references for tier in tiers for p in tier):
        raise ValueError("The real reference set must be held out")
    ref_d, ref_s = dino(real), siglip(real)
    scores = [
        {"tier": i, "dinov2_fid": dinov2_fid(dino(t), ref_d), "cmmd": cmmd(siglip(t), ref_s)}
        for i, t in enumerate(tiers)
    ]
    return {
        "synthetic_count": len(tiers[0]),
        "real_count": len(real),
        "tiers": scores,
        "strictly_decreasing": {
            k: scores[2][k] < scores[1][k] < scores[0][k] for k in ("dinov2_fid", "cmmd")
        },
    }


# Reuse MeshForge's exact GPU selection, camera convention and lighting. All three
# images come from one import with a fixed camera, film response, and sampling seed.
_TIERS = """
import json,sys
from pathlib import Path
import bpy
job=json.loads(Path(sys.argv[-1]).read_text())
sys.path.insert(0,job["ops"])
import _blender_fused_worker as worker
output=Path(job["output"])
worker._load(Path(job["mesh"]))
scene=bpy.context.scene
scene.frame_set(1)
scene.render.resolution_percentage=100
scene.render.resolution_x=scene.render.resolution_y=job["size"]
scene.render.film_transparent=True
scene.render.image_settings.file_format="PNG"
scene.render.image_settings.color_mode="RGBA"
scene.view_settings.view_transform="AgX"
worker._gpu(scene,job["backend"])
scene.cycles.samples=job["samples"]
scene.cycles.seed=job["seed"]
scene.cycles.use_denoising=True
geometry=worker._geometry()
low,high,center,radius=worker._bounds(geometry)
for light in scene.objects:
    if light.type=="LIGHT":
        light.hide_render=True
camera=worker._object(bpy.data.cameras.new("Camera"),center,center)
scene.camera=camera
worker._camera_view(camera,center,radius,job["view"],6,job["size"],job["size"])
worker._lighting(scene,center,radius,dict(hdri_path=job["hdri"]))

def render(name):
    scene.render.filepath=str(output/name)
    bpy.ops.render.render(write_still=True)

# Neutral unlit clay baseline. The second tier restores the asset's authored PBR.
flat=bpy.data.materials.new("Unlit")
flat.use_nodes=True
nodes=flat.node_tree.nodes
shader=nodes.new("ShaderNodeEmission")
shader.inputs[0].default_value=(0.55,0.55,0.55,1.)
flat.node_tree.links.new(shader.outputs[0],nodes.get("Material Output").inputs["Surface"])
bpy.context.view_layer.material_override=flat
render("tier0.png")
bpy.context.view_layer.material_override=None
render("tier1.png")
bpy.ops.mesh.primitive_plane_add(size=12*radius,location=(center[0],center[1],low[2]-radius*0.0001))
bpy.context.object.is_shadow_catcher=True
render("shadow.png")
"""


def camera_isp(image: Image.Image, seed: int, *, subject: Image.Image | None = None) -> Image.Image:
    """Lens distortion, chromatic aberration and seeded ISP before alpha compositing.

    When the matching subject pass is present, soften the shadow catcher's long
    cast shadows for a studio fill light while preserving the contact region.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates

    from meshforge.ops._isp_postprocess import ISPConfig, apply_isp

    data = np.asarray(image.convert("RGBA"))
    h, w = data.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    y -= (h - 1) / 2
    x -= (w - 1) / 2
    radius = (x / w) ** 2 + (y / h) ** 2
    alpha = data[..., 3].astype(float)
    if subject is not None:
        matte = np.asarray(subject.convert("RGBA"))[..., 3].astype(float)
        distance = distance_transform_edt(matte < 128)
        fill = 0.28 * np.exp(-distance / (0.05 * min(h, w)))
        alpha = matte + np.maximum(0, alpha - matte) * fill
    channels = []
    for i, coefficient in enumerate((0.046, 0.04, 0.034, 0.04)):
        factor = 1 + coefficient * radius
        coords = (y * factor + (h - 1) / 2, x * factor + (w - 1) / 2)
        channel = data[..., i] if i < 3 else alpha.astype(np.uint8)
        channels.append(map_coordinates(channel, coords, order=1, mode="reflect"))
    frame = np.stack(channels, axis=-1)
    return Image.fromarray(apply_isp(frame, ISPConfig(), seed=seed))


def render_tiers(
    assets: Sequence[Path],
    hdris: Sequence[Path],
    output: Path,
    *,
    blender: str = "blender",
    backend: str = "OPTIX",
    size: int = 384,
    samples: int = 16,
    seed: int = 0,
    view: int = 0,
    timeout: float = 180,
) -> list[list[Path]]:
    """Assign HDRIs round-robin over assets, pairing Tier 1/2 on the same environment."""
    import json
    import subprocess

    from meshforge.ops import render_pool

    hdris = [Path(p).resolve() for p in hdris]
    if len(set(hdris)) < 2 or not all(p.is_file() for p in hdris):
        raise ValueError("Supply at least two distinct HDRI files")
    if not assets or size < 1 or samples < 1 or view not in range(6):
        raise ValueError("Need assets, positive resolution and samples, and a view from 0 to 5")
    tiers = [[], [], []]
    for index, asset in enumerate(assets):
        folder = Path(output).resolve() / f"{index:05d}"
        folder.mkdir(parents=True, exist_ok=True)
        job = {
            "ops": str(Path(render_pool.__file__).parent),
            "output": str(folder),
            "hdri": str(hdris[index % len(hdris)]),
            "mesh": str(Path(asset).resolve()),
            "backend": backend,
            "size": size,
            "samples": samples,
            "view": view,
            # Cycles uses a signed int even when a digest supplies a uint32.
            "seed": (seed + index) & 0x7FFFFFFF,
        }
        config = folder / "settings.json"
        config.write_text(json.dumps(job))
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
            _TIERS,
            "--",
            str(config),
        ]
        result = subprocess.run(
            args, check=False, timeout=timeout, capture_output=True, text=True, errors="replace"
        )
        if result.returncode:
            raise RuntimeError(result.stderr + result.stdout[-3000:])
        with (
            Image.open(folder / "shadow.png") as shadow,
            Image.open(folder / "tier1.png") as subject,
        ):
            camera_isp(shadow, job["seed"], subject=subject).save(folder / "tier2.png")
        for level, tier in enumerate(tiers):
            tier.append(folder / f"tier{level}.png")
    return tiers
