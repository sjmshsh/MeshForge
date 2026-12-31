"""Matched Objaverse LoRA experiments and scan-level GSO evaluation.

Split building and CPU surface metrics need only core MeshForge dependencies.
For 512 generation install Microsoft's TRELLIS.2 with its CUDA extensions.
Use local pipeline.json and ckpts/ including the two ss_{enc,dec}_conv3d_16l8_fp16
checkpoints from TRELLIS-image-large. No texture or background model is loaded.
Use a fresh run directory for each split. Run as a module with --help.

Start with split --production W5 --scans inventory.jsonl --exclude exposures.jsonl.
The independent scan inventory contains asset_id, dataset_source ("gso"), sha256,
mesh_path (textured OBJ) and optional gtin. Exposures are prior asset records,
including calibration candidates from both datasets. W5 validation supplies
development cameras. Rendering requires embreex, self-intersection QA PyMeshLab.

Use the same --run for voxelize, encode --weights DIR, diagnose, condition
--dino DIR and align --weights DIR. Then train each arm with --weights DIR.
Run generate --weights DIR, score, and optionally auxiliary, separately per
arm including Base, then aggregate. Apply --limit 16 to both generate and score
for the pilot. To replicate the full design set --steps 1000 on train and
--seeds 17 42 73 on train, generate, score, auxiliary and aggregate.
For parallel generation, give each process a distinct zero-based --shard
and the same --shards. Run merge --shards N before score and auxiliary.
Use score --regions, then seal --items FILE to export an offline study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


def _jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(s) for s in stream if s.strip()]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _key(seed, uid):
    return hashlib.sha256(f"{seed}/{uid}".encode()).hexdigest()


def _category(label):
    """Quotas use prespecified coarse bins on source hints only."""
    words = set(re.split("[^a-z]+", (label or "").lower()))
    for category, vocabulary in (
        (
            "food",
            "food drink bread meat fruit apple pizza cake cookie milk beer wine peach pear fish avocado prune mushroom bagel coffee egg cider mint candy lemon pumpkin juice pepper crape liquor cornmeal sushi salmon strawberry vegetable chocolate banana salad carrot berry icecream corn seafood quiche vodka",
        ),
        (
            "wearable",
            "shoe hat cap turban fedora wig scarf bag jacket shirt socks sock coat blazer robe dress tux sweater trousers skirt jean glove footwear slipper sneaker boot choker vest legging corset underdrawers jersey backpack beanie umbrella ring raincoat armband sunglasses necklace wristwatch fashion clothing handbag leather coverall",
        ),
        (
            "transport",
            "bus car vehicle truck automobile wheel plane train wagon ship boat aircraft motorcycle taxi airplane scooter bicycle helicopter race jeep buggy jet trailer steering van",
        ),
        (
            "animal",
            "animals animal cat dog horse hog sheep turtle frog bird shark squirrel ladybug rabbit cow lion wolf lizard penguin cub alligator pet elephant duck bear monkey insect",
        ),
        (
            "home",
            "chair armchair highchair bed pillow stool footstool cabinet table sofa desk clock lamp couch dresser furniture kitchen sink shelf mattress door carpet rug mirror vase tablecloth bench doormat faucet bookcase barrel",
        ),
        (
            "housewares",
            "cup mug bottle bowl dish pan box container kettle teakettle pot mill glass can jug jar basket spoon knife strainer bucket plate grater wineglass pitcher teacup cooking tool holder colander tray",
        ),
        (
            "equipment",
            "electronic electronics computer radio speaker mouse keyboard phone laptop monitor tv camera charger machine remote equipment appliance printer fan switch heater engine drill cable headlight fireplug subwoofer",
        ),
        (
            "sport",
            "game ball tennis basketball soccer volleyball bat sport sports baseball skate ski racket ping beachball bowling football toy doll puppet",
        ),
    ):
        if words.intersection(vocabulary.split()):
            return category
    return "other"


def _groups(records, lineages):
    """Union aliases before exclusions, including siblings with absent parents."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in records:
        uid = row["asset_id"]
        root(("id", uid))
        extra = row.get("extra") or {}
        refs = [row.get("lineage_parent_id"), (row.get("alignment") or {}).get("duplicate_of")]
        refs.extend(
            extra.get(k)
            for k in (
                "parent_asset_id",
                "source_uid",
                "original_asset_id",
                "source_asset_id",
                "duplicate_of",
                "near_duplicate_of",
                "lineage_parent_id",
            )
        )
        links = [("id", ref) for ref in refs]
        links += [
            ("sha", x)
            for x in (
                row.get("sha256"),
                extra.get("original_sha256"),
                extra.get("effective_sha256"),
                extra.get("content_sha256"),
                extra.get("geometry_sha256"),
            )
        ]
        links += [(k, extra.get(k)) for k in ("duplicate_cluster_id", "near_duplicate_cluster_id")]
        links += [
            ("lineage", lineages.get(uid)),
            ("path", row.get("mesh_path")),
            ("path", extra.get("effective_mesh_path")),
            ("gtin", row.get("gtin")),
        ]
        if row.get("dataset_source") == "gso":
            name = re.sub(r"_[A-Za-z0-9]{11}$", "", uid.removeprefix("gso-"))
            links.append(("product", re.sub("[^a-z0-9]", "", name.casefold())))
        for kind, value in links:
            if value is not None and value != "":
                key = str(value).lower() if kind == "sha" else str(value)
                a, b = sorted((root(("id", uid)), root((kind, key))))
                parent[b] = a
    return {v: root((k, v)) for k, v in parent if k == "id"}


def build_splits(raw, accepted, scans, *, excluded, lineages, seed=42, n_train=180, n_test=128):
    """W5 raw-training and global-acceptance manifests plus prior exposure rows."""
    if min(n_train, n_test) < 1:
        raise ValueError("positive split sizes required")
    raw, accepted, scans, excluded = map(list, (raw, accepted, scans, excluded))
    groups = _groups(raw + accepted + scans + excluded, lineages)
    blocked = {groups[r["asset_id"]] for r in excluded}
    final = {}
    for r in accepted:
        score, alignment = r.get("score") or {}, r.get("alignment") or {}
        if (
            r["dataset_source"] != "objaverse"
            or score.get("accepted") is not True
            or score.get("reject_reasons")
            or alignment.get("is_duplicate")
            or alignment.get("duplicate_of")
        ):
            continue
        if r["asset_id"] in final:
            raise ValueError("duplicate accepted ID")
        final[r["asset_id"]] = r
    pool = {}
    for r in raw:
        uid = r["asset_id"]
        if (
            r["dataset_source"] != "objaverse"
            or groups[uid] in blocked
            or not (r.get("audit") or {}).get("loadable")
            or int(r["audit"]["face_count"]) < 4
            or not (r.get("render") or {}).get("rgb_paths")
            or (r.get("alignment") or {}).get("is_duplicate")
            or (r.get("alignment") or {}).get("duplicate_of")
        ):
            continue
        if uid in pool:
            raise ValueError("duplicate raw ID")
        pool[uid] = r

    def ordered(ids, arm):
        return sorted(ids, key=lambda uid: _key(f"{seed}-{arm}", uid))

    def item(uid, arm):
        src = pool[uid]
        mesh, sha = src["mesh_path"], src["sha256"]
        baked = False
        if arm == "G":
            row = final[uid]
            if row["sha256"].lower() != sha.lower():
                raise ValueError("raw digest mismatch")
            mesh = row["extra"]["effective_mesh_path"]
            sha = row["extra"]["effective_sha256"]
            baked = "watertight_bake" in (row.get("repair") or {}).get("actions", [])
        return {
            "asset_id": uid,
            "arm": arm,
            "dataset_source": "objaverse",
            "family": _key("family", groups[uid]),
            "category": _category(src.get("category_hint")),
            "mesh_path": mesh,
            "sha256": sha,
            "raw_sha256": src["sha256"],
            "baked": baked,
            "image": src["render"]["rgb_paths"][0],
            "camera": src["render"]["cameras_json_path"],
            "view": 0,
            "normalization": "glTF Y-up to Z-up, center AABB, max side 0.99999",
        }

    chosen = []
    for uid in ordered(set(pool) & set(final), "S"):
        if groups[uid] not in blocked:
            chosen.append(uid)
            blocked.add(groups[uid])
        if len(chosen) == n_train:
            break
    s = [item(uid, "S") for uid in chosen]
    g = [item(uid, "G") for uid in chosen]
    quotas = Counter(r["category"] for r in s)
    controls = []
    for uid in ordered(pool, "R"):
        category = _category(pool[uid].get("category_hint"))
        if groups[uid] not in blocked and quotas[category]:
            controls.append(item(uid, "R"))
            blocked.add(groups[uid])
            quotas[category] -= 1
    if len(s) != n_train or len(controls) != n_train:
        raise ValueError(
            f"insufficient unrelated quota matches: selected {len(s)}, deficits {+quotas}"
        )
    held = []
    for r in sorted(scans, key=lambda x: _key(f"{seed}-GSO", x["asset_id"])):
        uid = r["asset_id"]
        if r["dataset_source"] == "gso" and groups[uid] not in blocked:
            held.append({**r, "family": _key("family", groups[uid])})
            blocked.add(groups[uid])
        if len(held) == n_test:
            break
    if len(held) != n_test:
        raise ValueError("insufficient independent GSO scans")
    return {"R": controls, "S": s, "G": g, "GSO": held}


def _mesh(path, *, texture=False):
    mesh = trimesh.load(path, force="mesh", process=False, skip_materials=not texture)
    if (
        not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or mesh.faces.min() < 0
        or mesh.faces.max() >= len(mesh.vertices)
        or not np.isfinite(mesh.area)
        or mesh.area <= 0
    ):
        raise ValueError("invalid triangle mesh")
    return mesh


def _canonical(mesh, rotation=None):
    """Independent AABB centering and uniform scaling. No paired estimation."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if rotation is not None:
        rotation = np.array(rotation, dtype=np.float64)
        if (
            rotation.shape != (3, 3)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0)
        ):
            raise ValueError("expected a proper 3D rotation")
        vertices = vertices @ rotation.T
    bounds = np.stack([vertices.min(0), vertices.max(0)])
    width = (bounds[1] - bounds[0]).max()
    if not np.isfinite(width) or width <= 0:
        raise ValueError("empty bounds")
    return trimesh.Trimesh(
        (vertices - bounds.mean(0)) * (0.99999 / width), mesh.faces, process=False
    )


def _image(mesh, size=512, *, rgb=None):
    """Render the W5 view-zero camera with Embree and barycentric UVs."""
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    geom = _canonical(mesh)
    pitch = np.deg2rad(18)
    outward = np.array([np.cos(pitch), 0, np.sin(pitch)])
    right = np.array([0.0, 1.0, 0.0])
    up = np.cross(outward, right)
    radius = np.linalg.norm(geom.vertices, axis=1).max()
    y, x = np.mgrid[:size, :size]
    rays = (
        (x.reshape(-1, 1) + 0.5 - size / 2) * right - (y.reshape(-1, 1) + 0.5 - size / 2) * up
    ) / (1.4 * size) - outward
    origins = np.tile(3.4 * radius * outward, (len(rays), 1))
    faces, idx, points = RayMeshIntersector(geom).intersects_id(
        origins, rays, multiple_hits=False, return_locations=True
    )
    if len(idx) < 16:
        raise ValueError("empty conditioning view")
    pixels = np.zeros((len(rays), 4), np.uint8)
    if rgb is None:
        weights = trimesh.triangles.points_to_barycentric(geom.triangles[faces], points)
        uv = (mesh.visual.uv[geom.faces[faces]] * weights[:, :, None]).sum(1)
        pixels[idx, :3] = trimesh.visual.color.uv_to_color(uv, mesh.visual.material.image)[:, :3]
    else:
        light = outward + 0.7 * up - 0.45 * right
        # Two-sided clay shading for visual comparisons. Leave mesh winding intact.
        normals = geom.face_normals[faces].copy()
        normals[np.einsum("ij,ij->i", normals, rays[idx]) > 0] *= -1
        diffuse = np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
        pixels[idx, :3] = np.clip((0.32 + 0.68 * diffuse[:, None]) * np.array(rgb), 0, 255)
    pixels[idx, 3] = 255
    return Image.fromarray(pixels.reshape(size, size, 4))


def _fingerprint(mesh):
    vertices = np.unique(np.rint(mesh.vertices * 1e5).astype("<i4"), axis=0)
    return hashlib.sha256(vertices.tobytes()).hexdigest()


def development_scans(prior, validation, excluded, lineages, count=8):
    """Choose old GSO validation scans outside calibration and test families."""
    prior = [r for r in prior if r["dataset_source"] == "gso"]
    groups = _groups(prior + excluded, lineages)
    blocked = {groups[r["asset_id"]] for r in excluded}
    chosen = []
    for row in sorted(prior, key=lambda r: _key("dev", r["asset_id"])):
        uid = row["asset_id"]
        if uid in validation and groups[uid] not in blocked:
            chosen.append(
                {k: row[k] for k in ("asset_id", "mesh_path", "dataset_source", "sha256")}
            )
            blocked.add(groups[uid])
        if len(chosen) == count:
            return chosen
    raise ValueError("insufficient independent validation scans for alignment")


def prepare(run, prod, scans, excluded, *, seed=42):
    """Filter by W5 train families and verified raw digests, freeze paired inputs."""
    eval_dir = prod / "eval_v1"
    blocked = [r for r in _jsonl(prod / "raw_input.jsonl") if r["dataset_source"] == "gso"]
    for row in blocked + scans:
        mesh = _canonical(_mesh(row["mesh_path"]))
        row["extra"] = {**(row.get("extra") or {}), "geometry_sha256": _fingerprint(mesh)}
    prior = list(blocked)
    validation = {r["asset_id"] for r in _jsonl(eval_dir / "split/val.jsonl")}
    for split in ("val", "test", "held_out_relatives"):
        blocked.extend(_jsonl(eval_dir / "split" / f"{split}.jsonl"))
    blocked.extend(excluded)
    allowed = {r["asset_id"] for r in _jsonl(eval_dir / "split/train.jsonl")}
    raw = [r for r in _jsonl(prod / "raw_training_v1.jsonl") if r["asset_id"] in allowed]
    accepted = _jsonl(prod / "accepted_records_v1.jsonl")
    lineages = json.loads((eval_dir / "joint_lineages.json").read_text())
    if not all(r["asset_id"] in lineages for r in raw):
        raise ValueError("missing W5 lineage")
    # Redraw from the same ordered quota until every selected raw view is usable.
    checked = set()
    while True:
        arms = build_splits(raw, accepted, scans, excluded=blocked, lineages=lineages, seed=seed)
        rejected = []
        for row in arms["R"] + arms["S"]:
            if row["asset_id"] in checked:
                continue
            with Image.open(row["image"]) as img:
                alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
                if (alpha > 25).sum() < 256 or alpha.min() == 255:
                    rejected.append(row)
            checked.add(row["asset_id"])
        if not rejected:
            break
        print("insufficient visible pixels", [r["asset_id"] for r in rejected])
        blocked.extend(rejected)
    output = run / "manifests"
    arms["dev"] = development_scans(prior, validation, excluded + arms["GSO"], lineages)
    (run / "images").mkdir(exist_ok=True, parents=True)
    for name, rows in arms.items():
        for row in rows:
            if _digest(row["mesh_path"]) != row["sha256"]:
                raise ValueError(f"mesh hash mismatch for {row['asset_id']}")
            if name in ("GSO", "dev"):
                img = run / "images" / (row["sha256"] + ".png")
                _image(_mesh(row["mesh_path"], texture=True)).save(img)
                row.update(
                    image=str(img), camera={"azimuth": 0, "elevation": 18, "focal_px": 716.8}
                )
            elif not Path(row["camera"]).is_file():
                raise ValueError("missing raw camera metadata")
            else:
                row["camera_sha256"] = _digest(row["camera"])
            row["image_sha256"] = _digest(row["image"])
        _write(output / f"{name}.jsonl", rows)
        print(name, len(rows), _digest(output / f"{name}.jsonl"), flush=True)
    if [r["image_sha256"] for r in arms["S"]] != [r["image_sha256"] for r in arms["G"]]:
        raise ValueError("unpaired conditioning images")
    return arms


_GLTF_TO_Z = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]


def _voxelize(job):
    """Match TRELLIS.2 dual_grid.py (including byte quantization), in memory."""
    import torch
    from o_voxel.convert import mesh_to_flexible_dual_grid

    row, path = job
    if path.is_file():
        return
    mesh = _canonical(_mesh(row["mesh_path"]), _GLTF_TO_Z)
    vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32)
    faces = torch.tensor(np.asarray(mesh.faces), dtype=torch.int32)
    coords, dual, flags = mesh_to_flexible_dual_grid(
        vertices,
        faces,
        grid_size=512,
        aabb=[[-0.5] * 3, [0.5] * 3],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=0.01,
        timing=False,
    )
    if not len(coords) or coords.min() < 0 or coords.max() >= 512 or not torch.isfinite(dual).all():
        raise ValueError(f"invalid dual grid for {row['asset_id']}")
    local = ((dual * 512 - coords).clamp(0, 1) * 255).byte()
    features = torch.cat([local, flags.byte()], dim=-1)
    keys = (coords[:, 0] * 512 + coords[:, 1]) * 512 + coords[:, 2]
    keys, order = keys.sort()
    info = {
        "faces": len(faces),
        "vertices": len(vertices),
        "area": mesh.area,
        "fingerprint": _fingerprint(mesh),
    }
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=keys.numpy(), features=features[order].numpy(), **info)
    tmp.replace(path)


def _rows(run, arm):
    return _jsonl(run / "manifests" / f"{arm}.jsonl")


def voxelize(run, workers=4):
    """CPU conversion. Run before GPU model loading, with CUDA visible to FlexGEMM."""
    from concurrent.futures import ProcessPoolExecutor

    folder = run / "grids"
    folder.mkdir(exist_ok=True)
    rows = [r for a in ("S", "G", "R") for r in _rows(run, a)]
    jobs = {folder / (r["sha256"] + ".npz"): r for r in rows}
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_voxelize, [(r, p) for p, r in jobs.items()])):
            if i % 10 == 0:
                print("dual grids", i + 1, len(jobs), flush=True)


_SS_FLOW = "ss_flow_img_dit_1_3B_64_bf16"
_SHAPE_FLOW = "slat_flow_img2shape_dit_1_3B_512_bf16"


def _model(weights, name, **overrides):
    from safetensors.torch import load_file
    from trellis2 import models

    stem = weights / "ckpts" / name
    cfg = json.loads(stem.with_suffix(".json").read_text())
    model = getattr(models, cfg["name"])(**{**cfg["args"], **overrides})
    state = load_file(str(stem.with_suffix(".safetensors")))
    if name == _SS_FLOW:
        # Upstream regenerates this deterministic positional buffer from the grid.
        state.setdefault("rope_phases", model.rope_phases)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).cuda()


def _grid_xyz(keys, side):
    return np.stack((keys // (side * side), keys // side % side, keys % side), axis=1).astype(
        np.int32
    )


def _latent(run, row):
    return run / "latents" / (row["sha256"] + ".npz")


def _encode_grid(path, shape, ss):
    import torch
    from trellis2.modules.sparse import SparseTensor

    with np.load(path) as grid:
        xyz = torch.from_numpy(_grid_xyz(grid["keys"], 512)).cuda()
        attr = torch.from_numpy(grid["features"]).cuda()
    spatial = SparseTensor(
        feats=attr[:, :3].float() / 255.0, coords=torch.nn.functional.pad(xyz, (1, 0))
    )
    z = shape(spatial, spatial.replace(attr[:, 3:].bool()), sample_posterior=False)
    # 512^3 grids provide 32^3 shape tokens. The SS VAE expects 64^3
    # occupancy before the pipeline's 2x max-pool at decoding.
    occ = torch.zeros((1, 1, 64, 64, 64), device="cuda")
    x, y, k = (xyz.long() // 8).unbind(1)
    occ[0, 0, x, y, k] = 1
    sparse = ss(occ, sample_posterior=False)
    if not (torch.isfinite(sparse).all() and torch.isfinite(z.feats).all() and len(z.feats)):
        raise ValueError("invalid encoder output")
    coords = z.coords[:, 1:].cpu().numpy()
    order = np.lexsort(coords.T[::-1])
    return {
        "coords": coords[order],
        "shape": z.feats.float().cpu().numpy()[order],
        "ss": sparse.float().cpu().numpy(),
        "occupancy": occ.nonzero()[:, 2:].cpu().numpy(),
    }


def encode(run, weights, arms=("S", "G", "R")):
    """Frozen posterior means. Re-encode the first asset to check numerical drift."""
    import torch
    from trellis2.modules.sparse.conv import config

    start = time.perf_counter()
    # One fixed accumulation algorithm across all token counts and all arms.
    config.FLEX_GEMM_ALGO = "explicit_gemm"
    (run / "latents").mkdir(exist_ok=True)
    shape = _model(weights, "shape_enc_next_dc_f16c32_fp16")
    ss = _model(weights, "ss_enc_conv3d_16l8_fp16")
    rows = [r for a in arms for r in _rows(run, a)]
    with torch.no_grad():
        for i, row in enumerate(rows):
            target = _latent(run, row)
            source = run / "grids" / (row["sha256"] + ".npz")
            if not target.is_file():
                pack = _encode_grid(source, shape, ss)
                tmp = target.with_suffix(".tmp.npz")
                np.savez(tmp, **pack)
                tmp.replace(target)
            if i == 0:
                control = _encode_grid(source, shape, ss)
                with np.load(target) as data:
                    print(
                        "repeat max",
                        {k: float(np.abs(control[k] - data[k]).max()) for k in control},
                    )
            if i % 10 == 0 or i == len(rows) - 1:
                print(
                    "encoded",
                    i + 1,
                    len(rows),
                    len(np.load(target)["coords"]),
                    time.perf_counter() - start,
                    torch.cuda.max_memory_allocated() / 2**30,
                    flush=True,
                )


def _condition_path(run, row):
    return run / "condition" / (row["image_sha256"] + ".npy")


def condition(run, dino, rows):
    import torch
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    (run / "condition").mkdir(exist_ok=True)
    extractor = DinoV3FeatureExtractor(str(dino), image_size=512)
    extractor.model.requires_grad_(False).cuda()
    pipeline = Trellis2ImageTo3DPipeline()
    with torch.no_grad():
        for i, row in enumerate(rows):
            path = _condition_path(run, row)
            if not path.is_file():
                with Image.open(row["image"]) as raw:
                    rgba = raw.convert("RGBA")
                    if rgba.getchannel("A").getextrema()[0] == 255:
                        raise ValueError("raw alpha mask required")
                    # Raw transparent glass can have no pixels above the upstream
                    # 80% cutoff. Use visible support to crop only in that case.
                    alpha = np.asarray(rgba)[:, :, 3]
                    if (alpha > 204).sum() < 16:
                        x0, y0, x1, y1 = (
                            rgba.getchannel("A").point(lambda v: 255 if v > 25 else 0).getbbox()
                        )
                        side = max(x1 - x0, y1 - y0)
                        x = (x0 + x1 - side) // 2
                        y = (y0 + y1 - side) // 2
                        bg = Image.new("RGB", (side, side))
                        bg.paste(rgba, (-x, -y), rgba)
                        cropped = bg
                    else:
                        cropped = pipeline.preprocess_image(rgba)
                tokens = extractor([cropped])
                if not torch.isfinite(tokens).all():
                    raise ValueError("invalid image condition")
                np.save(path, tokens.float().cpu().numpy())
            if i % 50 == 0:
                print("conditioned", i + 1, len(rows), flush=True)


def _coordinate_keys(xyz, side):
    return (xyz[:, 0] * side + xyz[:, 1]) * side + xyz[:, 2]


def _compare_support(left, right):
    common, i, j = np.intersect1d(left, right, assume_unique=True, return_indices=True)
    union = len(left) + len(right) - len(common)
    return (
        {"s": len(left), "g": len(right), "xor": union - len(common), "iou": len(common) / union},
        i,
        j,
    )


def compare_targets(s_grid, g_grid, s_latent, g_latent):
    """Compare spatial supports and features separately, never by arbitrary row order."""
    voxel, i, j = _compare_support(s_grid["keys"], g_grid["keys"])
    voxel["attributes_changed_common"] = int(
        np.any(s_grid["features"][i] != g_grid["features"][j], axis=1).sum()
    )
    occ, _, _ = _compare_support(
        *(_coordinate_keys(x["occupancy"], 64) for x in (s_latent, g_latent))
    )
    token, i, j = _compare_support(
        *(_coordinate_keys(x["coords"], 32) for x in (s_latent, g_latent))
    )
    a, b = s_latent["shape"].astype(float), g_latent["shape"].astype(float)
    delta = a[i] - b[j]
    # Additional/missing tokens are compared against zero in the union metric.
    left = np.ones(len(a), bool)
    right = np.ones(len(b), bool)
    left[i] = False
    right[j] = False
    err = (delta**2).sum() + (a[left] ** 2).sum() + (b[right] ** 2).sum()
    ss = s_latent["ss"].astype(float) - g_latent["ss"].astype(float)

    def geometry(grid):
        return {
            "faces": int(grid["faces"]),
            "vertices": int(grid["vertices"]),
            "area": float(grid["area"]),
        }

    return {
        "voxels": voxel,
        "occupancy": occ,
        "tokens": token,
        "s": geometry(s_grid),
        "g": geometry(g_grid),
        "same_vertex_set": bool(s_grid["fingerprint"] == g_grid["fingerprint"]),
        "shape_rmse_union": float(np.sqrt(err / ((len(i) + token["xor"]) * a.shape[1]))),
        "shape_rmse_common": float(np.sqrt((delta**2).mean())) if len(i) else None,
        "shape_changed_common": int(np.any(delta != 0, axis=1).sum()),
        "ss_rmse": float(np.sqrt((ss**2).mean())),
        "ss_changed": int((ss != 0).sum()),
    }


def _paired_surface(pair):
    raw, final = pair
    return dict(
        asset_id=raw["asset_id"],
        baked=final["baked"],
        **surface_metrics(_mesh(final["mesh_path"]), _mesh(raw["mesh_path"])),
    )


def diagnose(run, workers=2):
    """Write a paired preflight record before training a single adapter."""
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import ExitStack

    records = []
    pairs = list(zip(_rows(run, "S"), _rows(run, "G"), strict=True))
    for s, g in pairs:
        for k in (
            "asset_id",
            "raw_sha256",
            "image_sha256",
            "image",
            "view",
            "camera",
            "normalization",
        ):
            if s[k] != g[k]:
                raise ValueError(f"mismatched {k} in S/G pair")
        with ExitStack() as stack:
            sg, gg = [
                stack.enter_context(np.load(run / "grids" / (r["sha256"] + ".npz"))) for r in (s, g)
            ]
            sl, gl = [stack.enter_context(np.load(_latent(run, r))) for r in (s, g)]
            metrics = compare_targets(sg, gg, sl, gl)
        records.append(
            dict(
                asset_id=s["asset_id"],
                baked=g["baked"],
                same_file=s["sha256"] == g["sha256"],
                **metrics,
            )
        )
    with ProcessPoolExecutor(workers) as pool:
        _write(run / "geometry_pairs.jsonl", pool.map(_paired_surface, pairs))
    _write(run / "diagnostic.jsonl", records)
    return records


def _attach(model, rank):
    """Zero-initialized attention residuals, fp32 master weights with bf16 GEMMs."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Adapter(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            device = base.weight.device
            self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device))
            nn.init.kaiming_uniform_(self.down, a=5**0.5)
            self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device))

        def forward(self, x):
            return self.base(x) + F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))

    model.requires_grad_(False)
    for name, layer in list(model.named_modules()):
        prefix, _, leaf = name.rpartition(".")
        if isinstance(layer, nn.Linear) and leaf in {"to_qkv", "to_out", "to_kv", "to_q"}:
            setattr(model.get_submodule(prefix), leaf, Adapter(layer))
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if not params:
        raise ValueError("no attention projections found")
    return params


def _adapter_file(run, arm, seed, stage):
    return run / "adapters" / f"{arm}-{seed}-{stage}.safetensors"


def _restore(params, path):
    import torch
    from safetensors.torch import load_file

    saved = load_file(str(path))
    if saved.keys() != params.keys():
        raise ValueError("adapter architecture mismatch")
    with torch.no_grad():
        for key, value in saved.items():
            if params[key].shape != value.shape:
                raise ValueError("adapter shape mismatch")
            params[key].copy_(value)


def _normalization(weights):
    return json.loads((weights / "pipeline.json").read_text())["args"]["shape_slat_normalization"]


def _training_items(run, rows, weights, stage):
    import torch

    stats = _normalization(weights)
    mean = torch.tensor(stats["mean"], device="cuda")
    std = torch.tensor(stats["std"], device="cuda")
    items = []
    for row in rows:
        with np.load(_latent(run, row)) as data:
            features = torch.from_numpy(data[stage]).cuda()
            coords = torch.from_numpy(data["coords"]).int().cuda()
        if stage == "shape":
            features = (features - mean) / std
        cond = torch.from_numpy(np.load(_condition_path(run, row))).cuda().bfloat16()
        items.append((features, torch.nn.functional.pad(coords, (1, 0)), cond))
    return items


def _flow_loss(model, item, stage, t, drop, noise_rng):
    import torch
    from trellis2.modules.sparse import SparseTensor

    clean, coords, cond = item
    noise = torch.randn(clean.shape, device=clean.device, generator=noise_rng)
    sigma = 1e-5
    noisy = (1 - t) * clean + (sigma + (1 - sigma) * t) * noise
    target = (1 - sigma) * noise - clean
    time_id = t * 1000
    cond = torch.zeros_like(cond) if drop else cond
    if stage == "shape":
        pred = model(SparseTensor(feats=noisy, coords=coords), time_id, cond).feats
    else:
        pred = model(noisy, time_id, cond)
    return torch.nn.functional.mse_loss(pred.float(), target)


def train_stage(run, weights, arm, stage, *, steps=100, seed=17, accumulation=16, lr=1e-4):
    """One optimizer update per 16 microbatches. Reuse order, times and dropout across arms."""
    import torch
    import torch.utils.checkpoint
    from safetensors.torch import save_file

    if arm not in ("R", "S", "G") or stage not in ("ss", "shape") or min(steps, accumulation) < 1:
        raise ValueError("invalid training schedule")
    rows = _rows(run, arm)
    diagnostic = _jsonl(run / "diagnostic.jsonl")
    ids = [r["asset_id"] for r in diagnostic]
    if (
        not rows
        or not ids
        or len(set(ids)) != len(ids)
        or len(rows) != len(ids)
        or any([r["asset_id"] for r in _rows(run, a)] != ids for a in ("S", "G"))
    ):
        raise ValueError("complete pre-training diagnostic required")
    start = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    shape = stage == "shape"
    model = _model(weights, _SHAPE_FLOW if shape else _SS_FLOW, use_checkpoint=True)
    model.train()
    rank = 16 if shape else 8
    params = _attach(model, rank)
    optimizer = torch.optim.AdamW(
        params.values(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    items = _training_items(run, rows, weights, stage)
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < steps * accumulation:
        order.extend(rng.permutation(len(rows)).tolist())
    times = rng.random(len(order)) if shape else 1 / (1 + np.exp(-rng.normal(1.0, 1.0, len(order))))
    drop = rng.random(len(order)) < 0.1
    times = torch.tensor(times, dtype=torch.float32, device="cuda")
    noise_rng = torch.Generator(device="cuda")
    target = _adapter_file(run, arm, seed, stage)
    target.parent.mkdir(exist_ok=True)
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - start
    history = []
    print("ready", stage, rank, sum(p.numel() for p in params.values()), setup_seconds, flush=True)
    with target.with_suffix(".jsonl").open("w") as log:
        for step in range(steps):
            begin = time.perf_counter()
            total = torch.zeros((), device="cuda")
            optimizer.zero_grad(set_to_none=True)
            tokens = []
            for offset in range(accumulation):
                index = step * accumulation + offset
                item = items[order[index]]
                tokens.append(len(item[1]) if shape else 4096)
                # Varying token counts must not shift subsequent noise streams.
                noise_rng.manual_seed(seed * 1_000_000 + index)
                loss = _flow_loss(
                    model, item, stage, times[index : index + 1], drop[index], noise_rng
                )
                (loss / accumulation).backward()
                total += loss.detach() / accumulation
            grad = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            record = {
                "step": step + 1,
                "seconds": elapsed,
                "loss": total.item(),
                "grad_norm": grad.item(),
                "tokens": sum(tokens),
                "max_tokens": max(tokens),
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if not np.isfinite(record["loss"]) or record["reserved_gib"] >= 65:
                raise RuntimeError("training safety limit reached")
            history.append(record)
            print(json.dumps(record), file=log, flush=True)
            if step % 5 == 0 or step + 1 == steps:
                print(record, flush=True)
    save_file({k: v.detach().cpu() for k, v in params.items()}, str(target))
    with torch.no_grad():
        originals = {k: v.detach().clone() for k, v in params.items()}
        for p in params.values():
            p.zero_()
        _restore(params, target)
        error = max((p - originals[k]).abs().max().item() for k, p in params.items())
    summary = {
        "arm": arm,
        "seed": seed,
        "stage": stage,
        "steps": steps,
        "rank": rank,
        "lr": lr,
        "accumulation": accumulation,
        "parameters": sum(p.numel() for p in params.values()),
        "setup_seconds": setup_seconds,
        "seconds_per_step": float(np.mean([r["seconds"] for r in history])),
        "total_tokens": sum(r["tokens"] for r in history),
        "max_tokens": max(r["max_tokens"] for r in history),
        "peak_gib": history[-1]["peak_gib"],
        "reserved_gib": history[-1]["reserved_gib"],
        "reload_max_abs": error,
        "sha256": _digest(target),
        "wall_seconds": time.perf_counter() - start,
    }
    target.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def _pilot_model(weights, run, arm, seed):
    from trellis2.modules.sparse.conv import config
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers

    config.FLEX_GEMM_ALGO = "explicit_gemm"
    cfg = json.loads((weights / "pipeline.json").read_text())["args"]
    models = {
        "sparse_structure_decoder": _model(weights, "ss_dec_conv3d_16l8_fp16"),
        "sparse_structure_flow_model": _model(weights, _SS_FLOW),
        "shape_slat_flow_model_512": _model(weights, _SHAPE_FLOW),
        "shape_slat_decoder": _model(weights, "shape_dec_next_dc_f16c32_fp16"),
    }
    adapters = []
    if arm != "Base":
        for key, stage, rank in (
            ("sparse_structure_flow_model", "ss", 8),
            ("shape_slat_flow_model_512", "shape", 16),
        ):
            params = _attach(models[key], rank)
            path = _adapter_file(run, arm, seed, stage)
            _restore(params, path)
            adapters.append((params, path))
    settings = {}
    for name in ("sparse_structure_sampler", "shape_slat_sampler"):
        settings[name] = getattr(samplers, cfg[name]["name"])(**cfg[name]["args"])
        settings[name + "_params"] = cfg[name]["params"]
    pipe = Trellis2ImageTo3DPipeline(
        models=models,
        low_vram=False,
        shape_slat_normalization=cfg["shape_slat_normalization"],
        **settings,
    )
    # Local models are already on CUDA. Conditions come from the frozen cache.
    pipe._device = "cuda"
    return pipe, adapters


def _generate(pipe, condition, noise):
    import torch

    torch.manual_seed(noise)
    context = {"cond": condition, "neg_cond": torch.zeros_like(condition)}
    coords = pipe.sample_sparse_structure(context, resolution=32)
    if not len(coords):
        raise ValueError("empty sparse structure")
    z = pipe.sample_shape_slat(context, pipe.models["shape_slat_flow_model_512"], coords)
    decoder = pipe.models["shape_slat_decoder"]
    decoder.set_resolution(512)
    native = decoder(z)[0]
    return trimesh.Trimesh(
        native.vertices.cpu().numpy(), native.faces.cpu().numpy(), process=False
    ), len(coords)


def _export_log(folder, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("expected a zero-based shard index below the number of shards")
    if shards == 1:
        return folder / "exports.jsonl"
    return folder / f"exports-{shard:04d}-of-{shards:04d}.jsonl"


def _export_prefix(log, rows, arm, seed, noises):
    """Only resume a matching prefix. A recorded failure is a completed trial."""
    if not log.exists():
        return []
    expected = [(r, noise) for r in rows for noise in noises]
    records = _jsonl(log)
    if len(records) > len(expected):
        raise ValueError("export log exceeds the requested schedule")
    for e, (row, noise) in zip(records, expected):
        key = e["asset_id"], e["arm"], e["seed"], e["noise"]
        if key != (row["asset_id"], arm, seed, noise):
            raise ValueError("incompatible export prefix")
        if "failure" not in e:
            path = log.parent / f"{row['sha256']}-{noise}.ply"
            if Path(e["path"]) != path or _digest(path) != e["sha256"]:
                raise ValueError("export prefix failed integrity check")
    return records


def generate(
    run,
    weights,
    rows,
    arm,
    *,
    seed=17,
    noises=(0,),
    split="GSO",
    verify=True,
    shard=0,
    shards=1,
    resume=False,
):
    """One record per requested output, fixed noise. Keep the native decoder topology."""
    import torch

    folder = run / "outputs" / split / f"{arm}-{seed}"
    log = _export_log(folder, shard, shards)
    if len(rows) < shards or not noises or len(set(noises)) != len(noises):
        raise ValueError("need at least one scan per shard and distinct noise IDs")
    rows = rows[shard::shards]
    results = _export_prefix(log, rows, arm, seed, noises) if resume else []
    completed = {(e["asset_id"], e["noise"]) for e in results}
    if len(completed) == len(rows) * len(noises):
        return results
    start = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pipe, adapters = _pilot_model(weights, run, arm, seed)
    folder.mkdir(parents=True, exist_ok=True)
    verified = any("replay_identical" in e for e in results)
    with torch.no_grad(), log.open("a" if resume else "w") as stream:
        for row in rows:
            cond = torch.from_numpy(np.load(_condition_path(run, row))).cuda()
            for noise in noises:
                if (row["asset_id"], noise) in completed:
                    continue
                path = folder / f"{row['sha256']}-{noise}.ply"
                item = {"asset_id": row["asset_id"], "noise": noise, "arm": arm, "seed": seed}
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                try:
                    mesh, tokens = _generate(pipe, cond, noise)
                    mesh.export(path)
                    _mesh(path)
                    item.update(
                        path=str(path), sha256=_digest(path), tokens=tokens, faces=len(mesh.faces)
                    )
                except (OSError, RuntimeError, ValueError, IndexError, OverflowError) as exc:
                    item.update(failure=type(exc).__name__, detail=str(exc)[:300])
                    torch.cuda.empty_cache()
                torch.cuda.synchronize()
                item["seconds"] = time.perf_counter() - t
                if verify and not verified and "path" in item:
                    # Force an actual disk reload into zeroed parameters before replay.
                    for params, source in adapters:
                        for param in params.values():
                            param.zero_()
                        _restore(params, source)
                    repeat, _ = _generate(pipe, cond, noise)
                    item["replay_identical"] = bool(
                        np.array_equal(repeat.faces, mesh.faces)
                        and np.array_equal(repeat.vertices, mesh.vertices)
                    )
                    if (
                        np.array_equal(repeat.faces, mesh.faces)
                        and repeat.vertices.shape == mesh.vertices.shape
                    ):
                        item["replay_max_abs"] = float(
                            np.abs(repeat.vertices - mesh.vertices).max()
                        )
                    verified = True
                item.update(
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                )
                results.append(item)
                print(json.dumps(item), file=stream, flush=True)
                print(arm, len(results), item.get("failure", "ok"), item["seconds"], flush=True)
                # Record the outcome before applying the memory guard. A peak
                # reservation can include reclaimable blocks after decoder OOM.
                if item["reserved_gib"] >= 65:
                    torch.cuda.empty_cache()
                    if torch.cuda.memory_reserved() >= 65 * 2**30:
                        raise RuntimeError("export memory limit reached after cache release")
    print("wall seconds", time.perf_counter() - start, flush=True)
    return results


def _samples(mesh, count, seed):
    if count < 1 or not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("surface area and sample size must be positive")
    xyz, indices = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return xyz, mesh.face_normals[indices]


def _detail_mask(q, normals, diagonal):
    """Detect local normal variation on the sampled reference surface.

    At least four of the nearest 16 other samples within 2% of the diagonal
    must differ in unsigned normal direction by at least 30 degrees. This
    includes sharp edges and nearby sheets, and can also pick up scan noise.
    """
    distances, indices = cKDTree(q).query(
        q, k=min(17, len(q)), distance_upper_bound=0.02 * diagonal
    )
    if len(q) < 5:
        return np.zeros(len(q), dtype=bool)
    neighbors = normals[np.minimum(indices[:, 1:], len(q) - 1)]
    dots = np.einsum("nij,nj->ni", neighbors, normals)
    different = np.isfinite(distances[:, 1:]) & (np.abs(dots) <= np.cos(np.pi / 6))
    return different.sum(axis=1) >= 4


def _region_recall(gt, q, normals, distances):
    """Exploratory GT-only masks for the fixed elevation-18, azimuth-zero view.

    Thin means a ray along the inward normal hits an opposing surface within
    2% of the diagonal. This proxy depends on GT winding and completeness.
    """
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    pitch = np.deg2rad(18)
    direction = np.array([np.cos(pitch), 0.0, np.sin(pitch)])
    back = (normals @ direction) < 0
    diagonal = np.linalg.norm(gt.extents)
    faces, ids, xyz = RayMeshIntersector(gt).intersects_id(
        q - 1e-5 * diagonal * normals, -normals, multiple_hits=False, return_locations=True
    )
    thin = np.zeros(len(q), bool)
    if len(ids):
        thin[ids] = (np.linalg.norm(xyz - q[ids], axis=1) <= 0.02 * diagonal) & (
            np.einsum("ij,ij->i", gt.face_normals[faces], normals[ids]) < -0.5
        )
    masks = {
        "back": back,
        "front": ~back,
        "thin": thin,
        "detail": _detail_mask(q, normals, diagonal),
    }
    result = {}
    for key, mask in masks.items():
        result[key + "_fraction"] = float(mask.mean())
        result[key + "_recall2"] = float((distances[mask] <= 0.02).mean()) if mask.any() else None
    return result


def surface_metrics(pred, gt, *, rotation=None, count=50_000, seed=42, regions=False):
    """F scores are fractions. Chamfer averages the two unsquared NN means.

    Inputs use one locked camera-to-object rotation. Surface samples on the two
    meshes are independent. A common scan seed is reused across treatment arms.
    """
    a = _canonical(pred, rotation)
    b = _canonical(gt)
    diagonal = np.linalg.norm(b.extents)
    p, pn = _samples(a, count, seed)
    q, qn = _samples(b, count, seed + 1)
    d1, i = cKDTree(q).query(p)
    d2, j = cKDTree(p).query(q)
    d1 /= diagonal
    d2 /= diagonal

    def normal(u, v):
        return np.clip(np.abs(np.einsum("ij,ij->i", u, v)), 0, 1).mean()

    scores = {
        "chamfer_diag": float((d1.mean() + d2.mean()) * 0.5),
        "normal_consistency": float(0.5 * (normal(pn, qn[i]) + normal(qn, pn[j]))),
    }
    for pct in (1, 2):
        precision = float((d1 <= pct * 0.01).mean())
        recall = float((d2 <= pct * 0.01).mean())
        scores[f"precision{pct}"] = precision
        scores[f"recall{pct}"] = recall
        scores[f"f{pct}"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    if regions:
        scores.update(_region_recall(b, q, qn, d2))
    return scores


def lock_alignment(run, dev, outputs):
    """Fit one rotation across a disjoint development set, before evaluating GSO."""
    from scipy.spatial.transform import Rotation

    test = _rows(run, "GSO")
    groups = _groups(test + dev, {})
    held = {groups[r["asset_id"]] for r in test}
    if any(groups[r["asset_id"]] in held for r in dev):
        raise ValueError("development scan in test set")
    paths = {r["asset_id"]: r["path"] for r in outputs if "path" in r}
    if len(dev) < 2 or len(paths) != len(dev):
        raise ValueError("need paired development scans")
    rotations = [
        Rotation.from_euler("yz", [pitch, yaw], degrees=True).as_matrix()
        for pitch in [0, 18, -18]
        for yaw in [0, 90, -90, 180]
    ]
    scores = []
    for row in dev:
        pred = _mesh(paths[row["asset_id"]])
        gt = _mesh(row["mesh_path"])
        # Fit on development scans only with a smaller fixed sample for speed.
        scores.append([surface_metrics(pred, gt, rotation=r, count=8192)["f2"] for r in rotations])
    index = int(np.argmax(np.mean(scores, axis=0)))
    config = {
        "rotation": rotations[index].tolist(),
        "dev_ids": [r["asset_id"] for r in dev],
        "dev_f2": np.mean(scores, axis=0).tolist(),
        "index": index,
    }
    with (run / "alignment.json").open("x") as stream:
        json.dump(config, stream, indent=2)
    return config


def _components(mesh):
    """Vertex-connected islands and absolute surface areas."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    src, dst = mesh.faces.ravel(), np.roll(mesh.faces, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(len(mesh.vertices),) * 2)
    _, labels = connected_components(graph, directed=False)
    groups = labels[mesh.faces[:, 0]]
    return groups, np.bincount(groups, weights=mesh.area_faces)


def _manifold(mesh):
    """Core-only fallback. Every vertex link must be one connected fan."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = mesh.edges_sorted
    _, indices = trimesh.grouping.unique_rows(edges)
    counts = np.bincount(indices.ravel())
    edge = bool((counts <= 2).all())
    if not edge:
        return False, False, bool((counts == 2).all())
    pairs = np.asarray(trimesh.grouping.group_rows(edges, require_count=2), dtype=int).reshape(
        -1, 2
    )
    # Corner i denotes the tail of directed edge i. Pair equal endpoints.
    links = []
    for endpoint in (0, 1):
        selected = edges[pairs, endpoint]
        advance = mesh.edges[pairs, 0] != selected
        links.append(3 * (pairs // 3) + (pairs % 3 + advance) % 3)
    left, right = np.vstack(links).T
    graph = coo_matrix((np.ones(len(left), bool), (left, right)), shape=(len(edges),) * 2)
    fans = connected_components(graph, directed=False, return_labels=False)
    vertex = fans == np.count_nonzero(mesh.referenced_vertices)
    return edge, bool(vertex), bool((counts == 2).all())


def topology(mesh, *, components=None):
    """Boundary edges are allowed for manifoldness, forbidden for watertightness.

    Self intersections are unavailable without the optional PyMeshLab repair extra.
    Report them separately from edge closure and vertex manifoldness.
    """
    _, areas = components if components is not None else _components(mesh)
    intersections = None
    try:
        import pymeshlab
    except ImportError:
        edge, vertex, closed = _manifold(mesh)
    else:
        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.asarray(mesh.vertices), face_matrix=mesh.faces.astype(np.int32)
            )
        )
        stats = ms.get_topological_measures()
        edge = stats["non_two_manifold_edges"] == 0
        vertex = edge and stats["non_two_manifold_vertices"] == 0
        closed = edge and stats["boundary_edges"] == 0
        ms.compute_selection_by_self_intersections_per_face()
        intersections = int(ms.current_mesh().selected_face_number())
    floating = (areas > 0) & (areas < areas.sum() * 0.01)
    floating[areas.argmax()] = False
    return {
        "faces": len(mesh.faces),
        "watertight": bool(closed),
        "edge_manifold": bool(edge),
        "vertex_manifold": bool(vertex),
        "self_intersecting": None if intersections is None else intersections > 0,
        "intersecting_faces": intersections,
        "self_intersection_ratio": None
        if intersections is None
        else intersections / len(mesh.faces),
        "components": int((areas > 0).sum()),
        "floaters": int(floating.sum()),
        "has_floaters": bool(floating.any()),
        "floater_area_fraction": float(areas[floating].sum() / areas.sum()),
    }


def postprocess(mesh, *, components=None):
    """Apply one fixed filter, retaining the largest and islands with >=1% area."""
    labels, areas = components if components is not None else _components(mesh)
    keep = ((areas[labels] >= 0.01 * areas.sum()) | (labels == areas.argmax())) & (
        mesh.area_faces > 0
    )
    if keep.all() and mesh.referenced_vertices.all():
        return mesh
    cleaned = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)
    cleaned.remove_unreferenced_vertices()
    return cleaned


def _evaluate(job):
    row, export, rotation, count, regions = job
    if row["asset_id"] != export["asset_id"]:
        raise ValueError("wrong reference scan")
    result = {k: export[k] for k in ("asset_id", "arm", "seed", "noise")}
    if "failure" in export:
        return {**result, "success": False, "failure": export["failure"], "f2": 0.0}
    gt = _mesh(row["mesh_path"])
    try:
        if "sha256" in export and _digest(export["path"]) != export["sha256"]:
            raise ValueError("prediction digest mismatch")
        pred = _mesh(export["path"])
    except (OSError, ValueError, IndexError, EOFError, TypeError) as exc:
        return {**result, "success": False, "failure": type(exc).__name__, "f2": 0.0}
    seed = int(_key("surface", row["asset_id"])[:8], 16)

    def stats(mesh, groups=None):
        return {
            **surface_metrics(mesh, gt, rotation=rotation, count=count, seed=seed, regions=regions),
            **topology(mesh, components=groups),
        }

    components = _components(pred)
    native = stats(pred, components)
    filtered = postprocess(pred, components=components)
    post = native.copy() if filtered is pred else stats(filtered)
    return {**result, "success": True, "f2": native["f2"], "native": native, "post": post}


def _validated_exports(refs, exports, arm, seed, noises):
    expected = {(uid, n) for uid in refs for n in noises}
    if (
        not refs
        or not noises
        or len(set(noises)) != len(noises)
        or len(exports) != len(expected)
        or {(e["asset_id"], e["noise"]) for e in exports} != expected
        or any(e["arm"] != arm or e["seed"] != seed for e in exports)
    ):
        raise ValueError("incomplete or duplicate export schedule")


def merge_exports(run, arm, *, seed, noises, limit, shards):
    """Check each shard against the frozen inventory before publishing a merged log."""
    from meshforge.recipe import atomic_output

    folder = run / "outputs" / "GSO" / f"{arm}-{seed}"
    refs = [r["asset_id"] for r in _rows(run, "GSO")[:limit]]
    if len(set(refs)) != limit or not 1 < shards <= limit:
        raise ValueError("expected distinct scans and two or more nonempty shards")
    lookup = {}
    for shard in range(shards):
        exports = _jsonl(_export_log(folder, shard, shards))
        _validated_exports(refs[shard::shards], exports, arm, seed, noises)
        lookup.update({(e["asset_id"], e["noise"]): e for e in exports})
    with atomic_output(folder / "exports.jsonl") as stream:
        for uid in refs:
            for noise in noises:
                print(json.dumps(lookup[uid, noise], allow_nan=False), file=stream)
    return len(lookup)


def evaluate(run, arm, *, seed=17, workers=1, noises=(0,), limit=128, regions=False):
    """Evaluate a complete schedule. A missing log entry is not a failed export."""
    from concurrent.futures import ProcessPoolExecutor

    folder = run / "outputs" / "GSO" / f"{arm}-{seed}"
    exports = _jsonl(folder / "exports.jsonl")
    refs = {r["asset_id"]: r for r in _rows(run, "GSO")[:limit]}
    if len(refs) != limit:
        raise ValueError("incomplete or duplicate reference scans")
    _validated_exports(refs, exports, arm, seed, noises)
    cfg = json.loads((run / "alignment.json").read_text())
    if set(cfg["dev_ids"]) & refs.keys():
        raise ValueError("overlapping dev/test sets")
    jobs = [(refs[e["asset_id"]], e, cfg["rotation"], 50_000, regions) for e in exports]
    with ProcessPoolExecutor(workers) as pool:
        _write(folder / "scores.jsonl", pool.map(_evaluate, jobs))
    return _jsonl(folder / "scores.jsonl")


def summarize(rows):
    """Failed exports score zero only in the unconditional primary endpoint."""
    if not rows:
        raise ValueError("no scheduled exports")
    valid = [r for r in rows if r["success"]]
    summary = {
        "n": len(rows),
        "successes": len(valid),
        "failure_rate": 1 - len(valid) / len(rows),
        "f2": float(np.mean([r["f2"] if r["success"] else 0.0 for r in rows])),
        "f2_success": float(np.mean([r["f2"] for r in valid])) if valid else None,
    }
    for stage in ("native", "post", "auxiliary"):
        block = [r[stage] for r in valid if stage in r]
        summary[stage] = {}
        for key in sorted({k for r in block for k in r}):
            values = [r[key] for r in block if r.get(key) is not None]
            summary[stage][key] = float(np.mean(values)) if values else None
    return summary


def paired_bootstrap(left, right, *, seed=42, draws=10_000):
    """Left minus right in percentage points, pairing noises and training seeds.

    Average noises first, then seeds per scan. Resample only independent scans,
    keeping every paired observation together. Per-seed intervals condition on
    that training run, as does the interval for the mean of the specified seeds.
    """

    def index(rows):
        data = {}
        for r in rows:
            key = (r["asset_id"], r["seed"], r["noise"])
            if key in data:
                raise ValueError("duplicate observation")
            score = float(r["f2"]) if r["success"] else 0.0
            if not 0 <= score <= 1:
                raise ValueError("F-score out of range")
            data[key] = np.array([score, float(not r["success"])])
        return data

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys() or draws < 1:
        raise ValueError("missing paired observations")
    scans, seeds, noises = [sorted(set(values)) for values in zip(*a)]
    if len(scans) * len(seeds) * len(noises) != len(a):
        raise ValueError("incomplete seed/noise schedule")
    deltas = np.array([a[k] - b[k] for k in sorted(a)]) * 100.0
    paired = deltas.reshape(len(scans), len(seeds), len(noises), 2).mean(axis=2)
    idx = np.random.default_rng(seed).integers(len(scans), size=(draws, len(scans)))

    def stats(values):
        means = values.mean(0)
        intervals = np.quantile(values[idx].mean(1), [0.025, 0.975], axis=0)
        return {
            key: {"delta_pp": float(means[j]), "ci95_pp": intervals[:, j].tolist()}
            for j, key in enumerate(("f2", "failure_rate"))
        }

    return dict(
        scans=len(scans),
        noises=noises,
        draws=draws,
        bootstrap_seed=seed,
        by_seed={str(k): stats(paired[:, i]) for i, k in enumerate(seeds)},
        **stats(paired.mean(1)),
    )


def _cosine(a, b):
    a, b = (np.asarray(t, dtype=float).ravel() for t in (a, b))
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not scale or not np.isfinite(scale) or a.shape != b.shape:
        raise ValueError("invalid shared-space embeddings")
    return float(np.clip(a @ b / scale, -1, 1))


def load_ulip(checkpoint, device="cuda"):
    """Load ULIP-1 PointBERT from a local checkpoint and Salesforce ULIP source tree."""
    from types import SimpleNamespace

    import timm
    import torch
    from models.pointbert.point_encoder import PointTransformer
    from models.ULIP_models import ULIP_WITH_IMAGE
    from torchvision import transforms

    config = SimpleNamespace(
        trans_dim=384,
        depth=12,
        drop_path_rate=0.1,
        cls_dim=40,
        num_heads=6,
        group_size=32,
        num_group=512,
        encoder_dims=256,
    )
    model = ULIP_WITH_IMAGE(
        point_encoder=PointTransformer(config, args=SimpleNamespace(evaluate_3d=True)),
        vision_model=timm.create_model("vit_base_patch16_224", num_classes=0, pretrained=False),
        embed_dim=512,
        vision_width=768,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
        pc_feat_dims=768,
    )
    # The published training checkpoint also contains a Namespace and NumPy scalars.
    scalar = getattr(np, "_core", None) or np.core
    allowed = [
        argparse.Namespace,
        (scalar.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    model.to(device).eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
            ),
        ]
    )

    @torch.inference_mode()
    def embed(points, image, caption):
        xyz = torch.from_numpy(points[:8192, :3].copy()).unsqueeze(0).to(device)
        pc = model.encode_pc(xyz)
        im = model.encode_image(preprocess(image).unsqueeze(0).to(device))
        txt = None
        if caption:
            import open_clip

            txt = model.encode_text(open_clip.tokenize([caption]).to(device)).float().cpu().numpy()
        return pc.float().cpu().numpy(), im.float().cpu().numpy(), txt

    return embed


def auxiliary_alignment(mesh, image, *, uni3d=None, ulip=None, caption=None, seed=0):
    """Optional Uni3D/EVA and ULIP adapters on the same gray, unit-radius sample.

    Pass a MeshForge TriModalOp and/or an ULIP callable taking (XYZRGB, PIL,
    caption) returning point, image and optional text embeddings. Projected ULIP
    vectors must belong to the same checkpoint. Omit T without independent text.
    """
    xyz, _ = _samples(mesh, 10_000, seed)
    xyz -= xyz.mean(0)
    xyz /= np.linalg.norm(xyz, axis=1).max()
    points = np.column_stack([xyz, np.full_like(xyz, 0.4)]).astype(np.float32)
    scores = {}
    if uni3d is not None:
        pc, im, txt = uni3d.embeddings(points, [image], caption or "")
        scores["uni3d_i"] = _cosine(pc, im)
        if caption:
            scores["uni3d_t"] = _cosine(pc, txt)
    if ulip is not None:
        pc, im, txt = ulip(points, image, caption)
        scores["ulip_i"] = _cosine(pc, im)
        if caption:
            scores["ulip_t"] = _cosine(pc, txt)
    return scores


def score_auxiliary(run, arm, *, seed=17, uni3d=None, ulip=None, captions=None):
    """Keep auxiliary scores separate from the primary geometry computations."""
    folder = run / "outputs" / "GSO" / f"{arm}-{seed}"
    refs = {r["asset_id"]: r for r in _rows(run, "GSO")}
    records = []
    for export in _jsonl(folder / "exports.jsonl"):
        if "failure" in export:
            continue
        row = refs[export["asset_id"]]
        with Image.open(row["image"]) as rgba:
            image = Image.new("RGB", rgba.size)
            image.paste(rgba, mask=rgba.getchannel("A"))
        scores = auxiliary_alignment(
            _mesh(export["path"]),
            image,
            uni3d=uni3d,
            ulip=ulip,
            caption=(captions or {}).get(row["asset_id"], row.get("independent_caption")),
        )
        records.append({"asset_id": row["asset_id"], "noise": export["noise"], "auxiliary": scores})
    _write(folder / "auxiliary.jsonl", records)
    return records


def aggregate(run, *, seeds=(17,), arms=("Base", "R", "S", "G"), draws=10_000):
    """Rebuild arm summaries and paired contrasts without CUDA or model access."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need distinct training seeds")
    metrics = {}
    grouped = {}
    for arm in arms:
        all_rows = []
        for seed in seeds[:1] if arm == "Base" else seeds:
            folder = run / "outputs" / "GSO" / f"{arm}-{seed}"
            rows = _jsonl(folder / "scores.jsonl")
            if any(r["arm"] != arm or r["seed"] != seed for r in rows):
                raise ValueError("mismatched arm or training seed")
            if (folder / "auxiliary.jsonl").is_file():
                aux = {
                    (r["asset_id"], r["noise"]): r["auxiliary"]
                    for r in _jsonl(folder / "auxiliary.jsonl")
                }
                for r in rows:
                    if r["success"]:
                        r["auxiliary"] = aux[r["asset_id"], r["noise"]]
            all_rows.extend(rows)
        metrics[arm] = summarize(all_rows)
        if arm == "Base":
            # The frozen base runs once. Pair its identical reference to each seed.
            all_rows = [{**r, "seed": seed} for seed in seeds for r in all_rows]
        grouped[arm] = all_rows
    comparisons = {}
    for left, right in (
        ("G", "R"),
        ("G", "S"),
        ("S", "R"),
        ("G", "Base"),
        ("S", "Base"),
        ("R", "Base"),
    ):
        if left in grouped and right in grouped:
            comparisons[left + "-" + right] = paired_bootstrap(
                grouped[left], grouped[right], draws=draws
            )
    return {"arms": metrics, "comparisons": comparisons}


def project_gpu_hours(stages, exports, *, updates=1000, seeds=3, scans=128, noises=2):
    """Linear projection at measured throughput. Exclude setup and auxiliary QA."""
    if min(updates, seeds, scans, noises) < 1:
        raise ValueError("positive projection schedule required")
    expected = {(arm, stage) for arm in "RSG" for stage in ("ss", "shape")}
    if len(stages) != len(expected) or {(r["arm"], r["stage"]) for r in stages} != expected:
        raise ValueError("one pilot measurement per arm and stage required")
    means = {}
    for arm in ("Base", "R", "S", "G"):
        times = [r["seconds"] for r in exports if r["arm"] == arm]
        if not times or not np.isfinite(times).all() or min(times) <= 0:
            raise ValueError("missing or invalid inference timing")
        means[arm] = float(np.mean(times))
    rates = [r["seconds_per_step"] for r in stages]
    if not np.isfinite(rates).all() or min(rates) <= 0:
        raise ValueError("invalid training timing")
    training = updates * seeds * sum(rates) / 3600
    inference = scans * noises * (means["Base"] + seeds * sum(means[a] for a in "RSG")) / 3600
    return {
        "stage_updates": len(stages) * updates * seeds,
        "exports": (1 + 3 * seeds) * scans * noises,
        "seconds_per_mesh": means,
        "training_gpu_h": training,
        "inference_gpu_h": inference,
        "total_gpu_h": training + inference,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "phase",
        choices=(
            "split",
            "voxelize",
            "encode",
            "diagnose",
            "condition",
            "train",
            "align",
            "generate",
            "merge",
            "score",
            "auxiliary",
            "aggregate",
            "seal",
        ),
    )
    parser.add_argument("--run", type=Path, required=True, help="one frozen experiment directory")
    parser.add_argument("--production", type=Path, help="W5 production directory with eval_v1")
    parser.add_argument("--scans", type=Path, help="independent GSO scan inventory JSONL")
    parser.add_argument("--exclude", type=Path, help="calibration/exposure records JSONL")
    parser.add_argument("--weights", type=Path, help="local geometry pipeline directory")
    parser.add_argument("--dino", type=Path, help="local DINOv3 ViT-L/16 directory")
    parser.add_argument("--uni3d", type=Path, help="local Uni3D-B checkpoint")
    parser.add_argument("--eva", type=Path, help="local EVA02-E-14-plus checkpoint")
    parser.add_argument("--captions", type=Path, help="JSON mapping scan IDs to independent text")
    parser.add_argument("--items", type=Path, help="sealed de-identified JSONL to write")
    parser.add_argument("--provenance", type=Path, help="optional public run metadata JSON")
    parser.add_argument("--draws", type=int, default=1000, help="paired bootstrap replicates")
    parser.add_argument(
        "--ulip", type=Path, help="ULIP-1 PointBERT checkpoint with ULIP on PYTHONPATH"
    )
    parser.add_argument("--arm", choices=("Base", "R", "S", "G"), default="G")
    parser.add_argument("--stage", choices=("ss", "shape", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17], help="full schedule 17 42 73")
    parser.add_argument("--noises", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--steps", type=int, default=100, help="optimizer updates per stage (full 1000)"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0, help="zero-based generation rank")
    parser.add_argument("--shards", type=int, default=1, help="number of generation ranks")
    parser.add_argument("--resume", action="store_true", help="verify and resume an export log")
    parser.add_argument("--limit", type=int, default=128, help="use 16 for pilot")
    parser.add_argument(
        "--regions", action="store_true", help="report rear and thin GT recall using Embree"
    )
    args = parser.parse_args(argv)
    run = args.run.resolve()
    phase = args.phase
    if args.resume and phase != "generate":
        parser.error("--resume applies to generate only")
    if phase not in ("generate", "merge") and (args.shard or args.shards != 1):
        parser.error("sharding applies to generate and merge only")
    if phase == "merge" and args.shard:
        parser.error("merge reads all shards")
    if min(args.steps, args.limit, args.workers, args.draws) < 1:
        parser.error("steps, limit, workers and draws must be positive")
    for values in (args.noises, args.seeds):
        if len(set(values)) != len(values) or min(values) < 0:
            parser.error("use distinct nonnegative seeds and distinct nonnegative noises")
    required = {
        "split": ["production", "scans", "exclude"],
        "condition": ["dino"],
        "train": ["weights"],
        "generate": ["weights"],
        "align": ["weights"],
        "encode": ["weights"],
        "seal": ["items"],
    }
    for arg in required.get(phase, ()):
        if getattr(args, arg) is None:
            parser.error(f"{phase} requires --{arg}")
    if phase == "split":
        prepare(run, args.production, _jsonl(args.scans), _jsonl(args.exclude))
    elif phase == "voxelize":
        voxelize(run, args.workers)
    elif phase == "encode":
        encode(run, args.weights)
    elif phase == "diagnose":
        records = diagnose(run, workers=args.workers)
        print(
            "Changed shape targets", sum(x["shape_rmse_union"] > 0 for x in records), len(records)
        )
    elif phase == "condition":
        # dev.jsonl uses the same mesh/image schema, with disjoint development IDs.
        condition(run, args.dino, [r for a in ("R", "S", "dev", "GSO") for r in _rows(run, a)])
    elif phase == "align":
        dev = _rows(run, "dev")
        outputs = generate(run, args.weights, dev, "Base", split="dev", verify=False)
        print(lock_alignment(run, dev, outputs))
    elif phase == "aggregate":
        print(json.dumps(aggregate(run, seeds=args.seeds, draws=args.draws), indent=2))
    elif phase == "seal":
        from meshforge.eval.gen3d_replay import seal_study

        header = seal_study(
            run,
            args.items,
            seeds=args.seeds,
            noises=args.noises,
            limit=args.limit,
            provenance=json.loads(args.provenance.read_text()) if args.provenance else None,
            draws=args.draws,
        )
        print(json.dumps(header.expected_counts, indent=2))
    else:
        if phase == "train" and args.arm == "Base":
            parser.error("the base model is frozen")
        if phase == "auxiliary":
            if bool(args.uni3d) != bool(args.eva) or not (args.ulip or args.uni3d):
                parser.error("provide --uni3d and --eva, or --ulip, or all three")
            captions = json.loads(args.captions.read_text()) if args.captions else None
            if captions is not None and (
                not isinstance(captions, dict)
                or not all(isinstance(v, str) and v.strip() for v in captions.values())
            ):
                parser.error("captions must map scan IDs to nonempty text")
            encoder = None
            if args.uni3d:
                from meshforge.annotate.trimodal import TriModalOp

                encoder = TriModalOp(uni3d_model_path=args.uni3d, eva_model_path=args.eva)
            ulip = load_ulip(args.ulip) if args.ulip else None
        for seed in args.seeds[:1] if args.arm == "Base" else args.seeds:
            if phase == "train":
                for stage in ("ss", "shape") if args.stage == "both" else (args.stage,):
                    print(
                        train_stage(run, args.weights, args.arm, stage, seed=seed, steps=args.steps)
                    )
            elif phase == "generate":
                if not (run / "alignment.json").is_file():
                    parser.error("lock development alignment before GSO inference")
                generate(
                    run,
                    args.weights,
                    _rows(run, "GSO")[: args.limit],
                    args.arm,
                    seed=seed,
                    noises=args.noises,
                    shard=args.shard,
                    shards=args.shards,
                    resume=args.resume,
                )
            elif phase == "merge":
                print(
                    merge_exports(
                        run,
                        args.arm,
                        seed=seed,
                        noises=args.noises,
                        limit=args.limit,
                        shards=args.shards,
                    )
                )
            elif phase == "score":
                print(
                    summarize(
                        evaluate(
                            run,
                            args.arm,
                            seed=seed,
                            workers=args.workers,
                            noises=args.noises,
                            limit=args.limit,
                            regions=args.regions,
                        )
                    )
                )
            elif phase == "auxiliary":
                score_auxiliary(
                    run, args.arm, seed=seed, uni3d=encoder, ulip=ulip, captions=captions
                )


if __name__ == "__main__":
    main()
