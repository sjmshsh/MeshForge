"""Build reproducible, attributed Objaverse, Google Scanned Objects and Poly Haven manifests.

Run with python -m meshforge.data.multisource_fetch --help. Cached files are
revalidated, and manifests only replace an existing release after meeting quotas.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import struct
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import islice
from pathlib import Path
from urllib.parse import quote, urlsplit

from PIL import Image

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord, AssetSource
from meshforge.data.objaverse_fetch import (
    GLB_PATH,
    LICENSES,
    OFFICIAL_ENDPOINT,
    _asset,
    _catalog,
    _check_glb,
    _dataset_url,
    _download,
)
from meshforge.recipe import atomic_output

LOG = logging.getLogger(__name__)
MAX_BYTES = 64 * 1024**2
FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
POLY = "https://api.polyhaven.com"
IMPORT_ERRORS = (
    OSError,
    EOFError,
    HTTPException,
    ValueError,
    zipfile.BadZipFile,
    subprocess.SubprocessError,
)


def _digest(path: Path, algo: str = "sha256") -> str:
    with path.open("rb") as stream:
        return file_hexdigest(stream, algo)


def _manifest(path: Path, rows: list[dict]) -> Path:
    for key in ("asset_id", "sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"duplicate {key} in {path}")
    with atomic_output(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _row(record: AssetRecord) -> dict:
    path = Path(record.mesh_path)
    record.file_bytes = path.stat().st_size
    record.sha256 = _digest(path)
    return record.model_dump(mode="json", exclude_none=True, exclude_unset=True)


def _interleave(buckets: dict[str, list], seed: int):
    """Round robin over nonempty strata, with stable sampling within each."""
    rng = random.Random(seed)
    groups = [buckets[key] for key in sorted(buckets) if buckets[key]]
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    while groups:
        for group in groups:
            yield group.pop()
        groups = [group for group in groups if group]


def _collect(candidates: Iterable, fetch, count: int, workers: int, source: str) -> list[dict]:
    """Preserve seeded order independently of thread completion order."""
    if count < 1 or workers < 1:
        raise ValueError("count and workers must be positive")

    def checked(item):
        try:
            return fetch(item)
        except IMPORT_ERRORS as exc:
            LOG.warning("Skipping %s %s (%s)", source, str(item[0])[:100], exc)
            return None

    rows, seen = [], set()
    pending = iter(candidates)
    with ThreadPoolExecutor(workers) as pool:
        while batch := list(islice(pending, min(count - len(rows), workers * 16))):
            for row in pool.map(checked, batch):
                if row and row["sha256"] not in seen:
                    rows.append(row)
                    seen.add(row["sha256"])
                    if len(rows) % 50 == 0:
                        LOG.info("Verified %d/%d %s", len(rows), count, source)
    if len(rows) != count:
        raise RuntimeError(f"Verified {len(rows)} of {count} requested {source} assets")
    return rows


def verify_glb(path: Path, *, max_bytes: int = MAX_BYTES) -> dict:
    """Validate framing, JSON chunk and a mesh primitive without loading geometry."""
    _check_glb(path)
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError("oversized GLB")
    with path.open("rb") as stream:
        stream.seek(12)
        length, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"JSON" or length % 4 or length > size - 20:
            raise ValueError("invalid GLB JSON chunk")
        doc = json.loads(stream.read(length))
        meshes = doc.get("meshes") if isinstance(doc, dict) else None
        if (
            not isinstance(meshes, list)
            or not meshes
            or not all(
                isinstance(mesh, dict)
                and isinstance(mesh.get("primitives"), list)
                and mesh["primitives"]
                and all(
                    isinstance(p, dict)
                    and isinstance(p.get("attributes"), dict)
                    and "POSITION" in p["attributes"]
                    and p.get("mode", 4) in range(7)
                    for p in mesh["primitives"]
                )
                for mesh in meshes
            )
        ):
            raise ValueError("no mesh primitives")
        header = stream.read(8)
        if len(header) != 8 or struct.unpack("<I4s", header) != (size - 28 - length, b"BIN\0"):
            raise ValueError("invalid GLB binary chunk")
    return doc


def _pack_reused(record: AssetRecord, root: Path, gltfpack: Path) -> None:
    """Opt-in size salvage for local originals only. Never overwrite an input."""
    original = Path(record.mesh_path)
    doc = verify_glb(original, max_bytes=4 * MAX_BYTES)
    for item in [*doc.get("buffers", []), *doc.get("images", [])]:
        if item.get("uri") and not item["uri"].startswith("data:"):
            raise ValueError("external GLB resources cannot be repacked")
    output = root / "repacked" / f"{record.asset_id}.glb"
    if original.resolve() == output.resolve():
        raise ValueError("repacking would overwrite the original")
    output.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        packed = Path(temp) / "packed.glb"
        for precision in (["-noq"], ["-vp", "16", "-vt", "16"]):
            flags = ["-kn", "-km", "-ke", "-kv", *precision]
            subprocess.run(
                [gltfpack, *flags, "-i", original, "-o", packed],
                check=True,
                timeout=120,
                capture_output=True,
            )
            if packed.stat().st_size <= MAX_BYTES:
                break
        verify_glb(packed)
        packed.replace(output)
    record.extra.update(
        original_mesh_path=str(original),
        original_sha256=_digest(original),
        repack={"tool": "gltfpack", "flags": flags},
    )
    record.source = AssetSource.REAL_SALVAGED
    record.mesh_path = str(output)


def _objaverse_candidates(cache: Path, endpoint: str, reuse: Path | None, seed: int):
    paths = _catalog(endpoint, cache, "object-paths.json.gz")
    lvis = _catalog(endpoint, cache, "lvis-annotations.json.gz")
    labels = {uid: label for label in sorted(lvis) for uid in lvis[label]}
    groups = sorted({path.split("/")[1] for path in paths.values() if GLB_PATH.fullmatch(path)})
    random.Random(seed).shuffle(groups)
    existing = {}
    if reuse:
        for line in reuse.read_text(encoding="utf-8").splitlines():
            item = AssetRecord.model_validate_json(line)
            if item.asset_id in paths:
                existing[item.asset_id] = ((reuse.parent / item.mesh_path).resolve(), item.license)
    # First visit any catalogs needed to revalidate the user's original collection.
    first = {paths[uid].split("/")[1] for uid in existing}
    groups.sort(key=lambda key: key not in first)

    def catalog(group):
        try:
            metadata = _catalog(endpoint, cache, f"metadata/{group}.json.gz")
        except IMPORT_ERRORS as exc:
            LOG.warning("Skipping catalog %s (%s)", group, exc)
            return []
        result = []
        for uid, meta in sorted(metadata.items()):
            path = f"glbs/{group}/{uid}.glb"
            if (
                paths.get(uid) != path
                or not GLB_PATH.fullmatch(path)
                or meta.get("uid", uid) != uid
                or meta.get("license") not in LICENSES
            ):
                continue
            original = None
            if uid in existing:
                original, license_name = existing[uid]
                if license_name != LICENSES[meta["license"]][0]:
                    continue
            else:
                glb = (meta.get("archives") or {}).get("glb") or {}
                if (glb.get("size") or 0) > MAX_BYTES:
                    continue
                if uid not in labels and not meta.get("tags") and not meta.get("categories"):
                    continue
            record = _asset(uid, path, meta, original or cache.parent / "glbs" / f"{uid}.glb")
            record.dataset_source = "objaverse"
            record.source_format = "glb"
            categories = [c["name"] for c in meta.get("categories") or [] if c.get("name")]
            record.category_hint = labels.get(uid) or (categories or record.tags or ["unknown"])[0]
            record.extra["category_source"] = (
                "lvis"
                if uid in labels
                else "category"
                if categories
                else "tag"
                if record.tags
                else "unknown"
            )
            result.append((uid, path, record, original is not None))
        return result

    # Bound metadata memory. LVIS is prioritized, with Sketchfab tags as fallback.
    pending = iter(groups)
    with ThreadPoolExecutor(4) as pool:
        while batch := list(islice(pending, max(18, len(first)))):
            labeled, other = defaultdict(list), defaultdict(list)
            for group in pool.map(catalog, batch):
                for candidate in group:
                    uid, _, record, reused = candidate
                    if reused:
                        yield candidate
                    else:
                        bucket = labeled if uid in labels else other
                        bucket[record.category_hint].append(candidate)
            yield from _interleave(labeled, seed)
            yield from _interleave(other, seed)


def fetch_objaverse(
    output_dir: Path,
    count: int = 2700,
    *,
    reuse_manifest: Path | None = None,
    gltfpack: Path | None = None,
    workers: int = 24,
    seed: int = 42,
    endpoint: str | None = None,
) -> list[dict]:
    """Fetch raw GLBs. A reused manifest is read-only, including oversized files."""
    endpoint = (endpoint or os.getenv("HF_ENDPOINT") or OFFICIAL_ENDPOINT).rstrip("/")
    if urlsplit(endpoint).scheme not in {"http", "https"}:
        raise ValueError("expected an HTTP(S) endpoint")
    root = output_dir.resolve()
    cache = root / ".metadata"
    cache.mkdir(parents=True, exist_ok=True)
    (root / "glbs").mkdir(exist_ok=True)

    def fetch(candidate):
        _, name, record, reused = candidate
        path = Path(record.mesh_path)
        if reused and gltfpack and path.stat().st_size > MAX_BYTES:
            _pack_reused(record, root, gltfpack)
            path = Path(record.mesh_path)
        try:
            doc = verify_glb(path)
        except IMPORT_ERRORS:
            if reused:
                raise
            _download(_dataset_url(endpoint, name), path, verify_glb, MAX_BYTES)
            doc = verify_glb(path)
        modes = sorted({p.get("mode", 4) for mesh in doc["meshes"] for p in mesh["primitives"]})
        if 4 not in modes:
            if not reused:
                raise ValueError("no triangle primitives")
            # Keep legacy point clouds and lines traceable, outside mesh-only views.
            record.extra["decision"] = "non_mesh"
        record.extra["primitive_modes"] = modes
        return _row(record)

    candidates = _objaverse_candidates(cache, endpoint, reuse_manifest, seed)
    return _collect(candidates, fetch, count, workers, "objaverse")


def _json_cache(path: Path, url: str):
    path.parent.mkdir(parents=True, exist_ok=True)

    def read(p):
        return json.loads(p.read_bytes())

    try:
        return read(path)
    except (OSError, ValueError):
        _download(url, path, read, 16 * 1024**2)
        return read(path)


def _fuel_models(cache: Path, seed: int):
    # Freeze the published order locally before seeded sampling, across pages.
    models = {}
    for page in range(1, 101):
        items = _json_cache(cache / f"fuel-{page}.json", f"{FUEL}?per_page=100&page={page}")
        if not isinstance(items, list):
            raise TypeError("invalid Fuel listing")
        for item in items:
            name = item.get("name", "")
            if (
                item.get("owner") == "GoogleResearch"
                and item.get("license_name") == "Creative Commons Attribution 4.0 International"
                and item.get("license_url", "").replace("http://", "https://") == LICENSES["by"][1]
                and re.fullmatch(r"[\w.-]+", name)
                and name not in {".", ".."}
            ):
                models[name] = item
        if len(items) < 100:
            break
    names = sorted(models)
    random.Random(seed).shuffle(names)
    return [(name, models[name]) for name in names]


def verify_gso(folder: Path) -> None:
    """Check the actual OBJ, material binding, license and decodable PNG texture."""
    with (folder / "model.obj").open("rb") as stream:
        head = stream.read(4096)
        stream.seek(max(0, (folder / "model.obj").stat().st_size - 4096))
        tail = stream.read()
    if (
        b"mtllib model.mtl" not in head
        or b"\nv " not in head
        or b"\nf " not in tail
        or b"creativecommons.org/licenses/by/4.0/" not in head
    ):
        raise ValueError("invalid GSO OBJ or license")
    if b"map_Kd texture.png" not in (folder / "model.mtl").read_bytes():
        raise ValueError("missing texture binding")
    with Image.open(folder / "texture.png", formats=["PNG"]) as image:
        image.verify()


def _unpack_gso(path: Path, folder: Path) -> None:
    # Only extract fixed names. Fuel's MTL refers to texture.png by basename.
    with zipfile.ZipFile(path) as archive:
        for name in ("meshes/model.obj", "meshes/model.mtl", "materials/textures/texture.png"):
            if name not in archive.namelist() or archive.getinfo(name).file_size > MAX_BYTES:
                raise ValueError(f"missing or oversized {name}")
            with atomic_output(folder / Path(name).name, mode="wb") as out:
                out.write(archive.read(name))
    verify_gso(folder)


def _gso_category(name: str) -> str:
    title = name.lower().replace("_", " ")
    for category, terms in {
        "footwear": ("shoe", "adidas", "nike", "sandal", "sneaker", "boot", "reebok"),
        "toy": ("toy", "lego", "doll", "puzzle", "fisher price", "play", "schleich"),
        "kitchenware": ("bowl", "plate", "cup", "mug", "knife", "pan", "spoon", "pot"),
        "food": ("snack", "cereal", "chocolate", "cookies", "food", "cracker", "fruit"),
        "container": ("bottle", "box", "jar", "basket", "vase", "container"),
    }.items():
        if any(term in title.split() for term in terms):
            return category
    return "household"


def fetch_gso(
    output_dir: Path,
    count: int = 300,
    *,
    workers: int = 16,
    seed: int = 42,
) -> list[dict]:
    """Download CC-BY-4.0 GoogleResearch scans and their texture sidecars."""
    root = output_dir.resolve()
    cache = root / ".metadata"
    models = _fuel_models(cache, seed)

    def fetch(candidate):
        name, item = candidate
        folder = root / "gso" / name
        url = f"{FUEL}/{quote(name)}"
        try:
            verify_gso(folder)
        except IMPORT_ERRORS:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "model.zip"
                _download(url + ".zip", path, lambda p: _unpack_gso(p, folder), MAX_BYTES)
        return _row(
            AssetRecord(
                asset_id=f"gso-{name}",
                mesh_path=str(folder / "model.obj"),
                dataset_source="gso",
                source_format="obj",
                category_hint=_gso_category(name),
                license=LICENSES["by"][0],
                extra={
                    "creator": "Google Research",
                    "title": item["name"],
                    "source_url": url,
                    "download_url": url + ".zip",
                    "license_url": LICENSES["by"][1],
                    "category_source": "title_heuristic",
                    "texture_sha256": _digest(folder / "texture.png"),
                    "mtl_sha256": _digest(folder / "model.mtl"),
                },
            )
        )

    return _collect(models, fetch, count, workers, "gso")


def fetch_hdris(
    output_dir: Path,
    count: int = 24,
    *,
    workers: int = 6,
    seed: int = 42,
    resolution: str = "1k",
    extension: str = "hdr",
) -> Path:
    """Sample indoor, outdoor and studio lighting from Poly Haven's CC0 library."""
    if resolution not in {"1k", "2k"} or extension not in {"exr", "hdr"}:
        raise ValueError("expected 1k/2k and hdr/exr")
    root = output_dir.resolve()
    cache = root / ".metadata"
    catalog = _json_cache(cache / "assets.json", f"{POLY}/assets?t=hdris")
    buckets = defaultdict(list)
    for name, item in sorted(catalog.items()):
        if not re.fullmatch(r"[\w-]+", name) or item.get("type") != 0:
            continue
        category = item.get("attributes", {}).get("environment")
        if item.get("category", "").startswith("Studio/") or "studio" in item.get("categories", []):
            category = "studio"
        if category in {"indoor", "outdoor", "studio"}:
            buckets[category].append((name, category))

    def fetch(candidate):
        name, category = candidate
        files = _json_cache(cache / f"{name}.json", f"{POLY}/files/{name}")
        file = files.get("hdri", {}).get(resolution, {}).get(extension)
        if not file or not file.get("md5") or not file.get("size"):
            raise ValueError("missing catalog checksum or size")
        url = file["url"]
        if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in {
            "dl.polyhaven.org",
            "dl.polyhaven.com",
        }:
            raise ValueError("unexpected Poly Haven URL")
        dest = root / f"{name}_{resolution}.{extension}"

        def verify(path):
            with path.open("rb") as stream:
                magic = stream.read(12)
            if not magic.startswith(b"#?RADIANCE" if extension == "hdr" else b"v/1\x01"):
                raise ValueError("invalid HDRI magic")
            if path.stat().st_size != file["size"] or _digest(path, "md5") != file["md5"]:
                raise ValueError("HDRI catalog mismatch")

        try:
            verify(dest)
        except IMPORT_ERRORS:
            _download(url, dest, verify, MAX_BYTES)
        return {
            "asset_id": name,
            "hdri_path": str(dest),
            "source_format": extension,
            "resolution": resolution,
            "dataset_source": "polyhaven",
            "category_hint": category,
            "source_url": f"https://polyhaven.com/a/{name}",
            "download_url": url,
            "license": LICENSES["cc0"][0],
            "license_url": LICENSES["cc0"][1],
            "license_evidence": "https://polyhaven.com/license",
            "file_bytes": file["size"],
            "sha256": _digest(dest),
            "md5": file["md5"],
        }

    rows = _collect(_interleave(buckets, seed), fetch, count, workers, "polyhaven")
    return _manifest(root / "manifest.jsonl", rows)


def fetch_multisource(
    output_dir: Path,
    *,
    objaverse_count: int = 2700,
    gso_count: int = 300,
    reuse_manifest: Path | None = None,
    gltfpack: Path | None = None,
    workers: int = 24,
    seed: int = 42,
    endpoint: str | None = None,
) -> Path:
    """Publish a single MeshForge-readable manifest with sidecar checksums."""
    glbs = fetch_objaverse(
        output_dir,
        objaverse_count,
        reuse_manifest=reuse_manifest,
        gltfpack=gltfpack,
        workers=workers,
        seed=seed,
        endpoint=endpoint,
    )
    scans = fetch_gso(output_dir, gso_count, workers=workers, seed=seed)
    _manifest(output_dir / "objaverse.jsonl", glbs)
    _manifest(output_dir / "gso.jsonl", scans)
    triangles = [r for r in glbs if 4 in r["extra"]["primitive_modes"]]
    _manifest(output_dir / "mesh_only.jsonl", triangles + scans)
    return _manifest(output_dir / "manifest.jsonl", glbs + scans)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-manifest", type=Path)
    parser.add_argument(
        "--gltfpack", type=Path, help="Optionally repack oversized local GLBs as real_salvaged"
    )
    parser.add_argument("--objaverse-count", type=int, default=2700)
    parser.add_argument("--gso-count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--endpoint")
    parser.add_argument("--hdri-dir", type=Path)
    parser.add_argument("--hdri-count", type=int, default=24)
    parser.add_argument("--resolution", choices=["1k", "2k"], default="1k")
    parser.add_argument("--extension", choices=["exr", "hdr"], default="hdr")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(
        fetch_multisource(
            args.output_dir,
            objaverse_count=args.objaverse_count,
            gso_count=args.gso_count,
            reuse_manifest=args.reuse_manifest,
            gltfpack=args.gltfpack,
            workers=args.workers,
            seed=args.seed,
            endpoint=args.endpoint,
        )
    )
    if args.hdri_dir:
        print(
            fetch_hdris(
                args.hdri_dir,
                args.hdri_count,
                workers=min(6, args.workers),
                seed=args.seed,
                resolution=args.resolution,
                extension=args.extension,
            )
        )


if __name__ == "__main__":
    main()
