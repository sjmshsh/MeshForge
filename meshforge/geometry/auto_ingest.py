"""Prepare AssetRecords for any glTF-only audit, repair or render operator.

Pass a single record/path to auto_ingest, or unpack (records, summary) from
auto_ingest_directory. Only successful conversions enter the downstream batch.
The summary keeps import errors distinct from glTF load errors.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from meshforge.contracts import AssetRecord
from meshforge.geometry import IngestOp, _enrich
from meshforge.geometry.ingest import source_format


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecars(path):
    """Follow OBJ material libraries and texture maps, including names with spaces."""
    if path.suffix.lower() != ".obj":
        # FBX and USD may refer to nearby images without a text manifest.
        if path.suffix.lower() in {".fbx", ".usd", ".usda", ".usdc"}:
            for folder in (path.parent, path.parent / "textures", path.with_suffix(".fbm")):
                if folder.is_dir():
                    for item in folder.iterdir():
                        if item.suffix.lower() in {
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".tga",
                            ".exr",
                            ".webp",
                        }:
                            yield item
        return
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2 or parts[0].lower() != "mtllib":
                continue
            library = path.parent / parts[1].strip('"')
            for mtl in (
                [library] if library.is_file() else [path.parent / s for s in parts[1].split()]
            ):
                yield mtl
                if not mtl.is_file():
                    continue
                with mtl.open(encoding="utf-8-sig", errors="replace") as material:
                    for entry in material:
                        fields = entry.strip().split(maxsplit=1)
                        key = fields[0].lower() if fields else ""
                        if len(fields) == 2 and (
                            key.startswith("map_") or key in {"bump", "disp", "norm", "refl"}
                        ):
                            # Skip optional map arguments, choosing the longest existing name.
                            words = fields[1].replace('"', "").split()
                            for index in range(len(words)):
                                texture = mtl.parent / " ".join(words[index:])
                                if texture.is_file():
                                    yield texture
                                    break


def _prepare(record, cache, op, dependencies):
    path = Path(record.mesh_path).expanduser()
    fmt = source_format(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if fmt in {"glb", "gltf"}:
        if record.extra.get("ingest", {}).get("output_glb") == record.mesh_path:
            return record
        return _enrich(record, source_format=fmt, source_mesh=record.mesh_path)

    source_hash = _digest(path)
    files = set(_sidecars(path)) | {path.parent / dep for dep in dependencies}
    identity = {
        "version": 1,
        "path": str(path.absolute()),
        "sha256": source_hash,
        "up_axis": op.config.get("up_axis"),
        "dependencies": {
            str(f.absolute()): _digest(f) if f.is_file() else None for f in sorted(files)
        },
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = cache / f"{key}.glb"
    meta = target.with_suffix(".json")
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
        hit = isinstance(info, dict) and info.get("output_sha256") == _digest(target)
    except (OSError, ValueError):
        hit = False
    if not hit:
        converted = op.process(record.model_copy(update={"mesh_path": str(path.absolute())}))
        info = converted.extra["ingest"]
        if info.get("errors") or not info.get("output_glb"):
            raise ValueError(f"Conversion failed for {path}: {info.get('errors')}")
        glb = Path(info["output_glb"])
        with glb.open("rb") as stream:
            if stream.read(4) != b"glTF":
                raise ValueError("Converter did not write a binary glTF")
        info = {**info, "output_glb": str(target), "output_sha256": _digest(glb)}
        # Both staging and cache are on one filesystem. Never publish partial bytes.
        manifest = glb.with_suffix(".json")
        manifest.write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
        glb.replace(target)
        manifest.replace(meta)
    return _enrich(
        record,
        source_mesh=record.mesh_path,
        source_sha256=source_hash,
        source_format=fmt,
        ingest={
            **info,
            "output_glb": str(target),
            "original_path": record.mesh_path,
            "cache_hit": hit,
        },
        mesh_path=str(target),
        audit=None,
        repair=None,
        render=None,
    )


def auto_ingest(
    asset: AssetRecord | str | Path, cache_dir: str | Path, *, dependencies=(), **config
) -> AssetRecord:
    """Return the prepared record, raising on conversion failure.

    Supply extra dependencies relative to the input for external references
    such as USD layers and nonstandard texture directories.
    """
    record = (
        asset
        if isinstance(asset, AssetRecord)
        else AssetRecord(asset_id=Path(asset).stem, mesh_path=str(asset))
    )
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work, IngestOp(output_dir=work, **config) as op:
        return _prepare(record, cache, op, dependencies)


def auto_ingest_directory(
    directory: str | Path, cache_dir: str | Path, *, dependencies=(), **config
) -> tuple[list[AssetRecord], dict]:
    """Recursively prepare supported files in lexical order with one lazy Blender process."""
    root, cache = Path(directory).resolve(), Path(cache_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if root.is_relative_to(cache):
        raise ValueError("Input directory must be outside the cache")
    cache.mkdir(parents=True, exist_ok=True)
    records, errors = [], []
    formats = Counter()
    statuses = Counter()
    with tempfile.TemporaryDirectory(dir=cache) as work, IngestOp(output_dir=work, **config) as op:
        for path in sorted(root.rglob("*")):
            if path.resolve().is_relative_to(cache) or not path.is_file():
                continue
            try:
                fmt = source_format(path)
            except ValueError:
                continue
            ext = path.suffix[1:].lower()
            formats[ext] += 1
            record = AssetRecord(asset_id=path.relative_to(root).as_posix(), mesh_path=str(path))
            try:
                prepared = _prepare(record, cache, op, dependencies)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append({"original_path": str(path), "format": ext, "error": str(exc)})
                continue
            records.append(prepared)
            if fmt in {"glb", "gltf"}:
                statuses["passthrough"] += 1
            else:
                statuses["cached" if prepared.extra["ingest"]["cache_hit"] else "converted"] += 1
    return records, {
        "total": sum(formats.values()),
        "format_counts": dict(formats),
        "ready": len(records),
        "converted": statuses["converted"],
        "cached": statuses["cached"],
        "passthrough": statuses["passthrough"],
        "failed": len(errors),
        "errors": errors,
    }
