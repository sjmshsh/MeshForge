"""Fetch unprocessed CC-BY/CC0 GLBs from the public Objaverse 1.0 release."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import logging
import os
import random
import re
import shutil
import struct
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from meshforge.contracts import AssetRecord

LOG = logging.getLogger(__name__)
REPOSITORY = "allenai/objaverse"
OFFICIAL_ENDPOINT = "https://huggingface.co"
GLB_PATH = re.compile(r"glbs/(\d{3}-\d{3})/([\da-f]{32})\.glb")
LICENSES = {
    "by": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc0": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
}


def _dataset_url(endpoint: str, name: str) -> str:
    return f"{endpoint}/datasets/{REPOSITORY}/resolve/main/{quote(name)}"


def _download(
    url: str, destination: Path, check: Callable[[Path], object], max_bytes: int | None = None
) -> None:
    """Publish only a complete, validated download."""
    for attempt in range(3):
        temporary = None
        try:
            request = Request(url, headers={"User-Agent": "MeshForge/0.1"})
            with (
                urlopen(request, timeout=30) as response,
                tempfile.NamedTemporaryFile(
                    dir=destination.parent, prefix=f".{destination.name}.", delete=False
                ) as stream,
            ):
                temporary = Path(stream.name)
                length = response.headers.get("Content-Length")
                if max_bytes is None:
                    shutil.copyfileobj(response, stream)
                else:
                    if length is not None and int(length) > max_bytes:
                        raise ValueError(f"file exceeds {max_bytes} bytes")
                    remaining = max_bytes
                    while chunk := response.read(min(1024 * 1024, remaining + 1)):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError(f"file exceeds {max_bytes} bytes")
                        stream.write(chunk)
                if length is not None and int(length) != stream.tell():
                    raise OSError("incomplete response")
            check(temporary)
            temporary.replace(destination)
            return
        except (OSError, EOFError, HTTPException) as error:
            permanent = isinstance(error, HTTPError) and error.code in {400, 401, 403, 404, 410}
            if permanent or attempt == 2:
                raise
            time.sleep(0.5 * 2**attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class CatalogFormatError(ValueError):
    """The upstream catalog did not contain its expected JSON mapping."""


def _read_catalog(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise CatalogFormatError(f"expected a JSON object in {path}")
    return data


def _catalog(endpoint: str, cache: Path, name: str) -> dict:
    path = cache / Path(name).name
    if path.exists():
        try:
            return _read_catalog(path)
        except (OSError, EOFError, ValueError):
            LOG.warning("Refreshing invalid metadata cache %s", path)
    _download(_dataset_url(endpoint, name), path, _read_catalog)
    return _read_catalog(path)


def _check_glb(path: Path) -> None:
    # Framing is checked without cleaning or interpreting mesh geometry.
    with path.open("rb") as stream:
        header = stream.read(12)
    if len(header) != 12:
        raise ValueError("missing GLB header")
    magic, version, size = struct.unpack("<4sII", header)
    if magic != b"glTF" or version != 2 or size < 20 or size != path.stat().st_size:
        raise ValueError("invalid GLB framing")


def _asset(uid: str, object_path: str, metadata: dict, mesh_path: Path) -> AssetRecord:
    license_name, license_url = LICENSES[metadata["license"]]
    creator = metadata.get("user") or {}
    return AssetRecord(
        asset_id=uid,
        mesh_path=str(mesh_path),
        license=license_name,
        tags=[tag["name"] for tag in metadata.get("tags") or [] if tag.get("name")],
        extra={
            "dataset": REPOSITORY,
            "dataset_license": "ODC-BY-1.0",
            "license_url": license_url,
            "source_url": metadata.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}",
            "download_url": _dataset_url(OFFICIAL_ENDPOINT, object_path),
            "title": metadata.get("name"),
            "creator": creator.get("displayName") or creator.get("username"),
            "creator_url": creator.get("profileUrl"),
        },
    )


def _publish_manifest(path: Path, records: dict[str, AssetRecord]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".manifest.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for record in records.values():
                stream.write(record.model_dump_json() + "\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def fetch_objaverse(
    output_dir: Path,
    count: int = 500,
    *,
    workers: int = 12,
    seed: int = 42,
    endpoint: str | None = None,
    max_bytes: int | None = None,
) -> Path:
    """Download at least count assets, resuming verified entries from manifest.jsonl."""
    if count < 1 or workers < 1 or (max_bytes is not None and max_bytes < 20):
        raise ValueError("count and workers must be positive and max_bytes must be at least 20")
    endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or OFFICIAL_ENDPOINT).rstrip("/")
    if urlsplit(endpoint).scheme not in {"https", "http"}:
        raise ValueError("endpoint must be an HTTP(S) URL")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".fetch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another Objaverse import is running in {output_dir}") from error
        return _fetch(output_dir, count, workers, seed, endpoint, max_bytes)


def _fetch(
    output_dir: Path, count: int, workers: int, seed: int, endpoint: str, max_bytes: int | None
) -> Path:
    objects = output_dir / "glbs"
    cache = output_dir / ".metadata"
    objects.mkdir(parents=True, exist_ok=True)
    cache.mkdir(exist_ok=True)
    manifest = output_dir / "manifest.jsonl"
    records: dict[str, AssetRecord] = {}
    if manifest.exists():
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                record = AssetRecord.model_validate_json(line)
                if not re.fullmatch(r"[\da-f]{32}", record.asset_id):
                    continue
                path = objects / f"{record.asset_id}.glb"
                try:
                    _check_glb(path)
                except (OSError, ValueError):
                    continue
                if record.license in {name for name, _ in LICENSES.values()}:
                    records[record.asset_id] = record.model_copy(update={"mesh_path": str(path)})
        _publish_manifest(manifest, records)
    if len(records) >= count:
        return manifest

    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for uid, object_path in _catalog(endpoint, cache, "object-paths.json.gz").items():
        match = GLB_PATH.fullmatch(object_path)
        if match and match[2] == uid:
            groups[match[1]].append((uid, object_path))

    def fetch(candidate: tuple[str, str, dict]) -> AssetRecord | None:
        uid, object_path, metadata = candidate
        destination = objects / f"{uid}.glb"
        try:
            try:
                _check_glb(destination)
            except (OSError, ValueError):
                _download(_dataset_url(endpoint, object_path), destination, _check_glb, max_bytes)
            return _asset(uid, object_path, metadata, destination)
        except (OSError, EOFError, HTTPException, ValueError) as error:
            LOG.warning("Skipping GLB %s (%s)", uid, error)
            return None

    rng = random.Random(seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    candidates_per_group = max(workers, (count + 3) // 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in group_ids:
            try:
                metadata = _catalog(endpoint, cache, f"metadata/{group}.json.gz")
            except (OSError, EOFError, HTTPException, ValueError) as error:
                LOG.warning("Skipping catalog %s (%s)", group, error)
                continue
            candidates = [
                (uid, path, metadata[uid])
                for uid, path in sorted(groups[group])
                if uid not in records and metadata.get(uid, {}).get("license") in LICENSES
            ]
            rng.shuffle(candidates)
            pending = iter(candidates[:candidates_per_group])
            while batch := list(islice(pending, min(workers * 2, count - len(records)))):
                for record in pool.map(fetch, batch):
                    if record is not None:
                        records[record.asset_id] = record
                _publish_manifest(manifest, records)
                LOG.info("Verified %d/%d GLBs", len(records), count)
            if len(records) >= count:
                return manifest
    raise RuntimeError(f"Verified {len(records)} of {count} requested GLBs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--endpoint", help="Hugging Face endpoint (defaults to HF_ENDPOINT)")
    parser.add_argument("--max-mib", type=int, help="Optional per-download size limit in MiB")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        path = fetch_objaverse(
            args.output_dir,
            args.count,
            workers=args.workers,
            seed=args.seed,
            endpoint=args.endpoint,
            max_bytes=args.max_mib * 1024**2 if args.max_mib is not None else None,
        )
    except (OSError, EOFError, RuntimeError, ValueError) as error:
        LOG.error("%s", error)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
