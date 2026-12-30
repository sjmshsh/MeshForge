"""Geometry pipeline operators. Blender runs out of process and needs only NumPy."""

from __future__ import annotations

import importlib.util
import os
import queue
import shutil
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from meshforge.contracts import AssetRecord, AuditReport
from meshforge.ops.base import BaseOp, register_op
from meshforge.ops.render_pool import (
    BlenderRenderFusedOp,
    _BlenderWorker,
    _request_in_output_dir,
)


def _effective_path(record: AssetRecord) -> str:
    if record.repair and record.repair.repaired_mesh_path:
        return record.repair.repaired_mesh_path
    return record.mesh_path


def _enrich(record: AssetRecord, **fields) -> AssetRecord:
    """Keep metadata compatible with both the original and extended contracts."""
    typed = type(record).model_fields
    updates = {k: v for k, v in fields.items() if k in typed}
    # Older recipes also read the format and bake result from extra.
    extra = {
        **record.extra,
        **{
            k: v
            for k, v in fields.items()
            if k not in typed or k in {"watertight_bake", "source_format"}
        },
    }
    if "mesh_path" in updates and updates["mesh_path"] != record.mesh_path:
        updates.update(sha256=None, file_bytes=None)
        extra.setdefault("source_mesh", record.mesh_path)
        extra.setdefault("source_sha256", record.sha256)
    return record.model_copy(update={**updates, "extra": extra})


class _GeometryWorker(_BlenderWorker):
    """Use the fused worker's line protocol, timeout, reader and process lifecycle."""

    def __init__(self, config: dict, gpu: str | None):
        self.timeout = float(config.get("timeout_sec", 600))
        if self.timeout <= 0:
            raise ValueError("timeout_sec must be positive")
        self.gpu = gpu
        env = os.environ.copy()
        env.pop("MESHFORGE_GPU_PCI_BUS_ID", None)
        env.pop("MESHFORGE_XATLAS_PYTHON", None)
        if importlib.util.find_spec("xatlas") is not None:
            env["MESHFORGE_XATLAS_PYTHON"] = sys.executable
        if gpu:
            env["MESHFORGE_GPU_PCI_BUS_ID"] = gpu
        blender = config.get("blender_path") or env.get("BLENDER_EXECUTABLE")
        self.responses = queue.Queue()
        self.log = deque(maxlen=40)
        self.process = subprocess.Popen(
            [
                str(blender or shutil.which("blender-headless") or "blender"),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--threads",
                str(int(config.get("blender_threads", 4))),
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name("ingest.py")),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        self.reader = threading.Thread(target=self._read_output, daemon=True)
        self.reader.start()


class GeometryPool(BlenderRenderFusedOp):
    """One persistent process per GPU slot, or CPU threads for ingest and inspection."""

    mode: str

    def _job(self, record: AssetRecord) -> dict:
        thread = threading.get_ident()
        worker = self._workers.get(thread)
        if worker is None:
            gpu = self._slots.get_nowait()
            try:
                worker = _GeometryWorker(self.config, gpu)
            except BaseException:
                self._slots.put(gpu)
                raise
            self._workers[thread] = worker
        try:
            config = self.config.copy()
            for key in ("front_axis", "expected_front_axis"):
                if record.extra.get(key):
                    config.setdefault(key, record.extra[key])
            if self.mode != "gbuffer":
                config["output_dir"] = Path(config.get("output_dir", "outputs")) / self.mode
            result = _request_in_output_dir(worker, record, config, self.mode)
        except BaseException:
            self._stop_worker(thread, worker)
            raise
        if self.config.get("cold_start"):
            self._stop_worker(thread, worker)
        return result


@register_op("mesh_ingest")
class IngestOp(GeometryPool):
    mode = "ingest"

    def __init__(self, **config):
        super().__init__(**{**config, "backend": "CPU"})

    def _process(self, record):
        result = self._job(record)
        changes = {}
        if result["output_glb"]:
            changes.update(mesh_path=result["output_glb"], audit=None, repair=None, render=None)
        if result["input_format"]:
            changes["source_format"] = result["input_format"]
        return _enrich(record, ingest=result, **changes)


@register_op("mesh_audit_v1")
class AuditV1Op(GeometryPool):
    mode = "audit"

    def __init__(self, **config):
        super().__init__(**{**config, "backend": "CPU"})

    def _process(self, record):
        mesh = record.model_copy(update={"mesh_path": _effective_path(record)})
        result = self._job(mesh)
        return _enrich(
            record, audit=AuditReport.model_validate(result["audit"]), audit_v1=result["audit_v1"]
        )


@register_op("watertight_bake")
class WatertightBakeOp(GeometryPool):
    mode = "bake"

    def _process(self, record):
        mesh = record.model_copy(update={"mesh_path": _effective_path(record)})
        result = self._job(mesh)
        changes = {}
        # Keep the original path usable when the quality gate rejects the candidate.
        if result["status"] == "passed":
            changes.update(
                mesh_path=result["output_glb"],
                repair=None,
                render=None,
                audit=AuditReport.model_validate(result["post_audit"]),
                audit_v1=result["post_audit_v1"],
            )
        return _enrich(record, watertight_bake=result, **changes)


@register_op("repr_export")
class ReprExportOp(BaseOp):
    def process(self, record):
        import re
        import tempfile

        from .repr_export import export_representations

        config = self.config.copy()
        root = Path(config.pop("output_dir", "outputs")) / "repr"
        root.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", record.asset_id)[:64]
        directory = Path(tempfile.mkdtemp(dir=root.resolve(), prefix=f"{slug}-"))
        try:
            result = export_representations(_effective_path(record), directory, **config)
        except BaseException:
            shutil.rmtree(directory)
            raise
        paths = {key: value for key, value in result.items() if key.endswith("_npz")}
        return _enrich(record, repr_paths=paths, representation=result)
