"""Persistent Blender process pool with one serial request stream per worker."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from typing_extensions import Self

from meshforge.contracts import AssetRecord, RenderBundle, RepairResult, SalvageTier
from meshforge.ops.base import BaseOp, register_op

_WORKER = Path(__file__).with_name("_blender_fused_worker.py")
_RESULT_PREFIX = "MESHFORGE_RESULT "


class _BlenderWorker:
    def __init__(self, config: dict[str, Any], gpu: str | None) -> None:
        self.gpu = gpu
        self.timeout = float(config.get("timeout_sec", 600))
        if self.timeout <= 0:
            raise ValueError("timeout_sec must be positive")
        executable = config.get("blender_path") or os.environ.get("BLENDER_EXECUTABLE", "blender")
        args = [
            str(executable),
            "--background",
            "--factory-startup",
            "--threads",
            str(int(config.get("blender_threads", 4))),
            "--python",
            str(_WORKER),
        ]
        env = os.environ.copy()
        if gpu is not None:
            # OptiX device enumeration does not consistently honor CUDA_VISIBLE_DEVICES
            # across Blender versions. CUDA and OptiX both select by PCI bus ID below.
            env["MESHFORGE_GPU_PCI_BUS_ID"] = gpu
        else:
            env.pop("MESHFORGE_GPU_PCI_BUS_ID", None)
        self.responses: queue.Queue[str | None] = queue.Queue()
        self.log: deque[str] = deque(maxlen=30)
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        self.reader = threading.Thread(target=self._read_output, daemon=True)
        self.reader.start()

    def _read_output(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith(_RESULT_PREFIX):
                self.responses.put(line[len(_RESULT_PREFIX) :])
            else:
                self.log.append(line.rstrip())
        self.responses.put(None)

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
            line = self.responses.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.process.kill()
            self.process.wait()
            raise RuntimeError(f"Blender request timed out.\n{self.diagnostics()}") from exc
        except BrokenPipeError as exc:
            raise RuntimeError(f"Blender request interrupted.\n{self.diagnostics()}") from exc
        if line is None:
            raise RuntimeError(f"Blender exited before returning a result.\n{self.diagnostics()}")
        result = json.loads(line)
        if "worker_error" in result:
            raise RuntimeError(f"Blender job failed.\n{result['worker_error']}")
        return result

    def diagnostics(self) -> str:
        return "\n".join(self.log.copy())

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=5)
        self.process.stdout.close()


def _gpu_slots(config: dict[str, Any]) -> list[str | None]:
    workers_per_gpu = int(config.get("workers_per_gpu", 1))
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be positive")
    if str(config.get("backend", "OPTIX")).upper() == "CPU":
        return [None] * workers_per_gpu

    # Honor the CUDA visibility mask when the caller has already selected devices.
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    devices = [tuple(field.strip() for field in row.split(",")) for row in inventory.splitlines()]
    selection = config.get("gpu_ids")
    if selection is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        selection = visible.split(",") if visible is not None else [row[0] for row in devices]
    if isinstance(selection, (str, int)):
        selection = str(selection).split(",")
    by_id = {
        key.lower(): pci
        for index, uuid, pci in devices
        for key in (index, uuid, pci, pci.removeprefix("0000"))
    }
    try:
        selected = [by_id[str(key).strip().lower()] for key in selection]
    except KeyError as exc:
        raise ValueError(f"Unknown or unavailable GPU: {exc.args[0]}") from exc
    count = int(config.get("num_gpus", 1))
    if count < 1 or len(set(selected)) < count:
        raise ValueError(f"Requested {count} GPUs with {len(set(selected))} GPUs available")
    return list(dict.fromkeys(selected))[:count] * workers_per_gpu


def _make_request(
    record: AssetRecord, config: dict[str, Any], mode: str, output: str | None
) -> dict[str, Any]:
    options = dict(config)
    # Convert paths before serializing and before Blender changes process state.
    if options.get("hdri_path"):
        options["hdri_path"] = str(Path(options["hdri_path"]).resolve())
    options = {
        key: value
        for key, value in options.items()
        if key not in {"blender_path", "gpu_ids", "output_dir"}
    }
    if record.extra.get("expected_up_axis") is not None:
        options.setdefault("expected_up_axis", record.extra["expected_up_axis"])
    return {
        "mode": mode,
        "mesh_path": str(Path(record.mesh_path).resolve()),
        "output_dir": output,
        "config": options,
    }


def _request_in_output_dir(
    worker: _BlenderWorker, record: AssetRecord, config: dict[str, Any], mode: str
) -> dict[str, Any]:
    if mode == "audit":
        return worker.request(_make_request(record, config, mode, None))
    root = Path(config.get("output_dir", "outputs")) / ("repair" if mode == "repair" else "render")
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", record.asset_id)[:64] or "asset"
    output = tempfile.mkdtemp(prefix=f"{slug}-", dir=root.resolve())
    try:
        result = worker.request(_make_request(record, config, mode, output))
    except BaseException:
        shutil.rmtree(output)
        raise
    if not any(Path(output).iterdir()):
        Path(output).rmdir()
    return result


def run_blender_job(record: AssetRecord, config: dict[str, Any], *, mode: str) -> dict[str, Any]:
    """Use the worker protocol for a standalone L0 or L1 job."""
    worker = _BlenderWorker(config, os.environ.get("MESHFORGE_GPU_PCI_BUS_ID"))
    try:
        return _request_in_output_dir(worker, record, config, mode)
    finally:
        worker.close()


@register_op("blender_render_fused")
class BlenderRenderFusedOp(BaseOp):
    """Audit, repair, export and render with one import per asset.

    Use the operator as a context manager or call close() when the pipeline is
    done. cold_start=True runs identical jobs with one process per asset.
    """

    supports_blender_fusion = True

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self._slots: queue.Queue[str | None] = queue.Queue()
        self._workers: dict[int, _BlenderWorker] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _start(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._closed:
                raise RuntimeError("Blender pool is closed")
            if self._executor is None:
                devices = _gpu_slots(self.config)
                for gpu in devices:
                    self._slots.put(gpu)
                self._executor = ThreadPoolExecutor(
                    max_workers=len(devices), thread_name_prefix="meshforge-blender"
                )
            return self._executor

    def _process(self, record: AssetRecord) -> AssetRecord:
        if record.repair and record.repair.tier_applied == SalvageTier.DISCARDED:
            return record.model_copy(update={"render": None})
        thread = threading.get_ident()
        worker = self._workers.get(thread)
        if worker is None:
            gpu = self._slots.get_nowait()
            try:
                worker = _BlenderWorker(self.config, gpu)
            except BaseException:
                self._slots.put(gpu)
                raise
            self._workers[thread] = worker

        try:
            if record.repair is None:
                result = _request_in_output_dir(worker, record, self.config, "fused")
            else:
                # A non-fused recipe has already run L1 using its own settings.
                mesh_path = record.repair.repaired_mesh_path or record.mesh_path
                repaired = record.model_copy(update={"mesh_path": mesh_path})
                result = _request_in_output_dir(worker, repaired, self.config, "render")
        except BaseException:
            # Recycle a dead, timed-out or failed process before the next request.
            self._stop_worker(thread, worker)
            raise
        if self.config.get("cold_start", False):
            self._stop_worker(thread, worker)
        render = RenderBundle.model_validate(result["render"]) if result.get("render") else None
        if record.repair is not None:
            return record.model_copy(update={"render": render})
        repair = RepairResult.model_validate(result["repair"])
        return record.model_copy(
            update={"audit": repair.post_audit, "repair": repair, "render": render}
        )

    def _stop_worker(self, thread: int, worker: _BlenderWorker) -> None:
        try:
            worker.close()
        finally:
            del self._workers[thread]
            self._slots.put(worker.gpu)

    def process(self, record: AssetRecord) -> AssetRecord:
        return self._start().submit(self._process, record).result()

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        return list(self._start().map(self._process, records)) if records else []

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._executor is not None:
                self._executor.shutdown()
            for worker in self._workers.values():
                worker.close()
            self._workers.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
