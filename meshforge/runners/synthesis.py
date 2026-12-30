"""Local model adapters for isolated per-rank production jobs."""

from __future__ import annotations

import os
import re
from functools import cached_property
from pathlib import Path

from meshforge.contracts import AssetRecord, AssetSource
from meshforge.ops.render_pool import _gpu_slots
from meshforge.synth import (
    AgentL2Surgery,
    AgentPCG,
    BlenderSandbox,
    BootstrapFunnel,
    HFChat,
    Hunyuan3DGenerator,
    SiglipFidelity,
    VisionEncoder,
)


class SynthesisProcessor:
    """Reuse the rank's models. Generated code always runs through BlenderSandbox."""

    def __init__(self, kind, options):
        self.kind = kind
        self.options = options
        self.render = options.get("render", {})

    @cached_property
    def generator(self):
        return Hunyuan3DGenerator(**self.options["generator"])

    @cached_property
    def funnel(self):
        model = self.options["siglip"]
        return BootstrapFunnel(
            VisionEncoder(model, siglip=True),
            prompt_fidelity=SiglipFidelity(model),
            **self.options.get("gate", {}),
        )

    @cached_property
    def agent(self):
        coder = HFChat(**self.options["coder"])
        judge = HFChat(**self.options["judge"], vision=True)
        sandbox = BlenderSandbox(**self.options["sandbox"])
        if self.kind == "l2":
            return AgentL2Surgery(
                coder,
                judge,
                sandbox,
                fidelity=SiglipFidelity(self.options["siglip"]),
                max_objects=self.options.get("max_objects"),
            )
        return AgentPCG(coder, judge, sandbox, rounds=2)

    def __call__(self, record: AssetRecord):
        import torch

        if not re.fullmatch(r"[A-Za-z0-9_-]+", record.asset_id):
            raise ValueError("expected a simple output directory name")
        folder = Path(self.options["output_dir"]) / "artifacts" / record.asset_id
        gpu = _gpu_slots(self.render)[0]
        if gpu:
            os.environ["MESHFORGE_GPU_PCI_BUS_ID"] = gpu
        if self.kind == "l2":
            return self.agent.repair(
                record, folder, prompt=record.extra.get("subject"), render_config=self.render
            )
        if self.kind == "purify":
            return self.funnel.purify(record, folder, render_config=self.render)
        prompt = record.extra["prompt"]
        seed = int(record.extra["seed"])
        torch.manual_seed(seed)
        if self.kind == "pcg":
            result = self.agent.generate(prompt, folder, render_config=self.render)
            result.source = AssetSource.AGENT_PCG
        elif self.kind == "bootstrap":
            result = self.generator.generate(prompt, folder, seed=seed)
            result.source = AssetSource.GEN3D_BOOTSTRAP
        else:
            raise ValueError(f"Unknown synthesis stage: {self.kind}")
        result.dataset_source = result.source.value
        result.category_hint = record.category_hint
        result.extra.update(seed=seed)
        return result
