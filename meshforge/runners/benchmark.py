"""Paired Sim2Real tiers and replayable frozen feature measurements."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from meshforge.ops.render_pool import _gpu_slots
from meshforge.recipe import read_manifest
from meshforge.runners.prod_v1 import save
from meshforge.synth.sim2real import VisionEncoder, cmmd, dinov2_fid, render_tiers


class TierProcessor:
    def __init__(self, options):
        self.settings = options.get("render", {})
        self.root = Path(options["output_dir"])
        self.lights = [
            Path(json.loads(line)["hdri_path"])
            for line in Path(options["hdri_manifest"]).read_text().splitlines()
            if line.strip()
        ]
        if len(self.lights) < 2:
            raise ValueError("supply at least two HDRIs for paired rendering")

    def __call__(self, record):
        key = hashlib.sha256(record.asset_id.encode()).hexdigest()
        seed = int(key[:8], 16)
        gpu = _gpu_slots(self.settings)[0]
        if gpu:
            os.environ["MESHFORGE_GPU_PCI_BUS_ID"] = gpu
        n = seed % len(self.lights)
        mesh = (record.repair and record.repair.repaired_mesh_path) or record.mesh_path
        paths = render_tiers(
            [Path(mesh)],
            self.lights[n:] + self.lights[:n],
            self.root / "images" / key,
            seed=seed,
            **self.settings,
        )
        record.extra["tier_paths"] = [str(level[0]) for level in paths]
        record.extra["tier_hdri"] = str(self.lights[n])
        return record


def evaluate(config):
    root = Path(config["root"])
    stage = root / "sim2real"
    options = config["sim2real"]
    model = options["encoders"]
    synth = read_manifest(stage / "report.jsonl")
    real = read_manifest(options["reference"])
    expected = read_manifest(options["manifest"])
    if {r.asset_id for r in synth} != {r.asset_id for r in expected}:
        raise ValueError("recover missing tier renders before evaluation")
    if {r.asset_id for r in synth} & {r.asset_id for r in real}:
        raise ValueError("overlapping benchmark populations")
    view = options["options"]["render"].get("view", 0)
    tiers = [[r.extra["tier_paths"][i] for r in synth] for i in range(3)]
    refs = [r.render.rgb_paths[view] for r in real]
    paths = [str(Path(p).resolve()) for group in [*tiers, refs] for p in group]
    if len(paths) != len(set(paths)):
        raise ValueError("repeated or overlapping reference images")
    datasets = [*tiers, refs]
    features = {}
    for key in ("dinov2", "siglip"):
        encoder = VisionEncoder(model[key], siglip=key == "siglip")
        vectors = [encoder(group) for group in datasets]
        features[key] = vectors
        for i, values in enumerate(vectors):
            np.save(stage / f"{key}-{i}.npy", values, allow_pickle=False)
        del encoder
    dino, siglip = features["dinov2"], features["siglip"]
    result = {
        "synthetic_count": len(synth),
        "real_count": len(real),
        "view": view,
        "synthetic_ids": [r.asset_id for r in synth],
        "real_ids": [r.asset_id for r in real],
        "tiers": [
            {
                "tier": i,
                "dinov2_fid": dinov2_fid(dino[i], dino[3]),
                "cmmd": cmmd(siglip[i], siglip[3]),
            }
            for i in range(3)
        ],
    }
    save(root / "sim2real_v1_metrics.json", result)
    return result
