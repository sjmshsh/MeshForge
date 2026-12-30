"""Release artifact and privacy regression tests using generated inputs."""

import io
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest
import yaml
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageStat
from PIL.PngImagePlugin import PngInfo

from meshforge.data.hf_export import export_hf_dataset
from scripts.generate_charts import FIGURES, generate_charts


def _image(path, color, private_path):
    image = Image.new("RGB", (80, 60), color)
    ImageDraw.Draw(image).ellipse((12, 8, 62, 53), fill="#503068")
    info = PngInfo()
    info.add_text("source", private_path)
    image.save(path, pnginfo=info)


def _records(tmp_path):
    root = tmp_path / "approved"
    root.mkdir()
    private = tmp_path / "local-render.png"
    _image(private, "#f3c012", str(private))
    _image(root / "front.png", "#177e89", str(private))
    _image(root / "rear.png", "#e9c46a", str(private))
    _image(root / "comparison.png", "#5175a3", str(private))
    (root / "outside.png").symlink_to(private)

    clean = {
        "asset_id": str(private),
        "mesh_path": str(private),
        "license": "cc0-1.0",
        "render": {
            "output_dir": str(root),
            "rgb_paths": ["front.png", str(root / "rear.png"), str(private), "outside.png",
                          "../local-render.png", "missing.png"],
            "cameras_json_path": str(private),
        },
        "annotation": {
            "short_caption": "A painted object.",
            "detailed_caption": f"Read from {private}",
            "category": "object",
        },
        "extra": {"folder": str(root), "creator": str(private), "source_url": private.as_uri()},
    }
    l2 = {
        **clean, "asset_id": "repaired", "source": "real_salvaged", "license": "CC-BY-4.0",
        "render": {"output_dir": str(root), "rgb_paths": ["rear.png"]},
        "repair": {
            "tier_applied": "l2_salvaged", "salvage_success": True,
            "patch_script_path": str(private),
        },
        "extra": {
            "source_url": f"https://sketchfab.com/3d-models/sample-{'a' * 32}",
            "creator": "Sample Studio", "title": "Sample object",
            "l2_salvage": {"comparison": str(root / "comparison.png"), "log": str(private)},
        },
    }
    rows = [
        clean, l2,
        {**clean, "asset_id": "restricted-license", "license": "CC-BY-NC-4.0"},
        {**clean, "asset_id": "non-cc", "license": "All rights reserved"},
        {**clean, "asset_id": "private", "private": True},
        {**clean, "asset_id": "private-attribution", "license": "CC-BY-4.0"},
        {**clean, "asset_id": "rejected", "score": {"accepted": False}},
        {**clean, "asset_id": "outside-root",
         "render": {"output_dir": str(root), "rgb_paths": ["outside.png"]}},
    ]
    manifest = tmp_path / "final_records.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return manifest, root, private


def test_parquet_export_strips_private_paths_and_embeds_images(tmp_path):
    manifest, root, private = _records(tmp_path)
    output = tmp_path / "dataset"
    counts = export_hf_dataset(manifest, output, render_root=root, rows_per_shard=1, preview_limit=1)
    assert counts == {
        "exported": 2, "CC0-1.0": 1, "CC-BY-4.0": 1, "skipped_license": 2,
        "skipped_private": 1, "skipped_attribution": 1, "skipped_rejected": 1, "skipped_render": 1,
    }
    shards = sorted((output / "data").glob("*.parquet"))
    assert len(shards) == 2
    clean, l2 = [pq.read_table(shard).to_pylist()[0] for shard in shards]
    assert clean["caption"] == "A painted object."
    assert clean["creator"] is clean["source_url"] is clean["detailed_caption"] is None
    assert l2["creator"] == "Sample Studio"
    assert l2["changes"] == "Mesh repaired and rendered by MeshForge."
    assert len(clean["views"]) == 2
    for row in (clean, l2):
        assert len(row["asset_id"]) == 64
        assert str(tmp_path) not in repr(row)
        for view in row["views"]:
            relative = PurePosixPath(view["path"])
            assert not relative.is_absolute() and ".." not in relative.parts
            assert relative.parts[1] == row["asset_id"]
            with Image.open(io.BytesIO(view["bytes"])) as image:
                assert image.size == (80, 60)
                assert image.info == {}

    card = (output / "README.md").read_text(encoding="utf-8")
    metadata = yaml.safe_load(card.split("---")[1])
    assert metadata["license"] == "other"
    assert metadata["configs"][0]["data_files"] == [
        {"split": "train", "path": "data/train-*.parquet"}
    ]
    assert str(tmp_path) not in card
    with ZipFile(output / "previews.zip") as previews:
        attribution = json.loads(previews.read("attribution.json"))
        assert len(attribution) == 1
        assert attribution[0]["source_url"] == l2["source_url"]
        preview_name = attribution[0]["preview"]
        assert preview_name.startswith("before-after/")
        with Image.open(io.BytesIO(previews.read(preview_name))) as image:
            assert image.info == {}
            assert image.getpixel((0, 0)) == (81, 117, 163, 255)
        assert str(private).encode() not in previews.read("attribution.json")
    dataset = load_dataset(
        str(output), split="train", cache_dir=str(tmp_path / "cache"),
    )
    assert isinstance(dataset.features["views"].feature, HFImage)
    assert dataset[0]["views"][1].size == (80, 60)


def test_export_preserves_existing_output_and_cleans_up_incomplete_release(tmp_path):
    manifest, root, _ = _records(tmp_path)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="new output directory"):
        export_hf_dataset(manifest, existing, render_root=root)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("{incomplete}\n")
    output = tmp_path / "dataset"
    with pytest.raises(ValueError, match="Invalid asset record on line 9"):
        export_hf_dataset(manifest, output, render_root=root, rows_per_shard=1)
    assert not output.exists()
    assert not list(tmp_path.glob(".hf-export-*"))


def _chart_inputs(tmp_path):
    prod = {
        "status": "mock",
        "throughput": {"cold_start_assets_per_hour": 280, "fused_assets_per_hour": 760},
        "salvage": {"audited": 1000, "l0_retained": 510, "l1_salvaged": 192,
                    "l2_salvaged": 75, "gap_synth": 96},
    }
    ablation = {
        "status": "mock",
        "metrics": {"geometry": {"label": "Chamfer distance", "better": "lower"},
                    "retrieval": {"label": "Recall@5 (%)", "better": "higher"}},
        "groups": {"raw": {"geometry": 0.04, "retrieval": 55.1},
                   "drop_only": {"geometry": 0.037, "retrieval": 57.8},
                   "curated_salvaged": {"geometry": 0.027, "retrieval": 63.2},
                   "meshforge_full": {"geometry": 0.024, "retrieval": 69.8}},
    }
    prod_path, ablation_path = tmp_path / "prod_metrics.json", tmp_path / "ablation_results.json"
    for path, data in ((prod_path, prod), (ablation_path, ablation)):
        path.write_text(json.dumps(data), encoding="utf-8")
    return prod_path, ablation_path


def test_chart_cli_renders_three_nonempty_pngs(tmp_path):
    prod, ablation = _chart_inputs(tmp_path)
    output = tmp_path / "docs" / "assets"
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate_charts.py"
    subprocess.run(
        [sys.executable, str(script), "--prod-metrics", str(prod), "--ablation-results",
         str(ablation), "--output-dir", str(output)],
        check=True,
    )
    assert {path.name for path in output.iterdir()} == set(FIGURES)
    for name in FIGURES:
        with Image.open(output / name) as image:
            assert image.format == "PNG"
            assert image.width >= 1200 and image.height >= 750
            histogram = image.convert("L").histogram()
            assert sum(histogram[:245]) / (image.width * image.height) > 0.005
            assert ImageStat.Stat(image.convert("RGB")).stddev[0] > 10


def test_chart_rejects_invalid_funnel_without_writing_pngs(tmp_path):
    prod, ablation = _chart_inputs(tmp_path)
    data = json.loads(prod.read_text(encoding="utf-8"))
    data["salvage"]["l2_salvaged"] = data["salvage"]["audited"]
    prod.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "charts"
    with pytest.raises(ValueError, match="at most one tier per input"):
        generate_charts(prod, ablation, output)
    assert not output.exists()


def test_charts_accept_native_production_and_ablation_reports(tmp_path):
    prod, ablation = _chart_inputs(tmp_path)
    stage = {"assets": 4, "gpus": 1, "rendered_per_hour": 300}
    prod.write_text(json.dumps({"status": "mock", "stages": {"a": stage},
                                "l0": {"audited": 4}}), encoding="utf-8")
    records = [
        {"asset_id": "clean", "audit": {"recommended_tier": "pass_clean"}},
        {"asset_id": "l1", "repair": {"tier_applied": "l1_fixed"}},
        {"asset_id": "l2", "repair": {"tier_applied": "l2_salvaged"}},
        {"asset_id": "synth", "source": "gap_synth"},
    ]
    with (tmp_path / "final_records.jsonl").open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps({**record, "score": {"accepted": True}}) + "\n")
    cold = tmp_path / "cold_start.json"
    cold.write_text(json.dumps({"stages": {"a": {**stage, "rendered_per_hour": 100}}}),
                    encoding="utf-8")
    groups = json.loads(ablation.read_text(encoding="utf-8"))["groups"]
    report = {"schema_version": 1, "status": "mock", "groups": {}}
    for key, metrics in groups.items():
        report["groups"][key] = {
            "geometry": {"overall": {"depth_absrel": metrics["geometry"],
                                     "normal_mean_angular_error_deg": metrics["geometry"] * 500}},
            "retrieval": {"text_to_3d_r1": metrics["retrieval"] / 100,
                          "3d_to_text_r1": metrics["retrieval"] / 110},
        }
    ablation.write_text(json.dumps(report), encoding="utf-8")
    paired = generate_charts(prod, ablation, tmp_path / "figures", cold_start_path=cold)
    unpaired = generate_charts(prod, ablation, tmp_path / "unpaired")
    assert paired[0].read_bytes() != unpaired[0].read_bytes()
    assert paired[1].read_bytes() == unpaired[1].read_bytes()
    assert paired[-1].name == FIGURES[-1]
    with Image.open(paired[-1]) as image:
        assert image.height > 1600
