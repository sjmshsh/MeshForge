"""Offline pairing, matched-budget and adversarial release checks."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from meshforge.sequence import paired_eval as ev
from meshforge.sequence.sanitizer_v11 import LICENSES, Audit

BOX = [0, 0, 10, 10]
HIT = {"bbox": BOX, "label": "car", "score": 0.35}


def frame(t):
    return {
        "timestamp_s": t,
        "rgb": np.zeros((12, 14, 3), dtype=np.uint8),
        "label": "vehicle",
        "visible_bbox": BOX,
        "depth": object(),
        "amodal_mask": object(),
    }


def side(start=0.0, n=8):
    return {"t_vis": start, "target_id": "x", "frames": [frame(i / 10) for i in range(n)]}


def predictions(bits):
    return [[HIT] if bit == "1" else [] for bit in bits]


def test_rgb_only_lag_and_confirmation_across_batches(tmp_path):
    class Detector(ev.MockDetector):
        def predict(self, images):
            assert all(type(x) is np.ndarray and x.shape == (12, 14, 3) for x in images)
            return super().predict(images)

    pair = {
        "parent_clip_id": "p",
        "pair_id": "p1",
        "hard_occlusion": True,
        "A": side(0.1),
        "B": side(0.2),
    }
    image = pair["A"]["frames"][0]
    image["rgb_path"] = tmp_path / "rgb.png"
    Image.fromarray(image.pop("rgb")).save(image["rgb_path"])
    # Ignore a pre-onset hit, reset after a miss, and confirm across a batch boundary.
    detector = Detector(predictions("1101100000100111"))
    result = ev.evaluate_pair(pair, detector, batch_size=4)
    assert result["A"]["t_det"] == 0.3
    assert result["B"]["t_det"] == 0.5
    assert result["delta_t_vis"] == pytest.approx(0.1)
    assert result["delta_lag"] == pytest.approx(0.1)
    assert result["A"]["recall_05s"] and result["B"]["recall_05s"]
    image["rgb"] = np.zeros((1, 1, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB"):
        ev.evaluate_pair(pair, detector)


def test_operating_point_distractors_and_duplicate_fp():
    data = {
        "objects": [
            {"track_id": 1, "label": "truck", "visible_bbox": BOX},
            {"track_id": 2, "label": "person", "visible_bbox": [10, 0, 15, 5]},
        ]
    }
    exact = dict(HIT, bbox=[0, 0, 5, 10])
    other = dict(HIT, bbox=[10, 0, 15, 5], label=1)
    preds = [dict(HIT, score=0.349), exact, exact, other, dict(HIT, label=99)]
    assert ev.match_frame(data, preds, 1) == (True, 1)
    assert ev.match_frame(data, [dict(HIT, label="person")], 1) == (False, 1)
    assert ev.match_frame(data, [dict(HIT, bbox=[0, 0, 4.99, 10])], 1) == (False, 1)
    assert ev.match_frame(data, [other], 1) == (False, 0)
    assert ev.match_frame(data, [dict(HIT, score=0.349)], 1) == (False, 0)


def test_recall_censoring_and_strata():
    pairs = [
        {
            "parent_clip_id": str(i // 2),
            "pair_id": str(i),
            "hard_occlusion": i < 2,
            "A": side(),
            "B": side(),
        }
        for i in range(4)
    ]
    yes, late, miss = "00000111", "00000011", "10100001"
    detector = ev.MockDetector(predictions(yes + late + yes + miss + miss + yes + miss + miss))
    result = ev.evaluate_pairs(pairs, detector)
    summary = result["overall"]
    assert summary["counts"] == {"joint": 1, "left_only": 1, "right_only": 1, "both_missed": 1}
    assert summary["left"]["censored"] == summary["right"]["censored"] == 2
    assert summary["right"]["censoring"] == 0.5
    assert summary["delta"]["lag"]["estimate"] == pytest.approx(0.1)
    assert 0 < summary["delta"]["lag"]["valid_replicates"] < 1000
    assert summary["delta"]["recall_05s"]["estimate"] == -0.25
    assert result["hard"]["left"]["recall_05s"] == 1
    assert result["hard"]["right"]["recall_05s"] == 0
    assert result["normal"]["delta"]["lag"]["ci95"] is None
    assert result["pairs"][-1]["delta_lag"] is None
    json.dumps(result, allow_nan=False)


def test_resample_whole_clips_and_weight_false_positives_by_frames():
    a = ev.evaluate_track(side(n=2), ev.MockDetector(predictions("11")))
    b = ev.evaluate_track(side(n=8), ev.MockDetector([[HIT, HIT]] * 8))
    assert b["fp"] == 8
    # Both directions occur within each parent. Resampling individual pairs
    # would give nonzero interval width for the recall contrast.
    missed = ev.evaluate_track(side(n=2), ev.MockDetector([[], []]))
    units = [(str(i), *ab) for i in range(4) for ab in ((a, missed), (missed, b))]
    result = ev.paired_summary(units)
    assert result["parents"] == 4
    assert result["right"]["fp_per_frame"] == 0.8
    assert result["delta"]["recall_05s"]["ci95"] == [0, 0]
    assert result == ev.paired_summary(units)
    assert result["delta"]["lag"]["valid_replicates"] == 0
    assert ev.paired_summary([]) is None


def training_rows():
    train = [
        {
            "parent_clip_id": "c1",
            "split": "train",
            "tier": tier,
            "height_bucket": i % 2,
            "window_bucket": i // 2,
            "distance_m": 12,
            "lateral_offset_m": 0,
            "occlusion": 0.9 if tier == "l2_salvaged" else 0.1,
        }
        for tier in ev.TIERS
        for i in range(6)
    ]
    return train + [
        {"parent_clip_id": "c2", "split": "val"},
        {"parent_clip_id": "c3", "split": "test"},
    ]


@pytest.mark.parametrize("seed", [17, 23, 41])
def test_matched_arms_and_train_only_gap_selection(seed):
    rows = training_rows()
    plan = ev.build_arm_plan(rows, 5, seed)
    for indices in plan.values():
        assert len(indices) == len(set(indices)) == 5
        assert all(rows[i]["split"] == "train" for i in indices)
    a, b, c, d = ([rows[i] for i in plan[arm]] for arm in ev.ARMS)
    assert all(r["tier"] == "original_replay" for r in a)
    assert all(r["tier"] == "pass_clean" for r in b)
    assert any(r["tier"] in ev.TIERS[2:] for r in c)
    assert all(r["tier"] == "l2_salvaged" for r in d)
    assert [(r["height_bucket"], r["window_bucket"]) for r in b] == [
        (r["height_bucket"], r["window_bucket"]) for r in c
    ]
    for row in rows[-2:]:
        row.update(occlusion=-40, distance_m=None, tier="invalid")
    assert plan == ev.build_arm_plan(rows, 5, seed)


def test_parent_split_enforced_before_training():
    clips = [{"parent_clip_id": str(i // 2)} for i in range(40)]
    result = ev.split_by_parent(clips)
    assert result == ev.split_by_parent(clips)
    assert {r["split"] for r in result} == {"train", "val", "test"}
    assert all(a["split"] == b["split"] for a, b in zip(result[::2], result[1::2], strict=True))
    bad = training_rows()
    bad[0]["split"] = "test"
    with pytest.raises(ValueError, match="crosses"):
        ev.build_arm_plan(bad, 2, 1)
    with pytest.raises(ValueError, match="test split"):
        ev.run_comparator(training_rows(), [{"parent_clip_id": "c1"}], None, frame_budget=1)
    with pytest.raises(ValueError, match="three distinct"):
        ev.run_comparator(training_rows(), [], None, frame_budget=1, seeds=(3, 3, 4))


def test_arm_contrasts_pair_by_seed_and_parent():
    pairs = [
        {
            "parent_clip_id": str(i),
            "pair_id": str(i),
            "hard_occlusion": bool(i),
            "A": side(n=2),
            "B": side(n=2),
        }
        for i in range(2)
    ]
    runs = {}
    for i, arm in enumerate(ev.ARMS):
        bits = ("1111" if i % 2 else "0000") * len(pairs)
        runs[arm] = [
            {
                "seed": seed,
                "evaluation": ev.evaluate_pairs(
                    pairs, ev.MockDetector(predictions(bits)), replicates=2
                ),
            }
            for seed in (1, 2, 3)
        ]
    contrasts = ev.compare_arms(runs)
    for key, delta in zip(("B-A", "C-B", "D-C"), (1, -1, 1), strict=True):
        for side_key in ("A", "B"):
            summary = contrasts[key][side_key]["overall"]
            assert (summary["parents"], summary["pairs"]) == (2, 6)
            assert summary["delta"]["recall_05s"]["ci95"] == [delta, delta]
    runs[ev.ARMS[-1]].pop()
    with pytest.raises(ValueError, match="unpaired"):
        ev.compare_arms(runs)


def test_arm_effects_require_four_confirmed_tracks():
    pair = {
        "parent_clip_id": "c",
        "pair_id": "p",
        "hard_occlusion": True,
        "A": side(n=4),
        "B": side(n=4),
    }
    runs = {}
    for arm, bits in zip(ev.ARMS, ("11001100", "11000110", "11000011", "11000000"), strict=True):
        evaluation = ev.evaluate_pairs([pair], ev.MockDetector(predictions(bits)), replicates=2)
        runs[arm] = [{"seed": 7, "evaluation": evaluation}]
    contrasts = ev.compare_arms(runs)
    assert contrasts["C-B"]["effect"]["hard"]["delta_lag"]["ci95"] == pytest.approx([0.1, 0.1])
    assert contrasts["D-C"]["effect"]["overall"]["delta_lag"]["estimate"] is None
    assert contrasts["D-C"]["effect"]["overall"]["delta_recall_05s"]["estimate"] == -1


# Build adversarial values in temporary directories only.
PRIVATE_ADDRESS = ".".join(map(str, (172, 20, 99, 143)))
HOME = Path("/", "Users", "sample", "hidden").as_posix()
PUBLIC = {"rights": {"export_allowed": True, "license_id": "CC0-1.0"}}


def reject(path, reason):
    findings = Audit().scan(path, deep=True)
    assert any(reason in finding for finding in findings), findings
    assert all(PRIVATE_ADDRESS not in f and HOME not in f for f in findings)


@pytest.mark.parametrize(
    "value,reason",
    [
        (".".join(map(str, (10, 2, 11, 8))), "RFC1918"),
        (".".join(map(str, (192, 168, 11, 8))), "RFC1918"),
        (PRIVATE_ADDRESS.replace(".", "%2e"), "RFC1918"),
        *((f"sample.{suffix}", "internal domain") for suffix in ("corp", "internal", "lan")),
        (HOME.replace("/", "\\"), "filesystem path"),
    ],
)
def test_reject_untyped_text(tmp_path, value, reason):
    path = tmp_path / "notes"
    path.write_text(value)
    reject(path, reason)


def test_reject_non_anonymous_tar_owner(tmp_path):
    path = tmp_path / "data.tar"
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo("file")
        info.uname = "operator"
        archive.addfile(info)
    reject(path, "named archive owner")


@pytest.mark.parametrize("place", ["metadata", "field", "schema", "row"])
def test_reject_parquet_leak(tmp_path, place):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    hidden = {b"source": PRIVATE_ADDRESS.encode()}
    field = pa.field(
        PRIVATE_ADDRESS if place == "schema" else "value",
        pa.string(),
        metadata=hidden if place == "field" else None,
    )
    schema = pa.schema([field], metadata=hidden if place == "metadata" else None)
    column = ["ok"] * 1030 + [PRIVATE_ADDRESS if place == "row" else "ok"]
    pq.write_table(
        pa.Table.from_arrays([pa.array(column)], schema=schema),
        path,
        compression="gzip",
        write_statistics=False,
    )
    reject(path, "RFC1918")


@pytest.mark.parametrize("container", ["zip", "tar.gz"])
@pytest.mark.parametrize("place", ["name", "contents", "manifest"])
def test_reject_archive_leaks(tmp_path, container, place):
    path = tmp_path / f"bundle.{container}"
    name = {"name": "assets" + HOME + "/mesh.txt", "contents": "log", "manifest": "assets.jsonl"}[
        place
    ]
    content = PRIVATE_ADDRESS.encode() if place == "contents" else b"{}"
    if container == "zip":
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(name, content)
    else:
        with tarfile.open(path, "w:gz") as archive:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    reject(path, {"name": "filesystem path", "contents": "RFC1918", "manifest": "rights"}[place])


@pytest.mark.parametrize("kind", ["tEXt", "zTXt", "iTXt", "eXIf"])
def test_reject_png_metadata_even_without_denied_strings(tmp_path, kind):
    path = tmp_path / "image.png"
    meta = PngImagePlugin.PngInfo()
    if kind == "iTXt":
        meta.add_itxt("title", "caption")
    elif kind == "eXIf":
        Image.new("RGB", (3, 4)).save(path, exif=b"Exif\0\0sample")
    else:
        meta.add_text("source", HOME if kind == "tEXt" else "caption", zip=kind == "zTXt")
    if kind != "eXIf":
        Image.new("RGB", (3, 4)).save(path, pnginfo=meta)
    reject(path, "disallowed chunk")


def atom(tag, data=b""):
    return struct.pack(">I4s", len(data) + 8, tag) + data


@pytest.mark.parametrize("kind", ["jpg", "mp4", "utf16", "nested", "corrupt", "trailing"])
def test_reject_metadata_binary_and_uninspectable_files(tmp_path, kind):
    path = tmp_path / f"sample.{kind}"
    if kind == "jpg":
        Image.new("RGB", (3, 3)).save(path, exif=b"Exif\0\0sample")
        reject(path, "JPEG")
    elif kind == "mp4":
        path.write_bytes(atom(b"ftyp") + atom(b"moov", atom(b"udta", b"caption")) + atom(b"mdat"))
        reject(path, "MP4")
    elif kind == "utf16":
        path.write_bytes(b"\0" + PRIVATE_ADDRESS.encode("utf-16le"))
        reject(path, "RFC1918")
    elif kind == "nested":
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("log.txt", PRIVATE_ADDRESS)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("child.zip", inner.getvalue())
        reject(path, "RFC1918")
    elif kind == "corrupt":
        path = path.with_suffix(".zip")
        path.write_bytes(b"invalid")
        reject(path, "inspection failed")
    else:
        Image.new("RGB", (1, 1)).save(path, format="PNG")
        path.write_bytes(path.read_bytes() + b"trailing")
        reject(path, "PNG")


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"rights": {"export_allowed": 1, "license_id": "MIT"}},
        {"rights": {"export_allowed": False, "license_id": "Apache-2.0"}},
        {"rights": {"export_allowed": True, "license_id": ""}},
        {"rights": {"export_allowed": True, "license_id": "unknown"}},
        {**PUBLIC, "parents": [{"ancestors": [{"classification": "private_restricted"}]}]},
        {**PUBLIC, "lineage": [{"rights": {"export_allowed": False, "license_id": "MIT"}}]},
    ],
)
def test_reject_invalid_manifest_rows(tmp_path, bad):
    path = tmp_path / "public_manifest.jsonl"
    path.write_text(json.dumps(PUBLIC) + "\n" + json.dumps(bad) + "\n")
    reject(path, "rights")


@pytest.mark.parametrize("place", ["key", "value", "jsonl", "duplicate"])
def test_reject_decoded_keys_values_and_duplicate_keys(tmp_path, place):
    address = PRIVATE_ADDRESS.replace(".", r"\u002e")
    path = tmp_path / ("manifest.jsonl" if place == "jsonl" else "doc.json")
    if place == "duplicate":
        path.write_text('{"a":1,"a":2}')
        reject(path, "inspection failed")
        return
    doc = (
        {PRIVATE_ADDRESS: "ok"}
        if place == "key"
        else {**PUBLIC, "nested": [{"s": PRIVATE_ADDRESS}]}
    )
    path.write_text(json.dumps(doc).replace(PRIVATE_ADDRESS, address))
    reject(path, "RFC1918")


@pytest.mark.parametrize("which", ["author", "message", "diff", "index"])
def test_reject_git_versions_in_clean_checkout(tmp_path, which):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "tester")
    git("config", "user.email", "tester@users.noreply.github.com")
    path = tmp_path / "file"
    path.write_text(PRIVATE_ADDRESS if which in {"diff", "index"} else "ok")
    git("add", "file")
    if which != "index":
        if which == "author":
            git("config", "user.email", "tester" + "@" + "example.org")
        git("commit", "--no-gpg-sign", "-qm", PRIVATE_ADDRESS if which == "message" else "ok")
        if which == "diff":
            git("rm", "file")
            git("commit", "--no-gpg-sign", "-qm", "remove")
    else:
        path.write_text("ok")
    assert Audit().scan(tmp_path) == []
    reject(tmp_path, "email" if which == "author" else "RFC1918")


def test_reject_external_denylist_and_redact_diagnostics(tmp_path):
    denylist = tmp_path / "rules"
    denylist.write_text("# external names\nexampleproject\nre:custom[0-9]+\n")
    path = tmp_path / "payload.txt"
    path.write_text("Custom123 EXAMPLEPROJECT")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "sanitize_check.py"),
            "--root",
            str(path),
            "--deep",
            "--extra-denylist",
            str(denylist),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and "extra denylist" in result.stderr
    assert "Custom123" not in result.stderr
    assert "EXAMPLEPROJECT" not in result.stderr


def test_accept_clean_multiformat_export(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({"column": ["ok"]}), tmp_path / "values.parquet")
    img = Image.new("RGB", (4, 4))
    img.save(tmp_path / "rgb.png", dpi=(72, 72))
    img.save(tmp_path / "rgb.jpg")
    (tmp_path / "track.mp4").write_bytes(atom(b"ftyp") + atom(b"moov") + atom(b"mdat"))
    lines = [json.dumps({"rights": {"export_allowed": True, "license_id": s}}) for s in LICENSES]
    with zipfile.ZipFile(tmp_path / "bundle.zip", "w") as archive:
        archive.writestr("assets.jsonl", "\n".join(lines))
    with tarfile.open(tmp_path / "clean.tar.gz", "w:gz") as archive:
        data = (tmp_path / "rgb.png").read_bytes()
        info = tarfile.TarInfo("image.png")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    assert not Audit().scan(tmp_path, deep=True)
