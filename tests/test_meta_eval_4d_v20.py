"""CPU invariants for the paired 4D experiment. No models or downloads required."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from meshforge.dynamic4d import meta_eval_4d as m


def test_plan_and_joint_rigidity():
    assert len(m.CONDITIONS) == len(set(m.CONDITIONS)) == 22
    assert len(m.DEFECTS) * 3 * 36 == 648
    assert len(m.CONTROLS) * 36 == 108
    assert len({m.articulated_sequence(i).source for i in range(18)}) == 6
    for index in range(18):
        scene = m.articulated_sequence(index)
        v = scene.vertices[m.LEAD :]
        assert not np.allclose(v[0], v[-1])
        assert np.allclose(v[..., 2].min(axis=(1, 2)), 0)
        for tier, target in enumerate(m.DEFECTS["skinning_tear_spike"], 1):
            damaged = v.copy()
            m._spikes(damaged, tier, target)
            moved = (damaged != v).any(axis=-1).mean((1, 2))
            assert np.flatnonzero(moved).tolist() == [6, 7]
            assert 0.02 <= moved.max() <= 0.10
            edges = np.diff(damaged[:, :, m._EDGES], axis=-2)
            lengths = np.linalg.norm(edges, axis=-1)
            ratio = lengths / lengths[0]
            assert ratio.max() == pytest.approx(target)
            assert np.allclose(ratio[:6], 1)
            assert np.allclose(ratio[8:], 1)


@pytest.fixture(scope="module")
def base():
    scene = m.articulated_sequence(0)
    return scene, m.perturb(scene)


@pytest.mark.parametrize("name", m.DEFECTS)
def test_isolated_doses_and_measurements(base, name):
    scene, clean = base
    original = scene.vertices.copy()
    for tier, dose in enumerate(m.DEFECTS[name], 1):
        obs = m.perturb(scene, name, tier)
        scores = m.geometry_scores(obs)
        assert np.array_equal(clean.cameras, obs.cameras)
        assert np.array_equal(clean.rest, obs.rest)
        assert np.array_equal(original, scene.vertices)
        if name != "action_text_mismatch":
            assert obs.caption == clean.caption
        if name in ("action_text_mismatch", "temporal_flicker", "cross_cam_desync"):
            assert np.array_equal(clean.vertices, obs.vertices)
            assert np.array_equal(clean.root, obs.root)
        if name == "temporal_flicker":
            assert np.array_equal(clean.tracks, obs.tracks)
            assert np.array_equal(obs.rgb[:, 1], (clean.rgb[:, 1] * (1 - dose)).astype("uint8"))
            assert scores["temporal_flicker_score"] > m.CUTOFFS["temporal_flicker_score"]
        elif name == "cross_cam_desync":
            assert np.array_equal(clean.rgb[0], obs.rgb[0])
            assert np.array_equal(clean.rgb[1, :-dose], obs.rgb[1, dose:])
            assert np.array_equal(clean.tracks[1, :-dose], obs.tracks[1, dose:])
            assert not np.array_equal(obs.rgb[1, 0], obs.rgb[1, 1])
            assert scores["reproj_4d_px"] > 1
            assert scores["flow_cycle_err"] > m.geometry_scores(clean)["flow_cycle_err"]
        elif name == "teleport_penetration":
            assert np.array_equal(clean.vertices[:6], obs.vertices[:6])
            assert np.allclose(np.linalg.norm(obs.vertices[6:] - clean.vertices[6:], axis=-1), dose)
            assert scores["kinematic_jerk"] == pytest.approx(2 * dose * m.HZ**3)
            assert scores["gravity_residual_m"] == 0
        elif name == "gravity_violation_hover":
            assert np.allclose(obs.vertices - clean.vertices, [0, 0, dose])
            assert scores["gravity_residual_m"] == pytest.approx(dose)
            assert scores["kinematic_jerk"] == 0
        elif name == "skinning_tear_spike":
            assert np.array_equal(clean.root, obs.root)
            assert scores["skinning_stretch_p99"] == pytest.approx(dose)
        else:
            assert obs.caption == scene.captions[tier] != clean.caption
            assert np.array_equal(clean.rgb, obs.rgb)
            assert scores == m.geometry_scores(clean)
    with pytest.raises(ValueError):
        m.perturb(scene, name, 0)


def test_negative_controls_and_independent_image_tracks(base):
    scene, clean = base
    for name in m.CONTROLS:
        obs = m.perturb(scene, name)
        assert not np.array_equal(obs.rgb, clean.rgb)
        assert obs.caption == clean.caption
        assert all(x < m.CUTOFFS[k] for k, x in m.geometry_scores(obs).items())
    orbit = m.perturb(scene, "camera_orbit")
    assert not np.array_equal(orbit.cameras, clean.cameras)
    assert np.array_equal(orbit.vertices, clean.vertices)
    shift = clean.tracks.copy()
    shift[1, :, :, 0] += 3
    scores = m.geometry_scores(replace(clean, tracks=shift))
    assert scores["reproj_4d_px"] > 2.9
    assert scores["flow_cycle_err"] == m.geometry_scores(clean)["flow_cycle_err"]
    with pytest.raises(ValueError, match="degenerate"):
        m.geometry_scores(replace(clean, rest=np.zeros_like(clean.rest)))


def test_track_ingestion_and_revision_check(tmp_path):
    (tmp_path / "manifest.json").write_text('{"revision":"invalid"}')
    with pytest.raises(ValueError, match="revision"):
        next(m.calibration_sequences(tmp_path))
    track = []
    for i, t in enumerate(m.TIME):
        pose = np.eye(4)
        pose[0, 3] = t * 4
        track.append(
            SimpleNamespace(
                is_moving=True,
                category="automobile",
                track_id="sample",
                timestamp_ns=i,
                T_world_object=pose,
                lwh_m=(4, 2, 1.5),
            )
        )
    clip = SimpleNamespace(
        tracks=track[::-1],
        sequence_id="example",
        map_elements=[{"type": "3d_lanes", "vertices": [[-10, 2, 1], [10, 2, 1]]}],
    )
    scene = m._road_sequence(clip, 0)
    assert np.allclose(np.diff(scene.root[:, 0]), 0.4)
    assert len(scene.map_lines) == 1
    assert np.allclose(scene.map_lines[0][1][:, 2], 0)
    assert "sample" not in scene.source
    assert m.geometry_scores(m.perturb(scene))["gravity_residual_m"] == 0
    clip.tracks.pop()
    assert m._road_sequence(clip, 0) is None


def _fixture(n=36):
    """Transparent artificial scores for testing analysis and serialization only."""
    records = []
    for i in range(n):
        rows = []
        for name, tier in m.CONDITIONS:
            scores = dict.fromkeys(m.CUTOFFS, 0.0)
            scores["gravity_residual_m"] = tier * 0.1 if name == "gravity_violation_hover" else 0
            scores["siglip_alignment"] = 0.9 - 0.1 * tier
            scores["qwen_defect"] = 0.1 * tier
            scores["reproj_4d_px"] = float(i % 2 == 0 and name == "smooth_fade") * 2
            rows.append({"condition": name, "tier": tier, "scores": scores})
        obj = m.articulated_sequence(i) if i < 18 else None
        records.append(
            {
                "base": ("object" if i < 18 else "road") + f"-{i % 18:02d}",
                "source": obj.source if obj else hashlib.sha256(str(i).encode()).hexdigest(),
                "captions": list(obj.captions if obj else m._ROAD_CAPTIONS),
                "map_lines": 0,
                "rows": rows,
                "swap_p_b": {k: [0.1, 0.9] for k in m.DEFECTS},
            }
        )
    return records


def test_directional_and_threshold_misses_and_bootstrap():
    records = _fixture()
    for r in records[18:]:
        r["swap_p_b"]["cross_cam_desync"] = [0.2, 0.1]
    report = m.calibrate(records, replicates=100)
    matrix = report["matrix"]["gravity_violation_hover"]
    assert matrix["gravity_residual_m"]["recommendation"] == "KEEP"
    assert matrix["gravity_residual_m"]["statistics"]["kendall_b"]["ci95"] == [1, 1]
    assert matrix["siglip_alignment"]["statistics"]["spearman"]["estimate"] == pytest.approx(1)
    qwen = matrix["qwen_defect"]["statistics"]
    assert qwen["severe_gate_miss"]["estimate"] == 1
    assert qwen["severe_miss"]["estimate"] == 0
    assert matrix["qwen_defect"]["recommendation"] == "DEMOTE"
    constant = matrix["flow_cycle_err"]
    assert constant["recommendation"] == "DROP"
    assert constant["statistics"]["spearman"]["estimate"] is None
    assert constant["statistics"]["adjacent_tie"]["estimate"] == 1
    fpr = matrix["reproj_4d_px"]["statistics"]["benign_fpr"]
    assert fpr["estimate"] == pytest.approx(1 / 6)
    assert fpr["n"] == 36
    swaps = report["qwen_swap"]
    assert swaps["cross_cam_desync"]["flip_rate"]["estimate"] == 0.5
    assert swaps["overall"]["flip_rate"]["estimate"] == pytest.approx(1 / 12)
    assert swaps["overall"]["flip_rate"]["n"] == 216
    assert np.allclose(
        swaps["overall"]["flip_rate"]["ci95"],
        np.array(swaps["cross_cam_desync"]["flip_rate"]["ci95"]) / 6,
    )


def test_one_benign_alarm_or_order_bias_blocks_hard_gate():
    records = _fixture(18)
    for record in records:
        for row in record["rows"]:
            row["scores"]["qwen_defect"] = 0.3 * row["tier"]
            if record is records[0] and row["condition"] == "camera_orbit":
                row["scores"]["gravity_residual_m"] = 0.2
        record["swap_p_b"]["gravity_violation_hover"] = [0.1, 0.1]
    result = m.calibrate(records, replicates=50)
    cells = result["matrix"]["gravity_violation_hover"]
    assert cells["gravity_residual_m"]["recommendation"] == "DEMOTE"
    assert cells["qwen_defect"]["recommendation"] == "DEMOTE"
    assert result["matrix"]["action_text_mismatch"]["qwen_defect"]["recommendation"] == "KEEP"


def test_invalid_inputs_fail_closed():
    rows = _fixture(2)
    for damage in ("missing", "duplicate", "nan", "bad swap", "duplicate base"):
        copy = json.loads(json.dumps(rows))
        if damage == "missing":
            copy[0]["rows"].pop()
        elif damage == "duplicate":
            copy[0]["rows"].append(copy[0]["rows"][0])
        elif damage == "nan":
            copy[0]["rows"][0]["scores"]["flow_cycle_err"] = np.nan
        elif damage == "bad swap":
            copy[0]["swap_p_b"]["temporal_flicker"] = [0.1]
        else:
            copy.append(copy[0])
        with pytest.raises(ValueError):
            m.calibrate(copy, replicates=2)


@pytest.fixture
def evidence():
    return {
        "records": _fixture(),
        "telemetry": {
            "gpus_used": 1,
            "omp_threads": 4,
            "samples": 12,
            "ram_pct_max": 15,
            "load1_max": 1,
            "vram_gib_max": 23,
            "volume_1_min_gib": 300,
            "volume_2_min_gib": 350,
            "temperature_c_max": 55,
            "cuda_peak_reserved_gib": 22,
        },
        "versions": {"torch": "2.9", "transformers": "4.57"},
    }


def test_reject_free_text_in_public_export(evidence):
    evidence["records"][3]["captions"][0] = "arbitrary text"
    with pytest.raises(ValueError, match="caption"):
        m.public_metrics(evidence)
    evidence["telemetry"]["machine"] = "arbitrary text"
    with pytest.raises(ValueError, match="telemetry"):
        m.public_metrics(evidence)


def test_byte_identical_offline_replay(tmp_path, evidence):
    path = tmp_path / "metrics.json"
    original = m.public_metrics(evidence, replicates=10)
    data = json.loads(original)
    data.pop("matrix")
    path.write_text(json.dumps(data))
    assert m.replay(path) == original
    data["evidence"]["records"][0]["rows"][0]["scores"]["kinematic_jerk"] = 3
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        m.replay(path)
