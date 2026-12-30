import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from meshforge.cli import app
from meshforge.recipe import RecipeRunner, load_recipe

OPERATORS = [
    "mesh_audit",
    "mesh_repair_l1",
    "blender_render_fused",
    "vlm_annotate",
    "align_and_dedup",
    "l2_agent_salvage",
    "quality_score",
    "gap_driven_synth",
]
DEFAULT_RECIPE = Path(__file__).resolve().parents[1] / "configs" / "default_recipe.yaml"


def test_all_builtin_operators_are_registered_on_import():
    probe = "import json; from meshforge.ops import list_ops; print(json.dumps(list_ops()))"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=DEFAULT_RECIPE.parents[1], capture_output=True, text=True, check=True,
    )
    assert set(OPERATORS) <= set(json.loads(result.stdout))


def test_default_recipe_validates_and_dry_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = RecipeRunner(load_recipe(DEFAULT_RECIPE))
    groups = runner.validate()
    assert [step.op for group in groups for step in group.steps] == OPERATORS
    assert groups[0].fused
    assert groups[-1].automatic_gap

    plan = runner.dry_run()
    assert plan["stages"][0]["operators"] == OPERATORS[:3]
    assert plan["stages"][-1]["operators"] == ["gap_driven_synth"]
    assert plan["num_gpus"] == 4

    output = CliRunner().invoke(app, ["plan", "--recipe", str(DEFAULT_RECIPE)])
    assert output.exit_code == 0, output.output
    assert '"gap_driven_synth"' in output.output
    assert not list(tmp_path.iterdir())
