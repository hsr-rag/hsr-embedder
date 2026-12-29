"""Exercise startup with a failing hosted-runtime customization hook."""

import json
import os
import subprocess
import venv
from pathlib import Path

import pytest

RUNNER = Path(__file__).parents[1] / "scripts" / "python_runner.py"


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "runtime"
    venv.EnvBuilder(with_pip=False, system_site_packages=False).create(root)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    command = [str(python), "-I", "-S", str(RUNNER)]
    result = subprocess.run([*command, "--site-path"], check=True, capture_output=True, text=True)
    site = Path(result.stdout.strip())
    marker = tmp_path / "hook-ran"
    (site / "sitecustomize.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nimport wrapt\n",
        encoding="utf8",
    )
    return root, python, command, site, marker


def test_customization_hook_is_skipped_while_venv_imports_work(runtime, tmp_path):
    root, python, command, site, marker = runtime
    control = subprocess.run([str(python), "-I", "-c", "pass"], capture_output=True, text=True)
    assert "Error in sitecustomize" in control.stderr
    assert "No module named 'wrapt'" in control.stderr
    assert marker.is_file()
    marker.unlink()
    library = tmp_path / "private-library"
    library.mkdir()
    (library / "job_dependency.py").write_text("value = 42\n", encoding="utf8")
    (site / "job-library.pth").write_text(str(library) + "\n", encoding="utf8")
    script = tmp_path / "job.py"
    script.write_text(
        "import json, sys, site, job_dependency\n"
        "print(json.dumps({'prefix':sys.prefix,'value':job_dependency.value,"
        "'isolated':sys.flags.isolated,'user_site':site.ENABLE_USER_SITE,'args':sys.argv[1:]}))\n",
        encoding="utf8",
    )
    result = subprocess.run(
        [*command, str(script), "check"], capture_output=True, text=True, check=True
    )
    report = json.loads(result.stdout)
    assert Path(report["prefix"]).resolve() == root.resolve()
    assert report == {
        "prefix": report["prefix"],
        "value": 42,
        "isolated": 1,
        "user_site": False,
        "args": ["check"],
    }
    assert not result.stderr
    assert not marker.exists()


def test_runner_executes_module_and_preserves_failure_exit_status(runtime):
    _, _, command, site, marker = runtime
    (site / "failing_job.py").write_text("raise SystemExit(7)\n", encoding="utf8")
    result = subprocess.run([*command, "-m", "failing_job"], capture_output=True, text=True)
    assert result.returncode == 7
    assert not result.stderr
    assert not marker.exists()
