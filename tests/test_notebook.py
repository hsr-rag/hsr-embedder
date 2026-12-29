import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def notebook(monkeypatch):
    data = json.loads((Path(__file__).parents[1] / "main.ipynb").read_text(encoding="utf8"))
    ns = {}
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            code = compile("".join(cell["source"]), cell["id"], "exec")
            if cell["id"] != "execute":
                exec(code, ns)
    client = MagicMock()
    client.get_secret.return_value = "dummy-value"
    monkeypatch.setitem(
        sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=lambda: client)
    )
    ns["prepare"] = lambda path: (path, "python")
    ns["subprocess"] = MagicMock()
    return ns, client


def test_missing_secrets(notebook, capsys):
    ns, client = notebook
    client.get_secret.side_effect = ValueError("sensitive detail")
    with pytest.raises(RuntimeError, match="DB_URL") as exc:
        ns["run"]()
    assert "sensitive detail" not in str(exc.value) + capsys.readouterr().out
    ns["subprocess"].Popen.assert_not_called()


@pytest.mark.parametrize("device,failed", [("cpu", False), ("gpu", False), ("gpu", True)])
def test_notebook_preflight(notebook, device, failed, capsys, monkeypatch):
    ns, client = notebook
    ns.update(DEVICE=device, PRIVATE_SPACE=True)
    monkeypatch.setenv("PYTHONPATH", "/unrelated/site-packages")
    monkeypatch.setenv("PYTHONHOME", "/unrelated/python")
    start = ns["subprocess"].Popen
    job = start.return_value.__enter__.return_value
    job.stdout = io.StringIO("result")
    job.wait.return_value = int(failed)
    if failed:
        with pytest.raises(RuntimeError, match="check failed"):
            ns["run"]()
    else:
        ns["run"]()
    commands = [call.args[0][-1] for call in start.call_args_list]
    assert commands == (["check"] if failed else ["check", "sync"])
    assert "dummy-value" not in capsys.readouterr().out
    for call in start.call_args_list:
        assert call.args[0][1:3] == ["-I", "-S"]
        assert call.args[0][4].endswith("scripts/python_runner.py") or call.args[0][4].endswith(
            "scripts\\python_runner.py"
        )
        assert call.kwargs["env"]["EMBED_DEVICE"] == device
        assert call.kwargs["env"]["EMBED_GPU_COUNT"] == "0"
        assert call.kwargs["env"]["QUADRANT_HF_TOKEN"] == "dummy-value"
        assert call.kwargs["env"]["USE_TF"] == "0"
        assert call.kwargs["env"]["USE_FLAX"] == "0"
        assert "PYTHONPATH" not in call.kwargs["env"]
        assert "PYTHONHOME" not in call.kwargs["env"]
        assert "dummy-value" not in str(call.args)
