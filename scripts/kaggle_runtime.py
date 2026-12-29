"""Build an isolated environment, reusing Kaggle's installed PyTorch binaries."""

from __future__ import annotations

import importlib.metadata as metadata
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

from packaging.version import Version


def shared_distribution(name: str) -> bool:
    name = re.sub(r"[-_.]+", "-", name).lower()
    return name in {"pip", "torch", "triton", "pytorch-triton"} or name.startswith(("nvidia-", "cuda-"))


def link_directory(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.resolve() != source.resolve():
            raise RuntimeError(f"Conflicting runtime directory {target.name}.")
        return
    if os.name == "nt":
        # Junctions also work on Windows hosts without symlink privileges.
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(target), str(source)],
            check=True,
            capture_output=True,
        )
    else:
        target.symlink_to(source, target_is_directory=True)


def build(root: Path, requirements: Path) -> Path:
    version = metadata.version("torch")
    if not Version("2.6") <= Version(version) < Version("3"):
        raise RuntimeError("Select a PyTorch runtime from version 2.6 through the 2.x series.")
    venv.EnvBuilder(with_pip=False, system_site_packages=False).create(root)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    runner = Path(__file__).with_name("python_runner.py").resolve()
    command = [str(python), "-I", "-S", str(runner)]
    site = Path(
        subprocess.check_output(
            [*command, "--site-path"],
            text=True,
        ).strip()
    )
    if not site.resolve().is_relative_to(root.resolve()):
        raise RuntimeError("Python selected a package directory outside the new environment.")
    site.mkdir(parents=True, exist_ok=True)
    print(f"Runtime Python {sys.version.split()[0]}, packages at {site}", flush=True)
    constraints = []
    seen = set()
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        key = re.sub(r"[-_.]+", "-", name).lower()
        if not shared_distribution(name) or key in seen:
            continue
        seen.add(key)
        constraints.append(f"{name}=={dist.version}")
        roots = {p.parts[0] for p in dist.files or () if p.parts and p.parts[0] != ".."}
        for item in sorted(roots):
            if item in {"bin", "__pycache__"} or item.endswith(".data"):
                continue
            source, target = Path(dist.locate_file(item)).resolve(), site / item
            if item.endswith(".dist-info"):
                # Keep metadata private so pip cannot modify the parent installation.
                shutil.copytree(source, target, dirs_exist_ok=True)
            elif source.is_dir():
                link_directory(source, target)
            elif source.is_file():
                shutil.copy2(source, target)
    constraint_file = root / "runtime-constraints.txt"
    constraint_file.write_text("\n".join(sorted(set(constraints))) + "\n", encoding="utf8")
    # Exact constraints keep pip from replacing the shared binary packages.
    pip = [*command, "-m", "pip"]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    subprocess.run(
        [
            *pip,
            "install",
            "-q",
            "--retries",
            "5",
            "--timeout",
            "90",
            "-c",
            str(constraint_file),
            "-r",
            str(requirements),
        ],
        check=True,
        env=env,
    )
    subprocess.run([*pip, "check"], check=True, env=env)
    return python


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
