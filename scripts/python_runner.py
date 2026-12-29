"""Initialize an isolated job without the host's Python customization hooks."""

from __future__ import annotations

import runpy
import site
import sys
from pathlib import Path


def initialize():
    if not sys.flags.no_site or not sys.flags.isolated:
        raise RuntimeError("Start this runner with Python -I -S.")
    # A venv still shares its base interpreter's standard library. Some hosted
    # runtimes put sitecustomize there, so removing global site-packages alone
    # does not exclude it. Keep normal venv and .pth initialization while
    # skipping the two host customization hooks.
    site.execsitecustomize = lambda: None
    site.execusercustomize = lambda: None
    site.ENABLE_USER_SITE = False
    site.main()
    # Debian's default install scheme is captured when sysconfig is imported.
    # Import it after site has initialized sys.prefix for the venv, and select
    # the current scheme explicitly instead of using an import-time default.
    import sysconfig

    packages = Path(sysconfig.get_path("purelib", scheme=sysconfig.get_preferred_scheme("prefix")))
    if not packages.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("The package directory must be inside the job's environment.")
    packages.mkdir(parents=True, exist_ok=True)
    if not any(Path(p).resolve() == packages.resolve() for p in sys.path if p):
        site.addsitedir(str(packages))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    return packages


def main():
    packages = initialize()
    args = sys.argv[1:]
    if args == ["--site-path"]:
        print(packages)
    elif len(args) >= 2 and args[0] == "-m":
        sys.argv = args[1:]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
    elif args:
        sys.argv = args
        runpy.run_path(args[0], run_name="__main__")
    else:
        raise SystemExit("Supply a script or -m module to run.")


if __name__ == "__main__":
    main()
