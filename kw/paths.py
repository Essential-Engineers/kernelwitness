"""Where KernelWitness keeps its files, for a repo checkout and for a pip install alike.

PKG   the installed `kw` package (mounted read-only into the sandbox)
HOME  KW_HOME if set; else the repo checkout this package lives in; else the current directory
RUNS  HOME/runs (runs, recordings, audits, exports)
ENV   HOME/.env (API settings, see .env.example)
"""
import os
import pathlib
import sys

PKG = pathlib.Path(__file__).resolve().parent
CHECKOUT = PKG.parent if (PKG.parent / "pyproject.toml").is_file() and (PKG.parent / "kw").is_dir() else None


def home():
    return pathlib.Path(os.environ.get("KW_HOME") or CHECKOUT or pathlib.Path.cwd()).resolve()


def runs():
    return home() / "runs"


def env_file():
    return home() / ".env"


def python():
    """The interpreter for subprocesses: the checkout's pinned .venv if there is one, else this one."""
    v = home() / ".venv" / "bin" / "python"
    return str(v) if v.exists() else sys.executable


def import_root():
    """cwd for `python -m kw...` subprocesses, so that this same `kw` package is the one imported."""
    return PKG.parent
