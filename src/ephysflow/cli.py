"""Main Typer CLI entrypoint for `ephys` / `ephysflow`."""

from __future__ import annotations

import os

# Bound BLAS threads before numerical imports to prevent oversubscription on high-core servers
_THREADS = os.environ.get("EPHYSFLOW_NATIVE_THREADS", "8")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

from typing import Annotated

import typer

from . import __version__
from .cli_human import register_project_commands

app = typer.Typer(
    no_args_is_help=True,
    help="EphysFlow v2: QC-first, animal-level in-vivo electrophysiology pipeline with CanonicalEphysBundle.",
)


def _version_cb(value: bool) -> None:
    if value:
        typer.echo(f"ephysflow {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_cb, is_eager=True, help="Print version and exit."),
    ] = False,
) -> None:
    """EphysFlow v2 CLI."""


register_project_commands(app)

if __name__ == "__main__":
    app()
