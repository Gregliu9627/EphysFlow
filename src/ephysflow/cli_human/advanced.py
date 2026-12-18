"""CLI entry point for optional downstream presets."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Annotated
import typer


def register_advanced(app: typer.Typer, panel: str, resolve_context) -> None:
    @app.command("advanced", rich_help_panel=panel)
    def advanced_cmd(
        project: Annotated[Path, typer.Argument(help="Reviewed project or derivatives directory.")],
        output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
        tier: Annotated[
            str, typer.Option(help="p0 phenotypes, p1 populations, p2 region and depth, or all.")
        ] = "all",
        event_name: Annotated[str | None, typer.Option()] = None,
        compare_event: Annotated[str | None, typer.Option()] = None,
        baseline_start_s: Annotated[float, typer.Option("--baseline-start-sec")] = -0.2,
        baseline_stop_s: Annotated[float, typer.Option("--baseline-stop-sec")] = 0.0,
        post_s: Annotated[float, typer.Option("--post-sec")] = 0.2,
        bin_s: Annotated[float, typer.Option("--bin-sec")] = 0.025,
        activity_phase: Annotated[str | None, typer.Option()] = None,
        min_spikes: Annotated[int, typer.Option()] = 50,
        min_trials: Annotated[int, typer.Option()] = 4,
        targets: Annotated[Path | None, typer.Option(help="CSV with recording_id,event_id,target.")] = None,
        continuous: Annotated[bool, typer.Option("--continuous")] = False,
        csd_axis: Annotated[
            str | None, typer.Option(help="Verified probe axis x_um or y_um. Off by default.")
        ] = None,
        umap: Annotated[bool, typer.Option("--umap")] = False,
        seed: Annotated[int, typer.Option()] = 1729,
    ) -> None:
        """Run advanced exploratory analyses using only locked study data."""
        from ephysflow.downstream.advanced import run_advanced

        result = run_advanced(
            resolve_context(project)["derivatives_dir"],
            output_dir,
            tier=tier,
            event_name=event_name,
            compare_event=compare_event,
            baseline_start_s=baseline_start_s,
            baseline_stop_s=baseline_stop_s,
            post_s=post_s,
            bin_s=bin_s,
            activity_phase=activity_phase,
            min_spikes=min_spikes,
            min_trials=min_trials,
            targets=targets,
            continuous=continuous,
            csd_axis=csd_axis,
            umap=umap,
            seed=seed,
        )
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
