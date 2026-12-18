"""Offline review of potential split units and isolated replay projects."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import typer
import yaml

from ..contracts import read_table
from ..core.bundle import load_canonical_bundle
from ..paths import RecordingLayout
from ..pair_review import load_source, read_decisions, NAME
from ..provenance import full_sha256, read_run_manifest, stale_manifest_inputs
from ..precheck_integrity import require_precheck_products


def sources(root, *, pending_only=False):
    meta = root / "metadata"
    hardware = json.loads((meta / "hardware_topology.json").read_text(encoding="utf-8"))
    records = read_table(meta / "recordings.csv").recording_id.astype(str)
    result = []
    for rid in records:
        folder = RecordingLayout(
            root, rid, sorting_mode=hardware["sorting_mode"], sorter=hardware["sorter_name"]
        ).sorting
        if pending_only and not (folder / NAME).exists():
            continue
        source = load_source(rid, folder)
        if not pending_only or source.pairs:
            result.append(source)
    return result


def display(root, items):
    from ..pair_page import render

    target = root / "split_review.html"
    count = sum(len(item.pairs) for item in items)
    if target.is_symlink():
        raise ValueError("Refusing to overwrite a symlink for pair review")
    if count or target.exists():
        render(items, target)
    if count:
        typer.echo(f"{count} potential split pairs. Review first: {target}")
        typer.echo("Export pair_decisions.csv and run ephys apply-pairs with a new --out project.")
    return count


def checked_sources(ctx):
    root = ctx["derivatives_dir"]
    if (root / "bundle_lock.json").exists():
        load_canonical_bundle(root, verify_hashes=True)
    path = root / "qc_precheck_manifest.json"
    data = read_run_manifest(path)
    if not data or stale_manifest_inputs(path):
        raise ValueError("Stale precheck inputs")
    require_precheck_products(root, data["extra"])
    return sources(root)


def prepare_project(ctx, dest, decisions):
    """Resolve every pair before creating files. Never reuse or replace a destination."""
    root = ctx["derivatives_dir"]
    origin = ctx["project_dir"]
    if dest.is_symlink() or dest.exists() or dest.resolve().is_relative_to(root):
        raise ValueError("--out must be a new project outside the source derivatives")
    if not ctx["sheet_path"].is_file():
        raise ValueError("Source experiment sheet required for waveform re-extraction")
    parents = checked_sources(ctx)
    sha = read_run_manifest(root / "qc_precheck_manifest.json")["extra"].get("experiment_sheet_sha256")
    if not sha or full_sha256(ctx["sheet_path"]) != sha:
        raise ValueError("Source workbook changed since precheck")
    plans = read_decisions(decisions, parents)
    # Create through mkdir(exist_ok=False), never copy locks, prior decisions, caches or results.
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sheet = dest / "experiment_sheet.xlsx"
    shutil.copyfile(ctx["sheet_path"], sheet)
    if full_sha256(sheet) != sha:
        raise ValueError("Source workbook changed during copy")
    import openpyxl

    book = openpyxl.load_workbook(sheet)
    tab = book["Recordings"]
    changed = False
    for column in tab.iter_cols():
        if column[0].value not in ("file_path", "wbc_file_path", "lfp_file_path"):
            continue
        for cell in column[1:]:
            if cell.value and not Path(str(cell.value)).expanduser().is_absolute():
                cell.value = str((origin / str(cell.value)).resolve())
                changed = True
    if changed:
        book.save(sheet)
    book.close()
    shutil.copyfile(ctx["config_path"], dest / "sort.yaml")
    meta = dict(
        project_version=2,
        derivatives_dir="derivatives",
        sheet_path=sheet.name,
        config_path="sort.yaml",
        n_recordings_discovered=len(plans),
        n_unresolved=0,
        pair_source_project=str(origin),
    )
    (dest / "project.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return plans
