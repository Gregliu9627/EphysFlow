"""Transactional writer for custom downstream analyses & canonical `run_manifest.json` emission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from ..contracts import write_table_pair
from ..core.bundle import CanonicalEphysBundle
from ..provenance import full_sha256, staged_output_transaction, write_run_manifest


class CustomAnalysisWriter:
    """Context manager for writing custom downstream tables, figures, JSON & SHA-256 `run_manifest.json`.

    Guarantees transactional commit via `staged_output_transaction`, automatic Parquet+CSV twins,
    bundle-lock fingerprint pinning, and complete `produced_files` + `output_fingerprints` provenance
    so any bespoke AI or user script passes `validate_custom_analysis.py` cleanly.
    """

    def __init__(
        self,
        bundle: CanonicalEphysBundle,
        output_dir: str | Path,
        *,
        command: str,
        config: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        script_path: str | Path | None = None,
        legacy_owned_files: Sequence[str] = (),
        auxiliary_inputs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if not str(command).strip():
            raise ValueError("command must be a non-empty string (e.g. 'custom:my_analysis')")
        self.bundle = bundle
        self.output_dir = Path(output_dir).expanduser().resolve()
        self._pinned = dict(bundle.pinned_input_fingerprints)
        for key, pin in (auxiliary_inputs or {}).items():
            path = Path(key).expanduser().resolve()
            if str(path) in self._pinned or path.is_relative_to(self.output_dir):
                raise ValueError("Auxiliary inputs must be separate from the lock and output directory.")
            self._pinned[str(path)] = dict(pin)
        self.command = str(command).strip()
        self.config: dict[str, Any] = dict(config or {})
        self.extra: dict[str, Any] = dict(extra or {})
        if script_path is not None:
            self.extra["script_path"] = str(Path(script_path).expanduser().resolve())
        self.legacy_owned_files = tuple(legacy_owned_files)
        self._tx = None
        self.stage_dir: Path | None = None
        self._produced_rels: list[str] = []
        self._figures: list[str] = []

    def __enter__(self) -> "CustomAnalysisWriter":
        self._tx = staged_output_transaction(
            self.output_dir,
            legacy_owned_files=self.legacy_owned_files,
        )
        self.stage_dir = self._tx.__enter__()
        return self

    def _require_stage(self) -> Path:
        if self.stage_dir is None:
            raise RuntimeError("CustomAnalysisWriter must be used inside a `with` statement.")
        return self.stage_dir

    def _track(self, path: Path) -> Path:
        stage = self._require_stage()
        rel = path.resolve().relative_to(stage.resolve()).as_posix()
        if rel not in self._produced_rels:
            self._produced_rels.append(rel)
        return path

    def write_table(self, stem: str, df: pd.DataFrame) -> tuple[Path, Path]:
        """Write Parquet + CSV twin for `df` inside the staged output directory."""
        stage = self._require_stage()
        clean_stem = str(stem or "").strip()
        stem_p = Path(clean_stem)
        if not clean_stem or stem_p.is_absolute() or ".." in stem_p.parts or clean_stem in {".", ".."}:
            raise ValueError(f"Invalid table stem escaping output directory: {stem!r}")
        stage_res = stage.resolve()
        for ext in (".parquet", ".csv"):
            cand = (stage / f"{clean_stem}{ext}").resolve()
            if not cand.is_relative_to(stage_res):
                raise ValueError(f"Table stem escapes output directory: {stem!r}")
            cand.parent.mkdir(parents=True, exist_ok=True)
        pq_p, csv_p = write_table_pair(stage, clean_stem, df)
        self._track(pq_p)
        self._track(csv_p)
        return pq_p, csv_p

    def write_json(self, filename: str, payload: Any) -> Path:
        """Write a companion JSON file inside the staged output directory."""
        stage = self._require_stage()
        target = (stage / filename).resolve()
        if not target.is_relative_to(stage.resolve()):
            raise ValueError(f"JSON filename escapes output directory: {filename!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        return self._track(target)

    def write_figure_svg(self, filename: str, svg_text: str) -> Path:
        """Write an SVG figure into `<output_dir>/figures/<filename>` and track its provenance."""
        stage = self._require_stage()
        fname = filename if filename.lower().endswith(".svg") else f"{filename}.svg"
        fig_dir = stage / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        target = (fig_dir / fname).resolve()
        if not target.is_relative_to(stage.resolve()):
            raise ValueError(f"Figure filename escapes output directory: {filename!r}")
        target.write_text(svg_text, encoding="utf-8")
        self._track(target)
        final_fig = str((self.output_dir / "figures" / fname).resolve())
        if final_fig not in self._figures:
            self._figures.append(final_fig)
        return target

    def save_figure(
        self,
        stem: str,
        fig: Any,
        *,
        formats: Sequence[str] = ("png", "svg"),
        dpi: int = 200,
        close: bool = True,
    ) -> list[Path]:
        """Save a matplotlib Figure into `<output_dir>/figures/<stem>.<ext>` and track provenance."""
        stage = self._require_stage()
        clean_stem = str(stem or "").strip()
        if not clean_stem or "/" in clean_stem or "\\" in clean_stem or clean_stem in {".", ".."}:
            raise ValueError(f"Invalid figure stem: {stem!r}")
        fmt_list = [str(f).strip().lstrip(".").lower() for f in formats if str(f).strip()]
        if not fmt_list:
            raise ValueError("formats must contain at least one output format (e.g. 'png', 'svg')")
        fig_dir = stage / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        try:
            for ext in fmt_list:
                target = (fig_dir / f"{clean_stem}.{ext}").resolve()
                if not target.is_relative_to(stage.resolve()):
                    raise ValueError(f"Figure path escapes output directory: {clean_stem}.{ext}")
                fig.savefig(target, dpi=int(dpi), bbox_inches="tight")
                if not target.is_file() or target.stat().st_size == 0:
                    raise RuntimeError(f"Saved figure is missing or empty: {target}")
                self._track(target)
                final_fig = str((self.output_dir / "figures" / target.name).resolve())
                if final_fig not in self._figures:
                    self._figures.append(final_fig)
                saved.append(target)
        finally:
            if close:
                try:
                    import matplotlib.pyplot as plt

                    plt.close(fig)
                except Exception:
                    pass
        return saved

    def register_file(self, staged_path: str | Path, *, is_figure: bool = False) -> Path:
        """Register an externally written file (e.g. PNG/PDF from matplotlib) under `stage_dir`."""
        stage = self._require_stage()
        p = Path(staged_path).resolve()
        if not p.is_relative_to(stage.resolve()) or not p.is_file():
            raise ValueError(f"Registered file must exist inside stage_dir: {staged_path!r}")
        self._track(p)
        if is_figure:
            rel = p.relative_to(stage.resolve()).as_posix()
            final_fig = str((self.output_dir / rel).resolve())
            if final_fig not in self._figures:
                self._figures.append(final_fig)
        return p

    def set_extra(self, key: str, value: Any) -> None:
        self.extra[str(key)] = value

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        import sys as _sys

        assert self._tx is not None
        if exc_type is None:
            try:
                stage = self._require_stage()
                produced_sorted = sorted(dict.fromkeys(self._produced_rels))
                fingerprints = {
                    rel: full_sha256(stage / rel)
                    for rel in produced_sorted
                    if (stage / rel).is_file()
                }
                manifest_extra = dict(self.extra)
                manifest_extra["produced_files"] = produced_sorted
                manifest_extra["output_fingerprints"] = fingerprints
                if self._figures and "figures" not in manifest_extra:
                    manifest_extra["figures"] = list(self._figures)
                manifest_extra.setdefault("bundle_lock_sha256", self.bundle.lock_sha256)
                manifest_extra.setdefault("experimental_design", self.bundle.experimental_design)
                manifest_extra.setdefault("n_recordings", len(self.bundle.recording_ids))
                write_run_manifest(
                    stage / "run_manifest.json",
                    command=self.command,
                    inputs=list(self._pinned),
                    config=self.config,
                    extra=manifest_extra,
                    pinned_input_fingerprints=self._pinned,
                )
            except BaseException:
                self._tx.__exit__(*_sys.exc_info())
                raise
        return bool(self._tx.__exit__(exc_type, exc, tb))
