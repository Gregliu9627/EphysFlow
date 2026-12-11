"""Authoritative project and derivatives directory layout for EphysFlow v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

BUNDLE_LOCK_NAME = "bundle_lock.json"
RUN_MANIFEST_NAME = "run_manifest.json"
AUTOMATIC_METRICS_NAME = "quality_metrics_automatic.parquet"
CURATED_METRICS_NAME = "curated_sua_units.parquet"
OVERRIDES_TEMPLATE_NAME = "curation_overrides_template.csv"
OVERRIDES_NAME = "curation_overrides.csv"
CURATION_STATUS_NAME = "curation_status.json"
EFFECTIVE_CHANNEL_QC_NAME = "channel_qc_effective.parquet"


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return "item"
    return cleaned


def run_manifest_path(directory: str | Path) -> Path:
    return Path(directory) / RUN_MANIFEST_NAME


def bundle_lock_path(derivatives: str | Path) -> Path:
    return Path(derivatives).expanduser().resolve() / BUNDLE_LOCK_NAME


def list_recording_ids(derivatives: str | Path) -> list[str]:
    rec_root = Path(derivatives) / "recordings"
    if not rec_root.is_dir():
        return []
    return sorted(p.name for p in rec_root.iterdir() if p.is_dir() and not p.name.startswith("."))


@dataclass(frozen=True)
class RecordingLayout:
    """Resolved per-recording directory paths under `derivatives/recordings/<rec_id>/`."""

    derivatives: Path
    recording_id: str
    sorting_mode: str = "per_channel"
    sorter: str = "mountainsort5"

    @property
    def root(self) -> Path:
        rid = str(self.recording_id).strip()
        if (
            not rid
            or rid.startswith(".")
            or "/" in rid
            or "\\" in rid
            or ":" in rid
            or "\x00" in rid
            or ".." in Path(rid).parts
            or rid in {".", ".."}
        ):
            raise ValueError(f"Unsafe recording_id for filesystem path: {self.recording_id!r}")
        return self.derivatives / "recordings" / rid

    @property
    def qc(self) -> Path:
        return self.root / "qc"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def drift_audit(self) -> Path:
        return self.root / "drift_audit"

    @property
    def lfp(self) -> Path:
        return self.root / "lfp"

    @property
    def prepared_wbc(self) -> Path:
        return self.root / "prepared_wbc" / safe_slug(self.sorting_mode)

    @property
    def sorting(self) -> Path:
        return self.root / "sorting" / safe_slug(self.sorting_mode) / safe_slug(self.sorter)

    @property
    def review(self) -> Path:
        return self.root / "review" / safe_slug(self.sorting_mode)

    @property
    def features(self) -> Path:
        return self.root / "features" / safe_slug(self.sorting_mode)


@dataclass(frozen=True)
class ProjectPaths:
    """Top-level project files and cohort directories."""

    project_dir: Path

    @property
    def project_yaml(self) -> Path:
        return self.project_dir / "project.yaml"

    @property
    def sheet_xlsx(self) -> Path:
        return self.project_dir / "experiment_sheet.xlsx"

    @property
    def state_json(self) -> Path:
        return self.project_dir / "project_state.json"

    @property
    def derivatives(self) -> Path:
        return self.project_dir / "derivatives"

    @property
    def metadata(self) -> Path:
        return self.derivatives / "metadata"

    @property
    def cohort_review(self) -> Path:
        return self.derivatives / "review"

    @property
    def recipes(self) -> Path:
        return self.derivatives / "recipes"

    @property
    def qc_report_html(self) -> Path:
        return self.derivatives / "qc_report.html"

    @property
    def summary_report_html(self) -> Path:
        return self.derivatives / "summary_report.html"

    @property
    def methods_draft_md(self) -> Path:
        return self.derivatives / "methods_draft.md"

    def recording(
        self,
        recording_id: str,
        *,
        sorting_mode: str = "per_channel",
        sorter: str = "mountainsort5",
    ) -> RecordingLayout:
        return RecordingLayout(
            derivatives=self.derivatives,
            recording_id=str(recording_id),
            sorting_mode=str(sorting_mode),
            sorter=str(sorter),
        )
