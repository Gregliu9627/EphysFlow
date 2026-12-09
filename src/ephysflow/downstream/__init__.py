"""Guardrailed Downstream Primitives API (`ephysflow.downstream`).

Every built-in recipe and AI-authored bespoke analysis script MUST consume
upstream data strictly through `load_canonical_bundle()` and these primitives:
- `ExposureClock` (mask- and seam-guard-exact valid exposure + complete 0-Hz grids)
- `EventEpochEngine` (overlap-audited event PSTH, repeated-stim trials & onset epochs)
- `SubjectInferenceEngine` (`entity -> recording -> animal`, 0%-preserving composition,
  small-N gating, finite-sample-safe repeated-factor omnibus, coherent BH-FDR)
- `PhenotypeTaxonomyEngine` (group-blind anonymous waveform strata + exploratory RS/FS)
"""

from ..core.bundle import (
    BUNDLE_LOCK_NAME,
    CanonicalEphysBundle,
    bundle_lock_path,
    freeze_canonical_bundle,
    load_canonical_bundle,
)
from .events import (
    EventEpochEngine,
    extract_trial_number,
    resolve_ordered_epoch_phases,
    sort_trial_labels,
    trial_label_sort_key,
)
from .exposure import ExposureClock, has_sufficient_valid_duration, validate_min_valid_fraction
from .inference import (
    SUB_ANIMAL_CAUTION_MESSAGE,
    SubjectInferenceEngine,
    assert_inference_unit_table,
    bh_fdr,
    compute_unit_adaptation_slopes,
    fit_centered_slope,
    hedges_g,
)
from .taxonomy import PhenotypeTaxonomyEngine
from .writer import CustomAnalysisWriter

__all__ = [
    "BUNDLE_LOCK_NAME",
    "CanonicalEphysBundle",
    "CustomAnalysisWriter",
    "EventEpochEngine",
    "ExposureClock",
    "PhenotypeTaxonomyEngine",
    "SUB_ANIMAL_CAUTION_MESSAGE",
    "SubjectInferenceEngine",
    "assert_inference_unit_table",
    "bh_fdr",
    "bundle_lock_path",
    "compute_unit_adaptation_slopes",
    "extract_trial_number",
    "fit_centered_slope",
    "freeze_canonical_bundle",
    "has_sufficient_valid_duration",
    "hedges_g",
    "load_canonical_bundle",
    "resolve_ordered_epoch_phases",
    "sort_trial_labels",
    "trial_label_sort_key",
    "validate_min_valid_fraction",
]
