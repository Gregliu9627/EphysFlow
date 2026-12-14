# EphysFlow

**Version 2.0.3** · MIT License · PyPI: [`ephysflow`](https://pypi.org/project/ephysflow/) · Companion AI Skill: [`EphysFlow-Agent`](https://github.com/Gregliu9627/EphysFlow-Agent)

**EphysFlow** is a reproducible, QC-first, animal-level in-vivo extracellular electrophysiology pipeline and downstream statistical engine built for real-world neuroscience workflows.

It supports **multi-format recordings** (Plexon `.plx`/`.pl2`, SpikeGLX `*.ap.bin`/`*.lf.bin`, Open Ephys binary & `.continuous`, NWB `.nwb`, Intan `.rhd`/`.rhs`, Blackrock `.ns1`–`.ns6`, Neuralynx `.ncs`, SpikeGadgets `.rec`, EDF/BDF, and raw `.npy`/`.bin`/`.dat`) across **all probe topologies** (single electrodes, microwire arrays, tetrodes, and high-density 64–384 channel silicon probes).

With **1 Excel study workbook (`experiment_sheet.xlsx`) + 9 stateful CLI commands (`ephys` / `ephysflow`)**, EphysFlow takes you end-to-end from streaming channel QC, line-noise and drift diagnostics, continuous-timeline tapered spike sorting, and mandatory human waveform curation to a SHA-256-locked **`CanonicalEphysBundle` (`bundle_lock.json`)**, CPU-fast animal-level downstream analysis, and an auto-populated manuscript **Methods** draft.

---

## Quick Start

```bash
pip install ephysflow
# Or install latest GitHub main directly:
# pip install "git+https://github.com/Gregliu9627/EphysFlow.git"
# Or install in editable mode from source:
# pip install -e .

# 0. Verify Python environment, sorters, and GPU availability
ephys doctor

# 1. Scan raw recordings and scaffold experiment_sheet.xlsx + project.yaml
#    (supports --file-glob and automatic SpikeGLX *.ap.bin / *.lf.bin pairing)
ephys init --raw-dir /path/to/raw --out ./my_study --template evoked-psth

# 2. Fill in experiment_sheet.xlsx:
#    - Hardware sheet: experimental_design, electrode_type, sorting_mode,
#      spike_reference, lfp_rereference_mode, tetrode_groups / sorting_groups, etc.
#    - Recordings sheet: group, animal_id, wb_input_reference / lfp_input_reference
#    - Events / Epochs / Regions / Geometry sheets
#      (use plain seconds or Text-formatted "05:00" / "5m"; Excel auto-time cells are caught fail-closed)

# 3. Streaming QC, closed-loop bad-channel demotion, mains/drift audit, LFP re-referencing
#    & 1 kHz trace persistence -> generates derivatives/qc_report.html
ephys precheck ./my_study

# 4. Masked spike sorting + waveform extraction (with optional channel-level MUA backup)
#    -> generates unified derivatives/cohort_unit_review.html and pauses for human curation
ephys upstream ./my_study

# 5. Inspect candidate waveforms in any browser (0 µV baseline, µV scale bar, P2P badge,
#    0–25 ms ISI histogram), export curation_overrides.csv, and freeze the immutable bundle
ephys resume ./my_study --review-csv /path/to/curation_overrides.csv

# 6. Run built-in downstream statistical recipes in seconds on CPU (zero re-sorting;
#    add --use-mua-fallback when strict curated SUA == 0, or --inference-level both for exploratory sensitivity)
ephys analyze ./my_study --recipe evoked-psth --event-name stim \
  --pre-sec 5 --post-sec 5 --baseline-start-sec -5 --baseline-stop-sec 0 \
  --response-start-sec 0 --response-stop-sec 5
ephys analyze ./my_study --recipe repeated-stim --event-name stim
ephys analyze ./my_study --recipe phase-pharmacology
ephys analyze ./my_study --recipe phenotype-compare
ephys analyze ./my_study --recipe lfp-spectral

# 7. Inspect study status, generate HTML summary + English Methods draft, and reclaim sorting caches
ephys status ./my_study
ephys report ./my_study
ephys clean ./my_study --apply
```

---

## Core Scientific Guardrails & High-Density Capabilities

1. **Hardware-First Topology & Vectorized 384-Ch Referencing (>370× faster)**
   - Explicitly validates `electrode_type` against compatible `sorting_mode` branches (`per_channel`, `tetrode`, `grouped`) and forbids silent `auto` guessing.
   - Strictly separates leave-one-out CAR (mean) vs. CMR (median); `ExactLocalReferenceRecording` uses linear-time `np.partition` leave-one-out medians in physical µV (384 channels × 1 s at 30 kHz runs in ~0.23 s vs. ~86 s naive).
   - Verifies `hardware_native` acquisition status before offline re-referencing, blocks unintended cross-region CAR/CMR, enforces exact `(inner_um, outer_um]` local-geometry annuli with zero hidden radius expansion, and disables Kilosort4 internal `do_CAR`.
2. **Streaming Chunked QC, Timeline Continuity & Drift Audit**
   - Removes DC offsets prior to AC RMS, screens broken/hum and shorted contacts via stationary `robust_sd` MAD ratios (`standard` profile) with `finite_fraction >= 0.999`, and applies band-aware artifact detection with closed-loop bad-channel demotion.
   - Fails closed on multi-segment files, Plexon `.plx` paused slow-block drift, Open Ephys timestamp discontinuities (while supporting constant-step decimated streams), and Excel auto-formatted `datetime.time` traps.
   - Detects slow amplitude/micromotion drift using local trough peak finding rather than raw threshold-crossing counts.
3. **Continuous-Timeline Tapered Sorting & Optional Channel MUA Backup**
   - Centers channels by median and silences masked artifact spans on the native continuous acquisition axis via half-cosine `TaperedMaskRecording` (eliminating step-filter ringing while preserving real elapsed time for Kilosort4 drift tracking; enforces `boundary_exclusion_ms >= silence_taper_ms`).
   - Accounts for Hill et al. (2011) `censored_period_ms` dead-time in ISI refractory violations, uses local spatial neighborhood PCA (`max_isolation_channels=8`) on high-density probes for Mahalanobis `isolation_distance` / `l_ratio`, aligns templates to per-spike troughs (`±2` samples), and supports locked channel-level MUA backup (`enable_channel_mua: true`).
4. **Mandatory Human SUA Curation & Fail-Closed SHA-256 Provenance**
   - `ephys upstream` generates both unified `derivatives/cohort_unit_review.html` and per-recording `unit_review.html` offline review apps with `0 µV` dashed baselines, explicit µV scale labels, peak-to-peak badges, `0–25 ms` ISI histograms, and `localStorage` autosave.
   - Binds raw WBC/LFP files, `experiment_sheet.xlsx`, QC/LFP config, sorting outputs, human curation CSVs, and `bundle_lock.json` into an unbroken SHA-256 chain with transactional rollback on failure.
5. **Anti-Pseudoreplication Primary Inference + Pragmatic Exploratory Sensitivity**
   - `SubjectInferenceEngine` enforces strict equal-weight 2-stage primary aggregation (`entity -> recording_id -> animal_id`), complete 0%-preserving `animal × cluster` composition grids (excluding `waveform_invalid` / `waveform_ambiguous` sentinels), small-N power gates (`min_achievable_p_value`, `alpha_0p05_achievable`), and Benjamini–Hochberg FDR (`fdr_q_value`).
   - `PhenotypeTaxonomyEngine` enforces row-order invariance and Leave-One-Animal-Out Adjusted Rand Index (`leave_one_animal_out_ari >= 0.70`).
   - Finite-sample-safe `repeated_factor_omnibus` automatically selects exact 2^N sign-flip tests (paired), exact animal permutations (`6 ≤ N < 10`), or bias-reduced GEE with finite-cluster F-tests (`10 ≤ N < 30`).
   - Opt-in `--inference-level sub_animal|both` retains sub-animal exploratory analyses for low-N pilot studies while stamping mandatory `PSEUDOREPLICATION_CAUTION` metadata, warnings, and report banners.
6. **LFP Spatial Re-Referencing, Unbiased Connectivity & Strictly Causal Pre-Onset Phase**
   - Supports explicit `lfp.rereference_mode` (`none | car | cmr | bipolar_adjacent | local_laplacian_1d`) with `volume_conduction_risk` tracking.
   - Provides Welch and DPSS Multitaper PSD estimation (tracking `psd_method_used` on short-span fallbacks), notch-excluded log-density-weighted 1/f fitting, and low-Nyquist `covered_band_power_fraction`.
   - Vectorized O(C) STFT + `next_fast_len` Hilbert multi-span coupling computes coherence, imaginary coherency, Vinck debiased `wpli_debiased`, unbiased windowed `ppc`, and Hipp symmetric `orth_amplitude_envelope_correlation` with relative `float32` collinearity floors.
   - Persists dual zero-phase (`traces_uV`) and strictly causal forward-FIR (`causal_traces_uV`) 1 kHz traces (`lfp_trace_1khz.npz`), epoch-resolved band power, scale-invariant LZC + sideband-validated PAC (`lfp_state_windows.parquet`), and Vinck `spike_field_ppc.parquet`, plus on-demand `bundle.compute_event_pre_onset_phases(band_hz=...)` (0.0-bit post-onset leakage) and `bundle.compute_spike_field_ppc(bands=...)`.
7. **Zero-`spikeinterface` Downstream API & Transactional `CustomAnalysisWriter`**
   - `ephysflow.downstream` imports cleanly without `spikeinterface` or `neo` and provides `ExposureClock`, `EventEpochEngine`, `SubjectInferenceEngine`, `PhenotypeTaxonomyEngine`, and `CustomAnalysisWriter` (thread- and OS-process-safe atomic staging via `fcntl.flock`).

---

## Companion AI Research Agent

Want an AI coding assistant (Claude Code, Codex, Cursor, or Antigravity) to guide study setup, QC inspection, and bespoke downstream modeling without ever bypassing EphysFlow's scientific guardrails?

See **[`EphysFlow-Agent`](https://github.com/Gregliu9627/EphysFlow-Agent)** — an open-source Agent Skill powered by `ephysflow`, complete with domain reference manuals, adaptable analysis playbooks, and a 4,100+ line independent statistical & Zero-Fork AST exit validator.

---

## Resource Notes

- Upstream chunked QC and spike sorting operate with bounded memory overhead.
- When `lfp.persist_decimated_trace: true` is enabled on long high-density recordings (e.g., 384 channels × ≥2 hours), 32–64 GB workstation RAM is recommended for full-recording 1 kHz trace arrays.
