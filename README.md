# EphysFlow

**Version 2.0.4** · MIT License · PyPI: [`ephysflow`](https://pypi.org/project/ephysflow/) · Companion AI Skill: [`EphysFlow-Agent`](https://github.com/Gregliu9627/EphysFlow-Agent)

**EphysFlow** is a reproducible, QC-first, animal-level in-vivo extracellular electrophysiology pipeline and downstream statistical engine built for real-world neuroscience workflows.

It supports **multi-format recordings** (Plexon `.plx`/`.pl2`, SpikeGLX `*.ap.bin`/`*.lf.bin`, Open Ephys binary & `.continuous`, NWB `.nwb`, Intan `.rhd`/`.rhs`, Blackrock `.ns1`–`.ns6`, Neuralynx `.ncs`, SpikeGadgets `.rec`, EDF/BDF, and raw `.npy`/`.bin`/`.dat`) across **all probe topologies** (single electrodes, microwire arrays, tetrodes, and high-density 64–384 channel silicon probes).

With **1 Excel study workbook (`experiment_sheet.xlsx`) + stateful CLI commands (`ephys` / `ephysflow`)**, EphysFlow takes you end-to-end from streaming channel QC, line-noise and drift diagnostics, continuous-timeline tapered spike sorting, and mandatory human waveform curation to a SHA-256-locked **`CanonicalEphysBundle` (`bundle_lock.json`)**, CPU-fast animal-level downstream analysis, and an auto-populated manuscript **Methods** draft.

---

## Upgrading PLX studies to 2.0.4

Keep the original workbook and raw recordings. Check the time bases before rerunning `ephys precheck`, `ephys upstream`, manual waveform review and `ephys resume` in that order. Earlier PLX locks use an obsolete packet index and time origin. Recheck downstream tables after rebuilding. A locked study from another file format retains its original provenance.

* **Clock.** PLX events default to acquisition seconds (`Recordings.event_timebase=plx`), including older workbooks. If events were already aligned to WB sample zero, set `recording` explicitly. Epochs default to `epoch_timebase=recording`. Use `plx` for absolute epoch boundaries. `END` is the measured WB end. Compiled events, epochs, masks and spikes use WB sample zero. `wb_first_tick_s` records the original WB start. LFP coverage uses the FP minus WB start offset. A manual marker delay is a separate experimental assumption.
* **Import.** Restart the same interrupted `init` to resume successful PLX inventories under `.init-progress`. Check `Recordings.inspection_error` for unreadable inputs. All-PLX imports with no readable files fail. Full signal continuity is checked at precheck.
* **Integrity.** `ephys status PROJECT` checks the content of QC products. `--quick-qc` checks presence only and reports `present_unverified`. Status marks historical non-PLX projects that have a verified lock and lack the current QC inventory as `legacy_locked`. Cache reuse always checks SHA-256, including waveform NPZ, QC summaries and paired CSV/Parquet tables. A failed integrity check requires a new precheck.
* **Power.** The primary `lfp.notch_mode` remains off by default. Under moderate or high mains interference, the default `lfp.notch_sensitivity` comparison uses the same channel set and masks for both settings. See `lfp/lfp_notch_sensitivity.{csv,parquet}` and the QC report. Set `lfp.notch_sensitivity: false` to omit this extra computation. Inspect absolute band power, its fraction and total 1–100 Hz power together. `valid_duration_s` is unmasked epoch duration. `psd_span_duration_s` sums clean spans contributing to the estimate. `n_psd_windows` counts estimator windows.
* **Direction.** Use a numeric `Recordings.group_index` for every group to specify order. The first group is the reference in a two-group comparison. Explicit `compare_groups(group_order=...)` takes precedence. Otherwise the default is Vehicle then Drug, Pre then Post for those exact pairs, and sorted labels for other cohorts. Verify `contrast_comparison` minus `contrast_reference` before interpreting signs.
* **Repeated measurements.** Friedman tests with three conditions and at most 20 complete subjects use exact within-subject rank permutations with ties. Other designs use the chi-square approximation. The attainable minimum follows the same method. For interactions across three or more paired conditions, report shared trial levels, complete subjects and exclusions. Within-subject permutations assume exchangeable centered condition profiles under the interaction null. The minimum sample-size gate still applies.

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
#    -> resolve any pending split_review.html pairs first, then use the current cohort_unit_review.html
ephys upstream ./my_study

# 5. Decide each pending candidate, enter a reviewer name and export curation_overrides.csv.
#    Freeze the primary population of retained grade A units for graded runs.
ephys resume ./my_study --review-csv /path/to/curation_overrides.csv --unit-scope primary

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

## Viewing downstream figures

After human review and locking, run the desired `ephys analyze` recipes and then `ephys report ./my_study`. Open `derivatives/summary_report.html` to see current results. New runs put the following figures first when the relevant measurements are available.

| Recipe | Publication panels |
| --- | --- |
| `evoked-psth` | Unit heatmap, animal time courses, response distribution and animal means |
| `repeated-stim` | Trial heatmap, animal trajectories, trial counts and adaptation slopes |
| `phase-pharmacology` | Paired rate scatter, distribution of changes and animal trajectories for the first two phases |
| `phenotype-compare` | Waveform features, width distributions and assigned fractions |
| `lfp-spectral` | Absolute and relative band power by animal |

Each recipe writes 183 mm plates under `derivatives/recipes/<recipe>/figures/publication_*` in PDF, editable SVG and 350 dpi PNG. A companion JSON in the recipe directory lists the source CSVs and caption. The row map `publication_*_rows.csv` links heatmap rows to recordings and unit keys. A grey cell lacks a usable observation. Colour ranges saturate at the rounded-up 99th percentile of absolute changes, with a 1 Hz minimum. Evoked rows use the displayed responses for ordering within recordings. The plots are descriptive. Treat animals as biological replicates.

Earlier files in `derivatives/report_figures/` remain available for existing notebooks. Keep the adjacent folders for downloads. Regenerate the report after changing the lock or analysis. For trial rasters, two-condition comparisons, sliding windows and spike–field PPC see the [companion Agent presets](https://github.com/Gregliu9627/EphysFlow-Agent/blob/main/references/publication-presets.md).

## Advanced analyses after waveform review

Run the optional presets on a locked project or derivatives directory. Use actual event names and protocol windows. The default is all tiers. Keep the output separate for every review scope. The derivatives root, its ancestors and the entire metadata, recordings and recipes trees are protected from advanced output writes.

```bash
ephys advanced PROJECT --tier p0 --output-dir PROJECT/custom_analysis/profiles
ephys advanced PROJECT --tier all --event-name VISUAL --compare-event OMITTED \
  --output-dir PROJECT/custom_analysis/advanced
```

* P0 exports individual profiles, waveform and firing-pattern clustering, odd/even event responses and joint profiles. A 16-channel array can use the same analyses. Clustering can return no supported split. Optional `--umap` requires `pip install ".[embedding]"` from this checkout.
* P1 uses trials shared by simultaneous units for PCA, demixing, correlograms, ensemble screening, blocked prediction and Poisson encoding. Optional `--targets labels.csv` takes exactly `recording_id,event_id,target`. Add `--continuous` for numeric regression. With at least ten admissible shifts, `shift_q95` reports the upper observed score bounding the empirical 95th percentile (NumPy `higher`).
* P2 uses mapped simultaneous regions for lag analysis and reduced-rank prediction. Add `--csd-axis y_um` or `x_um` only after verifying probe orientation. Field curvature is a relative measure along the probe. CSD requires `hardware_native` on the acquisition stream (`lfp_input_reference` for separate LFP, `wb_input_reference` for wideband-derived LFP) and no offline rereferencing.

Check `analysis_status.csv`, `session_coverage.csv` and `cluster_selection.csv` before using the figures. The tables and PDF, SVG and PNG panels are descriptive. Keep units nested within recordings and animals. Cluster assignments cannot establish cell identity. Within-session predictions cannot establish causal connections. The companion Agent includes a [guide and exit audit](https://github.com/Gregliu9627/EphysFlow-Agent/blob/main/references/advanced-analysis.md).

## Reading a graded SUA review

New real sorting runs use the declared electrode type in the workbook. For Neuropixels, declare `silicon_probe` and explicitly set `quality.profile: neuropixels` in the pipeline YAML. The default `hardware` profile follows the workbook. Choose thresholds before looking at stimulus responses. Use a fresh project for regrading an archived study and keep the original lock.

| Grade | Human action | Use after Retain |
|---|---|---|
| A | Review | Primary and extended analyses |
| B | Review uncertain or incomplete evidence | Extended analysis only |
| C | Review warnings and document disagreements | Audit only |
| D | Excluded during screening | None |

The older `auto_tier` field still determines eligibility for review. The `quality_grade` field controls which retained units enter a graded bundle. Legacy ungraded tables preserve their original interpretation. A recording with no retained A units has no primary SUA estimate. To evaluate sensitivity, use the same verified CSV with `--unit-scope extended` on a separate copy of the matching pre-review project. Keep the two locks and outputs separate.

In the offline HTML, expand a card to inspect available contact waveforms, binned amplitude and firing rate, autocorrelation, and a comparison with a nearby cluster (cross-correlation, PCA and overlap in each direction). Single channels have limited spatial evidence. For `microwire` or `single` groups with multiple contacts, quality policy v3 requires both `strict_sua` and a passing local separation score for A. A missing score in these groups limits a candidate to B or lower. Existing locks retain their recorded grades. Applying the revised policy requires a new upstream run and review. Tetrodes require four contacts for A. Dense probes require physical geometry and local separation. Neuropixels adds early-to-late footprint stability and requires a good Kilosort4 label when that sorter is used. The default local separation threshold is 0.90. It measures nearest-neighbor agreement on balanced waveform samples, not spike-level precision.

The refractory screen counts within-segment spike pairs at 1, 1.5, 2 and 2.5 ms. It adjusts exposure for dead time and gaps and uses a one-sided Poisson upper bound with a Bonferroni correction over usable windows. The defaults are 90% confidence and a 10% contamination target. `insufficient` means even zero violations cannot reach the target. `not_supported` means the observed violations do not support the target. `supported` depends on the model assumptions. Correlated firing, drift and sorting errors can invalidate an estimate. Always inspect the other evidence as well.

To find missed waveforms, click **Next pending** on the sticky toolbar or press **P** outside a text field. The page clears the search and recording filters, shows pending cards in the current sort order and highlights the next one. Use **R** or **E** to decide and advance. Exporting with unfinished cards takes you to the first pending card. Export again after the last decision. This navigation preserves notes and decisions.

### Microwire coincidence and interference review

Real sorting with `electrode_type: microwire` uses hardware policy v5. The screen runs once per recording after all sorting jobs, including per-channel sorts. The scanner uses spike times and raw WB samples without event labels or reviewer decisions. Existing frozen studies remain readable. Reprocessing an older project requires new evidence and human review. Keep the old lock and use a separate project for comparisons.

- **Cross-contact matches** compares different peak contacts on overlapping clean spans of at least 200 ms. Both units need at least 50 detections in those spans. Matches are one-to-one within ±0.1 ms. A pair appears when at least half of either train matches. Each control circularly shifts one train within each common segment by ±20.5, ±37.25, ±61.75 or ±79.5 ms. If hits reach twice the maximum control, a unit with at least 50% matches is capped at C. Its less-overlapping peer is capped at B. These conservative eligibility rules cannot distinguish a shared spike source from an artifact or true synchrony. No automatic merging occurs. Inspect both templates and the shared exposure.
- **Shared peak** shows a recording-level screen of the raw WB signal before offline referencing. For 3–64 usable contacts sampled at ≥10 kHz, the scanner uses at least 12 joint clean, disjoint 1 s Hann windows, stratified over the recording with an upper bound of 240 windows or 3072 contact-windows. It searches the intersection of 2–8 kHz, the waveform band and frequencies below 0.45 times the sample rate, requiring at least 300 Hz of bandwidth. Up to five peaks separated by ≥75 Hz must exceed the local median power density 50–200 Hz away by ≥15 dB and reach a median pairwise magnitude-squared coherence of 0.8. Expand each peak to inspect the sampled ±100 Hz RMS over time. Short-lived interference can be missed. An unavailable screen is inconclusive.
- **Phase preview** displays original, predicted and residual means on the same clean snippets, which can differ from the main template. The prediction uses other contacts at the same time, with complex gains learned on the opposite half of the recording. It requires ≥6 windows per half, consistent dominant peaks and spatial gain similarity ≥0.9, no offline rereference and ≥20 matched snippets. The band extends ±200 Hz around the training peak and fades to zero by ±350 Hz. A time-offset control moves each prediction by 100–400 ms within its clean window. Flank amplitude averages sine fits with a quadratic trend over [−1, −0.4) and [0.6, 1.8) ms. Short snippets cannot resolve nearby lines. A residual can still contain artifacts and lose biological signal. The screen leaves original waveforms, spike times, reference and review decisions intact. Only the timing rule above can change the eligibility grade.

`microwire_overlaps` and `microwire_spectrum` are CSV/Parquet evidence pairs in the sorting folder, bound to the sorting manifest. A high-coherence peak alone never changes a grade. All numerical screening cutoffs are operational heuristics and require validation for other hardware. For background on shared noise and inter-electrode correlation, see [Paralikar et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19394363/).

### Possible split units before waveform review

Check the upstream message first. When a run reports pending pairs, open `derivatives/split_review.html`. Each pair starts pending. Compare the common contacts, cross-correlogram and time-binned rates. Choose **Separate** or **Merge**, enter your name and export `pair_decisions.csv`. Use **Next pending** to find missed cards. Leave unresolved pairs pending if the evidence is unclear. A unit can enter only one merge per round.

For an older graded project with the original sorting evidence, run the first command to create or refresh the page. A retrospective screen leaves the previous lock unchanged. The second command requires a complete human export, the source workbook, the matching pipeline configuration and access to the original recordings.

```bash
ephys split-review ./my_study
ephys apply-pairs ./my_study --pair-csv /path/to/pair_decisions.csv --out ./my_study_round2
```

The output must be a new project. Re-extraction uses the same masks and exact spike times. Merges pool the two spike trains without shifting or discarding spikes. Each merged unit has a new identifier, two recorded parents and no inherited Kilosort label. Recompute isolation against the updated roster, refractory evidence, overlap screens and grades. Even if every pair stays separate, use the new project for the next review. If new pairs appear, resolve them first. Otherwise inspect **every** waveform in its new `derivatives/cohort_unit_review.html` and export a fresh `curation_overrides.csv` before running `ephys resume`. Pair decisions confer no SUA approval.

The split screen is exploratory. Within one recording and one sorting mask, it compares grade A/B clusters with at least 50 clean spikes each. Both peak contacts must be present in the common spatial evidence. Template and peak-to-peak footprint cosine similarities must each reach 0.85. Alignment up to 0.10 ms only affects template comparison. A coincidence within ±0.5 ms rules out this merge route. The existing overlap screen remains separate.

The expected count for |lag| < 2 ms uses local rates in one-second bins within each clean span. At least eight expected pairs are required. The pooled fraction of ISIs below 2 ms must be at most 1%. Central counts must be at most 20% of the smaller of the local expectation and the width-scaled 4–24 ms flanks. For a flank estimate below eight, a **weak flanks** advisory additionally requires zero short pooled ISIs and zero central pairs. Common inhibition, changing rates and sparse data can mimic a trough. These thresholds are review heuristics. They do not establish identity or calibrated error rates. Low-rate units, excluded clusters, different masks and waveforms with insufficient contact overlap may escape screening.

The lock records the screening policy and counts before analysis-scope filtering. For reviewed pairs it also pins the evidence, decisions, parent identities and pooled spike hashes. A missing historical screen is reported as unavailable. For background on template-based sorting and curation see [Kilosort4](https://www.nature.com/articles/s41592-024-02232-7) and [SpikeInterface](https://spikeinterface.readthedocs.io/en/0.103.2/api.html). The thresholds above are specific to EphysFlow.

### Neuropixels AP quality and SUA review

For a confirmed Neuropixels recording, use `silicon_probe` in the hardware sheet. Keep coordinates in µm and identify shanks where applicable. Set the pipeline configuration before precheck.

```yaml
quality:
  profile: neuropixels
  neuropixels_adc_mode: audit
  min_local_separation: 0.90
```

- **Audit** preserves the 10% repeat gate by default. Open `derivatives/qc_report.html` for continuous holds, excess zero steps and high-frequency power relative to the probe and nearby contacts. Digital quantization can produce frequent consecutive equal values.
- **Guarded** is experimental. Set `neuropixels_adc_mode: guarded` only for a separate comparison with integer AP data and physical geometry. This can rescue contacts between 10% and 15% repeats under the stock threshold. Other rejection criteria still apply. The full scan revokes exceptions with continuous holds of at least 0.5 ms. Changing the contact set can change local reference neighbors, spike sorting and unit identifiers.
- **Neuropixels policy v4** screens all clusters within a recording, including separate sorting jobs. It counts one-to-one matches within ±0.5 ms on common clean spans. Both trains need at least 50 spikes there. At least 50% coverage of a train limits that unit to C or D and its partner to B or lower. The time-shift counts are descriptive controls. A coincidence flag alone cannot establish that two clusters represent one cell.
- In `cohort_unit_review.html`, choose **Overlapping spikes** and **View peer** to inspect peak waveforms on shared scales. **RP insufficient** means the available sample could not support the specified refractory bound even with zero violations. **RP not supported** means the observed violations failed the bound with sufficient opportunity. The 0.90, 0.85 and 0.80 previews change only the local separation cutoff. They leave grades, decisions and CSV exports intact.
- The sorting directory contains `unit_overlaps` and `quality_sensitivity` as CSV and Parquet. The first includes flagged pairs only. The second includes all clusters before human review. Only reviewed A units enter primary analyses. Extended analyses also allow reviewed B units. Regrading requires an independent project, fresh precheck, upstream processing and a new human review. Never transfer labels across sorts using numeric IDs.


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
