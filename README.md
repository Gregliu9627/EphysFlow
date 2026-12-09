# EphysFlow

**Version 2.0.0** · MIT License · Companion AI Skill: [`EphysFlow-Agent`](https://github.com/Gregliu9627/EphysFlow-Agent)

面向在体电生理（Plexon `.plx`/`.pl2`、SpikeGLX `*.ap.bin`/`*.lf.bin`、Open Ephys、NWB `.nwb`、Intan `.rhd`/`.rhs`、Blackrock `.ns1`–`.ns6`、Neuralynx `.ncs`、SpikeGadgets `.rec`、EDF/BDF 及 `.npy`/`.bin`/`.dat`；支持单电极、微丝阵列、四极体 Tetrode、高密度 64–384 通道硅电极）的**可复现、强护栏科研分析核心包**（CLI 同时支持 `ephys` 与 `ephysflow`）。

用 **1 张 Excel 实验登记表（`experiment_sheet.xlsx`）+ 9 条有状态 `ephys` 命令**，完成从分块流式质控、工频与漂移诊断、连续时间轴余弦过渡窗分选、强制人工波形审核与 SHA-256 锁定 **`CanonicalEphysBundle`（`bundle_lock.json`）**，到秒级标准下游统计与英文论文 Methods 草稿生成的全闭环。

---

## 一、快速上手

```bash
pip install ephysflow
# 或从源码开发安装: pip install -e .
ephys doctor

# 1. 扫描原始数据并生成 experiment_sheet.xlsx + project.yaml（支持 --file-glob 与 SpikeGLX ap/lf 自动配对）
ephys init --raw-dir /path/to/raw --out ./my_study --template evoked-psth

# 2. 在 experiment_sheet.xlsx 中明确填写：
#    - Hardware 表：experimental_design, electrode_type, sorting_mode, spike_reference, lfp_rereference_mode, tetrode_groups 等
#    - Recordings 表：group, animal_id, wb_input_reference / lfp_input_reference
#    - Events / Epochs / Regions / Geometry 表（注意：时间列请用纯秒数或文本格式 "05:00" / "5m"，系统会拦截 Excel 自动时间格式）

# 3. 预检质控、闭环坏通道降级、工频/漂移诊断、LFP 重参考与 1 kHz 降采样持久化 -> 生成 qc_report.html
ephys precheck ./my_study

# 4. 掩膜分选 + 波形提取（含可选通道级 MUA 备份流）-> 生成统一全队列 cohort_unit_review.html 后停机等待人工审核
ephys upstream ./my_study

# 5. 在浏览器审阅波形（含 0 µV 基线、µV 刻度、P2P 幅值与 0–25 ms ISI 直方图）并导出 curation_overrides.csv 后，冻结不可变数据包
ephys resume ./my_study --review-csv /path/to/curation_overrides.csv

# 6. CPU 秒级运行内置标准下游配方（无需重跑分选；严格 SUA 为 0 时可选 --use-mua-fallback）
ephys analyze ./my_study --recipe evoked-psth --event-name stim --pre-sec 5 --post-sec 5 --baseline-start-sec -5 --baseline-stop-sec 0 --response-start-sec 0 --response-stop-sec 5
ephys analyze ./my_study --recipe repeated-stim --event-name stim
ephys analyze ./my_study --recipe phase-pharmacology
ephys analyze ./my_study --recipe phenotype-compare
ephys analyze ./my_study --recipe lfp-spectral

# 7. 生成结题报告、精准英文 Methods 草稿与安全释放大缓存（prepared_wbc + sorter_work_*）
ephys status ./my_study
ephys report ./my_study
ephys clean ./my_study --apply
```

---

## 二、v2.0.0 核心科学护栏与高密度扩展能力

1. **硬件先于分选与高性能向量化参考（384 通道秒级）**：显式声明 `electrode_type` 与兼容 `sorting_mode`；CAR 与 CMR 严格区分；`ExactLocalReferenceRecording` 采用线性时间 `np.partition` 留一中位数与物理 $\mu\text{V}$ 增益归一化（384 通道 1 秒 CMR 从 86 s 提速至 ~0.23 s，加速 >370×）；离线参考前验证 `hardware_native` 与跨脑区安全；精确 `(inner, outer]` 环状局部参考绝不隐式扩径。
2. **分块流式质控与防误掩膜**：先去 DC 偏置再算 AC RMS；`standard` 档增加稳态 `robust_sd` MAD 比值筛选（检出断线 2000 µV 交流哼声与 0.1 µV 短路通道）并强制 `finite_fraction >= 0.999`；带通域分流伪迹检测 + 全时程闭环坏通道降级；漂移诊断使用局部谷值寻峰检测（真实捕获 30% 幅值下降）。
3. **连续时间轴余弦过渡窗分选与可选 MUA 备份**：分选前先做通道中位数中心化再用 `TaperedMaskRecording`（确保 `boundary_exclusion_ms >= silence_taper_ms`）；ISI 违例率扣除 `censored_period_ms` 死时间；波形模板采用 `±2` 采样点逐脉冲谷值对齐、单调外推幅值截断与 0–25 ms ISI 直方图；支持 `enable_channel_mua: true` 生成锁定通道级 MUA 备份流（`channel_mua_spikes.parquet`）。
4. **强制人工 SUA 审核与全队列统一审核 UI**：`ephys upstream` 自动生成单文件全队列 `derivatives/cohort_unit_review.html` 与逐记录 `unit_review.html`，每张单元卡片内置 `0 µV` 虚线、显式 `µV` 纵轴刻度、P2P 徽章及红色不应期标记的 `0–25 ms` ISI 直方图；严格绑定 `experiment_sheet_sha256`、`qc_lfp_config_sha256` 与 `bundle_lock.json` SHA-256。
5. **严禁伪重复、0% 丢行、LOAO-ARI 与小样本透明诊断**：
   - `SubjectInferenceEngine` 强制 `entity → recording → animal` 三层等权聚合（含 `(channel_i, channel_j)` 通道对实体与 `sd/sem/iqr/ci95_low/ci95_high/min_achievable_p_value/alpha_0p05_achievable` 诊断）；
   - `PhenotypeTaxonomyEngine` 强制行序不变性（按 `unit_key` 排序）与留一动物交叉验证 `leave_one_animal_out_ari`；`aggregate_composition` 自动剔除 `waveform_invalid`/`waveform_ambiguous` 质控哨兵并保留完整 `animal × cluster` 0% 网格；
   - 重复因子交互检验在 $6 \le N < 10$ 使用动物级精确置换、$10 \le N < 30$ 使用有限样本 $F$ 校正的 `bias_reduced` GEE，并核验 `fit.converged`。
6. **LFP 空间重参考、无偏连接性与 1 kHz 锁定迹线（Zero-Fork 扩展）**：
   - 显式 `lfp.rereference_mode`（`none | car | cmr | bipolar_adjacent | local_laplacian_1d`）与 `volume_conduction_risk` 审计；
   - 支持 Welch 与 Multitaper DPSS 谱估计、带缺口剔除与对数密度加权的 1/f 拟合、低采样率 `covered_band_power_fraction`；
   - 向量化 $O(C)$ STFT + `next_fast_len` Hilbert 多干净段加权耦合（64 通道 ~1.5 s），新增无偏 **`wpli_debiased`**、**`ppc`** 与 Hipp 正交化 **`orth_amplitude_envelope_correlation`**；
   - 持久化压缩 1 kHz LFP 迹线 `lfp_trace_1khz.npz`、分阶段 `lfp_epoch_band_power.parquet`、逐通道尺度不变 LZC 与边带校验 PAC (`lfp_state_windows.parquet`) 及无偏 Vinck **`spike_field_ppc.parquet`**；支持 `bundle.compute_event_pre_onset_phases(band_hz=...)` 与 `bundle.compute_spike_field_ppc(bands=...)` 零分叉按需计算。
7. **事务式自定义下游写入器 (`CustomAnalysisWriter`)**：支持零 `spikeinterface` 轻量导入下游，自动原子写入 `.parquet`/`.csv` 配对、图表、SHA-256 清单与回滚保护。

> **资源建议**：上游分块质控与分选内存占用恒定；若对 384 通道高密度硅电极长时程（如 ≥2 小时）记录开启 `lfp.persist_decimated_trace: true` 持久化 1 kHz LFP 迹线，建议工作站配备 ≥32–64 GB 内存。
