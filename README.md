# E000032 — Product units with ternary exponents: readable formulas without loss?

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000032 |
| Techniques | product units (log-domain multiplication), ternary exponents (straight-through), neural multiplication unit (NMU), extrapolation, exact formula recovery, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Ternary exponents recover the exact function on the three representable formulas: median extrapolation nRMSE 9e-7, 2e-7 and 2e-7 (training inputs in [0.5, 2], test inputs in [2, 8]), 10^4 to 10^5 times lower than dense exponents (ratios 8.5e-5, 1.1e-5, 9.9e-6; Holm p < 0.0001 for each, 10 seeds with a new data draw each); Post-hoc functional recovery (extrapolation nRMSE < 1e-3) is 8, 10 and 10 of 10 seeds for the ternary unit on the three tasks, against 0 of 10 for dense exponents and 0 of 10 for the MLP on all three; the dense-exponent unit never becomes exact (median 2-7e-2 outside the training range); The straight-through ternary training finds the right integer exponents including negative ones (division) in every seed of the two ratio tasks, where the NMU cannot (median extrapolation nRMSE 10.6 and 281) / − The pre-registered readability criterion is not met (exact recovery in 2, 1 and 1 of 10 seeds): the rule counts a formula copied into several units as a failure, and a post-hoc diagnosis (results/diagnosis.md) shows the copies; a readable single formula would need a pruning step not tested here; Synthetic, noise-free, author-designed formulas with positive inputs: the result shows representability and trainability, not behaviour on measured data; the tasks were chosen so that the ternary exponents can represent them; The control formula x1^2/x2 is not representable and the ternary unit fails on it (extrapolation nRMSE 0.77); the best learning rates of the logmul arms (0.055 to 0.084) are near the upper edge of the searched range (0.1) |
| Potential benefits | A product-unit layer with ternary exponents can discover and extrapolate simple multiplicative laws with division exactly, and the exponent matrix is readable; useful as a building block for formula-discovery networks if duplicated units are pruned |
| Processing time | 00:32:20 |
| Conclusion | H1 is supported by a very large margin, but the pre-registered readability criterion is not met. On the three ternary-representable formulas the extrapolation nRMSE of the ternary-exponent product unit is 1e-5 to 1e-4 of that of the dense-exponent unit (ratios 8.5e-5, 1.1e-5 and 9.9e-6; Holm p < 0.0001 for each; 10 seeds, a new data draw per seed): median 9e-7, 2e-7 and 2e-7 against 6.6e-2, 3.2e-2 and 2.0e-2. The criterion 'exact recovery of the formula in at least 8 of 10 seeds' as defined is not met (2, 1 and 1 of 10) because the network spreads the formula over several identical units, which the 5%-contribution rule counts as a failure; a post-hoc count of seeds with extrapolation nRMSE below 1e-3 gives 8, 10 and 10 of 10 (not pre-registered). On the control formula x1^2/x2, which a ternary exponent cannot represent, the ternary unit fails (median extrapolation nRMSE 0.77 against 0.022 for dense exponents), and the NMU, which cannot divide, fails on both ratio tasks, as designed. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | interpretable models, symbolic regression, neural arithmetic |
| Relevance at conclusion | 2.35 |
| Relevance at last commit | 2.35 |
| DOI (Zenodo) | [10.5281/zenodo.25643951](https://doi.org/10.5281/zenodo.25643951) (all versions); v1.0.0: [10.5281/zenodo.25643952](https://doi.org/10.5281/zenodo.25643952) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000032](https://huggingface.co/datasets/Vigomba/experimentsAI-E000032) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 00:32:20 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; the four tasks ran in parallel, so the wall time was about 8 min; the post-hoc diagnosis re-trains 30 models and is not in the run log) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `c056ccd` (pushed to `origin/exp/E000032` before the first tuning run).

## 1. Intention and hypothesis

A product unit computes z = Π xᵢ^{aᵢ} = exp(Σ aᵢ log xᵢ). If every exponent is in {−1, 0, +1} the unit is a formula a person can read (a product of inputs and divisions), and with straight-through training the exponents can be exactly integers. E000019-r2 showed that dense-exponent units help on formulas that are products or powers. The question is whether restricting the exponents to {−1, 0, +1} loses accuracy and extrapolation, and whether it recovers the exact formula; the literature has units that multiply (NMU, which cannot divide) and units with real exponents (NPU), but we found no ternary-exponent version.

- **Tasks (4, noise-free, 5 inputs, new data draw per seed):** `prod3` = x₁x₂x₃; `ratio` = x₁x₂/x₃; `ratio2` = x₁/(x₂x₃); `sqratio` = x₁²/x₂ (the exponent 2 is **not** ternary-representable: control task). Irrelevant inputs have exponent 0. Training and interpolation inputs are log-uniform in [0.5, 2]; extrapolation inputs in [2, 8].
- **Arms (4):** `logmul_dense` (4 product units with real exponents + linear readout), `logmul_tern` (same, exponents ternary with straight-through estimator), `nmu` (neural multiplication unit, Madsen and Johansen: Π(mᵢxᵢ + 1 − mᵢ), m ∈ [0, 1], sparsity regularizer; cannot divide, by design), `mlp` (64-64 SiLU on log inputs, the dense reference of E000012/E000019).
- **Primary metric:** extrapolation nRMSE (RMSE over the standard deviation of the test targets) at the end of training; 10 seeds, each with its own data draw, paired by seed for the comparison of two arms.
- **Confirmatory family (Holm over 3 representable tasks, two-sided, TOST margin ±10% on the ratio):** extrapolation nRMSE of `logmul_tern` over `logmul_dense`, geometric mean of the per-seed ratios. Rule: Holm-significant and |ratio − 1| ≥ 10% → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** the ratio differs from 1 by at least 10% on at least one task. **H0:** all three are equivalent within ±10%.
- **Readability criterion (descriptive, fixed in advance):** exact recovery of the formula by `logmul_tern` in at least 8 of 10 seeds on every representable task. Exact recovery: the dominant unit (largest |readout weight| × standard deviation of its output) has exponents equal to the true vector (dense and NMU: every entry within 0.1 of an integer and the rounded vector equal to the truth), and the other units carry less than 5% of its contribution. Not defined for `mlp`; for `nmu` it is false on tasks with negative exponents.
- **Exploratory (no correction):** recovery counts with Clopper-Pearson intervals for every arm and task; interpolation nRMSE and the ternarization gap; the control task `sqratio` (expected: ternary cannot represent x₁²; the gap is reported, not tested); `nmu` and `mlp` against `logmul_dense`; divergence rates.
- **Expectation written before the run:** `logmul_tern` recovers `prod3`, `ratio` and `ratio2` exactly in most seeds and extrapolates far better than dense exponents (which fit the training range but drift outside); `nmu` recovers `prod3` and fails on the two ratio tasks; `sqratio` shows a large ternarization gap.
- **Source of the question / literature (two real searches, 2026-12-25):** the NMU multiplies subsets of inputs and extrapolates but learning division is impractical (Madsen and Johansen 2001.05016); the NPU learns arbitrary power functions with real exponents (Heim et al. 2006.01681); robustly learning division remains a challenge (Mistry et al. 2110.05177). No work was found with ternary exponents in a product unit.

## 2. Methodology

### 2.1 Data
Synthetic, generated at run time (`src/main.py`): 2 000 training, 1 000 validation, 5 000 interpolation test and 5 000 extrapolation test points per draw; noise-free; the target is the exact product. Because the data are author-designed and noise-free (rigor item 8), the results say how well each layer can represent and recover formulas of this form, not how it behaves on measured data.

### 2.2 Training and tuning (fixed before the first run, `configs/protocol.yaml`)
Full-batch AdamW, 1 500 steps, cosine to 10%, fp32. **Per (task, arm):** 12 random-search trials of lr, weight decay and one arm-specific third hyperparameter (init std of the exponents for the two logmul arms, sparsity regularizer for `nmu`, init gain for `mlp`: three hyperparameters for every arm) with **independent draws per (task, arm)**, each **as long as the final run**, tuning seed 1000 (data draw of that seed), validation nRMSE; the **3 best trials re-run with tuning seeds 1001 and 1002**; winner = lowest mean log validation nRMSE; then 10 final seeds (0–9, each its own data draw). The selection uses interpolation (validation) data only; extrapolation data are never used for tuning.

### 2.3 Statistics
Per task, the per-seed log ratio of extrapolation nRMSE, `logmul_tern` over `logmul_dense` (same data draw), paired t-test, 95% CI, Holm over 3, TOST margin ±ln 1.10.

### 2.4 Reproduce
```bash
cd experiments/E000032-ternary-exponent-product-units
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted and no run diverged. Seconds per run were not a measured outcome.

### 3.1 Per-cell results

Median over 10 seeds; exact recovery as defined in section 1 (dominant unit has the true exponents, other units under 5% of its contribution).

| Task | Arm | interp nRMSE (median) | extrap nRMSE (median) | exact recovery (of 10) [95% CI] | diverged |
|---|---|---|---|---|---|
| prod3 | logmul_dense | 1.76e-03 | 6.58e-02 | 1 [0.00, 0.45] | 0 |
| prod3 | logmul_tern | 5.08e-07 | 9.26e-07 | 2 [0.03, 0.56] | 0 |
| prod3 | nmu | 2.93e-04 | 1.12e-04 | 1 [0.00, 0.45] | 0 |
| prod3 | mlp | 6.15e-03 | 1.37e+00 | n/a | 0 |
| ratio | logmul_dense | 2.18e-03 | 3.18e-02 | 1 [0.00, 0.45] | 0 |
| ratio | logmul_tern | 1.46e-07 | 2.39e-07 | 1 [0.00, 0.45] | 0 |
| ratio | nmu | 4.83e-01 | 1.06e+01 | 0 [0.00, 0.31] | 0 |
| ratio | mlp | 6.14e-03 | 3.49e-01 | n/a | 0 |
| ratio2 | logmul_dense | 8.82e-04 | 1.99e-02 | 1 [0.00, 0.45] | 0 |
| ratio2 | logmul_tern | 1.49e-07 | 1.61e-07 | 1 [0.00, 0.45] | 0 |
| ratio2 | nmu | 5.11e-01 | 2.81e+02 | 0 [0.00, 0.31] | 0 |
| ratio2 | mlp | 4.54e-03 | 2.98e-01 | n/a | 0 |
| sqratio | logmul_dense | 1.25e-03 | 2.24e-02 | 0 [0.00, 0.31] | 0 |
| sqratio | logmul_tern | 1.81e-01 | 7.70e-01 | 0 [0.00, 0.31] | 0 |
| sqratio | nmu | 4.23e-01 | 3.55e+00 | 0 [0.00, 0.31] | 0 |
| sqratio | mlp | 2.84e-03 | 3.53e-01 | n/a | 0 |

### 3.2 Confirmatory comparison

Confirmatory: extrapolation nRMSE ratio logmul_tern / logmul_dense (paired by seed; < 1 = ternary better), Holm over 3, TOST margin ±10%

| Task | ratio (95% CI) | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|
| prod3 | 8.5e-05 [5.68e-06, 0.00127] | 0.0000 | 0.0000 | 1.0000 | difference |
| ratio | 1.08e-05 [5.33e-06, 2.19e-05] | 0.0000 | 0.0000 | 1.0000 | difference |
| ratio2 | 9.86e-06 [4.53e-06, 2.15e-05] | 0.0000 | 0.0000 | 1.0000 | difference |

**Reading by the pre-registered rule** (Holm-significant and |ratio − 1| ≥ 10%: difference): all three are **differences**, with the ternary unit's extrapolation error 10^4 to 10^5 times lower. H1 is supported.

### 3.3 Readability criterion (pre-registered, descriptive)

Readability criterion (logmul_tern recovers the exact formula in at least 8 of 10 seeds on every one of the 3 representable tasks): **not met** (prod3: 2/10, ratio: 1/10, ratio2: 1/10).

**The criterion is not met as defined.** The post-hoc diagnosis (`scripts/diagnose_recovery.py`, `results/diagnosis.md`, written after seeing this result, retraining 30 models, not bit-identical to the stored runs) shows why: in almost every seed the formula appears in two or three of the four units with identical ternary exponent vectors and the readout weights split between them (for example, `ratio`, seed 0: units 2, 3 and 4 all have exponents [1, 1, −1, 0, 0], readout 0.46, 0.29, 0.25), so the function is exact (extrapolation nRMSE about 2e-7) but the 5%-contribution rule reports a failure. Counting, post hoc and without a pre-registered threshold, the seeds with extrapolation nRMSE below 1e-3 in the stored runs: `logmul_tern` 8, 10 and 10 of 10 on `prod3`, `ratio` and `ratio2` (the two failures on `prod3` have 3.7e-3 and 1.0e-2 in the re-run: the formula is found but a fourth unit carries a residual term); `logmul_dense` 0, 0 and 0; `nmu` 7, 0 and 0; `mlp` 0, 0 and 0. A readable single formula would need a pruning or merging step for duplicated units, which was not tested.

#### Exploratory and unexpected findings

Interpolation nRMSE ratio, ternary over dense exponents (exploratory):

Exploratory ternarization gap on interpolation (median interp nRMSE ratio logmul_tern / logmul_dense):

| Task | ratio |
|---|---|
| prod3 | 0.000288 |
| ratio | 6.69e-05 |
| ratio2 | 0.000169 |
| sqratio | 145 |

- The ternary unit is also far better on interpolation for the representable tasks (ratios 3e-4, 7e-5, 2e-4) and much worse on the non-representable control `sqratio` (145 times worse; extrapolation nRMSE 0.77): restricting exponents to {−1, 0, +1} helps exactly when the formula is representable.
- The dense-exponent unit has interpolation nRMSE of about 1e-3 on every representable task but never becomes exact (median extrapolation nRMSE 2e-2 to 7e-2).
- The NMU recovers `prod3` (7 of 10 seeds with extrapolation nRMSE < 1e-3, median 1.1e-4) and fails on both ratio tasks, as designed; the MLP on log inputs extrapolates poorly on all tasks (median 0.30 to 1.37).
- The best learning rates of the logmul arms (0.055 to 0.084) are near the upper edge of the searched range (0.1).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** Each of the 10 seeds has its own data draw (new inputs from the same log-uniform distribution) and its own initialization (there is no fixed train/validation/test split: every draw makes its own split); the formula, the input ranges and the tasks are fixed, so intervals describe draw and initialization variance for these four formulas only.
- **Tuning.** 12 trials per (task, arm), independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates; the same number of tuned hyperparameters per arm, but the third one is arm-specific. Selection uses validation (interpolation) error, so an arm may be selected for fit in the training range, not for extrapolation; that is intended.
- **Untuned settings.** Number of units (4), readout, steps (1 500), input ranges and the recovery tolerances (0.1; 5%) are fixed, not tuned; a different tolerance changes the recovery counts.
- **Power.** The ratio of extrapolation nRMSE can span orders of magnitude between arms; the log-scale paired test and the ±10% margin make the equivalence test strict, and with a small variance in log space the verdict may be a difference even for small ratios.
- **Data realism.** Synthetic, noise-free, author-designed formulas with positive inputs; real measurements with noise, offsets and negative values are not covered. The result is a statement about representability and recovery.
- **Baselines.** NMU is used as designed (no division, sparsity regularizer from its paper, no curriculum); `nmu` failing on the ratio tasks is by design, not evidence that it is weaker where it applies. A stronger baseline (NPU, NRU) is not run.
- **Multiple comparisons.** Holm over the 3 representable tasks; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Four formulas, five inputs, positive inputs, one layer type; no deep stacks, no noise, no real data.
- **Results-time caveats.** The readability criterion was defined before the run and turned out to be mis-specified for a layer of interchangeable units; it is reported as not met and the post-hoc functional count is labeled as such. Tasks are noise-free and built to be representable, so the large ratios measure representability and trainability, not accuracy on measured data. The learning rates of the logmul arms are near the top of the searched range.

### 3.5 Findings registered
- **F-134 (positive):** ternary exponents extrapolate 10^4 to 10^5 times better than dense exponents on representable formulas (Holm p < 0.0001).
- **F-135 (negative):** the pre-registered readability criterion is not met (2, 1, 1 of 10) because formulas are copied into several units; functionally 8, 10, 10 of 10 (post hoc).
- **F-136 (negative):** the ternary unit fails on the non-representable control; the NMU fails on division, as designed.

## 4. Paper draft

**Abstract.** Product units compute exp(sum a_i log x_i); with exponents restricted to {-1, 0, +1} they are readable formulas, and we found no ternary-exponent version in the literature (the NMU cannot divide, the NPU uses real exponents). On noise-free synthetic formulas with five inputs (x1x2x3, x1x2/x3, x1/(x2x3) and the non-representable control x1^2/x2), 12 independent tuning trials per arm, 10 seeds with a new data draw each, and extrapolation test inputs outside the training range, ternary exponents trained with a straight-through estimator extrapolate 10^4 to 10^5 times better than dense exponents (extrapolation nRMSE ratio 8.5e-5, 1.1e-5, 9.9e-6; Holm p < 0.0001). The pre-registered criterion of exact recovery in at least 8 of 10 seeds is not met (2, 1, 1 of 10) because the formula is copied into several units; post hoc, 8, 10 and 10 of 10 seeds reach extrapolation nRMSE below 1e-3. On the non-representable control, ternary exponents fail.

**Discussion.** Restricting product-unit exponents to {−1, 0, +1} turns an approximate fit into an exact function whenever the target formula is representable: the dense-exponent unit fits the training range to about 1e-3 but its exponents are not integers, so errors of 2-7% appear outside it, while the ternary unit extrapolates to 1e-7. The price is that representability is a hard requirement (the control formula with a squared input fails). The pre-registered attempt to call this a *readable* formula by exact recovery of the dominant unit did not hold up, because the optimizer copies the formula into several of the four units; the exponent matrix is nevertheless readable (rows equal to the true vector), and a merge step would give one formula per task. The result concerns clean synthetic data with positive inputs.

**Conclusion.** Ternary exponents give exact extrapolation on representable multiplicative laws; formula readability needs a duplicate-unit merge that this experiment did not test.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, synthetic author-designed setting scored below it; A: "no measurable practical gain" = 0, narrow toy setting = 1; C: "niche" = 1, "active" = 3). Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.5 = 0.625 + 0.750 + 0.450 + 0.125 + 0.150 + 0.250 = 2.350. ERS = **2.35** (N 2.5, E 3.0, R 3.0, TRL 3 -> T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The NMU multiplies but cannot divide (2001.05016), the NPU learns real exponents (2006.01681) and division remains hard (2110.05177); the two 2026-12-25 searches (snippet-level) found no product unit with ternary exponents: a combination not found, on author-designed synthetic formulas. |
| E evidence | 3.0 | 10 seeds per cell with a new data draw each and independent 12-trial tuning draws; the three confirmatory ratios are 8.5e-5, 1.1e-5 and 9.9e-6 (Holm p < 0.0001); scored 3.0 because the effect is enormous but the data are synthetic noise-free formulas built to be representable, and the pre-registered readability criterion was not met (2, 1 and 1 of 10 exact recoveries). |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit c056ccd); one-command script; no download (synthetic data); 0.5 h of summed run time (8 min wall) on one consumer GPU, run once without interruption; the post-hoc diagnosis script re-trains 30 models and is not part of the run log; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on synthetic formulas; no application. |
| A applicability | 1.0 | Practical gain: none yet; usable as a building block for readable formula discovery on clean positive data, which is a narrow toy setting without measured data. |
| C timeliness | 2.5 | Neural arithmetic units and symbolic-regression networks are an active but modest topic (NMU/NPU 2020-2021, a 2025 domain-mixed unit and several 2025-2026 symbolic-regression papers in the searches). |

Search queries: "neural multiplication unit NMU neural power unit NPU exact exponent learning division extrapolation arithmetic"; "ternary exponents product unit interpretable formula discovery log-domain layer quantized exponents".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| **E000032 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."

<!-- END:ers-validation -->

## 6. References
1. Madsen, Johansen. Neural Arithmetic Units (arXiv:2001.05016).
2. Heim, Pevný, Šmídl. Neural Power Units (arXiv:2006.01681).
3. Mistry et al. Learning division with neural arithmetic (arXiv:2110.05177).
4. E000019-r2, E000012-r2 and E000052 (this repository), parents.
