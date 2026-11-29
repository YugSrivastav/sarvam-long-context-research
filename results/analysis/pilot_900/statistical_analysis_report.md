# Pilot-900 Statistical Analysis Report

**Scope & Design Note:** Exploratory 10-question cross-lingual long-context pilot (`N = 900` canonical runs; `10` distinct SQuAD/XQuAD-IN `question_id` clusters evaluated across `3` languages [`bn`, `hi`, `ta`], `3` evidence positions [`10%`, `50%`, `90%`], up to `4` target sequence lengths [`4096`, `8192`, `12288`, `16384`], `2` tracks, and `2` RoPE configurations). All primary metrics retain every canonical run (`0` exclusions, no manual post-hoc corrections).

---

## 1. Statistical Methodology & Power Constraints

1. **Cluster Unit of Independence:** Observations sharing a `question_id` (across languages, evidence positions, and paired conditions) are statistically dependent because they evaluate the same underlying translated question and evidence passage. Accordingly, all primary variance estimates and paired inference aggregate first to the **`question_id` cluster mean** (`N_clusters = 10`, `df = 9`), with balanced `n_pairs` per question for every contrast.
2. **Clustered Bootstrap Confidence Intervals:** Nonparametric `10,000`-iteration percentile bootstrap resampling over `question_id` clusters (`seed = 20261125`). At each resample iteration, 10 question IDs are drawn with replacement and pooled across all runs belonging to the sampled clusters.
3. **Paired Effect Sizes (`Cohen's dz`) & Win/Tie/Loss:** Computed on the `10` paired question-level mean differences (`B - A`):
   - `mean_diff = mean(diff_q)`
   - `cluster_sd_diff = sample_sd(diff_q, ddof=1)`
   - `cohens_dz = mean_diff / cluster_sd_diff` (omitted when `cluster_sd_diff == 0`)
   - `q_win_tie_loss`: count of questions where `B > A`, `B == A`, or `B < A` (floating-point tolerance `1e-12`).
4. **Statistical Limitations (Critical Caveat):**
   - With `N_clusters = 10` questions (`3`–`4` per language for exact-substring subsets), statistical power is low, percentile bootstrap intervals can be narrow or zero-width on sparse binary outcomes (`EM` has only `1/900` positive hits), and **no claims of broad cross-lingual generalization or strong significance testing are warranted**.
   - Multiple subgroup comparisons (by language, length, and position) are exploratory and unadjusted for multiplicity.

---

## 2. Primary Paired Contrast A — Track B YaRN (`yarn_scale2`) vs Track B Native (`native`)

Both configurations share **identical prompt hashes** at every matched cell (`360` matched pairs total across `4K`, `8K`, `12K`, `16K`; `36` pairs per question). Above `8192` tokens (`n_ctx_train = 8192`), `native` (`freq_scale = 1.0`) is explicitly labeled as **unscaled RoPE extrapolation beyond the training context**, whereas `track_b_scaled` uses `yarn_scale2` (`freq_scale = 0.5`, `ext_factor = 1.0`).

### Table A1: Overall, Window-Stratified, and Context-Length Contrasts (`B = YaRN`, `A = Native`)

| Contrast | Subgroup | `n_pairs` | Native F1 (`A`) | YaRN F1 (`B`) | `ΔF1 (B - A)` | Cluster `SD(Δ)` | `Cohen's dz` | 95% Clustered Bootstrap CI | Question `W/T/L` | EM `Δ` (`W/T/L`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| All `4K–16K` | `ALL` | 360 | 0.045217 | 0.052075 | +0.006859 | 0.014325 | +0.4788 | `[-0.000586, +0.016044]` | `5 / 2 / 3` | `+0.002778` (`1/9/0`) |
| Within Training Window (`<=8K`) | `4K_8K` | 180 | 0.088316 | 0.087641 | -0.000675 | 0.031702 | -0.0213 | `[-0.017548, +0.019342]` | `2 / 2 / 6` | `0.0` (`0/10/0`) |
| **Beyond Training Context (`>8K`)** | `12K_16K` | 180 | 0.002117 | 0.016509 | **+0.014392** | 0.016260 | **+0.8851** | **`[+0.005550, +0.024200]`** | **`6 / 4 / 0`** | `+0.005556` (`1/9/0`) |
| Matched `@ 4096` | `seq4096` | 90 | 0.095963 | 0.098559 | +0.002595 | 0.068715 | +0.0378 | `[-0.038803, +0.043999]` | `4 / 2 / 4` | `0.0` (`0/10/0`) |
| Matched `@ 8192` | `seq8192` | 90 | 0.080668 | 0.076723 | -0.003945 | 0.057241 | -0.0689 | `[-0.039768, +0.028149]` | `2 / 3 / 5` | `0.0` (`0/10/0`) |
| Matched `@ 12288` | `seq12288` | 90 | 0.001058 | 0.015697 | **+0.014638** | 0.018141 | **+0.8069** | **`[+0.004882, +0.025669]`** | **`5 / 5 / 0`** | `0.0` (`0/10/0`) |
| Matched `@ 16384` | `seq16384` | 90 | 0.003176 | 0.017322 | **+0.014146** | 0.029154 | **+0.4852** | **`[+0.001370, +0.032949]`** | **`4 / 6 / 0`** | `+0.011111` (`1/9/0`) |

**Interpretation:**
- **Within the training context (`<=8K`):** YaRN causes minimal aggregate change in normalized F1 (`Δ = -0.000675`, `dz = -0.0213`, CI spanning zero `[-0.0175, +0.0193]`). By language at `8192` (Table A2), Hindi exhibits a negative paired shift (`Δ = -0.052726`, CI `[-0.105867, -0.017359]`, `0/3/7` win/tie/loss), partially offset by Bengali (`+0.034574`) and Tamil (`+0.006318`).
- **Beyond the training context (`12K–16K`):** Unscaled native extrapolation suffers total or near-total collapse (`F1 = 0.001058` at `12K`, `0.003176` at `16K`). YaRN consistently outperforms unscaled extrapolation across questions (`6` wins, `4` ties, `0` losses across `12K_16K`; `ΔF1 = +0.014392`, `dz = +0.8851`), including the pilot's single EM hit (`seq16384`). Nevertheless, YaRN's absolute `12K–16K` F1 (`0.0157–0.0173`) drops roughly **82%–84%** below its own `4K` score (`0.0986`), showing that inference-time YaRN preserves valid target-script output without restoring `4K` QA performance.

### Table A2: Track B YaRN - Native Stratified by Language (`30` pairs/row, `10` clusters)

| `seq_len` | `lang` | Native F1 (`A`) | YaRN F1 (`B`) | `ΔF1 (B - A)` | `dz` | 95% CI | `W/T/L` |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 4096 | `bn` | 0.084158 | 0.123813 | +0.039655 | +0.2204 | `[-0.056402, +0.153926]` | `3/5/2` |
| 4096 | `hi` | 0.125153 | 0.122618 | -0.002534 | -0.0130 | `[-0.123854, +0.106659]` | `3/4/3` |
| 4096 | `ta` | 0.078579 | 0.049244 | -0.029335 | -0.2188 | `[-0.115417, +0.041212]` | `2/5/3` |
| 8192 | `bn` | 0.055688 | 0.090261 | +0.034574 | +0.3693 | `[-0.016182, +0.091819]` | `3/6/1` |
| 8192 | `hi` | 0.104075 | 0.051348 | -0.052726 | -0.6523 | `[-0.105867, -0.017359]` | `0/3/7` |
| 8192 | `ta` | 0.082242 | 0.088561 | +0.006318 | +0.0709 | `[-0.044051, +0.055561]` | `2/5/3` |
| 12288 | `bn` | 0.000000 | 0.006061 | +0.006061 | +0.3162 | `[0.000000, +0.018182]` | `1/9/0` |
| 12288 | `hi` | 0.003175 | 0.030029 | +0.026855 | +0.7331 | `[+0.007528, +0.049980]` | `5/5/0` |
| 12288 | `ta` | 0.000000 | 0.011000 | +0.011000 | +0.4110 | `[0.000000, +0.027667]` | `2/8/0` |
| 16384 | `bn` | 0.000000 | 0.033333 | +0.033333 | +0.3162 | `[0.000000, +0.100000]` | `1/9/0` |
| 16384 | `hi` | 0.009529 | 0.018633 | +0.009104 | +0.2862 | `[-0.008755, +0.027843]` | `3/6/1` |
| 16384 | `ta` | 0.000000 | 0.000000 | 0.000000 | — | `[0.000000, 0.000000]` | `0/10/0` |

### Table A3: Track B YaRN - Native Stratified by Evidence Position (`30` pairs/row)

| `seq_len` | `pos` | Native F1 (`A`) | YaRN F1 (`B`) | `ΔF1 (B - A)` | `dz` | 95% CI | `W/T/L` |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 4096 | 10% | 0.098779 | 0.066378 | -0.032401 | -0.3711 | `[-0.087488, +0.006135]` | `2/5/3` |
| 4096 | 50% | 0.054147 | 0.117549 | +0.063402 | +0.5101 | `[-0.009021, +0.136799]` | `6/3/1` |
| 4096 | 90% | 0.134964 | 0.111749 | -0.023215 | -0.2391 | `[-0.072492, +0.040280]` | `1/2/7` |
| 8192 | 10% | 0.092050 | 0.077382 | -0.014668 | -0.1504 | `[-0.069722, +0.040623]` | `2/5/3` |
| 8192 | 50% | 0.039325 | 0.054058 | +0.014733 | +0.3602 | `[-0.005676, +0.041471]` | `4/4/2` |
| 8192 | 90% | 0.110630 | 0.098730 | -0.011900 | -0.1195 | `[-0.075707, +0.039171]` | `3/3/4` |
| 12288 | 10% | 0.000000 | 0.031059 | +0.031059 | +0.5893 | `[+0.003925, +0.065207]` | `4/6/0` |
| 12288 | 50% | 0.000000 | 0.004943 | +0.004943 | +0.4714 | `[0.000000, +0.012109]` | `2/8/0` |
| 12288 | 90% | 0.003175 | 0.011087 | +0.007913 | +0.3361 | `[-0.005920, +0.022175]` | `3/6/1` |
| 16384 | 10% | 0.002020 | 0.006481 | +0.004461 | +0.3816 | `[0.000000, +0.011869]` | `2/8/0` |
| 16384 | 50% | 0.002381 | 0.007769 | +0.005388 | +0.5364 | `[0.000000, +0.012087]` | `3/7/0` |
| 16384 | 90% | 0.005128 | 0.037716 | +0.032588 | +0.3705 | `[+0.001932, +0.088998]` | `4/6/0` |

---

## 3. Contrasts B & C — Context-Length Transitions

Each step pairs adjacent sequence lengths (`90` pairs = `9` `lang × pos` runs per question × `10` questions). Note that `track_b_native` `8192 -> 12288` crosses the model's `n_ctx_train = 8192` boundary without RoPE scaling.

| Family / Condition | Transition | `n_pairs` | Shorter F1 (`A`) | Longer F1 (`B`) | `ΔF1 (B - A)` | Cluster `SD(Δ)` | `dz` | 95% CI | `W/T/L` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `B`: Track A Native | `4096 -> 8192` | 90 | 0.110850 | 0.072959 | -0.037892 | 0.096110 | -0.3943 | `[-0.098662, +0.009334]` | `2 / 3 / 5` |
| `B`: Track B Native | `4096 -> 8192` | 90 | 0.095963 | 0.080668 | -0.015295 | 0.045181 | -0.3385 | `[-0.043111, +0.010129]` | `3 / 3 / 4` |
| `B`: Track B Native (`>8K` boundary) | `8192 -> 12288` | 90 | 0.080668 | 0.001058 | **-0.079610** | 0.130794 | **-0.6087** | **`[-0.160115, -0.013441]`** | **`0 / 3 / 7`** |
| `B`: Track B Extrapolation | `12288 -> 16384` | 90 | 0.001058 | 0.003176 | +0.002118 | 0.007990 | +0.2651 | `[-0.002116, +0.006838]` | `2 / 7 / 1` |
| `C`: Track B YaRN | `4096 -> 8192` | 90 | 0.098559 | 0.076723 | -0.021835 | 0.087996 | -0.2481 | `[-0.072635, +0.029483]` | `2 / 2 / 6` |
| `C`: Track B YaRN (`>8K` boundary) | `8192 -> 12288` | 90 | 0.076723 | 0.015697 | -0.061027 | 0.135403 | -0.4507 | `[-0.145316, +0.003810]` | `3 / 3 / 4` |
| `C`: Track B YaRN | `12288 -> 16384` | 90 | 0.015697 | 0.017322 | +0.001626 | 0.041759 | +0.0389 | `[-0.018671, +0.029095]` | `1 / 4 / 5` |

- **Steepest degradation occurs at `8192 -> 12288` under both conditions:** `-0.079610` (`0/3/7`, every non-tied question declines) for unscaled extrapolation, and `-0.061027` (`3/3/4`) under YaRN (`ta`: `-0.077561`, 95% CI `[-0.159227, -0.009455]`).

---

## 4. Contrast D — Exploratory Distractor Source (`Track B Dakshina` vs `Track A XQuAD`, Native `<=8K`)

Note: Track A and Track B differ in distractor domain (`XQuAD Wikipedia` vs `Dakshina Wikipedia`) rather than prompt hashes, making this strictly an **exploratory track comparison**.

| Slice | `n_pairs` | Track A F1 | Track B F1 | `ΔF1 (B - A)` | `SD(Δ)` | `dz` | 95% CI | `W/T/L` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| All `4K/8K` | 180 | 0.091905 | 0.088316 | -0.003589 | 0.027028 | -0.1328 | `[-0.020808, +0.010650]` | `3 / 3 / 4` |
| `@ 4096` | 90 | 0.110850 | 0.095963 | -0.014887 | 0.058436 | -0.2548 | `[-0.051914, +0.014052]` | `5 / 3 / 2` |
| `@ 8192` | 90 | 0.072959 | 0.080668 | +0.007709 | 0.046053 | +0.1674 | `[-0.015188, +0.037525]` | `3 / 3 / 4` |
| `4K/8K (bn)` | 60 | 0.059464 | 0.069923 | +0.010459 | 0.094272 | +0.1109 | `[-0.047361, +0.064992]` | `3 / 6 / 1` |
| `4K/8K (hi)` | 60 | 0.138892 | 0.114614 | -0.024278 | 0.047357 | -0.5127 | `[-0.054253, -0.000151]` | `1 / 3 / 6` |
| `4K/8K (ta)` | 60 | 0.077358 | 0.080411 | +0.003053 | 0.044599 | +0.0685 | `[-0.023396, +0.027793]` | `3 / 5 / 2` |

Aggregate F1 between Track A and Track B at `4K–8K` differs by less than `0.004` (`[-0.0208, +0.0107]`), indicating broadly comparable difficulty at matched budgets while showing minor Hindi preference for Track A distractors (`-0.0243`).

---

## 5. Contrast E — Evidence Position Effects (`10%`, `50%`, `90%`)

| Condition | `pos10` F1 | `pos50` F1 | `pos90` F1 | `pos50 - pos10` (`dz`, 95% CI, `W/T/L`) | `pos90 - pos50` (`dz`, 95% CI, `W/T/L`) | `pos90 - pos10` (`dz`, 95% CI, `W/T/L`) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `track_a_native` (`n=60`/pos) | 0.082057 | 0.093159 | 0.100497 | `+0.011102` (`+0.143`, `[-0.0309, +0.0600]`, `4/3/3`) | `+0.007338` (`+0.179`, `[-0.0164, +0.0307]`, `4/4/2`) | `+0.018440` (`+0.310`, `[-0.0129, +0.0569]`, `3/3/4`) |
| `track_b_native` (`n=60`/pos) | 0.095414 | **0.046736** | **0.122797** | **`-0.048679`** (`-0.443`, `[-0.1184, -0.0016]`, `1/4/5`) | **`+0.076062`** (`+0.707`, `[+0.0229, +0.1442]`, `7/3/0`) | **`+0.027383`** (`+0.752`, `[+0.0079, +0.0497]`, `6/3/1`) |
| `track_b_native_extrapolation` (`n=60`/pos) | 0.001010 | 0.001190 | 0.004151 | `+0.000180` (`+0.316`, `[0.0, +0.0005]`, `1/9/0`) | `+0.002961` (`+0.286`, `[-0.0024, +0.0093]`, `2/7/1`) | `+0.003141` (`+0.312`, `[-0.0020, +0.0093]`, `2/7/1`) |
| `track_b_scaled` (`n=120`/pos) | 0.045325 | 0.046080 | 0.064821 | `+0.000754` (`+0.025`, `[-0.0187, +0.0168]`, `5/2/3`) | `+0.018741` (`+0.328`, `[-0.0054, +0.0558]`, `4/3/3`) | `+0.019496` (`+0.286`, `[-0.0138, +0.0628]`, `4/2/4`) |

- In `track_b_native` (`<=8K`), a pronounced U-shaped serial-position pattern emerges: middle (`50%`) placement scores `0.046736` vs `0.095414` at `10%` and `0.122797` at `90%` (`pos90 - pos50 = +0.076062`, `7/3/0` question wins/ties/losses). Interestingly, `track_a_native` exhibits only a weak recency gradient (`0.082 -> 0.093 -> 0.100`), suggesting distractor domain coherence or document boundaries interact with lost-in-the-middle behavior.

---

## 6. Per-Question Summary (All 10 Pilot Questions)

Across the `10` questions (`per_question_paired_comparison.csv`), signal is concentrated in `4`–`5` questions while `2` questions (`57108c95b654c5140001f979` and `5733d249d058e614000b6331`) record `F1 = 0.0` across all `36` native and `36` YaRN Track B runs (`90` runs each overall):

| `question_id` | Track B Native `<=8K` F1 (`n=18`) | Track B YaRN `<=8K` F1 (`n=18`) | Track B Extrap `>8K` F1 (`n=18`) | Track B YaRN `>8K` F1 (`n=18`) | Track B `YaRN - Native` `>8K ΔF1` | Native `8K -> 12K ΔF1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `56bec2013aeaaa14008c9375` | 0.372264 | 0.356048 | 0.008547 | 0.055556 | +0.047009 | -0.401509 |
| `56d9c5e7dc89441400fdb7dc` | 0.011867 | 0.011728 | 0.000000 | 0.000000 | 0.000000 | -0.008230 |
| `56e7578a37bdd419002c3eab` | 0.064983 | 0.053391 | 0.007335 | 0.031021 | +0.023686 | -0.026936 |
| `56f89a959b226e1400dd0ca1` | 0.019601 | 0.010007 | 0.000000 | 0.000000 | 0.000000 | -0.020683 |
| `57108c95b654c5140001f979` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `57291beb1d04691400779056` | 0.025070 | 0.047354 | 0.000000 | 0.014140 | +0.014140 | -0.008230 |
| `5729f1fcaf94a219006aa6d5` | 0.237125 | 0.218955 | 0.005291 | 0.026235 | +0.020944 | -0.175838 |
| `5729fb003f37b31900478627` | 0.152248 | 0.104851 | 0.000000 | 0.031603 | +0.031603 | -0.154674 |
| `5730b6592461fd1900a9cfcf` | 0.000000 | 0.074074 | 0.000000 | 0.006541 | +0.006541 | 0.000000 |
| `5733d249d058e614000b6331` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Notice that whenever a question achieves non-zero F1 under YaRN at `>8K` (`6` of `10` questions), it improves over unscaled native extrapolation without a single question-level reversal (`6/4/0` win/tie/loss).
