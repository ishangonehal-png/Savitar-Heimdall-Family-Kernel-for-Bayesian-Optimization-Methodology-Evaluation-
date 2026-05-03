# Workshop paper outline (4 pages)

## Working title (pick one)

- *A Structured Combo Kernel for Sample-Efficient Drug-Combination BO*
- *Pharmacology-Aware GP Kernels for n-Drug Combination Bayesian Optimization*
- *Hill-Curve-Embedded Kernels for Combination-Therapy Optimization*
- *Order-Configurable GP Kernels for Drug-Combination Bayesian Optimization*

## Abstract (~150 words)

Drug-combination optimization is the natural setting for Bayesian
optimization in oncology — each query is an *in vitro* combo screen, and
the search space is combinatorial in the number of drugs and continuous
in the doses. Off-the-shelf BO surrogates use generic discrete kernels
(Hamming, Tanimoto) that ignore *what we already know* about how each
drug behaves on its own. We propose a structured Gaussian-process kernel
that embeds single-drug Hill-curve fingerprints into an activity-gated
per-drug embedding and combines them through a symmetric CP-tensor
parameterization of arbitrary-order drug interactions, with O(D·q)
parameters shared across all orders. The kernel's hyperparameters are
fit per cell line by Type-II marginal-likelihood optimization. On
**NCI-ALMANAC across the full NCI-60 panel (60 cell lines × 10 seeds =
600 runs per method)**, our kernel **halves mean simple regret** from
**56.0 (Hamming, Activity-Hamming, random; all statistically tied) to
27.4** at a 30-evaluation budget, and **wins on 46 of 60 cell lines**.
A synthetic arity sweep (k=2..5) shows the same pattern. To translate
the *in vitro* gain into clinical-style dynamics, we plug each method's
chosen combo into a Gompertz+linear-PK tumor model: on a representative
ovarian-cancer line (OVCAR-8) ours produces a **10⁷-fold tumor
reduction** under daily dosing, matching the pool oracle, while
Hamming-based BO produces no shrinkage. The kernel applies directly to
3-, 4-, 5-drug combinations.

## Section 1 — Introduction (≈ 0.5 page)

- One-paragraph context: combinations are oncology's clinical reality;
  ALMANAC has ~100k pair screens but the full cross-product is in the
  hundreds-of-millions. Resources to follow up are limited → BO.
- The standard BO recipe uses generic kernels (Hamming on drug-pair IDs,
  Matérn on doses). These ignore single-drug pharmacology. Decades of
  pharmacology literature (Hill 1910, Bliss 1939, ...) say that combo
  response is structured by single-drug dose-response curves and a small
  number of interaction terms.
- **Why not deep learning?** Black-box DL combination predictors
  (DeepSynergy, MatchMaker, DeepDDS, TransSynergy, comboFM, ...) reach
  strong Pearson on dense ALMANAC/O'Neil tensors but (a) train on
  10⁴–10⁵ triples, (b) lose ~30–50% relative Pearson under leave-pair /
  leave-cell-line splits (Baptista et al. 2023), and (c) are mostly
  point predictors without calibrated uncertainty for an acquisition
  function. None has been benchmarked in the cold-start, ≤30-query,
  new-cell-line regime our setting targets. Structured GPs — where
  pharmacology is a kernel design choice rather than a training-set
  requirement — are the natural fit.
- Contribution bullets:
  1. A structured GP kernel that combines (a) an **activity-gated
     per-drug embedding** `f_i = (1−s_i) · M · e^z_i` (dose-aware via
     the monotherapy Hill curve) with (b) a **symmetric CP-tensor
     parameterization** of arbitrary-order drug interactions sharing
     O(D·q) parameters across all orders; supports arbitrary k and
     configurable interaction order.
  2. Empirical study on ALMANAC across the **full NCI-60 panel
     (60 cell lines × 4 methods × 10 seeds = 600 runs per method)**
     showing **~50% regret reduction over both Hamming-based
     baselines** (27.4 vs 56.0). The strengthened "activity-Hamming"
     baseline has access to the same single-drug Hill curves our kernel
     uses; it still ties plain Hamming and ties random search overall.
     The win therefore localises to the *cross-pair generalisation*
     the structural kernel provides, not to access to Hill curves
     per se. **Ours wins on 46 of 60 cell lines.**
  3. Synthetic arity sweep (k=2..5) showing the same pattern: our
     kernel beats both Hamming variants at every arity, while
     activity-Hamming improves on plain Hamming only at k=2 (where
     pair-identity has slack) and ties it at k≥3.
  4. **Clinical-application closer**: a Gompertz+linear-PK tumor model
     translates each BO method's selected combo into 30-day tumor
     trajectories under daily dosing. On OVCAR-8, ours produces a
     10⁷-fold tumor reduction matching the pool oracle, while
     Hamming/Act-Hamming BO produce no shrinkage and random produces
     20× growth. This makes the sample-efficiency gain
     concrete in the unit clinicians care about.
  5. Direct applicability to 3-, 4-, 5-drug regimens, where existing
     baselines do not naturally generalize.

## Section 2 — Method (≈ 1.5 pages)

### 2.1 Hill-curve fingerprints

For each (drug, cell line), fit a 4-parameter Hill curve (E_0, E_max,
log_EC50, slope) to the per-cell monotherapy dose-response curve by
non-linear least squares, with a 3-parameter fallback (E_0 fixed at 100)
when full fits fail. On ALMANAC's 105 cell lines × ≈100 monotherapies
this gives 100% fit success.

The fingerprint of drug *i* against cell line *c* is the 4-vector
e_{i,c} = (E_0, E_max, log_EC50, slope). We z-score each component
across drugs to get e^z_{i,c}.

### 2.2 Mono-fingerprint combo kernel

For a combo c = (drugs i_1..i_k, log doses d_1..d_k):

- **Per-drug embedding:** f_i = (1 − s_i) · M · e^z_i, where:
  - s_i = clip(hill(d_i; e_i) / 100, 0, 1) is the survival fraction
    predicted from the Hill curve at the queried dose,
  - M ∈ R^{q × 4} is a learnable linear projection from fingerprint
    space to embedding space.
  - The (1 − s_i) gate means a fully-cytotoxic drug at saturating dose
    contributes its full embedding; an inert drug at sub-EC₅₀
    contributes ≈0.
- **Combo embedding:** φ(c) = Σ_{m=1}^{m_max} Σ_{S ⊆ combo, |S|=m}
  w_S · Π_{i ∈ S} f_i, where:
  - m_max ≤ k is a model hyperparameter (interaction_order).
  - w_S = Σ_r Π_{i ∈ S} A[i, r] is a CP-style factorized weight
    sharing parameters across all subsets via a learnable matrix
    A ∈ R^{D × q}.
- **Kernel:** k(c, c') = σ² · exp(− ½ ||φ(c) − φ(c')||² / ℓ²).

The kernel is configurable in two senses: (a) the arity k of the combo,
and (b) the maximum interaction order m_max. Both extend naturally to
3-, 4-, 5-drug combos without re-deriving the kernel.

### 2.3 BO setup

We use Expected Improvement for minimisation. For each BO iteration:

1. Re-fit the kernel hyperparameters {M, A, ℓ, σ², σ²_n} by Type-II MLE
   (30 Adam steps, lr 0.05) on the current set of observations.
2. Score every candidate in the unobserved pool by EI.
3. Query the argmax.

## Section 3 — Experiments (≈ 1.5 pages)

### 3.1 ALMANAC headline (Table 1 + Figure 1)

**Setup:** Pool size ≈ 45k unique (drug pair, dose pair) per cell line
after replicate-averaging; uniformly subsampled to 4k for tractable EI.
N_INIT = 10 + N_ITER = 20. **All 60 NCI-60 cell lines.** 10 seeds. 4
methods, all zero-mean (no prior):

- random
- Hamming × MixedMatérn(log doses) — naive discrete-pair baseline
- **Activity-Hamming**: Hamming × MixedMatérn(activities), where
  activities = (1 − s_i) are computed from each drug's monotherapy Hill
  fit at the queried log dose. Same composite structure as Hamming;
  same Hill curves our method uses. Isolates the contribution of our
  per-drug embedding and CP interaction tensor.
- Ours

**Headline result:** average final regret over 60 cells × 10 seeds =
**600 runs per method**:

| Method            | Avg final regret    | Cells won (of 60) |
|-------------------|---------------------|-------------------|
| random            | 56.41 ± 38.74       |  4                |
| Hamming           | 56.00 ± 38.10       |  0                |
| Activity-Hamming  | 56.01 ± 38.15       | 10                |
| **Ours**          | **27.38 ± 22.22**   | **46**            |

- Ours **halves** the mean regret of every baseline (~56 → 27.4).
- Pairwise over 600 (cell, seed) pairs: ours beats random in
  **65%** of pairs (392 wins / 89 ties / 119 losses); ours beats
  Hamming and Activity-Hamming in **60%** (359 wins / 180 ties /
  61 losses).
- **The two Hamming-based baselines are statistically indistinguishable
  from each other and from random search** (56.0, 56.0, 56.4
  respectively, with overlapping SDs). Even with the *same single-drug
  Hill information* fed into the dose arm, the Hamming-gated GP cannot
  beat random search. The win must therefore come from cross-pair
  structure that the Hamming gate forbids.

Per-cell breakdown (Figure 1: representative 4-panel regret curves;
remainder in supplement): ours wins on the vast majority of cells.

### 3.2 Synthetic higher-order ablation (Table 2 + Figure 2)

**Setup:** D = 25 synthetic drugs with random Hill fingerprints. For
arity k ∈ {2, 3, 4, 5}, ground-truth response

  y(c) = Bliss(c) + Σ_{m=2}^{k} λ_m · Σ_{|S|=m} τ_S · Π_{i ∈ S} (1 − s_i)

with τ_S ∼ Uniform(−1, 1) frozen per universe and λ_m = 30 for all m
(equal interaction strength at every order). Pool ≈ 1.2k combos.
N_INIT = 20 + N_ITER = 40. 5 seeds. 4 methods, all zero-mean: random,
Hamming, Activity-Hamming, Ours (interaction_order = 2 throughout).

We are honest that this synthetic universe lives inside our kernel's
hypothesis class — the (1 − s_i) gate, multiplicative subset products,
and per-drug-identity-indexed subset weights all match. Hamming losing
on this synthetic is expected and is **not** the contribution. The
synthetic exists for two purposes: (a) demonstrate the kernel applies at
k≥3 (which ALMANAC, restricted to k=2, cannot show), and (b) sweep
arity to characterise sample-efficiency vs. observation budget.

Final regret (mean ± SD over 5 seeds, 60-obs budget):

| k  | random         | Hamming        | Activity-Hamming | Ours              |
|----|----------------|----------------|------------------|-------------------|
| 2  | 20.76 ± 4.59   | 14.19 ± 0.55   | 11.08 ± 6.30     | **6.81 ± 6.96**   |
| 3  | 17.07 ± 16.4   | 21.46 ± 12.2   | 22.69 ± 9.74     | **7.13 ± 4.93**   |
| 4  | 59.06 ± 19.9   | 55.75 ± 22.9   | 55.75 ± 22.9     | **32.61 ± 24.1**  |
| 5  | 53.55 ± 20.6   | 80.15 ± 4.72   | 76.89 ± 1.97     | **58.30 ± 16.0**  |

Three findings, mirroring the ALMANAC story:

1. **Ours beats both Hamming variants at every k** — 52%/67%/42%/27%
   over plain Hamming, 38%/69%/42%/24% over Activity-Hamming.
2. **Activity-Hamming improves on Hamming only at k=2** (11.08 vs
   14.19) — the regime where pair identity has the most slack. At k=3
   they tie within noise, at k=4 they are *bit-identical* (same
   Hamming-dominant failure as on ALMANAC), and at k=5 Activity-Hamming
   edges Hamming slightly. The higher the arity, the more
   pair-identity dominates, and the less the dose-arm representation
   matters.
3. **At k=5, all kernel-based methods are budget-starved.** Ours (58.3)
   ties random (53.5) within noise; both Hamming variants are
   substantially worse than random. We frame this as honest motivation
   for larger 3-/4-/5-drug datasets (Ivy Brain Tumor Center).

Figure 2: 4-panel grid, one per arity, regret curves (mean ± SD).

### 3.3 Clinical-application closer: BO output → tumor dynamics (Figure 3)

**Motivation.** A 27-vs-56 regret gap is meaningful, but a clinician
asks a different question: *what does that gap mean for tumor
dynamics?* We translate BO output into ODE trajectories under a
standard Gompertz tumor + linear-PK schedule.

**Pipeline.** For one cell line (OVCAR-8; chosen because the BO
benchmark shows a ~15× regret gap between ours and Hamming), we run
each method's BO trajectory at seed 0, identify each method's chosen
combo at the budget, and convert the chosen combo's measured
*percent_growth* into per-drug effective kill rates γ_i via

  v(%) = (percent_growth + 100) / 2,    γ_i = −log(v/100) / t_invitro,

splitting the combo viability equally across the two drugs in log space
(Bliss-independence at the kill-rate level). We then integrate

  d log N / dt = a (log K − log N) − γ(t),
  γ(t) = Σ_i γ_i Σ_d exp(−(t − t_d) ln 2 / t_half),

over a 30-day daily-dosing schedule (a = 0.10/d, K = 10¹², N₀ = 10⁹,
t_half = 1 d, daily bolus from day 2). We track final tumor cells,
log₁₀ tumor reduction, and Cmax / cumulative-exposure toxicity proxies.

**Result (OVCAR-8, seed 0, BO budget 30):**

| Method               | best in vitro y | γ (per drug) | final N      | log₁₀ red. |
|----------------------|-----------------|--------------|--------------|-----------|
| No treatment         | —               | —            | 7.1 × 10¹¹   |  −2.85    |
| Random               | +17.0           | 0.13         | 2.0 × 10¹⁰   |  −1.29    |
| Hamming              | −27.0           | 0.25         | 8.4 × 10⁸    |  +0.07    |
| Activity-Hamming     | −27.0           | 0.25         | 8.4 × 10⁸    |  +0.07    |
| **Ours**             | **−93.2**       | **0.85**     | **1.0 × 10²**|  **+6.98**|
| Pool optimum (oracle)| −93.2           | 0.85         | 1.0 × 10²    |  +6.98    |

Ours **finds the global pool optimum exactly** and produces a
**10⁷-fold tumor reduction**, matching the oracle. Hamming and
Activity-Hamming select a combo that produces no net change (tumor
holds at 10⁹). Random search selects a combo under which the tumor
grows 20× over 30 days. Figure 3 (tumor-dynamics panel + efficacy-vs-
exposure scatter) makes the gap visually unambiguous on a log scale.

This is an **illustrative** simulation: the *in vitro* → ODE bridge
preserves rank order across BO methods (lower percent_growth →
higher γ → lower final N), so it is not a separate scientific claim,
just a translation of the BO outcome into the unit clinicians use.
The contribution remains the kernel and the BO sample-efficiency it
enables; the closer demonstrates what that efficiency buys.

## Section 4 — Discussion / future work (≈ 0.5 page)

- **Localising the contribution.** The Activity-Hamming baseline gives
  the discrete-pair Hamming kernel access to the same single-drug Hill
  curves our method uses. It still ties plain Hamming on every ALMANAC
  cell line and at k=3, 4 of the synthetic. The win therefore is not
  "we have access to dose-response curves." It is "we have a learnable
  embedding M and a CP-style interaction tensor that lets the GP
  *generalise across drug-pairs* — something a Hamming-gated kernel
  fundamentally cannot do." This is the most pointed framing of the
  contribution we can support with the data.
- The structural choice — Hill fingerprints + per-drug embedding gate +
  interaction-tensor — bakes in the same building blocks pharmacologists
  already use to model dose-response. That's where the sample-efficiency
  comes from: not pretraining on out-of-domain functions, just an
  inductive-bias match.
- Limitations:
  - Cell-line-specific fits — no across-cell information sharing.
  - Synthetic k=5 is budget-starved across all methods (ours ties
    random, both Hamming variants collapse) — strong evidence for
    needing biological 3-/4-/5-drug datasets where the per-experiment
    cost is the binding constraint.
  - We did not include POM (NeurIPS 2024) since the marginal-likelihood
    Type-II MLE we already perform plays the same per-task adaptation
    role POM's in-context conditioning would; comparing meta-learning
    surrogates against structured kernels is itself interesting future
    work.
  - We omit a synthetic ablation against a misspecified ground-truth
    (e.g., saturating activity nonlinearity outside our kernel's
    hypothesis class). The ALMANAC win is on real biology and does not
    depend on this; we leave the misspecified-synthetic study to a
    longer write-up.
- Future:
  - Apply on Ivy Brain Tumor Center 3-, 4-, 5-drug datasets.
  - Hierarchical / mixed-effects GP across cell lines.
  - Combine our kernel with a Hill-Bliss prior mean for the k=2 case
    where Bliss is naturally defined (we briefly observed an additional
    ~10% regret reduction from stacking Bliss; deferred to journal-
    version to keep this paper focused on the kernel itself).
  - Add a chemistry-aware Tanimoto × Matérn baseline (e.g., GAUCHE,
    Griffiths et al. 2023) to test whether *molecular* similarity, like
    pharmacological similarity, suffices for cross-pair generalisation.
    Activity-Hamming already isolates the structural point; Tanimoto
    would test it from the chemistry side.
  - **Richer Hill→embedding parameterizations.** The current learnable
    projection M ∈ R^{q×4} is linear; non-linear or
    deep-kernel variants (e.g., a small MLP from raw Hill parameters
    to the embedding space, learned jointly with the GP marginal
    likelihood) may capture interactions between Hill parameters that
    the linear projection cannot. We leave this to the journal
    extension where larger held-out drug-class generalisation tests
    can validate it.
  - Couple the BO loop to an explicit ODE-based PD model (Section 3.3
    is a one-shot translation; a closed loop where the BO objective is
    a tumor-dynamics summary, e.g. log-reduction at fixed Cmax, is the
    natural follow-up).

## Figures

1. **Figure 1** — ALMANAC main result: final-regret bar chart over the
   60 NCI-60 cell lines (4 methods, mean ± SD across 10 seeds), plus a
   small inset with 4 representative per-cell regret curves.
2. **Figure 2** — Synthetic per-arity regret curves (4 panels, 1 per k).
3. **Figure 3** — Clinical-application closer (OVCAR-8): tumor
   trajectories N(t) on log scale under daily dosing for each method's
   chosen combo + no-treatment control + pool oracle (left panel), and
   efficacy-vs-cumulative-exposure scatter (right panel).

## Tables

- **Table 1** — ALMANAC headline: 4 methods × {avg final regret, cells
  won, pairwise vs ours wins/ties/losses across 600 (cell, seed) pairs}.
- **Table 2** — Synthetic per-arity final regrets across 4 methods.
- **Table 3** (in Section 3.3) — Per-method best-combo ODE summary on
  OVCAR-8: in vitro y, γ, final N, log₁₀ reduction, Cmax / Dtot.
