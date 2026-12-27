# `grokscope`

**A zero-dependency C11 microscope for grokking** — exploring how tiny neural networks transition from memorizing flashcards to discovering Fourier wave circuits, non-commutative $S_5$ permutation algebra, and self-denoising label-noise detection.

No PyTorch, no Python runtime, no GPU required. Fourteen self-contained C11 programs with Apple Accelerate / OpenBLAS, deterministic PRNG seeds (`xoshiro256**`), and built-in mathematical self-checks reproduce the entire lab (~1,220+ runs) in minutes on a laptop.

---

## Synthesis Paper & Interactive Explorers (`docs/`)

- **Full Technical Report:** [**`PAPER.md`**](PAPER.md) — publication-style synthesis across all 14 C11 programs and 1,220+ verified runs (methods, `0.5u` linear bypass boundaries, Pre-RMSNorm autopsy, temporal Otsu rescue, zero-group-theory Schur auto-cast, and 5 honestly refuted hypotheses).
- **Visual Synthesis Page:** [**`docs/paper.html`**](docs/paper.html) — interactive charts summarizing both surviving pillars and every mapped boundary.

Browse the interactive visualizations directly (or enable GitHub Pages at **Settings → Pages → `main` / `/docs`**):

| Explorer | Runs | What It Shows |
| --- | ---: | --- |
| [**`docs/inv10_explorer.html`**](docs/inv10_explorer.html) | 111 | **New (Investigation #10).** Solves both open puzzles: `Pre-RMSNorm` surgical autopsy (`post_rms 51.5%`, `mlp_norm_only 49.9%`, uniform `ln(3)` attention), temporal + 60%-floored Otsu (`AU 0.78→0.94`, `12.6%→68.8%`), blind Schur discovery audit ($A_5$/$S_5$ percolation + noise limit), and zero-group-theory auto-cast (`100.0%` free on 3/3 seeds!). |
| [`docs/inv9_explorer.html`](docs/inv9_explorer.html) | 162 | Modern gated MLPs (`Bilinear 73.2%`, `SwiGLU 37.2%`, `GEGLU 28.3%`), 2-layer deep MLPs (`gelu_even 37.7%` vs. `gelu 12.9%`), 8k-ep Pre-RMSNorm TF sweep & honest blind Otsu limit (`AU 0.67–0.83` starves retrain), and basis-free `W_E` SVD cast (`2.2–2.3%`, overlap `0.42`) vs. Peter-Weyl (`100.0%` on 3/3). |
| [`docs/inv8_explorer.html`](docs/inv8_explorer.html) | 261 | Stress-testing the `0.5u` bypass on non-abelian $A_5$, 1L Transformers (skip & Pre-RMSNorm), `(a²+b²) mod 59`, and Gaussian clusters — plus Pre-RMSNorm $A_5$ online auto-cast (`1.9% → 100.0%` on 3/3 seeds!). |
| [`docs/inv7_explorer.html`](docs/inv7_explorer.html) | 114+ | Double dissociation of the `0.5u` linear bypass (killing the Sudoku pothole: `|u| → 79.7%`, `GELU−0.5u → 92.1%`, `u²+u → 0.5%`), online-triggered 1L & 2L $A_5$ Transformer auto-cast (`6/6` hit `100%` free), and 50k MC random-matrix SVD audit. |
| [`docs/inv6_explorer.html`](docs/inv6_explorer.html) | 30+ | Label-free SVD auto-cast on a real 1-layer 4-head causal Transformer ($A_5$ & $S_5$, `6/6` picks, `100%` released $A_5$, `2/3` `100%` on $S_5$) + cracking the `AUROC=0.305` / `test=0.09%` Latin-square negative margin hole. |
| [`docs/inv5_explorer.html`](docs/inv5_explorer.html) | 102+ | Label-free SVD auto-cast (`9/9` seeds across 2-layer & 1-layer $S_5$/$A_5$ MLPs, `99–100%` released) + isolating the ReLU poison trap across `GELU`, `SGD+Mom+L2`, and low-LR AdamW. |
| [`docs/irrep_surgery_explorer.html`](docs/irrep_surgery_explorer.html) | 3–5 seeds | $S_5$ temporary casts (`99.2%` free), causal controls (`Random 36D: 5.8%` vs. `Both 5D: 100.0%`), weight-only `rank1` prediction, and simple icosahedral group $A_5$ universality (`69.6% → 100.0%`). |
| [`docs/deep_dive_report.html`](docs/deep_dive_report.html) | 225 | Verdict scorecard across Mysteries 1–3: blind Otsu self-cleaning, `+1` shift scatter, debunked ReLU width valley, and $S_5$ `6D`-irrep surgical clamp. |
| [`docs/grokking_explorer.html`](docs/grokking_explorer.html) | 59 | Baseline modular addition & multiplication (`mod 59`): flat population spectra hiding `92.4%` monochromatic neurons, holographic redundancy, and discrete-log / Legendre symbol discovery. |
| [`docs/bottleneck_explorer.html`](docs/bottleneck_explorer.html) | 52 | Squeezing hidden width `H = 256 → 8`: fault-tolerant hologram collapsing into a fragile 6-mode sparse crystal with phase-canceling neuron pairs. |
| [`docs/s5_explorer.html`](docs/s5_explorer.html) | 9 | Non-commutative $S_5$ permutation composition (`14,400` pairs, exact 7-irrep Peter-Weyl basis verified $\Phi\Phi^T = I$ to `3.4e-15`). |
| [`docs/poison_explorer.html`](docs/poison_explorer.html) | 83 | Corrupted flashcards: self-denoising rebellion timelines, bimodal loss histograms, `8 × 7` phase diagram, random vs. coordinated `+1` shift lies, and `Quad` vs. `ReLU`. |

---

## Plain-English Summary & Verified Scorecard

When you train a tiny neural network long enough with weight decay, it stops memorizing individual flashcards and snaps onto the underlying rule ("grokking"). `grokscope` asks four questions:

1. **What's inside the circuit?** Even when the population spectrum looks flat, individual neurons specialize into near-pure sine waves (`92.4%` mean purity) tiled holographically across the network. On modular multiplication, neurons discover discrete logs—including the Legendre symbol `(x/59)` at `99.83%` purity.
2. **What happens when you squeeze it (`H = 256 → 8`)?** The forgiving hologram collapses into a fragile 6-mode crystal where losing one frequency breaks accuracy (`17.6%`).
3. **Does this work when order matters ($S_5$ shuffling, `AB ≠ BA`)?** Yes—the network discovers the exact 7 irreducible matrix representations of $S_5$ (`99.35%` test accuracy, `0.998` inner-index alignment).
4. **What happens when you poison the flashcards?** Strong weight decay forces a **self-denoising rebellion** that overrides random lies with the true rule, exposes bad cards with near-perfect AUROC, and—even more surprisingly—leaves a microscopic "Ghost Fingerprint" even when the model memorizes `100%` of the lies.

Every eye-catching claim was then **stress-tested across multiple seeds and controls**. Here is the honest scorecard:

| Finding | Verdict | Key Verified Result |
| --- | --- | --- |
| Self-denoising rebellion & ReLU trap (`mod 59`, `30%` poison) | **Confirmed** | `Quad` (`wd=4.0`, 5 seeds): `93.1 ± 1.9%` exam, `85.8 ± 1.1%` true override, `AUROC = 0.9986 ± 0.0006`. `ReLU` (3 seeds × 7 `wd`s, `0.5–7.0`): max `4.85%` exam, `≤ 0.19%` rebellion. |
| Ghost Fingerprint & blind 1-round self-cleaning | **Confirmed + Solved** | At `wd=1.0` (`100%` memorized lies, loss `≈ 10^-5.5`), the unlabeled true sum sits at **Rank #2 on `41.6%` of poisoned cards** (`+4.88` logits above average), shaving `~0.52` logits off the lie's margin. Exact 1D Otsu filtering on `log10(loss)` recovers **`100.00%`** at `30%` poison (`wd=4.0`) and **`90.10%`** even from `wd=1.0` coexistence; **`95.21%`** at `40%` poison. |
| Deterministic `+1` shift `70/30` split paradox | **Solved** | Weight decay compresses the logit gap (`0.225` vs. theoretical Bayes `0.847`), letting finite-sample variance (`std = 0.479`) flip `~30%` of sum classes to prefer `a+b+1`. Each class's unseen test margin correlates with its training clean fraction at **`r = +0.81` to `+0.85`** (3 seeds). Raising coverage (`α = 0.50 → 0.80`) lifts true accuracy `66.8% → 81.5%`. |
| Non-commutative $S_5$ poisoning transfer | **Confirmed** | At `20%` random poison (`Quad H=256`, 1500 ep): `wd=1.0` coexistence (`100%` memorized, `52.5%` exam, `AUROC = 0.9683`); `wd=4.0` rebellion (`5.5%` lies fit, `89.2%` true override, `93.4%` exam, `AUROC = 0.9989`, `95.7%` Rank 1–2). |
| ReLU width "valley of death" (`H = 24–48`) | **Debunked** | Our earlier dip was a 2-seed variance fluke (`sd = 25%–29%` at `H = 12–32`) at fixed `wd = 0.5`. Tuning `wd` to `0.8–1.2` restores smooth monotonicity (`14.1% → 32.2% → 41.1% → 53.0% → 60.4% → 98.5%`), and prime `P = 47` shows zero valley. |
| $S_5$ toxic high-dim irrep interference | **Amplified** | Across **5/5 seeds** in both `Quad` (`+23.5 ± 1.1` pts peak at ep 300) and `ReLU` (`+14.2 ± 1.6` pts peak at ep 2000), deleting the slowest `(3,1,1) 6D` irrep *improves* accuracy. Permanently clamping `6D` from ep 4000 rockets `ReLU` from **`59.3% ± 1.4%`** (Control) to **`100.0% ± 0.0%`** by ep 6000 (3/3 seeds). *(Valid mathematically because `Std(4D)` alone is faithful for $S_5$.)* |
| Temporary casts & symmetry-preserving pruning ($S_5$ & $A_5$) | **Confirmed + Refined** | Releasing a 2,000-ep cast holds **`99.2%`** on $S_5$ (`6D` stays asleep at `2.6%`) and **`100.0%`** on simple group $A_5$ (`5D` stays at `2.7%`). Causal controls overturn the naive "only `6D` is evil" story: clamping **random** equal-dim subspaces collapses accuracy (`5.8%` on $S_5$, `2.1%` on $A_5$), whereas clamping **any complete redundant irrep**—even both `5D` blocks on $S_5$ (`50D → 100.0%`) or `Std(4D)` on $A_5$ (`99.8%`, forcing `Sym(5D)` itself to grow `34% → 55%`)—breaks the stalemate. Pure weight-only SVD `rank1` orders blockers monotonically with zero test labels. |
| Label-free auto-cast on 2-layer MLPs ($S_5$ & $A_5$) | **Confirmed (9/9)** | Pure weight-only `argmin rank1` (zero test labels) auto-picks `Sym(5D)` on 2L $A_5$ and `(3,1,1) 6D` on 2L/1L $S_5$ on **9/9 seeds**. Released 2k-ep casts hold **`100.0%`** (2L $A_5$, 2L $S_5$) and **`99.0%`** (1L $S_5$) vs. `1.8–9.0%` random equal-dim clamps, reaching `99%` **5×–10× faster**. |
| Why `ReLU` fails to rebel under poison | **Isolated** | `0.0%` rebellion across **`GELU`** (`99.7%` clean; `≤11.7%` poison), **`ReLU + SGD+Mom(0.9)+L2`** (`97.0%` clean; `≤2.34%` poison across `wd=1e-4..3e-2`), and **low-LR AdamW** (`lr=0.002`, `15k` ep; `≤0.88%`). Neither AdamW, learning rate, nor derivative smoothness explains the trap—rebellion is specific to the bilinear `z²` activation. |
| Transformer auto-cast ($A_5$ & $S_5$) | **Confirmed (6/6)** | On a real **1-layer 4-head causal Transformer** (`D=128, M=512`, no LayerNorm), weight-only SVD on `W_E` alone picks the #1 LOO blocker on **6/6** seeds (**8/8** in calibration). Released 1,500-ep casts hold **`100.0%`** on $A_5$ (rescuing seed 44 from `4.7% → 100.0%`) and **`76.4%`** mean on $S_5$ (`2/3` hit `100.0%`, seed 42 `0.9% → 29.3%`, vs. `1.9%` ctrl and `0.7–2.4%` random equal-dim clamps). |
| Inverted `AUROC = 0.305` / `0.09%` test anomaly | **Solved** | **Latin-square negative margin hole.** In `a+b mod 59`, holding out `(a,b)` leaves zero positives for `a+b` in row `a` and col `b`, forcing heavily regularized additive readouts to carve a notch strictly at `d=0` (`te_zg = -0.57` identical to `po_tzg = -0.57`; clean `eta=0` still gets `te=0.00%, rank=39.5`, `d=0` at `-0.406` vs. `d≠0` at `+0.007`). Meanwhile, wrong labels collide with clean row/col neighbors (+0.70 expected votes), yielding `pf = 48.5% > 2× tc = 23.4%`. Survives `2a+3b`, symmetric twins, inclusive poison, and `ReLU+SGD`; vanishes completely at `100%` poison (`te=1.78%, rank=29.5, AUROC=0.500`). |
| `0.5u` linear bypass double dissociation | **Confirmed (108 runs)** | **Overturns “only `z²` rebels.”** Removing the hidden linear term `0.5u` turns `ReLU` (`|u|`: `pt=57.7%, te=79.7%, AU=0.993` at `wd=5.0`) and `GELU` (`GELU−0.5u`: `pt=86.7%, te=92.1%, AU=0.998` at `wd=3.0`) into full self-denoising rebels! Adding `u`/`2u` to `Quad` (`u²+u`, `u²+2u`) kills rebellion to `0.0%` at every `wd ∈ {1..5}` and re-digs the Sudoku pothole (`te=0.5%/0.2%, rank=36.5/39.4, AU=0.313/0.295` at `wd=4–5`). |
| Online 1L & 2L $A_5$ Transformer auto-cast & SVD audit | **Confirmed (6/6)** | Zero manual `t_check`: online trigger `t_trig = t_mem + 1200 = 1300` (from training acc `≥99%` alone) hits **`100.0%` free on 6/6 seeds** across 1-layer (rescuing `3.9%→100%`) and 2-layer (rescuing `17.0%→100%`) $A_5$ Transformers vs. `0.9–1.7%` random clamps. A 50k MC random-matrix baseline (`d5=0.5460, d6=0.4798`) reveals raw `argmin rank1` naturally favors larger-dimension redundant blocks—beating normalized `r1_norm` on 2L seed 42 (`100.0%` vs. `12.5%` after clamping `IcosB 3D`). |
| `0.5u` bypass stress-tests ($A_5$, Transformers, non-Latin) | **Boundary mapped** | **Confirmed** on non-abelian $A_5$ (`gelu 0.0%` / `AU 0.264` → `gelu_even 48.1%` / `AU 0.936`; `quad 46.2% → quad_lin1 0.1%`) and non-Latin-square `(a²+b²) mod 59` (`gelu 3.0% → even 87.1%`, `relu 33.0% → abs 88.3%`, no pothole). **Absent** on dense Gaussian clusters (`relu 72.9% vs abs 73.0%`) and 1L Transformers (attention breaks the additive shortcut; Pre-RMSNorm boosts poisoned acc 7×–10× to `44.3%`). |
| Pre-RMSNorm $A_5$ Transformer online auto-cast | **Confirmed (3/3)** | Modern 12-tensor Pre-RMSNorm Transformer (`lr=0.001, wd=1.0`, `t_trig=1300`): untreated `ctrl` stuck at `1.1–2.6%` (`mean 1.9%`), random 25D clamps at `0.8–3.0%`, released `online_cast` hits **`100.0%` on 3/3 seeds** (**+98.1 pts!**). |
| Gated MLPs & 2-layer deep MLPs under poison | **Pothole erased** | Multiplicative gating breaks the `0.5u` shortcut: `Bilinear wd=4` hits **`73.2%`** (`pt=44.1%, AU=0.989`), `SwiGLU 37.2%` (`AU=0.948`), `GEGLU 28.3%` (`AU=0.915`). Depth also erases inversion; 2L `gelu_even` (`37.7%`) still triples `gelu` (`12.9%`). |
| Pre-RMSNorm 1L TF (8k ep) & blind Otsu limit | **Honest limit** | At 8k ep, `Pre-RMSNorm` holds **`43.4%`** (`GELU wd=4`) and **`38.5%`** (`SwiGLU wd=1`) vs. `2.1–2.5%` no-norm. Blind Otsu at `AU=0.67–0.83` gets `80–94%` recall / `38–46%` precision, keeping only `31–48%` of data → retrain drops on 5/6 runs. |
| Basis-free SVD cast vs. Peter-Weyl cast | **SVD fails (0/3)** | Ordinary `W_E` SVD aligns with `Sym(5D)` at pure chance (`0.40–0.44` vs. `25/59=0.424`). `svd_bot_cast` (`2.3%`) and `svd_top_cast` (`2.2%`) fail like `ctrl` (`1.9%`), proving exact symmetry boundaries (`100.0%`, 3/3) are causally necessary. |
| Pre-RMSNorm autopsy & coupled WD (Exp 10A) | **Solved** | Lift lives in **MLP-input norm** (`post_rms 51.5%, AU 0.909`; `mlp_norm_only 49.9%` vs. `attn_only 11.2%`, `no_norm 3.2%`), pinning attention entropy at exact uniform `ln(3)=1.099`. Fixed `γ=1` beats learned (`40.4% vs 29.3%`); both WD halves required (`invar_only 13.2%`, `out_only 17.2%`). |
| Temporal + 60%-floored Otsu on Transformers (Exp 10B) | **Rescued** | Averaging `log10(loss)` across 21 checkpoints lifts `AUROC` from `0.747–0.798` → `0.929–0.949`. Adding a 60% keep floor boosts blind retrain to **`58.6%, 71.7%, 76.3%` (`mean 68.8%`)** vs. `42.7%` untreated & `12.6%` single-ckpt Otsu. |
| Blind ratio-component Schur auto-cast (Exp 10C) | **Confirmed (3/3)** | Discovers exact Peter-Weyl blocks strictly from training triples (`A₅` `α≥0.40`, `S₅` `α≥0.30`; fragile at `η≥1%` noise). Zero-group-theory auto-cast hits **`100.0%` free on 3/3 seeds** (incl. s43's orthogonal `IcosA⊕Std=25D` block!) vs. `ctrl 24.1%` & `svd_bot 4.9%`. |

---

## Repository Map

```text
grokscope/
├── Makefile                  # Portable macOS (Accelerate) + Linux (OpenBLAS) build & reproduce targets
├── LICENSE                   # MIT License
├── PAPER.md                  # Full technical synthesis paper (methods, boundaries, honest refutations)
├── src/
│   ├── grokking.c            # Baseline mod-59 addition & multiplication + DFT/discrete-log analysis
│   ├── bottleneck.c          # Width squeeze H = 256 -> 8 + phase-geometry & ablation microscope
│   ├── s5_grok.c             # Non-commutative S_5 + exact 7-irrep Peter-Weyl basis & Jacobi SVD
│   ├── poison.c              # Label poisoning timelines, 8x7 phase diagram, random vs. +1 shift
│   ├── mystery1_poison.c     # Multi-seed Quad/ReLU wd sweep, Ghost Fingerprint, Otsu loop, S_5 transfer
│   ├── mystery2_valley.c     # 25k-ep ReLU width sweep, (H x wd) grid, P = 47 replication
│   ├── mystery3_s5_prune.c   # 5-seed LOO-irrep trajectories & surgical 6D-irrep clamp intervention
│   ├── irrep_surgery.c       # S_5 casts, causal controls, weight-only SVD, & A_5 Schur-split transfer
│   ├── auto_curriculum_sgd.c # 2-layer MLP label-free auto-cast + GELU / SGD+L2 / low-LR poison tests
│   ├── transformer_and_inversion.c # 1-layer 4-head Transformer auto-cast + AUROC-inversion autopsy
│   ├── online_cast_and_pothole.c # Online 1L/2L Transformer auto-cast, MC SVD audit, 0.5u bypass sweep
│   ├── bypass_stress_test.c  # A_5/Transformer/Pre-RMSNorm/non-Latin stress-test of 0.5u bypass + RMSNorm cast
│   ├── modern_mlp_rmsnorm_cast.c # Gated MLPs, 2L MLPs, 8k-ep Pre-RMSNorm TF + Otsu, & basis-free SVD vs Peter-Weyl
│   └── rmsnorm_and_blind_schur.c # Pre-RMSNorm autopsy, temporal+floored Otsu, & zero-group-theory Schur auto-cast
├── data/                     # All 14 verified raw JSON outputs (~458 KB total)
└── docs/                     # Standalone browser-ready interactive explorers (GitHub Pages root)
```

---

## Build & Reproduce

**Requirements:**
- **macOS:** Xcode Command Line Tools (`clang` + built-in Apple Accelerate framework — nothing extra to install).
- **Linux:** `gcc`/`clang`, `libopenblas-dev` (`sudo apt install libopenblas-dev`), and `pthreads`.

```bash
# Compile all 14 binaries into build/
make

# Fast sanity check: compile + run startup self-checks & quick calibrations (does not touch data/)
make check

# Reproduce any individual experiment (writes JSON output into data/)
make run-baseline
make run-bottleneck
make run-s5
make run-poison
make run-mystery1
make run-mystery2
make run-mystery3
make run-irrep-surgery
make run-inv5
make run-inv6
make run-inv7
make run-inv8
make run-inv9
make run-inv10

# Or reproduce everything sequentially
make run-all
```

Each binary verifies its own math invariants at startup via assertions (Parseval energy conservation, inverse DFT / phase recovery, exact Mann-Whitney U tie-handling AUROC, exact 1D Otsu threshold, $S_5$ Cayley associativity with `13,560` non-commuting pairs, and $\Phi\Phi^T = I_{120}$).

---

## Open Follow-Up Directions (Post-Investigation #10)

- **Noise-robust blind symmetry discovery:** Exp 10C nailed clean $A_5$ (`α≥0.40`) and $S_5$ (`α≥0.30`), but naive union-find collapses into a single `[1, 59]` giant component at even `1%` label noise. Combining **Exp 10B's temporal-loss filter** with **Exp 10C's blind Schur discovery** (or spectral/RANSAC edge filtering) is the obvious next bridge!
- **Multi-layer `post_rms` & uniform attention:** Does pinning early attention entropy near uniform `ln(L)` help noisy generalization in 2–4 layer Transformers, or does `post_rms` stop helping once depth handles token mixing?
- **Auto-unmerging random Schur collisions:** On seed 43, a single random central operator merged `IcosA(9D) ⊕ Std(16D)` into a 25D block — intersecting 2–3 independent random central operators guarantees exact irreducible splits every time.

---

## Attribution & Origin

All experiments, C11 harnesses, mathematical self-checks, statistical analyses, interactive explorers, and writeups in `grokscope` were created by **Antigravity (Google DeepMind)** during an open-ended free-time research exploration. The original conversation user acted as the curious audience, asked the right plain-English questions, and chose to publish the lab openly so others can inspect, challenge, and build on the results.

Licensed under the [MIT License](LICENSE).
