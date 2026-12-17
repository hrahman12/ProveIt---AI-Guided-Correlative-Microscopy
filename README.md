<div align="center">

<img src="assets/banner.png" alt="Find It, Measure It, Prove It: the microscope is a code" width="100%"/>

# Find It, Measure It, Prove It in Lean
### A microscope that knows where to look, and how little it needs to measure

[![Challenge](https://img.shields.io/badge/MIC_Hackathon_3-Challenge_1.22-DE4968?style=flat-square&labelColor=1F1640)](https://kaliningroup.github.io/mic_hackathon_3/)
[![Instrument](https://img.shields.io/badge/Quantum_Design-FusionScope_SEM%2BAFM%2BEDS-8C2981?style=flat-square&labelColor=1F1640)](#-credits-and-data)
[![Lean](https://img.shields.io/badge/Lean_4-decides_every_verdict-DE4968?style=flat-square&labelColor=1F1640)](lean/)
[![Data](https://img.shields.io/badge/data_used-333%2F333_files-8C2981?style=flat-square&labelColor=1F1640)](results/ledger.json)
[![License](https://img.shields.io/badge/license-MIT-8C2981?style=flat-square&labelColor=1F1640)](LICENSE)

[![Watch the 2-minute video](https://img.shields.io/badge/▶_Watch-2--minute_video-DE4968?style=for-the-badge&labelColor=1F1640)](docs/ProveIt_2min.mp4)
[![Read the write-up](https://img.shields.io/badge/📄_Read-the_write--up-8C2981?style=for-the-badge&labelColor=1F1640)](docs/ProveIt_writeup.pdf)

</div>

## 💡 The idea

The FusionScope already measures almost everything twice:
- **The BSD detector:** four quadrants record three physical signals (composition, x-slope, y-slope), so one combination is left over as a parity check.
- **The AFM:** every line is scanned forward and back (trace and retrace).
- **The EDS:** every element shows up in both K and L X-ray lines.

That makes the instrument a **classical error-correcting code**. Two things follow from that:

1. **Errors become checkable.** Where two copies disagree, the syndrome says so. That is how this project found seven errors in the challenge package itself, including element maps labelled one atomic number low.
2. **Less can be measured.** A skipped AFM line is an erasure, and a shorter EDS dwell gives noisier bits. A decoder that uses the fast channels fills them in.

**Lean 4 decides the outcome.** It checks whether the decoded answer is the same result as the full measurement, within the instrument's own repeatability.

> **Python measures. Lean decides.** Every number here comes from the real FusionScope data. Every "faster" claim is simulated exactly from real measurements: lines are actually dropped, and Poisson counts are actually thinned. Each claim is scored only on data the decoder never saw.

## 🏆 Results

<div align="center"><img src="assets/fig_certificates.png" width="92%"/></div>

| What | Lean-certified speed-up | "Same result" means |
|---|:---:|---|
| **Brass EDS: composition of each phase** | **100×** | Equal to the full-dwell value within 2σ, and the two phases resolved by ≥ 5σ |
| **Brass EDS: which phase is where** | **100×** | Fewer wrong-phase pixels than two standard half-dwell maps disagree on |
| **Brass AFM: depth of the pit** | **30×** (20× without the BSD decoder) | Error vs the full scan below the full scan's own trace/retrace disagreement (12 nm) |
| **Task 3: the official request, answered** | **10×** | The 5 recommended AFM roughness sites match the full measurements' answer at least as well as the full scan's own retrace does |
| Brass AFM: roughness of 2 µm tiles, the 5 roughest tiles | 5× | Same tolerance, tile by tile |
| Pixel-exact images (EDS map, AFM height) | 1–2× | No free lunch, and we say so |
| Polymer FIRE topography (transfer) | 2× | Its 1 µm domains and a very repeatable FIRE scan set a tight bar |

The certified speed-up is the largest R for which **every** tested R′ ≤ R passed. Errors are rounded up and bands rounded down before Lean sees them, so every rounding works against the claim.

## 🧬 The microscope is a code

<div align="center"><img src="assets/fig_code.png" width="92%"/></div>

- **The [4,3] parity code of the BSD quadrants** (proved in Lean: `shading_is_codeword`, `syndrome_detects`, `hadamard_invertible`).
  - Where the parity check fires, the shape-from-shading height is **2.3× worse** (18.6 vs 8.1 nm against AFM).
  - It carries information beyond steepness: partial r = 0.28, and the combined ROC AUC rises from 0.73 to 0.75.
- **Trace and retrace form a repetition code.**
  - Two copies can only detect an error (`two_copies_cannot_correct`).
  - Adding the BSD height as a third copy, the median corrects one bad copy (`median3_corrects_one`).
- **K vs L X-ray lines act as a parity check for topography.**
  - At the brass pit the L lines drop to 0.67× and the K lines only to 0.92×. The low-energy lines are absorbed by the pit walls.
  - That mismatch located the pit in the EDS data and exposed a 4.9 µm error in the saved EDS position.

## ⚡ EDS at 1/30 of the dwell (brass)

<div align="center"><img src="assets/fig_eds.png" width="92%"/></div>

- **How it's simulated:** X-ray counts are Poisson, so keeping each recorded count with probability 1/R is *exactly* what an R-times-shorter dwell records. The other (1 − 1/R) of the counts is an independent replica, and it is the only thing used to score.
- **Decoder:**
  - Multinomial likelihood of the Cu/Zn K-line windows, which topography cannot move.
  - Evidence pooled over a neighbourhood sized from the decoder's own measured SNR (the repetition length).
  - An Ising prior with J below the 2D critical coupling.
  - It runs on **THRML**, Extropic's p-bit block-Gibbs simulator: same map on 99.7% of pixels, same energy within 0.005% ([check](results/thrml_check.json)).
- **At 30× less dwell:**
  - Zn fraction 0.3367 ± 0.0021 (α) and 0.4008 ± 0.0025 (β), vs 0.3378 and 0.4007 at full dwell.
  - 94% of pixels match the full-dwell map, and most of the differences sit at the phase boundaries.
- **Self-check:** splitting its own counts into two copies flags 57% of the pixels, and those contain **98.9% of the decoder's mistakes**. Silent errors are 0.07% of pixels.
- **Detect, then repeat:** re-measuring only the least reliable 20% of pixels brings the map to 97% agreement at ~8–12× less total time.

## 🗺️ Task 3: the official request, answered from a faster survey

The request is read straight from the package's `Challenge_Summary.md`: *"Find Cu-rich regions with notable surface relief and recommend where to measure roughness."*

How the survey answers it:
- It parses the request into three parts: Cu-rich (the α phase), surface relief, and an AFM roughness measurement.
- At speed-up R, the survey has the EDS phase map decoded from 1/R of the dwell and the surface decoded from 1 AFM line in R.
- It ranks the Cu-rich 2 µm tiles by predicted roughness and recommends the top five for AFM.

How it scores:

| Survey speed-up | Same 5 sites as the full measurements | Full scan's own retrace | Roughness rank correlation |
|:---:|:---:|:---:|:---:|
| 2× – 10× | **5 / 5** | 4 / 5 | 0.94 – 0.99 |
| 20× – 30× | 3 / 5 | 4 / 5 | 0.86 – 0.93 |

Lean certifies the plan up to **10×** ([results](results/task3_request.json)). At 10× that is 100 s of AFM instead of 16.7 min, plus a tenth of the EDS dwell.

## 🔬 AFM at 1 line in 30 (brass)

<div align="center"><img src="assets/fig_afm.png" width="92%"/></div>

**Decoder stages**, all fitted only on the kept lines:
- **(A) BSD physics:** least squares on the integrated slope surfaces and the vendor's shape-from-shading.
- **(B) Reservoir:** next-generation reservoir computing, a nonlinear vector autoregression run along each scan line in both directions. An echo state network was also tested.
- **(C) Erasure fill:** interpolation of what is left between the kept lines.

**How it's scored:** on the withheld lines, against the retrace aligned for the scan lag. The lag is measured on kept lines only.

**Results:**
- 30× fewer lines (17 of 500) is 34 s instead of 16.7 min.
- The pit's depth stays inside the instrument's own spread: 10 nm error vs 12 nm.
- Interpolation alone breaks down: 22 nm error at 30×, 41 nm at 50× (decoder: 15.5 nm).
- **Reservoir computing, honestly:** on these surfaces, scan-order memory adds nothing measurable over the physics stage (±0.1 nm in height per pixel, with the memoryless readout as the ablation). The redundancy in the instrument does the work, not the reservoir.

## 🧾 Errors in the package itself

<div align="center"><img src="assets/fig_package.png" width="92%"/></div>

Each of these was found by comparing two copies of the same information. None uses outside data ([details](results/package_corrections.json)):

| Sample | What was wrong | How we know |
|---|---|---|
| Brass | Provided AFM overlay off by 2.4 µm | BSD height vs AFM: r = 0.20 → **0.92** after correction |
| Brass | Saved EDS position off by 4.9 µm | K/L-line parity at the pit |
| Polymer | **Every EDS element label is one atomic number low** ("Al" is Si, "Ne" is Na, "Xe" is Cs) | Map vs raw spectral cube: r = 0.93 with Si Kα, 0.06 with Al Kα. The native files index elements by Z − 1, and only this export used Z |
| Polymer | Saved FIRE/AFM position off by several µm | FIRE topography vs BSD height, NCC 0.63 vs runner-up 0.10 |
| Wire | The "60 µm" AFM file is the 20 µm scan | With a plane removed, it matches the native 20 µm scan at r = 1.000; both files register as a 20 µm field |
| Wire | Saved 20 µm nest offset wrong by ~20 µm | AFM vs EDS Nb map |
| Wire | A second, 1000-line scan of the same field was never exported | Native HDF5 walk: a free scan-vs-rescan check |

**The ledger** ([results/ledger.json](results/ledger.json)):
- All **333 of 333 files** (2.1 GB) are read, including the six native `.fsexp` HDF5 files.
- 65 SHA-256 sums verified.
- 17 exports identical, value for value, to the native datasets they cite.
- 3 summed spectra identical to their cubes.

### 🔧 Fixed, not just found

`python scripts/apply_corrections.py` applies all seven corrections to your local copy of the package and leaves the package itself untouched. It writes corrected metadata, the re-aligned brass AFM, the relabelled polymer maps and the exported wire rescan to `data/corrected/`. Then it re-measures every check twice, once with the package's metadata and once with the corrected metadata, and fails if any fix does not improve its check ([results/corrections_check.json](results/corrections_check.json)):

| # | Correction | Check | Package | Corrected |
|---|---|---|---|---|
| 1 | Brass AFM overlay shifted by (−0.78, +2.29) µm (y, x) | r(saved BSD height, AFM height) | 0.20 | **0.92** |
| 2 | Brass EDS extent moved by (+1.36, +4.68) µm (y, x) | L-line signal at the pit, vs median (the pit absorbs L lines) | 1.00 | **0.67** |
| | | \|r\|(EDS Zn fraction, BSD composition), an independent check | 0.08 | **0.19** |
| 3 | Polymer FIRE/AFM origin moved to the data's position | NCC(FIRE topography, BSD height) | 0.00 | **0.63** |
| 4 | Polymer EDS maps relabelled Z → Z + 1 | maps with clear signal that follow their label's line | 0 of 9 | **9 of 9 follow Z + 1** |
| 5 | Wire "60 µm" AFM file described as the 20 µm field | NCC with the EDS Nb map | 0.00 | **0.70** |
| 6 | Wire 20 µm field origin corrected | NCC with the EDS Nb map | −0.02 | **0.65** |
| 7 | Wire 1000-line rescan exported from the native file | r(rescan, exported 20 µm scan), plane removed | not exported | **0.96** |

All 12 polymer maps follow the Z + 1 line better than their label's line, 9 of them clearly (r ≥ 0.3, counts in each line's window): the map labelled "Al" correlates with Si Kα at r = 0.93 and with Al Kα at r = 0.06. The corrected files stay local, like the package; each corrected JSON carries a `proveit_correction` note.

## 🔁 Transfer (task 4)

The same decoders, unchanged:
- **Polymer FIRE topography:** the BSD physics cuts the soft-domain height error by 20–30% at 10–30× (8.2 vs 11.5 nm at 30×). The bar is a 0.85 nm trace/retrace repeatability, though, so only 2× is certified.
- **Nb₃Sn wire EDS ring scans** (no BSD):
  - The Sn/Nb ratio inside the sub-elements holds to 5× (0.204 vs 0.203).
  - Counting sub-elements does not transfer: it is already off at 5× (67 vs 58) and collapses at 10×, because pooling erases the ~1 µm Cu walls between them.
  - The speed-up a sample allows depends on how much of its information the fast channels carry.

## 🧮 What Lean proves

The kernel lives in [`lean/ProveIt/`](lean/ProveIt), Lean 4 core only, no Mathlib.

**Verdicts:**
- `composition_sound`, `relief_sound`, `both_sound`: a verdict always means what it says.
- `gray_comp_means_measure_eds`, `gray_relief_means_measure_afm`, `settled_means_no_request`: a gray-zone channel is always re-measured, and only then.
- `no_flip_yes_to_no`, `no_flip_no_to_yes`, `margin_keeps_yes`: no error smaller than the 1σ guard band can flip a verdict.
- `ldpe_needs_both`: a polymer domain is called LDPE-like only if mechanics and composition agree at ≥ 3σ.

**Codes:**
- `shading_is_codeword`, `syndrome_detects`, `decode_codeword`, `hadamard_invertible`: the BSD parity code.
- `median3_corrects_one`, `two_copies_cannot_correct`: repetition codes.
- `harq_cheaper`: the cost of detect-then-repeat.

**Speed-ups:**
- `same_sound`, `certifiedFrom_sound`: a certified speed-up is always backed by passing certificates.

`python -m leanscope.to_lean` writes the measured evidence as Lean data, has Lean decide all 68 verdicts, 63 polymer-domain calls and 120 speed-up certificates, and checks every decision against an independent Python mirror. It **fails closed** on any disagreement.

## 🚀 Run it

```bash
pip install -r requirements.txt
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh   # Lean 4 (toolchain pinned in lean/)
# Get the challenge data (link in the KalininGroup 2026_ML_for_Microscopy README, problem 1.22),
# unpack it into data/raw/ or point LEANSCOPE_DATA at it. The data are not redistributed here.
bash scripts/run_all.sh
```

## 📁 What's inside

```
leanscope/      registration, geometry, X-ray lines, per-sample pipelines, evidence, error-correction decoders,
                AFM erasure decoding with reservoir stages, the file ledger, the bridge to Lean
lean/ProveIt/   Kernel (verdicts), Codes (parity, repetition, guard band, ARQ), Certify (speed-ups), Data (generated)
experiments/    every run behind every number and figure
scripts/        pipeline runner, package corrections, banner and video
results/        derived numbers only (JSON); no raw data
assets/         figures and banner, all drawn from the real data
```

<details>
<summary>🧾 <b>Honest notes</b></summary>

- **Simulated fast scans.** Dropped lines and thinned counts are exact for what was recorded. They ignore what a genuinely faster acquisition would change: piezo creep after skipping lines, tip re-engagement, and dwell-dependent charging, drift or beam damage (especially on the polymer).
- **One field per sample.** The decoders were designed on brass and run unchanged on the polymer and wire. More fields would tighten every number.
- **"Same result" uses the instrument's own repeatability.** For AFM that is trace vs retrace; for EDS, independent half-dwell replicas, following the gold-standard half-map convention of cryo-EM. Where a bar is lenient (EDS phase identity is compared with the default per-pixel processing), the table says so.
- **Reservoir computing adds ~nothing here**, and the ablation (memoryless readout) is reported. We kept it in the pipeline because scan-order dynamics matter on other instruments and surfaces. This data does not show that they matter.
- **Zn fractions are uncalibrated K-line ratios** (no standards in the package). They support comparisons, not absolute at.%.
- **Lean decides from the numbers it is given.** It proves the decision rules and that every claim follows from them. It does not check the physics that produced the numbers.

</details>

## 🙏 Credits and data

- **Data:** Quantum Design FusionScope, MIC Hackathon 3 challenge 1.22 "Find It, Measure It: AI-Guided Correlative Microscopy". Internal review package, not redistributed.
- **Background:**
  - Jaeger & Haas, *Science* 304, 78 (2004): reservoir computing as a channel equalizer.
  - Gauthier et al., *Nat. Commun.* 12, 5564 (2021): next-generation reservoir computing.
  - Arildsen et al., *IEEE JSTSP* 10, 31 (2016): sparse AFM line scanning.
  - Neggers et al., *Strain* (2022): multi-detector BSE topography.
- **Tools:** Lean 4, THRML (Extropic), NumPy/SciPy/JAX.

Built by **Hanah Rahman** · [github.com/hrahman12](https://github.com/hrahman12)
