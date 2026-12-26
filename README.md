# Quality-Aware Federated Metric-Learning for Fingerprint Verification under Sensor-Domain Heterogeneity

A reproducible research project that studies **how a server should combine client models in federated learning when each client is a different fingerprint sensor**. It proposes **Quality-Aware Aggregation (QAA)**, a tuning-free rule that weights each client by `n_k · q_k` (sample count × mean ridge-clarity quality), and benchmarks it against FedAvg, FedProx and FedBN.

**Authors:** Amsalu Tessema and Kassahun Azezew
**Course:** Data Science, University of Chinese Academy of Sciences (UCAS)
**Instructor:** Professor Tiejian Luo
**Date:** December 2026

---

## Why this project exists

Fingerprint systems increasingly mix sensors: a finger enrolled on an optical scanner at a border post may be verified later on a thermal sweep sensor in a phone. Each sensor renders ridges differently (resolution, contrast, noise, distortion), so accuracy drops when enrolment and probe devices differ.

Pooling raw fingerprints is not an option:
- A fingerprint cannot be revoked once leaked.
- Biometric data used for identification is a special category under privacy law (e.g., GDPR).

Federated learning (FL) keeps images on-device, but sensor differences make client data **non-identically distributed**, which weakens plain averaging. QAA addresses this by letting cleaner sensors influence the global model more, without adding any hyper-parameter to tune.

---

## Key idea in one paragraph

Every client computes a scalar quality proxy from its own images (mean orientation coherence inside the segmented ridge area, scaled by the square root of foreground ratio). The server then weights client `k` by:

```
alpha_k = (n_k * q_k^gamma) / sum_j (n_j * q_j^gamma),   gamma = 1 (fixed)
```

Because `alpha_k > 0` for every client, a noisy sensor is **down-weighted but never silenced**. Only model parameters and one scalar per client ever leave the device.

---

## Dataset and protocol

- **Data:** FVC2004 set B, DB1–DB4 (four sensors, 10 fingers × 8 impressions each = 320 images, 40 distinct identities).
- **Clients:** one per sensor; identities are never shared across sensors.
- **Partition per fold:** 6 training identities (48 images/client), 2 calibration identities, 2 test identities.
- **Evaluation:** 5 folds × 5 random repeats = 25 paired folds. Every identity is tested exactly once per repeat, with hard assertions against identity leakage.
- **Threshold:** fixed at the EER point of calibration identities only, then applied unchanged to test pairs.
- **Pairs:** genuine and impostor pairs are formed only inside a sensor; cross-sensor impostor pairs are excluded because sensor style alone would inflate accuracy.

| Client | Sensor type | Images × identities | Quality proxy (mean ± SD) |
|--------|-------------|---------------------|---------------------------|
| DB1 | Optical | 80 × 10 | 0.351 ± 0.071 |
| DB2 | Optical | 80 × 10 | 0.531 ± 0.112 |
| DB3 | Thermal sweeping | 80 × 10 | 0.597 ± 0.062 |
| DB4 | Synthetic (SFinGe) | 80 × 10 | 0.481 ± 0.118 |

---

## Methods compared

All four methods share the same representation, initial weights, optimiser, mini-batch stream and evaluation pairs. They differ **only** in the server/client rule.

| Method | What differs |
|--------|--------------|
| **FedAvg** | Sample-count weighted mean of all tensors, including BatchNorm statistics. |
| **FedProx** | FedAvg plus a proximal term `(mu/2)||w - w_G||^2` in the local loss (`mu = 0.01`). |
| **FedBN** | BatchNorm scale, shift and running statistics stay local; other layers are averaged. |
| **QAA (proposed)** | FedAvg with quality-modulated weights `n_k · q_k`; no tuned parameter. |

**Shared model:** a 256 → 256 → 64 embedding network (82,496 trainable parameters) with BatchNorm, ReLU and L2 normalisation. Matching score is cosine similarity. Training uses a supervised contrastive loss (temperature `tau = 0.05`), with all gradients hand-derived in NumPy and verified by a finite-difference gradient check (max relative error 1.0 × 10⁻⁶).

The notebook covers: setup and configuration, image loading, pre-processing and quality proxy, fixed Gabor descriptor, identity-disjoint partitioning, the embedding network and hand-written gradients, the four federated algorithms, metrics, statistical tests, figures, and a final conclusion block generated from the numbers.


### Requirements

- Python 3.9+
- NumPy, pandas, matplotlib, OpenCV (`opencv-python`), SciPy, scikit-learn, Pillow
- No GPU required; runs on CPU in roughly 15 minutes for the full experiment

```bash
pip install numpy pandas matplotlib opencv-python scipy scikit-learn pillow jupyter
```

### Data
Simply Download from my Github, or from my shared google drive named "Datasets.zip" and upload when the notebook cell redirect to upload file

Download FVC2004 set B (DB1_B–DB4_B) and either:
- Place it next to the notebook as `Datasets/` or `Dataset/`, or
- Upload `Datasets.zip` when prompted (Colab), or
- Set the environment variable `FVC_DATA=/path/to/dataset`.

The notebook asserts 320 images, 10 identities per sensor, 8 impressions each.

### Run==============

```bash
jupyter notebook DS_Project.ipynb
```

Run all cells top to bottom. 
When the 3rd notebook cell asks please upload datasets.zip files (You can get the file in my Google Drive, or Github repository) 
The notebook is deterministic given `SEED = 2024`. For a quick smoke test, set `QUICK = True` (1 repeat, 10 rounds, 3 augmented views).

All outputs are written to `fvc_results/` (figures, tables, conclusion) and zipped at the end.

### Key configuration (`CFG`)

| Parameter | Value | Parameter | Value |
|-----------|-------|-----------|-------|
| Seed | 2024 | Rounds × local steps | 20 × 10 |
| Folds × repeats | 5 × 5 | Batch size | 64 |
| Window / grid | 256 px / 4 × 4 | Learning rate (Adam) | 3 × 10⁻³ |
| Gabor periods / orientations | 7, 10 px / 8 | Weight decay | 10⁻⁴ |
| Augmented views per image | 8 (9 total views) | Contrastive temperature | 0.05 |
| Hidden / embedding size | 256 / 64 | FedProx mu | 0.01 |
| Descriptor dimension | 256 | QAA gamma | 1 (fixed) |

---

## Reproducibility and safeguards

- Identity-disjoint splits are enforced by assertions: no identity appears in more than one of train, calibration and test.
- Every method is scored on **identical pairs**, verified at runtime.
- Acc, BalAcc, FAR, FRR and AUC are re-derived independently from raw stored scores; 25 method × repeat consistency checks must pass.
- A pipeline check fails loudly if two methods produce identical score arrays or if federated models are near chance.
- Thresholds come only from calibration identities, never test data.

---

## Limitations

- **Tiny dataset:** 40 identities and 320 images; the five repeats re-partition the same identities, so SDs and p-values describe split-to-split variability only.
- **Simulated federation:** four equal-size clients, so differences arise only from BN handling, the proximal term and quality weights.
- **Handcrafted front end:** a fixed Gabor descriptor, not a CNN trained on pixels.
- **Simple quality proxy:** coherence-based, not a standardised NFIQ-style measure; it only partly explains sensor-wise performance (e.g., DB2 is worst despite middling quality).
- **No cross-sensor verification:** enrol-on-one-sensor / probe-on-another was not evaluated.
- **No privacy attack or secure-aggregation overhead** was measured.

---

## Recommendations for future work

1. Scale up to larger multi-sensor collections with genuinely external test identities.
2. Replace the coherence proxy with a standardised quality estimator.
3. Test regimes with unequal client sizes, many clients and stronger quality gaps, and tune `gamma` only on held-out validation.
4. Move to deep end-to-end models and evaluate cross-sensor verification.
5. Always report FAR/FRR, TAR@FAR and the reject-all baseline alongside accuracy.
6. Combine QAA with secure aggregation and measure the leakage cost of sharing the scalar quality.

---

## AI assistance disclosure

Generative AI tools were used as a ** to help during preparing our reports particularly output analysis and grammar checking, and coding assistant** during this project. Specifically, AI assistance helped with:
- Drafting and editing prose in the report and this README (structure, clarity, grammar).
- Suggesting code snippets and debugging support for the NumPy implementation (e.g., gradient expressions, plotting boilerplate).
- Explaining concepts and helping organise the literature review.

The research design, experimental protocol, implementation decisions, data analysis and interpretation of results are the authors' own work. AI was **not** used to generate experimental results or to fabricate data.

### How the AI-assisted output was verified

- **Code correctness:** all hand-derived gradients are checked against a float64 finite-difference gradient check (max relative error 1.0 × 10⁻⁶, well under the 10⁻³ threshold). Any AI-suggested code was run and its outputs inspected before inclusion.
- **Metric integrity:** every reported metric (Acc, BalAcc, FAR, FRR, AUC) is re-derived independently from raw stored scores, and 25 method × repeat consistency checks must pass. AUC is recomputed three ways (ROC trapezoid, Mann–Whitney, and direct).
- **Leakage checks:** hard assertions confirm identity-disjoint splits and that all methods are scored on identical pairs. The pipeline fails if two methods produce identical scores.
- **Statistical claims:** paired bootstrap intervals and Wilcoxon tests were recomputed from stored fold-level results, not taken on trust. Claims were softened where intervals included zero or where correction for multiple comparisons was needed.
- **Numerical results:** every number in the report and README traces back to a table or figure regenerated by the notebook. Prose was cross-checked against those outputs, and discrepancies were corrected manually.
- **Writing:** AI-drafted text was reviewed, fact-checked against the code and results, and rewritten where it overstated the findings.

---

## References

Key sources include FVC2004 [Maio et al., 2004], FedAvg [McMahan et al., 2017], FedProx [Li et al., 2020], FedBN [Li et al., 2021], supervised contrastive learning [Khosla et al., 2020], and fingerprint quality estimation [Tabassi et al., 2004; Alonso-Fernandez et al., 2007]. The full reference list (37 entries) is in the project report.

---

## License and contact

This project was completed for academic coursework at UCAS. For questions, please contact the authors via the repository.
