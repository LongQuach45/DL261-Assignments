# CO3133 — Assignment 3: Multimodal Deep Learning

**Task:** ABO product classification from an original catalog image and English title.<br>
**Classes:** Chair, Grocery, Rug, Shoes, Sofa.<br>
**Group:** MobyDick · **Instructor:** Le Thanh Sach · **Semester:** 261.<br>
**Approval:** Approved, confirmed by Quach Kien Long in the implementation planning conversation; no additional conditions supplied.

[Dataset Proposal](../proposal/dataset.md) · [Assignment page](https://longquach45.github.io/DL261-Assignments/assignments/a3.html) · [AI Usage Disclosure](AI_USAGE.md)

## Project structure

```text
source/
├── configs/default.json       # Fixed preprocessing, models, schedule and seeds
├── data.py                    # Download, media audit, family splits and feature cache
├── models/                    # Frozen encoders, unimodal heads and fusion designs
├── trainer.py                 # Train, validation selection and checkpoint evaluation
├── analysis.py                # EDA, interactions, errors, ablation, figures and timing
├── interpretability.py        # Checkpoint Grad-CAM and title integrated gradients
├── utils.py                   # Seeds, hashes, serialization and device synchronization
├── main.py                    # Stage/milestone CLI
├── tests/                     # Offline correctness and integration tests
├── manifests/                 # Final split, exclusions, media audit and provenance
├── results/                   # CSV/JSON measurements, run logs and figures
├── reproducibility.json       # Actual environment, configuration and artifact provenance
├── requirements.txt           # Pinned direct dependencies
└── requirements-lock.txt      # Full measured-environment snapshot
```

Downloaded media (`data/`), cached features (`cache/`), checkpoints and debug outputs are Git-ignored.

## Installation

Measured platform: Apple M4 Max MacBook Pro, 36 GB unified memory, Python 3.14, PyTorch MPS. Actual package versions are pinned and recorded in the run metadata.

```bash
cd assignments/assignment-3/source
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
```

CPU/CUDA are explicit alternatives with different timing/numerical behavior. An explicitly requested unavailable accelerator fails rather than silently falling back.

## Data preparation

```bash
python main.py --stage prepare --device mps
python main.py --stage extract --device mps
```

The official listing shards, image metadata and original main images are downloaded automatically. An optional `--data-root PATH` reuses an existing cache. Preparation records source hashes, missing/corrupt records, dimensions, byte/pixel duplicates and perceptual-hash candidates across the five-class candidate pool.

Canonical products prefer the US marketplace. Families connect shared images, normalized titles and specific brand/model values. Empty/generic model identifiers are ignored. Conservatively group **all pHash-distance ≤4 candidates** before splitting; this can over-group similar products. Exclude mixed-category components. Cap Grocery at 3,000 using complete groups.

StratifiedGroupKFold (10 folds, seed 42) assigns fold 0 to test, fold 1 to validation and the rest to training. Actual counts are in `results/eda_class_counts.csv`; preliminary proposal counts can change after the full media audit. No entity/family spans partitions.

Preparation validates and reuses the frozen tracked manifest, downloads its images on a clean clone, and verifies every image checksum without changing the split. To independently regenerate selection, archive the tracked manifests, rerun preparation from the recorded source inventory, and compare the regenerated manifest checksum before accepting it. Never change selection after test inspection.

Images become RGB, aspect-preserving white-padded 224×224 tensors with ImageNet normalization. Original titles use DistilBERT tokenization, attention masks and at most 64 tokens. IDs, category fields and grouping keys never enter the model. Feature-cache keys cover content, split, preprocessing, encoder revision and dependency versions.

## Training and evaluation

After full preparation, run the isolated debugging pipeline:

```bash
python main.py --stage extract --debug --device mps
python main.py --stage train --debug --device mps
python main.py --stage evaluate --debug --device mps
python main.py --stage analyze --debug --device mps
```

Debug uses at most 10/3/3 pairs per class, two epochs and seed 42; final outputs remain separate. Commit measured source/configuration before full training:

```bash
python main.py --stage train --milestone m3 --device mps
python main.py --stage evaluate --milestone m3 --device mps
python main.py --stage analyze --milestone m3 --device mps
```

Finish all training and validation-based selection before evaluating final test checkpoints. `--milestone m2` restricts execution to both unimodal models and concatenation; `m3`/`all` includes learned and fixed gating. `--stage all` runs preparation through analysis and, for M3, post-training attribution. Stages reuse completed data/features; incomplete training restarts rather than being treated as complete.

### Image and text interpretability

Generate explanations directly from the existing seed-42 checkpoints:

```bash
python main.py --stage interpret --device mps
```

The stage selects the first test ID for agreement, rescue in each direction, a non-swatch failure and a swatch failure. Each example uses the **gated model's predicted-class logit as the common target**. It compares image-only and gated-fusion Grad-CAM at ResNet-18 `layer4[-1]`, plus text-only and gated-fusion integrated gradients of title word embeddings. The companion modality is held fixed for each fusion explanation.

The text baseline replaces ordinary word embeddings with PAD embeddings while keeping special tokens, attention masks and positions fixed. Signed subword contributions are summed for word highlighting. Gauss–Legendre integration starts at 64 points and doubles up to 512 when the completeness residual exceeds `0.01 + 0.01 × |logit difference|`; CLI flags `--attribution-steps` and `--attribution-max-steps` control these values. Grad-CAM colors are normalized per image; text colors are relative within each panel. Raw signed scores and completeness checks accompany the figures.

For LaTeX, use the PDF versions of `eda_samples`, `modality_conflict`, `gradcam_comparison` and `token_attribution_comparison` in `results/`. These figures are laid out at 6.4 inches wide, with embedded fonts and 300 dpi PNG companions. Include them at full text width:

`eda_samples` shows source image–title pairs, native pixel dimensions and class labels. `preprocessed_batch` shows the image branch's resized, white-padded 224×224 inputs, denormalized for display.

```latex
\includegraphics[width=\linewidth]{gradcam_comparison.pdf}
```

`report_figures.render_saved_figures(data_root, results, manifest, classes)` regenerates these four layouts from the original images and saved predictions/attributions.

This stage reconnects frozen encoders to the trained heads with gradients enabled for inputs/embeddings. It performs no optimizer updates. Saved probabilities are reconciled with the reconnected model; model states, checkpoints, manifests, primary metric tables and predictions are checksum-checked for invariance. No feature cache is needed for this standalone stage.

Methods: Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391), ICCV 2017; Sundararajan et al., [Integrated Gradients](https://arxiv.org/abs/1703.01365), ICML 2017. These are conditional explanations for the selected target and baseline.

| Configuration | Trainable method |
|---|---|
| Image only | ResNet-18 512-dimensional features → linear five-class head |
| Text only | DistilBERT masked-mean 768-dimensional features → linear head |
| Concatenation | Concatenated features → 256-unit ReLU MLP → classifier |
| Learned gate | Separate 256-dimensional tanh projections → sigmoid vector gate → classifier |
| Fixed gate | Same projections/classifier; fixed equal modality weights |

Encoders are frozen pretrained library implementations, kept in evaluation mode; heads, alignment, fusion, training/evaluation and analysis are implemented for the assignment. No auxiliary encoder loss or backbone fine-tuning is used. Learned fusion is `g*h_image+(1-g)*h_text`; the ablation fixes `g=0.5` and retrains the remaining head.

All five models use seeds 42/43/44, fixed split seed 42, training-only class-weighted cross-entropy (`N/(5*n_class)`), AdamW (`lr=1e-3`, weight decay `1e-4`), batch 32 and 20 epochs. No augmentation, scheduler or early stopping. Select maximum validation macro-F1, then lower validation loss, then earlier epoch.

Hypotheses, changed/fixed factors and decision criteria follow proposal section 6. Compare modalities, concatenation against unimodal models, gated against concatenated fusion, and learned against fixed gating. Keep data, encoder features, optimizer, loss, schedule and checkpoint rules fixed; account for parameter differences. Fusion need not beat the stronger unimodal model.

## Recorded outputs

Final media-validated scope: **5,851 pairs**, split **4,642 / 512 / 697**, with five classes and disjoint family groups. All 15 measured runs finished. Seed-42 gated fusion achieves **98.71% accuracy / 93.99% macro-F1**; fixed gating has the higher three-seed mean macro-F1 (**93.97%** versus **93.39%**). Adaptive gating therefore has no demonstrated benefit in this study.

Read [experimental findings and limitations](results/DISCUSSION.md) and the [handbook completion check](results/handbook_check.json) for results and remaining deliverables.

- `comparison_summary.csv`: seed-42 comparison with validation/test metrics, parameters, head training and latency.
- `comparison_runs.csv`, `comparison_aggregate.csv`: all seeds and mean/sample standard deviation; never choose a seed using test results.
- `runs/<run_id>/`: epoch history, provenance, checkpoint hash, test predictions/probabilities and per-class metrics.
- `ablation_gate_summary.csv`: learned/fixed gate comparisons.
- `modality_interaction_*.csv`: agreement, rescue, disagreement and fusion-failure counts and IDs.
- `modality_removal_diagnostics.csv`: inference interventions, separate from trained unimodal baselines. Gated heads bypass the removed branch; both absent means abstain.
- `compute_summary.csv`: synchronized warm-up timing of encoders/head and end-to-end cached-disk decode, preprocessing, tokenization and transfer; network downloads excluded.
- EDA, curves, confusion matrices, three-tier predictions and modality-interaction grids are PNG figures with source-image attribution.
- `gradcam_comparison.png`, `token_attribution_comparison.png`: paired image/text attribution figures; `interpretability/` contains selection IDs, token scores, raw maps, completeness checks and provenance.
- `error_taxonomy_<model>.csv`: reproducible swatch-title, other seating and remaining confusion groups; interpretations and improvement ideas are in `DISCUSSION.md`.
- `test-results.xml`, `browser-check.json`, `handbook_check.json`, and `execution.log`: verification and full measured-pipeline execution records.

Reconcile all final artifacts independently with `python verify_results.py`. Browser checks cover the production build.

Feature extraction is a shared cost, reported separately from head training. MPS live allocation is not peak VRAM; unsupported allocator peaks remain null. Unified memory differs from dedicated GPU memory. MPS results can differ numerically across devices/runtime versions despite seeding.

Checkpoints: `checkpoints/<model>_seed<seed>_best.pth`. Reconstruct using the recorded manifest, pretrained revisions, dependency lock and training commands. Each run records source commit, configuration, logs and checkpoint hash; evaluation reloads and checks predictions.

## Academic Integrity and AI Usage Disclosure

[`AI_USAGE.md`](AI_USAGE.md) documents four Google Gemini records for Le Quoc Binh—data/EDA; Quach Kien Long—models/training and compute on Apple M4 Max/MPS; Le Thanh Lam—ablation/modality analysis; To Nha Vy—qualitative results/documentation. A fifth record documents Quach Kien Long's OpenAI Codex (GPT-6.1 Sol) use for implementation, experiment execution, testing and repository review. Source documentation, manifests, predictions, checkpoint hashes, CSVs, tests and local builds support the recorded project checks.

## License and final deliverables

ABO images/listings: © Amazon.com, [CC BY 4.0](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/LICENSE-CC-BY-4.0.txt). Dataset: Collins et al., *ABO: Dataset and Benchmarks for Real-World 3D Object Understanding*, CVPR 2022. [Official source](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html). Figures resize/arrange source images and add annotations. Architecture citations appear in the [proposal](../proposal/dataset.md#references).

**Report, slides, YouTube presentation and LMS submission:** pending. LMS report filename: `MobyDick_A3_Report.pdf`. All four members must participate in a public/unlisted video titled `CO3133-Semester-261 – Group MobyDick – Assignment 3`, including modality support/conflict discussion. Include AI disclosure in the final report.
