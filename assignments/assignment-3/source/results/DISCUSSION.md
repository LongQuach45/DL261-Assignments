# Assignment 3 — Experimental Findings

Measured on 19 November 2026 using Apple M4 Max / PyTorch MPS, float32, frozen ResNet-18 and DistilBERT encoders. Source revision, resolved configuration, software versions, manifest/cache identities and checkpoint hashes accompany each run. The primary comparison is seed 42; the other seeds assess training variability, not alternative test-set choices.

## Data and EDA

- All **10,052** five-class candidate records had decodable original images and valid metadata joins. No candidate failed retrieval/decoding. Semantic alignment was inspected in samples rather than exhaustively authenticated.
- Family/content grouping excludes **1,673 records** in mixed-category components; the canonicalization audit also records 29 conflicting marketplace-label IDs across the English-eligible metadata. These are different audit stages and must not be added to the selected-subset denominator.
- Conservative pHash grouping records **38,341 candidate edges**; these are not a count of confirmed duplicate products. Examples show different-colored replacement cushions with similar geometry. Such products remain together rather than being treated as independent split samples.
- The final subset has **5,851 pairs**: **4,642 / 512 / 697** train/validation/test, in **2,816 family groups**. Five classes occur in every partition. Group preservation takes priority over exact split proportions.
- Final class totals: Chair 825; Grocery 3,000; Rug 368; Shoes 1,507; Sofa 151. Test supports are 82/249/28/323/15 respectively. Grocery and Shoes dominate accuracy; macro-F1 exposes errors affecting smaller classes.
- Token lengths including special tokens: min 4, median 18, max 46; **no titles exceed the 64-token limit**. Original selected image payloads total **2,199,226,703 bytes** (about 2.05 GiB; repeated file references included).
- Product-type labels include accessories such as replacement cushions and fabric swatches. The task predicts the source taxonomy, which is not always the visible physical object in isolation. Original titles can name the category directly. Retain these limitations rather than cleaning the test set after observing errors.

## Quantitative comparison

| Model | Seed-42 accuracy | Seed-42 macro-F1 | Three-seed accuracy mean | Three-seed macro-F1 mean ± sample SD |
|---|---:|---:|---:|---:|
| Image only | 97.85% | 90.42% | 97.94% | 90.64% ± 0.72 pp |
| Text only | 97.42% | 94.42% | 96.89% | 91.69% ± 3.23 pp |
| Concatenation | 98.42% | 93.32% | 98.52% | 93.60% ± 1.01 pp |
| Learned gate | 98.71% | 93.99% | 98.57% | 93.39% ± 0.53 pp |
| Fixed equal gate | 98.85% | 94.29% | 98.66% | 93.97% ± 0.38 pp |

Exact values: [`comparison_runs.csv`](comparison_runs.csv), [`comparison_aggregate.csv`](comparison_aggregate.csv). Standard deviations describe three training seeds on one fixed split; they are not confidence intervals over independent datasets.

### Training behavior

Training loss falls rapidly, especially for the larger fusion heads, while validation loss is less stable and spikes for learned gating. Near-zero fusion training loss alongside fluctuating validation loss is consistent with overfitting/confident mistakes, rather than a reason to use the final epoch automatically. Small minority-class validation supports also make macro-F1 sensitive to individual predictions. Seed-42 selected epochs are **17 / 13 / 19 / 17 / 5** for image/text/concat/gated/fixed. The fixed-gate checkpoint comes from epoch 5 despite training all 20 epochs. Full per-epoch loss/F1 values and selection records are retained in each run directory.

## Controlled experiments and conclusions

| Experiment | Hypothesis / changed factor | Fixed factors | Metrics and decision rule | Observed conclusion |
|---|---|---|---|---|
| Image vs. text | Modalities differ in predictive evidence; input and encoder change | Manifest, labels, seeds, loss weighting, optimizer/budget and selection | Validation macro-F1 selects checkpoints; report test accuracy/F1 and cost | Seed 42 favors image accuracy but text macro-F1. Text has greater seed variability; neither modality dominates every criterion. This is not an isolated architecture test. |
| Unimodal vs. concatenation | Joint evidence can improve ambiguous cases; inputs/head change | Same frozen features, split, training and evaluation | Compare validation evidence and final test metrics, with capacity differences | Concatenation improves three-seed mean macro-F1 over both unimodal models; seed-42 text macro-F1 remains higher than concatenation. No universal fusion advantage is established. |
| Concatenation vs. gated | Adaptive weighting can improve interaction; fusion design changes | Features, split, seeds, loss, optimizer, 20 epochs and selection | Validation macro-F1, test accuracy/F1, variability and cost | Learned gating improves seed-42 test metrics, but its three-seed mean macro-F1 is slightly lower than concatenation. Evidence is mixed. |
| Learned vs. fixed gate | Learning the gate contributes beyond equal weights | Same projection/classifier design and initial shared weights, features, schedule, seed pairs and selection | Validation macro-F1, final test metrics, capacity/cost | Fixed gating is higher by **0.58 pp** in three-seed mean test macro-F1. The hypothesis of an adaptive-gate benefit is unsupported in this scope. |

All configurations train for 20 epochs with AdamW (0.001, weight decay 0.0001), batch 32 and training-only class-weighted cross-entropy. There is no scheduler, augmentation, early stopping or backbone fine-tuning. Checkpoints maximize validation macro-F1, breaking ties by lower validation loss and earlier epoch. All 15 training/validation runs finished before final test evaluation.

Learned gating has **460,805** trainable parameters versus **329,477** for fixed gating: **131,328 additional parameters**. Shared initial projections/classifiers are identical for each paired seed. The ablation isolates gate learning while acknowledging the resulting capacity difference. Fixed gating's observed mean is not used to retroactively select a different experiment or seed.

## Modality interaction

For the seed-42 gated model, 666/697 pairs are correct in both unimodal models and remain correct under fusion. There are **29 unimodal disagreements**: fusion is correct for **22** and wrong for **7**. Of the 22 successful disagreement cases, **14** follow a correct image prediction and **8** follow a correct text prediction. Both unimodal models are wrong for two other pairs, and fusion also fails on them. There are no both-correct fusion failures or both-wrong fusion rescues in this run.

The support figure shows agreement, text rescuing image, and image rescuing text. A Pinzon sofa title/image pair illustrates image support when text predicts Chair. Failure examples include an accent chair where image predicts Chair but text and fusion predict Sofa. These are prediction-level interactions; a gate value or disagreement alone does not prove a semantic mismatch or causal explanation.

Full identifiers/predictions: [`modality_interaction_cases.csv`](modality_interaction_cases.csv); frequencies: [`modality_interaction_summary.csv`](modality_interaction_summary.csv).

## Error analysis

The seed-42 gated model has **9/697 errors (1.29%)**: eight Chair → Sofa and one Sofa → Chair. Grocery, Rug and Shoes have no errors in this particular run; this does not establish perfect population-level recognition. Sofa precision is **63.64%**, recall **93.33%**, and F1 **75.68%**, reflecting false-positive sofas from the Chair class.

| Error group | Frequency | Examples | Evidence and hypothesized cause | Improvement to investigate |
|---|---:|---|---|---|
| Title contains “swatch” | 7/9 errors; 7/697 test pairs | `B075WXBZG4`, `B07KR2XH26`, `B07KRCGHGK` | Inspected images are fabric textures; titles often omit Chair/Sofa. The parent product-type annotation is hard to infer from an isolated swatch. Source taxonomy ambiguity is a plausible cause, not a verified annotation error. | Add an accessory-aware analysis or separately approved context fields; audit labels with source records. Do not relabel/exclude these test cases after evaluation. |
| Other seating confusion | 2/9 errors; 2/697 test pairs | `B07KXP7MT7`, `B07PXDFW6L` | An accent chair and chaise lounger visually overlap Sofa; one title explicitly says Chair while fusion follows the wrong modality. | Investigate training-only seating examples, calibration and fusion regularization in a separately defined follow-up. |

Rules and frequencies are reproducible from titles, labels and predictions: [`error_taxonomy_gated.csv`](error_taxonomy_gated.csv). Hypothesized causes are not confirmed by attribution maps or causal interventions. The taxonomy describes this test run rather than an externally validated benchmark taxonomy.

## Image and text attribution

The post-training interpretability stage uses the existing seed-42 image-only, text-only and gated checkpoints. Five test pairs are selected by fixed rules: first ID for agreement, text rescue, image rescue, a non-swatch failure and a swatch failure. All panels within a row target the **gated model's predicted-class logit**, including the wrong class in failure rows.

- **Image Grad-CAM:** the last ResNet-18 residual block (`layer4[-1]`), comparing image-only and gated fusion. Fusion's original title representation is held fixed. Positive maps are normalized independently per panel.
- **Text integrated gradients:** input word embeddings, comparing text-only and gated fusion. Fusion's image representation is held fixed. The baseline uses PAD word embeddings with special tokens, attention masks and positions unchanged. Signed subword contributions are aggregated into original title words; display colors are relative within each panel.

All ten text attributions passed completeness checks with 64-point Gauss–Legendre quadrature. The largest absolute residual is approximately **0.000503 target-logit units**. Reconnected model probabilities/labels agree with saved predictions. Encoder/head states and all protected checkpoints, primary metric tables, prediction files and split manifests remain unchanged; no training was performed.

| Case | Example | Observation |
|---|---|---|
| Agreement | `B0006Q5UQ2` | Both image maps highlight the chair's central seating area. “Adirondack” has a strong positive title contribution toward Chair. |
| Text rescues image | `B0735SK5N7` | Image-only predicts Chair, with only 3.2% probability for the common Rug target; fusion predicts Rug at 99.1%. The title maps emphasize “Rug” and size-related words; the fusion image map covers a broader part of the runner. |
| Image rescues text | `B000MKDKQO` | Text-only predicts Chair while image-only and fusion predict Sofa. “Sofa” contributes positively toward the Sofa target in both title maps; the complete text-only score still favors Chair. Image maps localize the sofa's central seating area. |
| Furniture failure | `B07KXP7MT7` | Fusion predicts Sofa for a Chair. “Chair” has a negative contribution toward the Sofa target, while brand/style terms contribute positively. Image maps emphasize the seat; the title word alone does not determine the final class. |
| Swatch failure | `B075WXBZG4` | Both image-only and fusion predict Sofa for a Chair-labelled fabric swatch. The maps highlight texture regions and title tokens rather than an isolated parent furniture object, consistent with the taxonomy ambiguity identified in error analysis. |

These explanations are conditional on the chosen target and baseline. Raw maps, signed token values, integration residuals, selection IDs and source/checkpoint hashes are in [`interpretability/`](interpretability/). Figures: [`gradcam_comparison.png`](gradcam_comparison.png) and [`token_attribution_comparison.png`](token_attribution_comparison.png).

Methods: Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391), ICCV 2017; Sundararajan et al., [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365), ICML 2017.

## Missing-modality diagnostics

Removing images from gated fusion gives 76.47% accuracy / 75.69% macro-F1; removing text gives 96.84% / 89.62%. These bypass interventions differ from training independent text/image baselines. Missing raw modalities are excluded from the primary paired dataset; the model was not trained for missingness. Both absent means abstain.

Full interventions: [`modality_removal_diagnostics.csv`](modality_removal_diagnostics.csv). These observations indicate sensitivity to branch removal, not proof that one modality is universally more important.

## Compute and reproducibility

Shared feature extraction took **86.08 s**; all 15 frozen-feature head training runs totalled **58.87 s**. These exclude downloading, full-corpus auditing, plotting and benchmark execution. The short training time reflects frozen cached encoders and small heads; it is not end-to-end backbone training cost.

On the fixed batch of 32 test pairs, image-only model inference is 0.52 ms/pair and text-only 0.38 ms/pair; gated full encoders/head inference is 0.91 ms/pair. End-to-end cached-disk latency is **10.79 / 0.43 / 11.69 / 11.68 / 11.83 ms/pair** for image/text/concat/gated/fixed respectively. These are amortized batch measurements, not single-request latency. Image decoding/preprocessing dominates the measured end-to-end cost. Network downloads are excluded.

Timing uses five warm-ups, twenty repetitions and MPS synchronization. Live allocations are recorded with both pretrained encoders loaded, not as per-configuration peak VRAM. MPS peak allocator memory is unavailable and remains null. All cost values are machine/batch/cache specific. See [`compute_summary.csv`](compute_summary.csv), per-run JSON/CSV and [`../reproducibility.json`](../reproducibility.json).

## Limitations and final status

One family-aware split, three training seeds, five imbalanced categories, small Sofa/Rug test supports, lexical/category shortcuts, source-taxonomy accessories, sampled semantic review and conservative duplicate grouping limit generalization. Grouping does not establish that every repeated brand/event is detected. No statistical significance or causal-gate claim is made.

The implementation/results package is available for group review. The **final report, slides, all-member public/unlisted YouTube presentation, final student verification and LMS submission remain outstanding**. The final report must follow all three handbook parts, include AI disclosure, cite the recorded results and be submitted as `MobyDick_A3_Report.pdf`. This package does not claim an overall completed M3 submission.
