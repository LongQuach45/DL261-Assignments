# Assignment 3 — Handbook Completion Check

Checked 19 November 2026 against `handbook-ene-v2.pdf`, including shared rules and Part IV. This is a **local implementation/results package**, not a claim of completed submission or publication.

| Handbook requirement | Status and evidence |
|---|---|
| 7.6, 27: proposal and approval before main experiments | Approved, confirmed by Quach Kien Long before execution; proposal and approval record retained. No additional instructor conditions supplied. |
| 28.1: genuine paired modalities and validity checks | Same-product original image/title joins; all 10,052 candidate images decode, with no failed fetch/decode. Missing metadata, conflicting labels and grouping exclusions are logged. Sampled semantic observations and taxonomy ambiguity are discussed; exhaustive semantic verification is not claimed. |
| 28.1: entity-level split / leakage prevention | Unique canonical products and family groups; exact byte/pixel and conservative perceptual candidates stay together. Independent artifact verification checks all retained duplicate edges against splits. |
| 28.2: default classification size | Five classes and 5,851 valid paired samples; all classes occur in train/validation/test. The A3 threshold concerns paired samples, not A2's training-sample threshold. |
| 29.1: two unimodal, simple fusion, improved model | Image-only, text-only, concatenation and learned gating; fixed gating is an additional controlled ablation. Five configurations × three seeds = 15 completed runs. |
| 29.2: complete method specification | Encoders, 512/768-dimensional representations, pairing, intermediate fusion, projection/gate operations, cross-entropy losses, training, missing-modality policy and frozen pretraining strategy are documented and implemented. |
| 29.2: ablation | Learned vs fixed equal gating, with matched shared-layer initialization and recorded parameter difference. Additional modality-removal diagnostics are labelled inference interventions. |
| 29.3: classification metrics | Accuracy and macro-F1; per-class precision/recall/F1/support and confusion matrices accompany saved predictions. |
| 30: controlled experimental design | Hypotheses, changed/fixed factors, metrics and conclusion criteria appear in `DISCUSSION.md`; no claim that learned fusion must win. |
| 30: quantitative, qualitative, support/conflict and errors | Three-seed summaries, curves, three-tier examples, agreement/rescue/disagreement cases, confused pairs and reproducible error-group frequencies with hypothesized causes/improvements. Prediction disagreement is distinguished from semantic mismatch. |
| 30: compute and reproducibility | Actual hardware/software, seeds, checkpoint rules, total/trainable parameters, feature/head cost and synchronized model/end-to-end timing. Unsupported MPS peak allocation remains unavailable, not fabricated. |
| 31: multimodal EDA | Pair/class/split counts, missing/decode outcomes, token lengths/truncation, dimensions/aspect ratios, storage and sampled pair quality. Preprocessed image batch and original image/title examples are provided. |
| 4.2: reproducible source package | Installation/preparation/train/evaluate commands, pinned dependencies, configuration, seeds, environment, manifest, pretrained revisions, checkpoint hashes, run histories/predictions and measured source commit. Checkpoints have reconstruction instructions and remain Git-ignored. |
| 2.1–2.2: landing/assignment pages | Local build preserves course/group/member identity, all nine assignment headings, real results/figures, proposal/approval, AI record and truthful resource statuses. Thirty-two responsive/theme/navigation checks pass. |
| 5: AI disclosure | Detailed A3 record, shared summary and assignment-page summary prepared; automated verification distinguished from pending student review. Disclosure must also appear in the group-supplied final report. |
| 3, 4.1: final report | **Pending group provision.** Must contain all three required parts and use the actual recorded results, methods, limitations and AI disclosure. |
| 4.1: slides | **Pending group provision.** |
| 2.3, 4.1: YouTube presentation | **Pending group provision.** Public/unlisted, every member presents/defends; include modality interaction. Title: `CO3133-Semester-261 – Group MobyDick – Assignment 3`. |
| 4.1, 7: LMS submission | **Pending group action.** Submit `MobyDick_A3_Report.pdf` through the group representative by 2 December 2026, 23:59 GMT+7. No submission is claimed. |
| Publication and final review | **Pending.** Local commits are allowed; push/deployment is withheld until explicitly authorized. Student verification and presentation participation cannot be supplied by automated tests. |

Machine-readable checks: [`handbook_check.json`](handbook_check.json), [`validation.json`](validation.json), [`test-results.xml`](test-results.xml), [`browser-check.json`](browser-check.json). Detailed findings: [`DISCUSSION.md`](DISCUSSION.md). Full training/extraction/evaluation log: [`execution.log`](execution.log).

**Conclusion:** the implementation and experiment requirements are covered locally. Overall M3 is **not complete** until the pending report, slides, video, student review, publication and LMS submission are finished.
