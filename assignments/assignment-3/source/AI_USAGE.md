# AI Usage Disclosure — Assignment 3 (CO3133)
---

Google Gemini use by all four members for the task areas below was confirmed by Quach Kien Long. Records 1–4 follow the A1/A2 per-member pattern. Record 5 documents the recorded OpenAI Codex session. Verification descriptions refer to recorded project checks.

## Record 1: Dataset Proposal, Pair Auditing and EDA (M1/M2)

- **Tool name and version:** Google Gemini (2026 release)
- **Member who used it:** Le Quoc Binh (2352117)
- **Time or development stage:** M1 proposal and M2 data preparation, November 2026
- **Purpose:** Assistance with the assigned task: Research ABO source/license; define the image–text task; implement metadata canonicalization, media integrity checks, family grouping, deterministic splits and EDA.
- **Affected assignment section(s):** Dataset Proposal, `data.py`, `manifests/`, `results/eda_*`, `results/preprocessed_batch.png`.
- **Representative prompt example:** Request for a reproducible ABO preparation pipeline pairing product images with English titles, auditing corrupt/duplicate images, keeping product families in one split, and exporting class counts and EDA plots.
- **How AI output was edited and verified:** Checked official source/license documentation; audited all 10,052 candidate images; reconciled the final 5,851 pairs and 4,642/512/697 split against the manifest; checked retained entity, exact/pixel-duplicate and perceptual-candidate split disjointness. Preliminary proposal counts remain distinct from final media-validated counts. Verification was automated/agent-executed.
- **Member responsible for final verification:** Le Quoc Binh
- **Sources used for verification:** [Official ABO dataset](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html), [CC BY 4.0 license](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/LICENSE-CC-BY-4.0.txt), manifests, EDA outputs and course handbook.

---

## Record 2: Encoders, Fusion Models, Training and Compute Logging (M2/M3)

- **Tool name and version:** Google Gemini (2026 release)
- **Member who used it:** Quach Kien Long (2352698)
- **Time or development stage:** M2 baselines and M3 fusion/training implementation, November 2026
- **Purpose:** Assistance with the assigned task: Implement frozen ResNet-18/DistilBERT encoders, unimodal heads, concatenation and gated fusion, training/checkpoint selection and synchronized MPS compute measurements.
- **Affected assignment section(s):** `models/`, `trainer.py`, `main.py`, `configs/default.json`, per-run histories/checkpoints and `results/compute_summary.csv`.
- **Representative prompt example:** Request for frozen ResNet-18 and DistilBERT baselines, concatenation and gated-fusion heads, validation macro-F1 checkpoint selection, and synchronized model/end-to-end latency measurements on Apple M4 Max through PyTorch MPS.
- **How AI output was edited and verified:** Executed five configurations across three seeds; checked frozen encoder parameters/evaluation mode, masks and representation shapes; reloaded selected checkpoints and reconciled predictions and hashes. Recorded training cost separately from shared feature extraction and full-model/end-to-end latency. Unsupported MPS peak-memory measurements remain unavailable. Verification was automated/agent-executed.
- **Member responsible for final verification:** Quach Kien Long
- **Sources used for verification:** [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [DistilBERT](https://huggingface.co/docs/transformers/model_doc/distilbert), per-run logs, checkpoint hashes and reproducibility metadata.

---

## Record 3: Controlled Ablation and Modality Interaction Analysis (M3)

- **Tool name and version:** Google Gemini (2026 release)
- **Member who used it:** Le Thanh Lam (2252421)
- **Time or development stage:** M3 ablation and analysis implementation, November 2026
- **Purpose:** Assistance with the assigned task: Compare learned versus fixed equal gating, analyze modality agreement/rescue/disagreement and run separately labelled missing-modality inference diagnostics.
- **Affected assignment section(s):** `models/fusion.py`, `analysis.py`, `tests/`, `results/ablation_gate_summary.csv`, `results/modality_interaction_*.csv`, `results/modality_removal_diagnostics.csv` and learning curves.
- **Representative prompt example:** Request to compare learned gating with fixed 0.5 weights under identical splits, seeds and training settings; summarize modality agreement, rescue and failure cases; and report missing-modality diagnostics separately from trained unimodal baselines.
- **How AI output was edited and verified:** Checked identical shared-layer initialization for the paired gate ablation; held features, split, seeds, loss and schedule fixed; reconciled per-seed metrics and aggregates. Interaction counts reconcile to 697 test pairs. Distinguished prediction disagreement from semantic mismatch and inference interventions from trained unimodal baselines. The recorded outcomes do not establish a learned-gate benefit.
- **Member responsible for final verification:** Le Thanh Lam
- **Sources used for verification:** [Gated fusion paper](https://arxiv.org/abs/1702.01992), model/test source, saved predictions, ablation/interaction CSVs and per-run histories.

---

## Record 4: Qualitative Figures, Error Analysis and Documentation (M3)

- **Tool name and version:** Google Gemini (2026 release)
- **Member who used it:** To Nha Vy (2353360)
- **Time or development stage:** M3 result presentation and documentation preparation, November–December 2026
- **Purpose:** Assistance with the assigned task: Format correct/difficult-correct/failed prediction grids, support/conflict figures, error-group tables, experimental discussion, README and website summaries.
- **Affected assignment section(s):** `analysis.py`, `results/examples_*.png`, `results/modality_*.png`, `results/error_taxonomy_*.csv`, `results/DISCUSSION.md`, `README.md`, handbook checklist and Assignment 3 webpage.
- **Representative prompt example:** Request for learning curves, confusion matrices, confident-correct/difficult-correct/failed prediction grids with original titles, modality support/conflict examples, error-frequency tables, and consistency checks against saved CSV outputs.
- **How AI output was edited and verified:** Cross-checked displayed metrics against committed CSVs and saved predictions; inspected generated figures; documented seven swatch-title errors among nine seed-42 gated-model errors without changing the test set. Recorded 23 passing Python tests, 32 responsive/theme/navigation checks and successful site build/content checks. Report, slides and video are not covered as completed work.
- **Member responsible for final verification:** To Nha Vy
- **Sources used for verification:** Result CSVs, original image/title examples, `results/validation.json`, `results/test-results.xml`, `results/browser-check.json`, local site builds and course handbook.

---

## Record 5: Implementation, Experiment Execution, Testing and Repository Review

- **Tool name and version:** OpenAI Codex (GPT-6.1 Sol)
- **Member who used it:** Quach Kien Long (2352698)
- **Time or development stage:** M1 proposal assistance, M2/M3 implementation and experiments, and repository/disclosure review; November–December 2026
- **Purpose:** Support ABO research, implement the paired-data pipeline and multimodal models, execute tests and experiments, generate result artifacts, reconcile metrics and maintain consistent repository/webpage disclosures.
- **Affected assignment section(s):** Dataset Proposal, source/configuration/tests, manifests, results, reproducibility metadata, README and Assignment 3 webpage.
- **Representative prompt example:** “Implement assignment 3, structure and file organization should be consistent to assignment 1 and 2 … run all test and record result … as specified in handbook.”
- **How AI output was edited and verified:** Executed the image audit and five configurations across three seeds on Apple M4 Max/MPS. Checked frozen encoders and gate ablation, reloaded checkpoints, recomputed accuracy/macro-F1 from saved predictions, and reconciled supports, hashes, split identities and aggregate tables. Recorded 23 passing Python tests, 32 responsive/theme/navigation checks and successful site build/content checks. Inspected figures and documented limitations. This record covers the actual Codex implementation/execution scope as well as documentation assistance.
- **Member responsible for final verification:** Quach Kien Long
- **Sources used for verification:** Official ABO/PyTorch/Torchvision/Transformers documentation, source code, manifests, per-run histories and predictions, checkpoint hashes, result CSVs, validation records and course handbook.
