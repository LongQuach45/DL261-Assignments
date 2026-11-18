# Assignment 3 — AI Usage Disclosure

## Record 1: Dataset proposal and preliminary audit

- **Tool/model:** OpenAI Codex; exact model/version not recorded.
- **Requesting member:** Quach Kien Long (2352698).
- **Stage:** M1, November 2026.
- **Purpose:** Research ABO source/license, formulate the paired image–text classification study, calculate preliminary distributions and family-aware splits, and prepare an attributed dataset illustration.
- **Affected sections:** Dataset Proposal, preliminary metadata audit, source README, Assignment 3 webpage.
- **Representative prompt:** “Change to a license available dataset, all requirements in handbook must be satisfied … assignment 3 proposal repo and webpage format follow that of assignment 2, give it dataset illustration image like assignment 2.”
- **Editing and verification:** Checked the official ABO documentation and CC BY 4.0 license; executed metadata canonicalization, grouping, split assertions and sample-image decoding; compared generated counts with proposal/webpage tables. Preliminary counts are distinguished from final media-validated counts.
- **Responsible member for final verification:** Quach Kien Long; final student review remains pending.
- **Sources:** [ABO](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html), [official license](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/LICENSE-CC-BY-4.0.txt), course handbook.

## Record 2: Implementation, testing, experiments and presentation of results

- **Tool/model:** OpenAI Codex; exact model/version not recorded.
- **Requesting member:** Quach Kien Long (2352698).
- **Stage:** M2/M3 implementation, November 2026.
- **Purpose:** Implement data auditing, frozen encoders, classification/fusion heads, training/evaluation, controlled ablation, tests, reproducibility records, figures and website integration.
- **Affected sections:** Assignment 3 source, manifests, results, README, reproducibility metadata and public assignment page.
- **Representative prompt:** “Implement assignment 3, structure and file organization should be consistent to assignment 1 and 2 … run all test and record result … as specified in handbook.”
- **Editing and verification:** The agent executes tests and experiments locally. Exact outcomes, source/checkpoint hashes, run IDs and limitations are recorded in the result and reproducibility artifacts; automated checks do not constitute student review. No report, slides, video, instructor feedback or presentation participation is generated or claimed by this record.
- **Responsible member for final verification:** Quach Kien Long; final student review remains pending.
- **Sources:** [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [DistilBERT](https://huggingface.co/docs/transformers/model_doc/distilbert), [gated fusion](https://arxiv.org/abs/1702.01992), handbook and recorded local tests/runs.
