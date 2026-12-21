# RePro
Official code for "Register Tokens Hijack Feature-Level Transfer Attacks"
# RePro: Register-Projected Feature Disruption

Official implementation for **"Register Tokens Hijack Feature-Level Transfer Attacks: Projecting Them Out for Highly Transferable Vision-Language Adversarial Examples"**.

## Repository Contents

- `Flickr1000dataset.ipynb`: End-to-end Flickr30K 1K evaluation pipeline (`SA-AET` and `SA-AET + RePro`), including offline register-basis extraction (Algorithm 1), the `RegImageAttacker` RePro plug-in (Algorithm 2), paired per-image bootstrap/permutation tests with Holm correction, and multi-seed evaluation (seeds 42–44).
- `cocodataset.ipynb`: MSCOCO (1K subset of the 5K test split) evaluation pipeline using the same RePro settings without re-tuning.

> **Note for reviewers:** This anonymous repository provides the core RePro implementation, SA-AET integration patches, and main benchmark notebooks. Full ablation scripts (SGA/DRA/OT-Attack*/CMI-Attack* plug-in runs, rank/sensitivity/runtime profiles, and open-MLLM evaluation) will be released publicly upon acceptance.

## Core Settings

- **Stage A (Offline Register Basis, Algorithm 1):** 96 non-test COCO `val2014` images (disjoint from all COCO test/val lists), register threshold $\tau = 5\times$ median patch-token norm (CLS excluded), minimum $n_{\min} = 8$ images per block, rank-1 top right-singular vector $u_l$.
- **Stage B (Online RePro Plug-in, Algorithm 2):** ViT blocks $\mathcal{L} = \{7, 8, 9, 10\}$ (1-indexed), orthogonal projection $P_l = I - u_l u_l^\top$, weight $\lambda = 4$, attack budget $\epsilon = 8/255$, $\alpha = 2/255$, $K = 10$ steps, multi-scale views $\{0.5, 0.75, 1.0, 1.25, 1.5\}$.

## Documented Fixes to Official SA-AET Code (Appendix A)

The notebooks automatically clone the official SA-AET repository and apply two non-algorithmic fixes required to run the full 1K evaluation:

1. **Import fix (`eval_AET.py`, `eval.py`):** Updates `from dataset import paired_dataset` to `from dataset import paired_dataset, paired_dataset2` to resolve a `NameError` during evaluation.
2. **Chunked caption-corpus encoding (`SA_AET.py`):** Encodes the caption corpus once per run in chunks of 256 and caches the resulting text features instead of re-encoding all captions in a single forward pass every batch (identical features, avoids GPU OOM).

## Environment

Tested with Python 3.10, `torch==2.1.0`, `torchvision==0.16.0`, `transformers==4.28.1`, `timm==0.6.13`, `ftfy==6.1.1`, `ruamel.yaml==0.17.21`, and `numpy<2`.
