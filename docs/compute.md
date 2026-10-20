# Compute plan

**Status: deferred.** GPU lab reservation and HPC access will be arranged later (owner: Karthik).
Phase 0-1 (data work) does not need a GPU.

| Resource | Use | Status |
|---|---|---|
| Laptop (Apple Silicon, macOS) | Phase 0-1 data pipeline, unit tests, small pilots | Available |
| Google Colab / Kaggle (free) | Heavy preprocessing, pilots; EDA notebook already ran here | Available, quotas not yet recorded |
| SJSU Applied Data Science GPU lab (RTX 4090/5090) | GIN reproduction, model training (Phase 2+) | Not yet requested |
| SJSU CoE HPC | Larger graph-model runs (Part 2) | Not yet requested |

Rule: no paid GPUs. If compute falls short, reduce scope (see main.md section 9), do not spend.

TODO before Phase 2: confirm lab access and limits; time one small training job; record Colab/Kaggle quotas.
