# PyMentor Deployment & AI Resource Planning Guide

## 1. Docker Compose Operations

Run from the repository root:

```bash
# Validate compose configuration
docker compose -f deployment/docker-compose.yml config

# Build all images (Python AI Engine, Express Gateway, React Frontend)
docker compose -f deployment/docker-compose.yml build

# Start all services in the background
docker compose -f deployment/docker-compose.yml up -d

# Check container health & status
docker compose -f deployment/docker-compose.yml ps

# Stream logs
docker compose -f deployment/docker-compose.yml logs -f

# Stop and remove containers (volumes remain persisted)
docker compose -f deployment/docker-compose.yml down
```

Pull Ollama models inside the `pymentor-ollama` container after the first startup:

```bash
docker exec -it pymentor-ollama ollama pull bge-m3
docker exec -it pymentor-ollama ollama pull llama3.2
```

---

## 2. AI Model Deployment & Resource Planning

PyMentor runs three distinct AI workloads with very different hardware profiles:

| Component | Model | Disk Footprint | Memory / VRAM Requirement | Compute Characteristic |
|---|---|---|---|---|
| Speech-to-Text | Whisper `large-v2` | ~3.0 GB weights | 6–10 GB RAM (CPU) or ~5–6 GB VRAM (FP16 GPU) | Heavy burst during video upload |
| Embeddings | Ollama `bge-m3` (1024-d) | ~1.2 GB | ~1.5–2.5 GB RAM / VRAM | Batched per-chunk + 1 vector per query |
| LLM Generation | Ollama `llama3.2` (3B) | ~2.0 GB (Q4) | ~3–4 GB RAM / VRAM | Interactive latency-sensitive per query |
| Vector Index | `embeddings.joblib` (16,154 rows) | ~150 MB disk | ~66 MB normalized float32 matrix in RAM | Fast $O(N \times D)$ NumPy dot product |

### Option A vs. Option B Comparison

| Dimension | Option A: Single Azure VM (All-in-One) | Option B: App VM + Hosted/Dedicated AI Endpoints |
|---|---|---|
| **Architecture** | React + Express + Mongo + Python AI + Ollama + Whisper on one VM | React + Express + Managed DB on small CPU VM; GPU/Hosted API for Whisper & LLM |
| **Recommended VM** | GPU VM `Standard_NC4as_T4_v3` (4 vCPU, 28 GB RAM, T4 16 GB VRAM) or CPU `Standard_D8s_v5` (32 GB RAM, slow transcription) | App VM `Standard_B2s` / `D2s_v5` + separate GPU VM or Azure OpenAI / Managed Ollama endpoint |
| **Latency** | Fast on T4 GPU; slow (15–60s+ LLM, minutes per video) on CPU-only | Consistently low latency; web app stays responsive during heavy uploads |
| **Operational Complexity** | Lowest (single `docker compose up`) | Medium (endpoint auth, network peering, multiple services) |
| **Recommendation** | Best for **course/university single-team deployments** on `Standard_NC4as_T4_v3` | Best for **multi-user concurrent uploads** where transcription must not starve web traffic |

> **Important:** A small 1–2 vCPU / 4 GB RAM VM (e.g., `B1s`/`B2s`) **cannot** run Whisper `large-v2`, `bge-m3`, and `llama3.2` simultaneously without OOM crashes. Use at least **16 GB RAM** for query-only CPU mode (`embeddings.joblib` + Ollama) and **28+ GB RAM with NVIDIA T4 GPU** (`Standard_NC4as_T4_v3`) if live Whisper `large-v2` video transcription is enabled.

---

## 3. Rollback Procedure

Because GitHub Actions tags images with `${{ github.sha }}` (and never relies solely on `latest`):

```bash
# On the Ubuntu VM, pin the previous working SHA tag in deployment/docker-compose.yml or override env:
docker pull <ACR_NAME>.azurecr.io/pymentor-ai:<PREVIOUS_SHA>
docker pull <ACR_NAME>.azurecr.io/pymentor-express-api:<PREVIOUS_SHA>
docker pull <ACR_NAME>.azurecr.io/pymentor-frontend:<PREVIOUS_SHA>
docker compose -f deployment/docker-compose.yml up -d --no-build
```
