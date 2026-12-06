# PyMentor — Domain-Independent Intelligent Tutoring System

PyMentor is a production-ready, domain-independent intelligent tutoring system powered by **Video-to-Text Processing (FFmpeg + OpenAI Whisper `large-v2`)** and **Retrieval-Augmented Generation (Ollama `bge-m3` + `llama3.2`)**. Users can upload educational videos or query pre-indexed lecture embeddings and receive strictly grounded answers with exact source video references and timestamp citations.

---

## 1. Project Overview

PyMentor transforms raw educational videos into a searchable semantic knowledge base and provides a responsive web UI + REST API for grounded Q&A:

- **Automated Video Ingestion Pipeline**: Upload videos -> validate format/size/MIME -> extract audio via FFmpeg -> transcribe with Whisper `large-v2` -> clean & chunk into configurable 200–400-word segments -> embed with `bge-m3` -> persist vectors and metadata.
- **Backward Compatible**: Directly supports existing `embeddings.joblib` (16,154 pre-indexed 1024-dim BGE-M3 chunks) and `chat_history` SQLite schema.
- **Grounded RAG Answers**: Retrieves top-$k$ chunks above a configurable similarity threshold via L2-normalized batched cosine similarity, and generates answers using `llama3.2` without fabricating facts when relevant context is unavailable.

---

## 2. Architecture (MERN + Python AI Engine)

```text
                        ┌────────────────────────────┐
                        │     User Browser (React)   │
                        └─────────────┬──────────────┘
                                      │ HTTP / HTTPS
                        ┌─────────────▼──────────────┐
                        │   Nginx Reverse Proxy (:80) │
                        └──────┬──────────────┬──────┘
                    / (React)  │              │ /api/*, /health, /ready
               ┌───────────────▼──┐        ┌──▼─────────────────────────┐
               │ React Vite Build │        │ Node.js + Express (:4000)  │
               │ (frontend/)      │        │ MongoDB + SQLite Hybrid DB │
               └──────────────────┘        └──────────────┬─────────────┘
                                                          │ Internal HTTP
                                           ┌──────────────▼─────────────┐
                                           │ Python AI Engine (:5000)   │
                                           │ FFmpeg · Whisper · Joblib  │
                                           └──────────────┬─────────────┘
                                                          │
                                           ┌──────────────▼─────────────┐
                                           │     Ollama (:11434)        │
                                           │   bge-m3 + llama3.2        │
                                           └────────────────────────────┘
```

### Video Processing Pipeline
```text
Video Upload -> File Validation -> SHA-256 Deduplication -> FFmpeg Audio Extraction
-> Whisper Transcription -> Transcript Cleaning -> Word Chunking (200-400 words)
-> BGE-M3 Embeddings -> Atomic Joblib Persistence + SQL Metadata
```

### RAG Query Pipeline
```text
User Question -> Pydantic Validation -> BGE-M3 Query Embedding -> Cosine Similarity Top-K
-> Threshold Filter -> Grounded Context Prompt -> Llama 3.2 Generation -> Answer + Sources
```

---

## 3. Folder Structure

```text
PyMentor/
├── app/
│   ├── __init__.py                 # Flask app factory (create_app)
│   ├── main.py                     # WSGI / CLI entry point
│   ├── api/
│   │   ├── dependencies.py         # ServiceContainer dependency injection
│   │   └── routes/
│   │       ├── health.py           # /health and /ready endpoints
│   │       ├── videos.py           # /api/v1/videos CRUD & retry
│   │       ├── questions.py        # /api/v1/questions & /api/v1/history
│   │       └── web.py              # HTML UI routes
│   ├── core/
│   │   ├── config.py               # Pydantic BaseSettings (.env config)
│   │   ├── logging.py              # Text & JSON structured logging
│   │   ├── exceptions.py           # Domain exception hierarchy & error handlers
│   │   └── security.py             # Upload validation, path traversal guard, CORS
│   ├── models/
│   │   ├── database_models.py      # SQLAlchemy ORM models
│   │   └── schemas.py              # Pydantic request/response schemas
│   ├── repositories/
│   │   ├── storage_repository.py   # Local & Azure Blob storage backends
│   │   ├── embedding_repository.py # Thread-safe Joblib + normalized NumPy index
│   │   └── video_repository.py     # SQLite / PostgreSQL repository
│   ├── services/
│   │   ├── video_service.py        # FFmpeg audio extraction & duration probing
│   │   ├── transcription_service.py# Whisper large-v2 transcription & cleaning
│   │   ├── chunking_service.py     # Configurable 200-400 word chunking
│   │   ├── embedding_service.py    # Ollama BGE-M3 client
│   │   ├── retrieval_service.py    # Batched cosine similarity retrieval
│   │   ├── rag_service.py          # RAG orchestration & Llama 3.2 generation
│   │   └── pipeline_service.py     # Async background video pipeline & retries
│   ├── utils/
│   │   ├── file_utils.py           # Streaming file saves & SHA-256 hashing
│   │   └── similarity.py           # L2 normalization & cosine similarity
│   ├── templates/
│   │   └── index.html              # Responsive dark UI
│   └── static/
│       ├── css/style.css
│       └── js/app.js
├── data/                           # Persistent runtime data (uploads, transcripts, embeddings)
├── storage/                        # Local object storage root
├── scripts/
│   ├── migrate_embeddings.py       # Validate/copy root embeddings.joblib to data/embeddings/
│   └── health_check.py             # Docker/CLI liveness probe
├── tests/
│   ├── conftest.py
│   ├── unit/
│   └── integration/
├── deployment/
│   ├── nginx/nginx.conf            # Reverse proxy configuration
│   └── docker-compose.yml          # PyMentor + Ollama + Nginx stack
├── research/                       # Archived research scripts, plots, PDF, and raw datasets
│   ├── assets/                     # Evaluation charts & CSVs
│   ├── audios/
│   ├── jsons/
│   ├── video/
│   └── ...
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## 4. Technologies Used

- **Backend**: Python 3.11+, Flask 3.1, Gunicorn (`gthread`), Pydantic v2, SQLAlchemy 2.0
- **Media & Transcription**: FFmpeg, OpenAI Whisper (`large-v2`)
- **Embeddings & Vector Math**: Ollama (`bge-m3`, 1024 dimensions), NumPy, Pandas, Joblib
- **LLM Generation**: Ollama (`llama3.2`)
- **Database**: SQLite (local/single-VM default) or PostgreSQL (configurable via `DATABASE_URL`)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript (no frontend build step required)
- **Containers & Cloud**: Docker, Docker Compose, Nginx, Azure Container Registry, Azure VM (Ubuntu)

---

## 5. Prerequisites

- Python 3.11 or higher
- FFmpeg installed and available on `PATH`
- Ollama installed and running (`bge-m3` and `llama3.2` models pulled)
- Docker & Docker Compose v2 (for containerized deployment)

---

## 6. Local Installation

**Run in: Local Project Terminal (PowerShell or bash)**

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: If you only want to query existing `embeddings.joblib` without transcribing new videos locally, `openai-whisper` is only imported when transcription runs.)*

---

## 7. Environment Setup

**Run in: Local Project Terminal**

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at minimum:
- `SECRET_KEY`: a strong random string
- `EMBEDDINGS_FILE=./data/embeddings/embeddings.joblib` (pre-indexed embeddings are stored in `data/embeddings/`)
- `OLLAMA_BASE_URL=http://localhost:11434`

Never commit `.env` to version control.

---

## 8. FFmpeg Setup

- **Windows**: Download from https://www.gyan.dev/ffmpeg/builds/ or install via `winget install Gyan.FFmpeg`, then verify:
  ```powershell
  ffmpeg -version
  ```
- **Ubuntu/Debian**:
  ```bash
  sudo apt-get update && sudo apt-get install -y ffmpeg
  ffmpeg -version
  ```
- **Docker**: `ffmpeg` is pre-installed inside the `Dockerfile`.

---

## 9. Ollama Setup

Install Ollama from https://ollama.com/download, start the service, and pull the required models:

**Run in: Local Project Terminal**

```bash
ollama serve
ollama pull bge-m3
ollama pull llama3.2
```

Verify Ollama is responding:
```bash
curl http://localhost:11434/api/tags
```

---

## 10. Model Configuration

All models and thresholds are configurable via `.env`:

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `large-v2` | Whisper model size (`base`, `small`, `medium`, `large-v2`) |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_TASK` | `transcribe` | `transcribe` or `translate` |
| `CHUNK_MIN_WORDS` | `200` | Minimum target words per chunk |
| `CHUNK_MAX_WORDS` | `400` | Maximum words per chunk |
| `EMBEDDING_MODEL` | `bge-m3` | Ollama embedding model |
| `EMBEDDING_DIMENSION` | `1024` | Expected vector dimension |
| `LLM_MODEL` | `llama3.2` | Ollama generation model |
| `LLM_TEMPERATURE` | `0.2` | LLM sampling temperature |
| `LLM_MAX_TOKENS` | `1024` | Max generated tokens (`num_predict`) |
| `TOP_K_RETRIEVAL` | `5` | Number of retrieved chunks |
| `SIMILARITY_THRESHOLD` | `0.30` | Minimum cosine similarity to accept context |

---

## 11. Running the Application

### Local Development (MERN + Python AI Engine)
**Run in: Local Project Terminals (3 terminals)**

```powershell
# Terminal 1 — Python AI Engine (http://127.0.0.1:5000)
python -m app.main

# Terminal 2 — Node.js + Express API Gateway (http://127.0.0.1:4000)
cd backend
npm install
npm run dev

# Terminal 3 — React + Vite Frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser. Express automatically connects to MongoDB if `MONGODB_URI` is running and seamlessly falls back/syncs to SQLite (`data/pymentor.db`).

### Tests
- **Python AI Engine**: `python -m pytest -p no:opik -p no:langsmith`
- **Node Express API**: `cd backend && npm test`
- **React Production Build**: `cd frontend && npm run build`

### Production WSGI (Linux / Containers)
```bash
gunicorn --workers 1 --threads 4 --worker-class gthread --bind 0.0.0.0:5000 --timeout 300 app.main:app
```
> **Why `--workers 1 --threads 4`?** PyMentor keeps a normalized NumPy embedding index in memory and executes background video tasks via a bounded `ThreadPoolExecutor`. Using a single Gunicorn process with multiple threads prevents duplicating the embedding matrix and Whisper weights across worker processes and avoids SQLite write-lock contention.

---

## 12. Running Tests

### Unit & Mocked Integration Tests (no Whisper/Ollama download required)
**Run in: Local Project Terminal**

```powershell
python -m pytest
```

### Live Model Integration Test (requires running Ollama + `embeddings.joblib`)
**Run in: Local Project Terminal**

```powershell
$env:RUN_REAL_MODEL_TESTS="1"
python -m pytest tests/integration/test_real_models_optional.py
```

---

## 13. Docker Deployment

**Run in: Local Project Terminal**

```bash
# Build the image
docker build -t pymentor:latest .

# Run standalone container connecting to host Ollama
docker run -d \
  --name pymentor-app \
  -p 5000:5000 \
  --env-file .env \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -v "${PWD}/data:/app/data" \
  -v "${PWD}/storage:/app/storage" \
  pymentor:latest
```

---

## 14. Docker Compose Deployment

Ensure `embeddings.joblib` is placed in `./data/embeddings/embeddings.joblib` (via `python -m scripts.migrate_embeddings`).

**Run in: Local Project Terminal**

```bash
docker compose -f deployment/docker-compose.yml up -d --build
```

Pull Ollama models inside the `pymentor-ollama` container (first time only; persisted in the `ollama_models` volume):
```bash
docker exec -it pymentor-ollama ollama pull bge-m3
docker exec -it pymentor-ollama ollama pull llama3.2
```

Check health:
```bash
curl http://localhost/health
curl http://localhost/ready
```

> **Hardware Note for CPU vs. GPU Containers**: Running Whisper `large-v2` (~3 GB weights, 6–10 GB RAM during inference) and Llama 3.2 (~2 GB quantized) inside CPU-only containers is noticeably slower (tens of seconds per query/minute of audio). Enable the `deploy.resources.reservations.devices` NVIDIA GPU block in `deployment/docker-compose.yml` on GPU-equipped hosts.

---

## 15. Azure Container Registry (ACR) Deployment

Replace `<ACR_NAME>`, `<RESOURCE_GROUP>`, and `<LOCATION>` with your own Azure names.

### Step 1: Create Resource Group and ACR
**Run in: Azure Portal Cloud Shell (bash)**

```bash
az group create --name <RESOURCE_GROUP> --location <LOCATION>
az acr create --resource-group <RESOURCE_GROUP> --name <ACR_NAME> --sku Basic
```

### Step 2: Build, Tag, and Push Image from Local Machine
**Run in: Local Windows PowerShell**

```powershell
az login
az acr login --name <ACR_NAME>

docker build -t pymentor:v2.0.0 .
docker tag pymentor:v2.0.0 <ACR_NAME>.azurecr.io/pymentor:v2.0.0
docker tag pymentor:v2.0.0 <ACR_NAME>.azurecr.io/pymentor:latest

docker push <ACR_NAME>.azurecr.io/pymentor:v2.0.0
docker push <ACR_NAME>.azurecr.io/pymentor:latest
```

---

## 16. Azure Virtual Machine (Ubuntu) Deployment

### Step 1: Provision VM with System-Assigned Managed Identity
**Run in: Azure Portal Cloud Shell (bash)**

Recommended VM sizes:
- **Embeddings + RAG queries only (CPU)**: `Standard_D4s_v5` (4 vCPU, 16 GB RAM)
- **Full Whisper `large-v2` + Ollama GPU inference**: `Standard_NC4as_T4_v3` (4 vCPU, 28 GB RAM, NVIDIA T4 16 GB VRAM)

```bash
# Create Ubuntu 22.04 LTS VM with Managed Identity
az vm create \
  --resource-group <RESOURCE_GROUP> \
  --name pymentor-vm \
  --image Ubuntu2204 \
  --size Standard_D4s_v5 \
  --admin-username azureuser \
  --generate-ssh-keys \
  --assign-identity \
  --public-ip-sku Standard

# Open HTTP (80) and HTTPS (443) ports (keep SSH restricted to your IP in Azure NSG!)
az vm open-port --resource-group <RESOURCE_GROUP> --name pymentor-vm --port 80 --priority 1001
az vm open-port --resource-group <RESOURCE_GROUP> --name pymentor-vm --port 443 --priority 1002
```

### Step 2: Grant `AcrPull` Role to VM Managed Identity
**Run in: Azure Portal Cloud Shell (bash)**

```bash
VM_PRINCIPAL_ID=$(az vm show --resource-group <RESOURCE_GROUP> --name pymentor-vm --query identity.principalId -o tsv)
ACR_ID=$(az acr show --resource-group <RESOURCE_GROUP> --name <ACR_NAME> --query id -o tsv)

az role assignment create \
  --assignee "$VM_PRINCIPAL_ID" \
  --role AcrPull \
  --scope "$ACR_ID"
```

### Step 3: SSH into the Ubuntu VM
**Run in: Local Windows PowerShell**

```powershell
ssh azureuser@<VM_PUBLIC_IP>
```

### Step 4: Install Docker Engine, Docker Compose, and Azure CLI on VM
**Run in: Remote Ubuntu VM**

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git

sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker

# Install Azure CLI (for Managed Identity ACR pull)
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
```

### Step 5: Authenticate via Managed Identity & Pull Image
**Run in: Remote Ubuntu VM**

```bash
az login --identity
az acr login --name <ACR_NAME>
docker pull <ACR_NAME>.azurecr.io/pymentor:v2.0.0
```

### Step 6: Configure Repository, Environment, and Start Stack
**Run in: Remote Ubuntu VM**

```bash
git clone <YOUR_GITHUB_REPO_URL> ~/pymentor
cd ~/pymentor

cp .env.example .env
# Edit .env with production SECRET_KEY, APP_ENV=production, LOG_FORMAT=json
chmod 600 .env

# Point compose image to ACR image or set IMAGE in docker-compose override
sed -i "s|image: pymentor:latest|image: <ACR_NAME>.azurecr.io/pymentor:v2.0.0|g" deployment/docker-compose.yml

# Ensure persistent directories exist
mkdir -p data/uploads data/transcripts data/processed data/embeddings storage

# Start services
docker compose -f deployment/docker-compose.yml up -d --no-build

# Pull Ollama models
docker exec -it pymentor-ollama ollama pull bge-m3
docker exec -it pymentor-ollama ollama pull llama3.2
```

### Step 7: Domain & HTTPS Setup (Let's Encrypt)
**Run in: Remote Ubuntu VM**

1. Point your DNS `A` record (`tutor.yourdomain.com`) to `<VM_PUBLIC_IP>`.
2. Install Certbot or run Certbot standalone after temporarily stopping Nginx:
```bash
sudo apt-get install -y certbot
docker compose -f deployment/docker-compose.yml stop nginx
sudo certbot certonly --standalone -d tutor.yourdomain.com
```
3. Update `deployment/nginx/nginx.conf` with your `server_name tutor.yourdomain.com` and TLS certificate paths (`/etc/letsencrypt/live/tutor.yourdomain.com/fullchain.pem` and `privkey.pem`), mount `/etc/letsencrypt:/etc/letsencrypt:ro` in `deployment/docker-compose.yml`, uncomment port `443:443`, and start Nginx:
```bash
docker compose -f deployment/docker-compose.yml up -d nginx
```

### Step 8: Azure Monitor, Key Vault, and Backups
- **Azure Monitor**: Set `LOG_FORMAT=json` in `.env` and attach the Azure Monitor Agent (AMA) to the VM to collect Docker stdout logs and host CPU/RAM/disk metrics.
- **Secrets Management**: Store secrets in Azure Key Vault (`AZURE_KEY_VAULT_URL`) and grant the VM's Managed Identity `Key Vault Secrets User` access rather than committing secrets to Git.
- **Backups**: Back up `data/pymentor.db` (or Azure Database for PostgreSQL automated backups), `data/embeddings/embeddings.joblib`, and `storage/` daily to Azure Blob Storage or Azure Backup snapshots.

---

## 17. Performance & Scalability Notes

- **Whisper `large-v2` Memory**: Loads ~3 GB model weights; peak RAM during CPU transcription is typically 6–10 GB (lower on GPU VRAM).
- **BGE-M3 Inference**: Uses batched requests (`EMBEDDING_BATCH_SIZE=32`) to `/api/embed`.
- **Cosine Similarity Complexity**: $O(N \times D)$ vectorized dot product on a pre-normalized float32 matrix cached in RAM (`16,154 x 1024` occupies ~66 MB in memory and computes in a few milliseconds).
- **Concurrency & Timeouts**: Video processing runs asynchronously in a bounded worker pool so HTTP uploads return `202 Accepted` immediately; Nginx `proxy_read_timeout` is set to `300s` for large uploads and LLM responses.

---

## 18. Troubleshooting

- **`ffmpeg_unavailable` (503)**: Install FFmpeg and verify `ffmpeg -version` works on `PATH`, or set `FFMPEG_BINARY` in `.env`.
- **`external_service_unavailable` (503)**: Ensure Ollama is running (`ollama serve`), `OLLAMA_BASE_URL` matches (`http://ollama:11434` inside Docker Compose, `http://localhost:11434` locally), and `bge-m3` / `llama3.2` are pulled.
- **`embedding_dimension_mismatch` (422)**: Verify `EMBEDDING_DIMENSION` matches the model (`1024` for `bge-m3`; legacy `embeddings2.joblib` uses 3072-dim).
- **Empty retrieval answers**: Check `/ready` to verify `embeddings_indexed > 0`, or lower `SIMILARITY_THRESHOLD` (e.g., from `0.30` to `0.20`).

---

## 19. Security Considerations

- Never commit `.env` or API keys to Git.
- Set `INTERNAL_API_TOKEN` in production so `/api/v1/*` on the Python AI Engine (`:5000`) only accepts requests authenticated by the Express API Gateway.
- Uploaded files are validated by extension, MIME prefix, and byte size (`MAX_UPLOAD_SIZE`) and saved via streaming with sanitized filenames and path-traversal checks.
- Internal exception tracebacks are logged server-side and never returned in HTTP error responses.
- Ollama, MongoDB, and Python AI Engine ports remain internal to the `pymentor-net` Docker bridge network.

See [deployment/README.md](deployment/README.md) for Docker Compose operations, AI resource planning (Option A vs. Option B), and rollback procedures, and [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) for the GitHub Actions CI/CD workflow.
