# AI Document Parser

Invoice parsing pipeline combining **FastAPI** (Gemini extraction + deduplication/storage) and **n8n** (webhook orchestration + error alerts).

## Environments & Ports

| Environment | API (`invoice-api*`) | n8n (`invoice-n8n*`) | Data Mounts |
| :--- | :--- | :--- | :--- |
| **Local** | `http://localhost:8000` | `http://localhost:5678` | `./incoming`, `./archive`, `./failed`, `./output` |
| **Staging** | `http://localhost:8001` | `http://localhost:5679` | `./staging-data/*` + `n8n_staging_data` volume |

### Start Local
```powershell
docker compose up -d --build