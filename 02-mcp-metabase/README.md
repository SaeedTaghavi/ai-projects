# 02 · MCP on one machine: local models + Metabase

Can open-weight models running on your own GPU do what Claude does in the
[Hamravesh Metabase MCP guide](https://docs.hamravesh.com/guides/metabase-mcp-reverse-proxy)?
That means discovering tables and running queries through Metabase's built-in
[MCP server](https://www.metabase.com/docs/latest/ai/mcp), over OAuth, behind the guide's
nginx reverse proxy.

Blog post: [MCP on one machine: local models, Metabase and an nginx proxy](https://saeedtaghavi.github.io/writing/local-llms-metabase-mcp/)

```mermaid
flowchart LR
    browser["Browser"] --> owui["Open WebUI :3001"]
    owui -->|"OpenAI-compatible API"| ollama["Ollama :11434 (GPU)"]
    owui -->|"MCP + OAuth"| nginx["nginx :8080"]
    nginx --> mb["Metabase (MCP on)"]
    mb --> pg[("Postgres")]
    sensors["2 sensor simulators"] --> pg
```

## Versions (pinned 2026-11-22)

| Component | Image |
|---|---|
| Metabase | `metabase/metabase:v0.65.6.3` |
| nginx | `nginx:1.29` (as in the guide) |
| Ollama | `ollama/ollama:0.40.17` |
| Open WebUI | `ghcr.io/open-webui/open-webui:v0.13.4` |
| Postgres | `postgres:16` |

## Files

| Path | Purpose |
|---|---|
| `compose.yml` | Postgres, 2 simulators, Metabase, nginx, Ollama, Open WebUI |
| `nginx/default.conf` | The guide's nginx config adapted for a local upstream; changes are commented |
| `sensor/` | Simulator that writes one row per machine per second into `sensor_readings` |
| `sql/` | Reference KPI queries (OEE, downtime, …) used to check the models' answers |
| `scripts/pull-models.ps1` | Pulls the four test models from Hugging Face |
| `eval/questions.md`, `eval/results.md` | The test questions, and every run with notes |
| `extras/local_model_mcp.py` | A small stdio MCP server that exposes a local model as a tool (not yet tested) |
| `.env.example` | Template for `.env` (`POSTGRES_PASSWORD`, `WEBUI_SECRET_KEY`) |

## Runbook

### 1. Base stack

```bash
cp .env.example .env     # set the passwords
docker compose up -d --build postgres machine-cnc01 machine-press01 metabase nginx
```

1. Open <http://host.docker.internal:8080> and complete Metabase's setup wizard.
2. Add the database. Paste this connection string, using the password from your `.env`:
   `jdbc:postgresql://postgres:5432/plant?user=sensors&password=<POSTGRES_PASSWORD>`
3. Go to **Admin → AI → MCP** and switch the MCP server on. Add `http://localhost:3001` under
   *Allowed origins for custom MCP clients*.

### 2. Proxy checks (the same two as the guide)

```bash
curl -i http://host.docker.internal:8080/healthz
curl -i -H "Accept: application/json, text/event-stream" http://host.docker.internal:8080/api/metabase-mcp
```

The first returns `ok`. The second returns JSON-RPC error `-32603` "Authentication required"
with a `WWW-Authenticate` header that points at `host.docker.internal:8080`.

### 3. Local models

```bash
docker compose up -d ollama open-webui
docker compose exec ollama nvidia-smi
pwsh ./scripts/pull-models.ps1      # or run the ollama pull / cp commands in it by hand
```

### 4. Open WebUI ↔ Metabase MCP

1. Open <http://localhost:3001> and create the local admin account.
2. **Admin Panel → Settings → Integrations → External Tool Servers → +**
   - Type: **MCP Streamable HTTP** (click the type label to switch from OpenAPI)
   - URL: `http://host.docker.internal:8080/api/metabase-mcp`
   - Auth: **OAuth 2.1**, then **Register Client**
   - Function Name Filter List: `browse_data,search,execute_query,execute_sql`
3. In a chat: pick a model, set **Function Calling = Native** under Controls → Advanced
   Params, and turn on **metabase** under **+ → Tools**. Approve Metabase's consent page.

The filter list matters: without it the prompt for a one-line question was 30,492 tokens,
and with it 9,661.

### 5. Cloud baseline (not yet run)

```bash
claude mcp add --transport http metabase http://host.docker.internal:8080/api/metabase-mcp
```

## Why `host.docker.internal`

Metabase's MCP authenticates with OAuth, and OAuth discovery sends every client to
`MB_SITE_URL`. The browser and host tools run on the host, and Open WebUI runs in a
container. `localhost` and `metabase:3000` each work for only one of them. Docker Desktop
adds `host.docker.internal` to the hosts file, and containers resolve it to the host
gateway, so one name works for every client. On Linux without Docker Desktop, add the
name to `/etc/hosts` yourself.
