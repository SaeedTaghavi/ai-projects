# ai-projects

Hands-on projects for running and building with open-weight language models on your own
hardware. Each folder is a self-contained Docker Compose stack with its own README, and
each one comes with a blog post that explains it step by step.

| # | Project | What it shows | Blog post |
|---|---|---|---|
| 01 | [local-llm-stack](01-local-llm-stack/) | Ollama + Open WebUI + nginx: a private chat assistant on one GPU, reachable from your LAN. VRAM vs context window, speed, built-in tools, and open models for coding. | [Running a language model locally](https://saeedtaghavi.github.io/writing/local-llm-stack/) |
| 02 | [mcp-metabase](02-mcp-metabase/) | Metabase's MCP server behind an nginx reverse proxy, queried through OAuth by local models. Tool-list size, tool-call debugging, and a small model comparison. | [MCP on one machine](https://saeedtaghavi.github.io/writing/local-llms-metabase-mcp/) |

Read them in order: 02 builds on the ideas in 01.

## Requirements

- Docker with Compose v2 (Docker Desktop on Windows/macOS, or Docker Engine on Linux)
- An NVIDIA GPU and driver; on Linux also the NVIDIA Container Toolkit.
  Without a GPU the stacks still run, on the CPU and much slower.
- Tested on Windows 11 with Docker Desktop (WSL 2), an RTX 4070 (12 GB) and 128 GB RAM.

## Getting started

```bash
git clone https://github.com/SaeedTaghavi/ai-projects.git
cd ai-projects/01-local-llm-stack
cp .env.example .env        # then edit the values
docker compose up -d
```

Model files and databases live in Docker volumes, not in this repository.
Each project's README explains how to download the models, including a fallback via
Hugging Face for networks where Ollama's registry is unreachable.

## Security

These are lab setups for a single machine or a trusted home network: plain HTTP, and
admin accounts you create yourself. Secrets go in each project's `.env`, which is not
committed. Don't expose Ollama's port, and put TLS in front of nginx before making
anything reachable beyond your LAN.
