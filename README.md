# ai-projects

Hands-on projects for running and building with open-weight language models on your own
hardware. Each folder is self-contained, with its own README, and each one comes with a
blog post that explains it step by step. 01 and 02 are Docker Compose stacks; 03 and 04 are
plain Python.

| # | Project | What it shows | Blog post |
|---|---|---|---|
| 01 | [local-llm-stack](01-local-llm-stack/) | Ollama + Open WebUI + nginx: a private chat assistant on one GPU, reachable from your LAN. VRAM vs context window, speed, built-in tools, and open models for coding. | [Running a language model locally](https://saeedtaghavi.xyz/blog/local-llm-stack/) |
| 02 | [mcp-metabase](02-mcp-metabase/) | Metabase's MCP server behind an nginx reverse proxy, queried through OAuth by local models. Tool-list size, tool-call debugging, and a small model comparison. | [MCP on one machine](https://saeedtaghavi.xyz/blog/local-llms-metabase-mcp/) |
| 03 | [ticket-routing-qlora](03-ticket-routing-qlora/) | Fine-tuning Qwen2.5-3B with QLoRA to route support tickets as JSON, against the untrained model and a TF-IDF baseline. A leak in the data, a learning curve, and significance tests. | [Fine-tuning a small language model](https://saeedtaghavi.xyz/blog/llm-fine-tuning-ticket-routing/) |
| 04 | [running-a-benchmark](04-running-a-benchmark/) | HumanEval by hand on a local model: reading the data, building the prompt, calling Ollama's API, extracting the code, and scoring it with hidden tests and Pyright inside a container without network. | [Running a code benchmark by hand](https://saeedtaghavi.xyz/blog/running-a-code-benchmark/) |

Read 01 and 02 in order: 02 builds on the ideas in 01. 03 stands on its own. 04 uses the
Ollama service from 01.

## Requirements

- Docker with Compose v2 (Docker Desktop on Windows/macOS, or Docker Engine on Linux)
- An NVIDIA GPU and driver; on Linux also the NVIDIA Container Toolkit.
  Without a GPU the stacks still run, on the CPU and much slower.
- For 03: Python (tested with 3.13) and an NVIDIA GPU with 8 GB or more; fine-tuning
  needs the GPU.
- For 04: Python 3.10 or newer, Docker, and the Ollama service from 01.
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
