# 01 · Local LLM stack: Ollama + Open WebUI + nginx

A private chat assistant on one machine. Ollama runs the model on the GPU, Open WebUI is
the chat interface, and nginx is the only service with an open port.

Blog post: [Running a language model locally: Ollama, Open WebUI and nginx](https://saeedtaghavi.github.io/writing/local-llm-stack/)

```mermaid
flowchart LR
    client["Browser / phone on the LAN"] --> nginx["nginx :80"]
    nginx --> owui["Open WebUI :8080"]
    owui --> ollama["Ollama :11434 (GPU)"]
```

## Files

| File | Purpose |
|---|---|
| `compose.yml` | The three services. Only nginx publishes a port. |
| `nginx/default.conf` | Reverse proxy with WebSocket upgrade and no buffering, so tokens stream. |
| `Modelfile` | A `qwen3:4b` variant with an 8K context: 3.9 GB of VRAM instead of 9 GB. |
| `scripts/bench.py` | Asks one question through Ollama's API and prints tokens/s. |
| `scripts/copy-model.sh` | Copies a downloaded model from another Ollama volume instead of downloading it again. |
| `.env.example` | Template for `.env` (`WEBUI_SECRET_KEY`). |

## Run it

```bash
cp .env.example .env            # set WEBUI_SECRET_KEY
docker compose up -d
```

Pull a model:

```bash
docker compose exec ollama ollama pull qwen3:4b
# if that hangs on "pulling manifest", pull the GGUF from Hugging Face instead:
docker compose exec ollama ollama pull hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
docker compose exec ollama ollama cp hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M qwen3:4b
```

Create the smaller-context variant:

```bash
docker compose exec -T ollama sh -c "cat > /tmp/Modelfile && ollama create qwen3-4b-8k -f /tmp/Modelfile" < Modelfile
```

Open <http://localhost>, or `http://<this machine's LAN IP>` from another device on the
same network. The first account you create becomes the admin.

## Checks

```bash
curl http://localhost/healthz     # ok              (nginx)
curl http://localhost/health      # {"status":true} (Open WebUI through nginx)
docker compose port ollama 11434  # :0              (Ollama not published)
docker compose exec ollama ollama ps
docker compose exec -T open-webui python - < scripts/bench.py
```

## Copying a model from another Ollama volume

```bash
docker run --rm \
  -v <source-project>_ollama:/src:ro \
  -v local-llm-stack_ollama:/dst \
  -v "$PWD/scripts:/scripts:ro" \
  alpine:3.20 sh /scripts/copy-model.sh hf.co/Qwen/Qwen3-4B-GGUF/Q4_K_M
```

The argument is the model's manifest path under `models/manifests/` in the source volume.
