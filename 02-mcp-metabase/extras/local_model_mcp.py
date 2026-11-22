"""A small stdio MCP server that exposes a local Ollama model as a tool.

This is the reverse of the main lab. There, local models call Metabase's MCP tools.
Here, a cloud client (for example Claude Code) calls a local model as one tool.

    pip install mcp httpx
    claude mcp add local-llm -- python extras/local_model_mcp.py

Never print to stdout. In a stdio MCP server, stdout carries the JSON-RPC messages.
"""

import os
import sys

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("local-open-model-server")

BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("LOCAL_LLM_MODEL", "qwen3:8b")
TIMEOUT_SECONDS = float(os.getenv("LOCAL_LLM_TIMEOUT", "120"))


@mcp.tool()
async def local_llm_complete(
    prompt: str,
    system_prompt: str = "You are a concise and technical assistant.",
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> str:
    """Send a prompt to a local OpenAI-compatible model endpoint (Ollama, vLLM, llama.cpp)."""
    url = f"{BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        print(f"HTTP error from local LLM: {exc.response.status_code}", file=sys.stderr)
        return f"Local LLM request failed with status {exc.response.status_code}."
    except httpx.RequestError as exc:
        print(f"Connection error to local LLM: {exc}", file=sys.stderr)
        return "Could not reach the local LLM endpoint. Is Ollama running?"

    choices = data.get("choices") or []
    if not choices:
        return "No completion returned by the local model."
    return choices[0].get("message", {}).get("content", "")


if __name__ == "__main__":
    mcp.run(transport="stdio")
