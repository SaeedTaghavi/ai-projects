"""Ask the model one question through Ollama's API and print the timing stats.
Run inside the open-webui container, which can reach http://ollama:11434:
    docker compose exec -T open-webui python - < scripts/bench.py
"""
import json, urllib.request

req = {
    "model": "qwen3:4b",
    "prompt": "Write a Python function that returns the n-th Fibonacci number iteratively. Code only.",
    "think": False,
    "stream": False,
}
r = urllib.request.urlopen(urllib.request.Request(
    "http://ollama:11434/api/generate", json.dumps(req).encode(),
    {"Content-Type": "application/json"}), timeout=600)
d = json.load(r)
s = 1e9
print(d["response"].strip())
print("---")
print(f"load        {d['load_duration']/s:6.2f} s")
print(f"prompt      {d['prompt_eval_count']:5d} tokens in {d['prompt_eval_duration']/s:5.2f} s")
print(f"generation  {d['eval_count']:5d} tokens in {d['eval_duration']/s:5.2f} s"
      f"  = {d['eval_count']/(d['eval_duration']/s):.1f} tokens/s")
print(f"total       {d['total_duration']/s:6.2f} s")
