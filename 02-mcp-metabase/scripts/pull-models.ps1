# Pull the local models into Ollama, from Hugging Face.
#
# Why Hugging Face: Ollama's own registry serves model files from Cloudflare R2
# (*.r2.cloudflarestorage.com), which is unreachable on some networks. In that
# case `ollama pull qwen3:4b` hangs at "pulling manifest" or at 0 bytes forever.
# Ollama can pull GGUF files straight from Hugging Face with hf.co/<repo>:<quant>,
# and we then copy each one to a short name.
#
# Small set: ~4B models plus one 8B reference. Below ~3-4B, tool calling against
# Metabase's ~20 tool schemas gets unreliable, so these are the practical floor.
# Bigger options for later: Qwen/Qwen3-14B-GGUF, unsloth/gpt-oss-20b-GGUF.

$models = [ordered]@{
    'qwen3:4b'           = 'hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M'
    'llama3.2:3b'        = 'hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M'
    'nemotron-3-nano:4b' = 'hf.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M'
    'qwen3:8b'           = 'hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M'
}

$api = 'http://localhost:11434/api'
foreach ($short in $models.Keys) {
    $src = $models[$short]
    Write-Host "==> $short  <=  $src"
    # Invoke-RestMethod, not curl.exe: Windows PowerShell 5.1 strips the double
    # quotes from JSON passed as a native-command argument.
    try {
        $r = Invoke-RestMethod -Method Post -Uri "$api/pull" -TimeoutSec 7200 `
            -ContentType 'application/json' -Body (@{ model = $src; stream = $false } | ConvertTo-Json -Compress)
        Write-Host "    $($r.status)"
        Invoke-RestMethod -Method Post -Uri "$api/copy" -ContentType 'application/json' `
            -Body (@{ source = $src; destination = $short } | ConvertTo-Json -Compress) | Out-Null
        Write-Host "    copied to $short"
    } catch {
        Write-Warning "pull failed: $src : $_"
    }
}

(Invoke-RestMethod "$api/tags").models | Select-Object name, size
