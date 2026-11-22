#!/bin/sh
# Copy one already-downloaded model from another Ollama volume into this one,
# instead of downloading it again. Run inside a throwaway container that mounts
# both volumes at /src and /dst (see README).
#   usage: copy-model.sh <manifest path under manifests/>
#   e.g.   copy-model.sh registry.ollama.ai/library/qwen3/4b
set -e
m="$1"
mkdir -p "/dst/models/manifests/$(dirname "$m")" /dst/models/blobs
cp "/src/models/manifests/$m" "/dst/models/manifests/$m"
# every layer the manifest references is a blob file named sha256-<hex>
for d in $(grep -o 'sha256:[0-9a-f]\{64\}' "/src/models/manifests/$m" | sort -u); do
  f="sha256-${d#sha256:}"
  [ -f "/dst/models/blobs/$f" ] || cp "/src/models/blobs/$f" "/dst/models/blobs/$f"
  echo "copied $f"
done
