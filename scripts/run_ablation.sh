#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 CONFIG.yaml" >&2
  exit 2
fi

config_path=$1
for method_name in baseline topk vsraq; do
  temporary_config=$(mktemp "/tmp/vsraq-${method_name}.XXXXXX.yaml")
  python - "$config_path" "$temporary_config" "$method_name" <<'PY'
import sys, yaml
source, target, method = sys.argv[1:]
with open(source, encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
config["method"] = method
config["output_dir"] = f"{config.get('output_dir', 'outputs/run')}-{method}"
with open(target, "w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
PY
  vsraq-quantize run "$temporary_config"
  rm -f "$temporary_config"
done

