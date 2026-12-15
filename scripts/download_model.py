"""Download an immutable model snapshot; record transport and revision."""
import json
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(__file__).resolve().parents[1]
endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
model = "Qwen/Qwen2.5-VL-3B-Instruct"
revision = os.environ.get("TRACECROP_MODEL_REVISION")
if not revision and (root/"upstream.lock.json").exists():
    revision = json.loads((root/"upstream.lock.json").read_text())["model_revision"]
if not revision:
    revision = HfApi(endpoint=endpoint).model_info(model).sha
target = root / "models" / "Qwen2.5-VL-3B-Instruct"
target.parent.mkdir(exist_ok=True)
manifest = {"model": model, "revision": revision, "endpoint": endpoint, "status": "downloading"}
manifest_path = root / "model_download.json"
manifest_path.write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest), flush=True)
snapshot_download(model, revision=revision, local_dir=str(target),
                  endpoint=endpoint, max_workers=2,
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE"])
manifest["status"] = "downloaded"
manifest_path.write_text(json.dumps(manifest, indent=2))
print("Download complete", flush=True)
