"""Retrieve immutable reference sources, verify Git blobs, retain license."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.benchmarks import PINS

pins={**PINS,"LICENSE":"5b1927d25c54a0d5419cdfd8ca1fff1aaab61a97"}
destination=root/"external/benchmark_metrics"
destination.mkdir(parents=True,exist_ok=True)
for filename,sha in pins.items():
    path=destination/filename
    if path.exists():
        content=path.read_bytes()
    else:
        request=urllib.request.Request(
            "https://api.github.com/repos/EvolvingLMMs-Lab/lmms-eval/git/blobs/"+sha,
            headers={"Accept":"application/vnd.github+json","User-Agent":"TraceCrop-reproduction"})
        with urllib.request.urlopen(request,timeout=60) as response:
            record=json.load(response)
        assert record["sha"]==sha and record["encoding"]=="base64"
        content=base64.b64decode(record["content"])
    actual=hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()
    if actual!=sha:
        raise ValueError("Reference hash mismatch: "+filename)
    path.write_bytes(content)
    print(filename,sha)
