"""Verify cached weights against official HF LFS hashes before reuse."""
import hashlib
import json
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
source=Path(sys.argv[1])
expected={
 "model-00001-of-00002.safetensors":"41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
 "model-00002-of-00002.safetensors":"365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4"}
blobs={"config.json":"0ae1866f05ab0153ad293bdc92bb1b842c4d95b1",
 "generation_config.json":"1dfafa23e24b68b694722c6211e7da36730e9917",
 "preprocessor_config.json":"7f3b746825e5eef53ed8ed57a91df9e86ee62c0a",
 "tokenizer_config.json":"91684ea3dc135a7d815e2c932054ce88c1aab41f",
 "tokenizer.json":"443909a61d429dff23010e5bddd28ff530edda00",
 "vocab.json":"4783fe10ac3adce15ac8f358ef5462739852c569",
 "merges.txt":"20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
 "chat_template.json":"732bd68bc5427d1fb6c06a59b3bf2456b2155d24",
 "model.safetensors.index.json":"7a3ec4f48662e38593f8cab48fe12a4f28003aba"}
results={}
for name,digest in expected.items():
    h=hashlib.sha256()
    with (source/name).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    assert h.hexdigest()==digest,name
    results[name]=digest
for name,digest in blobs.items():
    data=(source/name).read_bytes()
    actual=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    assert actual==digest,(name,actual,digest)
    results[name]=actual
manifest={"model":"Qwen/Qwen2.5-VL-3B-Instruct",
 "revision":"66285546d2b821cf421d4f5eb2576359d3770cd3",
 "source":"existing ModelScope cache verified against official Hugging Face blobs",
 "reference":"https://huggingface.co/api/models/Qwen/Qwen2.5-VL-3B-Instruct?blobs=true",
 "status":"verified_cached","hashes":results}
(root/"verified_model.json").write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
