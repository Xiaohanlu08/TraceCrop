"""Fetch pinned public benchmark sources via an explicitly recorded mirror."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

root=Path(__file__).resolve().parents[1]/"data/multibench_v1"
root.mkdir(exist_ok=True)
cache=root/"cache"
cache.mkdir(exist_ok=True)
endpoint="https://hf-mirror.com"
transport_alias={"lmms-lab-encoder/DocVQA":"lmms-lab/DocVQA","lmms-lab-encoder/ChartQA":"lmms-lab/ChartQA"}
sources={
    "docvqa":("lmms-lab-encoder/DocVQA","539088ef8a8ada01ac8e2e6d4e372586748a265e",[f"DocVQA/validation-{i:05d}-of-00006.parquet" for i in range(6)]),
    "chartqa":("lmms-lab-encoder/ChartQA","9e63b7df1592a1c2158e735cc1725454aef0d6d9",["data/test-00000-of-00001.parquet"]),
    "vstar":("craigwu/vstar_bench","d9ae62c903da0c98336e85c5ee89cd863b04b4da",["test_questions.jsonl"]),
    "hrbench4k":("DreamMr/HR-Bench","83b9013d6293b85dc507e87199ca52517536939c",["hr_bench_4k.parquet"])}

def download(url,path,expected=None,git_sha=None):
    assert expected or git_sha,"Source metadata must advertise a checksum"
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+".partial")
    for attempt in range(4):
        try:
            response=requests.get(url,timeout=(12,90),stream=True)
            response.raise_for_status()
            h=hashlib.sha256()
            with part.open("wb") as stream:
                for chunk in response.iter_content(4*1024*1024):
                    stream.write(chunk)
                    h.update(chunk)
            digest=h.hexdigest()
            if expected:
                assert digest==expected,(path.name,digest,expected)
            elif git_sha:
                actual=hashlib.sha1(b"blob "+str(part.stat().st_size).encode()+b"\0"+part.read_bytes()).hexdigest()
                assert actual==git_sha,(path.name,actual,git_sha)
            part.replace(path)
            return {"sha256":digest,"bytes":path.stat().st_size,"lfs_sha256_verified":bool(expected),"git_blob_verified":bool(git_sha and not expected)}
        except Exception:
            if attempt==3:
                raise
            time.sleep(2)

def dataset(name):
    repo,revision,files=sources[name]
    transport=transport_alias.get(repo,repo)
    session=requests.Session()
    session.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
    metadata_url=f"{endpoint}/api/datasets/{transport}/revision/{revision}?blobs=true"
    response=session.get(metadata_url,timeout=45)
    if not response.ok:
        # Some mirrors do not serve revision metadata. HEAD is acceptable
        # only when its identity still equals the frozen revision below.
        metadata_url=f"{endpoint}/api/datasets/{transport}?blobs=true"
        response=session.get(metadata_url,timeout=45)
    response.raise_for_status()
    info_response=response.json()
    assert info_response["sha"]==revision
    by_path={p["rfilename"]:p for p in info_response["siblings"]}
    folder=cache/name
    folder.mkdir(exist_ok=True)
    provenance={"original_repository":"https://huggingface.co/datasets/"+repo,"revision":revision,"transport_endpoint":endpoint,
        "transport_repository":transport,"metadata_url":metadata_url,"source_files":[],
        "revision_review":"Pinned during original protocol review; full metadata identity enforced on each retrieval"}
    for file in files:
        info=by_path[file]
        expected=info.get("lfs",{}).get("sha256") or info.get("lfs",{}).get("oid")
        git_sha=info.get("blobId") or info.get("oid")
        result=download(f"{endpoint}/datasets/{transport}/resolve/{revision}/{file}?download=true",folder/Path(file).name,expected,git_sha)
        provenance["source_files"].append({"repository_path":file,"git_blob_sha":git_sha,"advertised_lfs_sha256":expected,**result})
        print(json.dumps({"dataset":name,"downloaded":file,"bytes":result["bytes"]}),flush=True)
    if name=="vstar":
        rows=[json.loads(line) for line in (folder/"test_questions.jsonl").read_text().splitlines()]
        assert len(rows)==191
        paths=sorted({r["image"] for r in rows})
        def image(file):
            assert file.startswith(("direct_attributes/","relative_position/")) and ".." not in Path(file).parts
            info=by_path[file]
            expected=info.get("lfs",{}).get("sha256") or info.get("lfs",{}).get("oid")
            git_sha=info.get("blobId") or info.get("oid")
            return {"repository_path":file,**download(f"{endpoint}/datasets/{transport}/resolve/{revision}/{file}?download=true",folder/file,expected,git_sha)}
        with ThreadPoolExecutor(max_workers=5) as pool:
            provenance["images"]=list(pool.map(image,paths))
    (folder/"provenance.json").write_text(json.dumps(provenance,indent=2))
    print(json.dumps({"dataset":name,"stage":"download_completed"}),flush=True)

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(dataset,sources))
print(json.dumps({"stage":"all_source_downloads_completed"}),flush=True)
