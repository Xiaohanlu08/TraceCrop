"""Package completed metadata and raw traces; labels stay in a private bundle."""
import hashlib,json,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'.local/native_evidence_exports';out.mkdir(parents=True,exist_ok=True)
groups={
 'metadata':['reports/visual_evidence_v7','reports/evidence_critic_v8','reports/native_evidence_confirmation'],
 'raw_v7':['outputs/evidence_v7_dev81','outputs/evidence_v7_dev501'],
 'raw_v8':['outputs/evidence_v8_dev81','outputs/evidence_v8_dev501'],
 'raw_confirm':['outputs/native_confirm_bank','outputs/native_confirm_replay'],
 'private_labels':['data/research_split/dev/ground_truth.jsonl','data/fresh_validation500/ground_truth.jsonl','data/native_evidence_confirmation1000/ground_truth.jsonl'],
}
for name,paths in groups.items():
    archive=out/(name+'.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=1) as stream:
        for path in paths:
            stream.add(root/path,arcname=path if name in ['metadata','private_labels'] else Path(path).name)
    digest=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(archive.read_bytes()).hexdigest()
    (out/(name+'.sha256')).write_text(digest)
    print(json.dumps({'archive':name,'bytes':archive.stat().st_size,'sha256':digest}),flush=True)
