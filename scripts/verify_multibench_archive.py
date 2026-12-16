"""Verify archived raw artifacts against exported per-file SHA256 inventories."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile

parser=argparse.ArgumentParser()
parser.add_argument("archive")
parser.add_argument("reports")
parser.add_argument("--prefix",default="multibench_v1_")
args=parser.parse_args()
reports=Path(args.reports)
expected={}
for folder in reports.iterdir():
    inventory=folder/"artifact_index.json"
    if not inventory.exists():
        continue
    name=args.prefix+folder.name+("_sharded" if folder.name=="hrbench4k" else "")
    for entry in json.loads(inventory.read_text()):
        expected[name+"/"+entry["path"]]=entry
seen=set()
with tarfile.open(args.archive,"r:gz") as archive:
    for member in archive:
        path=PurePosixPath(member.name)
        assert not path.is_absolute() and ".." not in path.parts
        assert member.isdir() or member.isfile(),member.name
        if not member.isfile():
            continue
        assert member.name in expected,("Unindexed archive file",member.name)
        assert member.name not in seen
        seen.add(member.name)
        target=expected[member.name]
        assert member.size==target["bytes"],member.name
        digest=hashlib.sha256()
        with archive.extractfile(member) as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):
                digest.update(chunk)
        assert digest.hexdigest()==target["sha256"],member.name
included_roots={PurePosixPath(p).parts[0] for p in seen}
required={p for p in expected if PurePosixPath(p).parts[0] in included_roots}
assert required==seen,("Missing archive entries",len(required-seen))
assert seen,"Empty archive"
archive_digest=hashlib.sha256()
with open(args.archive,"rb") as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b""):
        archive_digest.update(chunk)
print(json.dumps({"status":"passed","files":len(seen),"roots":sorted(included_roots),
    "archive_sha256":archive_digest.hexdigest()},indent=2))
