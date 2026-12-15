"""Check downloaded raw archives and report inventories against server hashes."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
archives={"stage3_raw.tgz":"bc5a1cf82022f8e3cd8e0468b6d0b5d13deb07e12103a14004d4babb22d45bc1",
    "final_v4_raw.tgz":"f94d229c5b200052d050e93886f983b10104fbe44eb2ae4ba344c6307c5e83b4",
    "native_direct_raw.tgz":"b4a0f9bf2af1fed99638282198c7b4a65213276c56237b428e74ec4a3d0f6081"}
for name,expected in archives.items():
    digest=hashlib.sha256()
    with (root/".local"/name).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    assert digest.hexdigest()==expected,name
read=lambda p:json.loads(p.read_text())
for verified,published in [("verify_cache501","fresh501_cache_v4"),("verify_budget501","fresh501_budget_v4"),
    ("verify_final_cache","final_v4_cache"),("verify_final_budget","final_v4_budget"),("verify_native","native_direct_controls")]:
    assert read(root/".local"/verified/"artifact_index.json")==read(root/"reports"/published/"artifact_index.json"),published
assert read(root/"reports/verified_model.json")==read(root/"reports/verified_model_postrun.json")
assert read(root/"reports/cache_dev81_v1/attention_work.json")["records"]==read(root/"reports/cache_dev81_v1/attention_work_fast.json")["records"]
report={"checked_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
    "server_archive_sha256_verified_locally":archives,"raw_inventory_sets_verified":5,
    "initial_and_postrun_model_manifests_equal":True,"postrun_server_weight_verification_utc":"2026-12-15T13:29:50Z",
    "full_pixel_and_grid_tokenizer_attention_work_reconstructions_equal":True,
    "note":"Raw archives remain local/remote; portable predictions, independent scores and inventories are versioned."}
(root/"reports/POSTRUN_VERIFICATION.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
