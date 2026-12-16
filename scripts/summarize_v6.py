"""Publish V6 development outcomes only after exact local regrading/audit."""
import argparse
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("--archive-check",required=True)
args=parser.parse_args()
folder=root/"reports/region_v6"
read=lambda p:json.loads(Path(p).read_text())
reports={name:read(folder/name/"scores.json") for name in ["dev81","dev501"]}
post_model=read(folder/"post_run_model_verification.json")
archive=read(args.archive_check)
assert archive["status"]=="passed" and set(archive["roots"])=={"region_v6_dev81","region_v6_dev501"}
roundoff=[]
def compare(a,b,path):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b),path
        for key in a:
            compare(a[key],b[key],path+"."+str(key))
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,path+"."+str(i))
    elif isinstance(a,float) and isinstance(b,(float,int)):
        difference=abs(a-b)
        assert difference<=1e-12,(path,a,b)
        if difference:
            roundoff.append({"path":path,"absolute_difference":difference})
    else:
        assert a==b,(path,a,b)
for name,r in reports.items():
    assert read(folder/name/"manifest.json")["model_provenance"]==post_model
    compare(r,read(root/".local"/("region_v6_"+name+"_regraded.json")),name)
    assert read(folder/name/"control_parity.json")["status"]=="passed"
    assert r["verified_actual_visual_budgets_and_crop_geometry"]
for path in (folder/"processor_parity").glob("*.json"):
    assert read(path)["status"]=="passed"
assert len(list((folder/"processor_parity").glob("*.json")))==4
proof={"status":"passed","archive_check":archive,"local_regrading_matches_within_absolute_1e_12":{"dev81":True,"dev501":True},
    "floating_roundoff":{"nonidentical_numeric_fields":len(roundoff),"maximum_absolute_difference":max((d["absolute_difference"] for d in roundoff),default=0),
        "note":"Reference evaluator uses Python sum; Python3.10 server and newer local runtime can differ at floating rounding precision. No scores are rounded or rewritten."},
    "predictions_sha256":{name:r["predictions_sha256"] for name,r in reports.items()},
    "total_development_records":582,"designated_method_predictions":3492,
    "scope":"development only; no new holdout confirmation; no promotion or novelty claim"}
(folder/"verification.json").write_text(json.dumps(proof,indent=2))
names=["cache_fixed","region22","region7","stable22","multiconstraint","budget_direct"]
lines=["# V6 regional multi-constraint development results","",
    "The multi-constraint hypothesis was implemented and tested on both previously unblinded cohorts, rather than treating V4 as a research endpoint. V4 remains the comparator because the new candidate has not improved it. These are development results, not new independent validation or SOTA evidence.","",
    "| Frozen method | Dev81 | Expanded dev501 |",
    "| --- | ---: | ---: |"]
for name in names:
    lines.append(f'| {name} | {reports["dev81"]["accuracy_percent"][name]:.4f} | {reports["dev501"]["accuracy_percent"][name]:.4f} |')
lines.extend(["","## What changed","",
    "All five crop methods share V4's global image resolution, fixed224-pixel crop policy (same small-image fallback), cached global prefix and actual cumulative visual-token budget. Only region selection changes. Original V4 answers, boxes, tokens and attention maps reproduced exactly on all81 old-development questions. The full3N control reproduced prior V5 answers and actual visual tokens on both81 and501, with identical source image bytes.","",
    "The new selector integrates question/general attention mass within candidate boxes using fractional cell overlap; uses median candidate ranks across seven layers for regional consensus; and scores finite-jitter robustness at center plus four half-grid-cell shifts. Joint ranking averages relevance and robustness. It adds no image-model forward to V4's schedule. Bounds, dimensions and budget are hard constraints; the three soft scores are heuristic proxies, not physical laws or correctness probabilities. See [the frozen protocol](REGION_V6_PROTOCOL.md).", "",
    "region22 isolates broader regional search; region7 adds seven-layer consensus; stable22 isolates single-layer jitter; multiconstraint combines the criteria. All selectors use the same candidates. Generic image-edge gating was omitted after its earlier cross-domain failure.","",
    "## Expanded-development contrasts","",
    "All intervals below are exploratory paired image-cluster95% bootstrap intervals with5000 resamples. There is no multiplicity-adjusted confirmatory claim on these already observed development data.","",
    "| Contrast | Delta pp | Exploratory95% interval |",
    "| --- | ---: | --- |"])
for contrast,entry in reports["dev501"]["contrasts"].items():
    lo,hi=entry["exploratory_image_cluster_95_percent_pp"]
    lines.append(f'| {contrast} | {entry["delta_pp"]:+.4f} | [{lo:+.4f}, {hi:+.4f}] |')
entry=reports["dev501"]["contrasts"]["multiconstraint minus cache_fixed"]
changed=reports["dev501"]["costs"]["multiconstraint"]["changed_crop_samples"]
lines.extend(["",
    f'The joint candidate changes {changed}/501 V4 crops, improving the soft VQA score on {entry["improved_samples"]} questions and degrading it on {entry["degraded_samples"]}. It is therefore an active intervention, not an inactive module. Its combined score is below V4; its point-estimate advantages over the individual new region selectors have intervals crossing zero. The current experiment does not establish that layering these constraints helps beyond V4.',"",
    "The joint candidate and V4 both exceed full3N on this development cohort at the point-estimate level, but earlier independent and cross-domain experiments did not establish a stable V4 advantage over full3N. This development subset must not replace those results or be presented as new independent confirmation.","",
    "## Accounting and integrity","",
    "| Cohort | Method | Mean actual cumulative visual tokens | Mean LLM QK pairs | Component seconds |",
    "| --- | --- | ---: | ---: | ---: |"])
for cohort,r in reports.items():
    for name in names:
        c=r["costs"][name]
        lines.append(f'| {cohort} | {name} | {c["standalone_prefill_visual_tokens"]:.2f} | {c["standalone_dense_attention_pairs"]:.0f} | {c["accounted_seconds"]:.3f} |')
lines.extend(["",
    "V4's shared extraction accounting includes reading all seven layer maps for this comparison; production V4 can omit the extra CPU transfers. Component timings exclude trace writes and run under shared-server contention, so they do not establish isolated latency differences. LLM QK is a proxy excluding vision/MLP computation.","",
    f'All3492 designated predictions completed with zero method failures. All crop bounds, exact per-method processed token counts, matched geometry, question/general grids and shard manifest identities passed verification. Four first-image processor parity checks matched legacy PNG/base64 tensors exactly. Labels were denied to all four inference processes through Landlock. Both local regradings match every server field within absolute1e-12, with maximum observed numerical difference {proof["floating_roundoff"]["maximum_absolute_difference"]:.3g}; the pinned evaluator uses Python sum, whose floating-rounding behavior differs between Python3.10 and newer runtimes. Original scores are preserved. The downloaded archive passed {archive["files"]} per-file SHA256 checks; see [verification](region_v6/verification.json).',"",
    "## Decision and next question","",
    "Keep this V6 implementation as a completed negative development iteration; it is not promoted to the default or sent to a fresh test merely to seek a positive result. V4 is a reference baseline, not the project's final innovation. The new result narrows the next mechanism question: do proposed regions cause useful answer changes under a matched real-versus-null intervention? Regional consensus and jitter stability alone have not supplied that evidence. Such an evidence-sensitivity constraint remains an untested hypothesis here and requires related-work checks and compute-matched controls.",""])
(root/"reports/REGION_V6_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
print(json.dumps({"report":"reports/REGION_V6_RESULTS.md","verification":proof["status"],"raw_files_verified":archive["files"]}))
