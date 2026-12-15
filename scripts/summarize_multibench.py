"""Build a reviewable report from all four independently exported score files."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
folder=root/"reports/multibench_v1"
names=["direct","vicrop","budget_direct","cache_fixed","supported22"]
datasets=["docvqa","chartqa","vstar","hrbench4k"]
reports={name:json.loads((folder/name/"scores.json").read_text()) for name in datasets}
audit=json.loads((folder/"workflow_final_summary.json").read_text())
assert audit["status"]=="completed_and_verified"
for name,r in reports.items():
    proof=audit["completed_datasets"][name]
    assert proof["local_regrading_exact_match"]
    assert proof["predictions_sha256"]==r["predictions_sha256"]
lines=["# Frozen multi-benchmark results v1","",
    "Five methods use identical verified Qwen2.5-VL-3B weights, greedy decoding and 64 output tokens. Parameters and selected questions were frozen before inference. Scores below are on different metrics and must not be averaged.","",
    "| Dataset / metric | Records | Native | ViCrop | Full image 3N | V4 cache | V5 support22 |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
labels={"docvqa":"DocVQA / ANLS (LMMS)","chartqa":"ChartQA / relaxed accuracy", "vstar":"V*Bench / strict MC accuracy", "hrbench4k":"HR-Bench 4K / mean rotation MC accuracy"}
for dataset,r in reports.items():
    lines.append("| "+labels[dataset]+" | "+str(r["samples"])+" | "+" | ".join(f'{r["accuracy_percent"][n]:.2f}' for n in names)+" |")
lines.extend(["", "V4 has higher point estimates than original ViCrop on all four domains; its adjusted intervals exclude zero on DocVQA, ChartQA and HR-Bench, while the V*Bench adjusted interval crosses zero. All four descriptive V4-minus-full-image intervals cross zero. Thus these runs support improvement over the original low-resolution baseline but do not establish a crop-localization advantage over simply adding full-image detail. V5 support22 has no confirmed gain on any domain and its DocVQA point estimate decreases; it remains experimental."])
lines.extend(["","DocVQA is a frozen 200/5,349 validation subset; ChartQA is 200/2,500 test questions with equal human/augmented strata. V*Bench uses all 191 questions. HR-Bench uses all 800 4K records, representing 200 logical questions and 177 images, with four option rotations per question. MC extraction is deterministic and uses no GPT judge, which differs from some published evaluation protocols. Prior TextVQA results used a 20-token limit and are not the same decoding protocol.","",
    "## Primary paired contrasts","",
    "Intervals cluster by original image, preserving repeated questions/rotations. Eight primary comparisons use Bonferroni-adjusted approximate 99.375% individual bootstrap intervals; 95% intervals are descriptive. Each uses 5,000 resamples. V4 and V5 are separate preselected candidates.","",
    "| Dataset | Contrast | Delta pp | 95% interval | Adjusted interval |",
    "| --- | --- | ---: | --- | --- |"])
for dataset,r in reports.items():
    for contrast,entry in r["primary_contrasts"].items():
        fmt=lambda xs:"["+", ".join(f'{v:+.2f}' for v in xs)+"]"
        lines.append(f'| {dataset} | {contrast} | {entry["delta_pp"]:+.2f} | {fmt(entry["image_cluster_bootstrap_95_percent_pp"])} | {fmt(entry["eight_primary_contrasts_interval_percent_pp"])} |')
lines.extend(["","## Budget control and cost","",
    "Full image 3N is a necessary simple control for extra image detail. Beating native or original ViCrop does not by itself establish a benefit from crop localization. Exploratory V4-minus-full-image comparisons:",""])
for dataset,r in reports.items():
    e=r["exploratory_vs_budget"]["cache_fixed"]
    lo,hi=e["image_cluster_bootstrap_95_percent_pp"]
    lines.append(f'- {dataset}: {e["delta_pp"]:+.2f} pp; descriptive 95% interval [{lo:+.2f}, {hi:+.2f}].')
lines.extend(["","Costs below are successful-sample means. Component times exclude disk trace writes and run under changing shared-server load; they cannot support an isolated latency claim. Dense attention pairs count LLM QK work only, excluding vision and MLP computation.","",
    "| Dataset | Method | Actual standalone visual tokens | LLM attention pairs | Accounted seconds | Output-limit hits |",
    "| --- | --- | ---: | ---: | ---: | ---: |"])
for dataset,r in reports.items():
    for name in names:
        c=r["costs"][name]
        lines.append(f'| {dataset} | {name} | {c.get("standalone_prefill_visual_tokens",0):.1f} | {c.get("standalone_dense_attention_pairs",0):.0f} | {c.get("accounted_seconds",0):.3f} | {c["token_limit_hits"]} |')
lines.extend(["","## Integrity and limitations",""])
for dataset,r in reports.items():
    v=json.loads((folder/dataset/"verification.json").read_text())
    assert v["status"]=="passed"
    lines.append(f'- {dataset}: {r["samples"]} records / {r["unique_images"]} images; method failures {r["failed_methods"]}; invalid MC formats {r["invalid_choice_format"]}. Exact processed budgets and crop bounds passed independent verification.')
hr=reports["hrbench4k"]
lines.extend(["", "HR-Bench secondary diagnostic, all four option rotations correct (%): "+", ".join(f'{name} {value:.2f}' for name,value in hr["secondary_all_four_rotations_correct_percent"].items())+". This is not the primary score.","",
    "CPU checks verified exact PIL/legacy PNG-base64 processor tensor equality for four view/budget settings on the first image of each domain. All inference shards were denied label/source-annotation reads through Landlock. Selection, image hashes, processor checks, predictions, configuration/model provenance, artifact inventories, format failures and scores are retained beside this report. HR-Bench was partitioned into four fixed disjoint ranges for throughput with unchanged inference code and parameters; original redundant prefix-run artifacts are preserved separately. No scores selected samples or stopping points.","",
    f'All four score JSON reports were reproduced exactly by independent local regrading. The downloaded raw artifacts passed {audit["raw_files_sha256_verified"]:,} per-file SHA256 checks. The original redundant HR worker interruption is resolved explicitly in the [final workflow audit](multibench_v1/workflow_final_summary.json), with its original error record retained. Weight/configuration/tokenizer hashes were reverified after inference.',"",
    "These comparisons do not establish SOTA. DocVQA and ChartQA are subsets, the shared-server timings are not isolated, and a nonzero point estimate alone is not confirmation of transfer. See [the frozen protocol](MULTIBENCH_V1_PROTOCOL.md) and the per-dataset score JSON files for category details and all uncertainty estimates.",""])
(root/"reports/MULTIBENCH_V1_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
print("reports/MULTIBENCH_V1_RESULTS.md")
