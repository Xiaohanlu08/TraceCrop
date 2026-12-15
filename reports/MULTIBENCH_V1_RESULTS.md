# Frozen multi-benchmark results v1

Five methods use identical verified Qwen2.5-VL-3B weights, greedy decoding and 64 output tokens. Parameters and selected questions were frozen before inference. Scores below are on different metrics and must not be averaged.

| Dataset / metric | Records | Native | ViCrop | Full image 3N | V4 cache | V5 support22 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DocVQA / ANLS (LMMS) | 200 | 69.76 | 72.40 | 88.52 | 89.10 | 70.90 |
| ChartQA / relaxed accuracy | 200 | 77.00 | 79.50 | 84.00 | 85.50 | 79.50 |
| V*Bench / strict MC accuracy | 191 | 54.45 | 61.26 | 66.49 | 69.11 | 61.78 |
| HR-Bench 4K / mean rotation MC accuracy | 800 | 49.88 | 49.00 | 59.13 | 59.25 | 49.50 |

V4 has higher point estimates than original ViCrop on all four domains; its adjusted intervals exclude zero on DocVQA, ChartQA and HR-Bench, while the V*Bench adjusted interval crosses zero. All four descriptive V4-minus-full-image intervals cross zero. Thus these runs support improvement over the original low-resolution baseline but do not establish a crop-localization advantage over simply adding full-image detail. V5 support22 has no confirmed gain on any domain and its DocVQA point estimate decreases; it remains experimental.

DocVQA is a frozen 200/5,349 validation subset; ChartQA is 200/2,500 test questions with equal human/augmented strata. V*Bench uses all 191 questions. HR-Bench uses all 800 4K records, representing 200 logical questions and 177 images, with four option rotations per question. MC extraction is deterministic and uses no GPT judge, which differs from some published evaluation protocols. Prior TextVQA results used a 20-token limit and are not the same decoding protocol.

## Primary paired contrasts

Intervals cluster by original image, preserving repeated questions/rotations. Eight primary comparisons use Bonferroni-adjusted approximate 99.375% individual bootstrap intervals; 95% intervals are descriptive. Each uses 5,000 resamples. V4 and V5 are separate preselected candidates.

| Dataset | Contrast | Delta pp | 95% interval | Adjusted interval |
| --- | --- | ---: | --- | --- |
| docvqa | cache_fixed minus vicrop | +16.70 | [+12.20, +21.40] | [+10.52, +23.62] |
| docvqa | supported22 minus vicrop | -1.50 | [-3.64, +0.16] | [-4.64, +0.69] |
| chartqa | cache_fixed minus vicrop | +6.00 | [+2.45, +10.05] | [+1.01, +11.56] |
| chartqa | supported22 minus vicrop | +0.00 | [-2.00, +2.01] | [-2.93, +3.00] |
| vstar | cache_fixed minus vicrop | +7.85 | [+1.05, +14.66] | [-1.57, +17.28] |
| vstar | supported22 minus vicrop | +0.52 | [-1.05, +2.62] | [-2.09, +3.14] |
| hrbench4k | cache_fixed minus vicrop | +10.25 | [+5.99, +14.87] | [+4.27, +16.91] |
| hrbench4k | supported22 minus vicrop | +0.50 | [-0.13, +1.51] | [-0.39, +1.97] |

## Budget control and cost

Full image 3N is a necessary simple control for extra image detail. Beating native or original ViCrop does not by itself establish a benefit from crop localization. Exploratory V4-minus-full-image comparisons:

- docvqa: +0.57 pp; descriptive 95% interval [-3.41, +4.46].
- chartqa: +1.50 pp; descriptive 95% interval [-0.51, +3.96].
- vstar: +2.62 pp; descriptive 95% interval [-2.62, +8.38].
- hrbench4k: +0.13 pp; descriptive 95% interval [-4.88, +4.93].

Costs below are successful-sample means. Component times exclude disk trace writes and run under changing shared-server load; they cannot support an isolated latency claim. Dense attention pairs count LLM QK work only, excluding vision and MLP computation.

| Dataset | Method | Actual standalone visual tokens | LLM attention pairs | Accounted seconds | Output-limit hits |
| --- | --- | ---: | ---: | ---: | ---: |
| docvqa | direct | 244.2 | 83595 | 0.466 | 0 |
| docvqa | vicrop | 797.5 | 288778 | 1.160 | 0 |
| docvqa | budget_direct | 710.6 | 571396 | 0.902 | 0 |
| docvqa | cache_fixed | 706.6 | 557832 | 1.367 | 0 |
| docvqa | supported22 | 797.5 | 288744 | 1.164 | 0 |
| chartqa | direct | 239.6 | 83788 | 0.186 | 0 |
| chartqa | vicrop | 793.1 | 295091 | 0.427 | 0 |
| chartqa | budget_direct | 560.8 | 384854 | 0.336 | 0 |
| chartqa | cache_fixed | 621.1 | 458397 | 0.606 | 0 |
| chartqa | supported22 | 793.1 | 295086 | 0.437 | 0 |
| vstar | direct | 244.9 | 91454 | 0.222 | 0 |
| vstar | vicrop | 798.8 | 307525 | 0.632 | 0 |
| vstar | budget_direct | 716.9 | 599990 | 0.547 | 0 |
| vstar | cache_fixed | 708.0 | 590060 | 0.865 | 0 |
| vstar | supported22 | 798.8 | 307525 | 0.643 | 0 |
| hrbench4k | direct | 251.6 | 102664 | 0.501 | 0 |
| hrbench4k | vicrop | 819.2 | 336236 | 1.465 | 0 |
| hrbench4k | budget_direct | 719.1 | 620765 | 1.058 | 0 |
| hrbench4k | cache_fixed | 725.9 | 644224 | 1.947 | 0 |
| hrbench4k | supported22 | 819.2 | 336235 | 1.491 | 0 |

## Integrity and limitations

- docvqa: 200 records / 180 images; method failures {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}; invalid MC formats {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}. Exact processed budgets and crop bounds passed independent verification.
- chartqa: 200 records / 192 images; method failures {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}; invalid MC formats {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}. Exact processed budgets and crop bounds passed independent verification.
- vstar: 191 records / 191 images; method failures {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}; invalid MC formats {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}. Exact processed budgets and crop bounds passed independent verification.
- hrbench4k: 800 records / 177 images; method failures {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}; invalid MC formats {'direct': 0, 'vicrop': 0, 'budget_direct': 0, 'cache_fixed': 0, 'supported22': 0}. Exact processed budgets and crop bounds passed independent verification.

HR-Bench secondary diagnostic, all four option rotations correct (%): direct 39.00, vicrop 37.50, budget_direct 48.50, cache_fixed 48.50, supported22 37.50. This is not the primary score.

CPU checks verified exact PIL/legacy PNG-base64 processor tensor equality for four view/budget settings on the first image of each domain. All inference shards were denied label/source-annotation reads through Landlock. Selection, image hashes, processor checks, predictions, configuration/model provenance, artifact inventories, format failures and scores are retained beside this report. HR-Bench was partitioned into four fixed disjoint ranges for throughput with unchanged inference code and parameters; original redundant prefix-run artifacts are preserved separately. No scores selected samples or stopping points.

All four score JSON reports were reproduced exactly by independent local regrading. The downloaded raw artifacts passed 15,318 per-file SHA256 checks. The original redundant HR worker interruption is resolved explicitly in the [final workflow audit](multibench_v1/workflow_final_summary.json), with its original error record retained. Weight/configuration/tokenizer hashes were reverified after inference.

These comparisons do not establish SOTA. DocVQA and ChartQA are subsets, the shared-server timings are not isolated, and a nonzero point estimate alone is not confirmation of transfer. See [the frozen protocol](MULTIBENCH_V1_PROTOCOL.md) and the per-dataset score JSON files for category details and all uncertainty estimates.
