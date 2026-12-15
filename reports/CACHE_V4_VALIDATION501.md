# Frozen V4 independent validation: 501 questions

All 501 frozen questions / 323 image groups completed with zero inference failures. The original single-process run was redistributed after 240 complete rows solely for scheduling; the remaining three shards contain 87 questions each. Assembly verified every ID exactly once, unchanged code/configuration/model provenance, question order and separate isolation proofs before any scoring.

| Policy | Standard TextVQA VQA |
|---|---:|
| Original ViCrop, newly run | 72.0160 |
| Native cached path, diagnostic | 72.6747 |
| Frozen cache-fixed V4 | **76.9461** |
| Fixed 3N full-image reader, secondary | 76.4870 |

V4 minus original is **+4.9301 pp**, paired image-cluster bootstrap 95% interval **[1.9688, 7.8185]**, 5000 resamples. Soft VQA scores increased on 60 questions and decreased on 33; 46 zero-to-positive and 24 positive-to-zero transitions. This is a positive independent subset result, not a full official-val score or a final project-wide claim.

V4 minus the simple full-image reader is +0.4591 pp, exploratory 95% interval [-2.0041, 2.9151]. No superiority over that simpler comparator is established. Development black-crop intervention likewise did not establish a localization benefit; see [causality audit](CROP_CAUSALITY_AUDIT.md).

Mean cumulative visual prefill tokens are 681.5669 for V4 versus 779.4790 original (12.56% fewer); forward calls 5.5808 versus 5.7685. Mean method wall times are 1.6456s versus 1.1868s (38.66% slower). Timing includes trace writes and excludes shared native sizing, with fixed order and shared-server contention. Visual tokens are not total FLOPs; development dense LLM prefill attention-work proxy is higher for V4.

The original controller's SIGTERM failure and partial trace were preserved. A post-inference export failed because the budget-export script had not been copied to the server; copying it and re-running export passed all501 checks, without regenerating any answer. This did not affect inference or grading.

Source predictions, scores, artifact SHA256 inventories, assembly proof and paired contrasts are in `fresh501_cache_v4/` and `fresh501_budget_v4/`. Code was frozen before inference at parent configuration SHA256 `38d10f30a57abef125d2f3fee3dbb4a416ef31fadc433b59ff6c04ff09efcc6a`.

Larger validation is registered on another 1001 questions / 648 images, excluding all prior image IDs and content hashes. Same V4 and fixed3N policies, no retuning. Two prespecified contrasts are V4 minus original and V4 minus simple budget reader, with a two-contrast family correction (97.5% individual intervals). Results remain pending.
