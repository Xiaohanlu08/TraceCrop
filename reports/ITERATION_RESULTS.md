# Independent iteration results

All results below are actual Qwen2.5-VL-3B inference, with unchanged weights and independent MMF TextVQA scoring. Intervals resample image groups, not individual questions. V4 improves over original on independent501 and1001 subsets; localization, superiority over simple full-image reading, and total-compute savings remain unsupported.

| Frozen candidate | Evaluation | Original ViCrop | Candidate | Difference (pp) |
|---|---|---:|---:|---:|
| V1 layer34 + entropy route | holdout 200 | 81.75 | 80.40 | -1.35 |
| V1 same frozen route | reserve 369 | 83.0623 | 82.3848 | -0.6775 |
| V2 question-last-token layer34 | reserve 369 | 83.0623 | 81.6531 | -1.4092 |
| V3 fixed 3N single full-image pass | reserve 369 | 83.0623 | 84.6341 | +1.5718 |
| V3 same frozen policy | fresh independent 501 | 74.5709 | 74.9102 | +0.3393 |
| V4 cache-fixed | second fresh independent 501 | 72.0160 | 76.9461 | +4.9301 |
| V3 same frozen policy, secondary | second fresh independent 501 | 72.0160 | 76.4870 | +4.4711 |
| V4 unchanged | larger independent1001 | 77.0529 | 80.3297 | +3.2767 |
| V3 unchanged, comparator | larger independent1001 | 77.0529 | 80.6793 | +3.6264 |

V4's second-fresh501 95% interval is [+1.9688,+7.8185]pp. Its larger1001 corrected97.5% interval is [+0.8151,+5.7350]pp. Superiority over simple V3 is not established on either set. The current implementation is slower. See [501 validation](CACHE_V4_VALIDATION501.md) and [larger1001 validation](FINAL_VALIDATION1001.md).

Posthoc native Direct reporting controls are64.8703 on second-fresh501 and71.3187 on larger1001. They use the original native256 processor cap, with actual token counts matched to the original native view. All1502 controls completed, without changing either primary result. Model weights/configuration hashes were reverified after the runs; downloaded raw archives and five independent inventories match the server evidence.

V1/V2/V3 were fixed before reserve results were unblinded; the reserve analysis uses a three-candidate family correction. V3 reserve 95% interval is [-1.3298, 4.5480] pp; familywise 98.33% interval is [-2.0270, 5.4447]. Its fresh-501 95% interval is [-3.1919, 3.8400]. Neither establishes an accuracy gain. The 81-question development results were used for selection and are not confirmation evidence.

V3 fresh-501 cumulative visual prefill tokens average 686.9860 versus 780.8583 for ViCrop (about 12% less); model forward calls average 3.8583 versus 5.6986. This accounting does not establish equal FLOPs or a latency improvement: sequence lengths and GPU contention differ. The reserve comparison reuses explicitly identified frozen controls; the fresh-501 controls and candidate were both newly generated.

Raw predictions, independent scores, isolation probes and SHA256 artifact inventories accompany the corresponding report directories. Larger attention/crop tensors remain in the local and remote output archives; inventory hashes identify them. Inference cannot open annotation files under the Landlock policy; scoring occurs separately.

## Cache development and validation (V4)

Global-prefix KV reuse is implemented as a separate candidate. A 100-question diagnostic produced 97 identical boxes, 94 identical literal answers and 97 identical MMF-normalized answers versus the original path. BF16 numerical differences therefore prevent a claim of lossless equivalence. The original implementation remains a separately executed control.

The development comparison includes native-resolution caching, adaptive crop with increased global budget, and a fixed small crop with increased global budget. Actual visual prefill is asserted at no more than 3N per candidate. The independent501 set excludes all previously cached and first fresh-validation image IDs. Its policy was frozen before inference; results are reported above.

Completed dev81 scores: original 83.8272, cache-native 83.8272, cache-adaptive 83.3333, cache-fixed 86.5432. Cache-fixed was frozen before fresh inference. It averages 1.954s method wall time versus original 1.319s, so fewer visual tokens have not translated into faster execution. Full pixel-processing and saved-grid/tokenizer reconstructions of dense LLM prefill attention work agree exactly for all81 questions.

Inspection of development wins and losses exposed a correct answer with a blank localized region. The higher-resolution global image remains visible, so this is not evidence that the crop located the answer. Development-only blank and opposite-location crop interventions were evaluated at the same visual budget; they did not alter the frozen independent candidate.

The intervention is now complete: targeted 86.5432, black 86.4198, mirrored 88.1481. Targeted-minus-black interval crosses zero. Dense LLM prefill attention-work proxy for cache-fixed is approximately 1.87 times original. See [crop/compute audit](CROP_CAUSALITY_AUDIT.md); neither a localization improvement nor equal total compute is established.

Fresh confirmation scheduling retains the first 240 complete predictions and their unmodified source directory. The unfinished suffix is split into three fixed 87-question shards on available GPUs; no correctness scores were used to schedule. A separate assembled output validates exactly the frozen 501 IDs once, identical runner/module/configuration hashes and each subprocess's isolation proof before scoring. The interrupted original controller and unfinished trace remain preserved.

The model's inherited generation configuration includes repetition_penalty=1.05. Both normal generate and cached greedy decoding apply it, with deterministic generation and max_new_tokens=20. Full generation configuration is saved by the cache runner. An initial cache probe rejected an incorrect assumption that the inherited penalty was 1; that failed run is retained.
