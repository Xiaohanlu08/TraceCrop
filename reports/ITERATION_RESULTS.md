# Independent iteration results

All results below are actual Qwen2.5-VL-3B inference, with unchanged weights and independent MMF TextVQA scoring. Intervals resample image groups, not individual questions. No candidate has yet demonstrated a stable accuracy improvement.

| Frozen candidate | Evaluation | Original ViCrop | Candidate | Difference (pp) |
|---|---|---:|---:|---:|
| V1 layer34 + entropy route | holdout 200 | 81.75 | 80.40 | -1.35 |
| V1 same frozen route | reserve 369 | 83.0623 | 82.3848 | -0.6775 |
| V2 question-last-token layer34 | reserve 369 | 83.0623 | 81.6531 | -1.4092 |
| V3 fixed 3N single full-image pass | reserve 369 | 83.0623 | 84.6341 | +1.5718 |
| V3 same frozen policy | fresh independent 501 | 74.5709 | 74.9102 | +0.3393 |

V1/V2/V3 were fixed before reserve results were unblinded; the reserve analysis uses a three-candidate family correction. V3 reserve 95% interval is [-1.3298, 4.5480] pp; familywise 98.33% interval is [-2.0270, 5.4447]. Its fresh-501 95% interval is [-3.1919, 3.8400]. Neither establishes an accuracy gain. The 81-question development results were used for selection and are not confirmation evidence.

V3 fresh-501 cumulative visual prefill tokens average 686.9860 versus 780.8583 for ViCrop (about 12% less); model forward calls average 3.8583 versus 5.6986. This accounting does not establish equal FLOPs or a latency improvement: sequence lengths and GPU contention differ. The reserve comparison reuses explicitly identified frozen controls; the fresh-501 controls and candidate were both newly generated.

Raw predictions, independent scores, isolation probes and SHA256 artifact inventories accompany the corresponding report directories. Larger attention/crop tensors remain in the local and remote output archives; inventory hashes identify them. Inference cannot open annotation files under the Landlock policy; scoring occurs separately.

## Cache development (V4, not confirmed)

Global-prefix KV reuse is implemented as a separate candidate. A 100-question diagnostic produced 97 identical boxes, 94 identical literal answers and 97 identical MMF-normalized answers versus the original path. BF16 numerical differences therefore prevent a claim of lossless equivalence. The original implementation remains a separately executed control.

The development comparison includes native-resolution caching, adaptive crop with increased global budget, and a fixed small crop with increased global budget. Actual visual prefill is asserted at no more than 3N per candidate. A new 501-question set excludes all previously cached and first fresh-validation image IDs; candidates must be frozen before its inference. No performance on that set is available here.

The model's inherited generation configuration includes repetition_penalty=1.05. Both normal generate and cached greedy decoding apply it, with deterministic generation and max_new_tokens=20. Full generation configuration is saved by the cache runner. An initial cache probe rejected an incorrect assumption that the inherited penalty was 1; that failed run is retained.
