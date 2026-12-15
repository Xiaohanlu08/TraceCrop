# V4 frozen cache-budget confirmation

Development81 compared separately executed original ViCrop, native cached inference, expanded global image with adaptive crop, and expanded global image with fixed 224px crop. Scores were 83.8272 / 83.8272 / 83.3333 / 86.5432. Highest development score selected cache_fixed. This is selection evidence, not an independent accuracy claim.

The selected configuration SHA256 before inference was 38d10f30a57abef125d2f3fee3dbb4a416ef31fadc433b59ff6c04ff09efcc6a. The remote controller creates it exclusively before invoking isolated inference. For native N>=128, the full-image cap is 3N-64 tokens, with a fixed 224px crop centered at the adaptive attention proposal; smaller native inputs use the native-resolution adaptive fallback. KV prefix reuse avoids repeatedly encoding the same global image. Recorded image-prefill hooks must total <=3N.

Fresh confirmation contains 501 questions / 323 official images selected with seed 20261218, excluding old cached images and the first fresh501 selection. Whole image groups are retained. Official ZIP CRC, dimensions and image SHA256 were verified; content hashes overlap with none of the 822 prior unique images. Selection is independent of performance.

Primary comparison is selected vs separately rerun uncached ViCrop, scored only after all 501 questions finish. Native cache is a diagnostic ablation. A fixed V3 budget reader may be run as a secondary comparator without further selection. Primary paired intervals use 5000 image-cluster bootstrap resamples; secondary comparisons are exploratory, not additional confirmatory wins.

No partial scores, parameter changes or early stopping based on test answers. Generation uses inherited repetition_penalty=1.05, greedy decoding and max_new_tokens=20. Cache results can differ because of BF16 arithmetic and are not declared equivalent to the original path. Token counts do not establish FLOPs or latency equivalence.

Development timing: original method wall time averaged 1.319s, cache-fixed 1.954s. The current implementation is slower in this measurement, despite fewer cumulative visual prefill tokens. This includes localization, generation and trace writes, with fixed method order and shared-server contention. The scorer's legacy field `marginal_generation_seconds` is not a generation-only measurement for the cache runner; use the separate timing-scope report.
