# Development crop intervention and compute audit

These 81-question results are exploratory development diagnostics, not confirmation. The frozen independent V4 policy is unchanged.

| Input policy | VQA |
|---|---:|
| Original ViCrop | 83.8272 |
| Cache-fixed targeted crop | 86.5432 |
| Same high-resolution global image + black crop | 86.4198 |
| Same high-resolution global image + mirrored crop | 88.1481 |

Each image's final and cumulative visual token counts match exactly across the three cache interventions. Actual black pixels, mirrored crop pixels and reflected coordinates were verified. The original and targeted-cache controls reproduce the previous development run's literal answers and boxes for every question.

Targeted minus black is +0.1235 pp, exploratory image-cluster 95% interval [-5.3012, 5.7500]. Targeted minus mirrored is -1.6049 pp, interval [-6.4557, 3.2530]. These data do not demonstrate that targeted localization is necessary for the observed score. The full image remains visible in every intervention. Mirrored crops overlap the target crop in 12/81 cases (mean IoU 0.04865, max1); they are not verified unrelated regions.

Development illustrations deliberately include two largest losses and two largest wins. One winning example crops blank image background while reading the answer from the full image; such examples cannot establish localized visual grounding.

## Compute accounting limitation

Dense LLM prefill attention-matmul Q*K pairs per layer were reconstructed from actual saved attention-grid sizes, recorded final image tokens, and the pinned tokenizer/chat template. Template expansion was verified against a saved exact processor input. Counts exclude vision attention, MLPs, projections and autoregressive decoding; they are not total FLOPs.

| Policy | Mean prefill Q*K pairs/layer |
|---|---:|
| Original | 278128.47 |
| Cache-native | 117883.94 |
| Cache-adaptive | 292028.75 |
| Cache-fixed | 520006.58 |

Cache-fixed uses about 1.87x the original's dense LLM prefill attention work despite fewer cumulative visual prefill tokens. Its measured development method wall time is also higher (1.954s vs1.319s). A full pixel-processing reconstruction is retained as an independent check. The current work therefore does not claim equal overall compute or faster execution. Future efficiency claims require accounting beyond visual token sums.
