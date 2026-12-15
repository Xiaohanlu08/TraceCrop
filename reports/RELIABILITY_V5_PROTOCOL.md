# V5: adaptive layer agreement and soft visual support (development)

## Motivation and novelty boundary

Layer22 is a hardcoded readout in the pinned Qwen implementation (0-indexed), not a physical law. The model has36 decoder layers and any valid layer may be inspected. Our earlier seven-layer scan, four-layer mean/median, minimum-entropy selection and selected layer34 route did not yield reliable held-out gains. A sharper map need not identify the correct evidence.

ViCrop itself already compared layer averaging (Table3) and applied image high-pass masking in its pure-gradient variant. FOCUS aggregates cached representations across layers. Contrastive Attention studies persistent cross-layer noise and adaptive early/final-layer contrasts. Neither 'multiple layers', 'image edges' nor 'adaptive layer' is claimed as a new invention here.

Sources checked on2026-12-15:
- https://arxiv.org/html/2502.17422 (layer-choice ablation; pure-gradient high-pass masking)
- https://arxiv.org/html/2506.21710v2 (multi-layer cached-representation aggregation)
- https://arxiv.org/html/2601.08151v2 (layer-wise fusion and contrastive attention)

Additional novelty checks found ADAPT's public implementation already scores layers using spectral/spatial/focus criteria and fuses them (https://github.com/yao-ustc/ADAPT). Its complete method includes preference training; the training-free variant needs a separate fair comparison. Look Where It Counts already defines a per-token contrastive evidence gap on a model's own outputs (https://arxiv.org/abs/2609.24244); a future real-vs-null crop likelihood gate cannot be presented as a newly invented principle. These findings narrow the novelty claim further: current V5 is a testable implementation hypothesis, not established original methodology.

## Locked hypotheses

H1: question-dependent agreement among normalized relative-attention maps suppresses isolated layer-specific peaks better than uniform averaging. Candidate layers stay17,21,22,24,28,31,34; no new model forward is needed. Pairwise Jensen-Shannon distance is normalized by ln2; a kernel uses the median positive pairwise distance as temperature. Each layer receives the mean affinity to the other layers, normalized into weights. Weights depend on the image/question maps, not labels or generated candidate answers.

H2: a soft visual-support prior reduces blank-region localization while preserving weakly textured evidence. A source image is resampled to the actual visual grid at28 pixels per cell; within-cell mean absolute image gradients form a support map, scaled by its95th percentile. A gate0.25+0.75*support is applied before layer agreement. It never forces a location to zero solely because of low image energy. Constant images yield a neutral uniform gate. These are spatial/image-signal priors, NOT universal physical constraints; shared wrong attention and meaningful low-texture regions remain possible.

## Factorial controls and budget

Ten methods: native Direct, unchanged original22, fixed34, uniform7, consensus7, gated-uniform7, gated-consensus7, gated22, support-only, and fixed3N high-resolution Direct. This separates the effect of layer set, adaptive weighting, image prior and their interaction. Support-only uses original crop geometry and thus is charged the baseline localization needed to obtain that geometry; it is an intervention control, not an optimized stand-alone edge cropper.

All cropping variants keep the original global processor cap256 and exactly match each sample's original crop width/height and final/cumulative visual tokens. The only changes are localization and map fusion; higher global resolution cannot explain differences between these crop variants. The 3N full-image comparator is independently accounted without charging unused shared localization. LLM Q*K pairs across all forwards/decode, standalone visual prefill/calls, method wall time and peak allocated memory accounting are recorded. Q*K is not total FLOPs. Timing/peak estimates come from a shared comparison run and include/exclude the documented common overhead; they are not isolated-process latency/peak claims.

## Development and stopping

The81-question original dev set checks implementation and repeats original controls. The first fresh501 set (seed20261217, previously unblinded for V3) is explicitly reused as an expanded DEVELOPMENT set. Both fixed hypotheses and all ten controls run there regardless of dev81 ranking, avoiding another narrow81-question winner selection. Neither set is a new independent confirmation. The previously frozen second-fresh501 and larger1001 sets must not be used to tune or select these V5 hypotheses.

Selection, if justified, uses expanded-dev501 only. Adaptive weighting must show improvement over original and uniform7; a gated candidate additionally needs evidence beyond gated-uniform/gated22/support-only. Passing small development scores is insufficient to claim a mechanism or novelty. Any carried-forward policy must be frozen before an untouched evaluation; no new test is consumed merely to make a negative dev candidate look better. New layered fusion must ultimately compete with fixed3N full-image reading and related methods under a common evaluation/cost protocol.

Raw maps, image support, per-question weights/distances, crops, actual answers, failures and manifests are preserved. No training, annotation-guided inference, oracle layer selection or hidden test-time answer selection.

Completion: both fixed development runs are complete; see RELIABILITY_V5_RESULTS.md. Adaptive weighting did not pass the stated module controls, so it is not carried into an untouched test. The single-layer soft-support ablation is retained as an experimental engineering candidate only.
