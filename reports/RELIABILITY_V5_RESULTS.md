# V5 development: adaptive fusion not established; soft-support candidate retained

These are DEVELOPMENT results on81 old-dev questions and501 previously unblinded questions (first fresh validation cohort, seed20261217). They are not new independent validation. Prior frozen second-fresh501 and final1001 were not used for selection or rerun with this policy.

| Method | Dev81 | Expanded dev501 |
|---|---:|---:|
| Original22 |83.8272|74.5709|
| Fixed34 |87.0370|72.0160|
| Uniform seven layers |82.4691|73.8922|
| Adaptive agreement |83.3333|74.3313|
| Soft support + uniform |85.0617|76.1078|
| Soft support + adaptive agreement |85.0617|76.0479|
| Soft support + original22 |85.0617|**76.4870**|
| Visual support alone, matched crop geometry |82.9630|70.2794|
| Fixed3N full-image reader |86.0494|74.9102|
| Native Direct |84.1975|68.3234|

## What the ablations support

H1 is not supported by this implementation: adaptive agreement remains below original22 and offers no advantage after soft gating. Gated-adaptive minus gated-uniform is-0.0599pp, exploratory95% interval[-0.8300,+0.7312]; gated-adaptive minus gated22 is-0.4391pp, interval[-2.0926,+1.1538]. The mean effective layer count is6.87/7: the JS-kernel weighting stays close to a broad average, rather than reliably identifying a small useful subset. Agreement alone cannot exclude a common incorrect attention sink.

H2 has a promising development signal: gating original22 yields+1.9162pp over original, exploratory95% interval[+0.1414,+3.9231]. Its97.5% interval already crosses zero[-0.1010,+4.2466]; ten development candidates and observed data preclude a confirmatory claim. It is retained only as an experimental single-layer control, not promoted as a new adaptive-fusion method. Visual-support-only underperforms original, so generic image texture alone is insufficient.

Layers can change, but fixed34's drop from87.04 on dev81 to72.02 on expanded dev501 illustrates why choosing a layer on a small easy sample is unreliable. Multi-layer averaging, high-pass support and adaptive layer methods already appear in related work; no novelty or SOTA claim follows from this combination.

## Implementation and scope

`tracecrop/reliability.py` implements normalized per-layer maps, pairwise JS affinity, question/image-dependent weights, and a soft0.25-floor image-gradient prior. The gate is a heuristic visual-support constraint, not a physical law or correctness probability. Crop width/height, native full-image cap and visual token budgets match original per sample; higher image resolution cannot explain crop-method differences. Full maps, support maps, weights/distances, crops and predictions are preserved.

22 tests pass, including layer permutation/rescaling, identical-map invariance, outlier handling, constant-image neutrality and nonzero soft support. Original, Direct and fixed3N controls are checked against prior actual runs in `control_parity.json`. Candidate timing ledger reuses shared setup differently across controls and is not an end-to-end latency benchmark; Q*K is an LLM attention-work proxy, not total FLOPs. Peak memory comes from shared-run accounting.

## Follow-up priorities

1. Keep soft-supported22 as a separately configurable engineering hypothesis; require a frozen untouched evaluation before recommending it.
2. If revising adaptive fusion, test region-level spatial agreement or change-point selection against static weighting; a near-uniform set of weights is weak evidence for meaningful adaptation. Such choices remain hypotheses and require stronger related-work comparisons.
3. Investigate scale-conditioned recoverable detail and bounded evidence acquisition, with actual transform/inference costs recorded. Geometric equivariance is conditional, not a universal requirement when resolution changes recover new evidence.
4. Real-vs-null crop evidence checks can be useful diagnostics, but contrastive evidence gaps and focal contrast already exist (e.g. Look Where It Counts, HALC). They are not claimed as new principles.

No untouched test is consumed for the failed adaptive hypothesis, and no module is added to the default method merely to increase the number of claimed contributions.
