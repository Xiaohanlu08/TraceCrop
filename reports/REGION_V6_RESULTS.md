# V6 regional multi-constraint development results

The multi-constraint hypothesis was implemented and tested on both previously unblinded cohorts, rather than treating V4 as a research endpoint. V4 remains the comparator because the new candidate has not improved it. These are development results, not new independent validation or SOTA evidence.

| Frozen method | Dev81 | Expanded dev501 |
| --- | ---: | ---: |
| cache_fixed | 86.5432 | 78.8623 |
| region22 | 84.8148 | 77.2455 |
| region7 | 86.1728 | 77.7445 |
| stable22 | 84.9383 | 77.2255 |
| multiconstraint | 86.1728 | 78.3832 |
| budget_direct | 86.0494 | 74.9102 |

## What changed

All five crop methods share V4's global image resolution, fixed224-pixel crop policy (same small-image fallback), cached global prefix and actual cumulative visual-token budget. Only region selection changes. Original V4 answers, boxes, tokens and attention maps reproduced exactly on all81 old-development questions. The full3N control reproduced prior V5 answers and actual visual tokens on both81 and501, with identical source image bytes.

The new selector integrates question/general attention mass within candidate boxes using fractional cell overlap; uses median candidate ranks across seven layers for regional consensus; and scores finite-jitter robustness at center plus four half-grid-cell shifts. Joint ranking averages relevance and robustness. It adds no image-model forward to V4's schedule. Bounds, dimensions and budget are hard constraints; the three soft scores are heuristic proxies, not physical laws or correctness probabilities. See [the frozen protocol](REGION_V6_PROTOCOL.md).

region22 isolates broader regional search; region7 adds seven-layer consensus; stable22 isolates single-layer jitter; multiconstraint combines the criteria. All selectors use the same candidates. Generic image-edge gating was omitted after its earlier cross-domain failure.

## Expanded-development contrasts

All intervals below are exploratory paired image-cluster95% bootstrap intervals with5000 resamples. There is no multiplicity-adjusted confirmatory claim on these already observed development data.

| Contrast | Delta pp | Exploratory95% interval |
| --- | ---: | --- |
| region22 minus cache_fixed | -1.6168 | [-3.2994, +0.1590] |
| region7 minus cache_fixed | -1.1178 | [-3.1000, +0.9703] |
| stable22 minus cache_fixed | -1.6367 | [-3.2400, -0.0386] |
| multiconstraint minus cache_fixed | -0.4790 | [-2.3232, +1.4513] |
| budget_direct minus cache_fixed | -3.9521 | [-6.9488, -0.8489] |
| multiconstraint minus region22 | +1.1377 | [-0.3030, +2.6210] |
| multiconstraint minus region7 | +0.6387 | [-0.4829, +1.8036] |
| multiconstraint minus stable22 | +1.1577 | [-0.1972, +2.6104] |
| multiconstraint minus budget_direct | +3.4731 | [+0.5812, +6.4370] |

The joint candidate changes 459/501 V4 crops, improving the soft VQA score on 21 questions and degrading it on 25. It is therefore an active intervention, not an inactive module. Its combined score is below V4; its point-estimate advantages over the individual new region selectors have intervals crossing zero. The current experiment does not establish that layering these constraints helps beyond V4.

The joint candidate and V4 both exceed full3N on this development cohort at the point-estimate level, but earlier independent and cross-domain experiments did not establish a stable V4 advantage over full3N. This development subset must not replace those results or be presented as new independent confirmation.

## Accounting and integrity

| Cohort | Method | Mean actual cumulative visual tokens | Mean LLM QK pairs | Component seconds |
| --- | --- | ---: | ---: | ---: |
| dev81 | cache_fixed | 687.94 | 522335 | 0.624 |
| dev81 | region22 | 687.94 | 522163 | 0.619 |
| dev81 | region7 | 687.94 | 522146 | 0.600 |
| dev81 | stable22 | 687.94 | 522154 | 0.631 |
| dev81 | multiconstraint | 687.94 | 522146 | 0.605 |
| dev81 | budget_direct | 691.10 | 535901 | 0.350 |
| dev501 | cache_fixed | 681.44 | 513839 | 0.565 |
| dev501 | region22 | 681.44 | 513870 | 0.576 |
| dev501 | region7 | 681.44 | 513877 | 0.575 |
| dev501 | stable22 | 681.44 | 513870 | 0.569 |
| dev501 | multiconstraint | 681.44 | 513866 | 0.575 |
| dev501 | budget_direct | 686.99 | 530416 | 0.341 |

V4's shared extraction accounting includes reading all seven layer maps for this comparison; production V4 can omit the extra CPU transfers. Component timings exclude trace writes and run under shared-server contention, so they do not establish isolated latency differences. LLM QK is a proxy excluding vision/MLP computation.

All3492 designated predictions completed with zero method failures. All crop bounds, exact per-method processed token counts, matched geometry, question/general grids and shard manifest identities passed verification. Four first-image processor parity checks matched legacy PNG/base64 tensors exactly. Labels were denied to all four inference processes through Landlock. Both local regradings match every server field within absolute1e-12, with maximum observed numerical difference 1.94e-16; the pinned evaluator uses Python sum, whose floating-rounding behavior differs between Python3.10 and newer runtimes. Original scores are preserved. The downloaded archive passed 8156 per-file SHA256 checks; see [verification](region_v6/verification.json).

## Decision and next question

Keep this V6 implementation as a completed negative development iteration; it is not promoted to the default or sent to a fresh test merely to seek a positive result. V4 is a reference baseline, not the project's final innovation. The new result narrows the next mechanism question: do proposed regions cause useful answer changes under a matched real-versus-null intervention? Regional consensus and jitter stability alone have not supplied that evidence. Such an evidence-sensitivity constraint remains an untested hypothesis here and requires related-work checks and compute-matched controls.
