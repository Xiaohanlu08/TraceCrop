# V8: exploratory critic iteration after the V7 development result

This protocol is written AFTER observing V7 development aggregate scores. It is not part of the preregistered V7 candidate family and is not independent confirmation. V7 confidence selection scored76.7265 on expanded dev501, original74.5709, and robust evidence75.0898. The more complex rule did not beat the simple confidence control.

Hypothesis: scoring each answer mainly under the view that generated it can reward self-consistent but wrong local readings. Evaluate the SAME candidate answers under common or other visual contexts; treat disagreement between corruption controls as uncertainty rather than automatically rejecting useful answers.

V8 reuses the complete V7 bank without any new image/model call, higher resolution or annotation access. Source-bank compute remains charged. A Landlock-isolated deterministic replay can read only questions, its exact own-output bank/manifest and allowed code; label denial is tested again. Future online execution would generate the same bank before applying the replay rule.

For each candidate relative to the original answer, compute within-context real preference m, two null-corrected preferences gb/gs, mean contrast e=(gb+gs)/2 and disagreement u=abs(gb-gs)/2. An untrained heuristic weight w=abs(e)/(abs(e)+u+1e-12) attenuates unstable contrast. It is not calibrated reliability.

Locked exploratory variants: shared-context mean/median preference; fixed confidence-plus-contrast; disagreement-weighted contrast; weighted contrast restricted to positive mean real preference; leave-producer-out preference; leave-producer-out weighted preference; and a joint-view critic. Duplicate image views are removed from aggregates. Missing information in another view is not proof that an answer is wrong.

The joint critic starts with V7's strongest-confidence answer. If a distinct paired view exists and the winner did not originate from that joint view, compare it against the joint view's preferred generated hypothesis in the SAME joint context. Override only if the rival has positive real preference and positive preference gain against both corruptions. Joint crops have lower local detail, so even this test is not a guaranteed information-superset or correctness test. It is an asymmetric intervention heuristic, related to prior conservative refinement and contrastive guidance, not an originality claim.

All eight rules run on both already unblinded dev81/dev501. Standard MMF scoring stays separate; uncertainty is exploratory image-cluster bootstrap. A useful research combination must beat the strongest simple controls, not only the original. Any selected candidate requires freezing and a truly disjoint evaluation before recommendation. All V7 outcomes remain unchanged and visible.
