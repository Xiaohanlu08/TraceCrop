# Larger frozen validation: 1001 questions / 648 images

The same V4 policy was evaluated without parameter changes on another disjoint official TextVQA-val subset. Seed20261219 selected whole image groups until at least1000 questions. All648 images have ZIP CRC/dimension/SHA verification and zero content-hash overlap with1145 prior images. This is a held-out subset, not the full benchmark.

| Frozen policy | VQA | Difference from original (pp) |
|---|---:|---:|
| Native256 Direct, reporting control | 71.3187 | -5.7343 |
| Original ViCrop | 77.0529 | — |
| Cache-fixed V4 | **80.3297** | **+3.2767** |
| Simple fixed3N full-image reader | 80.6793 | +3.6264 |

The two prespecified contrasts use image-cluster bootstrap with5000 resamples and two-comparison family correction (97.5% individual intervals):

- **V4 minus original: +3.2767 pp, interval [+0.8151,+5.7350].** This repeats the positive direction on a larger independent set, after the earlier501 result of+4.9301pp.
- V4 minus simple full-image reader: -0.3497pp, interval[-2.5123,+1.8507]. Superiority over the simpler method is not established.

No partial scores were read for stopping or selection. All1001 IDs were assembled exactly once, with verified question text and image content. Five inference fragments share identical frozen configuration/code/model provenance, followed by independent scoring. Both inference stages completed with zero failures. Paired soft scores versus original increased on96 questions, decreased on61 and were unchanged on844; zero-to-positive81, positive-to-zero44.

## Cost and interpretation

Mean cumulative visual prefill tokens: V4 682.5774 versus original781.4376 (12.65% fewer). Forward calls:5.7722 versus5.8402. Method wall times:1.5856s versus1.1774s (34.67% slower). Timings include trace writes and exclude shared native sizing; concurrency and fixed method order limit latency interpretation. The development LLM attention-work audit already shows why fewer visual tokens do not imply equal total compute.

One-second GPU monitoring sampled maximum process memory12538MiB for the combined original/V4 workers and12914MiB for simple-budget workers. These include CUDA/allocator reserve and are lower bounds on instantaneous peaks, not method-specific torch peak allocations.

The practical finding is an accuracy improvement over original ViCrop through training-free visual budget reallocation. The cache/crop policy has not beaten the simple high-resolution control, and blank-crop development diagnostics do not support a localization claim. Preserve that simpler method as a strong baseline in subsequent research; do not call the present result a new visual-chain-of-thought mechanism.

Raw predictions, independent scores, both contrasts, complete fragment assembly/isolation proofs, artifact hashes, timing scope and sampled-memory summaries are in `final_v4_cache/` and `final_v4_budget/`. Frozen final configuration SHA256:89ffd9261a169221f5d2771af60f6e45a3b375ff43728a63ce96f87567dc7825. Parent policy SHA256:38d10f30a57abef125d2f3fee3dbb4a416ef31fadc433b59ff6c04ff09efcc6a.

Native256 Direct was added separately as a posthoc reporting control required by the project brief. Its VQA is71.3187; V4's descriptive difference from it is+9.0110pp. This addition changes neither frozen primary comparison nor any existing prediction. Its actual input IDs were verified to contain exactly the same native visual-token count as the original baseline's native view. All1502 Direct controls across501+1001 questions passed input-count and unchanged-primary checks; results and source isolation proofs are in `native_direct_controls/`.

After all runs, both weight shards and all pinned configuration/tokenizer files were rehashed against the official revision and remained unchanged. All three downloaded raw archives, five independent artifact inventories and both attention-work reconstructions passed local verification; see `POSTRUN_VERIFICATION.json`.
