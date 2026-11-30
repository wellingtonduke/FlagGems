### PR Category
Model Test / Benchmark

### Type of Change
Experimental performance optimization and documentation

### Description

Archive the 14–18 October stage report and its Protenix inference experiments on Moore Threads MTT S5000 under `experimental_tests/protenix_musa_20261019`. The contribution includes the measured process-local AMP adapter and bias-add/softmax fusion overlays, a BF16 separate-output / FP32 in-place policy, Chinese reports, scalar timing/quality evidence and a standard-library result audit. It does not modify registered FlagGems operators or default dispatch.

Supplementary measurements and quality review continued on 19 October; original record timestamps are preserved.

The final comparison uses 21 tasks × 2 variants × 6 measured full-budget calls, with matched frozen features and GPU within each MUSA task pair. Summed task-median prediction latency falls from 6842.80 s to 4571.26 s (33.20% less time). Twenty tasks pass the engineering quality screen. The original `7bb8` exception is retained alongside three additional seeds; native inference remains the conservative recommendation for that task. The H100 result is an existing same-task reference, not a newly regenerated identical-feature baseline.

### Issue

No linked issue. This is an experimental archive for review in this fork.

### Progress

- [ ] Change is properly reviewed (1 reviewer required, 2 recommended).
- [ ] Change is responded to an issue.
- [ ] Change is fully covered by a UT.

Measured GPU validation predates this archival submission: 647 counted MUSA calls, 160 local ablation scenes, interleaved and multi-seed validation, and 843 labelled quality-tool records. Repeated calls are not independent proteins. No training acceptance or production FlagGems integration is claimed.

Packaging checks: recompute key statistics from archived records; validate 21 primary pairs, frozen feature hashes, source provenance, JSON/CSV and local links; compile Python without importing GPU dependencies; syntax-check the public launcher. The path-configurable public launcher has not been GPU re-benchmarked. No weights, raw features, structures, coordinates, credentials or connection metadata are included.

### Performance

Headline saving: 33.20% of summed per-task median prediction time. Interleaved full-model checks: 5.26%, 22.04%, 20.86%. Four-path 840-token experiment: hybrid reduces time by 20.79% and peak active tensor memory by 32.75%. The archive preserves regressions and quality exceptions and documents the remaining H100 gap.

This contribution was prepared with AI assistance.
