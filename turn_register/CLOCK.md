# Can the current display reveal whether lead is appropriate?

The identical 1.5 s motion lead degraded all four 5-building controls,
so investigate a shared adaptation rule rather than a building-specific
override. Keep both source displays (research cautious and additional-site
residual), and compare in both groups at the same marker timestamps. An
incremental method branches only on past observations, not the population.

At each tick compute 1.5 s displacement of display and IMU. On an up-to-30 s
history on this level, subtract the mean and compare complex correlation
magnitudes at lags 0 to 3 s, permitting a constant sensor rotation. Use
the strongest positive lag only if it improves on zero lag, looks coherent
and includes sufficient non-constant movement. Use a smoothed version of
that confidence to gate the previously defined aligned-by-motion offset.
Test an additional speed correlation ablation with the same rules. Baseline
where no late motion is measured. Preserve all time indices, floor changes,
masks and speed caps. Prefix checks first. No performance claims for new
sites, other receiver settings or a deployed mobile application.
