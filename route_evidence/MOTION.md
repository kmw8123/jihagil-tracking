# Feed-forward motion for kernel position updates

Run a separate, exploratory follow-up to the 607-marker kernel ridge development
results. Keep all training, estimates and floors unchanged. Instead of following
a change in the offset directly, update the position by the base step, then
apply 42% of the innovation to the fused target, subject to an orientation
penalty. The primary "heading" caps the correction to 75% of the base movement
(up to .55 m). At rest a .05 m correction allowance remains, so evaluate total
distance while the base is nearly static too. Limit reversals with a positive
turning deadband: if following the result turns over 120 degrees but the
base would continue, continue along the base step. A second "coast" control
uses the same gain with a .55 m cap but no orientation limit. A third
"momentum" uses a damped innovation velocity (50% previous, 25% current error,
.55 m cap) and the same heading rule. Reset on a floor change or missing fix.

Compare 3 m and 5 m, the first observation after a change of level, 90th
percentile, route-wise paired interval and both consecutive and delayed
reversals. Count travelled distance and path travelled while the previous
estimator took steps no longer than .1 m. These are display diagnostics only:
the device can actually move during this period. Reconstruct baseline and
kernel control before grading. Development only, do not switch defaults.
