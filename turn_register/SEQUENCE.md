# Causal path alignment after observing weak map coverage

The recent-distance gate in transfer.py only tested geometric proximity.
The proposed independent sensor agreement from TRANSFER.md was not implemented
in that experiment: heading and current location share upstream inputs. The
fit uses gyro availability, not an independent count of confirming sensors.
The gate recovered one marker on reversed routes vs shape but lost two in
other buildings. Do not use site, turn labels, survey overlap or query time
at run time. All nine paths here are previously inspected development examples.

Run a new streaming Viterbi comparison. Each state is an oriented position
on one measured training polyline connected to 0–3 preceding samples
on the same ordered survey. At every half second allow rest, movement, or
a fresh start near the existing screen. Accumulate capped screen discrepancy,
motion likelihood and consistency of relative turns with an exponentially
fading history. Never cross an unobserved change of level. Require 12 m
of tracking or equivalent motion before using an alignment. Test
unconditional nearest supported trajectory (chain), selective use of
the trajectory (agreed), selective application of the original shape
correction (gate), and primary agreement of both (consensus). A new
route is allowed at any point for the cost of resetting confidence.
Cross-check the starting display, half-replay, speed, floor, missing estimates.
Audit all measures with the same held-out field grouping code.
Do not switch any default based on this exploratory development comparison.
