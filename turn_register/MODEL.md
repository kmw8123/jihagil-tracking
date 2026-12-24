# Screen comparisons before scoring

Include every previous display and fixed controls (protected, fused, heading
as previous). Anchor only to empirical same-level segments. Match current
position within 15 m on the heading view. At each point compare the latest
2, 4, 6, 9, 12, 16, 20 and 25 metres of movement, no more than 36 seconds
old, to the shape of the route at scale .82, 1 and 1.20. No history across
a level change or missing frame. Compute the yaw registration by complex
least squares with a soft heading prior. Use a robust residual, recent
display history and present distance to compete between surveyed paths.

Primary arm "shape" uses calibrated distance and constrained yaw. "plain"
uses the same method with raw arc length, "snap" follows the nearest
sample, "fixed" omits yaw adjustment. If there is insufficient history,
do not start a correction. Penalize poor shape or position agreement,
use a pooled centre near the winning pose. Bound the displacement from
the heading view, filter the resulting target with the same heading
controller. No new route-specific policy. Check full/prefix parity before
scoring. Do not pool training chord errors with online evaluation.
