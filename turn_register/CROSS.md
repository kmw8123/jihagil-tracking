# Independent geometry correction of the joint floor branch

Registered paths improved markers along surveyed routes, while radio fusion
and an alternative floor improved overall to 492 markers. Before looking at
joint scores, keep the new floor, missing schedule and speed bound fixed.
Use the existing heading screen as the motion prior and re-anchor it towards
the joint radio screen. Compare an unmodified radio stream as "previous",
a smoothed version without map correction ("slow"), the half blend between
radio and curve registration ("half"), the primary half blend with the
time-ordered registration ("ordered"), moving only by the weighted shape
residual ("residual"), and attaching only the new floor to the trajectory
matched view ("map"). All geometry votes are computed separately on the
original floor stream. Discard them during a floor disagreement. For any
method use identical rules across sites. Compare against the existing
radio screen, the earlier heading and map results and partition by chord
distance from the last marker. All 607 points are the same development set.
This experiment is a post hoc attempt; no independent trial is opened.
