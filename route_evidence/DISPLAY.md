# Frozen display arms

Primary comparison: protected versus a half generic / half local ranker, fitted
against the 25 training surveys. Two controls use the same controller with one
ranker at a time. The generic score supplies one of the local features.
The ranker uses 31 cell features plus 25 summaries of competing scores and
motion-aligned agreement in the last 3, 8 and 16 seconds. Fit squared error
to 60% joint 5 m, 25% joint 3 m, 15% smooth horizontal error (4 m Gaussian),
only at matching floor. Give each marker a total weight of 1, .60, .35, .15
for its most recent frame or 1, 2 or 4 older frames projected to the label by
observed motion, if usable. Divide by eligible cells. The comparison per
held site in training uses only the most recent frame, including unavailable
and wrong floors in the denominator. The local signal atlas for each query
still requires other routes in that site.

Compare candidates against the current display and competitors more than
6 m away. Require support at >=3 of 4 seconds within 3.5 m after motion,
strength >=.46, and a .10 advantage over local support for the display.
Only move with a positive margin over distant alternatives, and no earlier
than 6 seconds after a layer reset. Limit proposal offset to 7 m and follow
at 70%, halve the remaining gap approximately every second. Decay shifts
when evidence expires. On floor changes reset evidence. Cap screen speed
at 1.5 m per half second, preserve missing updates. Check prefix equivalence
before scoring. A more reactive control takes only two supporting seconds
with .35 strength and .05 advantage. Do not choose per-building arms or
feed the result back into floor estimation. Development replays only.
