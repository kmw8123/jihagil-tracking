# Check transfer when a surveyed path is missing

The primary match gained 12 markers where a full reverse route had been
seen and lost eight elsewhere. The second cohort also differs in terrain and
sensors. Do not pass site, route overlap or a label to the follow-up.

As a new sensor-only correction, align the most recent 24 s or 22 m of
inertial displacements to the competing screen estimates by robust
regularized complex least squares. Permit local yaw and scale, downweight
older observations, bound the drift correction and preserve turns. Compare
a fixed yaw/scale and a fitted transform ("regress").

For the existing shape match, gate the correction by recent map coverage.
Test the last 18 metres against the already selected floor map; require a
history of at least 9 metres and spatial support for its samples near past
survey points. Include past visibility and number of confirming sensors.
Do not reset image motion at the onset of a new correction. Test gate-only
("support"), and allowing the fitted motion to take over when map support
is weak ("hybrid", primary). Do not change the anchor's floor, start or
missing states. Use the same kernel heading baseline and trajectory cap.
Freeze outputs before evaluating the same 607 observations. These results
are exploratory and follow a first comparison on the same set.
