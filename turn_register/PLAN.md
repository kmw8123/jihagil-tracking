# Can the shape of a walk correct route ambiguity?

Repeat only the already-open IPIN 2017 development recordings. Local maps,
step calibration and corridor shapes may use only the 25 official training
surveys. Track all nine development walks in both directions of the available
maps without ever exposing the intended path, destination, remaining length
of the query or a post-start label. The input is the pre-existing kernel screen
with the heading constraint (481 joint hits, 110 consecutive reversals), a motion
vector on each half second and a sensor availability flag. Preserve missing
estimates, the starting fix, the screen's floor and the speed limit. Recheck
the kernel-only screen (483 hits and 594 reversals). These are repeated
development results. No newly opened test data.

Estimate a geometric match of the previous several metres to same-floor
survey segments. Align the trace in distance rather than time. Permit a small
scale difference and a free yaw with a soft heading prior, without matching
to the query's end point. Use the old screen as an uncertain prior. Limit
changes when observations are too short, older than a floor change or matched
to two distinct corridors. Compare controls with and without turns against
the same original heading screen. Include all 607 observations, first after
a level change, already surveyed reverse routes and remaining routes. Count
direct and delayed reversals. Store raw inputs and display outputs locally.
Verify a truncated input reproduces its prefix, freeze before scoring.
Do not treat measured links as surveyed walls, walkability or service maps.
