# Follow-up on directional lag (development only)

After observing 49 behind vs 5 ahead errors for the residual controller,
check whether an online extrapolation helps. Chords are a diagnostic,
not the true direction of a person. The ±5 second scoring window in the
diagnostic is NOT an input or a replacement for the actual score.

Use only the residual screen, same-floor clock boundaries, and IMU displacement
at or before the current tick. Estimate the rotation of the IMU coordinate
frame from completed 2 s screen + inertial moves. Treat agreement as
confidence. Compare a display-only projected distance of 1.5 s, raw IMU 1.5 s
and an aligned blend at .5, 1.5 (primary), and 3 s. Reduce the blend on turns
and when previous observed motion conflicts with the screen. Limit shifts to
3 m. Do not add a speed-up to elapsed time, alter floors or skip any markers.
Check ceiling 1.5 m per half second, starting location, missing mask, prefix
parity, direction diagnostics and changes in 3 m coverage and jitter. All
choices are exploratory after the previous 9 development walks.
