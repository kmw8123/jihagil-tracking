# Distance and shape model

Estimate the chord to arc-length ratio using actual adjacent training markers
on a single level, 1.5 to 40 metres apart. Fit a robust ridge with eight
features and per-walk normalization. Exclude the whole marker sequence and
its reversal for diagnostics. A learned factor corrects integrated distance;
it does not supervise which path to choose at replay time. Limit scale to
[.62,1.35]. There is no query marker clock at inference, so apply the learned
factor over the trailing 8 seconds of motion. Construct oriented paths from
the straight chords of each unique uninterrupted same-floor sequence in
training, sampled no farther apart than .8 m in either direction. A link is a
reference for matching only. Do not infer walls, intermediate floor links,
or traversability from straight segments. No building or user ID in the fit.
