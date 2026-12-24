# Evaluate with locked outputs

Compare the unchanged screen, a newest-evidence decision, the 16-step temporal
network (primary) and a higher threshold of that network. No new score-based
rules per receiver or site. The same 13 proposals and decision controller are
used for the primary and latest arms. Require gain > 0.15 and two of the last
three forecasts agreeing within 3.5 m after motion compensation; for cautious,
use >0.30, 3 of 4 within 3 m. Retain a supported reference for up to 2 seconds
and decay unsupported changes. Add at most 0.85 m of correction on a 0.5 s
tick and cap displayed movement to 1.5 m per tick including drift recovery.

Use the existing four 63-walk screens, plus the 9 extra walks replayed with
the previous 'trace' level recovery (451/607). IPIN17 retains the original
lattice for independent comparison; when its level disagrees do not reuse it.
The floor, start, and all missing frames must stay unchanged. Check every
trajectory against a prefix without its second half. File hashes are sealed
before reading the measured post-start development labels.
