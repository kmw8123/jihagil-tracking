# Protect horizontal tracking through a floor handover

Diagnostic proposed after seeing 21/39 first-after-change joint hits drop to
16/39 when the newly estimated floor drives the graph. Use the already frozen
online levels and original horizontal track for the first 6 s after the display
changes floor or tracking resumes. This covers the short sensor history reset.
Ramp to the replacement as a new 12 s lattice window fills. Clamp motion from
the actual last display and preserve all blanks. Never look at the time of a
reference mark, the next floor, or the length of an upcoming segment. No grace
period at the initial known location. Compare both graph + features and the
same plus temporal adjustment, with and without this rule. Hold all floors
constant. Report all development scores including any regressions. This
post-hoc study does not constitute fresh validation.

Also carry the cautious policy from the five main buildings into the refreshed
IPIN17 grid without any new thresholds, both on its own and with the same
handover rule. The input floor and sensor budget still vary between cohorts.
Verify regeneration against the locked primary 16-step forecast before scoring.
