# History-conditioned horizontal corrections

Use previous development error analysis as motivation, not as training pairs. Fix
the following before replaying any development tracks.

- Use the 311 IPIN 2018/19/20/22/25 training measurements. Construct paired
  corrections against disjoint session survey screens and the two previous
  route-excluded surveys with and without radio. Use non-start markers with a
  valid same-floor display and matching reference lattice only. The historical
  upstream speed model and site priors are frozen; this is not a full independent
  retraining of all tracker components.
- Candidate set: newest eight, best of three earlier bands, two recent centroids.
  Use 16 one-second candidate snapshots carried to the present by inertial
  displacements. Reset on floor changes / gaps. Exclude coordinates, site,
  building name, clock, route, identity and destination from the network. Fit a
  temporal convolution regressing the change in weighted accuracy vs. retaining
  the screen, plus two auxiliary absolute utilities. Use random seed 714390,
  20 epochs and fixed schedule. Also fit the same final decision objective from
  just the newest evidence, with the same candidates. The latter is a scoring
  ablation; generation of candidates and the underlying grid scores use history.
- Report held-site-out training diagnostics for each model, then refit on all
  five. No tuning on development. Freeze the forecasts without marker access.
  Apply identical rules in five development buildings across receiver budgets,
  and in three IPIN 2017 sites with the frozen reverse-survey horizontal
  display plus a causal radio floor estimate. Compare baseline, latest evidence,
  temporal (primary) and a more cautious policy. Measure 3/5m joint success,
  floor, changes, recoveries, losses, motion reversals and paired route intervals.
  No new test labels. These are repeated development experiments.
