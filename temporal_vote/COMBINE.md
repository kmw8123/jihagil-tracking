# Recompute horizontal evidence at the floor selected online

A separate integration experiment on the same nine IPIN 2017 walks. The observed
floor-only outcomes of the new online level model motivate this comparison.
Use its 461/607 screen with the previous horizontal coordinates as control.
Keep the online floors identical for every arm, including the 13 missing ticks.
Reuse the frozen research models without adjusting weights, thresholds or labels.

1. Redirect the local graph to the online floor. Compare leaving the original
   signal stream alone with regenerating the neural features at each new floor.
2. Rebuild the 1.5 m grid ranker's observations for the predicted level sequence
   from existing surveys, not the path being evaluated. Test time-based correction
   against the unchanged horizontal position and against the refreshed graph.
   The latter combination is primary. Do not select the best screen per walk.
3. Evaluate every arm at all 607 markers and the 39 first markers across levels.
   Include paired changes, the two missing markers and floor activation counts.
   The latest-evidence and cautious controls remain in the standalone study.
