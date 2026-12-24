# Frozen training and replay design

Use recent kinematic consistency, separation and the augmented graph's concentration
only, with no building or receiver identifiers, coordinates, marker clock or destination.
Keep two proxies for research use and one weaker mobile proxy in proportions 2:1:1.
Score only measured non-start markers with correct estimated floor and fresh display.
The target is the augmented track's utility minus the incumbent's where utility is
0.65 times the 5 m hit, 0.25 times the 3 m hit and 0.1 times a Gaussian of width 4 m.
Predict the difference directly with 76 histogram boosting trees. Validate predictions
holding out each building's training set from fitting the gate. This does not hold a
building out of its local survey.

Compare the unchanged baseline, unconditional follow with a reversal brake,
a continuous gate, and a conservative hysteretic gate (primary). Use identical
rules for the five development sites and the other three with the previously fixed
barometric correction shared by all arms. Keep altitude from the incumbent.
Save outputs before grading and test prefix invariance of every walk.
Do not refit on these scores.
