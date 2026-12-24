# Causal displacement under sustained motion

The unrestricted lead reduced some along-track lag but increased reversals
and cross-track error. Use the same frozen residual baseline. Apply the lead
only when motion is sustained. Do not carry drift through changed levels or
blank fixes. Test agreement over 3 s of prior IMU and display motion, a
screen-free direction coherence control in the added offset, and a variant
with 6 s post-reset dead time and a bounded heading controller. The primary
paced arm uses this dead time and independent coherence in each stream;
a milder version applies half the offset. Use the same thresholds throughout.
No marker coordinates, query route, building identity or label time in inference.
Use the same paired test harness on development outputs including every missing fix.
Check both consecutive and 2 s reversal counts. Keep earlier comparisons unchanged.
