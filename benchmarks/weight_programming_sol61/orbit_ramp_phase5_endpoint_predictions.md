# Frozen two-phase ramp endpoint

On exploratory resets 613920–614015, the wide phase-five entry
(radius 0.225 and effort limit 0.18) gained +158 [80, 250] over the
previous phase-zero ramp. Seventeen episodes tracked the top stage
for 400 consecutive decisions versus seven for phase zero.

Freeze the wider entry and its phase-zero fallback. Keep the existing
orbit bank, ramp rate, exit thresholds, and cooldown. Use untouched
resets 780000–780159, matched to both concentration-8 deterministic
source rules and to the loaded phase-zero ramp. Require a positive
paired interval against phase zero for the added entry to count as
a full-episode improvement. Report forward and control components,
top-stage occupancy and failures below 5000 separately.
