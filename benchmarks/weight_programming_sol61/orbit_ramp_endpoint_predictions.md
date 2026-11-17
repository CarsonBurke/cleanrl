# Frozen faster orbit continuation

Job 17077 compared two ramps on exploratory resets 613696–613791.
Freeze the 0.028 stage increase, with the same entry and exit as the
fixed reserve tracker. It gained +22.8 [8.8, 39.7] over fixed tracking
on that block and reached 400 consecutive decisions at the top stage
in four episodes.

Use resets 770000–770159 once. Compare the loaded ramp, loaded fixed
reserve controller, and both deterministic concentration-8 source
rules under the same reset seeds, normalization rows, and horizon.
Report paired full-return intervals, sustained tracking at each stage,
and failures below 5000. A higher return than fixed reserve requires a
positive paired interval. The terminal 12.2 nominal solution is a
shooting diagnostic. In branch replay the closed-loop ramp settled at
approximately 11.89 return per step.
