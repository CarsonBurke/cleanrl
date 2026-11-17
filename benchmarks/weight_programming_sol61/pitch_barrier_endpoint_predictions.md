# Frozen pitch barrier endpoint

Job 17067 selected authority 1.0 and risk threshold 0.70. It changed four
of 96 full-reset returns relative to source mean. The main change was
seed 613099, from 2250 to 8191. This is evidence for a possible recovery
mechanism. It does not establish the population effect, and the controller
did not recover five previously selected failing states from the launch
endpoint.

Test resets 750000–750159, matched to both deterministic concentration-8
source rules. The intervention should be sparse and preserve returns
exactly for episodes where it never acts. Report every changed episode,
failure counts below 5000, paired intervals, and graph replay cost. Require
positive paired 95% intervals against both deterministic rules for a
whole-episode gain claim. If source mean has no low-return episode, the
endpoint gives limited evidence about the hypothesized rescue mechanism.
