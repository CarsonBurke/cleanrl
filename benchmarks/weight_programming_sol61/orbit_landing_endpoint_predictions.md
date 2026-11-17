# Frozen landing-gate endpoint

Freeze the one-step landing model from 66 observed source states and the
exploratory gate tested in job 17097. It adds an entry at phase five when
current RMS is below 0.30, correction effort is below 0.28, and predicted
phase-zero RMS is below 0.17. Existing entries and all subsequent feedback
remain unchanged. Job 17097 gained +134 [52, 224] over the two-phase controller
on 128 exploratory resets.

Use untouched resets 790000–790159. Report paired full-episode return versus
both deterministic source rules and the loaded two-phase controller. Record
forward progress, action cost, failures, and the number of top-stage streaks
of at least 400 decisions. Require a positive paired interval against the
two-phase controller before promoting the wider gate.
