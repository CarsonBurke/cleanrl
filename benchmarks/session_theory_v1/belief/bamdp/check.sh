#!/usr/bin/env bash
# Compile the files here in order against the isolated Lean install, after the two Gaussian files they instantiate.
# The last file ends in #print axioms. An argument compiles just that file. Never builds Mathlib.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=${LEAN_SESSION_HOME:-$HOME/.cache/lean-session-theory}
export ELAN_HOME=$base/elan PATH=$base/elan/bin:$PATH
out=$base/bamdp_olean; mkdir -p "$out"; cd "$base/proj"
LEAN_PATH=$(lake env printenv LEAN_PATH):$out; export LEAN_PATH
if [ $# -eq 0 ]; then
  for f in Kda Gauss; do lean -R "$here/.." -o "$out/$f.olean" "$here/../$f.lean"; done
  set -- BamdpControl BamdpOptimal BamdpBelief BamdpFinal BamdpDiscounted BamdpGauss BamdpReplan BamdpReplanApprox BamdpRate BamdpSharp BamdpPolylog BamdpWorld BamdpShaping BamdpLossy BamdpEpisodic BamdpEpisodicGauss BamdpFixedPrior BamdpLower BamdpProbe BamdpBalance BamdpTape BamdpRatio BamdpShare BamdpTight BamdpCombined BamdpCover BamdpFeature BamdpPath BamdpTarget BamdpEpisodicCombined BamdpNear BamdpPlan BamdpDesign BamdpLocal BamdpTargetSharp BamdpBeliefOnly BamdpBeliefOnlyRate BamdpNearSplit BamdpPlanSearch BamdpCritic BamdpBonusCritic BamdpPractice BamdpPracticeRough BamdpPracticeForecast BamdpPracticeCampaign BamdpPracticeLinked BamdpCampaignLoss BamdpCampaignMedian BamdpCampaignDrift BamdpCampaignInstance BamdpRoughInstance BamdpPracticeSeen BamdpRollout BamdpOwnStream BamdpIncumbent BamdpIncumbentLots BamdpCourse BamdpBegin BamdpKept BamdpLifeList BamdpLifeNoise BamdpLeak BamdpDrift BamdpOneLife BamdpLifeTame BamdpOneLifeChecks BamdpOneLifeNoise BamdpPlans BamdpLibrary BamdpShared BamdpFrozen BamdpValue BamdpRefreeze BamdpEpisodicPolylog BamdpEpisodicLai BamdpLearned
fi
for f; do lean -R "$here" -o "$out/$f.olean" "$here/$f.lean"; done
