# The first agent: two independent drafts, compared

**A design under discussion, not a result. Nothing is built.** Astra and I each wrote a page without seeing the other's. It waits on a belief that is honest about acts, which no fit has yet been on HalfCheetah's rough turns.

## Where both agree

- The return to the end of the one life is the only objective. No bonus, noise, schedule or sampled body.
- One learnt model of the body holds the belief: ordinary network weights, with an unknown scale for each neuron, and a mean and covariance written by each row as evidence.
- One critic and one actor, both reading that belief, learnt from real rows only. Later learning is inside the return, because the next turn is read with the next belief.
- A critic that knows only the lived path can't tell apart bodies that agree on it. So the worth of an untried act has to come through the belief.

## Where they differ

| | Astra | Lead |
|---|---|---|
| Critic reads | the mean weights and a learnt projection B P B^T of the whole covariance | the told next move and its spread *for this act at this place*, and the few numbers of the scale posterior |
| Actor | exact maximum of a Q quadratic in the act, over the whole act box | climbs Q in the act |
| Memory | k directions kept, those the critic reads kept first | readout exact, incoming weights rewritten now and then |

## What I take from each

- **Reading: local.** One life gives a single path of the mean weights and of B P B^T. A function of them can't be learnt from one path, whatever its form. The spread for an act at a place differs over thousands of places and acts within the same life, which is the coverage the transfer theorem needs. The price is that it can't show what a row would teach about other places. No bound is known for that loss.
- **Actor: the maximum over the whole box** (Astra). It is exact for a quadratic and also finds far acts. A quadratic Q can't show two separate good acts.
- **Memory: keep first what the critic reads** (Astra). Dropping a direction only widens the belief, so forgetting never makes it falsely sure.

## The failure to look for first

Over a life the spread falls while skill rises. A critic reading the spread may learn "unsure means poor" and turn the agent away from trying. Both designs have this. Turns left as an input does not cure it, since age and skill move together too. What separates them is comparing acts and places *of the same age* that differ in spread. On lived rows: does the critic's slope in the spread agree with the return differences between such rows? If it doesn't, the credit must go through the later change in the agent's own acts instead.

Astra's checks, all on lived rows: the row just written must be foretold with no miss and no spread; the full and the shortened memory must be compared on the same later rows; and value surprises must be regressed on the acts, with the rank of that regression reported, since rank zero means blind.

## Without a bound today

The tangent (Gauss-Newton) write of a nonlinear net; the local reading; one update a row for a nonlinear critic; a quadratic Q.
