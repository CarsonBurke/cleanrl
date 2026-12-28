# How fast can the actuator frame turn?

**By hand.** In the rotating example of [AstraBoxWrite.md](AstraBoxWrite.md), the signed square root has a sharp threshold. If the angular steps are O(t^(−β)), finite total command loss is guaranteed exactly for β>5/6. At β=5/6 a fixed sequence gives logarithmic loss. The example with angles log(t+1) is on the finite-loss side.

There is a separate obstruction for any deterministic causal rule that leaves the weights unchanged whenever the command is optimal. For each such rule there is a fixed sequence of rotations with infinite loss and finite sums of every power greater than one of the comparator movements. This includes the square root.

## 1. Setting and sharp orders

At turn t≥0 let J_t be a planar rotation, z_t the weights, v_t=J_t z_t and a_t=Π(v_t) the coordinatewise clip of v_t to [−1,1]². The score, optimum and gap are

    Q(a) = 2 𝟙·a − |a|²/2,        𝟙 = (1,1),        a* = 𝟙,
    D_t = 𝟙−a_t,                   m_t = Q(𝟙)−Q(a_t) = ∑_i (D_{t,i}+D_{t,i}²/2).

These are online command gaps. The frames are unsteered. To realize the scores as action values up to an additive constant, use a writer that records the intended command and its score read. A one-turn intervention on the issued command then leaves all inputs to future writes unchanged.

The signed square root here has only nonnegative components. Take z₀=0 and

    g_{t,i} = √(2D_{t,i}+D_{t,i}²),       z_{t+1} = z_t + J_tᵀ g_t,
    m_t = |g_t|²/2.

Put R_t=J_{t+1}J_tᵀ and h_t=‖R_t−I‖op. For a relative rotation of principal angle θ, h_t=2 sin(|θ|/2). The canonical comparator u_t=2J_tᵀ𝟙 moves by exactly 2√2 h_t. Suppose h_t≤C(t+1)^(−β) for some finite C and β>0.

Write M(T)=∑_{0≤t<T} m_t and B(T)=∑_{t≥T} m_t. Each entry below is an asymptotic upper bound up to constants for every fixed sequence satisfying that envelope. For every β there is a fixed sequence attaining the indicated order up to positive constants. In the finite-loss cases the table gives the remaining tail.

| Exponent | Quantity | Sharp order |
|---|---|---|
| 0<β≤1/2 | M(T) | T |
| 1/2<β<5/6 | M(T) | T^(5/2−3β) |
| β=5/6 | M(T) | log T |
| 5/6<β<1 | B(T) | T^(5/2−3β) |
| β=1 | B(T) | (log T)^(3/2)/√T |
| 1<β≤2 | B(T) | T^(1−3β/2) |
| β>2 | B(T) | T^(2−2β) |

For β>2 the onset of the last bound can depend on the sequence. Uniformly for each fixed C the tail is O(T^(−β)) in that case, and this uniform order is sharp already at C=1. The matching examples in Section 3 use only positive rotations. The upper bounds allow arbitrary changes of sign.

## 2. How much can leak through a moving face?

Let P_t=J_t z_{t+1}=v_t+g_t be the raw output just after writing in the current frame. The movement of that frame contributes e_t=(R_t−I)P_t, so

    v_{t+1} = P_t+e_t,                P_{t+1} = P_t+e_t+g_{t+1}.

First, |P_t|=O(1+∑_{j<t} h_j). Indeed with comparator w_t=3J_tᵀ𝟙, the drop in |z−w_t|² at fixed w_t is

    ∑_i [2(3−v_{t,i})g_{t,i}−g_{t,i}²] ≥ (4−√8) ∑_i g_{t,i}.

Each moving coordinate has v_{t,i}<1 and 0<g_{t,i}≤√8. Thus the distance to the comparator can increase only by its movement, which is 3√2 h_t. The triangle inequality gives the claim.

For β>1/2 the resulting bound |e_t|≤h_t|P_t| tends to zero. Eventually P_t≥𝟙 coordinatewise. To see this, take all subsequent |e_t|<1. A coordinate with pre-write value below −1 gains √8 on that row, so it cannot stay below −1 indefinitely. Once the pre-write value is at least −1, the post-write value is at least 1 by g_i≥D_i. This condition then persists. For fixed C and β the norm bound at the start of this argument gives a uniform bound on the number of rows needed.

On a late block N≤t<2N put b_N=max |e_t| and A_N=∑ |e_t| on the block. Each D_{t+1,i}≤|e_t|, so g_{t+1,i}≤2√b_N. For each coordinate the sum of all its writes **except the last positive one** on this block is at most A_N. Indeed if the last positive write follows disturbance e_j, then

    1 > v_{j+1,i} = P_{N,i} + ∑_{t=N}^j e_{t,i} + ∑_{t=N}^{j−1} g_{t+1,i},

and P_{N,i}≥1. An empty list costs zero. Multiplying by the maximum write and charging the last squared write separately gives

    ∑_{t=N}^{2N−1} m_{t+1} = O(A_N √b_N + b_N).                            (1)

Since A_N≤N b_N, the bounds on |P_t| give the following estimates.

| Range | b_N is at most of order | Block loss is at most of order |
|---|---|---|
| 1/2<β<1 | N^(1−2β) | N^(5/2−3β) |
| β=1 | (log N)/N | (log N)^(3/2)/√N |
| β>1 | N^(−β) | N^(1−3β/2)+N^(−β) |

Sum over dyadic blocks toward the past for growing totals and toward infinity for decreasing tails. At β=5/6 each block costs O(1). For β≤1/2 the per-turn loss is bounded on the box.

When β>2, a coordinate writing only finitely often is eventually silent. For a coordinate writing infinitely often, take j arbitrarily late with g_{j+1,i}>0 in the preceding inequality. It gives ∑_{t≥N} g_{t+1,i}≤∑_{t≥N}|e_t|. Consequently on each fixed sequence the tail of the squared writes is O((∑_{t≥N}|e_t|)²)=O(N^(2−2β)). This improves (1) after the last writes of the coordinates that fall silent.

The dependence on the sequence is real. Here P₀=(√3,√3). Rotate once until the first coordinate is exactly 1 and the second is √5. Hold the frame through turn T−1, then rotate by T^(−β) for turn T and stop rotating. The inward miss at T is asymptotic to √5 T^(−β). These sequences all satisfy the envelope with C=1. Thus the uniform tail order from (1) cannot be improved for β>2.

## 3. Fixed rotations attaining the bounds

Use one nonzero loss per block. Number these events k=0,1,… at times t_k, with t₀=0. Put d₀=1 and prescribe positive first-coordinate misses d_k≤1/4 for k≥1. Define

    r_k = √(d_k²+2d_k)−d_k,             X_k = 1+r_k,          Y₀=√3.

The post-write vector at event k will be (X_k,Y_k). This is true at time zero since X₀=√3. Choose a positive integer n_k≤1+r_k/d_{k+1}. In n_k successive rotations decrease the first coordinate by exactly

    ρ_k = (r_k+d_{k+1})/n_k

per rotation, increasing the second coordinate along the circle of fixed radius. For radius H, a step from x to x−ρ_k takes angle arccos((x−ρ_k)/H)−arccos(x/H). Because ρ_k≥d_{k+1}, every intermediate first coordinate is at least 1. The second coordinate stays above 1. Hence all intervening writes are zero. At t_{k+1}=t_k+n_k the first coordinate is 1−d_{k+1} and the square root returns it to X_{k+1}. The exact recurrence is

    Y_{k+1}²−Y_k² = (1+r_k)²−(1−d_{k+1})².

This defines the entire sequence from numbers alone. At events k≥1 the loss is d_k+d_k²/2, with no other losses after time zero.

Write ≍ for two-sided bounds by positive constants. With the nonincreasing d_k below, r_k≍√d_k and Y_{k+1}²−Y_k²≍√d_k. Every angle in the block lies between ρ_k/Y_{k+1} and ρ_k/Y_k since the derivative of the first coordinate with angle is minus the second. The ratio Y_{k+1}/Y_k is bounded, so h_t≍ρ_k/Y_k throughout the block.

Unless specified otherwise choose n_k=1+floor(r_k/d_{k+1}). The consecutive d_k have bounded ratios in these examples, so this choice gives n_k≍1/√d_k and ρ_k≍d_k. Take a fixed 0<c≤1/4.

**Steps through the threshold.** For d_k=c k^(−p) with 0≤p<2 and k≥1, summing the recurrences gives

    Y_k ≍ k^(1/2−p/4),       t_k ≍ k^(1+p/2),       h_t ≍ k^(−1/2−3p/4)
    for t_k≤t<t_{k+1},       β = (2+3p)/(4+2p).

Thus β ranges from 1/2 to 1, excluding 1. At p=1 the loss through event k grows as log k, giving β=5/6. For p<1 the cumulative loss has order k^(1−p). For p>1 the remaining tail has that order. In both cases the exponent in elapsed turns is (1−p)/(1+p/2)=5/2−3β. The constant-miss case p=0 also belongs to every weaker envelope β<1/2.

**Steps of order 1/t.** Take d_k=c log²(k+1)/k² for k≥1. Now Y_k≍log k, t_k≍k²/log k and h_t≍(log k)/k²≍1/t. The tail after event k is of order log² k/k, giving (log T)^(3/2)/√T. This is an example at the same angular scale as the logarithmic rotation. It need not have the same losses turn by turn.

**Summable angular steps.** For d_k=c k^(−p) with p>2, Y_k is bounded above and below by positive constants. Then h_t≍k^(−p) and t_k≍k^(1+p/2), giving β=2p/(2+p) between 1 and 2. The tail exponent becomes (1−p)/(1+p/2)=1−3β/2. At β=2 use d_k=c 4^(−k), so n_k≍2^k, t_k≍2^k and the tail is of order T^(−2).

Finally for β>2 take d_k=c 2^(−2k(β−1)) and n_k=2^k for all sufficiently large k. This is allowed because r_k/d_{k+1} grows as 2^(k(β−1)). Here Y_k stays bounded, t_k≍2^k, ρ_k≍2^(−kβ) and the tail has order T^(2−2β). Throughout these constructions consecutive event times have bounded ratio for k≥1, and consecutive event losses are comparable. The orders therefore hold at intervening times too.

## 4. What no rule that stops at the optimum can guarantee

Fix **any** deterministic causal writer of finite weights with the following property on every history in this setting.

    If Π(J_t z_t)=𝟙 then z_{t+1}=z_t.

It may use the past, the clock, arbitrary internal memory, the current frame and the exact current score shape or slope. It may change its memory at a best command. The issued command is always Π(J_t z_t). The writer has no access to later frames or any quantity revealing them, including a future-dependent additive offset of the score.

For every such writer and initial weight there exists a single fixed infinite sequence of rotations for which

    ∑_t |u_{t+1}−u_t|^p < ∞ for every p>1 simultaneously,      ∑_t m_t = ∞.   (2)

The sequence may depend on the writer. There is no single sequence asserted to defeat all writers. The argument concerns deterministic causal writers and makes no claim about random writes against an independently fixed sequence.

Start with J₀=I. At block k≥1 put d=1/(4k) and let (x,y) be the previous post-write vector in its frame. Specify the next frames by three cases.

* If either coordinate is at most 1−d, keep the frame for one more row. That row loses at least d.
* Otherwise, if some coordinate is below 1, turn to decrease that coordinate to 1−d and increase the other. This takes angle at most 2d, since the other coordinate starts above 1/2 and increases. The new row loses at least d.
* If both coordinates are at least 1, turn to decrease x to 1 while increasing y. Divide this arc of length at most π/2 in angle into 2^k equal rotations. Every intermediate command is best, so the weights remain fixed throughout the arc. Then rotate to x=1−d in a final angle at most d. This last row loses at least d.

In the second case the turn can have either sign. No assumption on the size or direction of the subsequent weight change is needed. The block contributes at most a constant depending on p times 2^(−k(p−1))+k^(−p) to the power sum in (2). The losses dominate a harmonic series. Because the writer is deterministic and causal, each finite prefix specifies its final weights before any further frames are specified. The induction therefore defines a fixed sequence for that writer, with no dependence on a later intervention on the issued commands.

**A stronger form.** For any prescribed nonnegative charge ω with ω(0)=0 and ω(r)=o(r) as r decreases to zero, the sequence can also satisfy ∑ ω(|u_{t+1}−u_t|)<∞. At level j choose 0<d_j≤min(1/4,2^(−j)) so small that ω(r)≤2^(−j)d_j for every 0≤r≤6d_j. Repeat blocks with d=d_j exactly ⌈1/d_j⌉ times. The short final turn moves u by at most 4√2 d_j, and each level costs at least one unit of loss. Subdivide any arc of best commands into at least 2^k pieces in block k, taking enough equal pieces that its total ω charge is at most 2^(−k). This is possible by ω(r)=o(r) and the bounded length of the arc. The short turns at level j contribute O(2^(−j)) to the charge and O_p(d_j^(p−1)) to each power sum. Both series converge.

For contrast, the raw target update in this example sets the post-write vector to 2𝟙 on every turn. Whenever h_t→0 both coordinates eventually stay clipped correctly, including on the sequences in (2). That update can change the weights on a best command. The signed square root does stop there, yet it has finite total loss on every sequence with β>5/6. The pointwise rate condition and the sums of powers of comparator movement give different information.

## Repairs from the independent check

The rate table and the matching tapes rederive. The order of choices is right: the writer first, then a tape built for it. The sums converge for every p>1, not for p=1.

**Separate weights per joint.** The rotations above need weights shared between the joints. With separate weights they don't defeat every such writer: "after a miss, set z=J/|J|²" stops at best commands and lost 3.6 in 100,000 turns at turns of t^(−0.6), where the root lost 11,668. The impossibility returns if the features may also change length. For one joint with its own two weights, let J vary in length between 2/3 and 1, with score 2a−a²/2 and comparator 2J/|J|². In block k, with d=1/(4k):

1. Move J straight outward to length 1 in at least 2^k small pieces, whatever the writer does meanwhile.
2. If Jz ≤ 1−d, hold J for one row.
3. If 1−d < Jz < 1, step J along −z until Jz=1−d.
4. If Jz ≥ 1, turn J on the unit circle in at least 2^k pieces until Jz=1. The weights cannot change on the way. Then step along −z to 1−d.

The last step moves J by at most 4d/3 and that row loses at least d. So the loss is infinite while every power sum with p>1 is finite. The scale fit with dropped votes is caught too: while λ=0, turn J until Jw is about to change sign, then step just past it. That doesn't contradict its bound, because no fixed u serves such a tape.
