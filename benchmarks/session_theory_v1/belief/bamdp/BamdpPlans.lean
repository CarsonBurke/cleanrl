import BamdpOneLife

/-!
# Plans that change wants: when one want is enough, and what replaces that assumption

`OneLife.bayes` rests on `one_want`: one single want, practised throughout, pays nearly what the best plan does. A plan is any sequence of wants. A plan told the world needs to learn nothing about the world, so it changes wants for one reason only: practice of one want changes what another pays.

**When one want is enough.** `g H a`: pay of an episode of `a` after the record `H`. Own practice never lowers a want's pay (`Rises`).
* `apart`: if what others' practice adds to a want is at most `e`, one want is within `N e` of every plan; with `e = 0` it is the best plan.
* `own_best`: if after `n` episodes of anything no want is paid more than `r` times what the best want is paid after `n` episodes of itself, one want is within `r (1 + log (p N / (r B)))` of every plan, `B` its pay, `p` the largest pay. `stairs_log`: the logarithm is needed. `gains`: if gains add up, `r` is at most the largest gain from another want over that from own practice.
* `prepare_stay`: with `Rises` alone, any plan is within `1 + log (p N / M)` of one that prepares in some way and then stays with one want. `M` is what the second part makes.
* **`prepares_all`: that practice never lowers another want's pay, that gains add up and that skills are kept is not enough.** There every single want makes 0, and a plan with one change makes `N / 4`. No factor holds. What matters is not that others' practice does no harm but that it does not help too much.
So one number decides, `r`, a largest value over all records. Lives that were run can show that it is large. They cannot show that it is small, unless something like added gains is assumed.

**All plans at once, without `one_want`.** If the pay of an episode is linear in features of the learner's state and the want, the best plan of all is found by a recursion, one maximum over the menu for each state and number of episodes left (`best`).
* `plans`, `plans_rate`: one memory, claims summed episode by episode (`hope`). The loss to the best plan of all is that of `LifeList.life_rate`: `2 β √(N e^ℓ (v + X) room)` and `room / ℓ` broken promises. No number of plans or changes is in it. `plans_saved`: without noise, with saved weights, for any learner, with nothing else assumed; one rule for all worlds, and the bound holds for each of its lives. `plans` and `plans_rate` ask for `Delays` (an episode lost costs no more than `c`), which fails for a learner that can be spoilt and has no saved weights.
* `exact_plans`, `surprises`, `surprises_few`, `surprises_rate`: without noise, any finite class of worlds. Believe the world with the best plan among those that fit, until a pay comes that it did not foretell. The loss to the best plan of all is at most `p` for each episode up to the last surprise, and there are at most `d` surprises. `exact_plans` by itself says nothing if the last surprise comes late in life. Only if each comes within `M` episodes is it `p d M`, and that is assumed, not shown. `surprises_late`: what a surprise costs is at most `p`, and beyond that no more than the length of its phase times `c` nor `p` for each episode that is left. So a last one near the end costs little.
* **The rule itself can lose nearly all** (`tests_skipped`). Two worlds, no noise, nothing undone. Preparing for `n` episodes pays in one and never in the other. The rule believes the better world and prepares `n` times, whatever the ties, though one preparation and one use would have told, for a loss of 2. No sharper account of broken promises can remove this. A rule that follows the most hopeful plan does not count what an early test is worth.
* The state must be known, but the record of what was practised is a state, and it is always known. So all that is not known sits in the pay, as a function of the record. `gain_features`: if gains add up, `d = K + K²` for plans with any number of changes. `features_needed`: if an order of `S` wants counts only as a whole, `d ≥ K ^ S`, for pay that is exactly linear; features that come near are not excluded.
  So `d` grows with what the order of practice can matter for, not with the number of changes a plan makes.
* The recursion is as long as the number of states. For added gains the states are the counts, about `N ^ K` of them, and saved weights make the state a set. For many wants the exact maximum is out of reach unless the state is small.

**Orders that are not known** (`S` steps, each one of `K` wants, practised `M` times; pay only after the last).
* *Practice is kept.* `signs_late`, `in_turn`: exactly `K M S` episodes, with a sign after each step or with none at all. `signs_soon`, `stick_done`: exactly `(M + K - 1) S` with a sign after each practice. `order_price`: the same as pay lost to a plan told the order. So a sign is worth something only if it comes within the step.
* *A wrong practice undoes the rest, `M = 1`.* `undone`, `undone_lots`: without signs an agent tests one order in each episode, saved weights or not, and finds a given one in `T` episodes with a chance of at most `T / K ^ S` for some order. `put_back`: if progress shows, saving makes this the kept world, `K S` episodes.
  Without saving, trying one after the other took `S + (K - 1) S (S + 1) / 2` in the worst order (computed).

**What saved weights are worth.**
* `saves_delay`: a wrong episode costs one episode, whatever practice does to the learner. `spoilt`: without saving that fails, and saving can be worth the whole life.
* They do not make one want enough: in `prepares_all` nothing is ever lowered, so there is nothing to put back. They do not find an order without signs (`undone`).
* `blocks`: plans of `H` episodes, each from the same saved state, are wants that stay as they are, so there are no broken promises. The price is the comparison: with the best block from that state again and again, not with the best plan of the life. In `prepares_all` that is a share `H / N` of it (by hand).

**What is left between this and the Bayes optimum, in plain words.** `bayes_plans` is `OneLife.bayes` without `one_want`. That the rule is near the best plan is a hypothesis of it, to be had from `plans`. With noise `Q` and `got` must be the means of what is paid at the choices made, not the pays drawn: a pay drawn may be above every plan's mean, and a noise that belongs to the world would be known to `best`. In that sense: whatever a Bayes-optimal agent does in a world is a plan, and the comparison is with the best of all plans. What carries the claim now is that pay is linear in few known features of what was practised, and that broken promises are few and short. The first is an assumption about the learner, the second about how
long it can hide what it can do. It is not a small one: in `prepares`-like worlds with noise 0.1 the sum of broken promises was 1.6 to 2.4 times what the best plan makes in the whole life, for 2 wants and `N` from 10 to 80, if an episode is charged the most it can pay there (at most 1, jobs 47061 and 47086, 6 lives each; 8 to 14 times in job 46992, which charged up to `N`), though the rule itself made 51 to 76% of the best plan and 3 to 4 times the best want. The learning term alone, for the features of all plans with added gains, is less than the life only from about `N = 2 · 10⁴` for 2 wants, `3 · 10⁵` for 4, `10⁷` for 10
and `2 · 10⁹` for 34 (job 47022). For a life of a thousand episodes and 34 wants the theorem with noise says nothing. The one without noise is not empty, but no learner is without noise.

**HalfCheetah as a test** (recorded lives, seed 1, one run each; returns of the pay policy; nothing new was trained). Practising pay throughout: its evaluations are on average 2 to 3% below its own best so far, so `Rises` is nearly true. Its last level is 1.42 to 1.47 times its mean over 350,000 steps, a logarithm factor of about 1.4.
In the forks at 100,000 steps no practice of anything beat 40,000 steps of pay alone (12,075 and 11,584; the best other arm 11,639): `r` about 1 there. At 350,000 steps the best life that practised pitch and then rolled was at 24,649 (others at 13,794 to 20,422), and those that only practised pay at 14,591 to 16,214: `r` about 1.5 or more. So "own practice is the best practice" is false there, by the way a roll prepares pay.
The mean over the 350,000 steps is only 5% higher (11,984 against 11,412), because the gain comes late; and that is the pay policy's level, not what the life earned, half of which was practice. No life practised a mixture of roll and pay as its one want from the start, so whether some single want would do is not known.

What it does not say.
* `plans` asks that the memory is within `β` widths (`Sure`). That has chance `1 - δ` for normal noise by `LifeList.sure_life`, for choices that are measurable; that is not proved here for this rule. Without noise it holds (`plans_saved`).
* Plans told the world know the noise of the learner too, if that is part of the world. An agent that changes wants because a run was lucky is covered only in that sense.
* `surprises` needs the true world in the class, and pay that repeats exactly. In worlds with a hidden order this rule lost up to 16 episodes where 8 cannot be avoided (`K = 3`, `M = 2`, `S = 2`, job 47022): it does not see that one course of practice tests many orders at once.
* `undone` has `M = 1` and nothing seen before the end. Nothing here speaks of computation.
No claim that anything here is new. For pay that depends on own practice only, that one arm is best when pay rises is known from rising bandits; optimism with few refreshes is standard; the shortest course that contains every order of a kind is a known question, and a de Bruijn sequence reaches `K ^ S + S - 1`.
-/

open Finset
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Plans

/-! ### One want against all plans, in a known world -/

section Told
variable {A : Type*}

/-- What was practised in the first `t` episodes of plan `h`, newest first. -/
def record (h : ℕ → A) : ℕ → List A
  | 0 => []
  | t + 1 => h t :: record h t

/-- Pay of plan `h` in `N` episodes, if an episode of `a` after the record `H` pays `g H a`. -/
noncomputable def total (g : List A → A → ℝ) (h : ℕ → A) (N : ℕ) : ℝ := ∑ t ∈ range N, g (record h t) (h t)

/-- Own practice never lowers a want's pay. -/
def Rises (g : List A → A → ℝ) : Prop := ∀ H a, g H a ≤ g (a :: H) a

variable {g : List A → A → ℝ} {p M B r e : ℝ} {N : ℕ}

lemma record_length (h : ℕ → A) : ∀ t, (record h t).length = t
  | 0 => rfl
  | t + 1 => by rw [record, List.length_cons, record_length h t]

lemma record_const (a : A) : ∀ t, record (fun _ => a) t = List.replicate t a
  | 0 => rfl
  | t + 1 => by rw [record, record_const a t, List.replicate_succ]

lemma rises_many (up : Rises g) (H : List A) (a : A) : ∀ j, g H a ≤ g (List.replicate j a ++ H) a
  | 0 => le_rfl
  | j + 1 => (rises_many up H a j).trans (by rw [List.replicate_succ]; exact up _ a)

lemma rises_own (up : Rises g) (a : A) {i j : ℕ} (h : i ≤ j) : g (List.replicate i a) a ≤ g (List.replicate j a) a := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le' h
  rw [List.replicate_add]; exact rises_many up _ a d

/-- Each term at most `p`, and at most `M` when multiplied with the time that is left. -/
theorem harvest {x : ℕ → ℝ} (hM : 0 < M) (hp : 0 < p) (hx : ∀ t < N, x t ≤ p) (hr : ∀ t < N, x t * ((N : ℝ) - t) ≤ M) (hN : M ≤ p * N) : ∑ t ∈ range N, x t ≤ M * (1 + Real.log (p * N / M)) := by
  let G : ℕ → ℝ := fun m => if p * m ≤ M then p * m else M * (1 + Real.log (p * m / M))
  have key : ∀ m : ℕ, ∀ y, y ≤ p → y * ((m : ℝ) + 1) ≤ M → G m + y ≤ G (m + 1) := fun m y h1 h2 => by
    simp only [G]
    push_cast
    have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg _
    by_cases a1 : p * ((m : ℝ) + 1) ≤ M
    · have a0 : p * m ≤ M := by nlinarith
      rw [ite_eq_left a1, ite_eq_left a0]; linarith
    · rw [ite_eq_right a1]
      have hm1 : (0 : ℝ) < (m : ℝ) + 1 := by linarith
      have hu : 0 < p * ((m : ℝ) + 1) / M := by positivity
      by_cases a0 : p * m ≤ M
      · rw [ite_eq_left a0]
        have l := Real.one_sub_inv_le_log_of_pos hu
        have l2 := mul_le_mul_of_nonneg_left l hM.le
        have e1 : M * (1 - (p * ((m : ℝ) + 1) / M)⁻¹) = M - M * M / (p * (m + 1)) := by field_simp
        rw [e1] at l2
        have h3 : y ≤ M / (m + 1) := (le_div_iff₀ hm1).2 h2
        have h4 : p * m + M / (m + 1) ≤ M + (M - M * M / (p * (m + 1))) := by
          have hq : 0 < p * ((m : ℝ) + 1) := by positivity
          have : M + (M - M * M / (p * (m + 1))) - (p * m + M / (m + 1)) = (M - p * m) * (p * (m + 1) - M) / (p * (m + 1)) := by field_simp; ring
          have h5 : 0 ≤ (M - p * m) * (p * (m + 1) - M) / (p * (m + 1)) := div_nonneg (mul_nonneg (by linarith) (by linarith [not_le.1 a1])) hq.le
          linarith
        nlinarith
      · rw [ite_eq_right a0]
        have hm0 : (0 : ℝ) < m := by
          rcases hm.lt_or_eq with h | h
          · exact h
          · exact absurd (by rw [← h, mul_zero]; exact hM.le) a0
        have e2 : p * ((m : ℝ) + 1) / M = p * m / M * ((m + 1) / m) := by field_simp
        have l := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < ((m : ℝ) + 1) / m by positivity)
        have e3 : (1 : ℝ) - (((m : ℝ) + 1) / m)⁻¹ = 1 / ((m : ℝ) + 1) := by field_simp; ring
        rw [e3] at l
        have l2 := mul_le_mul_of_nonneg_left l hM.le
        rw [e2, Real.log_mul (by positivity) (by positivity)]
        have h3 : y ≤ M / (m + 1) := (le_div_iff₀ hm1).2 h2
        have e4 : M * (1 / ((m : ℝ) + 1)) = M / (m + 1) := by ring
        rw [e4] at l2; nlinarith
  have sum : ∀ n ≤ N, ∑ t ∈ range n, x (N - 1 - t) ≤ G n := fun n => by
    induction n with
    | zero => intro _; simp [G, hM.le]
    | succ n ih =>
      intro hn
      have h2 := hr (N - 1 - n) (by omega)
      have e : ((N : ℝ) - ((N - 1 - n : ℕ) : ℝ)) = (n : ℝ) + 1 := by
        have : N = (N - 1 - n) + n + 1 := by omega
        have h := congrArg (Nat.cast (R := ℝ)) this
        push_cast at h; linarith
      rw [e] at h2
      rw [sum_range_succ]
      linarith [ih (by omega), key n _ (hx (N - 1 - n) (by omega)) h2]
  have h := sum N le_rfl
  rw [sum_range_reflect] at h
  refine h.trans ?_
  simp only [G]
  split_ifs with h1
  · have : p * N = M := le_antisymm h1 hN
    rw [this, div_self hM.ne', Real.log_one]; linarith
  · exact le_rfl

/-- **Prepare, then stay.** Own practice never lowers a want's pay; nothing else is asked, wants may prepare each other in any way and harm each other in any way. If after no record `H` staying with any want for the rest of the life makes more than `M`, then no plan at all, with any number of changes, makes more than
`M (1 + log (p N / M))`, `p` the largest pay of an episode. So plans with one last change are enough up to a logarithm, if the record before it is free. -/
theorem prepare_stay (up : Rises g) (hM : 0 < M) (hp : 0 < p) (hN : M ≤ p * N) (hg : ∀ H a, H.length < N → g H a ≤ p)
    (stay : ∀ H a, H.length < N → ∑ j ∈ range (N - H.length), g (List.replicate j a ++ H) a ≤ M) (h : ℕ → A) : total g h N ≤ M * (1 + Real.log (p * N / M)) := by
  refine harvest hM hp (fun t ht => hg _ _ (by rwa [record_length])) (fun t ht => ?_) hN
  have h1 := stay (record h t) (h t) (by rwa [record_length])
  rw [record_length] at h1
  refine le_trans ?_ h1
  have h2 := card_nsmul_le_sum (range (N - t)) (fun j => g (List.replicate j (h t) ++ record h t) (h t)) (g (record h t) (h t)) fun j _ => rises_many up _ _ j
  rw [card_range, nsmul_eq_mul, Nat.cast_sub ht.le] at h2
  linarith

/-- The other side: preparing and then staying is itself a plan, and makes at least the level it has reached times the episodes that are left. -/
theorem reach_stay (up : Rises g) (h0 : ∀ H a, 0 ≤ g H a) (h : ℕ → A) {n : ℕ} (hn : n ≤ N) (a : A) : ((N : ℝ) - n) * g (record h n) a ≤ total g (fun t => if t < n then h t else a) N := by
  set h' : ℕ → A := fun t => if t < n then h t else a
  have e1 : ∀ t ≤ n, record h' t = record h t := fun t => by
    induction t with
    | zero => intro _; rfl
    | succ t ih => intro ht; rw [record, record, ih (by omega)]; simp only [h', ite_eq_left (show t < n by omega)]
  have e2 : ∀ j, record h' (n + j) = List.replicate j a ++ record h n := fun j => by
    induction j with
    | zero => simpa using e1 n le_rfl
    | succ j ih => rw [← add_assoc, record, ih, List.replicate_succ, List.cons_append]; simp only [h', ite_eq_right (show ¬ n + j < n by omega)]
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hn
  rw [total, sum_range_add]
  have h1 : 0 ≤ ∑ t ∈ range n, g (record h' t) (h' t) := sum_nonneg fun _ _ => h0 _ _
  have h2 := card_nsmul_le_sum (range m) (fun j => g (record h' (n + j)) (h' (n + j))) (g (record h n) a) fun j _ => by
    rw [e2]; simp only [h', ite_eq_right (show ¬ n + j < n by omega)]; exact rises_many up _ _ j
  rw [card_range, nsmul_eq_mul] at h2
  push_cast; linarith

/-- **One want is enough up to `r` and a logarithm, if own practice is the best practice.** `r`: after `n` episodes of anything, no want is paid more than `r` times what some want is paid after `n` episodes of itself. `B`: what the best single want makes. -/
theorem own_best (up : Rises g) (hr : 0 < r) (hB : 0 < B) (hp : 0 < p) (hN : r * B ≤ p * N) (hg : ∀ H a, H.length < N → g H a ≤ p) (h0 : ∀ H a, 0 ≤ g H a)
    (own : ∀ H a, H.length < N → ∃ b, g H a ≤ r * g (List.replicate H.length b) b) (one : ∀ a, total g (fun _ => a) N ≤ B) (h : ℕ → A) : total g h N ≤ r * B * (1 + Real.log (p * N / (r * B))) := by
  refine harvest (mul_pos hr hB) hp (fun t ht => hg _ _ (by rwa [record_length])) (fun t ht => ?_) hN
  obtain ⟨b, h1⟩ := own (record h t) (h t) (by rwa [record_length])
  rw [record_length] at h1
  have h2 := reach_stay up h0 (fun _ => b) ht.le b
  rw [record_const] at h2
  have h3 : total g (fun u => if u < t then b else b) N ≤ B := by simp only [ite_self]; exact one _
  have h4 : (0 : ℝ) < N - t := sub_pos.2 (by exact_mod_cast ht)
  nlinarith [mul_le_mul_of_nonneg_left (h2.trans h3) hr.le, mul_le_mul_of_nonneg_right h1 h4.le]

/-- **One want is enough up to `N e`, if others' practice adds at most `e`**: `a` after any record pays at most `e` more than after its own practices in that record alone. With `e = 0` exactly. -/
theorem apart (up : Rises g) (add : ∀ H a, H.length < N → g H a ≤ g (List.replicate (H.count a) a) a + e) (one : ∀ a, total g (fun _ => a) N ≤ B) (h : ℕ → A) : total g h N ≤ B + N * e := by
  classical
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simpa [total] using one (h 0)
  let F : A → ℕ → ℝ := fun a n => ∑ j ∈ range n, g (List.replicate j a) a
  have hF : ∀ a, F a N ≤ B := fun a => by have := one a; simpa only [total, record_const] using this
  -- a sum of rising terms is convex in the number of terms
  have conv : ∀ a, ∀ n ≤ N, (N : ℝ) * F a n ≤ n * F a N := fun a n hn => by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hn
    have h1 : F a n ≤ n * g (List.replicate n a) a := by
      have := sum_le_card_nsmul (range n) (fun j => g (List.replicate j a) a) (g (List.replicate n a) a) fun j hj => rises_own up a (mem_range.1 hj).le
      rwa [card_range, nsmul_eq_mul] at this
    have h2 : (m : ℝ) * g (List.replicate n a) a ≤ ∑ j ∈ range m, g (List.replicate (n + j) a) a := by
      have := card_nsmul_le_sum (range m) (fun j => g (List.replicate (n + j) a) a) (g (List.replicate n a) a) fun j _ => rises_own up a (Nat.le_add_right n j)
      rwa [card_range, nsmul_eq_mul] at this
    have h3 : F a (n + m) = F a n + ∑ j ∈ range m, g (List.replicate (n + j) a) a := sum_range_add _ _ _
    rw [h3]; push_cast
    nlinarith [mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) m), mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) n)]
  let s : Finset A := (range N).image h
  have split : ∀ t ≤ N, total g h t ≤ ∑ a ∈ s, F a ((record h t).count a) + t * e := fun t => by
    induction t with
    | zero => intro _; simp [total, record, F]
    | succ t ih =>
      intro ht
      have ha : h t ∈ s := mem_image_of_mem _ (mem_range.2 (by omega))
      have h1 := add (record h t) (h t) (by rw [record_length]; omega)
      have h2 : ∑ a ∈ s, F a ((record h (t + 1)).count a) = ∑ a ∈ s, F a ((record h t).count a) + g (List.replicate ((record h t).count (h t)) (h t)) (h t) := by
        rw [← add_sum_erase s _ ha, ← add_sum_erase s (fun a => F a ((record h t).count a)) ha]
        have : ∑ a ∈ s.erase (h t), F a ((record h (t + 1)).count a) = ∑ a ∈ s.erase (h t), F a ((record h t).count a) := sum_congr rfl fun a ha => by
          rw [record, List.count_cons_of_ne (ne_of_mem_erase ha).symm]
        rw [this, record, List.count_cons_self]
        simp only [F, sum_range_succ]; ring
      rw [total, sum_range_succ, h2]
      have := ih (by omega)
      rw [total] at this
      push_cast; linarith
  have cnt : ∑ a ∈ s, (record h N).count a = N := by
    have : ∀ t ≤ N, ∑ a ∈ s, (record h t).count a = t := fun t => by
      induction t with
      | zero => intro _; simp [record]
      | succ t ih =>
        intro ht
        have ha : h t ∈ s := mem_image_of_mem _ (mem_range.2 (by omega))
        have h0 := ih (by omega)
        rw [← add_sum_erase s _ ha] at h0 ⊢
        have : ∑ a ∈ s.erase (h t), (record h (t + 1)).count a = ∑ a ∈ s.erase (h t), (record h t).count a := sum_congr rfl fun a ha => by
          rw [record, List.count_cons_of_ne (ne_of_mem_erase ha).symm]
        rw [this, record, List.count_cons_self]; omega
    exact this N le_rfl
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h1 : (N : ℝ) * ∑ a ∈ s, F a ((record h N).count a) ≤ N * B := by
    rw [mul_sum]
    calc _ ≤ ∑ a ∈ s, ((record h N).count a : ℝ) * B := sum_le_sum fun a _ => (conv a _ ((List.count_le_length).trans_eq (record_length h N))).trans (mul_le_mul_of_nonneg_left (hF a) (Nat.cast_nonneg _))
      _ = N * B := by rw [← sum_mul, ← Nat.cast_sum, cnt]
  linarith [split N le_rfl, le_of_mul_le_mul_left h1 hN']

end Told

/-! ### Where the bounds are met, and where one want is worth nothing -/

section Examples

/-- Wants `0, …, N - 1`. Want `a` pays `1 / (N - a)` once anything has been practised for `a` episodes. -/
noncomputable def stairs (N : ℕ) (H : List (Fin N)) (a : Fin N) : ℝ := if (a : ℕ) ≤ H.length then 1 / ((N : ℝ) - a) else 0

/-- **The logarithm is needed.** Every practice helps every want as much as its own, nothing is ever lowered, and each single want makes exactly 1. Going up the stairs makes at least `log (N + 1)`; `own_best` allows `1 + log N` (`r = B = p = 1`). -/
theorem stairs_log (N : ℕ) [NeZero N] : Rises (stairs N) ∧ (∀ H a, 0 ≤ stairs N H a ∧ stairs N H a ≤ 1) ∧ (∀ H a, stairs N H a = stairs N (List.replicate H.length a) a) ∧ (∀ a, total (stairs N) (fun _ => a) N = 1) ∧
    Real.log (N + 1) ≤ total (stairs N) (fun t => Fin.ofNat N t) N := by
  have pos : ∀ a : Fin N, (1 : ℝ) ≤ N - a := fun a => by
    have := a.2; have h : ((a : ℕ) : ℝ) + 1 ≤ N := by exact_mod_cast this
    linarith
  refine ⟨fun H a => ?_, fun H a => ?_, fun H a => by simp [stairs], fun a => ?_, ?_⟩
  · have := pos a
    simp only [stairs, List.length_cons]; split_ifs <;> first | exact le_rfl | (exfalso; omega) | positivity
  · have := pos a
    simp only [stairs]; split_ifs
    · exact ⟨by positivity, (div_le_one (by linarith)).2 this⟩
    · exact ⟨le_rfl, zero_le_one⟩
  · have := pos a
    simp only [total, stairs, record_length]
    rw [← sum_filter, sum_const, nsmul_eq_mul]
    have : ((range N).filter fun t => (a : ℕ) ≤ t).card = N - a := by
      rw [show ((range N).filter fun t => (a : ℕ) ≤ t) = Ico (a : ℕ) N by ext; simp; omega, Nat.card_Ico]
    rw [this, Nat.cast_sub a.2.le]; field_simp
  · have e : total (stairs N) (fun t => Fin.ofNat N t) N = ∑ t ∈ range N, 1 / ((N : ℝ) - t) := sum_congr rfl fun t ht => by
      have : (Fin.ofNat N t : ℕ) = t := by simp [Nat.mod_eq_of_lt (mem_range.1 ht)]
      simp only [stairs, record_length, this, le_refl, ite_true]
    have e2 : ∑ t ∈ range N, 1 / ((N : ℝ) - t) = ∑ t ∈ range N, 1 / ((t : ℝ) + 1) := by
      rw [← sum_range_reflect]
      refine sum_congr rfl fun t ht => ?_
      have h := mem_range.1 ht
      have : ((N - 1 - t : ℕ) : ℝ) = N - 1 - t := by rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]; simp
      rw [this]; congr 1; ring
    have e3 : ∀ n : ℕ, Real.log (n + 1) ≤ ∑ t ∈ range n, 1 / ((t : ℝ) + 1) := fun n => by
      induction n with
      | zero => simp
      | succ n ih =>
        have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
        have h1 := Real.log_le_sub_one_of_pos (show (0 : ℝ) < ((n : ℝ) + 1 + 1) / (n + 1) by positivity)
        rw [Real.log_div (by positivity) hn.ne'] at h1
        have h2 : ((n : ℝ) + 1 + 1) / (n + 1) - 1 = 1 / (n + 1) := by field_simp; ring
        rw [sum_range_succ]; push_cast; linarith
    rw [e, e2]; exact e3 N

/-- Want `false` prepares want `true`: pay is a sum of what each earlier episode gave. -/
noncomputable def prepares (N : ℕ) (H : List Bool) (a : Bool) : ℝ := if a then (H.count false : ℝ) / N else 0

/-- **Gains that add up, that no practice ever lowers and that are kept, are not enough.** Pay is linear in the counts of what was practised, no episode of anything lowers the pay of anything, and pay stays in `[0, 1]`. Every single want makes 0. Half a life of preparing and half a life of using makes a quarter of the largest pay there is. So here one want is within no
factor of the best plan, and within no amount smaller than `N / 4`. -/
theorem prepares_all (n : ℕ) (hn : 0 < n) : (∀ H a b, prepares (2 * n) H a ≤ prepares (2 * n) (b :: H) a) ∧ (∀ H a, 0 ≤ prepares (2 * n) H a ∧ (H.length ≤ 2 * n → prepares (2 * n) H a ≤ 1)) ∧
    (∀ a N, total (prepares (2 * n)) (fun _ => a) N = 0) ∧ total (prepares (2 * n)) (fun t => decide (n ≤ t)) (2 * n) = (2 * n : ℕ) / 4 := by
  have hn' : (0 : ℝ) < ((2 * n : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < 2 * n)
  refine ⟨fun H a b => ?_, fun H a => ⟨?_, fun hl => ?_⟩, fun a N => ?_, ?_⟩
  · cases a
    · simp [prepares]
    · simp only [prepares, ite_true]
      exact div_le_div_of_nonneg_right (by exact_mod_cast List.count_le_count_cons) hn'.le
  · simp only [prepares]; split_ifs <;> positivity
  · simp only [prepares]; split_ifs
    · exact (div_le_one hn').2 (by exact_mod_cast List.count_le_length.trans hl)
    · exact zero_le_one
  · refine sum_eq_zero fun t _ => ?_
    rw [record_const]; cases a <;> simp [prepares, List.count_replicate]
  · have c : ∀ t, (record (fun t => decide (n ≤ t)) t).count false = min t n := fun t => by
      induction t with
      | zero => simp [record]
      | succ t ih =>
        rw [record]
        by_cases h : n ≤ t
        · rw [List.count_cons_of_ne (by simp [h]), ih]; omega
        · rw [show decide (n ≤ t) = false by simp [h], List.count_cons_self, ih]; omega
    rw [total, show range (2 * n) = range (n + n) by rw [two_mul], sum_range_add]
    have h1 : ∑ t ∈ range n, prepares (2 * n) (record (fun t => decide (n ≤ t)) t) (decide (n ≤ t)) = 0 := sum_eq_zero fun t ht => by
      simp [prepares, not_le.2 (mem_range.1 ht)]
    have h2 : ∑ t ∈ range n, prepares (2 * n) (record (fun t => decide (n ≤ t)) (n + t)) (decide (n ≤ n + t)) = ∑ _t ∈ range n, (1 / 2 : ℝ) := sum_congr rfl fun t _ => by
      have hr : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
      simp only [prepares, Nat.le_add_right, decide_true, ite_true, c, min_eq_right (Nat.le_add_right n t)]; push_cast; field_simp
    rw [h1, h2, sum_const, card_range, nsmul_eq_mul]; push_cast; ring

/-- **What to measure, if gains add up.** `u a`: pay before any practice; `G b a`: what an episode of `b` adds to the pay of `a`. If each episode of another want adds at most `r ≥ 1` times what an own one does, `own` of `own_best` holds with `r`. -/
theorem gains {A : Type*} {u : A → ℝ} {G : A → A → ℝ} {r : ℝ} (hr : 1 ≤ r) (hu : ∀ a, 0 ≤ u a) (h : ∀ a b, G b a ≤ r * G a a) (H : List A) (a : A) :
    u a + (H.map fun b => G b a).sum ≤ r * (u a + ((List.replicate H.length a).map fun b => G b a).sum) := by
  have h1 : (H.map fun b => G b a).sum ≤ H.length * (r * G a a) := by
    have := List.sum_le_length_nsmul (H.map fun b => G b a) (r * G a a) fun x hx => by obtain ⟨b, -, rfl⟩ := List.mem_map.1 hx; exact h a b
    rwa [List.length_map, nsmul_eq_mul] at this
  rw [List.map_replicate, List.sum_replicate, nsmul_eq_mul]
  nlinarith [mul_le_mul_of_nonneg_right hr (hu a)]
end Examples

/-! ### The best plan of all, by recursion on the pay to come -/

section Best
open Matrix
variable {Z A : Type*}

/-- A learner in state `z` may do what is on its `menu`, and `mv` is the state after it. -/
structure Learner (Z A : Type*) where
  menu : Z → Finset A
  ne : ∀ z, (menu z).Nonempty
  mv : Z → A → Z

/-- **What the best plan makes** in `n` episodes from state `z`, if an episode of `a` in state `z` pays `q z a`. One maximum over the menu for each state and each number of episodes left. -/
noncomputable def best (L : Learner Z A) (q : Z → A → ℝ) : ℕ → Z → ℝ
  | 0, _ => 0
  | n + 1, z => (L.menu z).sup' (L.ne z) fun a => q z a + best L q n (L.mv z a)

variable {L : Learner Z A} {q q' : Z → A → ℝ} {p c : ℝ}

lemma best_ge (n : ℕ) {z : Z} {a : A} (ha : a ∈ L.menu z) : q z a + best L q n (L.mv z a) ≤ best L q (n + 1) z := le_sup' (fun a => q z a + best L q n (L.mv z a)) ha

lemma best_at (L : Learner Z A) (q : Z → A → ℝ) (n : ℕ) (z : Z) : ∃ a ∈ L.menu z, best L q (n + 1) z = q z a + best L q n (L.mv z a) := exists_mem_eq_sup' (L.ne z) _

lemma best_mono (h : ∀ z a, q z a ≤ q' z a) : ∀ n z, best L q n z ≤ best L q' n z
  | 0, _ => le_rfl
  | n + 1, z => sup'_le _ _ fun a ha => (add_le_add (h z a) (best_mono h n _)).trans (best_ge n ha)

/-- One episode more is worth at most `p`. -/
lemma best_more (hp : ∀ z a, q z a ≤ p) : ∀ n z, best L q (n + 1) z ≤ best L q n z + p
  | 0, z => sup'_le _ _ fun a _ => by simp only [best]; linarith [hp z a]
  | n + 1, z => by
    obtain ⟨a, ha, e⟩ := best_at L q (n + 1) z
    rw [e]; linarith [best_more hp n (L.mv z a), best_ge (q := q) n ha]

/-- If state `y` can do whatever `x` can, it makes at least as much. -/
lemma best_sim {R : Z → Z → Prop} (sim : ∀ x y, R x y → ∀ a ∈ L.menu x, ∃ b ∈ L.menu y, q x a ≤ q y b ∧ R (L.mv x a) (L.mv y b)) : ∀ n x y, R x y → best L q n x ≤ best L q n y
  | 0, _, _, _ => le_rfl
  | n + 1, x, y, h => sup'_le _ _ fun a ha => by
    obtain ⟨b, hb, h1, h2⟩ := sim x y h a ha
    exact (add_le_add h1 (best_sim sim n _ _ h2)).trans (best_ge n hb)

/-- An episode spent on anything delays the best plan by at most the pay `c` beyond what it paid itself. -/
def Delays (L : Learner Z A) (q : Z → A → ℝ) (c : ℝ) : Prop := ∀ n z, ∀ b ∈ L.menu z, best L q (n + 1) z ≤ q z b + best L q n (L.mv z b) + c

/-- **Where nothing is spoilt**, a wrong episode costs one episode, at the end. `R x y`: `y` can do whatever `x` can; practice only leads up in `R`. -/
theorem delays_up {R : Z → Z → Prop} (sim : ∀ x y, R x y → ∀ a ∈ L.menu x, ∃ b ∈ L.menu y, q x a ≤ q y b ∧ R (L.mv x a) (L.mv y b)) (up : ∀ z, ∀ b ∈ L.menu z, R z (L.mv z b))
    (h0 : ∀ z a, 0 ≤ q z a) (hp : ∀ z a, q z a ≤ p) : Delays L q p := fun n z b hb => by linarith [best_more (L := L) hp n z, best_sim sim n _ _ (up z b hb), h0 z b]

/-- States on the way of the choices `w` from `z`. -/
def way (L : Learner Z A) (z : Z) (w : ℕ → A) : ℕ → Z
  | 0 => z
  | t + 1 => L.mv (way L z w t) (w t)

/-- No plan makes more than `best`. -/
theorem plan_le (z : Z) {w : ℕ → A} {N : ℕ} (hw : ∀ t < N, w t ∈ L.menu (way L z w t)) : ∑ t ∈ range N, q (way L z w t) (w t) ≤ best L q N z := by
  have : ∀ n ≤ N, ∑ t ∈ range n, q (way L z w t) (w t) + best L q (N - n) (way L z w n) ≤ best L q N z := fun n => by
    induction n with
    | zero => intro _; simp [way]
    | succ n ih =>
      intro hn
      have h1 := ih (by omega)
      have h2 := best_ge (q := q) (N - (n + 1)) (hw n (by omega))
      rw [show N - (n + 1) + 1 = N - n by omega] at h2
      rw [sum_range_succ]; simp only [way]; linarith
  simpa [best] using this N le_rfl

lemma way_congr {z : Z} {w w' : ℕ → A} : ∀ {t : ℕ}, (∀ u < t, w u = w' u) → way L z w t = way L z w' t
  | 0, _ => rfl
  | t + 1, h => by rw [way, way, way_congr fun u hu => h u (by omega), h t (by omega)]

/-! ### Saved weights -/

section Saves

/-- Any want may be practised in any state. -/
def plain [Fintype A] [Nonempty A] (mv : Z → A → Z) : Learner Z A := ⟨fun _ => univ, fun _ => univ_nonempty, mv⟩

/-- **The learner with saved weights.** Its state is the set of states it was in, and an episode may go on from any of them, or from `z0`. Only the learner is put back. -/
noncomputable def saves [Fintype A] [Nonempty A] (mv : Z → A → Z) (z0 : Z) : Learner (Finset Z) (Z × A) :=
  ⟨fun s => insert z0 s ×ˢ univ, fun s => ⟨(z0, Classical.arbitrary A), by simp⟩, fun s e => insert (mv e.1 e.2) s⟩

variable [Fintype A] [Nonempty A] {mv : Z → A → Z} {z0 : Z} {g : Z → A → ℝ}

/-- **What saving buys, for any learner.** However practice spoils what was there, a wrong episode costs no more than one episode. Without saved weights this needs a condition as in `delays_up`; `spoilt` is a learner where it fails. -/
theorem saves_delay (h0 : ∀ z a, 0 ≤ g z a) (hp : ∀ z a, g z a ≤ p) : Delays (saves mv z0) (fun _ e => g e.1 e.2) p :=
  delays_up (R := fun s s' => s ⊆ s') (fun s s' h e he => ⟨e, by simp only [saves, mem_product, mem_insert, mem_univ, and_true] at he ⊢; exact he.imp_right fun h' => h h', le_rfl, insert_subset_insert _ h⟩)
    (fun s e _ => subset_insert _ _) (fun _ e => h0 _ _) fun _ e => hp _ _

/-- Saving never makes the best plan worse. -/
theorem saves_more : ∀ n z s, z ∈ insert z0 s → best (plain mv) g n z ≤ best (saves mv z0) (fun _ e => g e.1 e.2) n s
  | 0, _, _, _ => le_rfl
  | n + 1, z, s, h => sup'_le _ _ fun a _ => by
    have h1 := saves_more n (mv z a) (insert (mv z a) s) (by simp)
    exact (add_le_add_right h1 (g z a)).trans (best_ge (L := saves mv z0) (q := fun _ e => g e.1 e.2) n (z := s) (a := (z, a)) (by simp only [saves, mem_product, mem_univ, and_true]; exact h))

end Saves

/-! ### The account -/

/-- The rule at one time: do the first step of what is best by the claims `Q` for the `n` episodes left. -/
def First (L : Learner Z A) (Q : Z → A → ℝ) (n : ℕ) (z : Z) (a : A) : Prop := a ∈ L.menu z ∧ (0 < n → best L Q n z = Q z a + best L Q (n - 1) (L.mv z a))

lemma first_exists (L : Learner Z A) (Q : Z → A → ℝ) (n : ℕ) (z : Z) : ∃ a, First L Q n z a := by
  cases n with
  | zero => obtain ⟨a, ha⟩ := L.ne z; exact ⟨a, ha, fun h => absurd h (lt_irrefl _)⟩
  | succ n => obtain ⟨a, ha, e⟩ := best_at L Q n z; exact ⟨a, ha, fun _ => e⟩

/-- What the end of a phase costs: what the old claims still promised from here on, less what the best plan really makes from here on; and never more than `c` per episode of the phase. -/
noncomputable def dashed (L : Learner Z A) (q : Z → A → ℝ) (Q : ℕ → Z → A → ℝ) (z : ℕ → Z) (τ : ℕ → ℕ) (N : ℕ) (c : ℝ) (t : ℕ) : ℝ :=
  LifeList.broken (W := Unit) (fun s t _ => best L (Q s) (N - t) (z t)) (fun t _ => best L q (N - t) (z t)) (fun _ => ()) τ c 0 () t

/-- **The loss to the best plan of all**, for claims `Q s` of any kind, taken anew at the times `τ`: what the claims were too high on the own path, and the broken promises. No set of plans is named, and no number of them enters. -/
theorem account {Q : ℕ → Z → A → ℝ} {z : ℕ → Z} {w : ℕ → A} {τ : ℕ → ℕ} {err : ℕ → ℝ} {N : ℕ} (hz : ∀ t, z (t + 1) = L.mv (z t) (w t)) (h0 : τ 0 = 0) (hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1)
    (pick : ∀ t, First L (Q (τ t)) (N - t) (z t) (w t)) (near : ∀ t < N, Q (τ t) (z t) (w t) ≤ q (z t) (w t) + err t) (he : ∀ t, 0 ≤ err t)
    (high : ∀ t ≤ N, τ t = t → best L q (N - t) (z t) ≤ best L (Q t) (N - t) (z t)) (hc : 0 ≤ c) (delay : Delays L q c) :
    best L q N (z 0) ≤ ∑ t ∈ range N, q (z t) (w t) + ∑ t ∈ range N, err t + ∑ t ∈ range N, dashed L q Q z τ N c t := by
  have h := LifeList.phases (W := Unit) (U := fun s t _ => best L (Q s) (N - t) (z t)) (V := fun t _ => best L q (N - t) (z t)) (w := fun _ => ()) (τ := τ) (g := fun t => if t < N then q (z t) (w t) else 0) (err := err) (ε := fun _ => 0) (c := c) (ζ := 0) ()
    h0 hτ (N := N) (fun _ _ => by simp) (fun t ht => ?_) (fun t ht e => by rw [add_zero]; exact high t ht e) (fun t => ?_) he fun _ => le_rfl
  · have e : ∑ t ∈ range N, (if t < N then q (z t) (w t) else 0) = ∑ t ∈ range N, q (z t) (w t) := sum_congr rfl fun t ht => ite_eq_left (mem_range.1 ht)
    simp only [e, Nat.sub_zero, Nat.sub_self, best, sum_const_zero, add_zero] at h
    change _ ≤ _ + ∑ t ∈ range N, dashed L q Q z τ N c t at h
    linarith
  · have h1 := (pick t).2 (by omega)
    rw [ite_eq_left ht, h1, hz, show N - t - 1 = N - (t + 1) by omega]; linarith [near t ht]
  · by_cases ht : t < N
    · have h1 := delay (N - (t + 1)) (z t) (w t) (pick t).1
      rw [show N - (t + 1) + 1 = N - t by omega, ← hz] at h1
      rw [ite_eq_left ht]; linarith
    · rw [ite_eq_right ht, show N - t = 0 by omega, show N - (t + 1) = 0 by omega]; simp only [best]; linarith

lemma dashed_le {Q : ℕ → Z → A → ℝ} {z : ℕ → Z} {τ : ℕ → ℕ} {N t : ℕ} (hc : 0 ≤ c) (hle : τ t ≤ t) : dashed L q Q z τ N c t ≤ ((t : ℝ) + 1 - τ t) * c := by
  unfold dashed LifeList.broken
  split_ifs
  · refine (min_le_left _ _).trans (by push_cast; exact le_rfl)
  · have : (τ t : ℝ) ≤ t := by exact_mod_cast hle
    exact mul_nonneg (by linarith) hc
end Best

/-! ### One linear memory over all plans -/

section Linear
open Matrix LifeList Gaussian
variable {k Z A : Type*} [Fintype k] [DecidableEq k] {L : Learner Z A} {v ℓ β X c : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {f : Z → A → k → ℝ} {N : ℕ}

/-- The claim for one episode with features `x`: mean plus `β` widths. The claim for a plan is the sum of those of its episodes. So the best plan by the claims is found by the recursion of `best`; with the width of the sum, as in `LifeList.claim`, it would not be. -/
noncomputable def hope (β : ℝ) (P : Matrix k k ℝ) (S : k → ℝ) (x : k → ℝ) : ℝ := x ⬝ᵥ S + β * width P x

/-- One life by the rule. `φ`: features of the episodes; `S`: means of the memory. -/
structure Lives (L : Learner Z A) (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (f : Z → A → k → ℝ) (N : ℕ) (z : ℕ → Z) (w : ℕ → A) (φ : ℕ → k → ℝ) (S : ℕ → k → ℝ) : Prop where
  move : ∀ t, z (t + 1) = L.mv (z t) (w t)
  feat : ∀ t, φ t = f (z t) (w t)
  pick : ∀ t, First L (fun z a => hope β (cov v P0 φ (fresh v ℓ P0 φ t)) (S (fresh v ℓ P0 φ t)) (f z a)) (N - t) (z t) (w t)

/-- What the claims of the memory promised at the end of a phase, less what came: `dashed` for this rule. -/
noncomputable def dash (L : Learner Z A) (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (θ : k → ℝ) (f : Z → A → k → ℝ) (N : ℕ) (z : ℕ → Z) (φ : ℕ → k → ℝ) (S : ℕ → k → ℝ) (c : ℝ) (t : ℕ) : ℝ :=
  dashed L (fun z a => f z a ⬝ᵥ θ) (fun s z a => hope β (cov v P0 φ s) (S s) (f z a)) z (fresh v ℓ P0 φ) N c t

/-- **One memory over all plans.** The pay of an episode is linear in features of the learner's state and the want. Then the loss to the best plan of all, whatever its changes of wants, has the terms of `LifeList.life`: widths on the own path and broken promises. Neither the number of plans nor of changes enters. -/
theorem plans (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (hc : 0 ≤ c) {z : ℕ → Z} {w : ℕ → A} {φ S : ℕ → k → ℝ} (h : Lives L v ℓ β P0 f N z w φ S) (sure : Sure β (cov v P0 φ) S θ N)
    (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (delay : Delays L (fun z a => f z a ⬝ᵥ θ) c) :
    best L (fun z a => f z a ⬝ᵥ θ) N (z 0) ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) + ∑ t ∈ range N, dash L v ℓ β P0 θ f N z φ S c t := by
  have h1 := account (L := L) (q := fun z a => f z a ⬝ᵥ θ) (Q := fun s z a => hope β (cov v P0 φ s) (S s) (f z a)) (τ := fresh v ℓ P0 φ) (c := c) (N := N)
    (err := fun t => 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t)) h.move rfl (fresh_or hv hP) h.pick (fun t ht => ?_) (fun t => by unfold width; positivity) (fun t ht _ => ?_) hc delay
  · have hw := mul_le_mul_of_nonneg_left (widths (φ := φ) hv hP hℓ hX N) (by positivity : 0 ≤ 2 * β)
    rw [← mul_sum] at h1
    simp only [← h.feat] at h1
    change _ ≤ _ + ∑ t ∈ range N, dash L v ℓ β P0 θ f N z φ S c t at h1
    linarith
  · have h2 := (abs_le.1 (sure _ ((fresh_le (ℓ := ℓ) (φ := φ) hv hP t).trans ht.le) (φ t))).2
    rw [dotProduct_sub] at h2
    simp only [hope, ← h.feat]; linarith
  · refine best_mono (fun z a => ?_) _ _
    have h2 := (abs_le.1 (sure t ht (f z a))).1
    rw [dotProduct_sub] at h2
    simp only [hope]; linarith

/-- The same with `room`, about `d log N`, and the largest broken promise `D`. -/
theorem plans_rate [Nonempty k] {Λ D : ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (hc : 0 ≤ c) {z : ℕ → Z} {w : ℕ → A} {φ S : ℕ → k → ℝ} (h : Lives L v ℓ β P0 f N z w φ S) (sure : Sure β (cov v P0 φ) S θ N)
    (hX : ∀ t, φ t ⬝ᵥ P0 *ᵥ φ t ≤ X) (hL0 : 0 ≤ Λ) (hL : ∀ t, φ t ⬝ᵥ φ t ≤ Λ) (delay : Delays L (fun z a => f z a ⬝ᵥ θ) c) (hD0 : 0 ≤ D) (hD : ∀ t < N, dash L v ℓ β P0 θ f N z φ S c t ≤ D) :
    best L (fun z a => f z a ⬝ᵥ θ) N (z 0) ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * Gaussian.room v Λ N P0))) + Gaussian.room v Λ N P0 / ℓ * D := by
  have h0 := plans hv hP hℓ hβ hc h sure hX delay
  have hJ := bits_le (φ := φ) hv hP hL0 hL N
  have hX0 : 0 ≤ X := (form_nonneg hP _).trans (hX 0)
  have h1 : ∑ t ∈ range N, dash L v ℓ β P0 θ f N z φ S c t ≤ Gaussian.room v Λ N P0 / ℓ * D := by
    calc _ ≤ ∑ t ∈ range N, if fresh v ℓ P0 φ (t + 1) = t + 1 then D else 0 := sum_le_sum fun t ht => by
          split_ifs with hn
          · exact hD t (mem_range.1 ht)
          · exact (ite_eq_right hn).le
      _ = ((range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1).card * D := by rw [← sum_filter, sum_const, nsmul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right ((le_div_iff₀ hℓ).2 ((refreshes hv hP N).trans hJ)) hD0
  have h2 : √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) ≤ √(N * (Real.exp ℓ * ((v + X) * Gaussian.room v Λ N P0))) := Real.sqrt_le_sqrt (by gcongr)
  have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 * β)
  linarith

/-- One function `c` of the claims, the episodes left and the state makes all choices. -/
def Follows (c : (Z → A → ℝ) → ℕ → Z → A) (v ℓ β : ℝ) (P0 : Matrix k k ℝ) (f : Z → A → k → ℝ) (N : ℕ) (z : ℕ → Z) (w : ℕ → A) (φ : ℕ → k → ℝ) (S : ℕ → k → ℝ) : Prop :=
  ∀ t, w t = c (fun z a => hope β (cov v P0 φ (fresh v ℓ P0 φ t)) (S (fresh v ℓ P0 φ t)) (f z a)) (N - t) (z t)

lemma follows_lives {c : (Z → A → ℝ) → ℕ → Z → A} (hc : ∀ Q n z, First L Q n z (c Q n z)) {z : ℕ → Z} {w : ℕ → A} {φ S : ℕ → k → ℝ} (move : ∀ t, z (t + 1) = L.mv (z t) (w t)) (feat : ∀ t, φ t = f (z t) (w t)) (h : Follows c v ℓ β P0 f N z w φ S) : Lives L v ℓ β P0 f N z w φ S :=
  ⟨move, feat, fun t => by have := hc (fun z a => hope β (cov v P0 φ (fresh v ℓ P0 φ t)) (S (fresh v ℓ P0 φ t)) (f z a)) (N - t) (z t); rw [← h t] at this; exact this⟩

/-- **The rule exists**, for any learner and whatever noise `u` comes, however `c` breaks ties. -/
theorem lives_exists [Nonempty A] (hv : 0 < v) (hP : P0.PosDef) (L : Learner Z A) {c : (Z → A → ℝ) → ℕ → Z → A} (hc : ∀ Q n z, First L Q n z (c Q n z)) (f : Z → A → k → ℝ) (θ S0 : k → ℝ) (u : ℕ → ℝ) (N : ℕ) (z0 : Z) :
    ∃ w : ℕ → A, let φ := fun t => f (way L z0 w t) (w t); let S := center v P0 S0 φ fun t => φ t ⬝ᵥ θ + u t; Follows c v ℓ β P0 f N (way L z0 w) w φ S ∧ Lives L v ℓ β P0 f N (way L z0 w) w φ S := by
  let Φ : (ℕ → A) → ℕ → k → ℝ := fun w t => f (way L z0 w t) (w t)
  let Y : (ℕ → A) → ℕ → ℝ := fun w t => Φ w t ⬝ᵥ θ + u t
  let Q : (ℕ → A) → ℕ → Z → A → ℝ := fun w t z a => hope β (cov v P0 (Φ w) (fresh v ℓ P0 (Φ w) t)) (center v P0 S0 (Φ w) (Y w) (fresh v ℓ P0 (Φ w) t)) (f z a)
  obtain ⟨w, hw⟩ := exists_seq (fun w t => c (Q w t) (N - t) (way L z0 w t)) fun w w' t h => by
    have h0 : ∀ u < t, Φ w u = Φ w' u := fun u hu => by simp only [Φ]; rw [way_congr fun j hj => h j (by omega), h u hu]
    have h1 : ∀ u < t, Y w u = Y w' u := fun u hu => by simp only [Y, h0 u hu]
    have hf := fresh_le (ℓ := ℓ) (φ := Φ w') hv hP t
    have e : Q w t = Q w' t := by
      simp only [Q]
      rw [fresh_congr hv hP h0, cov_congr fun u hu => h0 u (lt_of_lt_of_le hu hf), center_congr (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => h1 u (lt_of_lt_of_le hu hf)]
    simp only [e, way_congr h]
  exact ⟨w, hw, follows_lives hc (fun _ => rfl) (fun _ => rfl) hw⟩

/-- **Nothing assumed but the features.** No noise. Any learner whatever: what practice does to the state is any map `mv`, spoiling included. Pay is linear in the features and in `[0, p]`. One rule `c` for all worlds, fixed before `θ`; `C` bounds the energy of `θ`. In each world it has a life, and with saved weights each of its lives loses to every plan `h` of the learner, with any number of changes of wants, at most
the widths on its own path and its broken promises, each of them at most `p` per episode of the phase. `one_want` of `OneLife.bayes` is not needed. -/
theorem plans_saved [Fintype A] [Nonempty A] {p C : ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (mv : Z → A → Z) (z0 : Z) (f : Z → A → k → ℝ) (hX : ∀ z a, f z a ⬝ᵥ P0 *ᵥ f z a ≤ X) (S0 : k → ℝ) (N : ℕ) :
    let L := saves mv z0; let F := fun (_ : Finset Z) (e : Z × A) => f e.1 e.2
    ∃ c, (∀ Q n z, First L Q n z (c Q n z)) ∧ ∀ θ, Belief.energy P0 S0 θ ≤ C → (∀ z a, 0 ≤ f z a ⬝ᵥ θ ∧ f z a ⬝ᵥ θ ≤ p) →
      let rule := fun w : ℕ → Z × A => let φ := fun t => f (w t).1 (w t).2; Follows c v ℓ √C P0 F N (way L ∅ w) w φ (center v P0 S0 φ fun t => φ t ⬝ᵥ θ)
      (∃ w, rule w) ∧ ∀ w, rule w → let φ := fun t => f (w t).1 (w t).2
        let lost := 2 * √C * √(N * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det)))) + ∑ t ∈ range N, dash L v ℓ √C P0 θ F N (way L ∅ w) φ (center v P0 S0 φ fun t => φ t ⬝ᵥ θ) p t
        (∀ t, w t ∈ L.menu (way L ∅ w t)) ∧ best L (fun _ e => f e.1 e.2 ⬝ᵥ θ) N ∅ ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + lost ∧ ∀ h : ℕ → A, ∑ t ∈ range N, f (way (plain mv) z0 h t) (h t) ⬝ᵥ θ ≤ ∑ t ∈ range N, φ t ⬝ᵥ θ + lost := by
  intro L F
  have : Nonempty (Z × A) := ⟨(z0, Classical.arbitrary A)⟩
  choose c hc using first_exists L
  refine ⟨c, hc, fun θ hC hθ => ?_⟩
  have h0 := fun z a => (hθ z a).1
  have hp := fun z a => (hθ z a).2
  intro rule
  refine ⟨?_, fun w hw => ?_⟩
  · obtain ⟨w, hw, -⟩ := lives_exists (ℓ := ℓ) (β := √C) hv hP L hc F θ S0 (fun _ => 0) N ∅
    simp only [add_zero] at hw
    exact ⟨w, hw⟩
  intro φ lost
  have life : Lives L v ℓ √C P0 F N (way L ∅ w) w φ (center v P0 S0 φ fun t => φ t ⬝ᵥ θ) := follows_lives hc (fun _ => rfl) (fun _ => rfl) hw
  have p0 : 0 ≤ p := (h0 z0 (Classical.arbitrary A)).trans (hp _ _)
  have h1 := plans hv hP hℓ (Real.sqrt_nonneg _) p0 life (fun s hs y => (sure_exact hv hP φ N s hs y).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hC) (Real.sqrt_nonneg _))) (fun t => hX _ _) (saves_delay (mv := mv) (z0 := z0) (g := fun z a => f z a ⬝ᵥ θ) h0 hp)
  rw [add_assoc] at h1
  refine ⟨fun t => (life.pick t).1, h1, fun h => ?_⟩
  have h2 := saves_more (mv := mv) (z0 := z0) (g := fun z a => f z a ⬝ᵥ θ) N z0 ∅ (by simp)
  have h3 := plan_le (L := plain mv) (q := fun z a => f z a ⬝ᵥ θ) z0 (w := h) (N := N) fun t _ => mem_univ _
  exact (h3.trans h2).trans h1
end Linear

/-! ### What the features have to tell apart -/

section Features
open Matrix
variable {A : Type*}

/-- **Features of all plans at once, if gains add up.** `u a`: pay of `a` before any practice; `G b a`: what an episode of `b` adds to the pay of `a`, of either sign. Pay after any record is linear in `(u, G)`, so `d = K + K²`, whatever the plan and however often it changes. -/
theorem gain_features [Fintype A] [DecidableEq A] : ∃ f : List A → A → (A ⊕ A × A) → ℝ, ∀ (u : A → ℝ) (G : A → A → ℝ) H a, u a + (H.map fun b => G b a).sum = f H a ⬝ᵥ Sum.elim u fun e => G e.1 e.2 := by
  refine ⟨fun H a => Sum.elim (fun b => if b = a then 1 else 0) fun e => if e.2 = a then (H.count e.1 : ℝ) else 0, fun u G H a => ?_⟩
  have h1 : (H.map fun b => G b a).sum = ∑ b, (H.count b : ℝ) * G b a := by
    induction H with
    | nil => simp
    | cons c H ih =>
      rw [List.map_cons, List.sum_cons, ih]
      have : ∀ b, ((c :: H).count b : ℝ) * G b a = (H.count b : ℝ) * G b a + if c = b then G b a else 0 := fun b => by
        by_cases h : c = b
        · subst h; rw [List.count_cons_self, ite_eq_left rfl]; push_cast; ring
        · rw [List.count_cons_of_ne h, ite_eq_right h, add_zero]
      simp only [this, sum_add_distrib, sum_ite_eq, mem_univ, ite_true]; ring
  rw [h1]
  simp [dotProduct, Fintype.sum_sum_type, Fintype.sum_prod_type, ite_mul]

/-- **What order costs in features.** If each of finitely many records `i` has a world in which it is the only one of them after which pay comes, features for which pay is linear in all these worlds have `d` at least their number. For orders of `S` out of `K` wants that count only as a whole that is `K ^ S`. -/
theorem features_needed {k J : Type*} [Fintype k] [Fintype J] [DecidableEq J] {x θ : J → k → ℝ} (h : ∀ i j, x i ⬝ᵥ θ j = if i = j then 1 else 0) : Fintype.card J ≤ Fintype.card k := by
  classical
  have e : Matrix.of x * (Matrix.of θ)ᵀ = 1 := by ext i j; simpa [Matrix.mul_apply, dotProduct, Matrix.one_apply] using h i j
  have h1 := Matrix.rank_mul_le_right (Matrix.of x) (Matrix.of θ)ᵀ
  rw [e, Matrix.rank_one] at h1
  exact h1.trans ((Matrix.rank_le_card_height _))
end Features

/-! ### An order that is not known: what practice is kept -/

section Order
variable {A : Type*} [DecidableEq A]

/-- Useful practices so far, `x`, after an episode of `a`. Step `j` of the hidden order `σ` wants `M` practices of `σ j`; a practice of anything else, or of a later step, does nothing, and takes nothing away. -/
def grow (σ : ℕ → A) (M x : ℕ) (a : A) : ℕ := if a = σ (x / M) then x + 1 else x

/-- Useful practices of the choices `w` after `t` episodes. -/
def grown (σ : ℕ → A) (M : ℕ) (w : ℕ → A) : ℕ → ℕ
  | 0 => 0
  | t + 1 => grow σ M (grown σ M w t) (w t)

/-- **Without any sign.** Practising the `K` wants in turn has every order of `S` steps done after `K M S` episodes. -/
theorem in_turn {K : ℕ} [NeZero K] (σ : ℕ → Fin K) (M S : ℕ) : M * S ≤ grown σ M (fun t => Fin.ofNat K t) (K * (M * S)) := by
  have up : ∀ t, grown σ M (fun t => Fin.ofNat K t) t ≤ grown σ M (fun t => Fin.ofNat K t) (t + 1) := fun t => by simp only [grown, grow]; split_ifs <;> omega
  have mono := monotone_nat_of_le_succ up
  have key : ∀ n, n ≤ grown σ M (fun t => Fin.ofNat K t) (K * n) := fun n => by
    induction n with
    | zero => exact Nat.zero_le _
    | succ n ih =>
      set x := grown σ M (fun t => Fin.ofNat K t) (K * n)
      by_contra hc
      have hx : ∀ i ≤ K, grown σ M (fun t => Fin.ofNat K t) (K * n + i) = x := fun i hi => by
        have h1 := mono (show K * n ≤ K * n + i by omega)
        have h2 := mono (show K * n + i ≤ K * (n + 1) by rw [Nat.mul_succ]; omega)
        change x ≤ _ at h1; omega
      set b := σ (x / M)
      have h3 := hx (b + 1) b.2
      rw [← add_assoc, grown, hx b b.2.le, grow] at h3
      have : Fin.ofNat K (K * n + b) = b := by ext; simp [Nat.mod_eq_of_lt b.2]
      rw [ite_eq_left this] at h3; omega
  exact key _

/-- An agent `R` sees after each episode what it practised and `see x`, `x` the useful practices so far. Its history and `x` after `t` episodes. -/
def saw {B : Type*} (see : ℕ → B) (σ : ℕ → A) (M : ℕ) (R : List (A × B) → A) : ℕ → List (A × B) × ℕ
  | 0 => ([], 0)
  | t + 1 => let s := saw see σ M R t; let a := R s.1; let x := grow σ M s.2 a; ((a, see x) :: s.1, x)

/-- Its course from history `H` on, if it goes on seeing `b`. -/
def deaf {B : Type*} (b : B) (R : List (A × B) → A) (H : List (A × B)) : ℕ → List (A × B)
  | 0 => H
  | n + 1 => (R (deaf b R H n), b) :: deaf b R H n

/-- How often it practises `a` in the first `n` episodes of that course. -/
def picks {B : Type*} (b : B) (R : List (A × B) → A) (H : List (A × B)) (a : A) (n : ℕ) : ℕ := ((range n).filter fun i => R (deaf b R H i) = a).card

variable {B : Type*} {see : ℕ → B} {M : ℕ} {R : List (A × B) → A}

lemma saw_up (σ : ℕ → A) : Monotone fun t => (saw see σ M R t).2 := monotone_nat_of_le_succ fun t => by simp only [saw, grow]; split_ifs <;> omega

lemma saw_step (σ : ℕ → A) (t : ℕ) : (saw see σ M R (t + 1)).2 ≤ (saw see σ M R t).2 + 1 := by simp only [saw, grow]; split_ifs <;> omega

/-- What comes before step `j` does not depend on what step `j` is. -/
lemma saw_same (hM : 0 < M) {σ : ℕ → A} {j T : ℕ} (a : A) (h : ∀ t < T, (saw see σ M R t).2 < j * M) : ∀ t ≤ T, saw see (Function.update σ j a) M R t = saw see σ M R t := fun t => by
  induction t with
  | zero => intro _; rfl
  | succ t ih =>
    intro ht
    have h1 : (saw see σ M R t).2 / M ≠ j := ((Nat.div_lt_iff_lt_mul hM).2 (h t (by omega))).ne
    simp only [saw, grow, ih (by omega), Function.update_of_ne h1]

lemma div_in {j M y : ℕ} (h : y < M) : (j * M + y) / M = j := by rw [mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, add_zero]

/-- As long as the picks of `a` stay unseen, the agent goes on as if nothing came. -/
lemma saw_deaf {σ : ℕ → A} {j T n : ℕ} {a : A} (hσ : σ j = a) (hT : (saw see σ M R T).2 = j * M) (hc : picks (see (j * M)) R (saw see σ M R T).1 a n < M)
    (hs : ∀ i ≤ picks (see (j * M)) R (saw see σ M R T).1 a n, see (j * M + i) = see (j * M)) :
    ∀ i ≤ n, saw see σ M R (T + i) = (deaf (see (j * M)) R (saw see σ M R T).1 i, j * M + picks (see (j * M)) R (saw see σ M R T).1 a i) := by
  set H := (saw see σ M R T).1
  have mono : ∀ i ≤ n, picks (see (j * M)) R H a i ≤ picks (see (j * M)) R H a n := fun i hi => card_le_card (filter_subset_filter _ (range_subset_range.2 hi))
  intro i
  induction i with
  | zero => intro _; rw [add_zero]; exact Prod.ext rfl (by simp [picks, hT])
  | succ i ih =>
    intro hi
    have h1 := ih (by omega)
    have h2 := mono i (by omega)
    have hd : (j * M + picks (see (j * M)) R H a i) / M = j := div_in (by omega)
    have hp : picks (see (j * M)) R H a (i + 1) = picks (see (j * M)) R H a i + if R (deaf (see (j * M)) R H i) = a then 1 else 0 := by
      unfold picks; rw [range_add_one, filter_insert]; split_ifs with h
      · exact card_insert_of_notMem (by simp)
      · rfl
    have h3 := mono (i + 1) hi
    have hx : grow σ M (j * M + picks (see (j * M)) R H a i) (R (deaf (see (j * M)) R H i)) = j * M + picks (see (j * M)) R H a (i + 1) := by
      rw [grow, hd, hσ, hp]; split_ifs <;> omega
    rw [← add_assoc, saw, h1]
    simp only [hx, deaf, hs _ h3]

/-- The induction over the steps. `E`: episodes that a step can be made to last. -/
lemma hide [Nonempty A] (hM : 0 < M) {E : ℕ} (one : ∀ j H, ∃ a : A, ∀ σ : ℕ → A, σ j = a → ∀ T, (saw see σ M R T).2 = j * M → (saw see σ M R T).1 = H → ∀ n < E, (saw see σ M R (T + n)).2 < (j + 1) * M) :
    ∀ S, ∃ σ : ℕ → A, ∀ t < S * E, (saw see σ M R t).2 < S * M := fun S => by
  induction S with
  | zero => exact ⟨fun _ => Classical.arbitrary A, fun t ht => absurd ht (by simp)⟩
  | succ j ih =>
    obtain ⟨σ, hσ⟩ := ih
    by_cases hr : ∃ T, j * M ≤ (saw see σ M R T).2
    · let T := Nat.find hr
      have hT : j * M ≤ (saw see σ M R T).2 := Nat.find_spec hr
      have hb : ∀ t < T, (saw see σ M R t).2 < j * M := fun t ht => not_le.1 (Nat.find_min hr ht)
      have hTE : j * E ≤ T := by by_contra h; exact absurd hT (not_le.2 (hσ T (by omega)))
      have hx : (saw see σ M R T).2 = j * M := by
        refine le_antisymm ?_ hT
        rcases Nat.eq_zero_or_pos T with h0 | h0
        · rw [h0]; exact Nat.zero_le _
        · have h1 := saw_step (see := see) (M := M) (R := R) σ (T - 1)
          have h2 := hb (T - 1) (by omega)
          rw [Nat.sub_add_cancel h0] at h1; omega
      obtain ⟨a, ha⟩ := one j (saw see σ M R T).1
      have same := saw_same (see := see) (R := R) hM a hb
      refine ⟨Function.update σ j a, fun t ht => ?_⟩
      have hj : j * M < (j + 1) * M := by rw [Nat.succ_mul]; omega
      rcases lt_or_ge t T with h | h
      · rw [same t h.le]; exact (hb t h).trans hj
      · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le h
        refine ha _ (Function.update_self _ _ _) T (by rw [same T le_rfl, hx]) (by rw [same T le_rfl]) n ?_
        rw [Nat.succ_mul] at ht; omega
    · refine ⟨σ, fun t _ => ?_⟩
      have := not_exists.1 hr t
      rw [Nat.succ_mul]; omega

variable [Fintype A] [Nonempty A]

lemma picks_sum (b : B) (H : List (A × B)) (n : ℕ) : ∑ a : A, picks b R H a n = n := by
  have := card_eq_sum_card_fiberwise (s := range n) (t := (univ : Finset A)) (f := fun i => R (deaf b R H i)) fun _ _ => mem_univ _
  rw [card_range] at this; exact this.symm

/-- **A sign at the end of each step is worth nothing, if practice is kept.** Whatever an agent does that sees after each episode how many steps are done, for some order it needs `K M S` episodes: what `in_turn` needs without looking. -/
theorem signs_late (hM : 0 < M) (R : List (A × ℕ) → A) (S : ℕ) : ∃ σ : ℕ → A, ∀ t < S * (Fintype.card A * M), (saw (fun x => x / M) σ M R t).2 < S * M := by
  refine hide hM (fun j H => ?_) S
  obtain ⟨a, ha⟩ : ∃ a, picks ((j * M) / M) R H a (Fintype.card A * M - 1) < M := by
    by_contra hc
    simp only [not_exists, not_lt] at hc
    have h1 := card_nsmul_le_sum univ (fun a => picks ((j * M) / M) R H a (Fintype.card A * M - 1)) M fun a _ => hc a
    rw [picks_sum, card_univ, smul_eq_mul] at h1
    have : 0 < Fintype.card A * M := Nat.mul_pos Fintype.card_pos hM
    omega
  refine ⟨a, fun σ hσ T hx hH n hn => ?_⟩
  subst hH
  have h1 := saw_deaf (n := Fintype.card A * M - 1) hσ hx ha (fun i hi => (div_in (by omega)).trans (Nat.mul_div_cancel _ hM).symm) n (by omega)
  rw [h1, Nat.succ_mul]
  have : picks ((j * M) / M) R (saw (fun x => x / M) σ M R T).1 a n ≤ picks ((j * M) / M) R (saw (fun x => x / M) σ M R T).1 a (Fintype.card A * M - 1) := card_le_card (filter_subset_filter _ (range_subset_range.2 (by omega)))
  exact Nat.add_lt_add_left (this.trans_lt ha) _

/-- **With a sign after each practice** some order still needs `(M + K - 1) S` episodes. -/
theorem signs_soon (hM : 0 < M) (R : List (A × ℕ) → A) (S : ℕ) : ∃ σ : ℕ → A, ∀ t < S * (M + (Fintype.card A - 1)), (saw id σ M R t).2 < S * M := by
  refine hide hM (fun j H => ?_) S
  obtain ⟨a, ha⟩ : ∃ a, picks (id (j * M)) R H a (Fintype.card A - 1) < 1 := by
    by_contra hc
    simp only [not_exists, not_lt] at hc
    have h1 := card_nsmul_le_sum univ (fun a => picks (id (j * M)) R H a (Fintype.card A - 1)) 1 fun a _ => hc a
    rw [picks_sum, card_univ, smul_eq_mul, mul_one] at h1
    have : 0 < Fintype.card A := Fintype.card_pos
    omega
  have ha0 := Nat.lt_one_iff.1 ha
  refine ⟨a, fun σ hσ T hx hH n hn => ?_⟩
  subst hH
  have h1 := saw_deaf (n := Fintype.card A - 1) hσ hx (by omega) (fun i hi => by rw [ha0] at hi; rw [Nat.le_zero.1 hi, add_zero]) (Fintype.card A - 1) le_rfl
  have h2 : (saw id σ M R (T + (Fintype.card A - 1))).2 = j * M := by rw [h1, ha0, add_zero]
  have h3 : ∀ m, (saw id σ M R (T + (Fintype.card A - 1) + m)).2 ≤ j * M + m := fun m => by
    induction m with
    | zero => exact h2.le
    | succ m ih => rw [← add_assoc]; exact (saw_step σ _).trans (by omega)
  rw [Nat.succ_mul]
  rcases le_or_gt n (Fintype.card A - 1) with h | h
  · have := saw_up (see := id) (M := M) (R := R) σ (show T + n ≤ T + (Fintype.card A - 1) by omega)
    simp only at this; omega
  · have := h3 (n - (Fintype.card A - 1))
    rw [show T + (Fintype.card A - 1) + (n - (Fintype.card A - 1)) = T + n by omega] at this; omega

omit [Fintype A] [Nonempty A] [DecidableEq A] in
lemma turn_near {K : ℕ} [NeZero K] {i s : Fin K} (h : i ≠ s) : (s - (i + 1)).val + 1 = (s - i).val := by
  have h1 : s - i ≠ 0 := fun h' => h (sub_eq_zero.1 h').symm
  have e : s - i = (s - (i + 1)) + 1 := by abel
  have h2 : 1 < K := by
    by_contra hc
    have : K = 1 := by have := NeZero.pos K; omega
    subst this; exact h (Subsingleton.elim _ _)
  have h3 : ((1 : Fin K) : ℕ) = 1 := by
    obtain ⟨m, rfl⟩ : ∃ m, K = m + 2 := ⟨K - 2, by omega⟩
    rfl
  have h4 : (s - (i + 1)).val + 1 < K := by
    by_contra hc
    have h5 : (s - (i + 1)).val + 1 = K := by have := (s - (i + 1)).2; omega
    apply h1; rw [e]; ext; rw [Fin.val_add, h3, h5, Nat.mod_self]; rfl
  rw [e, Fin.val_add, h3, Nat.mod_eq_of_lt h4]

/-- Go on with what moved, else take the next. It sees whether the last practice did something. -/
def stick {K : ℕ} [NeZero K] : List (Fin K × ℕ) → Fin K
  | [] => 0
  | [(a, x)] => if 0 < x then a else a + 1
  | (a, x) :: (_, y) :: _ => if y < x then a else a + 1

omit [Fintype A] [Nonempty A] [DecidableEq A] in
/-- **And `(M + K - 1) S` episodes are enough**, for every order, for an agent that knows none of `M`, `S`: go on with what moved, else take the next. -/
theorem stick_done {K : ℕ} [NeZero K] (σ : ℕ → Fin K) (hM : 0 < M) (S : ℕ) : S * M ≤ (saw id σ M stick (S * (M + (K - 1)))).2 := by
  have hK := NeZero.pos K
  -- the account: episodes so far and what is still to be tried are paid by useful practices and by `K - 1` for each step
  have key : ∀ t, let s := saw id σ M stick t; t + (σ (s.2 / M) - stick s.1).val ≤ s.2 + (K - 1) * (s.2 / M) + (K - 1) ∧ (∀ a x H, s.1 = (a, x) :: H → x = s.2) := fun t => by
    induction t with
    | zero => refine ⟨?_, fun a x H h => by simp [saw] at h⟩; have := (σ (0 / M) - stick (saw id σ M stick 0).1).2; simp only [saw] at this ⊢; omega
    | succ t ih =>
      obtain ⟨h1, h2⟩ := ih
      set s := saw id σ M stick t with hs
      have e : saw id σ M stick (t + 1) = ((stick s.1, grow σ M s.2 (stick s.1)) :: s.1, grow σ M s.2 (stick s.1)) := by rw [saw, ← hs]; rfl
      refine ⟨?_, fun a x H h => by rw [e] at h ⊢; simp only [List.cons.injEq, Prod.mk.injEq] at h; exact h.1.2.symm⟩
      have next : stick (saw id σ M stick (t + 1)).1 = if stick s.1 = σ (s.2 / M) then stick s.1 else stick s.1 + 1 := by
        rw [e]
        have hz : s.1 = [] → s.2 = 0 := fun h => by
          cases t with
          | zero => simp [hs, saw]
          | succ t => simp [hs, saw] at h
        rcases hl : s.1 with _ | ⟨⟨b, y⟩, H⟩
        · have := hz hl; simp only [stick, grow, this]; split_ifs <;> first | rfl | omega
        · have := h2 b y H hl
          simp only [grow]; rw [show stick ((stick ((b, y) :: H), _) :: (b, y) :: H) = if y < _ then stick ((b, y) :: H) else stick ((b, y) :: H) + 1 from rfl, this]
          split_ifs <;> first | rfl | (exfalso; omega)
      rw [next, e]
      by_cases h : stick s.1 = σ (s.2 / M)
      · simp only [grow, ite_eq_left h]
        rcases Nat.lt_or_ge ((s.2 + 1) / M) (s.2 / M + 1) with hd | hd
        · have hd' : (s.2 + 1) / M = s.2 / M := le_antisymm (by omega) (Nat.div_le_div_right (by omega))
          rw [hd', h, sub_self]; rw [h, sub_self] at h1; omega
        · have := (σ ((s.2 + 1) / M) - stick s.1).2
          have h3 := Nat.mul_le_mul_left (K - 1) hd
          rw [Nat.mul_succ] at h3; omega
      · simp only [grow, ite_eq_right h]
        have := turn_near h; omega
  by_contra hc
  have hc := not_le.1 hc
  obtain ⟨h1, -⟩ := key (S * (M + (K - 1)))
  set x := (saw id σ M stick (S * (M + (K - 1)))).2
  have h2 : x / M < S := (Nat.div_lt_iff_lt_mul hM).2 hc
  have h3 := Nat.mul_le_mul_left (K - 1) (Nat.succ_le_of_lt h2)
  rw [Nat.mul_succ] at h3
  have h4 : S * (M + (K - 1)) = S * M + (K - 1) * S := by ring
  omega
end Order

/-! ### An order that is not known, where a wrong step undoes the rest -/

section Undone
variable {A : Type*}

/-- An agent that may go on from any record it has saved, and sees only whether it has found the order. After `t` episodes: the records it has, the newest first. `R` reads what it saw, and gives the number of the saved record and the want. -/
noncomputable def tried (σ : List A) (R : List Bool → ℕ × A) : ℕ → List Bool × List (List A)
  | 0 => ([], [[]])
  | t + 1 => let s := tried σ R t; let e := R s.1; let H := e.2 :: s.2.getD e.1 []; (decide (σ <+: H) :: s.1, H :: s.2)

/-- `σ` is found within `T` episodes: some episode ended a run of practice that is `σ`, newest first. -/
def Found (σ : List A) (R : List Bool → ℕ × A) (T : ℕ) : Prop := ∃ t < T, (tried σ R (t + 1)).1.head? = some true

/-- The want and record of episode `t`, as long as nothing was found. -/
def blind (R : List Bool → ℕ × A) : ℕ → List (List A)
  | 0 => [[]]
  | t + 1 => let e := R (List.replicate t false); (e.2 :: (blind R t).getD e.1 []) :: blind R t

lemma tried_blind {σ : List A} {R : List Bool → ℕ × A} {T : ℕ} (h : ∀ t < T, ¬ σ <+: ((blind R (t + 1)).headD [])) : ∀ t ≤ T, tried σ R t = (List.replicate t false, blind R t) := fun t => by
  induction t with
  | zero => intro _; rfl
  | succ t ih =>
    intro ht
    have h1 := h t (by omega)
    simp only [blind, List.headD_cons] at h1
    simp only [tried, ih (by omega), blind, h1, decide_false, List.replicate_succ]

/-- **If only the whole counts, each episode tests one order**, saved weights or not. In `T` episodes an agent that sees nothing before it has found the order finds at most `T` of the `K ^ S` orders of `S` steps. -/
theorem undone [Fintype A] {S : ℕ} (R : List Bool → ℕ × A) (T : ℕ) : (univ.filter fun σ : Fin S → A => Found (List.ofFn σ) R T).card ≤ T := by
  have h : ∀ σ : Fin S → A, Found (List.ofFn σ) R T → ∃ t < T, List.ofFn σ <+: (blind R (t + 1)).headD [] := fun σ ⟨t, ht, e⟩ => by
    by_contra hc
    simp only [not_exists, not_and] at hc
    rw [tried_blind hc (t + 1) (by omega)] at e
    simp [List.replicate_succ] at e
  calc _ ≤ ((range T).image fun t => ((blind R (t + 1)).headD []).take S).card := by
        refine card_le_card_of_injOn (fun σ => List.ofFn σ) (fun σ hσ => ?_) fun σ _ σ' _ e => List.ofFn_injective e
        obtain ⟨t, ht, e⟩ := h σ (mem_filter.1 hσ).2
        have := List.prefix_iff_eq_take.1 e
        rw [List.length_ofFn] at this
        exact mem_coe.2 (mem_image.2 ⟨t, mem_range.2 ht, this.symm⟩)
    _ ≤ T := card_image_le.trans_eq (card_range T)

/-- With lots `ξ`, of chance `p ξ`: for some order the chance to find it within `T` episodes is at most `T / K ^ S`. -/
theorem undone_lots [Fintype A] [Nonempty A] {S : ℕ} {Ξ : Type*} [Fintype Ξ] {p : Ξ → ℝ} (hp : ∀ ξ, 0 ≤ p ξ) (hp1 : ∑ ξ, p ξ = 1) (R : Ξ → List Bool → ℕ × A) (T : ℕ) :
    ∃ σ : Fin S → A, (∑ ξ, p ξ * if Found (List.ofFn σ) (R ξ) T then 1 else 0) ≤ T / (Fintype.card A : ℝ) ^ S := by
  have hK : (0 : ℝ) < (Fintype.card A : ℝ) ^ S := pow_pos (by exact_mod_cast Fintype.card_pos) _
  by_contra hc
  simp only [not_exists, not_le] at hc
  have h1 := sum_lt_sum_of_nonempty (univ_nonempty (α := Fin S → A)) fun σ _ => hc σ
  rw [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul, sum_comm] at h1
  push_cast at h1
  rw [mul_div_cancel₀ _ hK.ne'] at h1
  have h2 : ∑ ξ, ∑ σ : Fin S → A, (p ξ * if Found (List.ofFn σ) (R ξ) T then 1 else 0) ≤ ∑ ξ, p ξ * T := sum_le_sum fun ξ _ => by
    rw [← mul_sum, sum_boole]; exact mul_le_mul_of_nonneg_left (by exact_mod_cast undone (R ξ) T) (hp ξ)
  rw [← sum_mul, hp1, one_mul] at h2
  linarith

/-- **What saving is worth where wrong steps undo.** If progress `x` shows, putting the learner back after a step that undid it makes this the world in which practice is kept (`grow` with `M = 1`): `K S` episodes instead of `K ^ S`. -/
theorem put_back [DecidableEq A] (σ : ℕ → A) (x : ℕ) (a : A) : max x (if a = σ x then x + 1 else 0) = grow σ 1 x a := by
  rw [grow, Nat.div_one]; split_ifs <;> simp
end Undone

/-- The same in pay. The best want of each moment pays 1 in every episode after the order is done. Told the order, one makes `N - M S`; any agent, with a sign after each step, at most `N - K M S` for some order. -/
theorem order_price {A : Type*} [DecidableEq A] [Fintype A] [Nonempty A] {M : ℕ} (hM : 0 < M) (R : List (A × ℕ) → A) (S N : ℕ) :
    ∃ σ : ℕ → A, ((range N).filter fun t => S * M ≤ (saw (fun x => x / M) σ M R t).2).card ≤ N - S * (Fintype.card A * M) ∧ N - S * M ≤ ((range N).filter fun t => S * M ≤ grown σ M (fun t => σ (t / M)) t).card := by
  obtain ⟨σ, hσ⟩ := signs_late hM R S
  refine ⟨σ, ?_, ?_⟩
  · calc _ ≤ (Ico (S * (Fintype.card A * M)) N).card := card_le_card fun t ht => by
          obtain ⟨h1, h2⟩ := mem_filter.1 ht
          refine mem_Ico.2 ⟨?_, mem_range.1 h1⟩
          by_contra h; exact absurd h2 (not_le.2 (hσ t (by omega)))
      _ = _ := Nat.card_Ico _ _
  · have e : ∀ t, grown σ M (fun t => σ (t / M)) t = t := fun t => by
      induction t with
      | zero => rfl
      | succ t ih => rw [grown, ih, grow, ite_eq_left rfl]
    calc _ = (Ico (S * M) N).card := (Nat.card_Ico _ _).symm
      _ ≤ _ := card_le_card fun t ht => by
          obtain ⟨h1, h2⟩ := mem_Ico.1 ht
          exact mem_filter.2 ⟨mem_range.2 h2, by rw [e]; exact h1⟩

/-! ### Without noise: each surprise once -/

section Exact
open Matrix
variable {Ω Z A : Type*} {L : Learner Z A} {q : Ω → Z → A → ℝ} {o : Ω} {N : ℕ} {c : ℝ}

/-- One life in the world `o`, one of a class with pays `q`. `b s`: the world that is believed from time `s` on, one that fits all pay seen so far, and of these the one with the best plan. `τ t`: when the belief of time `t` was taken; anew only after a pay that it did not foretell. -/
structure Believes (L : Learner Z A) (q : Ω → Z → A → ℝ) (o : Ω) (N : ℕ) (z : ℕ → Z) (w : ℕ → A) (b : ℕ → Ω) (τ : ℕ → ℕ) : Prop where
  move : ∀ t, z (t + 1) = L.mv (z t) (w t)
  start : τ 0 = 0
  renew : ∀ t, τ (t + 1) = if q (b (τ t)) (z t) (w t) = q o (z t) (w t) then τ t else t + 1
  pick : ∀ t, First L (q (b (τ t))) (N - t) (z t) (w t)
  fits : ∀ s, ∀ j < s, q (b s) (z j) (w j) = q o (z j) (w j)
  most : ∀ s ω, (∀ j < s, q ω (z j) (w j) = q o (z j) (w j)) → best L (q ω) (N - s) (z s) ≤ best L (q (b s)) (N - s) (z s)

variable {z : ℕ → Z} {w : ℕ → A} {b : ℕ → Ω} {τ : ℕ → ℕ}

lemma Believes.le (h : Believes L q o N z w b τ) : ∀ t, τ t ≤ t
  | 0 => h.start.le
  | t + 1 => by rw [h.renew]; split_ifs; exacts [(h.le t).trans t.le_succ, le_rfl]

/-- Since the belief was taken it has foretold every pay. -/
lemma Believes.told (h : Believes L q o N z w b τ) : ∀ t, ∀ j < t, q (b (τ t)) (z j) (w j) = q o (z j) (w j) := fun t => by
  induction t with
  | zero => intro j hj; exact absurd hj (Nat.not_lt_zero _)
  | succ t ih =>
    intro j hj
    rw [h.renew]
    split_ifs with e
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h1 | rfl
      · exact ih j h1
      · exact e
    · exact h.fits _ j hj

lemma Believes.keep (h : Believes L q o N z w b τ) {t : ℕ} : ∀ n, τ (t + n) ≤ t → τ (t + n) = τ t := fun n => by
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro hn
    rw [← add_assoc, h.renew] at hn ⊢
    split_ifs at hn ⊢ with e
    · exact ih hn
    · omega

/-- **All that is lost is lost by the last surprise.** Against the best plan of all, told the world: at most `c` for each episode up to the last pay that was not foretold. `Delays` holds with the largest pay `c` if nothing is spoilt or weights are saved. -/
theorem surprises (h : Believes L q o N z w b τ) (delay : Delays L (q o) c) : best L (q o) N (z 0) ≤ ∑ t ∈ range N, q o (z t) (w t) + c * τ N := by
  have a1 : ∀ T ≤ N, best L (q o) N (z 0) ≤ ∑ t ∈ range T, q o (z t) (w t) + c * T + best L (q o) (N - T) (z T) := fun T => by
    induction T with
    | zero => intro _; simp
    | succ T ih =>
      intro hT
      have h1 := ih (by omega)
      have h2 := delay (N - (T + 1)) (z T) (w T) (h.pick T).1
      rw [show N - (T + 1) + 1 = N - T by omega, ← h.move] at h2
      rw [sum_range_succ]; push_cast; linarith
  set T := τ N
  have hT : T ≤ N := h.le N
  have hτ : ∀ t, T ≤ t → t ≤ N → τ t = T := fun t h1 h2 => by
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le h2
    exact (h.keep n h1).symm
  have hb : ∀ j < N, q (b T) (z j) (w j) = q o (z j) (w j) := h.told N
  have a2 : ∀ n, T + n ≤ N → best L (q (b T)) (N - T) (z T) = ∑ i ∈ range n, q o (z (T + i)) (w (T + i)) + best L (q (b T)) (N - (T + n)) (z (T + n)) := fun n => by
    induction n with
    | zero => intro _; simp
    | succ n ih =>
      intro hn
      have h1 := (h.pick (T + n)).2 (by omega)
      rw [hτ (T + n) (by omega) (by omega), ← h.move, hb _ (by omega), show N - (T + n) - 1 = N - (T + (n + 1)) by omega] at h1
      rw [ih (by omega), h1, sum_range_succ, ← add_assoc]; ring_nf
  obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le hT
  have h1 := a1 T hT
  have h2 := h.most T o fun _ _ => rfl
  have h3 := a2 n hn.ge
  rw [← hn, Nat.sub_self] at h3
  have h4 : ∑ t ∈ range N, q o (z t) (w t) = ∑ t ∈ range T, q o (z t) (w t) + ∑ i ∈ range n, q o (z (T + i)) (w (T + i)) := by conv_lhs => rw [hn, sum_range_add]
  simp only [best, add_zero] at h3
  linarith

/-- **At most `d` surprises**, if pay is linear in `d` features, whatever the number of worlds, plans and changes of wants: a surprise is a new direction. -/
theorem surprises_few {k : Type*} [Fintype k] {f : Z → A → k → ℝ} {θ : Ω → k → ℝ} (hq : ∀ ω z a, q ω z a = f z a ⬝ᵥ θ ω) (h : Believes L q o N z w b τ) (T : ℕ) : ((range T).filter fun t => τ (t + 1) = t + 1).card ≤ Fintype.card k := by
  let V : ℕ → Submodule ℝ (k → ℝ) := fun t => Submodule.span ℝ ((fun j => f (z j) (w j)) '' {j | j < t})
  have up : ∀ t, V t ≤ V (t + 1) := fun t => Submodule.span_mono (Set.image_mono fun j (hj : j < t) => Nat.lt_succ_of_lt hj)
  have new : ∀ t, τ (t + 1) = t + 1 → f (z t) (w t) ∉ V t := fun t ht hm => by
    have h1 : q (b (τ t)) (z t) (w t) ≠ q o (z t) (w t) := fun e => by rw [h.renew, ite_eq_left e] at ht; have := h.le t; omega
    apply h1
    rw [hq, hq]
    refine Submodule.span_induction (p := fun x _ => x ⬝ᵥ θ (b (τ t)) = x ⬝ᵥ θ o) ?_ (by simp) (fun x y _ _ h1 h2 => by rw [add_dotProduct, add_dotProduct, h1, h2]) (fun r x _ h1 => by rw [smul_dotProduct, smul_dotProduct, h1]) hm
    rintro _ ⟨j, hj, rfl⟩
    have := h.told t j hj
    rwa [hq, hq] at this
  have key : ((range T).filter fun t => τ (t + 1) = t + 1).card ≤ Module.finrank ℝ (V T) := by
    induction T with
    | zero => simp
    | succ T ih =>
      rw [range_add_one, filter_insert]
      split_ifs with e
      · rw [card_insert_of_notMem (by simp)]
        have : V T < V (T + 1) := lt_of_le_of_ne (up T) fun e' => new T e (by rw [e']; exact Submodule.subset_span ⟨T, Nat.lt_succ_self T, rfl⟩)
        have := Submodule.finrank_lt_finrank_of_lt this
        omega
      · exact ih.trans (Submodule.finrank_mono (up T))
  exact key.trans ((Submodule.finrank_le _).trans_eq (Module.finrank_fintype_fun_eq_card ℝ))

/-- If no belief that fails takes longer than `M` episodes to fail, the last surprise comes within `d M` episodes of the start. So the loss is at most `c d M`: the number of features, times how long one of them can stay silent. -/
theorem surprises_rate {k : Type*} [Fintype k] {f : Z → A → k → ℝ} {θ : Ω → k → ℝ} {M : ℕ} (hq : ∀ ω z a, q ω z a = f z a ⬝ᵥ θ ω) (h : Believes L q o N z w b τ) (hc : 0 ≤ c) (delay : Delays L (q o) c) (soon : ∀ t < N, τ (t + 1) = t + 1 → t + 1 - τ t ≤ M) :
    best L (q o) N (z 0) ≤ ∑ t ∈ range N, q o (z t) (w t) + c * (Fintype.card k * M) := by
  have key : ∀ T ≤ N, τ T ≤ ((range T).filter fun t => τ (t + 1) = t + 1).card * M := fun T => by
    induction T with
    | zero => intro _; rw [h.start]; exact Nat.zero_le _
    | succ T ih =>
      intro hT
      have h1 := ih (by omega)
      rw [range_add_one, filter_insert]
      split_ifs with e
      · have h2 := soon T (by omega) e
        rw [card_insert_of_notMem (by simp), e, Nat.succ_mul]; omega
      · have : τ (T + 1) = τ T := by have h3 := h.renew T; split_ifs at h3 with h4; exacts [h3, absurd h3 e]
        rw [this]; exact h1
  have h1 : (τ N : ℝ) ≤ Fintype.card k * M := by exact_mod_cast (key N le_rfl).trans (Nat.mul_le_mul_right M (surprises_few hq h N))
  linarith [surprises h delay, mul_le_mul_of_nonneg_left h1 hc]

/-- **The rule exists**, for every finite class of worlds and every learner, and it is one rule for all of them: what is believed is a function `g` of the worlds that still fit, the episodes left and the state, and what is done a function `c` of the world believed. -/
theorem believes_exists [Finite Ω] [Nonempty Ω] [Nonempty A] (L : Learner Z A) (q : Ω → Z → A → ℝ) (N : ℕ) (z0 : Z) :
    ∃ (g : Set Ω → ℕ → Z → Ω) (c : (Z → A → ℝ) → ℕ → Z → A), ∀ o, ∃ w b τ, let z := way L z0 w
      Believes L q o N z w b τ ∧ (∀ s, b s = g {ω | ∀ j < s, q ω (z j) (w j) = q o (z j) (w j)} (N - s) (z s)) ∧ ∀ t, w t = c (q (b (τ t))) (N - t) (z t) := by
  choose c hc using first_exists L
  refine ⟨fun E n z => Classical.epsilon fun ω => ω ∈ E ∧ ∀ ω' ∈ E, best L (q ω') n z ≤ best L (q ω) n z, c, fun o => ?_⟩
  let C : (ℕ → A) → ℕ → Set Ω := fun w s => {ω | ∀ j < s, q ω (way L z0 w j) (w j) = q o (way L z0 w j) (w j)}
  let B : (ℕ → A) → ℕ → Ω := fun w s => Classical.epsilon fun ω => ω ∈ C w s ∧ ∀ ω' ∈ C w s, best L (q ω') (N - s) (way L z0 w s) ≤ best L (q ω) (N - s) (way L z0 w s)
  have hB : ∀ w s, B w s ∈ C w s ∧ ∀ ω' ∈ C w s, best L (q ω') (N - s) (way L z0 w s) ≤ best L (q (B w s)) (N - s) (way L z0 w s) := fun w s => by
    obtain ⟨ω, h1, h2⟩ := Set.exists_max_image (C w s) (fun ω => best L (q ω) (N - s) (way L z0 w s)) (Set.toFinite _) ⟨o, fun _ _ => rfl⟩
    exact Classical.epsilon_spec (p := fun ω => ω ∈ C w s ∧ ∀ ω' ∈ C w s, best L (q ω') (N - s) (way L z0 w s) ≤ best L (q ω) (N - s) (way L z0 w s)) ⟨ω, h1, h2⟩
  let T : (ℕ → A) → ℕ → ℕ := fun w t => Nat.rec 0 (fun t s => if q (B w s) (way L z0 w t) (w t) = q o (way L z0 w t) (w t) then s else t + 1) t
  have hT : ∀ w t, T w (t + 1) = if q (B w (T w t)) (way L z0 w t) (w t) = q o (way L z0 w t) (w t) then T w t else t + 1 := fun _ _ => rfl
  have Tle : ∀ w t, T w t ≤ t := fun w t => by
    induction t with
    | zero => exact le_rfl
    | succ t ih => rw [hT]; split_ifs <;> omega
  have cB : ∀ w w' s, (∀ u < s, w u = w' u) → B w s = B w' s := fun w w' s h => by
    have h1 : C w s = C w' s := by
      ext ω; refine forall₂_congr fun j hj => ?_
      rw [h j hj, way_congr fun u hu => h u (by omega)]
    simp only [B, h1, way_congr h]
  have cT : ∀ w w' t, (∀ u < t, w u = w' u) → T w t = T w' t := fun w w' t => by
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro h
      have h1 := ih fun u hu => h u (by omega)
      rw [hT, hT, h1, cB w w' _ fun u hu => h u (by have := Tle w' t; omega), h t (by omega), way_congr fun u hu => h u (by omega)]
  obtain ⟨w, hw⟩ := LifeList.exists_seq (fun w t => c (q (B w (T w t))) (N - t) (way L z0 w t)) fun w w' t h => by
    simp only [cT w w' t h, cB w w' (T w' t) fun u hu => h u (by have := Tle w' t; omega), way_congr h]
  refine ⟨w, B w, T w, ⟨fun _ => rfl, rfl, hT w, fun t => ?_, fun s => (hB w s).1, fun s ω hω => (hB w s).2 ω hω⟩, fun _ => rfl, hw⟩
  have := hc (q (B w (T w t))) (N - t) (way L z0 w t)
  rw [← hw t] at this; exact this

/-- **All of it at once, for any learner.** No noise, saved weights, any finite class of worlds with pay in `[0, p]` that is linear in `d` features. One rule, `g` and `c`, fixed before the world. It loses to every plan, of any number of changes of wants, that was told the world, at most `p` for each episode up to the last surprise, and there are at most `d` surprises. -/
theorem exact_plans [Finite Ω] [Nonempty Ω] [Fintype A] [Nonempty A] {k : Type*} [Fintype k] {p : ℝ} (mv : Z → A → Z) (z0 : Z) (f : Z → A → k → ℝ) (θ : Ω → k → ℝ) (hθ : ∀ o z a, 0 ≤ f z a ⬝ᵥ θ o ∧ f z a ⬝ᵥ θ o ≤ p) (N : ℕ) :
    let L := saves mv z0; let q := fun ω (_ : Finset Z) (e : Z × A) => f e.1 e.2 ⬝ᵥ θ ω
    ∃ (g : Set Ω → ℕ → Finset Z → Ω) (c : (Finset Z → Z × A → ℝ) → ℕ → Finset Z → Z × A), ∀ o, ∃ (w : ℕ → Z × A) (b : ℕ → Ω) (τ : ℕ → ℕ), let z := way L ∅ w
      (Believes L q o N z w b τ ∧ (∀ s, b s = g {ω | ∀ j < s, q ω (z j) (w j) = q o (z j) (w j)} (N - s) (z s)) ∧ ∀ t, w t = c (q (b (τ t))) (N - t) (z t)) ∧
      ((range N).filter fun t => τ (t + 1) = t + 1).card ≤ Fintype.card k ∧ best L (q o) N ∅ ≤ ∑ t ∈ range N, f (w t).1 (w t).2 ⬝ᵥ θ o + p * τ N ∧
      ∀ h : ℕ → A, ∑ t ∈ range N, f (way (plain mv) z0 h t) (h t) ⬝ᵥ θ o ≤ ∑ t ∈ range N, f (w t).1 (w t).2 ⬝ᵥ θ o + p * τ N := by
  intro L q
  have : Nonempty (Z × A) := ⟨(z0, Classical.arbitrary A)⟩
  obtain ⟨g, c, all⟩ := believes_exists L q N ∅
  refine ⟨g, c, fun o => ?_⟩
  obtain ⟨w, b, τ, hw⟩ := all o
  have h1 := surprises (q := q) hw.1 (saves_delay (mv := mv) (z0 := z0) (g := fun z a => f z a ⬝ᵥ θ o) (fun z a => (hθ o z a).1) fun z a => (hθ o z a).2)
  refine ⟨w, b, τ, hw, surprises_few (f := fun (_ : Finset Z) (e : Z × A) => f e.1 e.2) (fun _ _ _ => rfl) hw.1 N, h1, fun h => ?_⟩
  have h2 := saves_more (mv := mv) (z0 := z0) (g := fun z a => f z a ⬝ᵥ θ o) N z0 ∅ (by simp)
  have h3 := plan_le (L := plain mv) (q := fun z a => f z a ⬝ᵥ θ o) z0 (w := h) (N := N) fun t _ => mem_univ _
  exact (h3.trans h2).trans h1
end Exact

/-! ### What saving is worth, and what is left of `one_want` -/

section Worth
/-- The first practice decides for ever: state `none` before it, then the want it was. -/
def firstOnly (z : Option Bool) (a : Bool) : Option Bool := some (z.getD a)

/-- In world `b` an episode pays 1 if the first practice was of `b`. -/
noncomputable def firstPays (b : Bool) (z : Option Bool) (a : Bool) : ℝ := if z.getD a = b then 1 else 0

/-- State and what was seen, for an agent `R` that cannot go back. -/
noncomputable def oneWay (b : Bool) (R : List (Bool × ℝ) → Bool) : ℕ → Option Bool × List (Bool × ℝ)
  | 0 => (none, [])
  | t + 1 => let s := oneWay b R t; let a := R s.2; (firstOnly s.1 a, (a, firstPays b s.1 a) :: s.2)

/-- What it sees, if it can go back to the first state, and does so in every episode. -/
noncomputable def goBack (b : Bool) (R : List (Bool × ℝ) → Bool) : ℕ → List (Bool × ℝ)
  | 0 => []
  | t + 1 => let H := goBack b R t; let a := R H; (a, firstPays b none a) :: H

/-- **Saving can be worth the whole life.** Every agent that cannot go back makes nothing in one of two worlds, where the right want makes `N`. With the first weights saved one rule makes at least `N - 1` in both. -/
theorem spoilt (N : ℕ) : (∀ R, ∃ b, ((oneWay b R N).2.map Prod.snd).sum = 0) ∧ (∀ b, total (fun H a => firstPays b (H.getLast?) a) (fun _ => b) N = N) ∧ ∃ R, ∀ b, (N : ℝ) - 1 ≤ ((goBack b R N).map Prod.snd).sum := by
  refine ⟨fun R => ⟨!R [], ?_⟩, fun b => ?_, fun H => match H.getLast? with | none => true | some e => if e.2 = 1 then true else false, fun b => ?_⟩
  · have h : ∀ t, ((oneWay (!R []) R t).2.map Prod.snd).sum = 0 ∧ (oneWay (!R []) R t).1 = if t = 0 then none else some (R []) := fun t => by
      induction t with
      | zero => simp [oneWay]
      | succ t ih =>
        cases t with
        | zero => simp [oneWay, firstOnly, firstPays]
        | succ t =>
          have h1 := ih.2
          rw [ite_eq_right (Nat.succ_ne_zero t)] at h1
          rw [oneWay]; simp only [h1, firstOnly, firstPays, Option.getD_some, List.map_cons, List.sum_cons, ih.1]; simp
    exact (h N).1
  · have : ∀ t, ((List.replicate t b).getLast?).getD b = b := fun t => by cases t <;> simp [List.getLast?_replicate]
    simp [total, record_const, firstPays, this]
  · set R : List (Bool × ℝ) → Bool := fun H => match H.getLast? with | none => true | some e => if e.2 = 1 then true else false
    have h : ∀ t, (t = 0 ∨ (goBack b R t).getLast? = some (true, firstPays b none true)) ∧ (t : ℝ) - 1 ≤ ((goBack b R t).map Prod.snd).sum ∧ 0 ≤ ((goBack b R t).map Prod.snd).sum := fun t => by
      induction t with
      | zero => simp [goBack]
      | succ t ih =>
        obtain ⟨h1, h2, h3⟩ := ih
        rcases Nat.eq_zero_or_pos t with rfl | ht
        · refine ⟨Or.inr (by simp [goBack, R]), ?_, ?_⟩ <;> cases b <;> simp [goBack, R, firstPays]
        · have h1 := h1.resolve_left ht.ne'
          have hr : R (goBack b R t) = b := by simp only [R, h1]; cases b <;> simp [firstPays]
          refine ⟨Or.inr ?_, ?_, ?_⟩
          · rw [goBack]; simp only [List.getLast?_cons, h1]; simp
          all_goals
            rw [goBack]; simp only [hr, List.map_cons, List.sum_cons, firstPays, Option.getD_none, ite_true]; push_cast; linarith
    exact (h N).2.1

/-- **Plans from the same state are wants that stay as they are.** Every block of `H` episodes starts from the saved state `z0`. Then a plan `h` of `H` episodes, one of `K ^ H`, has fixed features `x h`, their sum over the block, and the loss over `n` blocks is that of a linear bandit, without broken promises (`LifeList.life_still`). The price: it is
compared with the best block started from `z0` again and again, not with the best plan of the whole life. -/
theorem blocks {k Z A : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] {v ℓ β X : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (mv : Z → A → Z) (z0 : Z) (f : Z → A → k → ℝ) (H n : ℕ) {φ S : ℕ → k → ℝ} {w : ℕ → ℕ → A} :
    let x : (ℕ → A) → k → ℝ := fun h => ∑ j ∈ range H, f (way (plain mv) z0 h j) (h j)
    (∀ t < n, ∀ a, LifeList.claim β (LifeList.cov v P0 φ) S (fun t a => ((n : ℝ) - t) • x a) (LifeList.fresh v ℓ P0 φ t) t a ≤ LifeList.claim β (LifeList.cov v P0 φ) S (fun t a => ((n : ℝ) - t) • x a) (LifeList.fresh v ℓ P0 φ t) t (w t)) →
    LifeList.Sure β (LifeList.cov v P0 φ) S θ n → (∀ t < n, φ t = x (w t)) → (∀ t, φ t ⬝ᵥ P0.mulVec (φ t) ≤ X) → ∀ h : ℕ → A,
    n * ∑ j ∈ range H, f (way (plain mv) z0 h j) (h j) ⬝ᵥ θ ≤ ∑ t ∈ range n, φ t ⬝ᵥ θ + 2 * β * √(n * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (LifeList.cov v P0 φ n).det)))) := by
  intro x pick sure hφ hX h
  have h1 := LifeList.life_still hv hP hℓ hβ pick sure hφ hX (fun t => φ t ⬝ᵥ θ) h
  simp only [sub_self, sum_const_zero, zero_add] at h1
  have h2 : x h ⬝ᵥ θ = ∑ j ∈ range H, f (way (plain mv) z0 h j) (h j) ⬝ᵥ θ := sum_dotProduct _ _ _
  rw [h2] at h1; linarith

/-- **`OneLife.bayes` without `one_want`.** `Q ω`: pay in world `ω` of any other agent, the Bayes-optimal one or one told the world: whatever it does there is a plan of the learner `L`, which may be one with saved weights. `G ω z a`: pay of an episode there. If off a set of chance `δ` the life is within `l` of the best of all
plans, it is within `l + δ U` of that agent, on average over the prior. -/
theorem bayes_plans {Ω Z A : Type*} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω} [MeasureTheory.IsProbabilityMeasure μ] {L : Learner Z A} {z0 : Z} {G : Ω → Z → A → ℝ} {N : ℕ} {Q got : Ω → ℝ} {l U δ : ℝ} {E : Set Ω} (mE : MeasurableSet E) (hE : μ.real E ≤ δ) (hU : 0 ≤ U)
    (iQ : MeasureTheory.Integrable Q μ) (ig : MeasureTheory.Integrable got μ) (g0 : ∀ ω, 0 ≤ got ω) (hl : 0 ≤ l) (hQU : ∀ ω, Q ω ≤ U) (some_plan : ∀ ω, ∃ h : ℕ → A, (∀ t < N, h t ∈ L.menu (way L z0 h t)) ∧ Q ω ≤ ∑ t ∈ range N, G ω (way L z0 h t) (h t))
    (near : ∀ ω ∉ E, best L (G ω) N z0 ≤ got ω + l) : ∫ ω, Q ω ∂μ ≤ ∫ ω, got ω ∂μ + l + δ * U := by
  have := OneLife.bayes (B := fun ω => best L (G ω) N z0) (L := l) (e := 0) mE hE hU iQ ig g0 hl le_rfl hQU (fun ω => ?_) near
  · linarith
  · obtain ⟨h, hm, hh⟩ := some_plan ω
    rw [add_zero]; exact hh.trans (plan_le z0 hm)
end Worth

/-! ### A late surprise costs little, but the rule may leave out an early test -/

section Late
variable {Ω Z A : Type*} {L : Learner Z A} {q : Ω → Z → A → ℝ} {o : Ω} {N : ℕ} {c p : ℝ} {z : ℕ → Z} {w : ℕ → A} {b : ℕ → Ω} {τ : ℕ → ℕ}

lemma best_le {q : Z → A → ℝ} (hp : ∀ z a, q z a ≤ p) : ∀ n z, best L q n z ≤ n * p
  | 0, _ => by simp [best]
  | n + 1, z => sup'_le _ _ fun a _ => by push_cast; linarith [hp z a, best_le hp n (L.mv z a)]

lemma best_nonneg {q : Z → A → ℝ} (h0 : ∀ z a, 0 ≤ q z a) : ∀ n z, 0 ≤ best L q n z
  | 0, _ => le_rfl
  | n + 1, z => by obtain ⟨a, ha⟩ := L.ne z; exact (add_nonneg (h0 z a) (best_nonneg h0 n _)).trans (best_ge n ha)

/-- **A late surprise costs little.** `p`: the largest pay in any world of the class. A surprise in episode `t` costs one episode, and beyond that no more than the phase was long, nor more than `p` for each episode that is left. With `surprises` the last surprise alone would cost `p t`. -/
theorem surprises_late (h : Believes L q o N z w b τ) (h0 : ∀ z a, 0 ≤ q o z a) (hp : ∀ ω z a, q ω z a ≤ p) (hc : 0 ≤ c) (delay : Delays L (q o) c) :
    best L (q o) N (z 0) ≤ ∑ t ∈ range N, q o (z t) (w t) + ∑ t ∈ range N, if τ (t + 1) = t + 1 then p + min (((t : ℝ) + 1 - τ t) * c) ((N - (t + 1) : ℕ) * p) else 0 := by
  have p0 : 0 ≤ p := (h0 (z 0) (w 0)).trans (hp _ _ _)
  have hτ : ∀ t, τ (t + 1) = τ t ∨ τ (t + 1) = t + 1 := fun t => by rw [h.renew]; split_ifs <;> simp
  have old : ∀ t, ¬ τ (t + 1) = t + 1 → q (b (τ t)) (z t) (w t) = q o (z t) (w t) := fun t ht => by
    by_contra e; exact ht (by rw [h.renew, ite_eq_right e])
  have h1 := account (L := L) (q := q o) (Q := fun s => q (b s)) (err := fun t => if τ (t + 1) = t + 1 then p else 0) h.move h.start hτ h.pick (fun t _ => ?_) (fun t => by split_ifs <;> linarith) (fun t _ _ => h.most t o fun _ _ => rfl) hc delay
  · refine h1.trans ?_
    rw [add_assoc, ← sum_add_distrib]
    refine add_le_add le_rfl (sum_le_sum fun t _ => ?_)
    unfold dashed LifeList.broken
    split_ifs with e
    · refine add_le_add le_rfl (min_le_min (by push_cast; exact le_rfl) ?_)
      linarith [best_le (L := L) (hp (b (τ t))) (N - (t + 1)) (z (t + 1)), best_nonneg (L := L) h0 (N - (t + 1)) (z (t + 1))]
    · rw [add_zero]
  · by_cases e : τ (t + 1) = t + 1
    · rw [ite_eq_left e]; linarith [hp (b (τ t)) (z t) (w t), h0 (z t) (w t)]
    · rw [ite_eq_right e, add_zero, old t e]
end Late

/-! ### A test that is left out -/
section Skipped

/-- What may be done: prepare, use what was prepared, or earn. -/
inductive Three | prepare | use | earn
  deriving DecidableEq

open Three

/-- Use after `x` preparations, if it works: `η` from the first on, 1 from the `n`-th on. -/
noncomputable def works (n : ℕ) (η : ℝ) (x : ℕ) : ℝ := if n ≤ x then 1 else if 1 ≤ x then η else 0

/-- Two worlds: preparing works, or it does not. Earning pays `s` in both. -/
noncomputable def pays (n : ℕ) (η s : ℝ) (o : Bool) (x : ℕ) : Three → ℝ
  | prepare => 0
  | use => if o then works n η x else 0
  | earn => s

/-- The state counts the preparations. Nothing is ever undone. -/
def preps : Learner ℕ Three := ⟨fun _ => {prepare, use, earn}, fun _ => ⟨prepare, by simp⟩, fun x a => match a with | prepare => x + 1 | _ => x⟩

variable {n m : ℕ} {η s : ℝ}

lemma in_menu (x : ℕ) (a : Three) : a ∈ preps.menu x := by cases a <;> simp [preps]

lemma works_le (h0 : 0 ≤ η) (h1 : η ≤ s) (h2 : s ≤ 1) (x : ℕ) : 0 ≤ works n η x ∧ works n η x ≤ 1 ∧ (x < n → works n η x ≤ s) := by
  unfold works; split_ifs with a b
  · exact ⟨zero_le_one, le_rfl, fun h => absurd a (by omega)⟩
  · exact ⟨h0, h1.trans h2, fun _ => h1⟩
  · exact ⟨le_rfl, zero_le_one, fun _ => h0.trans h1⟩

/-- Where it works, no plan makes more than 1 for each episode after the preparations that are missing, or `s` for each. -/
lemma best_works (h0 : 0 ≤ η) (h1 : η ≤ s) (h2 : s ≤ 1) : ∀ r x, best preps (pays n η s true) r x ≤ max ((r : ℝ) - (n - x : ℕ)) (r * s)
  | 0, x => by simp [best]
  | r + 1, x => sup'_le _ _ fun a _ => by
    have h3 := works_le (n := n) h0 h1 h2 x
    have s0 := h0.trans h1
    have ih := fun y => best_works h0 h1 h2 r y
    cases a with
    | prepare =>
      have h4 := ih (x + 1)
      simp only [pays, preps, zero_add] at h4 ⊢
      refine h4.trans (max_le_max ?_ ?_)
      · have : ((n - x : ℕ) : ℝ) ≤ (n - (x + 1) : ℕ) + 1 := by exact_mod_cast (by omega : n - x ≤ n - (x + 1) + 1)
        push_cast; linarith
      · push_cast; linarith
    | use =>
      have h4 := ih x
      simp only [pays, preps, ite_true] at h4 ⊢
      rcases lt_or_ge x n with hx | hx
      · have := h3.2.2 hx
        rcases le_max_iff.1 h4 with h | h
        · refine le_max_of_le_left ?_; push_cast; linarith
        · refine le_max_of_le_right ?_; push_cast; linarith
      · refine le_max_of_le_left ?_
        have e : ((n - x : ℕ) : ℝ) = 0 := by exact_mod_cast (by omega : n - x = 0)
        rw [e, sub_zero] at h4 ⊢
        have : (r : ℝ) * s ≤ r := mul_le_of_le_one_right (Nat.cast_nonneg _) h2
        rw [max_eq_left this] at h4
        push_cast; linarith
    | earn =>
      have h4 := ih x
      simp only [pays, preps] at h4 ⊢
      rcases le_max_iff.1 h4 with h | h
      · refine le_max_of_le_left ?_; push_cast; linarith
      · refine le_max_of_le_right ?_; push_cast; linarith

/-- Preparing until it is done and then using makes all of that. -/
lemma best_prep (n : ℕ) (m : ℕ) : ∀ x ≤ n, (m : ℝ) ≤ best preps (pays n η s true) (n - x + m) x := by
  have full : ∀ m : ℕ, (m : ℝ) ≤ best preps (pays n η s true) m n := fun m => by
    induction m with
    | zero => simp [best]
    | succ m ih =>
      refine le_trans ?_ (best_ge (L := preps) (q := pays n η s true) m (in_menu n use))
      rw [show preps.mv n use = n from rfl]; simp only [pays, works, le_refl, ite_true]; push_cast; linarith
  suffices h : ∀ j x, x + j = n → (m : ℝ) ≤ best preps (pays n η s true) (j + m) x by
    exact fun x hx => h (n - x) x (by omega)
  intro j
  induction j with
  | zero => intro x hx; rw [show x = n by omega, zero_add]; exact full m
  | succ j ih =>
    intro x hx
    rw [show j + 1 + m = (j + m) + 1 by omega]
    refine (ih (x + 1) (by omega)).trans (le_trans ?_ (best_ge (L := preps) (q := pays n η s true) (j + m) (in_menu x prepare)))
    simp [pays, preps]

/-- Where it does not work, earning is all there is. -/
lemma best_fails (hs : 0 ≤ s) : ∀ r x, best preps (pays n η s false) r x = r * s
  | 0, x => by simp [best]
  | r + 1, x => by
    refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans ?_ (best_ge (L := preps) (q := pays n η s false) r (in_menu x earn)))
    · rw [best_fails hs r]; cases a <;> simp only [pays, Bool.false_eq_true, ite_false] <;> push_cast <;> linarith
    · rw [best_fails hs r]; simp only [pays]; push_cast; linarith

/-- **The best world is believed and the test left out.** Two worlds, no noise, nothing undone, `n + m` episodes. Where preparing does not work, every life of the rule of `surprises`, however ties are broken, prepares `n` times before it finds out, and makes at most `m s`; the best plan makes `(n + m) s`. With `n` large against `m` that is as small a share as one likes.
Yet one preparation and one use tell the worlds apart, if `η > 0`: the two plans `h` begin alike, are told apart by the second pay, and lose at most 2 in either world. So here the loss is not in the bound but in the rule, and an agent that weighs both worlds makes nearly all. -/
theorem tests_skipped (hn : 1 ≤ n) (hm : 1 ≤ m) (h0 : 0 < η) (h1 : η ≤ s) (h2 : s < 1) (hs : (n + m) * s < m) :
    (∀ z w b τ, Believes preps (pays n η s) false (n + m) z w b τ → z 0 = 0 → ∑ t ∈ range (n + m), pays n η s false (z t) (w t) ≤ m * s) ∧
    best preps (pays n η s false) (n + m) 0 = (n + m : ℕ) * s ∧
    ∃ h : Bool → ℕ → Three, h true 0 = h false 0 ∧ h true 1 = h false 1 ∧ pays n η s true (way preps 0 (h true) 1) (h true 1) ≠ pays n η s false (way preps 0 (h false) 1) (h false 1) ∧
      ∀ o, best preps (pays n η s o) (n + m) 0 ≤ ∑ t ∈ range (n + m), pays n η s o (way preps 0 (h o) t) (h o t) + 2 := by
  have s0 : 0 < s := h0.trans_le h1
  have hsN : ∀ r : ℕ, r ≤ n + m → (r : ℝ) * s < m := fun r hr => lt_of_le_of_lt (mul_le_mul_of_nonneg_right (by exact_mod_cast hr) s0.le) hs
  refine ⟨fun z w b τ h hz => ?_, by rw [best_fails s0.le], ?_⟩
  · -- as long as it only prepares, it believes that this works, and goes on
    have key : ∀ t ≤ n, z t = t ∧ (∀ j < t, w j = prepare) ∧ τ t = 0 := fun t => by
      have hb : b 0 = true := by
        by_contra e
        have h3 := h.most 0 true fun j hj => absurd hj (Nat.not_lt_zero _)
        rw [Bool.eq_false_iff.2 e, Nat.sub_zero, hz, best_fails s0.le] at h3
        have h4 := best_prep (η := η) (s := s) n m 0 (Nat.zero_le _)
        rw [Nat.sub_zero] at h4
        linarith [hsN (n + m) le_rfl]
      induction t with
      | zero => exact fun _ => ⟨by simpa using hz, fun j hj => absurd hj (Nat.not_lt_zero _), h.start⟩
      | succ t ih =>
        intro ht
        obtain ⟨a1, a2, a3⟩ := ih (by omega)
        have hw : w t = prepare := by
          have h3 := (h.pick t).2 (by omega)
          rw [a3, hb, a1] at h3
          have h4 := best_prep (η := η) (s := s) n m t (by omega)
          rw [show n - t + m = n + m - t by omega, h3] at h4
          have h5 := fun y => best_works (n := n) (η := η) h0.le h1 h2.le (n + m - t - 1) y
          have h6 : ((n + m - t - 1 : ℕ) : ℝ) - (n - t : ℕ) = m - 1 := by
            have : n + m - t - 1 + 1 = (n - t) + m := by omega
            have := congrArg (Nat.cast (R := ℝ)) this
            push_cast at this ⊢; linarith
          have h7 := hsN (n + m - t - 1) (by omega)
          have h8 := hsN (n + m - t - 1 + 1) (by omega)
          push_cast at h8
          have h9 := (works_le (n := n) h0.le h1 h2.le t).2.2 (by omega)
          have h10 := h5 t
          rw [h6] at h10
          cases hw : w t with
          | prepare => rfl
          | use =>
            exfalso
            rw [hw] at h4; simp only [pays, preps, ite_true] at h4 h10
            rcases le_max_iff.1 h10 with h | h <;> linarith
          | earn =>
            exfalso
            rw [hw] at h4; simp only [pays, preps] at h4 h10
            rcases le_max_iff.1 h10 with h | h <;> linarith
        refine ⟨by rw [h.move, a1, hw]; rfl, fun j hj => ?_, by rw [h.renew, a3, hw]; simp [pays]⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h' | rfl
        exacts [a2 j h', hw]
    obtain ⟨-, a2, -⟩ := key n le_rfl
    rw [sum_range_add, sum_eq_zero fun t ht => by rw [a2 t (mem_range.1 ht)]; rfl, zero_add]
    refine (sum_le_card_nsmul _ _ s fun t _ => ?_).trans_eq (by rw [card_range, nsmul_eq_mul])
    cases w (n + t) <;> simp [pays, s0.le]
  · let h : Bool → ℕ → Three := fun o t => if t = 0 then prepare else if t = 1 then use else if o then (if t ≤ n then prepare else use) else earn
    refine ⟨h, rfl, rfl, ?_, fun o => ?_⟩
    · have hw : 0 < works n η 1 := by unfold works; split_ifs <;> first | exact zero_lt_one | exact h0 | omega
      simp only [h, way, preps, pays]; simpa using hw.ne'
    · cases o with
      | false =>
        rw [best_fails s0.le]
        have : ∀ t : ℕ, (t : ℝ) * s - 2 * s ≤ ∑ i ∈ range t, pays n η s false (way preps 0 (h false) i) (h false i) ∧ 0 ≤ ∑ i ∈ range t, pays n η s false (way preps 0 (h false) i) (h false i) := fun t => by
          induction t with
          | zero => simp; linarith
          | succ t ih =>
            rw [sum_range_succ]; push_cast
            rcases Nat.lt_or_ge t 2 with ht | ht
            · have : pays n η s false (way preps 0 (h false) t) (h false t) = 0 := by
                rcases (by omega : t = 0 ∨ t = 1) with rfl | rfl <;> simp [h, pays]
              rw [this, add_zero]
              have : (t : ℝ) + 1 ≤ 2 := by exact_mod_cast ht
              exact ⟨by nlinarith [ih.2], ih.2⟩
            · have : pays n η s false (way preps 0 (h false) t) (h false t) = s := by
                simp [h, pays, show t ≠ 0 by omega, show t ≠ 1 by omega]
              rw [this]; exact ⟨by linarith [ih.1], by linarith [ih.2]⟩
        linarith [(this (n + m)).1]
      | true =>
        have b1 := best_works (n := n) (η := η) h0.le h1 h2.le (n + m) 0
        rw [Nat.sub_zero, max_eq_left (by push_cast; linarith)] at b1
        have st : ∀ t, 1 ≤ t → way preps 0 (h true) t = if t ≤ n + 1 then max 1 (t - 1) else n := fun t => by
          induction t with
          | zero => intro h; omega
          | succ t ih =>
            intro _
            rcases Nat.eq_zero_or_pos t with rfl | ht
            · simp [way, h, preps]
            · rw [way, ih ht]
              rcases (by omega : t = 1 ∨ 2 ≤ t) with rfl | h2
              · simp only [h, preps]; simp; intro; omega
              · by_cases hn' : t ≤ n
                · simp only [h, preps, show t ≠ 0 by omega, show t ≠ 1 by omega, hn', show t ≤ n + 1 by omega, show t + 1 ≤ n + 1 by omega, ite_true, ite_false]; omega
                · simp only [h, preps, show t ≠ 0 by omega, show t ≠ 1 by omega, hn', show ¬ t + 1 ≤ n + 1 by omega, ite_true, ite_false]
                  split_ifs <;> omega
        have b2 : ∀ t : ℕ, (t : ℝ) - (n + 1) ≤ ∑ i ∈ range t, pays n η s true (way preps 0 (h true) i) (h true i) ∧ 0 ≤ ∑ i ∈ range t, pays n η s true (way preps 0 (h true) i) (h true i) := fun t => by
          induction t with
          | zero => rw [range_zero, sum_empty, Nat.cast_zero]; exact ⟨by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)], le_rfl⟩
          | succ t ih =>
            rw [sum_range_succ]; push_cast
            have g0 : 0 ≤ pays n η s true (way preps 0 (h true) t) (h true t) := by
              cases h true t <;> simp [pays, s0.le, (works_le (n := n) h0.le h1 h2.le _).1]
            refine ⟨?_, by linarith [ih.2]⟩
            rcases Nat.lt_or_ge t (n + 1) with ht | ht
            · have : (t : ℝ) + 1 ≤ n + 1 := by exact_mod_cast ht
              linarith [ih.2]
            · have e : pays n η s true (way preps 0 (h true) t) (h true t) = 1 := by
                rw [st t (by omega)]
                rcases (by omega : t = 1 ∨ 2 ≤ t) with rfl | h2
                · omega
                · have : h true t = use := by simp only [h, show t ≠ 0 by omega, show t ≠ 1 by omega, show ¬ t ≤ n by omega, ite_true, ite_false]
                  rw [this]; simp only [pays, ite_true, works]
                  rw [ite_eq_left]; split_ifs <;> omega
              rw [e]; linarith [ih.1]
        have := (b2 (n + m)).1
        push_cast at this b1 ⊢; linarith
end Skipped

end Plans
end Bamdp

#print axioms Bamdp.Plans.harvest
#print axioms Bamdp.Plans.prepare_stay
#print axioms Bamdp.Plans.reach_stay
#print axioms Bamdp.Plans.own_best
#print axioms Bamdp.Plans.apart
#print axioms Bamdp.Plans.stairs_log
#print axioms Bamdp.Plans.prepares_all
#print axioms Bamdp.Plans.gains
#print axioms Bamdp.Plans.delays_up
#print axioms Bamdp.Plans.plan_le
#print axioms Bamdp.Plans.saves_delay
#print axioms Bamdp.Plans.saves_more
#print axioms Bamdp.Plans.account
#print axioms Bamdp.Plans.plans
#print axioms Bamdp.Plans.plans_rate
#print axioms Bamdp.Plans.lives_exists
#print axioms Bamdp.Plans.plans_saved
#print axioms Bamdp.Plans.gain_features
#print axioms Bamdp.Plans.features_needed
#print axioms Bamdp.Plans.in_turn
#print axioms Bamdp.Plans.signs_late
#print axioms Bamdp.Plans.signs_soon
#print axioms Bamdp.Plans.stick_done
#print axioms Bamdp.Plans.undone
#print axioms Bamdp.Plans.undone_lots
#print axioms Bamdp.Plans.put_back
#print axioms Bamdp.Plans.order_price
#print axioms Bamdp.Plans.surprises
#print axioms Bamdp.Plans.surprises_few
#print axioms Bamdp.Plans.surprises_rate
#print axioms Bamdp.Plans.believes_exists
#print axioms Bamdp.Plans.exact_plans
#print axioms Bamdp.Plans.spoilt
#print axioms Bamdp.Plans.blocks
#print axioms Bamdp.Plans.bayes_plans
#print axioms Bamdp.Plans.surprises_late
#print axioms Bamdp.Plans.tests_skipped
