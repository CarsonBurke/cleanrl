import BamdpOwnCritic

/-!
# What a critic must be right about, late in life

`BamdpOwnCritic` has the exact critic `W`, of the size `(m + 1) cert` after `m` episodes, where `cert` is what isn't known: what living one episode by the mean loses. An error of one `cert` in `W` is then a precision of `1 / (m + 1)`. That isn't what is needed. The agent weighs what a way loses now against what it takes off `W`, its fall. That is all it uses the critic for.

In short: hold the critic to its FALLS, one number for each way, to a constant factor. Too large costs that factor and no more, another for each way and record, slow or not. Too small is what kills asking, and is cured by counting what is lost now at a lower price. The rest of the error may be a small part of `cert`, in the mean over the life.

Lean, for any body and any top:
* `by_life`, `near_by_life`: **any** function `F` of the record, **any** agent. If along the agent's own life of `N` episodes the shortfalls `d` of the equation (`Short`) sum in the mean to at most `s / (2 e^q)` of the summed `cert`, the agent loses at most `2 e^q R / s (log₂ N + 3)` times what any other does. No record by itself is asked anything. The ground is telescoping, over each doubling of the life by itself, and then moving a part of the loss to the other side.
* `Picks`, `Tells`, `told_short`, `near_by_falls`: the agent goes by any numbers `v m h u`. The told fall is `C - v m h u`, with any `C` common to all ways. If by one best way it is at least `θ` of the true one, and by the way taken at most `K` times it, both but for a `d` whose sum over the life is in the mean at most `θ / (6 e²)` of the summed `cert`, the agent loses at most `6 e² (K / θ) (log₂ N + 3)` times what any other does. It must count what is lost now at `θ` of its price. An error in a way's promise, a choice not quite the least and an error of the critic are all one `d`. What the critic says of the record it stands at isn't used.
  By a best way the true fall is at least what it loses now, so at least `cert`: told in units of `cert`, falls by such ways are numbers from `1` up, at any age.
* `cheap_is_gloomy`: the price `θ` is the same as the critic times `1 / θ`. So the rule for an error of the FALLS of unknown sign within a factor `f` either way: `θ = 1 / f`, `K = f`, and it costs `f²`. For an error of the critic itself no price does (`no_cure` in the review).
* `Slow`, `slow_sound`, `near_by_slow`: the critic is `κ W`, with a factor for each record. If by one best way `κ` doesn't grow in the mean, weighed by `W`, but for a part `ρ / (m + 1)`, too much by up to `K` costs `9 K e^(2 + ρ) (log₂ N + 3)`. `slow_sound` is algebra. Hope, `κ < 1`, costs `(1 - κ)` times what the best way loses now, to be held below `cert`: nothing much while it lives by the mean, dear just at asks.
* `slow_of_moves`: when a factor is slow. If `κ` grows in the mean by a part `a / (m + 1)`, and `κ` and `W` move in the mean square by `b² / (m + 1)` and `c² / (m + 1)` of their squares, `ρ = a + b c`. So moves of the order `1 / √m` do no harm.
* `rough`: a critic exact at ONE belief and `K` times too much at every other never asks, and loses more than any power of the log times what another does. All factors are `≥ 1`, and it isn't above `K` anywhere. So a bound on the factor alone isn't enough.

By hand, not in Lean:
* When is an error slow? After `m` episodes that told alike, one more moves the log of the certainty by `O(1 / m)` and the mean, in units of its width, by `O(1 / √m)` with mean nought. A factor that is a function of these two has `b` its slope and `a` its slope in the first and half its bend UPWARD in the second. A Lipschitz bound alone isn't enough: at a kink that points down the mean growth is of the order `1 / √m`. Kinks the other way do no harm.
* `c` is about how many widths the belief is off the corner, as `cert` falls like `exp (- x² / 2)`. That is up to `√(2 log N)` where it matters, so `e^(b c)` is more than a constant there, though less than any power of `N`.
* An episode that tells much, an ask after a long silence, isn't slow. There only `(κ - 1)` times its price stands against a growing factor. `rough` is that case. The bound on falls asks there that what the ask takes off isn't told less than `θ` of it.

What it does not say.
* Nothing on how such a critic is found, nor that a fitted one has these bounds. The falls and shortfalls are in the mean over what may come, by the agent's own belief. One draw of what came is off by about `W / √m`, that is `√m` times `cert`, so a single draw can't check it.
* `Tells` is with the exact critic's falls, which no one has. What can be reckoned along a life is `Short`, with the fitted critic itself for `F`; then `R` must be known otherwise.
* The sums are means over lives, not what one life shows. That the conditions are needed isn't shown; `rough` and `too_low` only show that a bound on the factor is not enough.
* `K` in `rough` hangs on the noise and isn't bounded.

Not new in kind: errors of a value function counted along the policy's own path (the performance difference lemma, Kakade and Langford 2002), and learning the advantage and not the value since the choice hangs on it (Baird). Named from memory.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace SlowCritic
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine Lists OwnCritic

/-! ### The account, with shortfalls summed along the life -/

section Life
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- The sum of `d` along the agent's own life, in the mean: `n` episodes from the `m`th on. -/
noncomputable def owed (act : ℕ → H → U) (d : ℕ → H → ℝ≥0∞) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, m, h => d m h + next B M (owed act d n (m + 1)) h (act m h)

/-- What isn't known, summed along the life. -/
noncomputable def unsure (act : ℕ → H → U) : ℕ → ℕ → H → ℝ≥0∞ := owed B M act fun _ => cert B M top

/-- Along the agent's own ways `F` falls by a part `s` of what is lost, but for a part `q / (m + 1)` of itself and for the shortfall `d`. `F` is any function of the record; the agent needn't know it. -/
def Short (F : ℕ → H → ℝ≥0∞) (q s : ℝ≥0) (d : ℕ → H → ℝ≥0∞) (act : ℕ → H → U) : Prop :=
  ∀ m h, s * lacks B M top h (act m h) + next B M (F (m + 1)) h (act m h) ≤ (1 + q * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h + d m h

variable {B M top} {F : ℕ → H → ℝ≥0∞} {act : ℕ → H → U} {d : ℕ → H → ℝ≥0∞} {q s r : ℝ≥0} {R : ℝ≥0∞}

lemma owed_meas (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (n) : ∀ m, Measurable (owed B M act d n m) := by
  induction n with
  | zero => exact fun _ => measurable_const
  | succ n ih => exact fun m => (hd m).add (next_meas_by (ih (m + 1)) (ha m))

lemma owed_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (n) : ∀ m h, owed B M act (fun m h => c * d m h) n m h = c * owed B M act d n m h := by
  induction n with
  | zero => intro m h; simp [owed]
  | succ n ih => intro m h; rw [owed, owed, mul_add, ← next_mul B M hc, funext (ih (m + 1))]

lemma owed_cut (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (n n') : ∀ m h, owed B M act d (n + n') m h = owed B M act d n m h + along B M act (owed B M act d n' (m + n)) n m h := by
  induction n with
  | zero => intro m h; simp [owed, along]
  | succ n ih =>
    intro m h
    rw [show n + 1 + n' = (n + n') + 1 by ring, owed, owed, along, funext (ih (m + 1)), next_add B M (owed_meas ha hd n (m + 1)), show m + 1 + n = m + (n + 1) by ring, add_assoc]

lemma unsure_lost (n) : ∀ m h, unsure B M top act n m h ≤ lost B M top act n m h := by
  induction n with
  | zero => exact fun _ _ => le_rfl
  | succ n ih => exact fun m h => add_le_add (iInf_le _ _) (next_mono B M (ih (m + 1)) h _)

lemma unsure_le (hY : 0 < Y) (ht : Measurable top) (n : ℕ) : ∀ m h, unsure B M top act n m h ≤ n * cert B M top h := by
  induction n with
  | zero => intro m h; simp [unsure, owed]
  | succ n ih =>
    intro m h
    refine (add_le_add le_rfl ((next_mono B M (ih (m + 1)) h _).trans ?_) : _ ≤ cert B M top h + n * cert B M top h).trans (le_of_eq (by push_cast; ring))
    rw [next_mul B M (ENNReal.natCast_ne_top _)]; exact mul_le_mul_right (cert_next hY ht h _) _

/-- The account of `BamdpOwnCritic`, with the shortfalls summed. Only telescoping. -/
lemma account_owed (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (hF : Short B M top F q s d act) {m₀ : ℕ} (n) : ∀ m, m₀ ≤ m → ∀ h, (∀ m, Measurable (F m)) →
    s * lost B M top act n m h + along B M act (F (m + n)) n m h ≤ (1 + q * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ n * (F m h + owed B M act d n m h) := by
  set c := 1 + q * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹ with hcd
  have ct : c ≠ ⊤ := by have := part_le m₀; finiteness
  have c1 : 1 ≤ c := le_self_add
  induction n with
  | zero => intro m _ h _; simp [lost, along, owed]
  | succ n ih =>
    intro m hm h mF
    have e1 : next B M (fun h => s * lost B M top act n (m + 1) h + along B M act (F (m + 1 + n)) n (m + 1) h) h (act m h) = s * next B M (lost B M top act n (m + 1)) h (act m h) + next B M (along B M act (F (m + 1 + n)) n (m + 1)) h (act m h) := by
      rw [next_add B M ((lost_meas ht ha n (m + 1)).const_mul _), next_mul B M ENNReal.coe_ne_top]
    rw [lost, along, show m + (n + 1) = m + 1 + n by ring, mul_add, add_assoc, ← e1, owed]
    set l := lacks B M top h (act m h)
    set X := next B M (F (m + 1)) h (act m h)
    set Z := next B M (owed B M act d n (m + 1)) h (act m h)
    have h1 : next B M (fun h => s * lost B M top act n (m + 1) h + along B M act (F (m + 1 + n)) n (m + 1) h) h (act m h) ≤ c ^ n * (X + Z) := by
      rw [← next_add B M (mF _), ← next_mul B M (ENNReal.pow_ne_top ct)]
      exact next_mono B M (fun h => ih (m + 1) (by omega) h mF) h _
    have h2 : s * l + X ≤ c * F m h + d m h := (hF m h).trans (add_le_add (mul_le_mul_left (by rw [hcd]; gcongr) _) le_rfl)
    calc _ ≤ c ^ n * (s * l) + c ^ n * (X + Z) := add_le_add (le_mul_of_one_le_left' (one_le_pow₀ c1)) h1
      _ = c ^ n * ((s * l + X) + Z) := by ring
      _ ≤ c ^ n * ((c * F m h + d m h) + Z) := by gcongr
      _ ≤ c ^ n * ((c * F m h + c * d m h) + c * Z) := by gcongr <;> exact le_mul_of_one_le_left' c1
      _ = _ := by ring

/-- What `F` says at the start and at each doubling of the life, in the mean over the agent's own life. -/
noncomputable def heard (B : Body k U O L) (M : Mind k H Y) (act : ℕ → H → U) (F : ℕ → H → ℝ≥0∞) (n : ℕ) (h : H) : ℝ≥0∞ := F 0 h + ∑ i ∈ range n, along B M act (F (2 ^ i)) (2 ^ i) 0 h

lemma stretch (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m)) (hF : Short B M top F q s d act) (n j : ℕ) (hj : j ≤ 2 ^ n) (h : H)
    (ih : s * lost B M top act (2 ^ n) 0 h ≤ ENNReal.ofReal (Real.exp q) * (heard B M act F n h + owed B M act d (2 ^ n) 0 h)) :
    s * lost B M top act (2 ^ n + j) 0 h ≤ ENNReal.ofReal (Real.exp q) * (heard B M act F (n + 1) h + owed B M act d (2 ^ n + j) 0 h) := by
  set E := ENNReal.ofReal (Real.exp q) with hE
  have Et : E ≠ ⊤ := ENNReal.ofReal_ne_top
  obtain ⟨m', hm'⟩ : ∃ m', 2 ^ n = m' + 1 := ⟨2 ^ n - 1, by have : 0 < 2 ^ n := pow_pos two_pos n; omega⟩
  have a1 : ∀ h, s * lost B M top act j (2 ^ n) h ≤ E * (F (2 ^ n) h + owed B M act d j (2 ^ n) h) := fun h => by
    have a2 := le_self_add.trans (account_owed (m₀ := m') ht ha hF j (2 ^ n) (by omega) h mF)
    rw [← hm'] at a2
    exact a2.trans (mul_le_mul_left ((pow_le_pow_right₀ le_self_add hj).trans (pow_part q (by omega))) _)
  have a3 := along_mono (B := B) (M := M) (act := act) a1 (2 ^ n) 0 h
  rw [along_mul ENNReal.coe_ne_top, along_mul Et, along_add ha (mF _)] at a3
  rw [lost_cut ht ha, owed_cut ha hd, Nat.zero_add, mul_add]
  refine (add_le_add ih a3).trans (le_of_eq ?_)
  simp only [heard]; rw [sum_range_succ]; ring

lemma whole (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m)) (hF : Short B M top F q s d act) (h : H) (n : ℕ) :
    s * lost B M top act (2 ^ n) 0 h ≤ ENNReal.ofReal (Real.exp q) * (heard B M act F n h + owed B M act d (2 ^ n) 0 h) := by
  induction n with
  | zero =>
    have a1 := le_self_add.trans (account_owed (m₀ := 0) ht ha hF 1 0 le_rfl h mF)
    have a2 := pow_part q one_pos
    rw [zero_add] at a1
    refine a1.trans (mul_le_mul' a2 (le_of_eq ?_))
    simp [heard]
  | succ n ih => rw [show 2 ^ (n + 1) = 2 ^ n + 2 ^ n by ring]; exact stretch ht ha hd mF hF n _ le_rfl h ih

/-- **It is enough that the shortfalls are small in the mean, summed over the life.** `F` is any function of the record and `act` any agent. The shortfalls along its life of `N` episodes sum to at most `s / (2 exp q)` of what isn't known, summed along the same life; at the start and the doublings `F` says in the mean at most `R` times what the best agent loses. No record by itself is asked anything. -/
theorem by_life (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m)) (s0 : 0 < s)
    (hF : Short B M top F q s d act) {N : ℕ} (hN : 0 < N) (h : H) (hS : heard B M act F (Nat.log 2 N + 1) h ≤ R * ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h)
    (hD : 2 * ENNReal.ofReal (Real.exp q) * owed B M act d N 0 h ≤ s * unsure B M top act N 0 h) :
    lost B M top act N 0 h ≤ 2 * ENNReal.ofReal (Real.exp q) * R * (s : ℝ≥0∞)⁻¹ * ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h := by
  set E := ENNReal.ofReal (Real.exp q) with hE
  set A := ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h
  set n := Nat.log 2 N
  have n1 : 2 ^ n ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have n2 : N < 2 ^ (n + 1) := Nat.lt_pow_succ_log_self (by norm_num) N
  have h1 := stretch ht ha hd mF hF n (N - 2 ^ n) (by rw [pow_succ] at n2; omega) h (whole ht ha hd mF hF h n)
  rw [Nat.add_sub_cancel' n1] at h1
  set T := lost B M top act N 0 h
  set C := unsure B M top act N 0 h
  have Ct : (s : ℝ≥0∞) * C ≠ ⊤ := ENNReal.mul_ne_top ENNReal.coe_ne_top (ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (fin h)) (unsure_le hY ht N 0 h))
  have h2 : s * T + s * C ≤ 2 * (E * (R * A)) + s * C := by
    calc _ ≤ s * T + s * T := by gcongr; exact unsure_lost N 0 h
      _ = 2 * (s * T) := by ring
      _ ≤ 2 * (E * (R * A + owed B M act d N 0 h)) := mul_le_mul_right (h1.trans (mul_le_mul_right (add_le_add hS le_rfl) _)) _
      _ = 2 * (E * (R * A)) + 2 * E * owed B M act d N 0 h := by ring
      _ ≤ _ := by gcongr
  have h3 := (ENNReal.add_le_add_iff_right Ct).1 h2
  calc T = (s : ℝ≥0∞)⁻¹ * (s * T) := by rw [← mul_assoc, ENNReal.inv_mul_cancel (by exact_mod_cast s0.ne') ENNReal.coe_ne_top, one_mul]
    _ ≤ (s : ℝ≥0∞)⁻¹ * (2 * (E * (R * A))) := by gcongr
    _ = _ := by ring

/-- What `Sees` asks at every record is enough for what is asked in the mean. -/
lemma sees_heard (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) (hR : R ≠ ⊤) {N : ℕ} (hN : 0 < N) (hS : Sees B M top F R 0 N) (h : H) :
    heard B M act F (Nat.log 2 N + 1) h ≤ R * ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h := by
  have n1 : 2 ^ Nat.log 2 N ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have h0 : ∀ m ≤ N, ∀ h, F m h ≤ R * ahead B M top (m + 1) 0 h := fun m hm h => by simpa using hS m hm h
  rw [sum_range_succ' _ (Nat.log 2 N + 1), mul_add, add_comm (R * _), heard, mul_sum]
  refine add_le_add (h0 0 (Nat.zero_le _) h) (sum_le_sum fun i hi => ?_)
  have i1 : 2 ^ i ≤ N := (Nat.pow_le_pow_right two_pos (Nat.lt_succ_iff.1 (mem_range.1 hi))).trans n1
  refine (along_mono (h0 _ i1) _ 0 h).trans ?_
  rw [along_mul hR]
  refine mul_le_mul_right ((along_down (ahead_next hY ht ENNReal.zero_ne_top hA _) _ 0 h).trans (ahead_grow ?_ h)) _
  have : 0 < 2 ^ i := pow_pos two_pos i
  rw [pow_succ]; omega

/-- **Beside any agent.** -/
theorem near_by_life (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m)) (s0 : 0 < s)
    (hF : Short B M top F q s d act) {N : ℕ} (hN : 0 < N) (h : H) (hS : heard B M act F (Nat.log 2 N + 1) h ≤ R * ∑ i ∈ range (Nat.log 2 N + 2), ahead B M top (2 ^ i) 0 h)
    (hD : 2 * ENNReal.ofReal (Real.exp q) * owed B M act d N 0 h ≤ s * unsure B M top act N 0 h) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 2 * ENNReal.ofReal (Real.exp q) * R * (s : ℝ≥0∞)⁻¹ * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  refine (by_life hY ht fin ha hd mF s0 hF hN h hS hD).trans ?_
  rw [mul_assoc _ ((Nat.log 2 N + 3 : ℕ) : ℝ≥0∞)]
  exact mul_le_mul_right (doublings hY ht hA hN ha' h) _
end Life

/-! ### An agent that is told its falls only roughly -/

section Told
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- **The agent**: `v m h u` is what it takes to be still to lose after the way `u`, any function at all. It takes the way with the least sum, or within `d` of it, and counts what is lost now at `θ` of its price. -/
def Picks (θ : ℝ≥0) (v : ℕ → H → U → ℝ≥0∞) (d : ℕ → H → ℝ≥0∞) (act : ℕ → H → U) : Prop :=
  ∀ m h u, θ * lacks B M top h (act m h) + v m h (act m h) ≤ θ * lacks B M top h u + v m h u + d m h

/-- **What the told falls must hold to.** The fall of `F` by a way `u` is `(1 + r / (m + 1)) F m h - next F u`; the told one is `C - v m h u`, with one number `C` for all ways at a record, any one, as it falls out of the choice. By one way that is best by `F` the told fall is at least `θ` of the true one; by the way the agent takes it is at most `K` times the true one; both but for `d`. -/
def Tells (F : ℕ → H → ℝ≥0∞) (r θ K : ℝ≥0) (v : ℕ → H → U → ℝ≥0∞) (d : ℕ → H → ℝ≥0∞) (act : ℕ → H → U) : Prop :=
  ∀ m h, ∃ C : ℝ≥0∞, ∃ u, now B M top F m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧
    v m h u + θ * ((1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h) ≤ C + θ * next B M (F (m + 1)) h u + d m h ∧
    C + K * next B M (F (m + 1)) h (act m h) ≤ v m h (act m h) + K * ((1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h) + d m h

variable {B M top} {F V : ℕ → H → ℝ≥0∞} {act : ℕ → H → U} {d : ℕ → H → ℝ≥0∞} {v : ℕ → H → U → ℝ≥0∞} {r θ K : ℝ≥0} {R : ℝ≥0∞}

/-- An agent that goes by any critic of the record is one of these. -/
lemma follows_picks (hf : Follows B M top V 0 act) : Picks B M top 1 (fun m h u => next B M (V (m + 1)) h u) (fun _ _ => 0) act := fun m h u => by
  have := hf m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at this
  rw [ENNReal.coe_one, one_mul, one_mul, add_zero]; exact this.trans (iInf_le _ u)

/-- What is told within `d` of the truth, but for a number `C` common to all ways, holds to it with `θ = K = 1`. -/
lemma close_tells (hC : ∀ m h, ∃ C : ℝ≥0∞, ∃ u, now B M top F m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧ v m h u ≤ next B M (F (m + 1)) h u + C + d m h ∧ next B M (F (m + 1)) h (act m h) + C ≤ v m h (act m h) + d m h) :
    Tells B M top F r 1 1 v d act := fun m h => by
  obtain ⟨C, u, h1, h2, h3⟩ := hC m h
  set A := (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h
  refine ⟨C + A, u, h1, ?_, ?_⟩
  · rw [ENNReal.coe_one, one_mul, one_mul]
    calc _ ≤ next B M (F (m + 1)) h u + C + d m h + A := by gcongr
      _ = _ := by ring
  · rw [ENNReal.coe_one, one_mul, one_mul]
    calc _ = (next B M (F (m + 1)) h (act m h) + C) + A := by ring
      _ ≤ v m h (act m h) + d m h + A := by gcongr
      _ = _ := by ring

/-- Then `F` falls along the agent's own ways by `θ / K` of what is lost, but for `3 d / K`. -/
theorem told_short (fF : ∀ m h, F m h ≠ ⊤) (fv : ∀ m h, v m h (act m h) ≠ ⊤) (K0 : 0 < K) (hp : Picks B M top θ v d act) (hT : Tells B M top F r θ K v d act) :
    Short B M top F r (θ / K) (fun m h => 3 * (K : ℝ≥0∞)⁻¹ * d m h) act := fun m h => by
  obtain ⟨C, u, h1, h2, h3⟩ := hT m h
  have h0 := hp m h u
  have it := part_le m
  set A := (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h with hA
  have At : A ≠ ⊤ := by have := fF m h; finiteness
  set l := lacks B M top h (act m h)
  set N := next B M (F (m + 1)) h (act m h)
  have k0 : (K : ℝ≥0∞) ≠ 0 := by exact_mod_cast K0.ne'
  have a1 : θ * l + v m h (act m h) ≤ C + 2 * d m h := by
    refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top At : (θ : ℝ≥0∞) * A ≠ ⊤)).1 ?_
    calc _ ≤ θ * lacks B M top h u + v m h u + d m h + θ * A := by gcongr
      _ = θ * lacks B M top h u + (v m h u + θ * A) + d m h := by ring
      _ ≤ θ * lacks B M top h u + (C + θ * next B M (F (m + 1)) h u + d m h) + d m h := by gcongr
      _ = θ * now B M top F m h u + C + 2 * d m h := by rw [now]; ring
      _ ≤ θ * A + C + 2 * d m h := by gcongr
      _ = _ := by ring
  have a2 : θ * l + K * N ≤ K * A + 3 * d m h := by
    refine (ENNReal.add_le_add_iff_right (fv m h)).1 ?_
    calc _ = (θ * l + v m h (act m h)) + K * N := by ring
      _ ≤ (C + 2 * d m h) + K * N := by gcongr
      _ = (C + K * N) + 2 * d m h := by ring
      _ ≤ (v m h (act m h) + K * A + d m h) + 2 * d m h := by gcongr
      _ = _ := by ring
  have e1 : ((θ / K : ℝ≥0) : ℝ≥0∞) = (K : ℝ≥0∞)⁻¹ * θ := by rw [ENNReal.coe_div K0.ne', div_eq_mul_inv, mul_comm]
  have kk : (K : ℝ≥0∞)⁻¹ * K = 1 := ENNReal.inv_mul_cancel k0 ENNReal.coe_ne_top
  calc _ = (K : ℝ≥0∞)⁻¹ * (θ * l + K * N) := by rw [e1, mul_add, ← mul_assoc _ (K : ℝ≥0∞), kk, one_mul, mul_assoc]
    _ ≤ (K : ℝ≥0∞)⁻¹ * (K * A + 3 * d m h) := by gcongr
    _ = _ := by rw [mul_add, ← mul_assoc _ (K : ℝ≥0∞), kk, one_mul]; ring

/-- **A critic is held to its falls, to a constant factor, and to no more in the mean than a part of what isn't known.** -/
theorem near_by_told (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m))
    (fF : ∀ m h, F m h ≠ ⊤) (fv : ∀ m h, v m h (act m h) ≠ ⊤) (θ0 : 0 < θ) (K0 : 0 < K) (hR : R ≠ ⊤) {N : ℕ} (hN : 0 < N) (hS : Sees B M top F R 0 N) (hp : Picks B M top θ v d act) (hT : Tells B M top F r θ K v d act) (h : H)
    (hD : 6 * ENNReal.ofReal (Real.exp r) * owed B M act d N 0 h ≤ θ * unsure B M top act N 0 h) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 2 * ENNReal.ofReal (Real.exp r) * R * ((K / θ : ℝ≥0) : ℝ≥0∞) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have k0 : (K : ℝ≥0∞) ≠ 0 := by exact_mod_cast K0.ne'
  have kt : 3 * (K : ℝ≥0∞)⁻¹ ≠ ⊤ := ENNReal.mul_ne_top (by norm_num) (ENNReal.inv_ne_top.2 k0)
  have e2 : (((θ / K : ℝ≥0) : ℝ≥0∞))⁻¹ = ((K / θ : ℝ≥0) : ℝ≥0∞) := by rw [← ENNReal.coe_inv (div_pos θ0 K0).ne', inv_div]
  rw [← e2]
  refine near_by_life hY ht fin hA ha (fun m => (hd m).const_mul _) mF (div_pos θ0 K0) (told_short fF fv K0 hp hT) hN h (sees_heard hY ht hA hR hN hS h) ?_ hσ'
  rw [owed_mul kt, ENNReal.coe_div K0.ne', div_eq_mul_inv]
  calc _ = (K : ℝ≥0∞)⁻¹ * (6 * ENNReal.ofReal (Real.exp r) * owed B M act d N 0 h) := by ring
    _ ≤ (K : ℝ≥0∞)⁻¹ * (θ * unsure B M top act N 0 h) := by gcongr
    _ = _ := by ring

lemma own_fin (hO : Own B M top F) (fin : ∀ h, cert B M top h ≠ ⊤) (m h) : F m h ≠ ⊤ := ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (fin h)) ((hO m h).trans_le (min_le_left _ _))

/-- With `F` the exact critic: at most `6 e² K / θ (log₂ N + 3)` times what any agent loses. -/
theorem near_by_falls (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top F) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m)) (hd : ∀ m, Measurable (d m)) (mF : ∀ m, Measurable (F m))
    (fv : ∀ m h, v m h (act m h) ≠ ⊤) (θ0 : 0 < θ) (K0 : 0 < K) {N : ℕ} (hN : 0 < N) (hp : Picks B M top θ v d act) (hT : Tells B M top F 2 θ K v d act) (h : H)
    (hD : 6 * ENNReal.ofReal (Real.exp 2) * owed B M act d N 0 h ≤ θ * unsure B M top act N 0 h) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 6 * ENNReal.ofReal (Real.exp 2) * ((K / θ : ℝ≥0) : ℝ≥0∞) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have e1 : ((2 : ℝ≥0) : ℝ) = 2 := by norm_num
  have := near_by_told (R := 3) hY ht fin hA ha hd mF (own_fin hO fin) fv θ0 K0 (by norm_num) hN (own_sees hY ht hO N) hp hT h (by rw [e1]; exact hD) hσ'
  rw [e1] at this
  exact this.trans (le_of_eq (by ring))
end Told

/-! ### A critic wrong by a factor that varies slowly -/

section Slow
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- **The factor `κ` varies slowly**: at every record there is one way that is best by `F`, and by that way the factor doesn't grow, weighed by `F`, but for a part `ρ / (m + 1)`. `(κ - 1)` times what is lost now is set against it, and `η` of what isn't known. No other way is asked anything, nor is a factor that falls. -/
def Slow (F : ℕ → H → ℝ≥0∞) (κ : ℕ → H → ℝ≥0) (r ρ η : ℝ≥0) : Prop :=
  ∀ m h, ∃ u, now B M top F m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧
    now B M top (fun m h => κ m h * F m h) m h u ≤ κ m h * now B M top F m h u + ρ * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (κ m h * F m h) + η * cert B M top h

variable {B M top} {F : ℕ → H → ℝ≥0∞} {κ : ℕ → H → ℝ≥0} {act : ℕ → H → U} {r ρ η K a b c : ℝ≥0}

/-- Algebra only. -/
theorem slow_sound (hs : Slow B M top F κ r ρ η) : Sound B M top (fun m h => κ m h * F m h) (r + ρ) η := fun m h => by
  obtain ⟨u, h1, h2⟩ := hs m h
  refine (iInf_le _ u).trans (h2.trans ?_)
  calc _ ≤ κ m h * ((1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h) + ρ * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (κ m h * F m h) + η * cert B M top h := by gcongr
    _ = _ := by push_cast; ring

/-- **Too much by a slow factor, any up to `K`, costs `K e^ρ` and no more**, at any age: `η = 0`, `s = 1`. Where the factor is below `1` its hope counts `(1 - κ)` times what the best way loses now, and that must be a part `η < 1` of what isn't known. -/
theorem near_by_slow (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top F) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) (hs : Slow B M top F κ 2 ρ η) {s : ℝ≥0} (s0 : 0 < s) (h1 : η + s ≤ 1) (hK : ∀ m h, κ m h ≤ K) (K1 : 1 ≤ K)
    (ha : ∀ m, Measurable (act m)) (hf : Follows B M top (fun m h => κ m h * F m h) 0 act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 9 * K * (s : ℝ≥0∞)⁻¹ * ENNReal.ofReal (Real.exp (2 + ρ)) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hF := falls (s := s) fin hf (slow_sound hs) (by simpa using h1)
  have k1 : (1 : ℝ≥0∞) ≤ K := by exact_mod_cast K1
  have hS : Sees B M top (fun m h => κ m h * F m h) (K * 3) 0 (2 * N) := fun m hm h => by
    have := own_sees hY ht hO _ m hm h
    rw [zero_mul, add_zero] at this ⊢
    rw [mul_assoc]; exact mul_le_mul' (by exact_mod_cast hK m h) this
  refine (near_by_critic hY ht hA ha (by finiteness) (le_mul_of_one_le_of_le k1 (by norm_num)) s0 (le_add_self.trans h1) (by simp) hF hN hS hσ' h).trans (le_of_eq ?_)
  have e1 : ((2 + ρ + 0 + (2 + ρ) * 0 : ℝ≥0) : ℝ) = 2 + ρ := by push_cast; ring
  rw [e1]; ring

/-- The two moves together: what a product gains above its parts is half the squares of the moves, in any balance `t`. -/
lemma both_move {t : ℝ} (t0 : 0 < t) (κ κ' : ℝ≥0) {x x' : ℝ≥0∞} (hx : x ≠ ⊤) (hx' : x' ≠ ⊤) :
    κ' * x' + κ * x ≤ κ * x' + (κ' * x + (ENNReal.ofReal (t / 2) * ENNReal.ofReal (((κ' : ℝ) - κ) ^ 2) + ENNReal.ofReal (1 / (2 * t)) * ENNReal.ofReal ((x'.toReal - x.toReal) ^ 2))) := by
  lift x to ℝ≥0 using hx
  lift x' to ℝ≥0 using hx'
  have e : ∀ y z : ℝ≥0, (y : ℝ≥0∞) * z = ENNReal.ofReal (y * z) := fun y z => by rw [ENNReal.ofReal_mul (p := (y : ℝ)) y.2, ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_coe_nnreal]
  have n1 := κ.2; have n2 := κ'.2; have n3 := x.2; have n4 := x'.2
  simp only [e, ENNReal.coe_toReal]
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 : 0 ≤ (t * ((κ' : ℝ) - κ) - ((x' : ℝ) - x)) ^ 2 / (2 * t) := by positivity
  have h2 : (t * ((κ' : ℝ) - κ) - ((x' : ℝ) - x)) ^ 2 / (2 * t) = t / 2 * ((κ' : ℝ) - κ) ^ 2 + 1 / (2 * t) * ((x' : ℝ) - x) ^ 2 - ((κ' : ℝ) - κ) * ((x' : ℝ) - x) := by field_simp; ring
  linarith [h1, h2, sub_mul (κ' : ℝ) κ ((x' : ℝ) - x)]

/-- **When a factor is slow**: by one best way it grows in the mean by a part `a / (m + 1)` at most, and it and `F` each move in the mean square by a part `b² / (m + 1)` and `c² / (m + 1)` of their own square. So each may move by a part of order `1 / √m` in an episode, up as down; what counts is `b c`, how they move together. Then `ρ = a + b c`. -/
theorem slow_of_moves (hY : 0 < Y) (mκ : ∀ m, Measurable (κ m)) (mF : ∀ m, Measurable (F m)) (fF : ∀ m h, F m h ≠ ⊤) (κ0 : ∀ m h, 0 < κ m h) (hK : ∀ m h, κ m h ≤ K) (b0 : 0 < b) (c0 : 0 < c)
    (hm : ∀ m h, ∃ u, now B M top F m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧ lacks B M top h u ≤ κ m h * lacks B M top h u + η * cert B M top h ∧
      next B M (fun h' => κ (m + 1) h') h u ≤ (1 + a * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * κ m h ∧
      next B M (fun h' => ENNReal.ofReal (((κ (m + 1) h' : ℝ) - κ m h) ^ 2)) h u ≤ b ^ 2 * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (κ m h : ℝ≥0∞) ^ 2 ∧
      next B M (fun h' => ENNReal.ofReal (((F (m + 1) h').toReal - (F m h).toReal) ^ 2)) h u ≤ c ^ 2 * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * F m h ^ 2) :
    Slow B M top F κ r (a + b * c) η := fun m h => by
  obtain ⟨u, h1, h2, h3, h4, h5⟩ := hm m h
  refine ⟨u, h1, ?_⟩
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
  set f := F m h with hf
  set N := next B M (F (m + 1)) h u with hN
  have ft : f ≠ ⊤ := fF m h
  have key : next B M (fun h' => κ (m + 1) h' * F (m + 1) h') h u ≤ κ m h * N + (a + b * c) * i * (κ m h * f) := by
    rcases eq_or_ne f 0 with z | z
    · rw [z, mul_zero, now] at h1
      have n0 : N = 0 := le_antisymm (le_add_self.trans h1) zero_le
      refine le_trans ?_ (zero_le)
      refine (next_mono B M (g := fun h' => K * F (m + 1) h') (fun h' => mul_le_mul_left (by exact_mod_cast hK _ _) _) h u).trans ?_
      rw [next_mul B M ENNReal.coe_ne_top, ← hN, n0, mul_zero]
    have f0 : 0 < f.toReal := ENNReal.toReal_pos z ft
    have κ0' : (0 : ℝ) < κ m h := by exact_mod_cast κ0 m h
    have b0' : (0 : ℝ) < b := by exact_mod_cast b0
    have c0' : (0 : ℝ) < c := by exact_mod_cast c0
    set t : ℝ := c * f.toReal / (b * κ m h) with htd
    have t0 : 0 < t := by positivity
    have mκ' : Measurable fun h' => (κ (m + 1) h' : ℝ≥0∞) := (mκ _).coe_nnreal_ennreal
    have mD : Measurable fun h' => ENNReal.ofReal (((κ (m + 1) h' : ℝ) - κ m h) ^ 2) := (((mκ _).coe_nnreal_real.sub_const _).pow_const 2).ennreal_ofReal
    have p1 := next_mono B M (fun h' => both_move t0 (κ m h) (κ (m + 1) h') ft (fF (m + 1) h')) h u
    rw [next_add B M (show Measurable fun h' => (κ (m + 1) h' : ℝ≥0∞) * F (m + 1) h' from mκ'.mul (mF _)), next_const B M hY, next_add B M ((mF _).const_mul _), next_mul B M ENNReal.coe_ne_top, next_add B M (mκ'.mul_const _), next_add B M (mD.const_mul _), next_mul B M ENNReal.ofReal_ne_top, next_mul B M ENNReal.ofReal_ne_top,
      show (fun h' => (κ (m + 1) h' : ℝ≥0∞) * f) = fun h' => f * κ (m + 1) h' from funext fun _ => mul_comm _ _, next_mul B M ft] at p1
    have ef : f = ENNReal.ofReal f.toReal := (ENNReal.ofReal_toReal ft).symm
    have eκ : (κ m h : ℝ≥0∞) = ENNReal.ofReal (κ m h) := ENNReal.ofReal_coe_nnreal.symm
    have eb : (b : ℝ≥0∞) = ENNReal.ofReal b := ENNReal.ofReal_coe_nnreal.symm
    have ec : (c : ℝ≥0∞) = ENNReal.ofReal c := ENNReal.ofReal_coe_nnreal.symm
    have half : ENNReal.ofReal (1 / 2) + ENNReal.ofReal (1 / 2) = 1 := by rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]; norm_num
    have g1 : ENNReal.ofReal (t / 2) * (b ^ 2 * (κ m h : ℝ≥0∞) ^ 2) = ENNReal.ofReal (1 / 2) * (b * c * (κ m h * f)) := by
      rw [ef, eκ, eb, ec, ← ENNReal.ofReal_pow b0'.le, ← ENNReal.ofReal_pow κ0'.le, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
      congr 1; rw [htd]; field_simp
    have g2 : ENNReal.ofReal (1 / (2 * t)) * (c ^ 2 * f ^ 2) = ENNReal.ofReal (1 / 2) * (b * c * (κ m h * f)) := by
      rw [ef, eκ, eb, ec, ← ENNReal.ofReal_pow c0'.le, ← ENNReal.ofReal_pow f0.le, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
      congr 1; rw [htd]; field_simp
    refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.coe_ne_top ft : (κ m h : ℝ≥0∞) * f ≠ ⊤)).1 (p1.trans ?_)
    calc _ ≤ κ m h * N + (f * ((1 + a * i) * κ m h) + (ENNReal.ofReal (t / 2) * (b ^ 2 * i * (κ m h : ℝ≥0∞) ^ 2) + ENNReal.ofReal (1 / (2 * t)) * (c ^ 2 * i * f ^ 2))) := by gcongr
      _ = κ m h * N + (f * ((1 + a * i) * κ m h) + ((ENNReal.ofReal (t / 2) * (b ^ 2 * (κ m h : ℝ≥0∞) ^ 2)) * i + (ENNReal.ofReal (1 / (2 * t)) * (c ^ 2 * f ^ 2)) * i)) := by ring
      _ = κ m h * N + (f * ((1 + a * i) * κ m h) + (ENNReal.ofReal (1 / 2) + ENNReal.ofReal (1 / 2)) * (b * c * (κ m h * f)) * i) := by rw [g1, g2]; ring
      _ = _ := by rw [half]; ring
  calc now B M top (fun m h => κ m h * F m h) m h u ≤ (κ m h * lacks B M top h u + η * cert B M top h) + (κ m h * N + (a + b * c) * i * (κ m h * f)) := add_le_add h2 key
    _ = _ := by rw [now]; push_cast; ring

/-- The plain case: at no record that can come by one best way has the factor grown by more than a part `ρ / (m + 1)`. Then nothing is asked of how `F` moves. -/
lemma slow_of_steps (κ1 : ∀ m h, 1 ≤ κ m h)
    (hm : ∀ m h, ∃ u, now B M top F m h u ≤ (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧ ∀ o h', Goes B M u o L h h' → (κ (m + 1) h' : ℝ≥0∞) ≤ (1 + ρ * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * κ m h) :
    Slow B M top F κ r (ρ * (1 + r)) 0 := fun m h => by
  obtain ⟨u, h1, h2⟩ := hm m h
  refine ⟨u, h1, ?_⟩
  have i1 := part_le m
  set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
  have ct : (1 + ρ * i) * κ m h ≠ ⊤ := by finiteness
  have h3 : next B M (fun h' => κ (m + 1) h' * F (m + 1) h') h u ≤ (1 + ρ * i) * κ m h * next B M (F (m + 1)) h u := by
    rw [← next_mul B M ct]; exact next_goes B M fun o h' g => mul_le_mul_left (h2 o h' g) _
  have h4 : next B M (F (m + 1)) h u ≤ (1 + r) * F m h := le_add_self.trans (h1.trans (by gcongr; exact mul_le_of_le_one_right' i1))
  rw [ENNReal.coe_zero, zero_mul, add_zero, now, now]
  calc _ ≤ κ m h * lacks B M top h u + (1 + ρ * i) * κ m h * next B M (F (m + 1)) h u := add_le_add (le_mul_of_one_le_left' (by exact_mod_cast κ1 m h)) h3
    _ = κ m h * (lacks B M top h u + next B M (F (m + 1)) h u) + ρ * i * κ m h * next B M (F (m + 1)) h u := by ring
    _ ≤ κ m h * (lacks B M top h u + next B M (F (m + 1)) h u) + ρ * i * κ m h * ((1 + r) * F m h) := by gcongr
    _ = _ := by push_cast; ring

/-- To count what is lost now at `θ` of its price is to take the critic `1 / θ` times. So a critic wrong by a factor from `θ` to `K` is made one from `1` to `K / θ`. -/
lemma cheap_is_gloomy {V : ℕ → H → ℝ≥0∞} {θ : ℝ≥0} (θ0 : 0 < θ) (hp : Picks B M top θ (fun m h u => next B M (V (m + 1)) h u) (fun _ _ => 0) act) : Follows B M top (fun m h => (θ⁻¹ : ℝ≥0) * V m h) 0 act := fun m h => by
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul]
  refine le_iInf fun u => ?_
  have e : ∀ u, now B M top (fun m h => (θ⁻¹ : ℝ≥0) * V m h) m h u = (θ⁻¹ : ℝ≥0) * (θ * lacks B M top h u + next B M (V (m + 1)) h u) := fun u => by
    rw [now, next_mul B M ENNReal.coe_ne_top, mul_add, ← mul_assoc, ← ENNReal.coe_mul, inv_mul_cancel₀ θ0.ne', ENNReal.coe_one, one_mul]
  rw [e, e]
  have := hp m h u
  rw [add_zero] at this
  gcongr
end Slow

/-! ### Too gloomy everywhere but at one belief -/

section Rough
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool} {z : ℝ} {h : H} {K : ℝ≥0} {W : ℕ → H → ℝ≥0∞}

open Classical in
/-- `1` at the one belief it starts from, `K` at every other. -/
noncomputable def gloom (M : Mind Unit H Y) (z : ℝ) (K : ℝ≥0) (h : H) : ℝ≥0 := if Far M z h then 1 else K

lemma gloom_far (f : Far M z h) : gloom M z K h = 1 := by unfold gloom; exact ite_eq_left f
lemma gloom_not (f : ¬ Far M z h) : gloom M z K h = K := by unfold gloom; exact ite_eq_right f
lemma gloom_one (K1 : 1 ≤ K) (h : H) : 1 ≤ gloom M z K h := by unfold gloom; split_ifs; exacts [le_rfl, K1]
lemma gloom_le (K1 : 1 ≤ K) (h : H) : gloom M z K h ≤ K := by unfold gloom; split_ifs; exacts [K1, le_rfl]

lemma far_iff (h : H) : Far M z h ↔ M.C h () () = 1 ∧ M.mean h () = -z := by
  constructor
  · rintro ⟨a, b⟩; rw [a, b]; simp
  · rintro ⟨a, b⟩; exact ⟨by ext ⟨⟩ ⟨⟩; simpa using a, by funext x; exact b⟩

lemma gloom_meas : Measurable (gloom M z K) := by
  unfold gloom
  refine Measurable.ite ?_ measurable_const measurable_const
  have e : {h | Far M z h} = {h | M.C h () () = 1} ∩ {h | M.mean h () = -z} := by ext h; exact far_iff h
  rw [e]
  have m1 : Measurable fun h => M.C h () () := (measurable_pi_apply ()).comp ((measurable_pi_apply ()).comp M.mC)
  have m2 : Measurable fun h => M.mean h () := (measurable_pi_apply ()).comp M.mmean
  exact (m1 (measurableSet_singleton _)).inter (m2 (measurableSet_singleton _))

lemma gone (hY : 0 < Y) {h' : H} (f : Far M z h) (g : Goes dare M true () 1 h h') : ¬ Far M z h' := fun f' => by
  have e := told_go hY g
  rw [f.1, f'.1] at e
  have : 0 < (Y ^ 2)⁻¹ := by positivity
  simp at e; exact hY.ne' e

/-- Something isn't known at any record. -/
lemma cert_pos (hY : 0 < Y) (h : H) : 0 < cert dare M better h := by
  have pos : ∀ (g : (Unit → ℝ) → ℝ) (w₀ : Unit → ℝ), Continuous g → 0 < g w₀ → 0 < ∫⁻ w, M.bel h w * ENNReal.ofReal (g w) := fun g w₀ hg g0 => by
    have n0 : ∀ w, 0 < Belief.normalVec (M.C h) (M.mean h) w := fun w => by
      have := (M.pos h).det_pos
      unfold Belief.normalVec; positivity
    rw [pos_iff_ne_zero]; intro h0
    have m1 : Measurable fun w => M.bel h w * ENNReal.ofReal (g w) := (M.bel_meas h).mul hg.measurable.ennreal_ofReal
    have c1 : Continuous fun w => M.bel h w * ENNReal.ofReal (g w) := by
      have : (fun w => M.bel h w * ENNReal.ofReal (g w)) = fun w => ENNReal.ofReal (Belief.normalVec (M.C h) (M.mean h) w * g w) := funext fun w => (ENNReal.ofReal_mul (normalVec_nonneg _ _ _)).symm
      rw [this]; exact ENNReal.continuous_ofReal.comp ((normalVec_cont _ _).mul hg)
    rw [lintegral_eq_zero_iff m1] at h0
    have h1 := congrFun (c1.ae_eq_iff_eq volume (g := fun _ => 0) continuous_const |>.1 h0) w₀
    simp only [Mind.bel, mul_eq_zero, ENNReal.ofReal_eq_zero] at h1
    rcases h1 with h1 | h1
    · exact absurd (n0 w₀) (not_lt.2 h1)
    · exact absurd g0 (not_lt.2 h1)
  obtain ⟨u, hu⟩ := dare_best (M.mean h)
  have e := lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h u
  rw [hu, sub_self, ENNReal.ofReal_zero, add_zero] at e
  rw [← e]
  cases u with
  | false =>
    refine pos _ (fun _ => 1) ?_ ?_
    · simp only [dare_pay, better, Bool.false_eq_true, ite_false]; fun_prop
    · simp [dare_pay, better]
  | true =>
    refine pos _ (fun _ => -1) ?_ ?_
    · simp only [dare_pay, better, ite_true]; fun_prop
    · simp [dare_pay, better]

/-- What is above nought at every record is so in the mean of what may come. -/
lemma next_pos (hY : 0 < Y) {f : H → ℝ≥0∞} (hf : Measurable f) (f0 : ∀ h, 0 < f h) (h : H) (u) : 0 < next dare M f h u := by
  rw [pos_iff_ne_zero]; intro n0
  have h1 : ∀ n : ℕ, next dare M (fun h => n * f h) h u = 0 := fun n => by rw [next_mul dare M (ENNReal.natCast_ne_top _), n0, mul_zero]
  have h2 := next_sup (B := dare) (M := M) (f := fun n h => (n : ℝ≥0∞) * f h) (fun n => hf.const_mul _) (fun a b ab h => by dsimp only; gcongr) h u
  simp only [h1, iSup_const] at h2
  have h3 : (1 : ℝ≥0∞) ≤ next dare M (fun h => ⨆ n : ℕ, (n : ℝ≥0∞) * f h) h u := by
    refine (next_const dare M hY 1 h u).ge.trans (next_mono dare M (fun h => ?_) h u)
    rw [← ENNReal.iSup_mul, ENNReal.iSup_natCast, ENNReal.top_mul (f0 h).ne']; exact le_top
  rw [h2] at h3; exact absurd h3 (by simp)

/-- **It never goes**, once `K` is large enough for the body. -/
lemma gloom_stays (hY : 0 < Y) (hz : 0 ≤ z) (hO : Own dare M better W) (hW : ∀ m, Measurable (W m)) (later : ∀ m h a, next dare M (W m) h a ≤ W m h) (grows : ∀ m h, W (m + 1) h ≤ W m h + cert dare M better h)
    (hf : Follows dare M better (fun m h => gloom M z K h * W m h) 0 act) (m : ℕ) (h : H) (f : Far M z h) (hK : slight z + ENNReal.ofReal Y + next dare M (cert dare M better) h true < K * next dare M (cert dare M better) h true) (K1 : 1 ≤ K) : act m h = false := by
  by_contra g
  rw [Bool.not_eq_false] at g
  have h0 := hf m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, g] at h0
  set G := next dare M (W (m + 1)) h true with hG
  set g0 := next dare M (cert dare M better) h true with hg0
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f)
  have Gt : G ≠ ⊤ := by
    refine ne_top_of_le_ne_top (b := (m + 1 + 1 : ℕ) * cert dare M better h) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (by rw [far_cert hY hz f]; exact ct)) ?_
    exact (later _ _ _).trans ((hO _ _).trans_le (min_le_left _ _))
  have cW : ∀ m h, cert dare M better h ≤ W m h := fun m h => by
    rw [hO m h]
    exact le_min (le_mul_of_one_le_left' (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))) (le_iInf fun u => (iInf_le _ u).trans le_self_add)
  have gG : g0 ≤ G := next_mono dare M (cW _) h true
  have h2 : W (m + 1) h ≤ slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y) := by
    refine ((hO _ _).trans_le (min_le_right _ _)).trans ((iInf_le _ true).trans ?_)
    rw [now, far_go hY hz f]
    refine add_le_add le_rfl ((next_mono dare M (grows (m + 1)) h true).trans ?_)
    rw [next_add dare M (hW _)]
    refine add_le_add le_rfl ((next_goes dare M (g := fun _ => ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const dare M hY _ _ _).le)
    cases o; exact went_cert hY g
  have h3 : K * G ≤ next dare M (fun h => gloom M z K h * W (m + 1) h) h true := by
    rw [hG, ← next_mul dare M ENNReal.coe_ne_top]
    refine next_goes dare M fun o h' g => ?_
    cases o; rw [gloom_not (gone hY f g)]
  have h4 : next dare M (fun h => gloom M z K h * W (m + 1) h) h false ≤ W (m + 1) h := by
    refine (next_goes dare M (g := W (m + 1)) fun o h' g => ?_).trans (later _ _ _)
    obtain ⟨y, rfl⟩ : ∃ y, h' = M.nx h (dare.key 0 false ()) y := by obtain ⟨y, e⟩ := g; exact ⟨y, by cases o; exact e⟩
    rw [gloom_far (far_same f (stay M h y)), ENNReal.coe_one, one_mul]
  have h5 : (slight z + ENNReal.ofReal z) + K * G ≤ (slight z + ENNReal.ofReal z) + (slight z + ENNReal.ofReal Y + G) := by
    calc _ ≤ now dare M better (fun m h => gloom M z K h * W m h) m h true := by rw [now, far_go hY hz f]; gcongr
      _ ≤ now dare M better (fun m h => gloom M z K h * W m h) m h false := h0.trans (iInf_le _ false)
      _ ≤ slight z + (slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y)) := by rw [now, far_stay f]; exact add_le_add le_rfl (h4.trans h2)
      _ = _ := by ring
  have h6 := (ENNReal.add_le_add_iff_left (ENNReal.add_ne_top.2 ⟨ct, ENNReal.ofReal_ne_top⟩)).1 h5
  obtain ⟨k, hk⟩ : ∃ k : ℝ≥0, K = k + 1 := ⟨K - 1, (tsub_add_cancel_of_le K1).symm⟩
  rw [hk] at h6 hK
  push_cast at h6 hK
  rw [add_mul, one_mul] at h6 hK
  have h7 := (ENNReal.add_le_add_iff_right Gt).1 h6
  have h8 : slight z + ENNReal.ofReal Y < k * g0 := (ENNReal.add_lt_add_iff_right (ne_top_of_le_ne_top Gt gG)).1 hK
  exact absurd (h7.trans_lt h8) (not_lt.2 (by gcongr))

/-- Who stays for ever loses in the end more than any power of the log times what another does. -/
lemma stays_lose (hY : 0 < Y) (Y1 : Y ≤ 1) {z : ℝ} (z1 : 1 ≤ z) {act : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool} (ha : ∀ m, Measurable (act m)) (stays : ∀ m h, Far (plain hY) z h → act m h = false)
    {h : {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)} (f : Far (plain hY) z h) {K : ℝ} (hK : 0 ≤ K) (p : ℕ) :
    ∃ (N : ℕ) (σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
      ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  have z0 : 0 ≤ z := by linarith
  have c1 : slight z ≤ 1 := (slight_le f).trans (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.exp_le_one_iff.2 (by linarith)))
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top c1
  have cp := ENNReal.toReal_pos (slight_pos z).ne' ct
  set c := (slight z).toReal with hc
  have ec : slight z = ENNReal.ofReal c := (ENNReal.ofReal_toReal ct).symm
  obtain ⟨t, tp, ht⟩ := beats_logs (a := c / ((K + 1) * 3 ^ p * (2 * (z + 2)))) (by positivity) p
  have t0' : (0 : ℝ) < t := by exact_mod_cast tp
  have t1' : (1 : ℝ) ≤ t := by exact_mod_cast tp
  refine ⟨t ^ 3, run (bold (plain hY) (t ^ 2)) (t ^ 3), pow_pos tp 3, fun n => bold_meas _ _, ?_⟩
  rw [lost_is hY better_meas (fun m => bold_meas _ m) _ _ le_rfl, lost_is hY better_meas ha _ _ le_rfl, Nat.sub_self, stay_loses hY _ 0 _ f fun m _ _ h f => stays m h f]
  have h1 : lost dare (plain hY) better (bold (plain hY) (t ^ 2)) (t ^ 3) 0 h ≤ ENNReal.ofReal (t ^ 2 * (z + 2)) := by
    have e : t ^ 3 = t ^ 2 + (t ^ 3 - t ^ 2) := (Nat.add_sub_cancel' (Nat.pow_le_pow_right tp (by norm_num))).symm
    rw [e]
    refine (bold_before hY (s := Y / t) (by positivity) _ _ 0 (zero_add _) h ?_).trans ?_
    · rw [f.1]
      have : 1 / (Y / (t : ℝ)) ^ 2 = (t : ℝ) ^ 2 * (Y ^ 2)⁻¹ := by field_simp
      rw [this]; push_cast; simp
    · rw [far_go hY z0 f]
      have h2 : ((t ^ 3 - t ^ 2 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (Y / t) ≤ (t ^ 2 : ℕ) := by
        rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
        refine ENNReal.ofReal_le_ofReal ?_
        calc _ ≤ ((t ^ 3 : ℕ) : ℝ) * (1 / t) := by gcongr; exact Nat.sub_le _ _
          _ = _ := by push_cast; field_simp
      calc _ ≤ ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z) + (t ^ 2 : ℕ) := by gcongr
        _ = ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z + 1) := by ring
        _ = _ := by rw [← ENNReal.ofReal_natCast, show z + 2 = 1 + z + 1 by ring, ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_add one_pos.le z0, ENNReal.ofReal_one]; push_cast; rfl
  refine (mul_le_mul_right h1 _).trans_lt ?_
  have l0 : 0 ≤ Real.log t := Real.log_natCast_nonneg t
  have l3 : Real.log ((t ^ 3 : ℕ) : ℝ) = 3 * Real.log t := by push_cast; rw [Real.log_pow]; norm_num
  rw [ec, ← ENNReal.ofReal_natCast, l3, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_lt_ofReal_iff (by positivity)]
  have h2 : (1 + 3 * Real.log t) ^ p ≤ 3 ^ p * (1 + Real.log t) ^ p := by rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) (by linarith) p
  have h3 : (1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2))) ≤ c * t := by
    calc _ ≤ c / ((K + 1) * 3 ^ p * (2 * (z + 2))) * t * ((K + 1) * 3 ^ p * (2 * (z + 2))) := by gcongr
      _ = _ := by field_simp
  set Q := 3 ^ p * (1 + Real.log t) ^ p * (z + 2) with hQ
  have Q0 : 0 < Q := by positivity
  calc _ ≤ K * (3 ^ p * (1 + Real.log t) ^ p) * (t ^ 2 * (z + 2)) := by gcongr
    _ = t ^ 2 * (K * Q) := by rw [hQ]; ring
    _ < t ^ 2 * ((K + 1) * Q * 2) := mul_lt_mul_of_pos_left (by linarith [mul_nonneg hK Q0.le]) (by positivity)
    _ = t ^ 2 * ((1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2)))) := by rw [hQ]; ring
    _ ≤ t ^ 2 * (c * t) := by gcongr
    _ = _ := by push_cast; ring

/-- **Too gloomy by one factor everywhere but at one belief, and it never asks.** In one `dare`, with any noise up to `1`: the critic is exact at the belief the agent starts from, and `K` times the exact one at every other. It is nowhere too hopeful in itself, and nowhere more than `K` times too gloomy. It misses its equation by no more than twice what isn't known, and that only at the one belief. Every agent that goes by it stays for ever, and loses in the end more than any power of the log times what another does. By `K` alone, at every belief, it would lose `K` times too much at most (`too_high`). -/
theorem rough (hY : 0 < Y) (Y1 : Y ≤ 1) : ∃ (K : ℝ≥0) (W : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → ℝ≥0∞), 1 ≤ K ∧ Own dare (plain hY) better W ∧
    Sound dare (plain hY) better (fun m h => gloom (plain hY) 2 K h * W m h) 2 2 ∧ (∀ S, Sees dare (plain hY) better (fun m h => gloom (plain hY) 2 K h * W m h) (K * 3) 0 S) ∧
    (∃ act, (∀ m, Measurable (act m)) ∧ Follows dare (plain hY) better (fun m h => gloom (plain hY) 2 K h * W m h) 0 act) ∧ (∃ h, Far (plain hY) 2 h) ∧
    ∀ act, (∀ m, Measurable (act m)) → Follows dare (plain hY) better (fun m h => gloom (plain hY) 2 K h * W m h) 0 act → ∀ h, Far (plain hY) 2 h → ∀ X : ℝ, 0 ≤ X → ∀ p : ℕ,
      ∃ (N : ℕ) (σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
        ENNReal.ofReal (X * (1 + Real.log N) ^ p) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  have z0 : (0 : ℝ) ≤ 2 := by norm_num
  obtain ⟨W, hO, hW, later, grows, -⟩ := least_own (B := dare) (M := plain hY) hY better_meas
  let h₀ : {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) := (⟨1, PosDef.one⟩, fun _ => -2)
  have f₀ : Far (plain hY) 2 h₀ := ⟨rfl, rfl⟩
  have g0 : 0 < next dare (plain hY) (cert dare (plain hY) better) h₀ true := next_pos hY (cert_meas_of better_meas) (cert_pos hY) h₀ true
  have ct : slight 2 ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f₀)
  have gt : next dare (plain hY) (cert dare (plain hY) better) h₀ true ≠ ⊤ := ne_top_of_le_ne_top (by rw [far_cert hY z0 f₀]; exact ct) (cert_next hY better_meas h₀ true)
  obtain ⟨n, hn⟩ := ENNReal.exists_nat_mul_gt g0.ne' (ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨ct, ENNReal.ofReal_ne_top (r := Y)⟩, gt⟩)
  have n1 : 1 ≤ n := by
    rcases Nat.eq_zero_or_pos n with rfl | k
    · simp at hn
    · exact k
  have K1 : (1 : ℝ≥0) ≤ (n : ℝ≥0) := by exact_mod_cast n1
  refine ⟨n, W, K1, hO, fun m h => ?_, fun S m hm h => ?_, goes_by better_meas fun m => gloom_meas.coe_nnreal_ennreal.mul (hW m), ⟨h₀, f₀⟩, fun act ha hf h f X hX p => ?_⟩
  · by_cases f : Far (plain hY) 2 h
    · refine (iInf_le _ false).trans ?_
      have h4 : next dare (plain hY) (fun h => gloom (plain hY) 2 n h * W (m + 1) h) h false ≤ W (m + 1) h := by
        refine (next_goes dare (plain hY) (g := W (m + 1)) fun o h' g => ?_).trans (later _ _ _)
        obtain ⟨y, rfl⟩ : ∃ y, h' = (plain hY).nx h (dare.key 0 false ()) y := by obtain ⟨y, e⟩ := g; exact ⟨y, by cases o; exact e⟩
        rw [gloom_far (far_same f (stay (plain hY) h y)), ENNReal.coe_one, one_mul]
      change _ ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (gloom (plain hY) 2 n h * W m h) + _
      rw [now, far_stay f, ← far_cert hY z0 f, gloom_far f]
      simp only [ENNReal.coe_one, one_mul, ENNReal.coe_ofNat]
      calc _ ≤ cert dare (plain hY) better h + (W m h + cert dare (plain hY) better h) := by gcongr; exact h4.trans (grows m h)
        _ = 1 * W m h + 2 * cert dare (plain hY) better h := by ring
        _ ≤ _ := by gcongr; exact le_self_add
    · have h1 := sound_mul (own_sound hY better_meas hO) K1 m h
      change _ ≤ (1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * (gloom (plain hY) 2 n h * W m h) + _
      rw [gloom_not f]
      refine ((iInf_mono fun u => ?_).trans h1).trans (by gcongr; simp)
      exact add_le_add le_rfl (next_mono dare (plain hY) (fun h => mul_le_mul_left (by exact_mod_cast gloom_le K1 h) _) h u)
  · have := own_sees hY better_meas hO S m hm h
    rw [zero_mul, add_zero] at this ⊢
    rw [mul_assoc]; exact mul_le_mul' (by exact_mod_cast gloom_le K1 h) this
  · refine stays_lose hY Y1 (by norm_num) ha (fun m h f => gloom_stays hY z0 hO hW later grows hf m h f ?_ K1) f hX p
    have e : next dare (plain hY) (cert dare (plain hY) better) h true = next dare (plain hY) (cert dare (plain hY) better) h₀ true := next_flat dare (plain hY) cert_flat true h h₀ ⟨f.1.trans f₀.1.symm, f.2.trans f₀.2.symm⟩
    rw [e]; simpa using hn
end Rough
end SlowCritic
end Bamdp

#print axioms Bamdp.SlowCritic.by_life
#print axioms Bamdp.SlowCritic.near_by_life
#print axioms Bamdp.SlowCritic.told_short
#print axioms Bamdp.SlowCritic.near_by_told
#print axioms Bamdp.SlowCritic.near_by_falls
#print axioms Bamdp.SlowCritic.near_by_slow
#print axioms Bamdp.SlowCritic.slow_of_moves
#print axioms Bamdp.SlowCritic.slow_of_steps
#print axioms Bamdp.SlowCritic.cheap_is_gloomy
#print axioms Bamdp.SlowCritic.rough
