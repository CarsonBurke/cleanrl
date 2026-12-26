import BamdpLadder
import Mathlib.Topology.Compactness.Compact

/-!
# Near Bayes without being told the prior

A life of `K` stretches. Each meets an unknown of its own, drawn from a prior `ρ` the agent isn't told. **Every stretch starts afresh at the same place**, and nothing of the world carries over in `untold`. Inside a stretch the world is any `Life`, with moves, chance and answers of use later, and a pay in `[0, 1]` an act. Stretches are in the world and in the proof; the agent below knows them only as the times at which it picks.

**In kind this is known, and it is not deep.** `course` is the bound for exponential weights on a bandit's own pay (Auer, Cesa-Bianchi, Freund, Schapire 2002), with ways to live in place of arms; `price` is the usual pair of worlds. What counts is what it is held against: a Bayes-optimal agent that IS told the prior, for any world inside a stretch, and what `course` and `wrong` leave of that for a life without marked stretches.

* `nothing_carries`: who is told `ρ` is paid at most `K` times the Bayes value of one stretch, whatever it keeps of the past; `bayes_exists`: some agent has that value.
* `untold`: a finite class `C` of agents for one stretch, any at all. One agent, not told `ρ`, picks among them by its own lived pay (`picker`). Against any agent told `ρ` it loses at most `K (Bayes less the best of C) + T √(2 K |C| log |C|)`. So what a try is worth need not be added or worked out: it shows in the pay of the stretch it was made in.
* `price`: some price is needed, and of this size in `K` for the worst prior at each `K`; for a favour `ε` that stays as it is `1/ε` in all is enough (`fixed` in review/untilwrong), which this picker doesn't reach. A stretch is one call of a coin that favours heads or tails by `1 / (2 √K)`, the prior is which. Not told, one loses `√K / 16` in the mean of the two, with a coin of one's own or without. `untold` gives at most `1.7 √K` there.

**What likeness is used.** Less than independent draws.
* `course`: none. In ANY life, one that answers to what is done too, the picker is paid what any one way would have been paid in the SAME stretches, each for itself, but for the fee.
* `unlike`: if what the stretches are doesn't hang on what was done, each may have a law of its own. The picker keeps up with the best single way over all of them. Likeness is needed only for one way to be good in all.
* `alike`: where the world does answer, it is enough that the way `j` is paid `u` in a stretch whatever was done before. If that is short by a drift `v`, it costs `v` a stretch (put `u - v` for `u`).

**Against** (`wrong`). Two ways, no chance, nothing unknown. To take pays 1 more now, to keep pays 2 in the next stretch. In every stretch by itself taking is better, so the picker comes to take, by the very bound that `course` gives: it is paid about 1 a stretch, and always keeping 2. It loses `n - 2 - fee` for good. More of life doesn't help; lived pay is held against the wrong thing, the stretch and not what comes of it.
* What would have to come back is the PLACE. Let a way be kept for a block of `l` stretches. If from wherever others have left things it is paid `l u - D` over a block, `alike` with blocks as stretches gives a loss of `D / l` a stretch and the fee of `K / l` blocks of length `l` (by hand). Here `D = 2`. For a door for good there is no such `D`.
* So for a life without marks: a way must be kept long against the time things take to come back, and there must be many such times in the life.

**Act by act, or whole agents.** Going in pays only for who then acts rightly inside.
* `act_by_act`: a room that pays 1 an act inside if one acts rightly, 0 if not, and 1/2 outside. An agent that would act wrongly inside stays out. Its critic of its own later acts is exact, for the act not taken too, and at each place it meets its act is strictly the best. It is paid `T / 2` a stretch where `T - 1 / 2` was to be had, in every stretch. So to better one act at a time where one goes isn't enough; asked inside as well, it is, in two steps (`mend` in review/untilwrong). (`UntilWrongDoubt.own_way` is this with losses; `UntilWrongHeld.settled` the same from a `V` that reads "tried or not". Both are the reader's.)
* `whole`: the picker, over a class that holds the agent that goes in AND acts rightly there, loses `fee` in all. For two ways it is ahead of the shy one from about 12 long stretches on (by hand).
* `halves`: over a class whose members each make at most one of the two changes, no way of picking is paid more than the shy one.
* **So the assumption is in the class: one member has to be near Bayes as a whole, with all changes that need each other made in it at once.** More of life doesn't stand in for that.
* `act_by_act` is for acts without a coin. Who goes in by chance now and then meets the room, and can mend the act inside there; whether that comes before it has stopped going in isn't treated.

What it does not say.
* **That a network learns this by its gradient.** The class is finite and the picker holds a number for each member. That weights stand for the picker is the reading, and isn't shown.
* That the class has a member near Bayes, see above. If the memory can't hold the posterior, `K` times that shortfall stays too.
* Sizes. The fee an act is `√(2 |C| log |C| / K)`, free of `T`: under 0.1 from about 4,600 stretches on for 10 ways, 1.4 million for 1,000. It counts ways as if none told of another. If a stretch showed what all ways would have been paid, `|C|` would leave the root and only `log |C|` stay (known; not here). So nearly all of the price is what likeness between WAYS would have to save.
* The picker is told `K` and `T`, takes ways at random, and weighs a pay by how likely it was to have taken that way. Without this weight the bound isn't shown.
* The bound is in the mean over chance and own coins, not for one life.
* `price` needs a favour that shrinks with `K`. For two priors that stay apart the price may be bounded.

Beside the older files. `CommonLaw.learn_first` explores, tells which of finitely many laws holds, and then follows the rule for it; it needs a cheap way to tell the law, and a rule for each. Here no law is told or named, and the ways need have nothing to do with laws. `Shares.together` holds the agent to a belief it is given. `Lessons.needed` says how doubt about a try falls with whole lessons, `1 / m`, which is the same `√K` seen from one try. `UntilWrongAccount.Trap` is `wrong` with a door for good.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntoldPrior
open Ladder

/-! ### Stretches, one after another -/

/-- The law of what a stretch ends in: a mean, and the ends that can be. -/
structure Law (E : Type*) where
  m : (E → ℝ) → ℝ
  ok : E → Prop
  add : ∀ F G, m (fun e => F e + G e) = m F + m G
  mul : ∀ c F, m (fun e => c * F e) = c * m F
  one : m (fun _ => 1) = 1
  mono : ∀ F G, (∀ e, ok e → F e ≤ G e) → m F ≤ m G

variable {C E : Type*} [Fintype C]

lemma Law.const (P : Law E) (c : ℝ) : P.m (fun _ => c) = c := by simpa [P.one] using P.mul c fun _ => 1

/-- What was lived: which way was taken in each stretch, and how it ended. Last first. -/
abbrev Past (C E : Type*) := List (C × E)

/-- A coin over ways, read off the past. -/
structure Coin (C E : Type*) [Fintype C] where
  p : Past C E → C → ℝ
  nn : ∀ R c, 0 ≤ p R c
  one : ∀ R, ∑ c, p R c = 1

/-- Mean pay over `n` more stretches. `Q R c` is the law of the next stretch lived by way `c`, after `R`. -/
noncomputable def lived (Q : Past C E → C → Law E) (won : E → ℝ) (μ : Coin C E) : ℕ → Past C E → ℝ
  | 0, _ => 0
  | n + 1, R => ∑ c, μ.p R c * (Q R c).m fun e => won e + lived Q won μ n ((c, e) :: R)

/-- What way `j` would have paid in each of the stretches the agent came to, for that stretch alone. -/
noncomputable def stood (Q : Past C E → C → Law E) (won : E → ℝ) (μ : Coin C E) (j : C) : ℕ → Past C E → ℝ
  | 0, _ => 0
  | n + 1, R => (Q R j).m won + ∑ c, μ.p R c * (Q R c).m fun e => stood Q won μ j n ((c, e) :: R)

lemma mean_const (μ : Coin C E) (R) (b : ℝ) : ∑ c, μ.p R c * b = b := by rw [← sum_mul, μ.one, one_mul]

/-! ### Picking by one's own lived pay -/

section Pick
variable [Nonempty C] [DecidableEq C] {Q : Past C E → C → Law E} {won : E → ℝ} {B η : ℝ}

noncomputable def total (η : ℝ) (L : C → ℝ) : ℝ := ∑ i, Real.exp (-(η * L i))

lemma total_pos (η) (L : C → ℝ) : 0 < total η L := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty

noncomputable def soft (η : ℝ) (L : C → ℝ) (c : C) : ℝ := Real.exp (-(η * L c)) / total η L

lemma soft_pos (η) (L : C → ℝ) (c) : 0 < soft η L c := div_pos (Real.exp_pos _) (total_pos η L)

/-- What fell short of `B`, held against the way that was taken, the more the less often it is taken. -/
noncomputable def short (won : E → ℝ) (B η : ℝ) : Past C E → C → ℝ
  | [] => fun _ => 0
  | s :: R => fun j => short won B η R j + if j = s.1 then (1 - won s.2 / B) / soft η (short won B η R) s.1 else 0

/-- **An agent that reads its own pay and nothing else.** It isn't told a prior, nor what it would have been paid otherwise. -/
noncomputable def picker (won : E → ℝ) (B η : ℝ) : Coin C E where
  p R := soft η (short won B η R)
  nn R c := (soft_pos _ _ _).le
  one R := by simp only [soft, ← sum_div]; exact div_self (total_pos _ _).ne'

lemma exp_neg_le {x : ℝ} (hx : 0 ≤ x) : Real.exp (-x) ≤ 1 - x + x ^ 2 / 2 := by
  have h1 := Real.quadratic_le_exp_of_nonneg hx
  have h2 : (0 : ℝ) < 1 + x + x ^ 2 / 2 := by positivity
  rw [Real.exp_neg]
  refine (inv_anti₀ h2 h1).trans ?_
  rw [inv_le_iff_one_le_mul₀ h2]
  nlinarith [sq_nonneg (x ^ 2)]

lemma total_step (hη : 0 ≤ η) (L : C → ℝ) (c) {l : ℝ} (h0 : 0 ≤ l) (h1 : l ≤ 1) :
    Real.log (total η fun j => L j + if j = c then l / soft η L c else 0) ≤ Real.log (total η L) - η * l + η ^ 2 / 2 / soft η L c := by
  have hp := soft_pos η L c
  have ht := total_pos η L
  set q := soft η L c with hq
  have hx : 0 ≤ η * (l / q) := by positivity
  have e : total η (fun j => L j + if j = c then l / q else 0) = total η L * (1 - q + q * Real.exp (-(η * (l / q)))) := by
    have h2 : Real.exp (-(η * L c)) = total η L * q := by rw [hq, soft]; field_simp
    have h3 : ∀ j, Real.exp (-(η * (L j + if j = c then l / q else 0))) = Real.exp (-(η * L j)) + if j = c then Real.exp (-(η * L c)) * (Real.exp (-(η * (l / q))) - 1) else 0 := fun j => by
      split_ifs with h
      · subst h; rw [mul_add, neg_add, Real.exp_add]; ring
      · rw [add_zero, add_zero]
    rw [total, sum_congr rfl fun j _ => h3 j, sum_add_distrib, sum_ite_eq' univ c, ite_eq_left (mem_univ c), h2, ← total.eq_1]; ring
  have h4 : 1 - q + q * Real.exp (-(η * (l / q))) ≤ 1 - η * l + η ^ 2 / 2 / q := by
    have h5 := mul_le_mul_of_nonneg_left (exp_neg_le hx) hp.le
    have h6 : q * (1 - η * (l / q) + (η * (l / q)) ^ 2 / 2) = q - η * l + η ^ 2 / 2 / q * l ^ 2 := by field_simp
    have h7 : η ^ 2 / 2 / q * l ^ 2 ≤ η ^ 2 / 2 / q * 1 := mul_le_mul_of_nonneg_left (pow_le_one₀ h0 h1) (by positivity)
    linarith
  have h8 : 0 < 1 - q + q * Real.exp (-(η * (l / q))) := by
    have := total_pos η fun j => L j + if j = c then l / q else 0
    rw [e] at this; exact (mul_pos_iff_of_pos_left ht).1 this
  rw [e, Real.log_mul ht.ne' h8.ne']
  have := Real.log_le_sub_one_of_pos h8
  linarith

/-- **In any life at all**, one that answers to what was done too: the picker is paid what any one way `j` would have been paid in the SAME stretches, each for itself, but for `B (log |C| / η + η n |C| / 2)`. -/
theorem course (hη : 0 < η) (hB : 0 < B) (hw : ∀ R c e, (Q R c).ok e → 0 ≤ won e ∧ won e ≤ B) (j : C) (n) :
    stood Q won (picker won B η) j n [] ≤ lived Q won (picker won B η) n [] + B * (Real.log (Fintype.card C) / η + η * n * Fintype.card C / 2) := by
  set μ := picker (C := C) won B η
  have key : ∀ n R, η / B * (stood Q won μ j n R - lived Q won μ n R) ≤ Real.log (total η (short won B η R)) + η * short won B η R j + n * (η ^ 2 * Fintype.card C / 2) := by
    intro n
    induction n with
    | zero =>
      intro R
      have h1 : Real.exp (-(η * short won B η R j)) ≤ total η (short won B η R) := single_le_sum (f := fun i => Real.exp (-(η * short won B η R i))) (fun _ _ => (Real.exp_pos _).le) (mem_univ j)
      have h2 := Real.log_le_log (Real.exp_pos _) h1
      rw [Real.log_exp] at h2
      simp [stood, lived]; linarith
    | succ n ih =>
      intro R
      set L := short won B η R with hL
      set G := Real.log (total η L) + η * L j + n * (η ^ 2 * Fintype.card C / 2) with hG
      have hp : ∀ c, 0 < μ.p R c := fun c => soft_pos _ _ _
      have h1 : ∀ c, (Q R c).m (fun e => η / B * (stood Q won μ j n ((c, e) :: R) - (won e + lived Q won μ n ((c, e) :: R)))) ≤
          G - η + η ^ 2 / 2 / μ.p R c + if j = c then η / μ.p R c * (1 - (Q R c).m won / B) else 0 := fun c => by
        have h2 : (Q R c).m (fun e => (G - η + η ^ 2 / 2 / μ.p R c + if j = c then η / μ.p R c else 0) + -(if j = c then η / μ.p R c / B else 0) * won e) =
            G - η + η ^ 2 / 2 / μ.p R c + if j = c then η / μ.p R c * (1 - (Q R c).m won / B) else 0 := by
          rw [Law.add, Law.const, Law.mul]; split_ifs <;> ring
        rw [← h2]
        refine (Q R c).mono _ _ fun e he => ?_
        obtain ⟨w0, w1⟩ := hw R c e he
        have h3 := ih ((c, e) :: R)
        have h4 : 0 ≤ 1 - won e / B := sub_nonneg.2 ((div_le_one hB).2 w1)
        have h5 := total_step hη.le L c h4 (by have := div_nonneg w0 hB.le; linarith)
        have e1 : short won B η ((c, e) :: R) = fun i => L i + if i = c then (1 - won e / B) / soft η L c else 0 := rfl
        rw [e1] at h3
        have e2 : soft η L c = μ.p R c := rfl
        rw [e2] at h3 h5
        have e3 : η / B * won e = η - η * (1 - won e / B) := by ring
        have e4 : η * (L j + if j = c then (1 - won e / B) / μ.p R c else 0) = η * L j + (if j = c then η / μ.p R c else 0) + -(if j = c then η / μ.p R c / B else 0) * won e := by split_ifs <;> ring
        rw [e4] at h3
        rw [mul_sub, mul_add, e3]; rw [mul_sub] at h3; rw [hG]; linarith
      have h6 : η / B * (stood Q won μ j (n + 1) R - lived Q won μ (n + 1) R) = η / B * (Q R j).m won + ∑ c, μ.p R c * (Q R c).m (fun e => η / B * (stood Q won μ j n ((c, e) :: R) - (won e + lived Q won μ n ((c, e) :: R)))) := by
        have h7 : ∀ c, (Q R c).m (fun e => η / B * (stood Q won μ j n ((c, e) :: R) - (won e + lived Q won μ n ((c, e) :: R)))) =
            η / B * ((Q R c).m (fun e => stood Q won μ j n ((c, e) :: R)) - (Q R c).m fun e => won e + lived Q won μ n ((c, e) :: R)) := fun c => by
          rw [Law.mul]; congr 1
          have := (Q R c).add (fun e => stood Q won μ j n ((c, e) :: R)) fun e => -1 * (won e + lived Q won μ n ((c, e) :: R))
          rw [Law.mul] at this
          rw [sub_eq_add_neg, ← neg_one_mul, ← this]; congr 1; funext e; ring
        simp only [h7, stood, lived]
        rw [show ∀ a b c : ℝ, η / B * (a + b - c) = η / B * a + η / B * (b - c) from fun a b c => by ring, ← sum_sub_distrib, mul_sum]
        congr 1; exact sum_congr rfl fun c _ => by ring
      rw [h6]
      have h8 : ∑ c, μ.p R c * (Q R c).m (fun e => η / B * (stood Q won μ j n ((c, e) :: R) - (won e + lived Q won μ n ((c, e) :: R)))) ≤ G - η + η ^ 2 / 2 * Fintype.card C + η * (1 - (Q R j).m won / B) := by
        refine (sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (h1 c) (hp c).le).trans (le_of_eq ?_)
        have h9 : ∀ c, μ.p R c * (G - η + η ^ 2 / 2 / μ.p R c + if j = c then η / μ.p R c * (1 - (Q R c).m won / B) else 0) = μ.p R c * (G - η) + η ^ 2 / 2 + if j = c then η * (1 - (Q R c).m won / B) else 0 := fun c => by
          have := (hp c).ne'
          split_ifs
          · field_simp
          · field_simp; ring
        rw [sum_congr rfl fun c _ => h9 c, sum_add_distrib, sum_add_distrib, mean_const, sum_ite_eq univ j, ite_eq_left (mem_univ j)]
        simp; ring
      rw [hG] at h8; push_cast
      have h10 : η / B * (Q R j).m won = η * ((Q R j).m won / B) := by ring
      linarith
  have h := key n []
  have h0 : total η (short (C := C) won B η []) = Fintype.card C := by simp [total, short]
  rw [h0] at h
  simp only [short, mul_zero, add_zero] at h
  have h1 := mul_le_mul_of_nonneg_left h (show 0 ≤ B / η by positivity)
  have h2 : B / η * (η / B * (stood Q won μ j n [] - lived Q won μ n [])) = stood Q won μ j n [] - lived Q won μ n [] := by field_simp
  have h3 : B / η * (Real.log (Fintype.card C) + n * (η ^ 2 * Fintype.card C / 2)) = B * (Real.log (Fintype.card C) / η + η * n * Fintype.card C / 2) := by field_simp
  linarith

/-- How fast to pick, for `n` stretches. -/
noncomputable def pace (C : Type*) [Fintype C] (n : ℕ) : ℝ := √(2 * Real.log (Fintype.card C) / (n * Fintype.card C))

/-- The price of not being told: `B √(2 n |C| log |C|)`. -/
noncomputable def fee (C : Type*) [Fintype C] (B : ℝ) (n : ℕ) : ℝ := B * √(2 * n * Fintype.card C * Real.log (Fintype.card C))

theorem course_fee (hB : 0 < B) (hw : ∀ R c e, (Q R c).ok e → 0 ≤ won e ∧ won e ≤ B) (hC : 2 ≤ Fintype.card C) (j : C) (n) :
    stood Q won (picker won B (pace C n)) j n [] ≤ lived Q won (picker won B (pace C n)) n [] + fee C B n := by
  rcases n.eq_zero_or_pos with rfl | hn
  · simp [stood, lived, fee]
  have hc : (0 : ℝ) < Fintype.card C := by exact_mod_cast (by omega : 0 < Fintype.card C)
  have hl : 0 < Real.log (Fintype.card C) := Real.log_pos (by exact_mod_cast hC)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hη : 0 < pace C n := Real.sqrt_pos.2 (by positivity)
  refine (course hη hB hw j n).trans (le_of_eq ?_)
  rw [fee]; congr 2
  have h1 : pace C n ^ 2 = 2 * Real.log (Fintype.card C) / (n * Fintype.card C) := Real.sq_sqrt (by positivity)
  have h2 : 2 * n * Fintype.card C * Real.log (Fintype.card C) = (pace C n * (n * Fintype.card C)) ^ 2 := by rw [mul_pow, h1]; field_simp
  rw [h2, Real.sqrt_sq (by positivity)]
  have h3 : Real.log (Fintype.card C) = pace C n ^ 2 * (n * Fintype.card C) / 2 := by rw [h1]; field_simp
  rw [h3]; field_simp; ring

/-- **What likeness is needed: way `j` is paid `u` in a stretch, whatever was done and met before.** No draws, no prior, nothing on the other ways. -/
theorem alike (hB : 0 < B) (hw : ∀ R c e, (Q R c).ok e → 0 ≤ won e ∧ won e ≤ B) (hC : 2 ≤ Fintype.card C) (j : C) {u : ℝ} (h : ∀ R, u ≤ (Q R j).m won) (n) :
    n * u ≤ lived Q won (picker won B (pace C n)) n [] + fee C B n := by
  refine le_trans ?_ (course_fee hB hw hC j n)
  have : ∀ (μ : Coin C E) (n : ℕ) (R : Past C E), n * u ≤ stood Q won μ j n R := fun μ n => by
    induction n with
    | zero => intro R; simp [stood]
    | succ n ih =>
      intro R
      have h1 : ∑ c, μ.p R c * (n * u) ≤ ∑ c, μ.p R c * (Q R c).m fun e => stood Q won μ j n ((c, e) :: R) :=
        sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (((Q R c).const _).symm.trans_le ((Q R c).mono _ _ fun e _ => ih _)) (μ.nn R c)
      rw [mean_const] at h1
      rw [stood]; push_cast; linarith [h R]
  exact this _ n []

/-- **No likeness between the stretches**, if what they are doesn't hang on what was done: the `k`-th has a law `M k` of its own. The picker is paid what the best one way is paid over all of them, but for the fee. -/
theorem unlike (hB : 0 < B) (M : ℕ → C → Law E) (hw : ∀ k c e, (M k c).ok e → 0 ≤ won e ∧ won e ≤ B) (hC : 2 ≤ Fintype.card C) (j : C) (n) :
    ∑ k ∈ range n, (M k j).m won ≤ lived (fun R => M R.length) won (picker won B (pace C n)) n [] + fee C B n := by
  refine le_trans (le_of_eq ?_) (course_fee (Q := fun R => M R.length) hB (fun R c e => hw R.length c e) hC j n)
  have : ∀ (μ : Coin C E) n R, stood (fun R => M R.length) won μ j n R = ∑ k ∈ range n, (M (R.length + k) j).m won := fun μ n => by
    induction n with
    | zero => intro R; simp [stood]
    | succ n ih =>
      intro R
      rw [stood, sum_range_succ', add_zero, add_comm]; congr 1
      simp only [ih, List.length_cons, Law.const, mean_const]
      exact sum_congr rfl fun k _ => by rw [show R.length + 1 + k = R.length + (k + 1) by ring]
  rw [this]; simp
end Pick

/-! ### Inside a stretch: any world, unknown, with a prior -/

section Inside
variable {Θ H A O : Type*} [Fintype Θ] [Fintype O]

/-- One stretch of `T` acts from `h₀`. What is unknown is `θ`, drawn from `ρ`. The state `h` is what the agent has seen in it, its pay `won h` with it. -/
structure Stretch (Θ H A O : Type*) [Fintype Θ] [Fintype O] where
  L : Θ → Life H A O
  ρ : Θ → ℝ
  nn : ∀ θ, 0 ≤ ρ θ
  one : ∑ θ, ρ θ = 1
  T : ℕ
  h₀ : H
  won : H → ℝ
  start : won h₀ = 0
  adds : ∀ θ h a o, won ((L θ).next h a o) = won h + (L θ).pay h a o
  pay0 : ∀ θ h a o, 0 ≤ (L θ).pay h a o
  pay1 : ∀ θ h a o, (L θ).pay h a o ≤ 1

/-- The mean of `F` where `n` more acts end. -/
noncomputable def ends (L : Life H A O) (σ : ℕ → H → A) (F : H → ℝ) : ℕ → H → ℝ
  | 0, h => F h
  | n + 1, h => ∑ o, L.p h (σ n h) o * ends L σ F n (L.next h (σ n h) o)

variable (S : Stretch Θ H A O) {σ : ℕ → H → A}

lemma ends_mono (θ) {F G : H → ℝ} : ∀ (n : ℕ) h, (∀ e, S.won h ≤ S.won e → S.won e ≤ S.won h + n → F e ≤ G e) → ends (S.L θ) σ F n h ≤ ends (S.L θ) σ G n h
  | 0, h, H => H h le_rfl (by simp)
  | n + 1, h, H => sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ends_mono θ n _ fun e h1 h2 => by
      rw [S.adds] at h1 h2
      have := S.pay0 θ h (σ n h) o; have := S.pay1 θ h (σ n h) o
      exact H e (by linarith) (by push_cast; linarith)) ((S.L θ).nn _ _ _)

lemma ends_add (L : Life H A O) (F G : H → ℝ) : ∀ n h, ends L σ (fun e => F e + G e) n h = ends L σ F n h + ends L σ G n h
  | 0, _ => rfl
  | n + 1, h => by simp only [ends, ends_add L F G n, mul_add, sum_add_distrib]

lemma ends_mul (L : Life H A O) (c : ℝ) (F : H → ℝ) : ∀ n h, ends L σ (fun e => c * F e) n h = c * ends L σ F n h
  | 0, _ => rfl
  | n + 1, h => by simp only [ends, ends_mul L c F n, mul_sum]; exact sum_congr rfl fun o _ => by ring

lemma ends_one (L : Life H A O) : ∀ n h, ends L σ (fun _ => 1) n h = 1
  | 0, _ => rfl
  | n + 1, h => by simp only [ends, ends_one L n, mul_one, L.one]

/-- What the stretch ends in for agent `σ`, `θ` drawn afresh. -/
noncomputable def Stretch.law (σ : ℕ → H → A) : Law H where
  m F := ∑ θ, S.ρ θ * ends (S.L θ) σ F S.T S.h₀
  ok h := 0 ≤ S.won h ∧ S.won h ≤ S.T
  add F G := by simp only [ends_add, mul_add, sum_add_distrib]
  mul c F := by simp only [ends_mul, mul_sum]; exact sum_congr rfl fun θ _ => by ring
  one := by simp only [ends_one, mul_one, S.one]
  mono F G h := sum_le_sum fun θ _ => mul_le_mul_of_nonneg_left (ends_mono S θ _ _ fun e h1 h2 => h e ⟨by rw [S.start] at h1; exact h1, by rw [S.start, zero_add] at h2; exact h2⟩) (S.nn θ)

/-- The mean pay of `σ` over one stretch. -/
noncomputable def Stretch.val (σ : ℕ → H → A) : ℝ := ∑ θ, S.ρ θ * earn (S.L θ) σ S.T S.h₀

lemma law_won (σ : ℕ → H → A) : (S.law σ).m S.won = S.val σ := by
  have : ∀ θ n h, ends (S.L θ) σ S.won n h = S.won h + earn (S.L θ) σ n h := fun θ n => by
    induction n with
    | zero => intro h; simp [ends, earn]
    | succ n ih =>
      intro h
      simp only [ends, earn, ih, S.adds, mul_add, sum_add_distrib, ← sum_mul, (S.L θ).one]; ring
  simp only [Stretch.law, Stretch.val, this, S.start, zero_add]

/-- There is an agent for one stretch that is best for the prior: the Bayes-optimal one, who is told `ρ`. -/
theorem bayes_exists [Finite A] [Nonempty A] : ∃ β : ℕ → H → A, ∀ σ, S.val σ ≤ S.val β := by
  classical
  let _ : TopologicalSpace A := ⊥
  have _ : DiscreteTopology A := ⟨rfl⟩
  have := Fintype.ofFinite A
  have h1 : ∀ θ n h, Continuous fun σ : ℕ → H → A => earn (S.L θ) σ n h := fun θ n => by
    induction n with
    | zero => intro h; exact continuous_const
    | succ n ih =>
      intro h
      have e : (fun σ : ℕ → H → A => earn (S.L θ) σ (n + 1) h) = fun σ => ∑ a, (if σ n h = a then (1 : ℝ) else 0) * ∑ o, (S.L θ).p h a o * ((S.L θ).pay h a o + earn (S.L θ) σ n ((S.L θ).next h a o)) := by
        funext σ; simp [earn]
      rw [e]
      refine continuous_finsetSum _ fun a _ => Continuous.mul ?_ (continuous_finsetSum _ fun o _ => continuous_const.mul (continuous_const.add (ih _)))
      exact (continuous_of_discreteTopology (f := fun b : A => if b = a then (1 : ℝ) else 0)).comp ((continuous_apply h).comp (continuous_apply n))
  obtain ⟨β, -, h2⟩ := isCompact_univ.exists_isMaxOn Set.univ_nonempty (continuous_finsetSum univ fun θ _ => continuous_const.mul (h1 θ S.T S.h₀)).continuousOn
  exact ⟨β, fun σ => h2 (Set.mem_univ σ)⟩

/-- **Nothing carries.** Who is told `ρ`, with a coin or without, on the whole past, is paid at most `K` times what the Bayes-optimal agent of one stretch is, and that agent itself is paid that. -/
theorem nothing_carries {β : ℕ → H → A} (hβ : ∀ σ, S.val σ ≤ S.val β) (μ : Coin C H) (does : Past C H → C → ℕ → H → A) (K : ℕ) :
    lived (fun R c => S.law (does R c)) S.won μ K [] ≤ K * S.val β ∧ ∀ ν : Coin C H, lived (fun _ _ => S.law β) S.won ν K [] = K * S.val β := by
  constructor
  · have : ∀ K R, lived (fun R c => S.law (does R c)) S.won μ K R ≤ K * S.val β := fun K => by
      induction K with
      | zero => intro R; simp [lived]
      | succ K ih =>
        intro R
        rw [lived, ← mean_const μ R (((K + 1 : ℕ) : ℝ) * S.val β)]
        refine sum_le_sum fun c _ => mul_le_mul_of_nonneg_left ?_ (μ.nn R c)
        refine ((S.law _).mono _ (fun e => S.won e + K * S.val β) fun e _ => add_le_add le_rfl (ih _)).trans ?_
        rw [Law.add, Law.const, law_won]; push_cast; linarith [hβ (does R c)]
    exact this K []
  · intro ν
    have : ∀ K R, lived (fun _ _ => S.law β) S.won ν K R = K * S.val β := fun K => by
      induction K with
      | zero => intro R; simp [lived]
      | succ K ih => intro R; simp only [lived, ih, Law.add, Law.const, law_won, mean_const]; push_cast; ring
    exact this K []

/-- **Not told the prior.** A class `way` of agents for one stretch. The picker isn't told `ρ` and reads its own pay. It falls behind ANY agent on the whole past that is told `ρ` by at most `K` times what the best of the class falls behind Bayes in one stretch, and `T √(2 K |C| log |C|)`. -/
theorem untold [Nonempty C] [DecidableEq C] {D : Type*} [Fintype D] (hT : 0 < S.T) (hC : 2 ≤ Fintype.card C) (way : C → ℕ → H → A) {β : ℕ → H → A} (hβ : ∀ σ, S.val σ ≤ S.val β) (j : C)
    (μ : Coin D H) (does : Past D H → D → ℕ → H → A) (K : ℕ) :
    lived (fun R c => S.law (does R c)) S.won μ K [] ≤ lived (fun _ c => S.law (way c)) S.won (picker S.won S.T (pace C K)) K [] + K * (S.val β - S.val (way j)) + fee C S.T K := by
  have h1 := (nothing_carries S hβ μ does K).1
  have h2 := alike (Q := fun _ c => S.law (way c)) (won := S.won) (B := S.T) (by exact_mod_cast hT) (fun _ _ _ h => h) hC j (fun _ => (law_won S (way j)).ge) K
  linarith
end Inside

/-! ### From below: a price like `√K` is needed -/

section Below
variable {ε : ℝ}

/-- One call a stretch: heads or tails. `s` is the side the coin favours, by `ε`. The end says if the call was right. -/
noncomputable def call (h0 : 0 ≤ ε) (h1 : ε ≤ 1 / 2) (s x : Bool) : Law Bool where
  m F := (if x = s then 1 / 2 + ε else 1 / 2 - ε) * F true + (if x = s then 1 / 2 - ε else 1 / 2 + ε) * F false
  ok _ := True
  add F G := by ring
  mul c F := by ring
  one := by split_ifs <;> ring
  mono F G h := add_le_add (mul_le_mul_of_nonneg_left (h _ trivial) (by split_ifs <;> linarith)) (mul_le_mul_of_nonneg_left (h _ trivial) (by split_ifs <;> linarith))

lemma call_m (h0 : 0 ≤ ε) (h1 : ε ≤ 1 / 2) (s x : Bool) (F) : (call h0 h1 s x).m F = (if x = s then 1 / 2 + ε else 1 / 2 - ε) * F true + (if x = s then 1 / 2 - ε else 1 / 2 + ε) * F false := rfl

def right (e : Bool) : ℝ := if e then 1 else 0

/-- **`√K / 16`.** The prior is one of two: the coin favours heads or tails by `1 / (2 √K)`. Who is told calls that side and is paid `1/2 + 1 / (2 √K)` a stretch. Any agent that isn't is behind by `√K / 16` in the mean of the two. -/
theorem price {K : ℕ} (hK : 0 < K) (h0 : 0 ≤ 1 / (2 * √K)) (h1 : 1 / (2 * √K) ≤ (1 : ℝ) / 2) (μ : Coin C Bool) (does : Past C Bool → C → Bool) :
    √K / 16 ≤ ∑ s : Bool, 1 / 2 * (K * (1 / 2 + 1 / (2 * √K)) - lived (fun R c => call h0 h1 s (does R c)) right μ K []) := by
  have hs : 0 < √(K : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hK)
  set ε : ℝ := 1 / (2 * √K) with hε
  have hε0 : 0 < ε := by positivity
  set q := √((1 / 2 + ε) * (1 / 2 - ε)) with hq
  have hq0 : 0 ≤ q := Real.sqrt_nonneg _
  have key : ∀ n R (a b : ℝ), 0 ≤ a → 0 ≤ b → 2 * ε * (1 / 2 * √(a * b) * ∑ k ∈ range n, (2 * q) ^ k - n * (a + b) / 16) ≤
      a * (n * (1 / 2 + ε) - lived (fun R c => call h0 h1 true (does R c)) right μ n R) + b * (n * (1 / 2 + ε) - lived (fun R c => call h0 h1 false (does R c)) right μ n R) := by
    intro n
    induction n with
    | zero => intro R a b _ _; simp [lived]
    | succ n ih =>
      intro R a b ha hb
      have amgm : 1 / 2 * √(a * b) - (a + b) / 16 ≤ min a b := by
        have h2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → 1 / 2 * √(a * b) - (a + b) / 16 ≤ a := fun a b ha hab => by
          have : √(a * b) ≤ 2 * a + b / 8 := Real.sqrt_le_iff.2 ⟨by linarith, by nlinarith [sq_nonneg (2 * a - b / 8)]⟩
          linarith
        rcases le_total a b with h | h
        · rw [min_eq_left h]; exact h2 a b ha h
        · rw [min_eq_right h, mul_comm a b, add_comm a b]; exact h2 b a hb h
      have split : ∀ c, 2 * ε * (1 / 2 * √(a * b) * ∑ k ∈ range (n + 1), (2 * q) ^ k - (n + 1 : ℕ) * (a + b) / 16) ≤
          a * ((n + 1 : ℕ) * (1 / 2 + ε) - (call h0 h1 true (does R c)).m fun e => right e + lived (fun R c => call h0 h1 true (does R c)) right μ n ((c, e) :: R)) +
          b * ((n + 1 : ℕ) * (1 / 2 + ε) - (call h0 h1 false (does R c)).m fun e => right e + lived (fun R c => call h0 h1 false (does R c)) right μ n ((c, e) :: R)) := fun c => by
        have up : (0 : ℝ) ≤ 1 / 2 + ε := by linarith
        have lo : (0 : ℝ) ≤ 1 / 2 - ε := by linarith
        have r1 : √(a * (1 / 2 + ε) * (b * (1 / 2 - ε))) = √(a * b) * q := by rw [hq, ← Real.sqrt_mul (mul_nonneg ha hb)]; congr 1; ring
        have r2 : √(a * (1 / 2 - ε) * (b * (1 / 2 + ε))) = √(a * b) * q := by rw [hq, ← Real.sqrt_mul (mul_nonneg ha hb)]; congr 1; ring
        have g : ∑ k ∈ range (n + 1), (2 * q) ^ k = 2 * q * ∑ k ∈ range n, (2 * q) ^ k + 1 := by rw [sum_range_succ', mul_sum]; simp only [pow_succ, pow_zero]; congr 1; exact sum_congr rfl fun k _ => by ring
        have m1 := min_le_left a b
        have m2 := min_le_right a b
        have am := mul_le_mul_of_nonneg_left amgm (show 0 ≤ 2 * ε by linarith)
        rw [g]
        cases does R c
        · have t := ih ((c, true) :: R) _ _ (mul_nonneg ha lo) (mul_nonneg hb up)
          have f := ih ((c, false) :: R) _ _ (mul_nonneg ha up) (mul_nonneg hb lo)
          rw [r2] at t; rw [r1] at f
          have := mul_le_mul_of_nonneg_left m1 (show 0 ≤ 2 * ε by linarith)
          simp only [call_m, right, Bool.false_eq_true, ite_false, ite_true]; push_cast
          linarith
        · have t := ih ((c, true) :: R) _ _ (mul_nonneg ha up) (mul_nonneg hb lo)
          have f := ih ((c, false) :: R) _ _ (mul_nonneg ha lo) (mul_nonneg hb up)
          rw [r1] at t; rw [r2] at f
          have := mul_le_mul_of_nonneg_left m2 (show 0 ≤ 2 * ε by linarith)
          simp only [call_m, right, Bool.true_eq_false, ite_false, ite_true]; push_cast
          linarith
      have h2 := sum_le_sum fun c (_ : c ∈ univ) => mul_le_mul_of_nonneg_left (split c) (μ.nn R c)
      rw [mean_const] at h2
      refine h2.trans (le_of_eq ?_)
      simp only [lived, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, mean_const]
      rw [mul_sum, mul_sum]
      congr 1 <;> congr 1 <;> exact sum_congr rfl fun c _ => by ring
  have h2 := key K [] (1 / 2) (1 / 2) (by norm_num) (by norm_num)
  have hKs : √(K : ℝ) ^ 2 = K := Real.sq_sqrt (Nat.cast_nonneg K)
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hε2 : 4 * ε ^ 2 = 1 / K := by rw [hε, div_pow, mul_pow, hKs]; field_simp; norm_num
  have q1 : 1 - 1 / K ≤ 2 * q := by
    have e1 : (2 * q) ^ 2 = 1 - 1 / K := by rw [mul_pow, hq, Real.sq_sqrt (mul_nonneg (by linarith) (by linarith)), ← hε2]; ring
    have e2 : 2 * q ≤ 1 := by
      have : (2 * q) ^ 2 ≤ 1 := by rw [e1]; have : (0 : ℝ) ≤ 1 / K := by positivity
                                   linarith
      nlinarith
    rw [← e1]; nlinarith
  have hsum : (K : ℝ) / 2 ≤ ∑ k ∈ range K, (2 * q) ^ k := by
    have h3 : ∀ k ∈ range K, 1 - (k : ℝ) / K ≤ (2 * q) ^ k := fun k _ => by
      have h4 := one_add_mul_le_pow (show (-2 : ℝ) ≤ 2 * q - 1 by linarith) k
      have h5 := mul_le_mul_of_nonneg_left q1 (Nat.cast_nonneg (α := ℝ) k)
      rw [show 1 + (2 * q - 1) = 2 * q by ring] at h4
      refine le_trans (le_of_eq ?_) (le_trans (by linarith : (1 : ℝ) + (k * (1 - 1 / K) - k) ≤ _) h4); ring
    refine le_trans ?_ (sum_le_sum h3)
    rw [sum_sub_distrib, ← sum_div]
    have h6 : (∑ k ∈ range K, (k : ℝ)) * 2 = K * (K - 1) := by
      have := sum_range_id_mul_two K
      have h7 : ((∑ k ∈ range K, k : ℕ) : ℝ) * 2 = K * ((K - 1 : ℕ) : ℝ) := by exact_mod_cast this
      rw [Nat.cast_sub hK] at h7; push_cast at h7; exact h7
    have h8 : (∑ k ∈ range K, (k : ℝ)) / K = (K - 1) / 2 := by rw [div_eq_div_iff hK'.ne' two_ne_zero, h6]; ring
    rw [h8]; simp; linarith
  rw [show √((1 : ℝ) / 2 * (1 / 2)) = 1 / 2 by rw [← sq]; exact Real.sqrt_sq (by norm_num)] at h2
  rw [Fintype.sum_bool]
  refine le_trans ?_ h2
  have h9 : 2 * ε * (K / 16) = √K / 16 := by
    have : 2 * ε * K = √K := by rw [hε]; field_simp; exact hKs.symm
    linarith
  rw [← h9]
  exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
end Below

/-! ### Act by act, or whole agents: the room -/

section Room

/-- Outside every act pays 1/2. Inside `true` pays 1 and `false` nothing. -/
noncomputable def gives (i a : Bool) : ℝ := if i then (if a then 1 else 0) else 1 / 2

/-- A stretch that starts outside. `true` goes in, for as long as the stretch lasts. No chance, nothing unknown. A place is: inside or not, and the pay so far. -/
noncomputable def room (T : ℕ) : Stretch Unit (Bool × ℝ) Bool Unit where
  L _ := ⟨fun _ _ _ => 1, fun h a _ => (h.1 || a, h.2 + gives h.1 a), fun h a _ => gives h.1 a, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
  ρ _ := 1
  nn _ := zero_le_one
  one := by simp
  T := T
  h₀ := (false, 0)
  won := Prod.snd
  start := rfl
  adds _ _ _ _ := rfl
  pay0 _ h a _ := by simp only [gives]; split_ifs <;> norm_num
  pay1 _ h a _ := by simp only [gives]; split_ifs <;> norm_num

/-- Never goes in, and would act wrongly inside. -/
def shy : ℕ → Bool × ℝ → Bool := fun _ _ => false

/-- Goes in, and acts rightly there. -/
def bold : ℕ → Bool × ℝ → Bool := fun _ _ => true

variable {T : ℕ} {σ : ℕ → Bool × ℝ → Bool}

lemma room_step (n i x) : earn ((room T).L ()) σ (n + 1) (i, x) = gives i (σ n (i, x)) + earn ((room T).L ()) σ n (i || σ n (i, x), x + gives i (σ n (i, x))) := by simp [earn, room]

lemma room_val (σ) : (room T).val σ = earn ((room T).L ()) σ T (false, 0) := by simp [Stretch.val, room]

lemma stays (h : ∀ n x, σ n (false, x) = false) : ∀ (n : ℕ) x, earn ((room T).L ()) σ n (false, x) = n / 2
  | 0, x => by simp [earn]
  | n + 1, x => by rw [room_step, h, Bool.or_false, stays h n]; simp [gives]; ring

lemma lost_in (h : ∀ n x, σ n (true, x) = false) : ∀ (n : ℕ) x, earn ((room T).L ()) σ n (true, x) = 0
  | 0, x => by simp [earn]
  | n + 1, x => by rw [room_step, h, Bool.true_or, lost_in h n]; simp [gives]

lemma in_le : ∀ (n : ℕ) x, earn ((room T).L ()) σ n (true, x) ≤ n
  | 0, x => by simp [earn]
  | n + 1, x => by
    have := in_le n (x + gives true (σ n (true, x)))
    have h : gives true (σ n (true, x)) ≤ 1 := by simp only [gives]; split_ifs <;> norm_num
    rw [room_step, Bool.true_or]; push_cast; linarith

lemma out_le : ∀ (n : ℕ) x, earn ((room T).L ()) σ (n + 1) (false, x) ≤ n + 1 / 2
  | 0, x => by rw [room_step]; simp [earn, gives]
  | n + 1, x => by
    rw [room_step, Bool.false_or, show ∀ a, gives false a = 1 / 2 from fun _ => rfl]
    cases σ (n + 1) (false, x)
    · have := out_le n (x + 1 / 2); push_cast; linarith
    · have := in_le (T := T) (σ := σ) (n + 1) (x + 1 / 2); push_cast at this ⊢; linarith

lemma bold_in : ∀ (n : ℕ) x, earn ((room T).L ()) bold n (true, x) = n
  | 0, x => by simp [earn]
  | n + 1, x => by rw [room_step, Bool.true_or, bold_in n]; simp [gives, bold]; ring

lemma bold_val (hT : 0 < T) : (room T).val bold = T - 1 / 2 := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt hT
  rw [room_val, zero_add, room_step, Bool.false_or, show ∀ n h, bold n h = true from fun _ _ => rfl, bold_in]; simp [gives]; ring

/-- **Act by act it never moves.** `shy` stays outside. At every place it meets its act is best by its own later acts, held against a critic of them that is exact, for the act not taken too; strictly so while an act is left. It is paid `T / 2` in every stretch, where `T - 1 / 2` was to be had, and no agent has more. -/
theorem act_by_act : (∀ n x a, 0 ≤ Ladder.price ((room T).L ()) (earn ((room T).L ()) shy) n (false, x) a) ∧ (∀ n x, Ladder.price ((room T).L ()) (earn ((room T).L ()) shy) n (false, x) false = 0) ∧
    (∀ n x, 0 < Ladder.price ((room T).L ()) (earn ((room T).L ()) shy) (n + 1) (false, x) true) ∧
    (room T).val shy = T / 2 ∧ (0 < T → (room T).val bold = T - 1 / 2 ∧ ∀ σ, (room T).val σ ≤ (room T).val bold) := by
  have f : ∀ n x, Ladder.price ((room T).L ()) (earn ((room T).L ()) shy) n (false, x) false = 0 := fun n x => by
    rw [Ladder.price, stays fun _ _ => rfl]
    have := stays (T := T) (σ := shy) (fun _ _ => rfl) n (x + 1 / 2)
    simp [room, gives] at this ⊢; rw [this]; ring
  have t : ∀ n x, Ladder.price ((room T).L ()) (earn ((room T).L ()) shy) n (false, x) true = n / 2 := fun n x => by
    rw [Ladder.price, stays fun _ _ => rfl]
    have := lost_in (T := T) (σ := shy) (fun _ _ => rfl) n (x + 1 / 2)
    simp [room, gives] at this ⊢; rw [this]; ring
  refine ⟨fun n x a => ?_, f, fun n x => ?_, by rw [room_val, stays fun _ _ => rfl], fun hT => ⟨bold_val hT, fun σ => ?_⟩⟩
  · cases a
    · exact (f n x).ge
    · rw [t]; positivity
  · rw [t]; positivity
  · rw [bold_val hT, room_val]
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt hT
    refine (out_le _ _).trans (le_of_eq ?_); push_cast; ring

/-- **Whole agents.** If the class holds `bold`, the picker loses `fee` in all, against any agent. -/
theorem whole [Nonempty C] [DecidableEq C] (hT : 0 < T) (hC : 2 ≤ Fintype.card C) (way : C → ℕ → Bool × ℝ → Bool) {j : C} (hj : way j = bold) (K : ℕ) :
    K * (T - 1 / 2 : ℝ) ≤ lived (fun _ c => (room T).law (way c)) (room T).won (picker (room T).won T (pace C K)) K [] + fee C T K := by
  rw [← bold_val hT, ← hj]
  exact alike (Q := fun _ c => (room T).law (way c)) (by exact_mod_cast hT) (fun _ _ _ h => h) hC j (fun _ => (law_won _ _).ge) K

/-- **The class is the assumption.** If each member makes at most one of the two changes, so stays out or acts wrongly inside, then no way of picking is paid more than `shy`. -/
theorem halves (way : C → ℕ → Bool × ℝ → Bool) (h : ∀ c, (∀ n x, way c n (false, x) = false) ∨ ∀ n x, way c n (true, x) = false) (μ : Coin C (Bool × ℝ)) (K : ℕ) :
    lived (fun _ c => (room T).law (way c)) (room T).won μ K [] ≤ K * (T / 2 : ℝ) := by
  have wrong_in : ∀ σ : ℕ → Bool × ℝ → Bool, (∀ n x, σ n (true, x) = false) → ∀ (n : ℕ) x, earn ((room T).L ()) σ n (false, x) ≤ n / 2 := fun σ hσ n => by
    induction n with
    | zero => intro x; simp [earn]
    | succ n ih =>
      intro x
      rw [room_step, Bool.false_or, show ∀ a, gives false a = 1 / 2 from fun _ => rfl]
      cases σ n (false, x)
      · have := ih (x + 1 / 2); push_cast; linarith
      · rw [lost_in hσ]; push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  have v : ∀ c, (room T).val (way c) ≤ T / 2 := fun c => by
    rw [room_val]; rcases h c with h | h
    · exact (stays h _ _).le
    · exact wrong_in _ h _ _
  have : ∀ K R, lived (fun _ c => (room T).law (way c)) (room T).won μ K R ≤ K * (T / 2 : ℝ) := fun K => by
    induction K with
    | zero => intro R; simp [lived]
    | succ K ih =>
      intro R
      rw [lived, ← mean_const μ R (((K + 1 : ℕ) : ℝ) * (T / 2 : ℝ))]
      refine sum_le_sum fun c _ => mul_le_mul_of_nonneg_left ?_ (μ.nn R c)
      refine (((room T).law _).mono _ (fun e => (room T).won e + K * (T / 2 : ℝ)) fun e _ => add_le_add le_rfl (ih _)).trans ?_
      rw [Law.add, Law.const, law_won]; push_cast; linarith [v c]
  exact this K []
end Room

/-! ### Against: what is done in a stretch changes the next -/

section Against

/-- The end is sure. -/
def sure {E : Type*} (e : E) : Law E := ⟨fun F => F e, fun e' => e' = e, fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ _ h => h e rfl⟩

/-- Was the last stretch kept? -/
def kept : Past Bool ℝ → ℝ
  | [] => 1
  | s :: _ => if s.1 then 0 else 1

/-- Two ways: `true` takes 1 more now, `false` keeps. What was kept pays 2 in the next stretch, whoever lives it. -/
def field (R : Past Bool ℝ) (c : Bool) : Law ℝ := sure ((if c then 1 else 0) + 2 * kept R)

lemma twice (μ : Coin Bool ℝ) : ∀ n R, 2 * lived field id μ n R ≤ n + 2 * kept R + stood field id μ true n R
  | 0, R => by have : 0 ≤ kept R := by unfold kept; split <;> [norm_num; split_ifs <;> norm_num]
               simp [lived, stood, this]
  | n + 1, R => by
    have h : ∀ c, 2 * ((if c then 1 else 0) + 2 * kept R + lived field id μ n ((c, (if c then 1 else 0) + 2 * kept R) :: R)) ≤ (n + 2 + 4 * kept R) + stood field id μ true n ((c, (if c then 1 else 0) + 2 * kept R) :: R) := fun c => by
      have := twice μ n ((c, (if c then 1 else 0) + 2 * kept R) :: R)
      cases c <;> simp [kept] at this ⊢ <;> linarith
    have h1 := sum_le_sum fun c (_ : c ∈ univ) => mul_le_mul_of_nonneg_left (h c) (μ.nn R c)
    simp only [mul_add _ (_ : ℝ) (stood _ _ _ _ _ _), sum_add_distrib (f := fun c => μ.p R c * (n + 2 + 4 * kept R)), mean_const] at h1
    have e1 : 2 * lived field id μ (n + 1) R = ∑ c, μ.p R c * (2 * ((if c then 1 else 0) + 2 * kept R + lived field id μ n ((c, (if c then 1 else 0) + 2 * kept R) :: R))) := by
      rw [lived, mul_sum]; exact sum_congr rfl fun c _ => by simp only [field, sure, id]; ring
    have e2 : stood field id μ true (n + 1) R = 1 + 2 * kept R + ∑ c, μ.p R c * stood field id μ true n ((c, (if c then 1 else 0) + 2 * kept R) :: R) := by
      rw [stood]; simp [field, sure]
    rw [e1, e2]; push_cast; linarith

/-- Always keep. -/
def keeper : Coin Bool ℝ := ⟨fun _ c => if c then 0 else 1, fun _ c => by split_ifs <;> norm_num, fun _ => by simp⟩

/-- **Wrong for good.** To keep pays 2 a stretch. In each stretch by itself to take pays 1 more, so the picker, and for the very bound of `course`, comes to take: it is paid about 1. It loses `n - 2 - fee`, and more of life makes it worse. -/
theorem wrong (n : ℕ) : lived field id keeper n [] = 2 * n ∧ lived field id (picker id 3 (pace Bool n)) n [] ≤ n + 2 + fee Bool 3 n := by
  constructor
  · have : ∀ n R, kept R = 1 → lived field id keeper n R = 2 * n := fun n => by
      induction n with
      | zero => intro R _; simp [lived]
      | succ n ih => intro R h; rw [lived]; simp [keeper, field, sure, h]; rw [← keeper, ih _ (by simp [kept])]; ring
    exact this n [] rfl
  · have h1 := twice (picker id 3 (pace Bool n)) n []
    have h2 := course_fee (Q := field) (won := id) (B := 3) (by norm_num) (fun R c e he => by
      obtain rfl : e = _ := he
      have : kept R = 0 ∨ kept R = 1 := by unfold kept; split <;> [right; split_ifs] <;> simp
      rcases this with h | h <;> cases c <;> simp [h] <;> norm_num) (by simp) true n
    have h3 : kept [] = 1 := rfl
    rw [h3] at h1; linarith
end Against
end UntoldPrior
end Bamdp

#print axioms Bamdp.UntoldPrior.course
#print axioms Bamdp.UntoldPrior.course_fee
#print axioms Bamdp.UntoldPrior.alike
#print axioms Bamdp.UntoldPrior.unlike
#print axioms Bamdp.UntoldPrior.bayes_exists
#print axioms Bamdp.UntoldPrior.nothing_carries
#print axioms Bamdp.UntoldPrior.untold
#print axioms Bamdp.UntoldPrior.price
#print axioms Bamdp.UntoldPrior.act_by_act
#print axioms Bamdp.UntoldPrior.whole
#print axioms Bamdp.UntoldPrior.halves
#print axioms Bamdp.UntoldPrior.wrong
