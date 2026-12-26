import BamdpLatent
import BamdpWriteRule

/-!
# Looking at one error in pieces, and why no piece need be kept apart

Two ways to look at the Bayes-optimal claim and its error: `n` acts left times a rate, and a rest; what living did to it, and what learning did. None of them is a part of a learner here. The question is whether one state with one write along the doubt does already what each would do.

**It does, for every piece that is a fixed key into the state.**
* `parts_are_one`: parts kept apart and written along their joint doubt claim at every key and time what one state over the whole keys claims. What the parts held more is only a doubt to start from.
* `every_piece`: no straight-line reading of the record knows any piece better in the mean square than the state does, though it be made for that piece alone.
* `no_harm`: no write leaves any piece worse known, however large the key and the noise in the error. A factor `n` in the key is met by a smaller write.

**It doesn't, where the claim doesn't ask what is known.**
* `no_worth`: what makes a belief right, that no write can be foreseen, makes the learning piece of every such claim 0 in the mean. All acts look alike in what they teach.
* `key_must_know`: a life in which belief and claims are right, acts are best by them, nothing is ever tried, and a fixed share of all pay is missed. In the same life the Bayes-optimal claim is linear with a key that shows what was seen. What was short is the key, not a piece.

**Rate and rest.**
* `rise`: in any split, the foreseeable rise of the rate times the acts left is, for the best act, the pay given up now and what the rest falls by.
* `no_rise`: if one rate for each memory leaves a bounded rest, no act raises the rate in the mean. Then what learning is worth stands in the rest (`in_the_rest`).
* `no_bound`: the rest need not be bounded; it holds the finding out still to be paid.
* `foreseen`, `rate_error`: errors cost only by what can be foreseen of them and differs between acts. A constant error of the rate costs nothing, nor does jitter that has nothing to do with the act.
* `one_path`: whatever is made of `t` noisy acts, the rate is known no better than to about `1 / √(8 t)`.

**Living and learning.**
* `account`: against the best plan held without learning, a life gains what each new memory gives over the plan held so far, both read at the new memory, less the pay given up. The first is never below 0.
* `place_tells`: read instead at the same place with the old and the new belief, the learning piece can be below 0 in the mean.
* `little`: and for the full claim it isn't what finding out is worth.

What it does not say.
* `parts_are_one` to `no_worth` are for claims linear in the state, a right first doubt, noise of one known size that has nothing to do with the key, and keys given before the life. With a wrong first doubt a split can help, by what it says about the doubt.
* Nothing on how a key comes to show what is known, or how many moments of one life that takes (`BamdpMoments`).
* Not new: average-reward and differential claims, the performance difference (Kakade, Langford), the Kalman filter as best linear reading, and that acting by means alone stops learning.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Pace
open Finset Latent Filter

section Split
variable {A O : Type*} [Fintype O] {L : Life A O} {π σ : ℕ → List (A × O) → A}

/-- The mean of `x` read after act `a`. -/
def mean (L : Life A O) (h : List (A × O)) (a : A) (x : List (A × O) → ℝ) : ℝ := ∑ o, L.q h a o * x ((a, o) :: h)

/-- The mean pay of act `a`. -/
def paid (L : Life A O) (h : List (A × O)) (a : A) : ℝ := ∑ o, L.q h a o * L.r h a o

lemma next_eq (h : List (A × O)) (a : A) (F : List (A × O) → ℝ) : L.next h a F = paid L h a + mean L h a F := by
  rw [Life.next, paid, mean, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring

lemma mean_lin (h : List (A × O)) (a : A) (c : ℝ) (x y : List (A × O) → ℝ) : mean L h a (fun h => c * x h + y h) = c * mean L h a x + mean L h a y := by
  rw [mean, mean, mean, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring

lemma mean_le {x : List (A × O) → ℝ} {B : ℝ} (hx : ∀ h, x h ≤ B) (h : List (A × O)) (a : A) : mean L h a x ≤ B := by
  calc _ ≤ ∑ o, L.q h a o * B := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hx _) (L.pos h a o)
    _ = B := by rw [← sum_mul, L.one, one_mul]

lemma le_mean {x : List (A × O) → ℝ} {B : ℝ} (hx : ∀ h, B ≤ x h) (h : List (A × O)) (a : A) : B ≤ mean L h a x := by
  calc B = ∑ o, L.q h a o * B := by rw [← sum_mul, L.one, one_mul]
    _ ≤ _ := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hx _) (L.pos h a o)

variable [Fintype A] [Nonempty A]

lemma best_ge (n : ℕ) (h : List (A × O)) (a : A) : L.next h a (L.best n) ≤ L.best (n + 1) h := le_sup' (fun a => L.next h a (L.best n)) (mem_univ a)

lemma best_act (n : ℕ) (h : List (A × O)) : ∃ a, L.best (n + 1) h = L.next h a (L.best n) := by
  obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' univ_nonempty fun a => L.next h a (L.best n)
  exact ⟨a, ha⟩

/-- **What a rise of the rate is worth.** Split the Bayes-optimal claim any way into `n` times a rate and a rest. Under each act the foreseeable rise of the rate, times the acts left, is at most the pay given up now (rate less pay) and what the rest falls by. For the best act it is just that. -/
theorem rise {g b : ℕ → List (A × O) → ℝ} (split : ∀ n h, L.best n h = n * g n h + b n h) (n : ℕ) (h : List (A × O)) :
    (∀ a, n * (mean L h a (g n) - g (n + 1) h) ≤ (g (n + 1) h - paid L h a) + (b (n + 1) h - mean L h a (b n))) ∧
      ∃ a, n * (mean L h a (g n) - g (n + 1) h) = (g (n + 1) h - paid L h a) + (b (n + 1) h - mean L h a (b n)) := by
  have e : ∀ a, L.next h a (L.best n) = paid L h a + (n * mean L h a (g n) + mean L h a (b n)) := fun a => by rw [next_eq, funext (split n), mean_lin]
  have s := split (n + 1) h
  push_cast at s
  refine ⟨fun a => ?_, ?_⟩
  · have := best_ge (L := L) n h a; rw [e] at this; linarith
  · obtain ⟨a, ha⟩ := best_act (L := L) n h
    rw [e] at ha; exact ⟨a, by linarith⟩

/-- **A rest that stays bounded leaves the rate nothing to say about learning.** If one rate for each memory, whatever the number of acts left, splits the Bayes-optimal claim up to a rest within `B`, then no act raises the rate in the mean, at any memory; and some act keeps it. -/
theorem no_rise {g : List (A × O) → ℝ} {B : ℝ} (hB : ∀ n h, |L.best n h - n * g h| ≤ B) (h : List (A × O)) : (∀ a, mean L h a g ≤ g h) ∧ ∃ a, mean L h a g = g h := by
  have split : ∀ n h, L.best n h = n * (fun _ => g) n h + (fun n h => L.best n h - n * g h) n h := fun n h => by ring
  have hi : ∀ n a, |mean L h a fun h => L.best n h - n * g h| ≤ B := fun n a => abs_le.2 ⟨le_mean (fun h => (abs_le.1 (hB n h)).1) h a, mean_le (fun h => (abs_le.1 (hB n h)).2) h a⟩
  have small : ∀ {x c : ℝ}, (∀ n : ℕ, n * x ≤ c) → x ≤ 0 := fun {x c} hx => by
    by_contra hp
    obtain ⟨n, hn⟩ := exists_nat_gt (c / x)
    rw [div_lt_iff₀ (not_le.1 hp)] at hn
    linarith [hx n]
  have up : ∀ a, mean L h a g ≤ g h := fun a => by
    have := small (x := mean L h a g - g h) (c := g h - paid L h a + (B + B)) fun n => by
      have h1 := (rise split n h).1 a
      have h2 := abs_le.1 (hB (n + 1) h)
      have h3 := abs_le.1 (hi n a)
      beta_reduce at h1; linarith [h1, h2.2, h3.1]
    linarith
  refine ⟨up, ?_⟩
  by_contra hno
  push Not at hno
  have lt : ∀ a, 0 < g h - mean L h a g := fun a => sub_pos.2 (lt_of_le_of_ne (up a) (hno a))
  obtain ⟨a₀, -, h₀⟩ := exists_mem_eq_inf' univ_nonempty fun a => g h - mean L h a g
  set d := univ.inf' univ_nonempty fun a => g h - mean L h a g
  have hd : 0 < d := h₀ ▸ lt a₀
  have hp : ∀ a, paid L h a ≤ univ.sup' univ_nonempty (paid L h) := fun a => le_sup' (paid L h) (mem_univ a)
  have := small (x := d) (c := univ.sup' univ_nonempty (paid L h) - g h + (B + B)) fun n => by
    obtain ⟨a, ha⟩ := (rise split n h).2
    have h1 : d ≤ g h - mean L h a g := inf'_le _ (mem_univ a)
    have h2 := abs_le.1 (hB (n + 1) h)
    have h3 := abs_le.1 (hi n a)
    have h4 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)
    beta_reduce at ha; linarith [hp a, h2.1, h3.2]
  linarith

/-! ### Errors -/

/-- **Only what can be foreseen, and differs between acts, costs.** The claims are the Bayes-optimal ones and an error `e`; acts are best by them. The life loses at most, summed along its own way, by how much more the error is in the mean after its own act than after the best one. -/
theorem foreseen {e : ℕ → List (A × O) → ℝ} (hσ : ∀ n, L.pay σ n = L.best n) (greedy : ∀ n h a, L.next h a (fun h => L.best n h + e n h) ≤ L.next h (π n h) (fun h => L.best n h + e n h)) (n : ℕ) :
    ∀ h, L.best n h - L.pay π n h ≤ L.along π (fun n h => mean L h (π n h) (e n) - mean L h (σ n h) (e n)) n h := by
  induction n with
  | zero => intro h; exact (sub_self (0:ℝ)).le
  | succ n ih =>
    intro h
    have h1 := greedy n h (σ n h)
    have s : ∀ a, L.next h a (fun h => L.best n h + e n h) = L.next h a (L.best n) + mean L h a (e n) := fun a => next_add h a _ _
    rw [s, s] at h1
    have h2 : L.best (n + 1) h = L.next h (σ n h) (L.best n) := by rw [← hσ, Life.pay, hσ]
    have h3 : mean L h (π n h) (fun h => L.best n h - L.pay π n h) ≤ mean L h (π n h) (L.along π (fun n h => mean L h (π n h) (e n) - mean L h (σ n h) (e n)) n) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _) (L.pos _ _ _)
    have h4 : mean L h (π n h) (fun h => L.best n h - L.pay π n h) = L.next h (π n h) (L.best n) - L.next h (π n h) (L.pay π n) := by
      rw [Life.next, Life.next, mean, ← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring
    have h5 : L.pay π (n + 1) h = L.next h (π n h) (L.pay π n) := rfl
    have h6 : L.along π (fun n h => mean L h (π n h) (e n) - mean L h (σ n h) (e n)) (n + 1) h = (mean L h (π n h) (e n) - mean L h (σ n h) (e n)) + mean L h (π n h) (L.along π (fun n h => mean L h (π n h) (e n) - mean L h (σ n h) (e n)) n) := rfl
    rw [h5, h6]; linarith

/-- **Errors of the rate that no act is foreseen to change cost nothing**, however large: a constant, and jitter that has nothing to do with the act. What is left is the spread `d` between acts of the foreseen error of the rest, and `k`, that of the rate, times the acts left. -/
theorem rate_error {ε δ : List (A × O) → ℝ} {k d : ℝ} (hσ : ∀ n, L.pay σ n = L.best n) (greedy : ∀ n h a, L.next h a (fun h => L.best n h + (n * ε h + δ h)) ≤ L.next h (π n h) (fun h => L.best n h + (n * ε h + δ h)))
    (hk : ∀ h a a', mean L h a ε - mean L h a' ε ≤ k) (hd : ∀ h a a', mean L h a δ - mean L h a' δ ≤ d) (n : ℕ) (h : List (A × O)) : L.best n h - L.pay π n h ≤ k * (n * (n - 1) / 2) + n * d := by
  refine (foreseen (e := fun n h => n * ε h + δ h) hσ greedy n h).trans ?_
  have : ∀ n h, L.along π (fun n h => mean L h (π n h) (fun h => n * ε h + δ h) - mean L h (σ n h) (fun h => n * ε h + δ h)) n h ≤ k * (n * (n - 1) / 2) + n * d := fun n => by
    induction n with
    | zero => intro h; simp [Life.along]
    | succ n ih =>
      intro h
      have h1 : mean L h (π n h) _ ≤ k * (n * (n - 1) / 2) + n * d := mean_le ih h (π n h)
      have h2 := mul_le_mul_of_nonneg_left (hk h (π n h) (σ n h)) (Nat.cast_nonneg (α := ℝ) n)
      have h3 := hd h (π n h) (σ n h)
      have h4 : L.along π (fun n h => mean L h (π n h) (fun h => n * ε h + δ h) - mean L h (σ n h) (fun h => n * ε h + δ h)) (n + 1) h = (mean L h (π n h) (fun h => n * ε h + δ h) - mean L h (σ n h) (fun h => n * ε h + δ h)) + mean L h (π n h) (L.along π (fun n h => mean L h (π n h) (fun h => n * ε h + δ h) - mean L h (σ n h) (fun h => n * ε h + δ h)) n) := rfl
      rw [h4, mean_lin, mean_lin]
      push_cast; linarith
  exact this n h

/-! ### Living and learning -/

/-- **What finding out is worth, act by act.** Take any plans (`plan i`; they may react to all they see) and let `p n h` be the best of them to hold to from `h` for `n` acts. Then any life earns what the best held plan earns at its start, and, summed on its way: what the new memory lets one gain over the plan held so far, *both read at the new memory*, less the pay given up by leaving that plan for one act. The first is at least 0 whatever came, not only in the mean; the second is 0 if the act was the plan's. -/
theorem account {ι : Type*} (plan : ι → ℕ → List (A × O) → A) (p : ℕ → List (A × O) → ι) (hp : ∀ i n h, L.pay (plan i) n h ≤ L.pay (plan (p n h)) n h) (π : ℕ → List (A × O) → A) :
    let held := fun n h => L.pay (plan (p n h)) n h
    let learnt := fun n h h' => held n h' - L.pay (plan (p (n + 1) h)) n h'
    let left := fun n h a => held (n + 1) h - L.next h a (L.pay (plan (p (n + 1) h)) n)
    (∀ n h, L.pay π n h = held n h + L.along π (fun n h => mean L h (π n h) (learnt n h) - left n h (π n h)) n h) ∧ (∀ n h h', 0 ≤ learnt n h h') ∧ ∀ n h, left n h (plan (p (n + 1) h) n h) = 0 := by
  intro held learnt left
  refine ⟨fun n h => ?_, fun n h h' => sub_nonneg.2 (hp _ n h'), fun n h => sub_self _⟩
  rw [root (L := L) (F := held) (fun _ => rfl) π n h]
  congr 1
  have : (fun n h => L.write held n h (π n h)) = fun n h => mean L h (π n h) (learnt n h) - left n h (π n h) := by
    funext n h
    have e : L.next h (π n h) (held n) = L.next h (π n h) (L.pay (plan (p (n + 1) h)) n) + mean L h (π n h) (learnt n h) := by
      rw [Life.next, Life.next, mean, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
    rw [Life.write, e]; ring
  rw [this]
end Split

/-! ### Two lives to test the split on -/

section Tryout

/-- What the first try showed, if there was one. -/
def saw : List (Bool × Bool) → Option Bool
  | [] => none
  | (true, o) :: _ => some o
  | (false, _) :: h => saw h

/-- One act (`false`) pays 1/2. The other pays 1 at every try or 0 at every try, even odds. -/
noncomputable def tryout : Life Bool Bool where
  q h a o := if a then (match saw h with | none => 1 / 2 | some g => if o = g then 1 else 0) else if o then 1 else 0
  r _ a o := if a then (if o then 1 else 0) else 1 / 2
  pos h a o := by cases a <;> cases o <;> rcases saw h with _ | _ | _ <;> norm_num
  one h a := by cases a <;> rcases saw h with _ | _ | _ <;> norm_num

noncomputable def rate (h : List (Bool × Bool)) : ℝ := match saw h with | none => 3 / 4 | some true => 1 | some false => 1 / 2
noncomputable def rest (h : List (Bool × Bool)) : ℝ := match saw h with | none => -1 / 4 | some _ => 0

lemma sup_bool (f : Bool → ℝ) : univ.sup' univ_nonempty f = max (f true) (f false) := by
  refine le_antisymm (sup'_le _ _ fun a _ => ?_) (max_le (le_sup' f (mem_univ _)) (le_sup' f (mem_univ _)))
  cases a; exacts [le_max_right _ _, le_max_left _ _]

/-- **A bounded rest while there is still something to learn, and then learning stands in the rest.** The claim is `n rate + rest` for every `n ≥ 1`. No act is foreseen to move the rate. To try is better by 1/4, and that is by what the rest rises; the mean pay is the same. -/
theorem in_the_rest : (∀ n h, tryout.best (n + 1) h = (n + 1) * rate h + rest h) ∧ (∀ h a, mean tryout h a rate = rate h) ∧
    ∀ h, saw h = none → paid tryout h true = paid tryout h false ∧ mean tryout h true rest = rest h + 1 / 4 ∧ mean tryout h false rest = rest h := by
  refine ⟨fun n => ?_, fun h a => ?_, fun h hs => ?_⟩
  · induction n with
    | zero =>
      intro h
      rw [Life.best, sup_bool]
      rcases hs : saw h with _ | _ | _ <;> simp [Life.next, tryout, Life.best, rate, rest, hs, saw] <;> norm_num
    | succ n ih =>
      intro h
      rw [Life.best, sup_bool]
      rcases hs : saw h with _ | _ | _ <;> simp only [Life.next, Fintype.sum_bool, ih] <;> simp [tryout, rate, rest, hs, saw]
      · rw [max_eq_left (by linarith)]; ring
      · ring
      · rw [max_eq_left (by linarith)]; ring
  · cases a <;> rcases hs : saw h with _ | _ | _ <;> simp [mean, tryout, rate, hs, saw] <;> norm_num
  · refine ⟨?_, ?_, ?_⟩ <;> simp [paid, mean, tryout, rest, hs, saw] <;> norm_num

/-- **Read at the same place, the learning piece of the full claim isn't what finding out is worth.** At the first try the claim read with the new memory is 1/4 above the one read with the old, however long the life. To find out is worth `(n + 1) / 4` over the sure act for ever. The full claim knows that one could have tried later. -/
theorem little (n : ℕ) (h : List (Bool × Bool)) (hs : saw h = none) : mean tryout h true (tryout.best (n + 1)) - tryout.best (n + 1) h = 1 / 4 ∧ tryout.best (n + 2) h - (n + 2) * (1 / 2) = (n + 1) / 4 := by
  obtain ⟨h1, -, -⟩ := in_the_rest
  have h2 := h1 (n + 1) h
  rw [show n + 2 = n + 1 + 1 from rfl, h2, h1, funext (h1 n)]
  constructor
  · simp [mean, tryout, rate, rest, hs, saw]; ring
  · simp [rate, rest, hs]; ring

/-- **And it can be below 0 in the mean.** Two worlds, even odds. The act leads to the place named like the world, and one act is left, which pays 1 if place and world differ. `worth o k` is the claim at place `o` if the world is `true` with chance `k`, `post o` the chance by Bayes after the place was seen. The place itself was the news, so the old belief at the new place is one that nobody could hold. -/
theorem place_tells : let worth : Bool → ℝ → ℝ := fun o k => if o then 1 - k else k
    let lik : Bool → Bool → ℝ := fun world o => if o = world then 1 else 0
    let odds : Bool → ℝ := fun o => 1 / 2 * lik true o + 1 / 2 * lik false o
    let post : Bool → ℝ := fun o => 1 / 2 * lik true o / odds o
    ∑ o, odds o * (worth o (post o) - worth o (1 / 2)) = -1 / 2 := by
  norm_num [Fintype.sum_bool]

/-- The same, but the sure act pays 3/5. -/
noncomputable def tilted : Life Bool Bool where
  q := tryout.q
  r _ a o := if a then (if o then 1 else 0) else 3 / 5
  pos := tryout.pos
  one := tryout.one

/-- The pay that a right belief foretells for a try. -/
noncomputable def told (h : List (Bool × Bool)) : ℝ := match saw h with | none => 1 / 2 | some true => 1 | some false => 0

noncomputable def rate' (h : List (Bool × Bool)) : ℝ := match saw h with | none => 4 / 5 | some true => 1 | some false => 3 / 5
noncomputable def rest' (h : List (Bool × Bool)) : ℝ := match saw h with | none => -3 / 10 | some _ => 0

open Classical in
/-- **What the one state lacks if its claims don't ask what is known.** The belief is right, and so is every claim made from it (`told`); acts are best by these claims. Such a life never tries, and lacks `(n + 2) / 5 - 3 / 10` of what `n + 2` acts can earn. Nothing is cut wrongly: its learning piece is truly 0 in the mean. In the same life the Bayes-optimal claim is a straight line in the acts left with weights that depend on what was seen, so a claim whose *key* shows that is right as it stands, with no piece kept apart. -/
theorem key_must_know : (∀ n, tilted.best (n + 2) [] - tilted.pay (fun _ h => decide (3 / 5 ≤ told h)) (n + 2) [] = (n + 2) / 5 - 3 / 10) ∧ (∀ h a, mean tilted h a told = told h) ∧
    ∀ n h, tilted.best (n + 2) h = (n + 2) * rate' h + rest' h := by
  have b1 : ∀ h, tilted.best 1 h = match saw h with | none => 3 / 5 | some true => 1 | some false => 3 / 5 := fun h => by
    rw [Life.best, sup_bool]
    rcases hs : saw h with _ | _ | _ <;> simp [Life.next, tilted, tryout, Life.best, hs] <;> norm_num
  have b2 : ∀ n h, tilted.best (n + 2) h = (n + 2) * rate' h + rest' h := fun n => by
    induction n with
    | zero =>
      intro h
      rw [Life.best, sup_bool]
      rcases hs : saw h with _ | _ | _ <;> simp only [Life.next, Fintype.sum_bool, b1] <;> simp [tilted, tryout, rate', rest', hs, saw] <;> norm_num
    | succ n ih =>
      intro h
      rw [Life.best, sup_bool]
      rcases hs : saw h with _ | _ | _ <;> simp only [Life.next, Fintype.sum_bool, ih] <;> simp [tilted, tryout, rate', rest', hs, saw]
      · rw [max_eq_left (by linarith)]; ring
      · rw [max_eq_right (by linarith)]; ring
      · rw [max_eq_left (by linarith)]; ring
  have held : ∀ n h, saw h = none → tilted.pay (fun _ h => decide (3 / 5 ≤ told h)) n h = n * (3 / 5) := fun n => by
    induction n with
    | zero => intro h _; simp [Life.pay]
    | succ n ih =>
      intro h hs
      have e : decide ((3:ℝ) / 5 ≤ told h) = false := by simp [told, hs]; norm_num
      rw [Life.pay, e, Life.next, Fintype.sum_bool, ih _ (show saw ((false, true) :: h) = none from hs)]
      simp [tilted, tryout]; ring
  refine ⟨fun n => ?_, fun h a => ?_, b2⟩
  · rw [b2, held _ _ rfl]; simp [rate', rest', saw]; ring
  · cases a <;> rcases hs : saw h with _ | _ | _ <;> simp [mean, tilted, tryout, told, hs, saw]

/-- How many tries there were, if none found it. -/
def failed : List (Unit × Bool) → Option ℕ
  | [] => some 0
  | (_, true) :: _ => none
  | (_, false) :: h => (failed h).map (· + 1)

/-- Something is looked for that pays 1 an act once found. After `k` tries in vain the next finds it with chance `1 / (k + 2)`: it is found for sure in the end, but there is no telling how late. -/
noncomputable def search : Life Unit Bool where
  q h _ o := match failed h with | none => if o then 1 else 0 | some k => if o then 1 / (k + 2) else 1 - 1 / (k + 2)
  r _ _ o := if o then 1 else 0
  pos h _ o := by
    rcases failed h with _ | k <;> cases o <;> simp
    · exact inv_le_one_of_one_le₀ (by linarith [Nat.cast_nonneg (α := ℝ) k])
    · positivity
  one h _ := by rcases failed h with _ | k <;> simp

lemma search_best : ∀ n h, search.best n h = match failed h with | none => (n:ℝ) | some k => n - ∑ j ∈ range n, ((k:ℝ) + 1) / (k + j + 2)
  | 0, h => by rcases hs : failed h with _ | k <;> simp [Life.best]
  | n + 1, h => by
    have e0 : search.best (n + 1) h = search.next h () (search.best n) := le_antisymm (sup'_le _ _ fun _ _ => le_rfl) (best_ge n h ())
    rw [e0, Life.next, Fintype.sum_bool, search_best n, search_best n]
    rcases hs : failed h with _ | k
    · simp [search, failed, hs]; ring
    · simp only [search, failed, hs, Option.map_some, if_true, Bool.false_eq_true, if_false]
      have k0 : (k:ℝ) + 2 ≠ 0 := by positivity
      have e : ∑ j ∈ range n, ((k:ℝ) + 1) / (k + (j + 1 : ℕ) + 2) = (k + 1) / (k + 2) * ∑ j ∈ range n, (((k + 1 : ℕ):ℝ) + 1) / ((k + 1 : ℕ) + j + 2) := by
        rw [mul_sum]; refine sum_congr rfl fun j _ => ?_
        have : (k:ℝ) + j + 3 ≠ 0 := by positivity
        push_cast; field_simp; ring
      rw [sum_range_succ', e]
      set X := ∑ j ∈ range n, (((k + 1 : ℕ):ℝ) + 1) / ((k + 1 : ℕ) + j + 2)
      push_cast; field_simp; ring

/-- **The rest need not be bounded**, even with pay 0 or 1. The pay per act that can be kept up in the end is 1 for sure; what the claim lacks of `n` is the tries still to be paid, and that grows like `log n`. -/
theorem no_bound (n : ℕ) : search.best n [] = n - ∑ j ∈ range n, 1 / ((j:ℝ) + 2) ∧ Real.log ((n + 2) / 2) ≤ ∑ j ∈ range n, 1 / ((j:ℝ) + 2) := by
  refine ⟨?_, ?_⟩
  · rw [search_best]; simp [failed, add_comm]
  · induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have h1 : (0:ℝ) < n + 2 := by positivity
      have h2 := Real.log_le_sub_one_of_pos (show (0:ℝ) < (n + 3) / (n + 2) by positivity)
      have h3 : ((n + 1 : ℕ) + 2 : ℝ) / 2 = (n + 2) / 2 * ((n + 3) / (n + 2)) := by push_cast; field_simp; ring
      have h4 : ((n:ℝ) + 3) / (n + 2) - 1 = 1 / (n + 2) := by field_simp; ring
      rw [h3, Real.log_mul (by positivity) (by positivity)]; linarith
end Tryout

/-! ### The price of a rate from one path -/

section Path

/-- How likely the pays `b` are if each act pays 1 with chance `p`, else 0. -/
noncomputable def odds (p : ℝ) {t : ℕ} (b : Fin t → Bool) : ℝ := ∏ i, if b i then p else 1 - p

lemma odds_sum (p : ℝ) (t : ℕ) : ∑ b : Fin t → Bool, odds p b = 1 := by
  have := (prod_univ_sum (fun _ : Fin t => (univ : Finset Bool)) fun _ b => if b then p else 1 - p).symm
  rw [Fintype.piFinset_univ] at this
  unfold odds; rw [this]; simp

/-- **No reading of one path does better than this.** `t` acts are lived; their pay is 1 with chance `(1 + e) / 2` or, in the other world, `(1 - e) / 2`. Whatever is made of these pays, in one of the two worlds the rate read is wrong by at least `e / 2` with chance 1/8 or more, as long as `2 t e² ≤ 1`. So `n` times it is wrong by `n / √(8 t)`. -/
theorem one_path {t : ℕ} {e : ℝ} (he : 0 ≤ e) (few : 2 * t * e ^ 2 ≤ 1) (he1 : e ≤ 1) (read : (Fin t → Bool) → ℝ) :
    1 / 8 ≤ max (∑ b with e / 2 ≤ |read b - (1 + e) / 2|, odds ((1 + e) / 2) b) (∑ b with e / 2 ≤ |read b - (1 - e) / 2|, odds ((1 - e) / 2) b) := by
  set P : (Fin t → Bool) → ℝ := odds ((1 + e) / 2)
  set Q : (Fin t → Bool) → ℝ := odds ((1 - e) / 2)
  have P0 : ∀ b, 0 ≤ P b := fun b => prod_nonneg fun i _ => by split_ifs <;> linarith
  have Q0 : ∀ b, 0 ≤ Q b := fun b => prod_nonneg fun i _ => by split_ifs <;> linarith
  have same : ∑ b, √(P b) * √(Q b) = √(1 - e ^ 2) ^ t := by
    have h1 : ∀ b, √(P b) * √(Q b) = ∏ _i : Fin t, √((1 - e ^ 2) / 4) := fun b => by
      rw [← Real.sqrt_mul (P0 b), ← Real.sqrt_prod _ fun _ _ => by nlinarith]
      congr 1; simp only [P, Q, odds]; rw [← prod_mul_distrib]
      exact prod_congr rfl fun i _ => by split_ifs <;> ring
    simp only [h1, prod_const, sum_const, card_univ, Fintype.card_fin, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul]
    push_cast
    rw [← mul_pow, show (1 - e ^ 2) / 4 = (1 - e ^ 2) / 2 ^ 2 by norm_num, Real.sqrt_div' _ (by norm_num), Real.sqrt_sq (by norm_num)]
    congr 1; ring
  have big : 1 / 2 ≤ (∑ b, √(P b) * √(Q b)) ^ 2 := by
    rw [same, ← pow_mul, mul_comm, pow_mul, Real.sq_sqrt (by nlinarith)]
    have := one_add_mul_le_pow (a := -e ^ 2) (by nlinarith) t
    rw [← sub_eq_add_neg] at this
    linarith
  have cs : (∑ b, √(P b) * √(Q b)) ^ 2 ≤ (∑ b, min (P b) (Q b)) * ∑ b, max (P b) (Q b) := by
    have h1 : ∀ b, √(P b) * √(Q b) = √(min (P b) (Q b)) * √(max (P b) (Q b)) := fun b => by
      rcases le_total (P b) (Q b) with h | h
      · rw [min_eq_left h, max_eq_right h]
      · rw [min_eq_right h, max_eq_left h, mul_comm]
    have m0 : ∀ b, 0 ≤ min (P b) (Q b) := fun b => le_min (P0 b) (Q0 b)
    have := sum_mul_sq_le_sq_mul_sq univ (fun b => √(min (P b) (Q b))) fun b => √(max (P b) (Q b))
    simpa only [h1, Real.sq_sqrt (m0 _), Real.sq_sqrt ((P0 _).trans (le_max_left _ _))] using this
  have hm : 1 / 4 ≤ ∑ b, min (P b) (Q b) := by
    have h1 : ∑ b, max (P b) (Q b) ≤ 2 := by
      calc _ ≤ ∑ b, (P b + Q b) := sum_le_sum fun b _ => max_le (by linarith [Q0 b]) (by linarith [P0 b])
        _ = 2 := by rw [sum_add_distrib, odds_sum, odds_sum]; norm_num
    have h0 : 0 ≤ ∑ b, min (P b) (Q b) := sum_nonneg fun b _ => le_min (P0 b) (Q0 b)
    nlinarith
  have cover : ∑ b, min (P b) (Q b) ≤ ∑ b with e / 2 ≤ |read b - (1 + e) / 2|, P b + ∑ b with e / 2 ≤ |read b - (1 - e) / 2|, Q b := by
    rw [sum_filter, sum_filter, ← sum_add_distrib]
    refine sum_le_sum fun b _ => ?_
    by_cases h : e / 2 ≤ |read b - (1 + e) / 2|
    · rw [ite_eq_left h]; split_ifs <;> linarith [min_le_left (P b) (Q b), Q0 b]
    · have h2 : e / 2 ≤ |read b - (1 - e) / 2| := by
        have := (abs_lt.1 (not_le.1 h)).1
        exact le_trans (by linarith) (le_abs_self _)
      rw [ite_eq_right h, ite_eq_left h2, zero_add]; exact min_le_right _ _
  rcases le_total (∑ b with e / 2 ≤ |read b - (1 + e) / 2|, P b) (∑ b with e / 2 ≤ |read b - (1 - e) / 2|, Q b) with h | h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left h]; linarith
end Path

/-! ### What one state with one write along the doubt does by itself -/

section State
open WriteRule LifeList Matrix
variable {k E : Type*} [Fintype k] [DecidableEq k] [NormedAddCommGroup E] [InnerProductSpace ℝ E] {v : ℝ} {P0 : Matrix k k ℝ} {φ g : ℕ → k → ℝ} {z : ℕ → E} {D : k → E}

local notation "⟪" x ", " y "⟫" => inner ℝ x y

lemma ask_sub (x : k → ℝ) (D D' : k → E) : ask x (fun i => D i - D' i) = ask x D - ask x D' := by
  rw [ask, ask, ask, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => smul_sub _ _ _

lemma step_sub (x : k → ℝ) (P : Matrix k k ℝ) : Belief.stepP v x P = P - vecMulVec (Belief.gain v P x) (x ᵥ* P) := by
  have h : vecMulVec (Belief.gain v P x) (0 : k → ℝ) = 0 := by ext; simp [vecMulVec_apply]
  rw [Belief.stepP, Belief.kda, h, add_zero, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]

/-- **Parts are one state.** Let a learner keep parts, with weights over `j`, and claim at key `x` what they give together, `(A x) · M`: `A` says what each part sees of the key. Written along their doubt by the one error, they claim at every key and time what one state over the whole keys claims, if its first claims and first doubt are what the parts give together. So acts are the same too. The only thing the parts held is a doubt to start from. -/
theorem parts_are_one {j : Type*} [Fintype j] [DecidableEq j] (A : Matrix j k ℝ) (Q0 : Matrix j j ℝ) (S0 : j → ℝ) (y : ℕ → ℝ) (t : ℕ) :
    cov v (Aᵀ * Q0 * A) φ t = Aᵀ * cov v Q0 (fun t => A *ᵥ φ t) t * A ∧ ∀ x, x ⬝ᵥ center v (Aᵀ * Q0 * A) (Aᵀ *ᵥ S0) φ y t = (A *ᵥ x) ⬝ᵥ center v Q0 S0 (fun t => A *ᵥ φ t) y t := by
  have dot : ∀ (x : k → ℝ) (m : j → ℝ), x ⬝ᵥ Aᵀ *ᵥ m = (A *ᵥ x) ⬝ᵥ m := fun x m => by rw [dotProduct_mulVec, vecMul_transpose]
  have key : ∀ t, cov v (Aᵀ * Q0 * A) φ t = Aᵀ * cov v Q0 (fun t => A *ᵥ φ t) t * A ∧ center v (Aᵀ * Q0 * A) (Aᵀ *ᵥ S0) φ y t = Aᵀ *ᵥ center v Q0 S0 (fun t => A *ᵥ φ t) y t := fun t => by
    induction t with
    | zero => exact ⟨rfl, rfl⟩
    | succ t ih =>
      obtain ⟨h1, h2⟩ := ih
      set Q := cov v Q0 (fun t => A *ᵥ φ t) t
      have s : Belief.spread v (Aᵀ * Q * A) (φ t) = Belief.spread v Q (A *ᵥ φ t) := by
        rw [Belief.spread, Belief.spread, ← mulVec_mulVec, ← mulVec_mulVec, dot]
      have g1 : Belief.gain v (Aᵀ * Q * A) (φ t) = Aᵀ *ᵥ Belief.gain v Q (A *ᵥ φ t) := by
        rw [Belief.gain, Belief.gain, s, mulVec_smul, ← mulVec_mulVec, ← mulVec_mulVec]
      constructor
      · rw [cov, cov, h1, step_sub, step_sub, g1, Matrix.mul_sub, Matrix.sub_mul, mul_vecMulVec, vecMulVec_mul, ← vecMul_vecMul, ← vecMul_vecMul, vecMul_transpose]
      · rw [center, center, h1, h2, g1, dot, mulVec_add, mulVec_smul]
  exact ⟨(key t).1, fun x => by rw [(key t).2, dot]⟩

/-- **No cut helps a state that writes along the doubt.** `x` asks for any piece of what the state holds: rate, rest, the claim of one length, the change at one place. What the state is wrong by there after `n` writes is, in the mean square, no more than what any other straight-line reading of the same record is wrong by, made for that piece alone or not (`c`: any weights on all that was seen). -/
theorem every_piece (hv : 0 < v) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 φ t) (φ t)) (x : k → ℝ) (n : ℕ) (c : ℕ → ℝ) :
    ‖ask x (wrong φ g z D n)‖ ≤ ‖ask x D - ∑ s ∈ range n, c s • (ask (φ s) D + z s)‖ := by
  set y := ask x (wrong φ g z D n) with hy
  have h1 : ∀ s < n, ⟪y, miss φ g z D s⟫ = 0 := fun s hs => by rw [real_inner_comm]; exact all_unforeseen hv hP hD hz hg x s n hs
  have h2 : ∀ t ≤ n, ∀ i, ⟪y, D i - wrong φ g z D t i⟫ = 0 := fun t => by
    induction t with
    | zero => intro _ i; rw [wrong, sub_self, inner_zero_right]
    | succ t ih =>
      intro ht i
      have e : D i - wrong φ g z D (t + 1) i = (D i - wrong φ g z D t i) + g t i • miss φ g z D t := by rw [wrong, miss, sub_sub_eq_add_sub, add_sub_right_comm]
      rw [e, inner_add_right, ih (Nat.le_of_succ_le ht), real_inner_smul_right, h1 t ht, mul_zero, add_zero]
  have h3 : ∀ t ≤ n, ∀ x, ⟪y, ask x D - ask x (wrong φ g z D t)⟫ = 0 := fun t ht x => by
    rw [← ask_sub, ask_inner]; exact sum_eq_zero fun i _ => by rw [h2 t ht, mul_zero]
  have h4 : ∀ s < n, ⟪y, ask (φ s) D + z s⟫ = 0 := fun s hs => by
    have e : ask (φ s) D + z s = (ask (φ s) D - ask (φ s) (wrong φ g z D s)) + miss φ g z D s := by rw [miss]; abel
    rw [e, inner_add_right, h3 s hs.le, h1 s hs, add_zero]
  have h5 : ⟪y, ask x D - ∑ s ∈ range n, c s • (ask (φ s) D + z s) - y⟫ = 0 := by
    rw [sub_right_comm, inner_sub_right, h3 n le_rfl, inner_sum, zero_sub, neg_eq_zero]
    exact sum_eq_zero fun s hs => by rw [real_inner_smul_right, h4 s (mem_range.1 hs), mul_zero]
  have h6 := norm_add_sq_real y (ask x D - ∑ s ∈ range n, c s • (ask (φ s) D + z s) - y)
  rw [h5, add_sub_cancel] at h6
  exact le_of_sq_le_sq (by nlinarith [sq_nonneg ‖ask x D - ∑ s ∈ range n, c s • (ask (φ s) D + z s) - y‖]) (norm_nonneg _)

/-- **A factor in the key does no harm.** Whatever the size of the key and of the noise in the error, a write along the doubt leaves no piece worse known in the mean square. -/
theorem no_harm (hv : 0 < v) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 φ t) (φ t)) (x : k → ℝ) (t : ℕ) : ‖ask x (wrong φ g z D (t + 1))‖ ≤ ‖ask x (wrong φ g z D t)‖ := by
  have h1 := all_unforeseen hv hP hD hz hg x t (t + 1) t.lt_succ_self
  have e : ask x (wrong φ g z D t) = ask x (wrong φ g z D (t + 1)) + (x ⬝ᵥ g t) • miss φ g z D t := by
    rw [ask, ask, dotProduct, sum_smul, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [wrong, miss, smul_sub, smul_smul]; abel
  have h2 := norm_add_sq_real (ask x (wrong φ g z D (t + 1))) ((x ⬝ᵥ g t) • miss φ g z D t)
  rw [← e, real_inner_smul_right, real_inner_comm, h1] at h2
  exact le_of_sq_le_sq (by nlinarith [sq_nonneg ‖(x ⬝ᵥ g t) • miss φ g z D t‖]) (norm_nonneg _)

/-- **What doesn't come by itself.** The same rule that makes a belief right makes the learning piece of every claim that is a fixed key into the state 0 in the mean (`one` is the number 1 as a chance number: start and noise are right in the mean), whatever the acts, which choose the keys `φ`; and nothing seen before foretells it. So for such claims all acts look alike in what they teach. -/
theorem no_worth (hv : 0 < v) (hP : P0.PosDef) (hD : Doubt P0 D) (hz : Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 φ t) (φ t)) {one : E} (h1 : ∀ i, ⟪one, D i⟫ = 0) (h2 : ∀ t, ⟪one, z t⟫ = 0) (x : k → ℝ) (t : ℕ) :
    ⟪one, ask x (wrong φ g z D t) - ask x (wrong φ g z D (t + 1))⟫ = 0 ∧ ∀ s < t, ⟪miss φ g z D s, ask x (wrong φ g z D t) - ask x (wrong φ g z D (t + 1))⟫ = 0 := by
  have h3 : ∀ t i, ⟪one, wrong φ g z D t i⟫ = 0 := fun t => by
    induction t with
    | zero => exact h1
    | succ t ih => intro i; rw [wrong, inner_sub_right, ih, real_inner_smul_right, inner_add_right, h2, ask_inner, sum_eq_zero fun j _ => by rw [ih, mul_zero]]; ring
  refine ⟨?_, fun s hs => ?_⟩
  · rw [inner_sub_right, ask_inner, ask_inner, sum_eq_zero fun i _ => by rw [h3, mul_zero], sum_eq_zero fun i _ => by rw [h3, mul_zero], sub_zero]
  · rw [inner_sub_right, all_unforeseen hv hP hD hz hg x s t hs, all_unforeseen hv hP hD hz hg x s (t + 1) (hs.trans t.lt_succ_self), sub_zero]
end State
end Pace
end Bamdp

#print axioms Bamdp.Pace.rise
#print axioms Bamdp.Pace.no_rise
#print axioms Bamdp.Pace.foreseen
#print axioms Bamdp.Pace.rate_error
#print axioms Bamdp.Pace.account
#print axioms Bamdp.Pace.in_the_rest
#print axioms Bamdp.Pace.little
#print axioms Bamdp.Pace.place_tells
#print axioms Bamdp.Pace.key_must_know
#print axioms Bamdp.Pace.no_bound
#print axioms Bamdp.Pace.one_path
#print axioms Bamdp.Pace.parts_are_one
#print axioms Bamdp.Pace.every_piece
#print axioms Bamdp.Pace.no_harm
#print axioms Bamdp.Pace.no_worth
