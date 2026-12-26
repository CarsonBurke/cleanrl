import BamdpHeldPlan

/-!
# A doubt as cheap as the memory: what a few columns can tell

A matrix of `d²` numbers says what the write has left of a key. Here `r` columns do, each of the memory's own size `d`, begun at random and written by the memory's own plain write, told nought or noise where the memory is told the pay. They are a sketch and nothing else: no act is chosen by any one of them. What they read at a key `x` is the mean of their squares there, `|E x|²`.

**1. What they read.**
* `Write.sketch`, `mean_read`: told nought, each reads `T x · e₀` exactly, `T x` what is left of the key; in the mean over their beginnings `|E x|² = |T x|²`, exactly.
* `second_step`, `row_more`: told noise of the pay's own variance they read `x · C x`, `C` the mean square of what the memory has wrong, whatever the law. **The scale has to be right**: a Gaussian prior with `E |w|² = S²` wants beginnings of variance `S² / d` a number. To bound every `w` with `|w| ≤ S` it is `S²`, `d` times as much.
* All that is for keys given beforehand.
* **What is left of a key isn't whether it is untested** (`review/untilwrong/UntilWrongOwn`). Told nought a column can read nought where the memory is wrong by all of the chance `V` (`nought_unknown`); told noise it never reads nought at the key just written (`never_nought`); and a key fully written reads more than nought again once another is (`comes_back`).

**2. Do they show what is left of the key of the act asked about, for all acts at once?** Yes for a list made beforehand.
* `which`, `listed`: for `K` keys, but with chance `δ`, `r = 24 log (K / δ)` columns read nought just where nothing is left and elsewhere at least half of what is. `d` isn't in it. For `K = 10⁴`, `δ = 0.01`: 332 columns, about 140 for Gaussian ones (by hand). **That is for one moment.** What is left of a key changes with each write, so for a whole life of keys not at right angles each act at each time is one of the list: 553 for `10⁴` acts and `N = 10⁴`. Cheaper than the matrix only where `d` is in the hundreds.
* `blind`, `all_keys`: with fewer than `d` columns the bare reading is nought at some key at which all is left, and `d` that begin as the unit matrix are `T` itself. This is about bare readings only. **A few kept directions give a doubt that holds at every key** with as many rows as one likes, too wide outside their span (`UntilWrongOwn.low_rank`).
* **The list must not hang on the columns.** An agent that acts by them makes its keys by them, and then `which` says nothing. Proved for such an agent only with keys at right angles, where one draw holds for life (`held_draws`, `keen_columns`); but there a count for each key does as well.

**3. Is the memory with this `C` an honest belief?** `Told` follows the plain write's mean `m` and the filter's `s` on the same pays, second moments only, any law.
* `Told.apart`: `C = P + E (s - m)(s - m)ᵀ`, at every key, `P` what the filter has left. So `C` is right about the error in the mean over records, and wider than the filter's by how far `m` is from `s`. For the record at hand it is too wide in the mean only, and too narrow for some records (`UntilWrongOwn.too_narrow`). It holds for any linear write.
* `Told.honest`, `honest_step`: that `w` is `m` in the mean wherever the memory says `m` asks for `R = C`. A write keeps this only if it is the filter's own: the Joseph form and the short one agree at the Kalman gain only, which is known. `honest_two`: from an even prior the plain write loses it at the second key at the latest, unless the keys are at right angles or one line. `Told.slant`: how far off, `R - C`. This is about what the memory says, not what it has lost: from keys that don't hang on one another every pay can be read back out of it (`UntilWrongOwn.nothing_lost`).
* `own_step`: **with the step `β |f|² = q / (V + q)`, `q = f · C f`, which the columns read, it is kept at the key just written.** It is also the step that leaves least at that key (`UntilWrongOwn.own_least`). Elsewhere it isn't kept, and with columns `q` is only their reading.

**4. Something the value reads.** `hoped_near`, `one_look`: one act, chosen by `m` and the columns where the best is by `s` and `P`. For what hangs on the pay with slope `l` the loss is at most `l` times the sum over the acts of `√gap + (√(2 / r) c + gap) / √(c + V)`, `c = x · C x`, `gap = x · (C - P) x`. **More columns take away the `r` term only.** Much of the rest is the price of taking `m` at face value, and not of what the plain write has lost (`nothing_lost`). The bound is a weak one: with the sizes below it is mostly above what an agent loses that picks blindly. `√(∑ gap)` can take the place of `∑ √gap` (by hand). For a whole life put `hoped_near` into `SmoothMemory.by_statistic`; the slope then holds all acts left, and isn't bounded here.
* **Sizes** (prior reading 1, `V = 1`, keys of length 1; worked out, mlq job 47887). `gap` over `x · P x`, even keys, `d = 64`, after 100, 1000, 10⁴ pays: `β = 0.1`: 0.6, 0.6, 7; `β = 0.5`: 0.1, 4, 51; `own_step` with the exact `C`: 0.07, 0.11, 0.02. Keys with weights `1 / i`: 0.2, 0.7, 0.9. So a fixed step ends far wider than the filter, and the own step stayed within twice its variance there (`d` 10, 64, 256). This is a sum, not a theorem, and there is no such bound: keys that turn slowly take it as far off as one likes (`BamdpOwnStep.turning`).

**5. Something added to the critic.** `keen_behind`, `keen_bound`: what a rough doubt costs where acts don't move the place: twice the doubt at the own acts, and by how much it was too small at the acts that are best. Against any agent told the world:
* `cheap_life`: `glance`, the act with most of forecast and doubt; memory and columns only. Keys out of `K` at right angles: `N^(3/4)` at best `β`, and the part `K e^(-r/24)` of everything.
* `keen_any`: any keys, `d` columns: `N^(5/6)`. `keen_filter`, `between`: the filter, `√N`; for keys at right angles also without a matrix, by a step set by the columns.
* `held_draws`: acts move the place, no chance, right angles. `foretold`: `Account.Raised` foresees its own memory and has no use for a doubt.

**Neither use is shown to be the right one.** An added doubt can be as far from Bayes as one likes (`BayesFactor.not_near`) or Bayes itself (`fitted_best`). A value that reads whether the memory knows can be right on all its own life and pass an act by for good (`review/untilwrong/UntilWrongHeld.settled`). What is read must show which direction is untested (`Necessity.cheap_memories_fail`), and columns show what is left of it, which is not the same (1).

What it does not say.
* 3 and 4 have keys given beforehand. On an agent's own way the pays choose the keys, and `C` is no longer the mean square given the record.
* That `s`, `P` are the exact belief is so for a Gaussian prior and noise (`BamdpGauss`); else they are the best linear one.
* 5 has chance only where acts don't move the place.
* No case is proved where columns are the cheapest doubt.

Not new. Random projections (Johnson, Lindenstrauss 1984; signs: Achlioptas 2003) have `mean_read`, `low`, `listed`, `blind`. Random network distillation (Burda et al. 2018) is a column told a fixed random target. Randomized priors (Osband et al. 2018) are columns with noise in the targets, right for a linear Gaussian model. Flipping coins to count (Lobel et al. 2023) is signs told to a regression, and the mean square read as one over the count. `Told.apart` is the orthogonality of the best linear estimate. Of the older files, `keen_filter` is `NoChance.one_life`'s bound for an agent on its record. `honest_step` is in the Joseph form, see 3. `own_step` is the best step of normalised least mean squares with a variable step, error power over error power and noise (Slock 1993; Shin, Sayed, Song 2004), from memory. Rivals, of which I know summaries only: a few kept directions, on the agent's own way (Kuzborskij et al. 2019); columns told noise on the agent's own way, about `d log T` of them (Janz et al. 2024). Not seen put down, without a search: `honest_two` and the split of the loss in `one_look`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OwnDoubt
open Ladder LossyMemory Account HeldPlan

variable {H A O : Type*} [Fintype O]

/-- No critic: every act's price is its mean pay, with the sign turned. -/
abbrev bare : ℕ → H → ℝ := fun _ _ => 0

/-! ### An agent that isn't told how its memory will move -/

section Calm
variable {G : Type*} {L : Life H A O} {b : H → G} {r : G → A → ℝ} {t : G → A} {π σ : ℕ → H → A} {N : ℕ} {h₀ : H} {g q : ℕ → H → A → ℝ}

/-- **Acts pay, and don't move the place.** `b h` is the place of a record, `r` the mean pay there. What the record holds beside the place may move with the act: a memory does. -/
structure Calm (L : Life H A O) (b : H → G) (r : G → A → ℝ) : Prop where
  pays : ∀ h a, ∑ o, L.p h a o * L.pay h a o = r (b h) a
  moves : ∀ h h' a a' (f : G → ℝ), b h = b h' → ∑ o, L.p h a o * f (b (L.next h a o)) = ∑ o, L.p h' a' o * f (b (L.next h' a' o))

lemma Calm.price (C : Calm L b r) (n h a) : price L bare n h a = -r (b h) a := by
  simp only [Ladder.price, bare, add_zero, C.pays, zero_sub]

lemma Calm.earn_succ (C : Calm L b r) (π : ℕ → H → A) (n h) : earn L π (n + 1) h = r (b h) (π n h) + ∑ o, L.p h (π n h) o * earn L π n (L.next h (π n h) o) := by
  simp only [earn, mul_add, sum_add_distrib, C.pays]

lemma Calm.same (C : Calm L b r) (t : G → A) : ∀ n h h', b h = b h' → earn L (fun _ h => t (b h)) n h = earn L (fun _ h => t (b h)) n h'
  | 0, _, _, _ => rfl
  | n + 1, h, h', e => by
    classical
    let f : G → ℝ := fun x => if e : ∃ h, b h = x then earn L (fun _ h => t (b h)) n e.choose else 0
    have hf : ∀ x, earn L (fun _ h => t (b h)) n x = f (b x) := fun x => by
      have ex : ∃ h, b h = b x := ⟨x, rfl⟩
      simp only [f, dite_eq_left ex]; exact C.same t n _ _ ex.choose_spec.symm
    rw [C.earn_succ, C.earn_succ]
    simp only [hf]
    rw [C.moves h h' (t (b h)) (t (b h')) f e, e]

lemma Calm.next_same (C : Calm L b r) (t : G → A) (n h a a') : ∑ o, L.p h a o * earn L (fun _ h => t (b h)) n (L.next h a o) = ∑ o, L.p h a' o * earn L (fun _ h => t (b h)) n (L.next h a' o) := by
  classical
  let f : G → ℝ := fun x => if e : ∃ h, b h = x then earn L (fun _ h => t (b h)) n e.choose else 0
  have hf : ∀ x, earn L (fun _ h => t (b h)) n x = f (b x) := fun x => by
    have ex : ∃ h, b h = b x := ⟨x, rfl⟩
    simp only [f, dite_eq_left ex]; exact C.same t n _ _ ex.choose_spec.symm
  simp only [hf]; exact C.moves h h a a' f rfl

/-- `t`, the act that pays best at each place, is best; and what any agent is behind it by is counted at the agent's OWN records, both acts. -/
theorem Calm.behind (C : Calm L b r) (π : ℕ → H → A) : ∀ n h, earn L (fun _ h => t (b h)) n h - earn L π n h = toll L π (fun n h => r (b h) (t (b h)) - r (b h) (π n h)) n h
  | 0, h => by simp [earn, toll]
  | n + 1, h => by
    rw [C.earn_succ, C.earn_succ, C.next_same t n h _ (π n h), toll]
    simp only [← C.behind π n, mul_sub, sum_sub_distrib]; ring

lemma Calm.best (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (σ : ℕ → H → A) (n h) : earn L σ n h ≤ earn L (fun _ h => t (b h)) n h := by
  have h1 := C.behind (t := t) σ n h
  have h2 : 0 ≤ toll L σ (fun n h => r (b h) (t (b h)) - r (b h) (σ n h)) n h := by
    have := toll_le (L := L) (π := σ) (N := n) (h₀ := h) (e := fun _ _ => 0) (e' := fun n h => r (b h) (t (b h)) - r (b h) (σ n h)) (fun n h _ => sub_nonneg.2 (ht _ _)) n h .start
    rwa [toll_const, mul_zero] at this
  linarith

/-- **The act is chosen by forecast less doubt.** `g`: forecast of the price, `q`: doubt, both read from the record. Nothing else is asked for. -/
def Keen (g q : ℕ → H → A → ℝ) (π : ℕ → H → A) : Prop := ∀ n h a, g n h (π n h) - q n h (π n h) ≤ g n h a - q n h a

/-- **What a rough doubt costs, whatever it is.** Beside the doubt and the error at the own acts: by how much the forecast of the act that is best at this record was too dear, as far as the doubt there doesn't make up for it. -/
theorem keen_behind (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (K : Keen g q π) (σ : ℕ → H → A) (N : ℕ) (h₀ : H) :
    earn L σ N h₀ - earn L π N h₀ ≤ toll L π (fun n h => q n h (π n h) + (price L bare n h (π n h) - g n h (π n h)) + (g n h (t (b h)) - price L bare n h (t (b h)) - q n h (t (b h)))) N h₀ := by
  have h1 := C.behind (t := t) π N h₀
  have h2 := C.best ht σ N h₀
  have h3 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => r (b h) (t (b h)) - r (b h) (π n h))
    (e' := fun n h => q n h (π n h) + (price L bare n h (π n h) - g n h (π n h)) + (g n h (t (b h)) - price L bare n h (t (b h)) - q n h (t (b h)))) (fun n h _ => by
      rw [C.price, C.price]; linarith [K n h (t (b h))]) N h₀ .start
  linarith

/-- With a doubt that is a bound but for `ε`: twice the doubt at the own acts, and `ε`. The bound of `raised_behind`, by an agent that isn't told the world. -/
theorem keen_bound (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (K : Keen g q π) {ε : ℕ → H → ℝ} (hε : ∀ n h a, Some L N h₀ (n + 1) h → |price L bare n h a - g n h a| ≤ q n h a + ε n h) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ 2 * toll L π (fun n h => q n h (π n h)) N h₀ + 2 * toll L π ε N h₀ := by
  refine (keen_behind C ht K σ N h₀).trans ?_
  rw [← toll_mul, ← toll_mul, ← toll_add]
  refine toll_le (fun n h hh => ?_) N h₀ .start
  have h1 := (abs_le.1 (hε n h (π n h) (some_way hh))).2
  have h2 := (abs_le.1 (hε n h (t (b h)) (some_way hh))).1
  linarith

/-- **Where acts move the place** and the agent acts by a critic `F x` made anew at each record `x`: beside the critic's price for the own acts it pays for each change of mind, by how much the new critic says less than the old of the record come to. -/
theorem mind (L : Life H A O) (F : H → ℕ → H → ℝ) (hF : ∀ x h, F x 0 h = 0) (π : ℕ → H → A) (N : ℕ) (h₀ : H) :
    F h₀ N h₀ - earn L π N h₀ = toll L π (fun n h => price L (F h) n h (π n h)) N h₀ + toll L π (fun n h => ∑ o, L.p h (π n h) o * (F h n (L.next h (π n h) o) - F (L.next h (π n h) o) n (L.next h (π n h) o))) N h₀ := by
  rw [← toll_price (L := L) (π := π) (Φ := fun n x => F x n x) (fun h => hF h h), ← toll_add]
  congr 1; funext n h
  simp only [Ladder.price, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring
end Calm

/-! ### One write, many targets -/

section Write
variable {k : Type*} [Fintype k] {L : Life H A O} {φ : ℕ → H → A → k → ℝ} {β : ℕ → H → A → ℝ} {N : ℕ} {h₀ : H} {y : ℕ → H → A → O → ℝ} {e₀ : k → ℝ} {e : ℕ → H → k → ℝ} {π : ℕ → H → A}

/-- **The plain write**, step `β`, target `y`. The memory is told what the act showed, a column nought. -/
structure Write (L : Life H A O) (φ : ℕ → H → A → k → ℝ) (β : ℕ → H → A → ℝ) (N : ℕ) (h₀ : H) (y : ℕ → H → A → O → ℝ) (e₀ : k → ℝ) (e : ℕ → H → k → ℝ) : Prop where
  init : e N h₀ = e₀
  write : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → e n (L.next h a o) = e (n + 1) h + (β n h a * (y n h a o - φ n h a ⬝ᵥ e (n + 1) h)) • φ n h a

/-- What the memory still has wrong is written by the same write, told the chance in the draws with its sign turned. -/
lemma Write.wrong {m : ℕ → H → k → ℝ} (M : Write L φ β N h₀ y e₀ m) (w : k → ℝ) : Write L φ β N h₀ (fun n h a o => φ n h a ⬝ᵥ w - y n h a o) (w - e₀) (fun n h => w - m n h) where
  init := by rw [M.init]
  write n h a o hh hp := by
    rw [M.write n h a o hh hp, dotProduct_sub]; ext i
    simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- **A column reads what is left of the key**, exactly: `T` is `Plain`'s matrix. -/
theorem Write.sketch [DecidableEq k] {β : ℝ} {T : ℕ → H → Matrix k k ℝ} (E : Write L φ (fun _ _ _ => β) N h₀ (fun _ _ _ _ => 0) e₀ e) (T0 : T N h₀ = 1)
    (hT : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → T n (L.next h a o) = T (n + 1) h - β • vecMulVec (T (n + 1) h *ᵥ φ n h a) (φ n h a)) : ∀ {n h}, Some L N h₀ n h → ∀ x, x ⬝ᵥ e n h = T n h *ᵥ x ⬝ᵥ e₀
  | _, _, .start, x => by rw [E.init, T0, one_mulVec]
  | _, _, .next (n := n) (h := h) (a := a) (o := o) hh _ hp, x => by
    rw [hT _ _ _ _ hh hp, less_key, ← E.sketch T0 hT hh, E.write _ _ _ _ hh hp]
    simp only [dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x (φ n h a)]; ring

/-- On the own way, whoever acts and by whatever it acts: what a column told nought reads at the keys met adds up to no more than it began with. -/
lemma Write.spent {β : ℝ} (E : Write L φ (fun _ _ _ => β) N h₀ (fun _ _ _ _ => 0) e₀ e) (hβ : 0 ≤ β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1) : ∀ n h, Some L N h₀ n h →
    toll L π (fun n h => β * (φ n h (π n h) ⬝ᵥ e (n + 1) h) ^ 2) n h ≤ e n h ⬝ᵥ e n h
  | 0, h, _ => sum_nonneg fun _ _ => mul_self_nonneg _
  | n + 1, h, hh => by
    set f := φ n h (π n h) with hfd
    set u := e (n + 1) h with hu
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => β * (φ n h (π n h) ⬝ᵥ e (n + 1) h) ^ 2) n (L.next h (π n h) o) ≤ u ⬝ᵥ u - β * (f ⬝ᵥ u) ^ 2 := by
      rw [← one_mean (L := L) h (π n h) (u ⬝ᵥ u - _)]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e' | e'
      · rw [← e', zero_mul, zero_mul]
      · have h3 := E.spent hβ hf n _ (hh.next trivial e')
        rw [E.write _ _ _ _ hh e', ← hu, ← hfd] at h3
        have h4 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hf n h (π n h)) hβ) (sq_nonneg (f ⬝ᵥ u))
        rw [← hfd] at h4
        refine mul_le_mul_of_nonneg_left (h3.trans ?_) e'.le
        simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm u f]
        linarith
    rw [toll]; linarith

/-- **Why `Raised` isn't an honest agent**: it foresees its own memory, and so has no use for a doubt. No chance, the plain write, `q = 0`: loss `2 S √(N / β)`, less than `plain_life` has with a doubt and with no key ever left out. The `D` it lives by is made with the pay it is said not to know. -/
theorem foretold {β S : ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ} {σ : ℕ → H → A} {D : ℕ → H → ℝ} (M : Write L φ (fun _ _ _ => β) N h₀ (shown L bare) 0 m) (hw : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → shown L bare n h a o = φ n h a ⬝ᵥ w)
    (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hβ : 0 < β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1) (hR : Raised L (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun _ _ _ => 0) D π) :
    earn L σ N h₀ - earn L π N h₀ ≤ 2 * (S * √(N / β)) := by
  have hU : Write L φ (fun _ _ _ => β) N h₀ (fun _ _ _ _ => 0) w (fun n h => w - m n h) := by
    have := M.wrong w
    refine ⟨by rw [this.init, sub_zero], fun n h a o hh hp => ?_⟩
    rw [this.write n h a o hh hp, hw n h a o hh hp, sub_self]
  have own : ∀ τ : ℕ → H → A, toll L τ (fun n h => |φ n h (τ n h) ⬝ᵥ (w - m (n + 1) h)|) N h₀ ≤ S * √(N / β) := fun τ => by
    have h1 := hU.spent (π := τ) hβ.le hf N h₀ .start
    rw [toll_mul, hU.init, ← le_div_iff₀' hβ] at h1
    have h2 := toll_root (L := L) (π := τ) (N := N) (h₀ := h₀) (fun n h _ => sq_nonneg (φ n h (τ n h) ⬝ᵥ (w - m (n + 1) h))) (h1.trans (div_le_div_of_nonneg_right hS hβ.le)) (by positivity)
    simp only [Real.sqrt_sq_eq_abs] at h2
    rwa [show (N : ℝ) * (S ^ 2 / β) = S ^ 2 * (N / β) by ring, Real.sqrt_mul (sq_nonneg S), Real.sqrt_sq hS0] at h2
  have h1 := behind (L := L) (Ψ := fun n h => bare n h + D n h) (π := π) (σ := σ) (fun h => by simp [hR.last]) N h₀
  have h2 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => price L (fun n h => bare n h + D n h) n h (π n h)) (e' := fun n h => |φ n h (π n h) ⬝ᵥ (w - m (n + 1) h)|) (fun n h hh => by
    rw [price_add, sure_price hw (some_way hh), dotProduct_sub]; have := hR.own n h; linarith [le_abs_self (φ n h (π n h) ⬝ᵥ w - φ n h (π n h) ⬝ᵥ m (n + 1) h)]) N h₀ .start
  have h3 := toll_le (L := L) (π := σ) (N := N) (h₀ := h₀) (e := fun n h => -1 * |φ n h (σ n h) ⬝ᵥ (w - m (n + 1) h)|) (e' := fun n h => price L (fun n h => bare n h + D n h) n h (σ n h)) (fun n h hh => by
    rw [price_add, sure_price hw (some_way hh), dotProduct_sub]; have := hR.top n h (σ n h); linarith [neg_abs_le (φ n h (σ n h) ⬝ᵥ w - φ n h (σ n h) ⬝ᵥ m (n + 1) h)]) N h₀ .start
  rw [toll_mul] at h3
  linarith [own π, own σ]
end Write

/-! ### In the mean over how the columns begin -/

section Mean
variable {k : Type*} [Fintype k] [DecidableEq k] {Ω : Type*} [Fintype Ω]

/-- `C` holds the second moments of a law: `ρ` the chances, `z` the vectors. -/
def Second (ρ : Ω → ℝ) (z : Ω → k → ℝ) (C : Matrix k k ℝ) : Prop := ∀ x, ∑ i, ρ i * (x ⬝ᵥ z i) ^ 2 = x ⬝ᵥ C *ᵥ x

/-- One plain write at `f`, with chance `V` (a variance) in the target. -/
noncomputable def moved (β V : ℝ) (C : Matrix k k ℝ) (f : k → ℝ) : Matrix k k ℝ := (1 - β • vecMulVec f f) * C * (1 - β • vecMulVec f f) + (β ^ 2 * V) • vecMulVec f f

lemma moved_form (β V : ℝ) (C : Matrix k k ℝ) (f x : k → ℝ) : x ⬝ᵥ moved β V C f *ᵥ x = (x - (β * (f ⬝ᵥ x)) • f) ⬝ᵥ C *ᵥ (x - (β * (f ⬝ᵥ x)) • f) + β ^ 2 * V * (f ⬝ᵥ x) ^ 2 := by
  have e : (1 - β • vecMulVec f f) *ᵥ x = x - (β * (f ⬝ᵥ x)) • f := by
    rw [Matrix.sub_mulVec, one_mulVec, smul_mulVec, vecMulVec_mulVec]; ext i; simp; ring
  have e' : x ᵥ* (1 - β • vecMulVec f f) = x - (β * (f ⬝ᵥ x)) • f := by
    rw [← e, ← mulVec_transpose]; congr 1; ext i j; simp [vecMulVec_apply, Matrix.one_apply, eq_comm, mul_comm (f i)]
  rw [moved, Matrix.add_mulVec, dotProduct_add, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, dotProduct_mulVec, e, e', smul_mulVec, dotProduct_smul, vecMulVec_mulVec]
  congr 1
  simp only [op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm x f]; ring

/-- **One step, any law.** A key that doesn't depend on the vector, and a target of mean nought and variance `V`, by itself. The same for a column and for what the memory has wrong: if they begin with the same second moments and the columns are told noise of the chance's own variance, they keep them, for any keys given beforehand. -/
theorem second_step {P : Type*} [Fintype P] {ρ : Ω → ℝ} {z : Ω → k → ℝ} {C : Matrix k k ℝ} (h : Second ρ z C) (h1 : ∑ i, ρ i = 1) {p η : P → ℝ} (p1 : ∑ i, p i = 1) (p0 : ∑ i, p i * η i = 0) {V : ℝ} (pV : ∑ i, p i * η i ^ 2 = V) (β : ℝ) (f : k → ℝ) :
    Second (fun i : Ω × P => ρ i.1 * p i.2) (fun i => z i.1 + (β * (η i.2 - f ⬝ᵥ z i.1)) • f) (moved β V C f) := by
  intro x
  rw [moved_form, ← h, Fintype.sum_prod_type]
  have e : ∀ i, ∑ j, ρ i * p j * (x ⬝ᵥ (z i + (β * (η j - f ⬝ᵥ z i)) • f)) ^ 2 = ρ i * ((x - (β * (f ⬝ᵥ x)) • f) ⬝ᵥ z i) ^ 2 + ρ i * (β ^ 2 * V * (f ⬝ᵥ x) ^ 2) := fun i => by
    set c := (x - (β * (f ⬝ᵥ x)) • f) ⬝ᵥ z i with hc
    have e1 : ∀ j, ρ i * p j * (x ⬝ᵥ (z i + (β * (η j - f ⬝ᵥ z i)) • f)) ^ 2 = ρ i * c ^ 2 * p j + ρ i * (2 * c * β * (f ⬝ᵥ x)) * (p j * η j) + ρ i * (β ^ 2 * (f ⬝ᵥ x) ^ 2) * (p j * η j ^ 2) := fun j => by
      have : x ⬝ᵥ (z i + (β * (η j - f ⬝ᵥ z i)) • f) = c + β * (f ⬝ᵥ x) * η j := by
        rw [hc]; simp only [dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x f]; ring
      rw [this]; ring
    simp only [e1, sum_add_distrib, ← mul_sum, p1, p0, pV]; ring
  simp only [e, sum_add_distrib, ← sum_mul, h1, one_mul]
end Mean
/-! ### How many columns -/

section Luck
variable {Ω k j : Type*} [Fintype Ω] [Fintype k] [Fintype j] [DecidableEq j]

/-- **How a column may begin**: second moments of the unit matrix, and fourth ones no larger than a Gaussian's. -/
structure Fair (ρ : Ω → ℝ) (z : Ω → k → ℝ) : Prop where
  nn : ∀ i, 0 ≤ ρ i
  one : ∑ i, ρ i = 1
  two : ∀ x, ∑ i, ρ i * (x ⬝ᵥ z i) ^ 2 = x ⬝ᵥ x
  four : ∀ x, ∑ i, ρ i * (x ⬝ᵥ z i) ^ 4 ≤ 3 * (x ⬝ᵥ x) ^ 2

/-- The chance of columns drawn each by itself. -/
def draw (ρ : Ω → ℝ) (ω : j → Ω) : ℝ := ∏ i, ρ (ω i)

/-- The columns, laid as rows and divided by `√r`: so `|Z x|²` is the mean of their readings squared. -/
noncomputable def cols (z : Ω → k → ℝ) (ω : j → Ω) : Matrix j k ℝ := fun i => (√(Fintype.card j))⁻¹ • z (ω i)

lemma draw_prod (f : j → Ω → ℝ) : ∑ ω : j → Ω, ∏ i, f i (ω i) = ∏ i, ∑ a, f i a := by
  rw [prod_univ_sum, Fintype.piFinset_univ]

lemma draw_nonneg {ρ : Ω → ℝ} (h : ∀ i, 0 ≤ ρ i) (ω : j → Ω) : 0 ≤ draw ρ ω := prod_nonneg fun _ _ => h _

lemma draw_one {ρ : Ω → ℝ} (h : ∑ i, ρ i = 1) : ∑ ω : j → Ω, draw ρ ω = 1 := by
  simp only [draw, draw_prod fun _ => ρ, h, prod_const_one]

lemma cols_read [Nonempty j] (z : Ω → k → ℝ) (ω : j → Ω) (x : k → ℝ) : cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x = (∑ i, (x ⬝ᵥ z (ω i)) ^ 2) / Fintype.card j := by
  have e : ∀ i, (cols z ω *ᵥ x) i = (√(Fintype.card j))⁻¹ * (x ⬝ᵥ z (ω i)) := fun i => by
    rw [dotProduct_comm x]; exact smul_dotProduct _ _ _
  change ∑ i, (cols z ω *ᵥ x) i * (cols z ω *ᵥ x) i = _
  rw [sum_div]
  refine sum_congr rfl fun i _ => ?_
  rw [e, show (√(Fintype.card j))⁻¹ * (x ⬝ᵥ z (ω i)) * ((√(Fintype.card j))⁻¹ * (x ⬝ᵥ z (ω i))) = (x ⬝ᵥ z (ω i)) ^ 2 * ((√(Fintype.card j)) ^ 2)⁻¹ by ring, Real.sq_sqrt (Nat.cast_nonneg _), div_eq_mul_inv]

lemma cols_size [Nonempty j] {z : Ω → k → ℝ} {Λ : ℝ} (hz : ∀ i, z i ⬝ᵥ z i ≤ Λ) (ω : j → Ω) : size (cols z ω) ≤ Λ := by
  have hc : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  have e : ∀ i, cols z ω i ⬝ᵥ cols z ω i = z (ω i) ⬝ᵥ z (ω i) / Fintype.card j := fun i => by
    simp only [cols, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    rw [← mul_assoc, ← mul_inv, Real.mul_self_sqrt hc.le]; ring
  simp only [size, e]
  refine (sum_le_sum fun i _ => div_le_div_of_nonneg_right (hz (ω i)) hc.le).trans ?_
  rw [sum_const, card_univ, nsmul_eq_mul]; exact (mul_div_cancel₀ _ hc.ne').le

/-- **In the mean over how they begin, the columns read `|x|²`, exactly.** With `Write.sketch`: they read `|T φ|²` at any key given beforehand. -/
theorem mean_read [Nonempty j] {ρ : Ω → ℝ} {z : Ω → k → ℝ} (F : Fair ρ z) (x : k → ℝ) : ∑ ω : j → Ω, draw ρ ω * (cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x) = x ⬝ᵥ x := by
  classical
  have hc : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  have e : ∀ i, ∑ ω : j → Ω, draw ρ ω * (x ⬝ᵥ z (ω i)) ^ 2 = x ⬝ᵥ x := fun i => by
    have h := draw_prod fun i' (a : Ω) => ρ a * if i' = i then (x ⬝ᵥ z a) ^ 2 else 1
    simp only [prod_mul_distrib, prod_ite_eq', mem_univ, ite_true] at h
    refine h.trans ?_
    rw [prod_eq_single i (fun i' _ hi => by simp only [hi, ite_false, mul_one, F.one]) (fun h => absurd (mem_univ i) h)]
    simp only [ite_true, F.two]
  simp only [cols_read, mul_div_assoc', mul_sum, ← sum_div]
  rw [sum_comm]; simp only [e, sum_const, card_univ, nsmul_eq_mul]; field_simp

lemma exp_low {y : ℝ} (hy : 0 ≤ y) : Real.exp (-y) ≤ 1 - y + y ^ 2 / 2 := by
  have h1 := Real.quadratic_le_exp_of_nonneg hy
  have h2 := mul_le_mul_of_nonneg_right h1 (Real.exp_pos (-y)).le
  rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at h2
  have h3 : 0 ≤ y ^ 4 / 4 := by positivity
  have h4 : 0 < 1 + y + y ^ 2 / 2 := by positivity
  refine le_of_mul_le_mul_left (h2.trans ?_) h4
  linarith [show (1 + y + y ^ 2 / 2) * (1 - y + y ^ 2 / 2) = 1 + y ^ 4 / 4 by ring]

open Classical in
/-- **One key.** That the columns read less than half of it is `e^(-r/24)` seldom, for any size of key. -/
theorem low [Nonempty j] {ρ : Ω → ℝ} {z : Ω → k → ℝ} (F : Fair ρ z) (x : k → ℝ) : ∑ ω : j → Ω, draw ρ ω * (if 2 * (cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x) < x ⬝ᵥ x then 1 else 0) ≤ Real.exp (-(Fintype.card j / 24)) := by
  have hc : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  rcases (dot_nonneg x).eq_or_lt with h0 | hμ
  · refine le_trans (le_of_eq (sum_eq_zero fun ω _ => ?_)) (Real.exp_pos _).le
    rw [ite_eq_right (by rw [← h0]; exact not_lt.2 (mul_nonneg two_pos.le (dot_nonneg _))), mul_zero]
  set μ := x ⬝ᵥ x with hμd
  set t := 1 / (6 * μ) with ht
  have ht0 : 0 < t := by positivity
  have one : ∑ a, ρ a * Real.exp (1 / 12 - t * (x ⬝ᵥ z a) ^ 2) ≤ Real.exp (-(1 / 24)) := by
    have h1 : ∑ a, ρ a * Real.exp (-(t * (x ⬝ᵥ z a) ^ 2)) ≤ 7 / 8 := by
      have h2 : ∀ a, ρ a * Real.exp (-(t * (x ⬝ᵥ z a) ^ 2)) ≤ ρ a - t * (ρ a * (x ⬝ᵥ z a) ^ 2) + t ^ 2 / 2 * (ρ a * (x ⬝ᵥ z a) ^ 4) := fun a => by
        have := mul_le_mul_of_nonneg_left (exp_low (by positivity : 0 ≤ t * (x ⬝ᵥ z a) ^ 2)) (F.nn a)
        linarith [show ρ a * (1 - t * (x ⬝ᵥ z a) ^ 2 + (t * (x ⬝ᵥ z a) ^ 2) ^ 2 / 2) = ρ a - t * (ρ a * (x ⬝ᵥ z a) ^ 2) + t ^ 2 / 2 * (ρ a * (x ⬝ᵥ z a) ^ 4) by ring]
      have h3 := sum_le_sum fun a (_ : a ∈ univ) => h2 a
      rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, F.one, F.two] at h3
      have h4 := mul_le_mul_of_nonneg_left (F.four x) (by positivity : 0 ≤ t ^ 2 / 2)
      have e1 : t * μ = 1 / 6 := by rw [ht]; field_simp
      have e2 : t ^ 2 / 2 * (3 * μ ^ 2) = 3 / 2 * (t * μ) ^ 2 := by ring
      rw [← hμd] at h3 h4
      rw [e2, e1] at h4; rw [e1] at h3; linarith
    have e : ∀ a, ρ a * Real.exp (1 / 12 - t * (x ⬝ᵥ z a) ^ 2) = Real.exp (1 / 12) * (ρ a * Real.exp (-(t * (x ⬝ᵥ z a) ^ 2))) := fun a => by rw [sub_eq_add_neg, Real.exp_add]; ring
    simp only [e, ← mul_sum]
    have h5 : (7 : ℝ) / 8 ≤ Real.exp (-(1 / 8)) := by have := Real.add_one_le_exp (-(1 / 8 : ℝ)); linarith
    calc _ ≤ Real.exp (1 / 12) * Real.exp (-(1 / 8)) := mul_le_mul_of_nonneg_left (h1.trans h5) (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add]; norm_num
  calc _ ≤ ∑ ω : j → Ω, ∏ i, ρ (ω i) * Real.exp (1 / 12 - t * (x ⬝ᵥ z (ω i)) ^ 2) := sum_le_sum fun ω _ => by
        rw [prod_mul_distrib, ← Real.exp_sum, sum_sub_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul]
        refine mul_le_mul_of_nonneg_left ?_ (draw_nonneg F.nn ω)
        split_ifs with h
        · refine Real.one_le_exp ?_
          rw [cols_read, mul_div_assoc', div_lt_iff₀ hc] at h
          have h6 := mul_le_mul_of_nonneg_left h.le ht0.le
          have e1 : t * (μ * Fintype.card j) = 1 / 6 * Fintype.card j := by rw [ht]; field_simp
          rw [e1] at h6; linarith
        · exact (Real.exp_pos _).le
    _ = ∏ _i : j, ∑ a, ρ a * Real.exp (1 / 12 - t * (x ⬝ᵥ z a) ^ 2) := draw_prod fun _ a => ρ a * Real.exp (1 / 12 - t * (x ⬝ᵥ z a) ^ 2)
    _ ≤ Real.exp (-(1 / 24)) ^ Fintype.card j := by
        rw [prod_const, card_univ]
        exact pow_le_pow_left₀ (sum_nonneg fun a _ => mul_nonneg (F.nn a) (Real.exp_pos _).le) one _
    _ = _ := by rw [← Real.exp_natCast_mul]; congr 1; ring

open Classical in
/-- **A list of keys made without looking at the columns**: `24 log (K / δ)` columns read none of `K` too low by more than half but with chance `δ`. For what is left of keys on a way, put `x i = T φ` for each act and time. If the way was chosen by what the columns read this says nothing: the list then isn't one made beforehand. -/
theorem listed [Nonempty j] {ι : Type*} [Fintype ι] {ρ : Ω → ℝ} {z : Ω → k → ℝ} (F : Fair ρ z) (x : ι → k → ℝ) : ∑ ω : j → Ω, draw ρ ω * (if ∃ i, 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) < x i ⬝ᵥ x i then 1 else 0) ≤ Fintype.card ι * Real.exp (-(Fintype.card j / 24)) := by
  calc _ ≤ ∑ ω : j → Ω, ∑ i, draw ρ ω * (if 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) < x i ⬝ᵥ x i then 1 else 0) := sum_le_sum fun ω _ => by
        rw [← mul_sum]
        refine mul_le_mul_of_nonneg_left ?_ (draw_nonneg F.nn ω)
        have nn : ∀ i ∈ univ, (0 : ℝ) ≤ if 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) < x i ⬝ᵥ x i then 1 else 0 := fun i _ => by split_ifs <;> norm_num
        split_ifs with h
        · obtain ⟨i, hi⟩ := h
          exact le_trans (by rw [ite_eq_left hi]) (single_le_sum nn (mem_univ i))
        · exact sum_nonneg nn
    _ = ∑ i, ∑ ω : j → Ω, draw ρ ω * (if 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) < x i ⬝ᵥ x i then 1 else 0) := sum_comm
    _ ≤ ∑ _i : ι, Real.exp (-(Fintype.card j / 24)) := sum_le_sum fun i _ => low F (x i)
    _ = _ := by rw [sum_const, card_univ, nsmul_eq_mul]

/-- **Fewer columns than `d` are blind somewhere, however they begin**: there is a key of length 1 at which all read nought before anything was told. So no doubt read off them holds at all keys, and one who picks keys by the columns can be sent there. -/
theorem blind (Z : Matrix j k ℝ) (h : Fintype.card j < Fintype.card k) : ∃ x : k → ℝ, x ⬝ᵥ x = 1 ∧ Z *ᵥ x = 0 := by
  have h1 : LinearMap.ker (Matrix.mulVecLin Z) ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by simpa using h)
  obtain ⟨y, hy, hy0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot h1
  have hy' : Z *ᵥ y = 0 := hy
  have hp : 0 < y ⬝ᵥ y := lt_of_le_of_ne (dot_nonneg y) fun e => hy0 (dotProduct_self_eq_zero.1 e.symm)
  refine ⟨(√(y ⬝ᵥ y))⁻¹ • y, ?_, by rw [mulVec_smul, hy', smul_zero]⟩
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← mul_inv, Real.mul_self_sqrt hp.le, inv_mul_cancel₀ hp.ne']

/-- So bare readings that hold at all keys to any factor need `d` columns, and `d` that begin as the unit matrix have it exactly, with no chance (`Write.sketch`). -/
theorem all_keys (Z : Matrix j k ℝ) {c : ℝ} (h : ∀ x : k → ℝ, x ⬝ᵥ x ≤ c * (Z *ᵥ x ⬝ᵥ Z *ᵥ x)) : Fintype.card k ≤ Fintype.card j := by
  by_contra hc
  obtain ⟨x, h1, h2⟩ := blind Z (not_le.1 hc)
  have := h x
  rw [h1, h2, dotProduct_zero, mul_zero] at this; linarith

/-- Random signs. -/
def sgn (b : k → Bool) : k → ℝ := fun i => if b i then 1 else -1

lemma sgn_size (b : k → Bool) : sgn b ⬝ᵥ sgn b = Fintype.card k := by
  have : ∀ i, sgn b i * sgn b i = 1 := fun i => by simp only [sgn]; split_ifs <;> norm_num
  simp only [dotProduct, this, sum_const, card_univ, nsmul_eq_mul, mul_one]

/-- Random signs will do. -/
theorem sgn_fair [DecidableEq k] : Fair (fun _ : k → Bool => (1 / 2 : ℝ) ^ Fintype.card k) sgn := by
  set q : ℝ := (1 / 2) ^ Fintype.card k with hq
  have hone : ∑ _b : k → Bool, q = 1 := by
    rw [sum_const, card_univ, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul, hq]; push_cast; rw [← mul_pow]; norm_num
  -- turning one sign kills whatever is odd in it
  have odd : ∀ (i : k) (F : (k → Bool) → ℝ), (∀ b, F (Function.update b i (!b i)) = F b) → ∑ b, q * (F b * sgn b i) = 0 := fun i F hF => by
    have inv : Function.Involutive fun b : k → Bool => Function.update b i (!b i) := fun b => by
      ext x; by_cases hx : x = i
      · subst hx; simp
      · simp [hx]
    have h1 := Equiv.sum_comp (Function.Involutive.toPerm _ inv) fun b => q * (F b * sgn b i)
    have h2 : ∀ b, q * (F (Function.Involutive.toPerm _ inv b) * sgn (Function.Involutive.toPerm _ inv b) i) = -(q * (F b * sgn b i)) := fun b => by
      change q * (F (Function.update b i (!b i)) * sgn (Function.update b i (!b i)) i) = _
      rw [hF]; have : sgn (Function.update b i (!b i)) i = -sgn b i := by simp only [sgn, Function.update_self]; cases b i <;> simp
      rw [this]; ring
    simp only [h2, sum_neg_distrib] at h1; linarith
  have all : ∀ (x : k → ℝ) (s : Finset k), ∑ b, q * (∑ i ∈ s, x i * sgn b i) ^ 2 = ∑ i ∈ s, x i * x i ∧ ∑ b, q * (∑ i ∈ s, x i * sgn b i) ^ 4 ≤ 3 * (∑ i ∈ s, x i * x i) ^ 2 := fun x s => by
    induction s using Finset.induction_on with
    | empty => simp
    | insert i s hi ih =>
      have key : ∀ b, (∑ i' ∈ s, x i' * sgn (Function.update b i (!b i)) i') = ∑ i' ∈ s, x i' * sgn b i' := fun b => sum_congr rfl fun i' h' => by
        have : i' ≠ i := fun e => hi (e ▸ h')
        simp only [sgn, Function.update_of_ne this]
      have sq1 : ∀ b, sgn b i ^ 2 = 1 := fun b => by simp only [sgn]; split_ifs <;> norm_num
      have o1 := odd i (fun b => 2 * x i * ∑ i' ∈ s, x i' * sgn b i') fun b => by simp only [key]
      have o3 := odd i (fun b => 4 * x i * (∑ i' ∈ s, x i' * sgn b i') ^ 3 + 4 * x i ^ 3 * ∑ i' ∈ s, x i' * sgn b i') fun b => by simp only [key]
      simp only [sum_insert hi]
      set a := ∑ i ∈ s, x i * x i
      have ha : 0 ≤ a := sum_nonneg fun _ _ => mul_self_nonneg _
      constructor
      · have e : ∀ b, q * (x i * sgn b i + ∑ i' ∈ s, x i' * sgn b i') ^ 2 = q * (x i * x i) + q * (2 * x i * (∑ i' ∈ s, x i' * sgn b i') * sgn b i) + q * (∑ i' ∈ s, x i' * sgn b i') ^ 2 := fun b => by
          linear_combination q * x i ^ 2 * sq1 b
        simp only [e, sum_add_distrib, o1, ih.1, ← sum_mul, hone]; ring
      · have e : ∀ b, q * (x i * sgn b i + ∑ i' ∈ s, x i' * sgn b i') ^ 4 = q * x i ^ 4 + q * ((4 * x i * (∑ i' ∈ s, x i' * sgn b i') ^ 3 + 4 * x i ^ 3 * ∑ i' ∈ s, x i' * sgn b i') * sgn b i) + 6 * x i ^ 2 * (q * (∑ i' ∈ s, x i' * sgn b i') ^ 2) + q * (∑ i' ∈ s, x i' * sgn b i') ^ 4 := fun b => by
          set y := ∑ i' ∈ s, x i' * sgn b i'
          linear_combination (q * x i ^ 4 * (sgn b i ^ 2 + 1) + 4 * q * x i ^ 3 * y * sgn b i + 6 * q * x i ^ 2 * y ^ 2) * sq1 b
        have t : ∑ b, 6 * x i ^ 2 * (q * (∑ i' ∈ s, x i' * sgn b i') ^ 2) = 6 * x i ^ 2 * a := by rw [← mul_sum, ih.1]
        simp only [e, sum_add_distrib, o3, t]
        rw [← sum_mul, hone]
        have := ih.2
        nlinarith [sq_nonneg (x i ^ 2)]
  exact ⟨fun _ => by positivity, hone, fun x => (all x univ).1, fun x => (all x univ).2⟩
end Luck

/-! ### Keys at right angles: one draw of the columns holds for the whole life -/

/-- The keys are out of a list, any two of it at right angles. -/
structure Right {P k ι : Type*} [Fintype k] (φ : P → k → ℝ) (e : ι → k → ℝ) (i : P → ι) : Prop where
  key : ∀ x, φ x = e (i x)
  apart : ∀ x y, x ≠ y → e x ⬝ᵥ e y = 0

/-- The columns read no key of the list too low by more than half, before anything is told. -/
def Sees {k j ι : Type*} [Fintype k] [Fintype j] (Z : Matrix j k ℝ) (e : ι → k → ℝ) : Prop := ∀ i, e i ⬝ᵥ e i ≤ 2 * (Z *ᵥ e i ⬝ᵥ Z *ᵥ e i)

section Held
variable {G X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {k j ι : Type*} [Fintype k] [Fintype j] {W : World Q O} {φ : G → A → k → ℝ} {e : ι → k → ℝ} {at' : G × A → ι} {w : k → ℝ} {S B D β lo R : ℝ} {N l : ℕ} {g₀ : G} {Z : Matrix j k ℝ}

/-- One write takes the same part from what the columns read at a key and from what the memory has wrong there: their ratio is fixed when the columns are drawn, whoever acts and by whatever. -/
lemma kept (K : Right (fun x : G × A => φ x.1 x.2) e at') (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) {n h} (hh : Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h) (i : ι) : ∃ c : ℝ, h.2.1.1 *ᵥ e i = c • (Z *ᵥ e i) ∧ e i ⬝ᵥ (w - h.2.1.2.1) = c * (e i ⬝ᵥ w) := by
  classical
  induction hh with
  | start => exact ⟨1, by rw [one_smul], by rw [sub_zero, one_mul]⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    obtain ⟨c, h1, h2⟩ := ih
    have e1 : ((W.life (clock φ β S lo R l)).next h a o).2.1 = (h.2.1.1 - β • vecMulVec (h.2.1.1 *ᵥ φ h.1 a) (φ h.1 a), h.2.1.2.1 + (β * (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2.1)) • φ h.1 a, h.2.1.2.2 + 1) := rfl
    have kk : φ h.1 a = e (at' (h.1, a)) := K.key (h.1, a)
    rw [e1, less_row, hw _ _ _ hp]
    simp only
    rw [show w - (h.2.1.2.1 + (β * (φ h.1 a ⬝ᵥ w - φ h.1 a ⬝ᵥ h.2.1.2.1)) • φ h.1 a) = (w - h.2.1.2.1) - (β * (φ h.1 a ⬝ᵥ (w - h.2.1.2.1))) • φ h.1 a by rw [dotProduct_sub]; abel]
    by_cases hi : at' (h.1, a) = i
    · rw [kk, hi, mulVec_sub, mulVec_smul, h1, dotProduct_sub, dotProduct_smul, h2]
      refine ⟨c - β * (e i ⬝ᵥ e i) * c, ?_, ?_⟩
      · rw [sub_smul, smul_smul]
      · simp only [smul_eq_mul]; ring
    · have h0 := K.apart _ _ hi
      rw [kk, h0, mul_zero, zero_smul, sub_zero, dotProduct_sub, dotProduct_smul, K.apart _ _ (Ne.symm hi), smul_zero, sub_zero]
      exact ⟨c, h1, h2⟩

lemma sq_dot (x y : k → ℝ) : (x ⬝ᵥ y) ^ 2 ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y) := by
  have := sum_mul_sq_le_sq_mul_sq univ x y
  simpa only [dotProduct, sq] using this

/-- **Acts move the place, no chance, the doubt read off columns that saw every key at the start.** `clock` with `√2 S`. -/
theorem held_sees (K : Right (fun x : G × A => φ x.1 x.2) e at') (hZ : Sees Z e) (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hl : 0 < l) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hD : ∀ n h, Some (W.life (clock φ β (√2 * S) lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → Wide Q N g₀ ((clock φ β (√2 * S) lo R l).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (clock φ β (√2 * S) lo R l)) (agent Q (clock φ β (√2 * S) lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) ≤ 2 * (√2 * S) * (√(N * ((size Z + 1) / β)) + l * √(B * (N * (size Z + 1)))) + 2 * D * (N / l + 1) := by
  have h2 : (√2 * S) ^ 2 = 2 * S ^ 2 := by rw [mul_pow, Real.sq_sqrt two_pos.le]
  refine by_rows hw (hS.trans (by rw [h2]; linarith [sq_nonneg S])) (by positivity) hB hB0 hβ hβB hl hlo hhi (fun n h hh g a => ?_) hD hr C σ hx
  obtain ⟨c, e1, e2⟩ := kept K hw hh (at' (g, a))
  have kk : φ g a = e (at' (g, a)) := K.key (g, a)
  rw [kk, e1, e2]
  refine (le_abs_self _).trans (abs_le_of_sq_le_sq ?_ (by positivity))
  rw [mul_pow (√2 * S), Real.sq_sqrt (dot_nonneg _), h2, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, mul_pow]
  set f := e (at' (g, a))
  have h3 := (sq_dot f w).trans (mul_le_mul (hZ (at' (g, a))) hS (dot_nonneg _) (mul_nonneg two_pos.le (dot_nonneg _)))
  have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg c)
  linarith

/-- **In the mean over the columns.** One agent, that never sees a world: the plain write, `r` columns by the same write, a count, and plans over known moves. `τ`: acts from any place to any other. Against any agent, which may be told the world and the draw. -/
theorem held_draws [DecidableEq j] [Nonempty j] [Fintype ι] {Ω : Type*} [Fintype Ω] {ρ : Ω → ℝ} {z : Ω → k → ℝ} {Λ τ : ℝ} {f : G → G → ℝ} (F : Fair ρ z) (hz : ∀ i, z i ⬝ᵥ z i ≤ Λ) (M : Near Q τ f) (K : Right (fun x : G × A => φ x.1 x.2) e at')
    (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hl : 0 < l) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : (j → Ω) → ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    ∑ ω : j → Ω, draw ρ ω * (earn L (σ ω) N x₀ - earn (W.life (clock φ β (√2 * S) lo R l)) (agent Q (clock φ β (√2 * S) lo R l)) N (g₀, (cols z ω, 0, 0), (cols z ω, 0, 0))) ≤
      2 * (√2 * S) * (√(N * ((Λ + 1) / β)) + l * √(B * (N * (Λ + 1)))) + 2 * (τ * R) * (N / l + 1) + N * R * (Fintype.card ι * Real.exp (-(Fintype.card j / 24))) := by
  classical
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hr : Wide Q N g₀ W.r (τ * R) := M.wide hlo hhi
  have hD0 : 0 ≤ τ * R := by have := hr N g₀ g₀ .start .start; linarith
  set X := 2 * (√2 * S) * (√(N * ((Λ + 1) / β)) + l * √(B * (N * (Λ + 1)))) + 2 * (τ * R) * (N / l + 1) with hX
  have hX0 : 0 ≤ X := by positivity
  have pt : ∀ ω : j → Ω, earn L (σ ω) N x₀ - earn (W.life (clock φ β (√2 * S) lo R l)) (agent Q (clock φ β (√2 * S) lo R l)) N (g₀, (cols z ω, 0, 0), (cols z ω, 0, 0)) ≤ X + N * R * (if ∃ i, 2 * (cols z ω *ᵥ e i ⬝ᵥ cols z ω *ᵥ e i) < e i ⬝ᵥ e i then 1 else 0) := fun ω => by
    split_ifs with hg
    · have h1 := apart (W := W) (R := R) (fun g a g' a' => by linarith [hhi g a, hlo g' a']) (clock φ β (√2 * S) lo R l) g₀ N g₀ (g₀, (cols z ω, 0, 0), (cols z ω, 0, 0))
      have h2 := C.top (σ ω) N x₀
      rw [hx] at h2; linarith
    · push Not at hg
      have h1 := held_sees K hg hw hS hS0 hB hB0 hβ hβB hl hlo hhi (fun _ _ _ => M.wide (fun _ _ => cut_low _ _ _) fun _ _ => cut_top hR0 _) hr C (σ ω) hx
      have h2 := cols_size hz ω
      refine h1.trans ?_
      rw [mul_zero, add_zero, hX]
      gcongr
  calc _ ≤ ∑ ω : j → Ω, (draw ρ ω * X + N * R * (draw ρ ω * (if ∃ i, 2 * (cols z ω *ᵥ e i ⬝ᵥ cols z ω *ᵥ e i) < e i ⬝ᵥ e i then 1 else 0))) := sum_le_sum fun ω _ => by
        have := mul_le_mul_of_nonneg_left (pt ω) (draw_nonneg F.nn ω); linarith
    _ ≤ _ := by
        rw [sum_add_distrib, ← sum_mul, draw_one F.one, one_mul, ← mul_sum]
        exact add_le_add_right (mul_le_mul_of_nonneg_left (listed F e) (by positivity)) _
end Held

/-! ### Chance, where acts don't move the place -/

section Noise
variable {k : Type*} [Fintype k] {L : Life H A O} {φ : ℕ → H → A → k → ℝ} {β Y B : ℝ} {N : ℕ} {h₀ : H} {η : ℕ → H → A → O → ℝ} {e₀ : k → ℝ} {e : ℕ → H → k → ℝ} {π : ℕ → H → A}

/-- One write told noise: it takes `β` of the reading squared and adds `β² Y² B` at most. -/
lemma noisy_step (E : Write L φ (fun _ _ _ => β) N h₀ η e₀ e) (hβ : 0 ≤ β) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hβB : β * B ≤ 1) (h0 : ∀ n h a, Some L N h₀ (n + 1) h → ∑ o, L.p h a o * η n h a o = 0) (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |η n h a o| ≤ Y) {n h} (hh : Some L N h₀ (n + 1) h) (a : A) :
    ∑ o, L.p h a o * (e n (L.next h a o) ⬝ᵥ e n (L.next h a o)) ≤ e (n + 1) h ⬝ᵥ e (n + 1) h - β * (φ n h a ⬝ᵥ e (n + 1) h) ^ 2 + β ^ 2 * Y ^ 2 * B := by
  set f := φ n h a with hf
  set u := e (n + 1) h with hu
  have hff := dot_nonneg f
  have hbb : β * (f ⬝ᵥ f) ≤ 1 := (mul_le_mul_of_nonneg_left (hB n h a) hβ).trans hβB
  have pt : ∀ o, L.p h a o * (e n (L.next h a o) ⬝ᵥ e n (L.next h a o)) ≤ L.p h a o * (u ⬝ᵥ u - β * (f ⬝ᵥ u) ^ 2 + β ^ 2 * Y ^ 2 * B) + 2 * β * (1 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) * (L.p h a o * η n h a o) := fun o => by
    rcases (L.nn h a o).eq_or_lt with e' | e'
    · rw [← e']; simp
    set y := η n h a o
    have h1 : e n (L.next h a o) ⬝ᵥ e n (L.next h a o) = u ⬝ᵥ u + 2 * β * (y - f ⬝ᵥ u) * (f ⬝ᵥ u) + β ^ 2 * (y - f ⬝ᵥ u) ^ 2 * (f ⬝ᵥ f) := by
      rw [E.write _ _ _ _ hh e']
      simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm (e (n + 1) h) (φ n h a)]
      simp only [← hf, ← hu]; ring
    have h2 : y ^ 2 ≤ Y ^ 2 := sq_le_sq' (by linarith [(abs_le.1 (hY n h a o hh e')).1]) (abs_le.1 (hY n h a o hh e')).2
    have h3 : β ^ 2 * y ^ 2 * (f ⬝ᵥ f) ≤ β ^ 2 * Y ^ 2 * B := mul_le_mul (mul_le_mul_of_nonneg_left h2 (sq_nonneg β)) (hB n h a) hff (by positivity)
    have h4 : β * (β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) ^ 2 ≤ β * 1 * (f ⬝ᵥ u) ^ 2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hbb hβ) (sq_nonneg _)
    rw [h1, show 2 * β * (1 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) * (L.p h a o * y) = L.p h a o * (2 * β * (1 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) * y) by ring, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ e'.le
    linarith [show u ⬝ᵥ u + 2 * β * (y - f ⬝ᵥ u) * (f ⬝ᵥ u) + β ^ 2 * (y - f ⬝ᵥ u) ^ 2 * (f ⬝ᵥ f) = u ⬝ᵥ u - 2 * β * (f ⬝ᵥ u) ^ 2 + β * (β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) ^ 2 + β ^ 2 * y ^ 2 * (f ⬝ᵥ f) + 2 * β * (1 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ u) * y by ring]
  refine (sum_le_sum fun o _ => pt o).trans_eq ?_
  rw [sum_add_distrib, one_mean, ← mul_sum, h0 n h a hh, mul_zero, add_zero]

lemma noisy_own (E : Write L φ (fun _ _ _ => β) N h₀ η e₀ e) (hβ : 0 ≤ β) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hβB : β * B ≤ 1) (h0 : ∀ n h a, Some L N h₀ (n + 1) h → ∑ o, L.p h a o * η n h a o = 0) (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |η n h a o| ≤ Y) : ∀ n h, Some L N h₀ n h →
    toll L π (fun n h => β * (φ n h (π n h) ⬝ᵥ e (n + 1) h) ^ 2) n h ≤ e n h ⬝ᵥ e n h + n * (β ^ 2 * Y ^ 2 * B)
  | 0, h, _ => by simpa [toll] using dot_nonneg (e 0 h)
  | n + 1, h, hh => by
    have h1 := noisy_step E hβ hB hβB h0 hY hh (π n h)
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => β * (φ n h (π n h) ⬝ᵥ e (n + 1) h) ^ 2) n (L.next h (π n h) o) ≤ ∑ o, L.p h (π n h) o * (e n (L.next h (π n h) o) ⬝ᵥ e n (L.next h (π n h) o)) + n * (β ^ 2 * Y ^ 2 * B) := by
      rw [← one_mean (L := L) h (π n h) (n * (β ^ 2 * Y ^ 2 * B)), ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e' | e'
      · rw [← e']; simp
      · rw [← mul_add]; exact mul_le_mul_of_nonneg_left (noisy_own E hβ hB hβB h0 hY n _ (hh.next trivial e')) e'.le
    rw [toll]; push_cast; linarith

lemma noisy_size (E : Write L φ (fun _ _ _ => β) N h₀ η e₀ e) (hβ : 0 ≤ β) (hB0 : 0 ≤ B) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hβB : β * B ≤ 1) (h0 : ∀ n h a, Some L N h₀ (n + 1) h → ∑ o, L.p h a o * η n h a o = 0) (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |η n h a o| ≤ Y) : ∀ n h, Some L N h₀ n h →
    toll L π (fun n h => e (n + 1) h ⬝ᵥ e (n + 1) h) n h ≤ n * (e n h ⬝ᵥ e n h + n * (β ^ 2 * Y ^ 2 * B))
  | 0, h, _ => by simp [toll]
  | n + 1, h, hh => by
    have h1 := noisy_step E hβ hB hβB h0 hY hh (π n h)
    have h1' : 0 ≤ β * (φ n h (π n h) ⬝ᵥ e (n + 1) h) ^ 2 := by positivity
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => e (n + 1) h ⬝ᵥ e (n + 1) h) n (L.next h (π n h) o) ≤ n * ∑ o, L.p h (π n h) o * (e n (L.next h (π n h) o) ⬝ᵥ e n (L.next h (π n h) o)) + n * (n * (β ^ 2 * Y ^ 2 * B)) := by
      rw [← one_mean (L := L) h (π n h) (n * (n * (β ^ 2 * Y ^ 2 * B))), mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e' | e'
      · rw [← e']; simp
      · have := mul_le_mul_of_nonneg_left (noisy_size E hβ hB0 hB hβB h0 hY n _ (hh.next trivial e')) e'.le
        linarith
    have h3 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)
    have h4 := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) h1'
    have h5 : 0 ≤ β ^ 2 * Y ^ 2 * B := by positivity
    have h6 := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) h5
    rw [toll]; push_cast; linarith
end Noise

section Keener
variable {G k : Type*} [Fintype k] [DecidableEq k] {L : Life H A O} {b : H → G} {r : G → A → ℝ} {t : G → A} {π : ℕ → H → A} {N : ℕ} {h₀ : H} {φ : ℕ → H → A → k → ℝ} {T : ℕ → H → Matrix k k ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ} {β S B Y : ℝ} {q : ℕ → H → A → ℝ}

/-- What chance has put into the memory: what it has wrong beside what is left of the keys. -/
def luck (w : k → ℝ) (T : ℕ → H → Matrix k k ℝ) (m : ℕ → H → k → ℝ) (n : ℕ) (h : H) : k → ℝ := w - m n h - (T n h)ᵀ *ᵥ w

lemma luck_dot (n : ℕ) (h : H) (x : k → ℝ) : x ⬝ᵥ luck w T m n h = x ⬝ᵥ (w - m n h) - T n h *ᵥ x ⬝ᵥ w := by
  rw [luck, dotProduct_sub, dotProduct_mulVec, vecMul_transpose]

lemma luck_write (M : Plain L bare φ β N h₀ T m) : Write L φ (fun _ _ _ => β) N h₀ (fun n h a o => φ n h a ⬝ᵥ w - shown L bare n h a o) 0 (luck w T m) where
  init := by rw [luck, M.T0, M.m0]; simp
  write n h a o hh hp := by
    refine dotProduct_eq _ _ fun x => ?_
    rw [dotProduct_comm, dotProduct_comm _ x, luck_dot, dotProduct_add, dotProduct_smul, luck_dot, luck_dot, M.writeT _ _ _ _ hh hp, less_key, M.writem _ _ _ _ hh hp, mulVec_sub, mulVec_smul]
    simp only [dotProduct_sub, dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x (φ n h a)]; ring

lemma luck_mean (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w) (n h a) (hh : Some L N h₀ (n + 1) h) : ∑ o, L.p h a o * (φ n h a ⬝ᵥ w - shown L bare n h a o) = 0 := by
  rw [← hw n h a hh]
  simp only [mul_sub, sum_sub_distrib, one_mean, shown, price]; ring

/-- **The plain write with chance and any doubt `q` of its own**, against any agent. Its own acts are cheap whoever chose them: `√(N (S² / β + N β Y² B))` and the doubt spent there. What must be asked of the doubt is only that it isn't too small at the acts that are best (`max 0 …`, item by item), and what chance has done there. -/
theorem keen_split (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (K : Keen (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) q π) (M : Plain L bare φ β N h₀ T m) (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w)
    (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |φ n h a ⬝ᵥ w - shown L bare n h a o| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ toll L π (fun n h => q n h (π n h)) N h₀ + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β))
      + toll L π (fun n h => max 0 (|T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w| - q n h (t (b h)))) N h₀ + toll L π (fun n h => |φ n h (t (b h)) ⬝ᵥ luck w T m (n + 1) h|) N h₀ := by
  have h1 := keen_behind C ht K σ N h₀
  have U : Write L φ (fun _ _ _ => β) N h₀ (fun n h a o => φ n h a ⬝ᵥ w - shown L bare n h a o) w (fun n h => w - m n h) := by
    have := Write.wrong (L := L) (φ := φ) (β := fun _ _ _ => β) (N := N) (h₀ := h₀) (y := shown L bare) (e₀ := 0) (m := m) ⟨M.m0, M.writem⟩ w
    rwa [sub_zero] at this
  have h2 := noisy_own (π := π) U hβ.le hB hβB (luck_mean hw) hY N h₀ .start
  rw [toll_mul, M.m0, sub_zero, ← le_div_iff₀' hβ] at h2
  have h3 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (fun n h _ => sq_nonneg (φ n h (π n h) ⬝ᵥ (w - m (n + 1) h))) (h2.trans (div_le_div_of_nonneg_right (add_le_add_left hS _) hβ.le)) (by positivity)
  refine h1.trans ((toll_le (fun n h hh => ?_) N h₀ .start).trans (b := toll L π (fun n h => q n h (π n h) + √((φ n h (π n h) ⬝ᵥ (w - m (n + 1) h)) ^ 2) + max 0 (|T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w| - q n h (t (b h))) + |φ n h (t (b h)) ⬝ᵥ luck w T m (n + 1) h|) N h₀) ?_)
  · rw [hw _ _ _ (some_way hh), hw _ _ _ (some_way hh), luck_dot, Real.sqrt_sq_eq_abs]
    have a1 := le_abs_self (φ n h (π n h) ⬝ᵥ (w - m (n + 1) h))
    have a2 := neg_abs_le (φ n h (t (b h)) ⬝ᵥ (w - m (n + 1) h) - T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w)
    have a3 := neg_abs_le (T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w)
    have a4 := le_max_right 0 (|T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w| - q n h (t (b h)))
    simp only [dotProduct_sub] at a1 a2 ⊢
    linarith
  · rw [toll_add, toll_add, toll_add]; linarith

lemma left_doubt (T : ℕ → H → Matrix k k ℝ) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (n h) (x : k → ℝ) : |T n h *ᵥ x ⬝ᵥ w| ≤ S * √(T n h *ᵥ x ⬝ᵥ T n h *ᵥ x) := by
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, Real.sq_sqrt (dot_nonneg _), mul_comm]
  exact (sq_dot _ _).trans (mul_le_mul_of_nonneg_left hS (dot_nonneg _))

/-- **Any keys, chosen by whatever, with chance**: the plain write, and `d` columns that begin as the unit matrix (`T`). The start is doubted, chance isn't: `(√d + 1) S √(N / β) + N Y √(β B) + N^(3/2) β Y B`, so `N^(5/6)` at best `β`. -/
theorem keen_any (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (K : Keen (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun n h a => S * √(T (n + 1) h *ᵥ φ n h a ⬝ᵥ T (n + 1) h *ᵥ φ n h a)) π) (M : Plain L bare φ β N h₀ T m) (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w)
    (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |φ n h a ⬝ᵥ w - shown L bare n h a o| ≤ Y) (hY0 : 0 ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ S * √(N * (Fintype.card k / β)) + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β)) + N * √N * (β * Y * B) := by
  have h1 := keen_split C ht K M hw hY hS hB hB0 hβ hβB σ
  have hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1 := fun n h a => (mul_le_mul_of_nonneg_left (hB n h a) hβ.le).trans hβB
  have h2 := M.spent (π := π) hβ.le hf N h₀ .start
  rw [toll_mul, M.T0, show left (1 : Matrix k k ℝ) = Fintype.card k by simp [left, dotProduct, Matrix.one_apply], ← le_div_iff₀' hβ] at h2
  have h3 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (fun n h _ => dot_nonneg (T (n + 1) h *ᵥ φ n h (π n h))) h2 (by positivity)
  have h4 : toll L π (fun n h => max 0 (|T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w| - S * √(T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ T (n + 1) h *ᵥ φ n h (t (b h))))) N h₀ ≤ 0 := by
    refine (toll_le (e' := fun _ _ => 0) (fun n h _ => max_le le_rfl (sub_nonpos.2 (left_doubt T hS hS0 _ _ _))) N h₀ .start).trans ?_
    rw [toll_const, mul_zero]
  have h5 := noisy_size (π := π) (luck_write (w := w) M) hβ.le hB0 hB hβB (luck_mean hw) hY N h₀ .start
  rw [show luck w T m N h₀ = 0 from (luck_write (w := w) M).init, dotProduct_zero, zero_add] at h5
  have h6 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (fun n h _ => dot_nonneg (luck w T m (n + 1) h)) h5 (by positivity)
  have h7 : toll L π (fun n h => |φ n h (t (b h)) ⬝ᵥ luck w T m (n + 1) h|) N h₀ ≤ √B * toll L π (fun n h => √(luck w T m (n + 1) h ⬝ᵥ luck w T m (n + 1) h)) N h₀ := by
    rw [← toll_mul]
    refine toll_le (fun n h _ => abs_le_of_sq_le_sq ?_ (by positivity)) N h₀ .start
    rw [mul_pow, Real.sq_sqrt hB0, Real.sq_sqrt (dot_nonneg _)]
    exact (sq_dot _ _).trans (mul_le_mul_of_nonneg_right (hB _ _ _) (dot_nonneg _))
  have h8 := mul_le_mul_of_nonneg_left h6 (Real.sqrt_nonneg B)
  have e1 : √B * √(N * (N * (N * (β ^ 2 * Y ^ 2 * B)))) = N * √N * (β * Y * B) := by
    rw [← Real.sqrt_mul hB0, show B * ((N : ℝ) * (N * (N * (β ^ 2 * Y ^ 2 * B)))) = (N * (β * Y * B)) ^ 2 * N by ring, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity)]; ring
  rw [e1] at h8
  rw [toll_mul S] at h1
  have := mul_le_mul_of_nonneg_left h3 hS0
  linarith
/-- What `T` and the columns have left of a key of the list is one and the same part of what they began with. -/
lemma parts {ι j : Type*} [Fintype j] {e : ι → k → ℝ} {i : ℕ × H × A → ι} {E : ℕ → H → Matrix j k ℝ} {Z : Matrix j k ℝ} (K : Right (fun x : ℕ × H × A => φ x.1 x.2.1 x.2.2) e i) (M : Plain L bare φ β N h₀ T m) (hβ : 0 ≤ β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1) (E0 : E N h₀ = Z)
    (hE : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → E n (L.next h a o) = E (n + 1) h - β • vecMulVec (E (n + 1) h *ᵥ φ n h a) (φ n h a)) {n h} (hh : Some L N h₀ n h) (x : ι) : ∃ c : ℝ, 0 ≤ c ∧ c ≤ 1 ∧ T n h *ᵥ e x = c • e x ∧ E n h *ᵥ e x = c • (Z *ᵥ e x) := by
  induction hh with
  | start => exact ⟨1, one_pos.le, le_rfl, by rw [M.T0, one_mulVec, one_smul], by rw [E0, one_smul]⟩
  | next hh _ hp ih =>
    rename_i n h a o _
    obtain ⟨c, c0, c1, h1, h2⟩ := ih
    have kk : φ n h a = e (i (n, h, a)) := K.key (n, h, a)
    have hb := hf n h a
    rw [M.writeT _ _ _ _ hh hp, hE _ _ _ _ hh hp, less_key, less_row, kk]
    rw [kk] at hb
    by_cases hi : i (n, h, a) = x
    · rw [hi] at hb ⊢
      refine ⟨(1 - β * (e x ⬝ᵥ e x)) * c, mul_nonneg (by linarith) c0, ?_, ?_, ?_⟩
      · exact (mul_le_of_le_one_left c0 (by linarith [mul_nonneg hβ (dot_nonneg (e x))])).trans c1
      · rw [mulVec_sub, mulVec_smul, h1, smul_smul, ← sub_smul]; congr 1; ring
      · rw [mulVec_sub, mulVec_smul, h2, smul_smul, ← sub_smul]; congr 1; ring
    · rw [K.apart _ _ hi, mul_zero, zero_smul, sub_zero]; exact ⟨c, c0, c1, h1, h2⟩

lemma flat {a x : ℝ} (h0 : 0 ≤ a) (h1 : a ≤ 1) : Real.cosh ((1 - a) * x) * Real.exp (a / 2) ≤ Real.cosh x + 2 := by
  have cv : ∀ y : ℝ, Real.exp ((1 - a) * y) ≤ (1 - a) * Real.exp y + a := fun y => by
    have := convexOn_exp.2 (Set.mem_univ y) (Set.mem_univ 0) (by linarith : 0 ≤ 1 - a) h0 (by ring)
    simpa using this
  have h2 : Real.cosh ((1 - a) * x) ≤ (1 - a) * Real.cosh x + a := by
    have := cv x; have h := cv (-x)
    rw [mul_neg] at h
    rw [Real.cosh_eq, Real.cosh_eq]; linarith
  have h3 : Real.exp (a / 2) ≤ 1 + a := by
    have h4 := Real.add_one_le_exp (-(a / 2))
    have h5 := mul_le_mul_of_nonneg_right h4 (Real.exp_pos (a / 2)).le
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h5
    have h6 : (1 : ℝ) ≤ (-(a / 2) + 1) * (1 + a) := by nlinarith
    exact le_of_mul_le_mul_left (h5.trans h6) (by linarith : (0 : ℝ) < -(a / 2) + 1)
  have h4 := Real.cosh_pos x
  calc _ ≤ ((1 - a) * Real.cosh x + a) * (1 + a) := mul_le_mul h2 h3 (Real.exp_pos _).le (by have := mul_nonneg (by linarith : 0 ≤ 1 - a) h4.le; linarith)
    _ ≤ _ := by nlinarith [mul_nonneg (sq_nonneg a) h4.le]

/-- **Chance in the memory, at all keys of the list and at any time the agent picks.** `N Y √(β B) log (2 (K + 2 N))` over the life, for acts taken or not. -/
lemma luck_flat {ι : Type*} [Fintype ι] {e : ι → k → ℝ} {i : ℕ × H × A → ι} (K : Right (fun x : ℕ × H × A => φ x.1 x.2.1 x.2.2) e i) (M : Plain L bare φ β N h₀ T m) (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w)
    (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |φ n h a ⬝ᵥ w - shown L bare n h a o| ≤ Y) (hY0 : 0 < Y) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hB0 : 0 < B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hN : 0 < N) (τ : ℕ → H → A) :
    toll L π (fun n h => |φ n h (τ n h) ⬝ᵥ luck w T m (n + 1) h|) N h₀ ≤ N * (Y * √(β * B)) * Real.log (2 * (Fintype.card ι + 2 * N)) := by
  classical
  set κ := Y * √(β * B) with hκ
  have hκ0 : 0 < κ := mul_pos hY0 (Real.sqrt_pos.2 (mul_pos hβ hB0))
  have hκ2 : κ ^ 2 = Y ^ 2 * (β * B) := by rw [hκ, mul_pow, Real.sq_sqrt (by positivity)]
  have U := luck_write (w := w) M
  set F : ℕ → H → ℝ := fun n h => ∑ x, Real.cosh (e x ⬝ᵥ luck w T m n h / κ) with hF
  have step : ∀ n h a, Some L N h₀ (n + 1) h → ∑ o, L.p h a o * F n (L.next h a o) ≤ F (n + 1) h + 2 := fun n h a hh => by
    set u := luck w T m (n + 1) h with hu
    set x₀ := i (n, h, a) with hx₀
    have kk : φ n h a = e x₀ := K.key (n, h, a)
    set y : O → ℝ := fun o => φ n h a ⬝ᵥ w - shown L bare n h a o with hy
    set α := β * (e x₀ ⬝ᵥ e x₀) with hα
    have α0 : 0 ≤ α := mul_nonneg hβ.le (dot_nonneg _)
    have αB : α ≤ β * B := mul_le_mul_of_nonneg_left (kk ▸ hB n h a) hβ.le
    have val : ∀ x o, 0 < L.p h a o → e x ⬝ᵥ luck w T m n (L.next h a o) = if x = x₀ then (1 - α) * (e x₀ ⬝ᵥ u) + α * y o else e x ⬝ᵥ u := fun x o hp => by
      rw [U.write _ _ _ _ hh hp, dotProduct_add, dotProduct_smul, kk]
      split_ifs with hx
      · subst hx; rw [smul_eq_mul, ← hu, hα, hy]; simp only [kk]; ring
      · rw [K.apart _ _ hx, smul_zero, add_zero]
    have own : ∑ o, L.p h a o * Real.cosh (((1 - α) * (e x₀ ⬝ᵥ u) + α * y o) / κ) ≤ Real.cosh (e x₀ ⬝ᵥ u / κ) + 2 := by
      have bd : ∀ s : ℝ, s ^ 2 = (α / κ) ^ 2 → ∑ o, L.p h a o * Real.exp (s * y o) ≤ Real.exp (α / 2) := fun s hs => by
        refine (tame (L.nn h a) (L.one h a) (luck_mean hw n h a hh) hY0 (fun o hp => hY n h a o hh hp) s).trans (Real.exp_le_exp.2 ?_)
        rw [mul_pow, hs, div_pow, hκ2]
        have h1 : α * α ≤ α * (β * B) := mul_le_mul_of_nonneg_left αB α0
        have h2 : α ^ 2 / (Y ^ 2 * (β * B)) * Y ^ 2 = α * α / (β * B) := by field_simp
        rw [h2]
        have h3 : α * α / (β * B) ≤ α := (div_le_iff₀ (mul_pos hβ hB0)).2 h1
        linarith
      set c := (1 - α) * (e x₀ ⬝ᵥ u / κ) with hc
      have e1 : ∀ o, L.p h a o * Real.cosh (((1 - α) * (e x₀ ⬝ᵥ u) + α * y o) / κ) = Real.exp c / 2 * (L.p h a o * Real.exp (α / κ * y o)) + Real.exp (-c) / 2 * (L.p h a o * Real.exp (-(α / κ) * y o)) := fun o => by
        rw [show ((1 - α) * (e x₀ ⬝ᵥ u) + α * y o) / κ = c + α / κ * y o by rw [hc]; ring, Real.cosh_eq, neg_add, Real.exp_add, Real.exp_add, neg_mul]; ring
      simp only [e1, sum_add_distrib, ← mul_sum]
      have h1 := mul_le_mul_of_nonneg_left (bd (α / κ) rfl) (by positivity : 0 ≤ Real.exp c / 2)
      have h2 := mul_le_mul_of_nonneg_left (bd (-(α / κ)) (neg_sq _)) (by positivity : 0 ≤ Real.exp (-c) / 2)
      have h3 := flat (x := e x₀ ⬝ᵥ u / κ) α0 (αB.trans hβB)
      rw [← hc, Real.cosh_eq c] at h3
      linarith
    have sw : ∑ o, L.p h a o * F n (L.next h a o) = ∑ x, ∑ o, L.p h a o * Real.cosh ((if x = x₀ then (1 - α) * (e x₀ ⬝ᵥ u) + α * y o else e x ⬝ᵥ u) / κ) := by
      rw [sum_comm]
      refine sum_congr rfl fun o _ => ?_
      rcases (L.nn h a o).eq_or_lt with e' | e'
      · simp [← e']
      · rw [hF, mul_sum]; exact sum_congr rfl fun x _ => by rw [val x o e']
    rw [sw, hF]
    simp only
    rw [← add_sum_erase univ _ (mem_univ x₀), ← add_sum_erase univ (fun x => Real.cosh (e x ⬝ᵥ luck w T m (n + 1) h / κ)) (mem_univ x₀)]
    have rest : ∑ x ∈ univ.erase x₀, ∑ o, L.p h a o * Real.cosh ((if x = x₀ then (1 - α) * (e x₀ ⬝ᵥ u) + α * y o else e x ⬝ᵥ u) / κ) = ∑ x ∈ univ.erase x₀, Real.cosh (e x ⬝ᵥ u / κ) := sum_congr rfl fun x hx => by
      simp only [ite_eq_right (ne_of_mem_erase hx), one_mean]
    rw [rest]; simp only [ite_true]; linarith
  have grow : ∀ n h, Some L N h₀ n h → toll L π (fun n h => F (n + 1) h) n h ≤ n * (F n h + 2 * n) := fun n => by
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 := step n h (π n h) hh
      have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => F (n + 1) h) n (L.next h (π n h) o) ≤ n * ∑ o, L.p h (π n h) o * F n (L.next h (π n h) o) + n * (2 * n) := by
        rw [← one_mean (L := L) h (π n h) (n * (2 * (n : ℝ))), mul_sum, ← sum_add_distrib]
        refine sum_le_sum fun o _ => ?_
        rcases (L.nn h (π n h) o).eq_or_lt with e' | e'
        · rw [← e']; simp
        · have := mul_le_mul_of_nonneg_left (ih _ (hh.next trivial e')) e'.le
          linarith
      have h3 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) n)
      rw [toll]; push_cast; linarith [Nat.cast_nonneg (α := ℝ) n]
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set c : ℝ := 2 * (Fintype.card ι + 2 * N) with hc
  have hc0 : 0 < c := by positivity
  have h1 := grow N h₀ .start
  have h2 : F N h₀ = Fintype.card ι := by
    simp only [hF, show luck w T m N h₀ = 0 from U.init, dotProduct_zero, zero_div, Real.cosh_zero, sum_const, card_univ, nsmul_eq_mul, mul_one]
  rw [h2] at h1
  have h3 : toll L π (fun n h => |φ n h (τ n h) ⬝ᵥ luck w T m (n + 1) h|) N h₀ ≤ toll L π (fun n h => κ * (Real.log c - 1) + κ * (2 / c) * F (n + 1) h) N h₀ := by
    refine toll_le (fun n h _ => ?_) N h₀ .start
    rw [show φ n h (τ n h) = e (i (n, h, τ n h)) from K.key (n, h, τ n h)]
    set x := i (n, h, τ n h)
    set ν := e x ⬝ᵥ luck w T m (n + 1) h with hν
    have a1 : Real.exp (|ν| / κ) ≤ 2 * F (n + 1) h := by
      have b1 : Real.cosh (ν / κ) ≤ F (n + 1) h := single_le_sum (f := fun x => Real.cosh (e x ⬝ᵥ luck w T m (n + 1) h / κ)) (fun _ _ => (Real.cosh_pos _).le) (mem_univ x)
      have b2 : |ν| / κ = |ν / κ| := by rw [abs_div, abs_of_pos hκ0]
      rw [← Real.cosh_abs, ← b2, Real.cosh_eq] at b1
      linarith [Real.exp_pos (-(|ν| / κ))]
    have a2 := Real.add_one_le_exp (|ν| / κ - Real.log c)
    rw [Real.exp_sub, Real.exp_log hc0] at a2
    have a3 := div_le_div_of_nonneg_right a1 hc0.le
    have a4 : |ν| / κ ≤ Real.log c - 1 + 2 * F (n + 1) h / c := by linarith
    have a5 := mul_le_mul_of_nonneg_left a4 hκ0.le
    rw [mul_div_cancel₀ _ hκ0.ne'] at a5
    refine a5.trans (le_of_eq ?_); ring
  rw [toll_add, toll_const, toll_mul] at h3
  have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ κ * (2 / c))
  have h5 : κ * (2 / c) * (N * (Fintype.card ι + 2 * N)) = κ * N := by rw [hc]; field_simp
  rw [h5] at h4; linarith
lemma rows_spent {j : Type*} [Fintype j] {E : ℕ → H → Matrix j k ℝ} (hβ : 0 ≤ β) (hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1) (hE : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → E n (L.next h a o) = E (n + 1) h - β • vecMulVec (E (n + 1) h *ᵥ φ n h a) (φ n h a)) : ∀ n h, Some L N h₀ n h →
    toll L π (fun n h => β * (E (n + 1) h *ᵥ φ n h (π n h) ⬝ᵥ E (n + 1) h *ᵥ φ n h (π n h))) n h ≤ size (E n h)
  | 0, h, _ => size_nonneg _
  | n + 1, h, hh => by
    have h1 := size_step (E (n + 1) h) (φ n h (π n h)) hβ (hf n h (π n h))
    have h2 : ∑ o, L.p h (π n h) o * toll L π (fun n h => β * (E (n + 1) h *ᵥ φ n h (π n h) ⬝ᵥ E (n + 1) h *ᵥ φ n h (π n h))) n (L.next h (π n h) o) ≤ size (E (n + 1) h - β • vecMulVec (E (n + 1) h *ᵥ φ n h (π n h)) (φ n h (π n h))) := by
      rw [← one_mean (L := L) h (π n h) (size _)]
      refine sum_le_sum fun o _ => ?_
      rcases (L.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · have := rows_spent hβ hf hE n _ (hh.next trivial e)
        rw [hE _ _ _ _ hh e] at this
        exact mul_le_mul_of_nonneg_left this e.le
    rw [toll]; linarith

open Classical in
/-- **One draw of the columns, with chance**, keys at right angles. If the columns saw every key at the start the doubt read off them holds for the whole life; if not, the whole may be lost. -/
theorem keen_columns {ι j : Type*} [Fintype ι] [Fintype j] {e : ι → k → ℝ} {i : ℕ × H × A → ι} {E : ℕ → H → Matrix j k ℝ} {Z : Matrix j k ℝ} (K : Right (fun x : ℕ × H × A => φ x.1 x.2.1 x.2.2) e i) (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g))
    (hK : Keen (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun n h a => √2 * S * √(E (n + 1) h *ᵥ φ n h a ⬝ᵥ E (n + 1) h *ᵥ φ n h a)) π) (M : Plain L bare φ β N h₀ T m) (E0 : E N h₀ = Z)
    (hE : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → E n (L.next h a o) = E (n + 1) h - β • vecMulVec (E (n + 1) h *ᵥ φ n h a) (φ n h a)) (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w)
    (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |φ n h a ⬝ᵥ w - shown L bare n h a o| ≤ Y) (hY0 : 0 < Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ n h a, φ n h a ⬝ᵥ φ n h a ≤ B) (hB0 : 0 < B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hN : 0 < N) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ √2 * S * √(N * (size Z / β)) + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β)) + N * (Y * √(β * B)) * Real.log (2 * (Fintype.card ι + 2 * N)) + N * (S * √B) * (if Sees Z e then 0 else 1) := by
  have hf : ∀ n h a, β * (φ n h a ⬝ᵥ φ n h a) ≤ 1 := fun n h a => (mul_le_mul_of_nonneg_left (hB n h a) hβ.le).trans hβB
  have h1 := keen_split C ht hK M hw hY hS hB hB0.le hβ hβB σ
  have h2 := rows_spent (π := π) hβ.le hf hE N h₀ .start
  rw [toll_mul, E0, ← le_div_iff₀' hβ] at h2
  have h3 := toll_root (L := L) (π := π) (N := N) (h₀ := h₀) (fun n h _ => dot_nonneg (E (n + 1) h *ᵥ φ n h (π n h))) h2 (div_nonneg (size_nonneg _) hβ.le)
  have h4 := luck_flat (π := π) K M hw hY hY0 hB hB0 hβ hβB hN (fun _ h => t (b h))
  have hss : (√2 * S) ^ 2 = 2 * S ^ 2 := by rw [mul_pow, Real.sq_sqrt two_pos.le]
  have h5 : toll L π (fun n h => max 0 (|T (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ w| - √2 * S * √(E (n + 1) h *ᵥ φ n h (t (b h)) ⬝ᵥ E (n + 1) h *ᵥ φ n h (t (b h))))) N h₀ ≤ N * (S * √B * (if Sees Z e then 0 else 1)) := by
    rw [← toll_const (L := L) (π := π) (S * √B * (if Sees Z e then 0 else 1)) N h₀]
    refine toll_le (fun n h hh => ?_) N h₀ .start
    obtain ⟨c, c0, c1, e1, e2⟩ := parts K M hβ.le hf E0 hE (some_way hh) (i (n, h, t (b h)))
    have kk : φ n h (t (b h)) = e (i (n, h, t (b h))) := K.key (n, h, t (b h))
    have hBx := hB n h (t (b h))
    rw [kk] at hBx ⊢
    set f := e (i (n, h, t (b h))) with hfd
    rw [e1, e2]
    split_ifs with hZ
    · rw [mul_zero]
      refine max_le le_rfl (sub_nonpos.2 (abs_le_of_sq_le_sq ?_ (by positivity)))
      rw [mul_pow (√2 * S), Real.sq_sqrt (dot_nonneg _), hss, smul_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, smul_eq_mul, mul_pow]
      have h3 := (sq_dot f w).trans (mul_le_mul (hZ (i (n, h, t (b h)))) hS (dot_nonneg _) (mul_nonneg two_pos.le (dot_nonneg _)))
      have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg c)
      linarith
    · rw [mul_one]
      have a1 : |c • f ⬝ᵥ w| ≤ S * √B := by
        rw [smul_dotProduct, smul_eq_mul, abs_mul, abs_of_nonneg c0]
        refine (mul_le_of_le_one_left (abs_nonneg _) c1).trans (abs_le_of_sq_le_sq ?_ (by positivity))
        rw [mul_pow, Real.sq_sqrt hB0.le, mul_comm (S ^ 2)]
        exact (sq_dot f w).trans (mul_le_mul hBx hS (dot_nonneg _) hB0.le)
      refine max_le (by positivity) ?_
      have : 0 ≤ √2 * S * √((c • Z *ᵥ f) ⬝ᵥ (c • Z *ᵥ f)) := by positivity
      linarith
  rw [toll_mul (√2 * S)] at h1
  have h6 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ √2 * S)
  linarith
end Keener

/-! ### The agent itself -/

section Whole
variable {G X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {k j ι : Type*} [Fintype k] [Fintype j] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {S B Y β : ℝ} {N : ℕ} {g₀ : G}

/-- Acts don't move the place. -/
def Still (Q : Map G A X) : Prop := ∀ g a a' (f : G → ℝ), ∑ x, Q.c g a x * f (Q.go g a x) = ∑ x, Q.c g a' x * f (Q.go g a' x)

/-- **All that is on the record**: the place, the memory, the columns. One write for both; the memory is told the pay, the columns nought. -/
noncomputable def cheap (W : World Q O) (φ : G → A → k → ℝ) (β : ℝ) : Life (G × (k → ℝ) × Matrix j k ℝ) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, h.2.1 + (β * (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1)) • φ h.1 a, h.2.2 - β • vecMulVec (h.2.2 *ᵥ φ h.1 a) (φ h.1 a))
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

lemma glance_ex (φ : G → A → k → ℝ) (κ : ℝ) (h : G × (k → ℝ) × Matrix j k ℝ) : ∃ a, ∀ a', φ h.1 a' ⬝ᵥ h.2.1 + κ * √(h.2.2 *ᵥ φ h.1 a' ⬝ᵥ h.2.2 *ᵥ φ h.1 a') ≤ φ h.1 a ⬝ᵥ h.2.1 + κ * √(h.2.2 *ᵥ φ h.1 a ⬝ᵥ h.2.2 *ᵥ φ h.1 a) :=
  Finite.exists_max fun a => φ h.1 a ⬝ᵥ h.2.1 + κ * √(h.2.2 *ᵥ φ h.1 a ⬝ᵥ h.2.2 *ᵥ φ h.1 a)

/-- **The agent**: the act whose forecast pay and doubt come to most. It is told the keys and `κ`, no world, no matrix and no moves. -/
noncomputable def glance (φ : G → A → k → ℝ) (κ : ℝ) (h : G × (k → ℝ) × Matrix j k ℝ) : A := (glance_ex φ κ h).choose

variable [DecidableEq k]

/-- The same life with `T` written beside, for the proof. The agent doesn't see it. -/
noncomputable def eyed (W : World Q O) (φ : G → A → k → ℝ) (β : ℝ) : Life ((G × (k → ℝ) × Matrix j k ℝ) × Matrix k k ℝ) A O where
  p h := W.p h.1.1
  pay h := W.pay h.1.1
  next h a o := ((cheap W φ β).next h.1 a o, h.2 - β • vecMulVec (h.2 *ᵥ φ h.1.1 a) (φ h.1.1 a))
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

lemma eyed_earn (π : G × (k → ℝ) × Matrix j k ℝ → A) : ∀ n h, earn (eyed W φ β) (fun _ h => π h.1) n h = earn (cheap W φ β) (fun _ h => π h) n h.1
  | 0, _ => rfl
  | n + 1, h => by
    rw [earn, earn]
    refine sum_congr rfl fun o _ => ?_
    rw [eyed_earn π n]; rfl

lemma still_plan {t : G → A} (hQ : Still Q) (ht : ∀ g a, W.r g a ≤ W.r g (t g)) : ∀ n h, plan Q W.r n h.1.1 ≤ earn (eyed (j := j) W φ β) (fun _ h => t h.1.1) n h
  | 0, _ => le_rfl
  | n + 1, h => by
    rw [plan_pick, hQ _ _ (t h.1.1), ← W.moves, earn]
    have h1 := ht h.1.1 (pick Q W.r n h.1.1)
    have h2 : ∑ o, W.p h.1.1 (t h.1.1) o * plan Q W.r n (W.come h.1.1 (t h.1.1) o) ≤ ∑ o, W.p h.1.1 (t h.1.1) o * earn (eyed (j := j) W φ β) (fun _ h => t h.1.1) n ((eyed W φ β).next h (t h.1.1) o) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (still_plan hQ ht n ((eyed W φ β).next h (t h.1.1) o)) (W.nn _ _ _)
    have h3 : W.r h.1.1 (t h.1.1) + ∑ o, W.p h.1.1 (t h.1.1) o * earn (eyed (j := j) W φ β) (fun _ h => t h.1.1) n ((eyed W φ β).next h (t h.1.1) o) = ∑ o, (eyed W φ β).p h (t h.1.1) o * ((eyed W φ β).pay h (t h.1.1) o + earn (eyed (j := j) W φ β) (fun _ h => t h.1.1) n ((eyed W φ β).next h (t h.1.1) o)) := by
      rw [World.r, ← sum_add_distrib]; exact sum_congr rfl fun o _ => (mul_add _ _ _).symm
    linarith

lemma neg_outer {i : Type*} [Fintype i] (Q : Matrix i k ℝ) (f : k → ℝ) : vecMulVec (Q *ᵥ -f) (-f) = vecMulVec (Q *ᵥ f) f := by rw [mulVec_neg]; ext; simp [vecMulVec_apply]

open Classical in
/-- One draw. -/
lemma cheap_one [Fintype ι] {e : ι → k → ℝ} {at' : G × A → ι} (Z : Matrix j k ℝ) (hQ : Still Q) (K : Right (fun x : G × A => φ x.1 x.2) e at') (hw : ∀ g a, W.r g a = φ g a ⬝ᵥ w) (hY : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hY0 : 0 < Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S)
    (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 < B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hN : 0 < N) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (cheap W φ β) (fun _ => glance φ (√2 * S)) N (g₀, 0, Z) ≤ √2 * S * √(N * (size Z / β)) + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β)) + N * (Y * √(β * B)) * Real.log (2 * (Fintype.card ι + 2 * N)) + N * (S * √B) * (if Sees Z e then 0 else 1) := by
  choose t ht using fun g => Finite.exists_max (W.r g)
  have pr : ∀ n h a, price (eyed (j := j) W φ β) bare n h a = -φ h.1.1 a ⬝ᵥ w := fun n h a => by
    rw [neg_dotProduct, ← hw]; simp only [price, add_zero, zero_sub]; rfl
  have sh : ∀ n h a o, shown (eyed (j := j) W φ β) bare n h a o = -W.pay h.1.1 a o := fun n h a o => by simp [shown, eyed]
  have K' : Right (fun x : ℕ × ((G × (k → ℝ) × Matrix j k ℝ) × Matrix k k ℝ) × A => -φ x.2.1.1.1 x.2.2) (fun i => -e i) (fun x => at' (x.2.1.1.1, x.2.2)) :=
    ⟨fun x => congrArg _ (K.key (x.2.1.1.1, x.2.2)), fun x y hxy => by rw [neg_dotProduct_neg, K.apart x y hxy]⟩
  have Cm : Calm (eyed (j := j) W φ β) (fun h => h.1.1) W.r := ⟨fun _ _ => rfl, fun h h' a a' f hh => by
    change ∑ o, W.p h.1.1 a o * f (W.come h.1.1 a o) = ∑ o, W.p h'.1.1 a' o * f (W.come h'.1.1 a' o)
    rw [W.moves, W.moves, hh]; exact hQ _ _ _ f⟩
  have key := keen_columns (L := eyed (j := j) W φ β) (b := fun h => h.1.1) (r := W.r) (t := t) (π := fun _ h => glance φ (√2 * S) h.1) (N := N) (h₀ := ((g₀, 0, Z), 1)) (φ := fun _ h a => -φ h.1.1 a) (T := fun _ h => h.2) (m := fun _ h => h.1.2.1) (w := w) (β := β) (S := S) (B := B) (Y := Y) (E := fun _ h => h.1.2.2) (Z := Z)
    K' Cm ht (fun n h a => by
      have := (glance_ex φ (√2 * S) h.1).choose_spec a
      simp only [mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]
      change _ ≤ φ h.1.1 (glance φ (√2 * S) h.1) ⬝ᵥ h.1.2.1 + _ at this
      change -(φ h.1.1 (glance φ (√2 * S) h.1) ⬝ᵥ h.1.2.1) - √2 * S * √(h.1.2.2 *ᵥ φ h.1.1 (glance φ (√2 * S) h.1) ⬝ᵥ h.1.2.2 *ᵥ φ h.1.1 (glance φ (√2 * S) h.1)) ≤ _
      have e' : √2 * S * √(h.1.2.2 *ᵥ φ h.1.1 (glance φ (√2 * S) h.1) ⬝ᵥ h.1.2.2 *ᵥ φ h.1.1 (glance φ (√2 * S) h.1)) = √2 * S * √(h.1.2.2 *ᵥ φ h.1.1 (glance_ex φ (√2 * S) h.1).choose ⬝ᵥ h.1.2.2 *ᵥ φ h.1.1 (glance_ex φ (√2 * S) h.1).choose) := rfl
      rw [e']; linarith)
    ⟨rfl, rfl, fun n h a o _ _ => by rw [neg_outer]; rfl, fun n h a o _ _ => by
      rw [sh]; change h.1.2.1 + (β * (W.pay h.1.1 a o - φ h.1.1 a ⬝ᵥ h.1.2.1)) • φ h.1.1 a = _
      rw [neg_dotProduct, smul_neg, ← neg_smul]; congr 2; ring⟩ rfl
    (fun n h a o _ _ => by rw [neg_outer]; rfl) (fun n h a _ => pr n h a) (fun n h a o _ hp => by rw [sh, neg_dotProduct, ← hw, sub_neg_eq_add, neg_add_eq_sub]; exact hY _ _ _ hp) hY0 hS hS0
    (fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _) hB0 hβ hβB hN (fun _ h => t h.1.1)
  have h1 := eyed_earn (W := W) (φ := φ) (β := β) (glance φ (√2 * S)) N ((g₀, 0, Z), 1)
  have h2 := still_plan (W := W) (φ := φ) (β := β) hQ ht N ((g₀, (0 : k → ℝ), Z), (1 : Matrix k k ℝ))
  have h3 := C.top σ N x₀
  rw [hx] at h3
  have h4 : Sees Z (fun i => -e i) ↔ Sees Z e := by simp only [Sees, mulVec_neg, neg_dotProduct_neg]
  rw [h1] at key; simp only [h4] at key h2
  linarith

/-- **A doubt as cheap as the memory, with chance.** The agent is `glance`: a memory by the plain write, `r` columns by the same write told nought, the act that has most of forecast and doubt. Where acts don't move the place and the keys are out of a list of `K` at right angles, in the mean over the columns, and against any agent, told the world and the draw or not: `√(2 Λ) S √(N / β)` for the start, `N Y √(β B)` times a logarithm for chance, and `K e^(-r/24)` of the whole. `N^(3/4)` at `β ~ 1 / √N`. -/
theorem cheap_life [DecidableEq j] [Nonempty j] [Fintype ι] {Ω : Type*} [Fintype Ω] {ρ : Ω → ℝ} {z : Ω → k → ℝ} {Λ : ℝ} (F : Fair ρ z) (hz : ∀ i, z i ⬝ᵥ z i ≤ Λ) {e : ι → k → ℝ} {at' : G × A → ι} (hQ : Still Q) (K : Right (fun x : G × A => φ x.1 x.2) e at')
    (hw : ∀ g a, W.r g a = φ g a ⬝ᵥ w) (hY : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hY0 : 0 < Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 < B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hN : 0 < N)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : (j → Ω) → ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    ∑ ω : j → Ω, draw ρ ω * (earn L (σ ω) N x₀ - earn (cheap W φ β) (fun _ => glance φ (√2 * S)) N (g₀, 0, cols z ω)) ≤
      √2 * S * √(N * (Λ / β)) + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β)) + N * (Y * √(β * B)) * Real.log (2 * (Fintype.card ι + 2 * N)) + N * (S * √B) * (Fintype.card ι * Real.exp (-(Fintype.card j / 24))) := by
  classical
  set X := √2 * S * √(N * (Λ / β)) + √(N * ((S ^ 2 + N * (β ^ 2 * Y ^ 2 * B)) / β)) + N * (Y * √(β * B)) * Real.log (2 * (Fintype.card ι + 2 * N)) with hX
  have pt : ∀ ω : j → Ω, earn L (σ ω) N x₀ - earn (cheap W φ β) (fun _ => glance φ (√2 * S)) N (g₀, 0, cols z ω) ≤ X + N * (S * √B) * (if ∃ i, 2 * (cols z ω *ᵥ e i ⬝ᵥ cols z ω *ᵥ e i) < e i ⬝ᵥ e i then 1 else 0) := fun ω => by
    have h1 := cheap_one (cols z ω) hQ K hw hY hY0 hS hS0 hB hB0 hβ hβB hN C (σ ω) hx
    have h2 : (if Sees (cols z ω) e then (0 : ℝ) else 1) = if ∃ i, 2 * (cols z ω *ᵥ e i ⬝ᵥ cols z ω *ᵥ e i) < e i ⬝ᵥ e i then 1 else 0 := by
      by_cases hg : Sees (cols z ω) e
      · rw [ite_eq_left hg, ite_eq_right (by push Not; exact hg)]
      · rw [ite_eq_right hg, ite_eq_left (by unfold Sees at hg; push Not at hg; exact hg)]
    have h3 : √2 * S * √(N * (size (cols z ω) / β)) ≤ √2 * S * √(N * (Λ / β)) := by
      have := cols_size hz ω
      gcongr
    rw [h2] at h1; linarith
  calc _ ≤ ∑ ω : j → Ω, (draw ρ ω * X + N * (S * √B) * (draw ρ ω * (if ∃ i, 2 * (cols z ω *ᵥ e i ⬝ᵥ cols z ω *ᵥ e i) < e i ⬝ᵥ e i then 1 else 0))) := sum_le_sum fun ω _ => by
        have := mul_le_mul_of_nonneg_left (pt ω) (draw_nonneg F.nn ω); linarith
    _ ≤ _ := by
        rw [sum_add_distrib, ← sum_mul, draw_one F.one, one_mul, ← mul_sum]
        exact add_le_add_right (mul_le_mul_of_nonneg_left (listed F e) (by positivity)) _
end Whole


/-! ### Between the plain write and the filter: a step set by the columns -/

section Between
variable {G k : Type*} [Fintype k] {L : Life H A O} {b : H → G} {r : G → A → ℝ} {t : G → A} {π : ℕ → H → A} {N : ℕ} {h₀ : H} {S B Y v ζ : ℝ}

/-- `one_life`'s bound for an agent on the record, where acts don't move the place. -/
theorem keen_filter [DecidableEq k] [Nonempty k] {φ : ℕ → H → A → k → ℝ} {P : ℕ → H → Matrix k k ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ} (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (M : Memory L bare φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (R : Reads L bare φ N h₀ w ζ Y S B)
    (hK : Keen (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (doubt (far k ζ Y S B v N) φ P) π) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ √(far k ζ Y S B v N * B) * (2 * (nats k B v N / Real.log 2) + 1) + 2 * √(N * (far k ζ Y S B v N * v) * (nats k B v N / Real.log 2)) + 2 * N * ζ := by
  have h1 := keen_bound (N := N) (h₀ := h₀) C ht hK (fun n h a hh => M.near hv hY hζ hN hB0 R hh a) σ
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hEc : 4 * Y ^ 2 / v ≤ far k ζ Y S B v N := by
    have : 0 ≤ S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v := by positivity
    have e : far k ζ Y S B v N = S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v + 4 * Y ^ 2 / v := by rw [far]; ring
    linarith
  set E := far k ζ Y S B v N with hE
  set J := nats k B v N / Real.log 2 with hJd
  have hJ0 : 0 ≤ J := by positivity
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hEc
  have hrE : 0 < √E := Real.sqrt_pos.2 hE0
  have ht : toll L π (fun n h => ζ + √B / (2 * √E) * (4 * Y ^ 2 / v / N) * Real.exp (stake P m w ζ Y S v N (n + 1) h)) N h₀ ≤ N * ζ + √E * √B / 2 := by
    rw [toll_add, toll_const, toll_mul]
    have h2 := stakes (τ := π) M hv hY hζ R N h₀ .start
    have h3 : Real.exp (stake P m w ζ Y S v N N h₀) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [stake, M.P0, M.m0, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 R.weight))
    have h4 := h2.trans (mul_le_mul_of_nonneg_left h3 hN'.le)
    have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ √B / (2 * √E) * (4 * Y ^ 2 / v / N))
    have h6 : √B / (2 * √E) * (4 * Y ^ 2 / v / N) * (N * 1) = √B / (2 * √E) * (4 * Y ^ 2 / v) := by field_simp
    have h7 := mul_le_mul_of_nonneg_left hEc (by positivity : 0 ≤ √B / (2 * √E))
    have h8 : √B / (2 * √E) * E = √E * √B / 2 := by
      nth_rw 2 [← Real.sq_sqrt hE0.le]; field_simp
    linarith
  have hw := mul_le_mul_of_nonneg_left (M.widths (π := π) hv hB0 R.key) hrE.le
  have hq : toll L π (fun n h => doubt E φ P n h (π n h)) N h₀ = √E * toll L π (fun n h => √(φ n h (π n h) ⬝ᵥ P (n + 1) h *ᵥ φ n h (π n h))) N h₀ := toll_mul _ _ _
  have e1 : √E * √(N * (v * J)) = √(N * (E * v) * J) := by rw [← Real.sqrt_mul hE0.le]; congr 1; ring
  have e2 : √(E * B) = √E * √B := Real.sqrt_mul hE0.le _
  rw [mul_add, ← hJd, e1] at hw
  rw [hq] at h1
  rw [e2]
  linarith

/-- What `w` has along keys at right angles is no more than all of it. -/
lemma along {ι : Type*} [Fintype ι] {e : ι → k → ℝ} (hr : ∀ x y, x ≠ y → e x ⬝ᵥ e y = 0) (h0 : ∀ x, 0 < e x ⬝ᵥ e x) (w : k → ℝ) : ∑ x, (e x ⬝ᵥ w) ^ 2 / (e x ⬝ᵥ e x) ≤ w ⬝ᵥ w := by
  classical
  set c : ι → ℝ := fun x => (e x ⬝ᵥ w) / (e x ⬝ᵥ e x)
  set s : k → ℝ := ∑ x, c x • e x
  have h1 : ∀ y, s ⬝ᵥ y = ∑ x, c x * (e x ⬝ᵥ y) := fun y => by simp only [s, sum_dotProduct, smul_dotProduct, smul_eq_mul]
  have h2 : ∀ x, e x ⬝ᵥ s = e x ⬝ᵥ w := fun x => by
    rw [dotProduct_comm, h1, sum_eq_single x (fun y _ hy => by rw [hr y x hy, mul_zero]) (fun h => absurd (mem_univ x) h)]
    exact div_mul_cancel₀ _ (h0 x).ne'
  have h3 : s ⬝ᵥ w = ∑ x, (e x ⬝ᵥ w) ^ 2 / (e x ⬝ᵥ e x) := by rw [h1]; exact sum_congr rfl fun x _ => by simp only [c]; ring
  have h4 : s ⬝ᵥ s = s ⬝ᵥ w := by rw [h1, h1]; exact sum_congr rfl fun x _ => by rw [h2]
  have h5 := dot_nonneg (w - s)
  rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, h4, dotProduct_comm w s, h3] at h5
  linarith

/-- **A write between the two, without a matrix.** The columns set their own step and the memory's: with `ρ = 2 S² |E φ|²`, what they read at the key, the memory goes `ρ / (v + ρ)` of the way to what was shown, and the columns lose the part `1 - √(v / (v + ρ))`. For keys at right angles that the columns saw at the start, this IS the filter over one number for each key, with a prior that is off by what the columns read at the start. So `√N` and logarithms. -/
theorem between {ι j : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι] [Fintype j] {φ : ℕ → H → A → k → ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ} {e : ι → k → ℝ} {i : ℕ × H × A → ι} {E : ℕ → H → Matrix j k ℝ} {Z : Matrix j k ℝ} (K : Right (fun x : ℕ × H × A => φ x.1 x.2.1 x.2.2) e i) (h0 : ∀ x, 0 < e x ⬝ᵥ e x) (hZ : Sees Z e)
    (C : Calm L b r) (ht : ∀ g a, r g a ≤ r g (t g)) (E0 : E N h₀ = Z) (m0 : m N h₀ = 0)
    (hE : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → E n (L.next h a o) = E (n + 1) h - ((1 - √(v / (v + 2 * S ^ 2 * (E (n + 1) h *ᵥ φ n h a ⬝ᵥ E (n + 1) h *ᵥ φ n h a)))) / (φ n h a ⬝ᵥ φ n h a)) • vecMulVec (E (n + 1) h *ᵥ φ n h a) (φ n h a))
    (hm : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → m n (L.next h a o) = m (n + 1) h + (2 * S ^ 2 * (E (n + 1) h *ᵥ φ n h a ⬝ᵥ E (n + 1) h *ᵥ φ n h a) / (v + 2 * S ^ 2 * (E (n + 1) h *ᵥ φ n h a ⬝ᵥ E (n + 1) h *ᵥ φ n h a)) / (φ n h a ⬝ᵥ φ n h a) * (shown L bare n h a o - φ n h a ⬝ᵥ m (n + 1) h)) • φ n h a)
    (hw : ∀ n h a, Some L N h₀ (n + 1) h → price L bare n h a = φ n h a ⬝ᵥ w) (hY : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → |shown L bare n h a o - φ n h a ⬝ᵥ w| ≤ Y) (hY0 : 0 < Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 < S) (hB : ∀ x, 2 * S ^ 2 * (Z *ᵥ e x ⬝ᵥ Z *ᵥ e x) ≤ B) (hv : 0 < v) (hN : 0 < N)
    (hK : Keen (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) (fun n h a => √(far ι 0 Y 1 B v N) * √(2 * S ^ 2 * (E (n + 1) h *ᵥ φ n h a ⬝ᵥ E (n + 1) h *ᵥ φ n h a))) π) (σ : ℕ → H → A) :
    earn L σ N h₀ - earn L π N h₀ ≤ √(far ι 0 Y 1 B v N * B) * (2 * (nats ι B v N / Real.log 2) + 1) + 2 * √(N * (far ι 0 Y 1 B v N * v) * (nats ι B v N / Real.log 2)) := by
  set ρ : ℕ → H → ι → ℝ := fun n h x => 2 * S ^ 2 * (E n h *ᵥ e x ⬝ᵥ E n h *ᵥ e x) with hρ
  set c : ι → ℝ := fun x => √(2 * S ^ 2 * (Z *ᵥ e x ⬝ᵥ Z *ᵥ e x)) with hc
  have ρ0 : ∀ n h x, 0 ≤ ρ n h x := fun n h x => mul_nonneg (by positivity) (dot_nonneg _)
  have cc : ∀ x, c x ^ 2 = 2 * S ^ 2 * (Z *ᵥ e x ⬝ᵥ Z *ᵥ e x) := fun x => Real.sq_sqrt (mul_nonneg (by positivity) (dot_nonneg _))
  have cb : ∀ x, S ^ 2 * (e x ⬝ᵥ e x) ≤ c x ^ 2 := fun x => by rw [cc]; have := mul_le_mul_of_nonneg_left (hZ x) (sq_nonneg S); linarith
  have c0 : ∀ x, 0 < c x := fun x => lt_of_le_of_ne (Real.sqrt_nonneg _) fun h => by have := cb x; rw [← h] at this; have := mul_pos (pow_pos hS0 2) (h0 x); linarith
  have kk : ∀ n h a, φ n h a = e (i (n, h, a)) := fun n h a => K.key (n, h, a)
  have stE : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → ∀ x, ρ n (L.next h a o) x = if x = i (n, h, a) then v * ρ (n + 1) h x / (v + ρ (n + 1) h x) else ρ (n + 1) h x := fun n h a o hh hp x => by
    simp only [hρ]
    rw [hE _ _ _ _ hh hp, less_row, kk]
    by_cases hx : x = i (n, h, a)
    · subst hx
      rw [ite_eq_left rfl]
      set f := e (i (n, h, a))
      set R := 2 * S ^ 2 * (E (n + 1) h *ᵥ f ⬝ᵥ E (n + 1) h *ᵥ f) with hR
      have hR0 : 0 ≤ R := mul_nonneg (by positivity) (dot_nonneg _)
      rw [div_mul_cancel₀ _ (h0 _).ne', mulVec_sub, mulVec_smul, show E (n + 1) h *ᵥ f - (1 - √(v / (v + R))) • E (n + 1) h *ᵥ f = √(v / (v + R)) • E (n + 1) h *ᵥ f by rw [sub_smul, one_smul]; abel]
      rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc (√_), Real.mul_self_sqrt (by positivity), show 2 * S ^ 2 * (v / (v + R) * (E (n + 1) h *ᵥ f ⬝ᵥ E (n + 1) h *ᵥ f)) = v / (v + R) * R by rw [hR]; ring]
      ring
    · rw [ite_eq_right hx, K.apart _ _ (Ne.symm hx), mul_zero, zero_smul, sub_zero]
  have stm : ∀ n h a o, Some L N h₀ (n + 1) h → 0 < L.p h a o → ∀ x, e x ⬝ᵥ m n (L.next h a o) = if x = i (n, h, a) then e x ⬝ᵥ m (n + 1) h + ρ (n + 1) h x / (v + ρ (n + 1) h x) * (shown L bare n h a o - e x ⬝ᵥ m (n + 1) h) else e x ⬝ᵥ m (n + 1) h := fun n h a o hh hp x => by
    simp only [hρ]
    rw [hm _ _ _ _ hh hp, dotProduct_add, dotProduct_smul, kk]
    by_cases hx : x = i (n, h, a)
    · subst hx
      rw [ite_eq_left rfl, smul_eq_mul]
      have := (h0 (i (n, h, a))).ne'
      field_simp
    · rw [ite_eq_right hx, K.apart _ _ hx, smul_zero, add_zero]
  -- the filter over one number for each key
  set ψ : ℕ → H → A → ι → ℝ := fun n h a => Pi.single (i (n, h, a)) (c (i (n, h, a))) with hψ
  set P : ℕ → H → Matrix ι ι ℝ := fun n h => Matrix.diagonal fun x => ρ n h x / c x ^ 2 with hP
  set μ : ℕ → H → ι → ℝ := fun n h x => (e x ⬝ᵥ m n h) / c x with hμ
  set u : ι → ℝ := fun x => (e x ⬝ᵥ w) / c x with hu
  have rd : ∀ n h a (y : k → ℝ), ψ n h a ⬝ᵥ (fun x => (e x ⬝ᵥ y) / c x) = φ n h a ⬝ᵥ y := fun n h a y => by
    rw [hψ, single_dotProduct, kk]; exact mul_div_cancel₀ _ (c0 _).ne'
  have fm : ∀ n h a, P (n + 1) h *ᵥ ψ n h a = Pi.single (i (n, h, a)) (ρ (n + 1) h (i (n, h, a)) / c (i (n, h, a))) := fun n h a => by
    rw [hP, hψ, Matrix.diagonal_mulVec_single]; congr 1; have := (c0 (i (n, h, a))).ne'; field_simp
  have wd : ∀ n h a, ψ n h a ⬝ᵥ P (n + 1) h *ᵥ ψ n h a = ρ (n + 1) h (i (n, h, a)) := fun n h a => by
    rw [fm, hψ, single_dotProduct, Pi.single_eq_same]; exact mul_div_cancel₀ _ (c0 _).ne'
  have gn : ∀ n h a, Belief.gain v (P (n + 1) h) (ψ n h a) = Pi.single (i (n, h, a)) (ρ (n + 1) h (i (n, h, a)) / c (i (n, h, a)) / (v + ρ (n + 1) h (i (n, h, a)))) := fun n h a => by
    rw [Belief.gain, Belief.spread, wd, fm, ← Pi.single_smul', smul_eq_mul]; congr 1; ring
  have Mm : Memory L bare ψ v N h₀ P μ := by
    refine ⟨?_, ?_, fun n h a o hh hp => ?_, fun n h a o hh hp => ?_⟩
    · have : (fun x => ρ N h₀ x / c x ^ 2) = fun _ => 1 := funext fun x => by
        rw [cc]; simp only [hρ, E0]; rw [← cc]; exact div_self (pow_pos (c0 x) 2).ne'
      change Matrix.diagonal (fun x => ρ N h₀ x / c x ^ 2) = 1
      rw [this, Matrix.diagonal_one]
    · ext x; simp only [hμ, m0, dotProduct_zero, zero_div]; rfl
    · rw [Belief.stepP, Belief.kda, gn]
      ext x y
      have hvr : v + ρ (n + 1) h (i (n, h, a)) ≠ 0 := by have := ρ0 (n + 1) h (i (n, h, a)); linarith
      have hcx := (c0 (i (n, h, a))).ne'
      simp only [hP, hψ]
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.add_apply, Matrix.sub_apply, Matrix.mul_diagonal, vecMulVec_apply, vecMulVec_apply, Pi.zero_apply, mul_zero, add_zero]
      by_cases hxy : x = y
      · subst hxy
        rw [Matrix.diagonal_apply_eq, Matrix.diagonal_apply_eq, stE _ _ _ _ hh hp]
        by_cases hx : x = i (n, h, a)
        · subst hx
          rw [ite_eq_left rfl, Pi.single_eq_same, Pi.single_eq_same]; field_simp; ring
        · rw [ite_eq_right hx, Pi.single_eq_of_ne hx, zero_mul, zero_mul, sub_zero]
      · rw [Matrix.diagonal_apply_ne _ hxy, Matrix.diagonal_apply_ne _ hxy]
        by_cases hx : x = i (n, h, a)
        · have hy : y ≠ i (n, h, a) := fun h' => hxy (hx.trans h'.symm)
          rw [Pi.single_eq_of_ne hy, mul_zero, zero_mul, sub_zero]
        · rw [Pi.single_eq_of_ne hx, zero_mul, zero_mul, sub_zero]
    · rw [gn, rd]
      ext x
      simp only [hμ]
      rw [stm _ _ _ _ hh hp, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      by_cases hx : x = i (n, h, a)
      · subst hx; rw [ite_eq_left rfl, Pi.single_eq_same, kk]; ring
      · rw [ite_eq_right hx, Pi.single_eq_of_ne hx, mul_zero, add_zero]
  have Rd : Reads L bare ψ N h₀ u 0 Y 1 B := by
    refine ⟨fun n h a hh => by rw [hw _ _ _ hh, rd, sub_self, abs_zero], fun n h a o hh hp => by rw [hw _ _ _ hh]; exact hY _ _ _ _ hh hp, ?_, fun n h a => ?_⟩
    · have h1 := along K.apart h0 w
      have h2 : u ⬝ᵥ u ≤ (∑ x, (e x ⬝ᵥ w) ^ 2 / (e x ⬝ᵥ e x)) / S ^ 2 := by
        rw [sum_div]
        refine sum_le_sum fun x _ => ?_
        rw [show u x * u x = (e x ⬝ᵥ w) ^ 2 / c x ^ 2 by simp only [hu]; ring, div_div, mul_comm (e x ⬝ᵥ e x)]
        exact div_le_div_of_nonneg_left (sq_nonneg _) (mul_pos (pow_pos hS0 2) (h0 x)) (cb x)
      refine h2.trans ?_
      rw [one_pow, div_le_one (pow_pos hS0 2)]; exact h1.trans hS
    · simp only [hψ]; rw [single_dotProduct, Pi.single_eq_same, ← sq, cc]; exact hB _
  have key := keen_filter C ht Mm hv hY0 le_rfl hN ((ρ0 N h₀ (Classical.arbitrary ι)).trans (by simp only [hρ, E0]; exact hB _)) Rd (π := π) (fun n h a => by
    have := hK n h a
    simp only [doubt, wd]
    rw [show ψ n h (π n h) ⬝ᵥ μ (n + 1) h = _ from rd n h (π n h) _, show ψ n h a ⬝ᵥ μ (n + 1) h = _ from rd n h a _]
    simp only [kk] at this ⊢; exact this) σ
  rwa [mul_zero, add_zero] at key
end Between

/-! ### What the columns are good for: something the value reads -/

section Reads
variable {k : Type*} [Fintype k] [DecidableEq k] {Ω : Type*} [Fintype Ω]

/-- `X` holds the mixed second moments of two vectors. -/
def Pair (ρ : Ω → ℝ) (u z : Ω → k → ℝ) (X : Matrix k k ℝ) : Prop := ∀ x y, ∑ i, ρ i * ((x ⬝ᵥ u i) * (y ⬝ᵥ z i)) = x ⬝ᵥ X *ᵥ y

/-- Two writes at one key `f` and by one pay, of variance `V`, one with gain `g`, one with gain `g'`. -/
noncomputable def told (V : ℝ) (f g g' : k → ℝ) (X : Matrix k k ℝ) : Matrix k k ℝ := (1 - vecMulVec g f) * X * (1 - vecMulVec f g') + V • vecMulVec g g'

lemma by_form {X Y : Matrix k k ℝ} (h : ∀ x y : k → ℝ, x ⬝ᵥ X *ᵥ y = x ⬝ᵥ Y *ᵥ y) : X = Y := by
  ext i j; have := h (Pi.single i 1) (Pi.single j 1); simpa using this

lemma told_form (V : ℝ) (f g g' : k → ℝ) (X : Matrix k k ℝ) (x y : k → ℝ) : x ⬝ᵥ told V f g g' X *ᵥ y = (x - (x ⬝ᵥ g) • f) ⬝ᵥ X *ᵥ (y - (y ⬝ᵥ g') • f) + V * ((x ⬝ᵥ g) * (y ⬝ᵥ g')) := by
  have e : (1 - vecMulVec f g') *ᵥ y = y - (y ⬝ᵥ g') • f := by
    rw [Matrix.sub_mulVec, one_mulVec, vecMulVec_mulVec, dotProduct_comm g']; ext i; simp [mul_comm]
  have e' : x ᵥ* (1 - vecMulVec g f) = x - (x ⬝ᵥ g) • f := by
    rw [Matrix.vecMul_sub, vecMul_one, vecMul_vecMulVec]
  rw [told, Matrix.add_mulVec, dotProduct_add, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, dotProduct_mulVec, e, e', smul_mulVec, dotProduct_smul, vecMulVec_mulVec]
  congr 1
  simp only [op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm g' y]; ring

/-- For the plain write it is `moved`. -/
lemma told_plain (β V : ℝ) (C : Matrix k k ℝ) (f : k → ℝ) : told V f (β • f) (β • f) C = moved β V C f := by
  simp only [told, moved, smul_vecMulVec, vecMulVec_smul, smul_smul]; congr 2; ring

lemma pair_step {P : Type*} [Fintype P] {ρ : Ω → ℝ} {u z : Ω → k → ℝ} {X : Matrix k k ℝ} (h : Pair ρ u z X) (h1 : ∑ i, ρ i = 1) {p η : P → ℝ} (p1 : ∑ i, p i = 1) (p0 : ∑ i, p i * η i = 0) {V : ℝ} (pV : ∑ i, p i * η i ^ 2 = V) (f g g' : k → ℝ) :
    Pair (fun i : Ω × P => ρ i.1 * p i.2) (fun i => u i.1 - (f ⬝ᵥ u i.1 + η i.2) • g) (fun i => z i.1 - (f ⬝ᵥ z i.1 + η i.2) • g') (told V f g g' X) := by
  intro x y
  rw [told_form, ← h, Fintype.sum_prod_type]
  have e : ∀ i, ∑ j, ρ i * p j * ((x ⬝ᵥ (u i - (f ⬝ᵥ u i + η j) • g)) * (y ⬝ᵥ (z i - (f ⬝ᵥ z i + η j) • g'))) = ρ i * (((x - (x ⬝ᵥ g) • f) ⬝ᵥ u i) * ((y - (y ⬝ᵥ g') • f) ⬝ᵥ z i)) + ρ i * (V * ((x ⬝ᵥ g) * (y ⬝ᵥ g'))) := fun i => by
    set c := (x - (x ⬝ᵥ g) • f) ⬝ᵥ u i with hc
    set c' := (y - (y ⬝ᵥ g') • f) ⬝ᵥ z i with hc'
    have e1 : ∀ j, ρ i * p j * ((x ⬝ᵥ (u i - (f ⬝ᵥ u i + η j) • g)) * (y ⬝ᵥ (z i - (f ⬝ᵥ z i + η j) • g'))) = ρ i * (c * c') * p j - ρ i * (c * (y ⬝ᵥ g') + c' * (x ⬝ᵥ g)) * (p j * η j) + ρ i * ((x ⬝ᵥ g) * (y ⬝ᵥ g')) * (p j * η j ^ 2) := fun j => by
      have a1 : x ⬝ᵥ (u i - (f ⬝ᵥ u i + η j) • g) = c - η j * (x ⬝ᵥ g) := by
        rw [hc]; simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
      have a2 : y ⬝ᵥ (z i - (f ⬝ᵥ z i + η j) • g') = c' - η j * (y ⬝ᵥ g') := by
        rw [hc']; simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
      rw [a1, a2]; ring
    simp only [e1, sum_add_distrib, sum_sub_distrib, ← mul_sum, p1, p0, pV]; ring
  simp only [e, sum_add_distrib, ← sum_mul, h1, one_mul]

/-- What the filter has left: `Belief.stepP`, written out. -/
noncomputable def filtered (V : ℝ) (f : k → ℝ) (P : Matrix k k ℝ) : Matrix k k ℝ := P - vecMulVec (P *ᵥ f) (Belief.gain V P f)

lemma gain_dot {V : ℝ} {P : Matrix k k ℝ} (f y : k → ℝ) (hP : Pᵀ = P) (hV : V + f ⬝ᵥ P *ᵥ f ≠ 0) : f ⬝ᵥ P *ᵥ y = (V + f ⬝ᵥ P *ᵥ f) * (y ⬝ᵥ Belief.gain V P f) := by
  rw [Belief.gain, dotProduct_smul, smul_eq_mul, Belief.spread, mul_inv_cancel_left₀ hV, dotProduct_mulVec, ← mulVec_transpose, hP, dotProduct_comm]

/-- **Beside the filter's write any other leaves the same mixed moments as the filter leaves of its own.** -/
lemma told_filter {V : ℝ} {P : Matrix k k ℝ} (f g : k → ℝ) (hP : Pᵀ = P) (hV : V + f ⬝ᵥ P *ᵥ f ≠ 0) : told V f g (Belief.gain V P f) P = filtered V f P := by
  refine by_form fun x y => ?_
  have h1 := gain_dot f y hP hV
  rw [told_form, filtered, Matrix.sub_mulVec, dotProduct_sub, vecMulVec_mulVec]
  simp only [op_smul_eq_smul, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm (Belief.gain V P f) y] at h1 ⊢
  rw [h1]; ring

lemma kept_sym {V : ℝ} {P : Matrix k k ℝ} (f : k → ℝ) (hP : Pᵀ = P) : (filtered V f P)ᵀ = filtered V f P := by
  rw [filtered, transpose_sub, hP, Belief.gain, vecMulVec_smul, transpose_smul, transpose_vecMulVec]

/-- **All that is known in the mean of a memory `m` beside the filter's `s`**, both told the same pays of the same `w`. `C`: what `m` has wrong. `P`: what `s` has wrong. `R`: what `m` has wrong, against `w` itself. -/
structure Told (ρ : Ω → ℝ) (w m s : Ω → k → ℝ) (C P R : Matrix k k ℝ) : Prop where
  nn : ∀ i, 0 ≤ ρ i
  one : ∑ i, ρ i = 1
  sym : Pᵀ = P
  err : Pair ρ (fun i => w i - m i) (fun i => w i - m i) C
  best : Pair ρ (fun i => w i - s i) (fun i => w i - s i) P
  both : Pair ρ (fun i => w i - m i) (fun i => w i - s i) P
  way : Pair ρ (fun i => w i - m i) w R

/-- Before anything is told: `C₀` for all three. -/
lemma Told.start {ρ : Ω → ℝ} {w : Ω → k → ℝ} {C₀ : Matrix k k ℝ} (nn : ∀ i, 0 ≤ ρ i) (one : ∑ i, ρ i = 1) (h : Pair ρ w w C₀) : Told ρ w (fun _ => 0) (fun _ => 0) C₀ C₀ C₀ := by
  have e : (fun i => w i - (0 : k → ℝ)) = w := funext fun i => sub_zero _
  refine ⟨nn, one, by_form fun x y => ?_, ?_, ?_, ?_, ?_⟩
  · rw [mulVec_transpose, dotProduct_comm, ← dotProduct_mulVec, ← h, ← h]; exact sum_congr rfl fun i _ => by ring
  all_goals simpa only [e] using h

/-- **One pay told to both**, at a key given beforehand: to `m` with any gain `g`, to `s` with the filter's. -/
theorem Told.step {P' : Type*} [Fintype P'] {ρ : Ω → ℝ} {w m s : Ω → k → ℝ} {C P R : Matrix k k ℝ} (h : Told ρ w m s C P R) {p η : P' → ℝ} (pn : ∀ i, 0 ≤ p i) (p1 : ∑ i, p i = 1) (p0 : ∑ i, p i * η i = 0) {V : ℝ} (pV : ∑ i, p i * η i ^ 2 = V) (f g : k → ℝ) (hV : V + f ⬝ᵥ P *ᵥ f ≠ 0) :
    Told (fun i : Ω × P' => ρ i.1 * p i.2) (fun i => w i.1) (fun i => m i.1 + (f ⬝ᵥ w i.1 + η i.2 - f ⬝ᵥ m i.1) • g) (fun i => s i.1 + (f ⬝ᵥ w i.1 + η i.2 - f ⬝ᵥ s i.1) • Belief.gain V P f)
      (told V f g g C) (filtered V f P) ((1 - vecMulVec g f) * R) := by
  have e : ∀ (q : Ω → k → ℝ) (g : k → ℝ), (fun i : Ω × P' => w i.1 - (q i.1 + (f ⬝ᵥ w i.1 + η i.2 - f ⬝ᵥ q i.1) • g)) = fun i => (w i.1 - q i.1) - (f ⬝ᵥ (w i.1 - q i.1) + η i.2) • g := fun q g => funext fun i => by
    rw [dotProduct_sub]; ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨fun i => mul_nonneg (h.nn _) (pn _), ?_, kept_sym f h.sym, ?_, ?_, ?_, ?_⟩
  · rw [Fintype.sum_prod_type]; simp only [← mul_sum, p1, mul_one, h.one]
  · rw [e]; exact pair_step h.err h.one p1 p0 pV f g g
  · rw [e, ← told_filter f (Belief.gain V P f) h.sym hV]; exact pair_step h.best h.one p1 p0 pV f _ _
  · rw [e, e, ← told_filter f g h.sym hV]; exact pair_step h.both h.one p1 p0 pV f _ _
  · have h1 := pair_step h.way h.one p1 p0 pV f g 0
    rw [e]
    have e2 : told V f g 0 R = (1 - vecMulVec g f) * R := by simp [told]
    rw [e2] at h1; simpa only [smul_zero, sub_zero] using h1

/-- **Whatever linear write: what it has wrong is what the filter has wrong and how far the two means lie apart**, at every key, exactly. -/
theorem Told.apart {ρ : Ω → ℝ} {w m s : Ω → k → ℝ} {C P R : Matrix k k ℝ} (h : Told ρ w m s C P R) (x : k → ℝ) : ∑ i, ρ i * (x ⬝ᵥ (s i - m i)) ^ 2 = x ⬝ᵥ C *ᵥ x - x ⬝ᵥ P *ᵥ x := by
  have e : ∀ i, ρ i * (x ⬝ᵥ (s i - m i)) ^ 2 = ρ i * ((x ⬝ᵥ (w i - m i)) * (x ⬝ᵥ (w i - m i))) + ρ i * ((x ⬝ᵥ (w i - s i)) * (x ⬝ᵥ (w i - s i))) - 2 * (ρ i * ((x ⬝ᵥ (w i - m i)) * (x ⬝ᵥ (w i - s i)))) := fun i => by
    simp only [dotProduct_sub]; ring
  simp only [e, sum_sub_distrib, sum_add_distrib, ← mul_sum]
  rw [h.err x x, h.best x x, h.both x x]; ring

/-- How what is wrong goes along with what the memory says. -/
lemma Told.slant {ρ : Ω → ℝ} {w m s : Ω → k → ℝ} {C P R : Matrix k k ℝ} (h : Told ρ w m s C P R) (x y : k → ℝ) : ∑ i, ρ i * ((x ⬝ᵥ (w i - m i)) * (y ⬝ᵥ m i)) = x ⬝ᵥ (R - C) *ᵥ y := by
  have e : ∀ i, ρ i * ((x ⬝ᵥ (w i - m i)) * (y ⬝ᵥ m i)) = ρ i * ((x ⬝ᵥ (w i - m i)) * (y ⬝ᵥ w i)) - ρ i * ((x ⬝ᵥ (w i - m i)) * (y ⬝ᵥ (w i - m i))) := fun i => by
    simp only [dotProduct_sub]; ring
  simp only [e, sum_sub_distrib]
  rw [h.way x y, h.err x y, Matrix.sub_mulVec, dotProduct_sub]

open Classical in
/-- **Honest**: among all cases where the memory says `c`, `w` is `c` in the mean. -/
def Honest (ρ : Ω → ℝ) (w m : Ω → k → ℝ) : Prop := ∀ (c x : k → ℝ), ∑ i with m i = c, ρ i * (x ⬝ᵥ (w i - c)) = 0

/-- An honest memory has `R = C`. -/
theorem Told.honest {ρ : Ω → ℝ} {w m s : Ω → k → ℝ} {C P R : Matrix k k ℝ} (h : Told ρ w m s C P R) (H : Honest ρ w m) : R = C := by
  classical
  refine by_form fun x y => sub_eq_zero.1 ?_
  rw [← dotProduct_sub, ← Matrix.sub_mulVec, ← h.slant, ← sum_fiberwise_of_maps_to (t := univ.image m) (g := m) fun i _ => mem_image_of_mem m (mem_univ i)]
  refine sum_eq_zero fun c _ => ?_
  have := congrArg (· * (y ⬝ᵥ c)) (H c x)
  simp only [zero_mul, sum_mul] at this
  rw [← this]
  refine sum_congr (by congr) fun i hi => ?_
  rw [(mem_filter.1 hi).2]; ring

/-- By how much one write takes an honest memory off. -/
lemma off_step (V : ℝ) (f g : k → ℝ) (C : Matrix k k ℝ) : (1 - vecMulVec g f) * C - told V f g g C = vecMulVec (C *ᵥ f - (V + f ⬝ᵥ C *ᵥ f) • g) g := by
  refine by_form fun x y => ?_
  have e : (1 - vecMulVec g f) * C = told V f g 0 C := by simp [told]
  rw [Matrix.sub_mulVec, dotProduct_sub, e, told_form, told_form, vecMulVec_mulVec]
  simp only [op_smul_eq_smul, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_zero, zero_mul, mul_zero, sub_zero, dotProduct_comm g y]; ring

/-- **A write keeps an honest memory honest only as the filter's own write** (or as none). -/
theorem honest_step {V : ℝ} {f g : k → ℝ} {C : Matrix k k ℝ} (hV : V + f ⬝ᵥ C *ᵥ f ≠ 0) : (1 - vecMulVec g f) * C = told V f g g C ↔ g = 0 ∨ g = Belief.gain V C f := by
  rw [← sub_eq_zero, off_step]
  constructor
  · intro h
    rcases eq_or_ne g 0 with h0 | h0
    · exact .inl h0
    obtain ⟨i, hi⟩ := Function.ne_iff.1 h0
    refine .inr (funext fun l => ?_)
    have h1 := congrFun (congrFun h l) i
    rw [vecMulVec_apply, Matrix.zero_apply] at h1
    have h2 := (mul_eq_zero.1 h1).resolve_right hi
    rw [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_eq_zero] at h2
    rw [Belief.gain, Belief.spread, Pi.smul_apply, smul_eq_mul, h2, inv_mul_cancel_left₀ hV]
  · rintro (rfl | rfl)
    · simp
    · rw [Belief.gain, Belief.spread, smul_smul, mul_inv_cancel₀ hV, one_smul, sub_self, zero_vecMulVec]

/-- **The step a memory can set by what it has wrong itself**, `β |f|² = q / (V + q)`, `q = f · C f`, which the columns read at the key: at the key just written it is then as honest as before or more, and stays honest there if it was. Elsewhere it isn't (`honest_two`). -/
theorem own_step {V β : ℝ} {f : k → ℝ} {C R : Matrix k k ℝ} (hβ : β * (f ⬝ᵥ f) * (V + f ⬝ᵥ C *ᵥ f) = f ⬝ᵥ C *ᵥ f) :
    f ⬝ᵥ ((1 - vecMulVec (β • f) f) * R - told V f (β • f) (β • f) C) *ᵥ f = (1 - β * (f ⬝ᵥ f)) * (f ⬝ᵥ (R - C) *ᵥ f) := by
  have e : (1 - vecMulVec (β • f) f) * R = told V f (β • f) 0 R := by simp [told]
  rw [Matrix.sub_mulVec, dotProduct_sub, e, told_form, told_form, Matrix.sub_mulVec, dotProduct_sub]
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_zero, zero_mul, mul_zero, sub_zero]
  linear_combination -(β * (f ⬝ᵥ f)) * hβ

/-- **So the plain write isn't honest for long.** From `c` times the unit matrix, two plain writes with whatever steps, honest after each: then the keys are at right angles or one is a multiple of the other. -/
theorem honest_two {c V β β' : ℝ} {f g : k → ℝ} (hc : 0 < c) (hV : 0 < V) (hβ : β ≠ 0) (hβ' : β' ≠ 0) (hf : f ≠ 0) (hg : g ≠ 0)
    (h1 : (1 - vecMulVec (β • f) f) * (c • (1 : Matrix k k ℝ)) = moved β V (c • 1) f) (h2 : (1 - vecMulVec (β' • g) g) * moved β V (c • 1) f = moved β' V (moved β V (c • 1) f) g) :
    β = c / (V + c * (f ⬝ᵥ f)) ∧ (f ⬝ᵥ g = 0 ∨ ∃ l : ℝ, f = l • g) := by
  have hq : f ⬝ᵥ (c • (1 : Matrix k k ℝ)) *ᵥ f = c * (f ⬝ᵥ f) := by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have hK : 0 < V + c * (f ⬝ᵥ f) := add_pos_of_pos_of_nonneg hV (mul_nonneg hc.le (dot_nonneg f))
  constructor
  · rw [← told_plain, honest_step (by rw [hq]; exact hK.ne')] at h1
    have h3 := h1.resolve_left (smul_ne_zero hβ hf)
    obtain ⟨i, hi⟩ := Function.ne_iff.1 hf
    have h4 := congrFun h3 i
    rw [Belief.gain, Belief.spread, hq, smul_mulVec, one_mulVec] at h4
    simp only [Pi.smul_apply, smul_eq_mul, ← mul_assoc] at h4
    rw [mul_right_cancel₀ hi h4, div_eq_inv_mul]
  · rw [← told_plain β' V, ← sub_eq_zero, off_step, ← h1] at h2
    set K := V + g ⬝ᵥ ((1 - vecMulVec (β • f) f) * c • (1 : Matrix k k ℝ)) *ᵥ g
    have e : ((1 - vecMulVec (β • f) f) * c • (1 : Matrix k k ℝ)) *ᵥ g = c • g - (c * β * (f ⬝ᵥ g)) • f := by
      rw [mul_smul_comm, mul_one, smul_mulVec, Matrix.sub_mulVec, one_mulVec, vecMulVec_mulVec, op_smul_eq_smul]; ext i; simp; ring
    rw [e] at h2
    rcases eq_or_ne (f ⬝ᵥ g) 0 with h0 | h0
    · exact .inl h0
    obtain ⟨i, hi⟩ := Function.ne_iff.1 hg
    refine .inr ⟨(c * β * (f ⬝ᵥ g))⁻¹ * (c - K * β'), funext fun l => ?_⟩
    have h3 := congrFun (congrFun h2 l) i
    rw [vecMulVec_apply, Matrix.zero_apply] at h3
    have h4 := (mul_eq_zero.1 h3).resolve_right (mul_ne_zero hβ' hi)
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h4 ⊢
    have h5 : c * β * (f ⬝ᵥ g) ≠ 0 := mul_ne_zero (mul_ne_zero hc.ne' hβ) h0
    rw [mul_assoc, eq_inv_mul_iff_mul_eq₀ h5]; linarith

/-! What the columns say of `C`. -/

lemma elim_dot {i i' : Type*} [Fintype i] [Fintype i'] (a b : i → ℝ) (a' b' : i' → ℝ) : Sum.elim a a' ⬝ᵥ Sum.elim b b' = a ⬝ᵥ b + a' ⬝ᵥ b' := by
  simp only [dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]

/-- **A column told noise reads `B x` against its own signs**, `C = Bᵀ B`: one write more is one row and one sign more. So `sgn_fair`, `mean_read`, `low` hold with `x ⬝ C x` for `x ⬝ x`, at keys given beforehand. -/
theorem row_more {i : Type*} [Fintype i] {B : Matrix i k ℝ} {C : Matrix k k ℝ} {e : k → ℝ} {ζ : i → ℝ} (hC : ∀ x, B *ᵥ x ⬝ᵥ B *ᵥ x = x ⬝ᵥ C *ᵥ x) (he : ∀ x, x ⬝ᵥ e = B *ᵥ x ⬝ᵥ ζ) {V : ℝ} (hV : 0 ≤ V) (f g : k → ℝ) (ζ' : ℝ) :
    ∃ B' : Matrix (i ⊕ Unit) k ℝ, (∀ x, B' *ᵥ x ⬝ᵥ B' *ᵥ x = x ⬝ᵥ told V f g g C *ᵥ x) ∧ ∀ x, x ⬝ᵥ (e + (√V * ζ' - f ⬝ᵥ e) • g) = B' *ᵥ x ⬝ᵥ Sum.elim ζ fun _ => ζ' := by
  refine ⟨Sum.elim (B * (1 - vecMulVec f g)) fun _ => √V • g, ?_⟩
  have e1 : ∀ x, Matrix.mulVec (Sum.elim (B * (1 - vecMulVec f g)) fun _ => √V • g : Matrix (i ⊕ Unit) k ℝ) x = Sum.elim (B *ᵥ (x - (x ⬝ᵥ g) • f)) fun _ => √V * (x ⬝ᵥ g) := fun x => by
    have : (1 - vecMulVec f g) *ᵥ x = x - (x ⬝ᵥ g) • f := by
      rw [Matrix.sub_mulVec, one_mulVec, vecMulVec_mulVec, dotProduct_comm g]; ext i; simp [mul_comm]
    ext l; rcases l with l | l
    · rw [Sum.elim_inl, ← this, Matrix.mulVec_mulVec]; rfl
    · change (√V • g) ⬝ᵥ x = _; rw [smul_dotProduct, dotProduct_comm]; rfl
  refine ⟨fun x => ?_, fun x => ?_⟩
  · rw [e1, elim_dot, hC, told_form]
    congr 1
    simp only [dotProduct, univ_unique, sum_const, card_singleton, one_smul]
    linear_combination (∑ i, x i * g i) ^ 2 * Real.sq_sqrt hV
  · rw [e1, elim_dot, ← he]
    simp only [dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    simp only [dotProduct, univ_unique, sum_const, card_singleton, one_smul]; ring

end Reads

section Look
variable {Ω k j : Type*} [Fintype Ω] [Fintype k] [Fintype j] [DecidableEq j] [Nonempty j] {ρ : Ω → ℝ} {z : Ω → k → ℝ}

open Classical in
/-- **What is left of the keys, for a whole list of acts at once.** `x i` is what is left of the key of act `i` (`Write.sketch`). But with chance `K e^(-r/24)` the columns read nought just where nothing is left, and elsewhere at least half of what is. The list has to be made without looking at the columns. -/
theorem which {ι : Type*} [Fintype ι] (F : Fair ρ z) (x : ι → k → ℝ) :
    ∑ ω : j → Ω, draw ρ ω * (if ∀ i, x i ⬝ᵥ x i ≤ 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) ∧ (cols z ω *ᵥ x i = 0 ↔ x i = 0) then 0 else 1) ≤ Fintype.card ι * Real.exp (-(Fintype.card j / 24)) := by
  refine le_trans (sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (draw_nonneg F.nn ω)) (listed F x)
  by_cases h : ∃ i, 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) < x i ⬝ᵥ x i
  · rw [ite_eq_left h]; split_ifs <;> norm_num
  · push Not at h
    have h2 : ∀ i, x i ⬝ᵥ x i ≤ 2 * (cols z ω *ᵥ x i ⬝ᵥ cols z ω *ᵥ x i) ∧ (cols z ω *ᵥ x i = 0 ↔ x i = 0) := fun i => ⟨h i, fun h0 => by
      have h1 := h i
      rw [h0, dotProduct_zero, mul_zero] at h1
      exact dotProduct_self_eq_zero.1 (le_antisymm h1 (dot_nonneg _)), fun h0 => by rw [h0, mulVec_zero]⟩
    rw [ite_eq_left h2]; split_ifs <;> norm_num

/-- How far the columns' reading is off in the mean square. -/
lemma mean_miss (F : Fair ρ z) (x : k → ℝ) : ∑ ω : j → Ω, draw ρ ω * (cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x - x ⬝ᵥ x) ^ 2 ≤ 2 / Fintype.card j * (x ⬝ᵥ x) ^ 2 := by
  have hc : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  set g : Ω → ℝ := fun a => (x ⬝ᵥ z a) ^ 2 - x ⬝ᵥ x with hg
  have g0 : ∑ a, ρ a * g a = 0 := by simp only [hg, mul_sub, sum_sub_distrib, F.two, ← sum_mul, F.one, one_mul, sub_self]
  have g2 : ∑ a, ρ a * g a ^ 2 ≤ 2 * (x ⬝ᵥ x) ^ 2 := by
    have e : ∀ a, ρ a * g a ^ 2 = ρ a * (x ⬝ᵥ z a) ^ 4 - 2 * (x ⬝ᵥ x) * (ρ a * (x ⬝ᵥ z a) ^ 2) + ρ a * (x ⬝ᵥ x) ^ 2 := fun a => by simp only [hg]; ring
    simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, F.two, F.one]
    linarith [F.four x]
  have two : ∀ i i' : j, ∑ ω : j → Ω, draw ρ ω * (g (ω i) * g (ω i')) = if i = i' then ∑ a, ρ a * g a ^ 2 else 0 := fun i i' => by
    have h := draw_prod fun l (a : Ω) => ρ a * ((if l = i then g a else 1) * if l = i' then g a else 1)
    simp only [prod_mul_distrib, prod_ite_eq', mem_univ, ite_true] at h
    refine h.trans ?_
    split_ifs with hi
    · subst hi
      rw [prod_eq_single i (fun l _ hl => by simp only [hl, ite_false, mul_one, F.one]) (fun h => absurd (mem_univ i) h)]
      simp only [ite_true, sq]
    · exact prod_eq_zero (mem_univ i) (by simp only [ite_true, hi, ite_false, mul_one, g0])
  have e : ∀ ω : j → Ω, draw ρ ω * (cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x - x ⬝ᵥ x) ^ 2 = (∑ i, ∑ i', draw ρ ω * (g (ω i) * g (ω i'))) / (Fintype.card j : ℝ) ^ 2 := fun ω => by
    have : cols z ω *ᵥ x ⬝ᵥ cols z ω *ᵥ x - x ⬝ᵥ x = (∑ i, g (ω i)) / Fintype.card j := by
      rw [cols_read]; simp only [hg, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]; field_simp
    rw [this, div_pow, sq (∑ i, g (ω i)), sum_mul_sum, mul_div_assoc', mul_sum]; simp only [mul_sum]
  simp only [e, ← sum_div]
  rw [sum_comm]
  have e2 : ∀ i, ∑ ω : j → Ω, ∑ i', draw ρ ω * (g (ω i) * g (ω i')) = ∑ a, ρ a * g a ^ 2 := fun i => by
    rw [sum_comm]; simp only [two, sum_ite_eq, mem_univ, ite_true]
  simp only [e2, sum_const, card_univ, nsmul_eq_mul]
  rw [div_le_iff₀ (by positivity)]
  calc _ ≤ Fintype.card j * (2 * (x ⬝ᵥ x) ^ 2) := mul_le_mul_of_nonneg_left g2 hc.le
    _ = _ := by field_simp

omit [Fintype k] [Fintype j] [DecidableEq j] [Nonempty j] in
lemma mean_root {p a : Ω → ℝ} (nn : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1) : ∑ i, p i * |a i| ≤ √(∑ i, p i * a i ^ 2) := by
  refine Real.le_sqrt_of_sq_le ?_
  set M := ∑ i, p i * |a i|
  have h : 0 ≤ ∑ i, p i * (|a i| - M) ^ 2 := sum_nonneg fun i _ => mul_nonneg (nn i) (sq_nonneg _)
  have e : ∀ i, p i * (|a i| - M) ^ 2 = p i * a i ^ 2 - 2 * M * (p i * |a i|) + p i * M ^ 2 := fun i => by rw [← sq_abs (a i)]; ring
  simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, one] at h
  have : ∑ i, p i * |a i| = M := rfl
  rw [this] at h; linarith

lemma root_gap {a b V : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hV : 0 < V) : |√(a + V) - √(b + V)| ≤ |a - b| / √(b + V) := by
  have h1 : 0 < √(b + V) := Real.sqrt_pos.2 (by linarith)
  rw [le_div_iff₀ h1]
  have h2 : a - b = (√(a + V) - √(b + V)) * (√(a + V) + √(b + V)) := by
    linear_combination -Real.sq_sqrt (by linarith : 0 ≤ a + V) + Real.sq_sqrt (by linarith : 0 ≤ b + V)
  rw [h2, abs_mul, abs_of_nonneg (add_nonneg (Real.sqrt_nonneg _) h1.le)]
  exact mul_le_mul_of_nonneg_left (by linarith [Real.sqrt_nonneg (a + V)]) (abs_nonneg _)

variable {A I : Type*} [Fintype A] [Fintype I]

/-- What `u`, a thing worth `u y` when `y` is paid, is worth if the pay is `μ` and `s` times a noise `G` of law `q`. -/
def hoped (q G : I → ℝ) (u : ℝ → ℝ) (μ s : ℝ) : ℝ := ∑ i, q i * u (μ + s * G i)

omit [Fintype A] in
/-- **How far apart two laws of the next pay are**, for whatever hangs on it with slope `l`. -/
lemma hoped_near {q G : I → ℝ} {u : ℝ → ℝ} {l : ℝ} (nn : ∀ i, 0 ≤ q i) (one : ∑ i, q i = 1) (hG : ∑ i, q i * |G i| ≤ 1) (hl : 0 ≤ l) (hu : ∀ y y', |u y - u y'| ≤ l * |y - y'|) (μ μ' s s' : ℝ) :
    |hoped q G u μ s - hoped q G u μ' s'| ≤ l * (|μ - μ'| + |s - s'|) := by
  rw [hoped, hoped, ← sum_sub_distrib]
  calc _ ≤ ∑ i, |q i * u (μ + s * G i) - q i * u (μ' + s' * G i)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, (l * |μ - μ'| * q i + l * |s - s'| * (q i * |G i|)) := sum_le_sum fun i _ => by
        rw [← mul_sub, abs_mul, abs_of_nonneg (nn i)]
        have h1 : |μ + s * G i - (μ' + s' * G i)| ≤ |μ - μ'| + |s - s'| * |G i| := by
          rw [show μ + s * G i - (μ' + s' * G i) = (μ - μ') + (s - s') * G i by ring, ← abs_mul]; exact abs_add_le _ _
        have h2 := mul_le_mul_of_nonneg_left ((hu _ _).trans (mul_le_mul_of_nonneg_left h1 hl)) (nn i)
        linarith
    _ = l * |μ - μ'| + l * |s - s'| * ∑ i, q i * |G i| := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, one, mul_one]
    _ ≤ _ := by linarith [mul_le_mul_of_nonneg_left hG (mul_nonneg hl (abs_nonneg (s - s')))]

/-- **One act by mean and columns, in place of mean and matrix.** Act `a` has the key `x a`, and what follows is worth `u a y` if it pays `y`, with slope `l` at most. By the filter's law an act is worth `hoped` at `(x · s, √(x · P x + V))`; the agent acts by its own mean `m` and what `r` columns read, `|Z v|²` for `x · C x`. In the mean over what was told and over the columns it gives up at most `l` times the sum over the acts of `√gap + (√(2 / r) c + gap) / √(c + V)`, with `c = x · C x` and `gap = c - x · P x`. More columns take away the middle one only. -/
theorem one_look [DecidableEq k] {Ω' : Type*} [Fintype Ω'] {i' : Type*} [Fintype i'] {ζ : Ω → i' → ℝ} (F : Fair ρ ζ) {ρ' : Ω' → ℝ} {w m s : Ω' → k → ℝ} {C P R : Matrix k k ℝ} (T : Told ρ' w m s C P R)
    {x : A → k → ℝ} {v : A → i' → ℝ} (hv : ∀ a, v a ⬝ᵥ v a = x a ⬝ᵥ C *ᵥ x a) {V : ℝ} (hV : 0 < V)
    {q G : I → ℝ} (nn : ∀ i, 0 ≤ q i) (one : ∑ i, q i = 1) (hG : ∑ i, q i * |G i| ≤ 1) {u : A → ℝ → ℝ} {l : ℝ} (hl : 0 ≤ l) (hu : ∀ a y y', |u a y - u a y'| ≤ l * |y - y'|)
    {π σ : (j → Ω) → Ω' → A} (hπ : ∀ ω i b, hoped q G (u b) (x b ⬝ᵥ m i) √(cols ζ ω *ᵥ v b ⬝ᵥ cols ζ ω *ᵥ v b + V) ≤ hoped q G (u (π ω i)) (x (π ω i) ⬝ᵥ m i) √(cols ζ ω *ᵥ v (π ω i) ⬝ᵥ cols ζ ω *ᵥ v (π ω i) + V)) :
    ∑ ω, draw ρ ω * ∑ i, ρ' i * (hoped q G (u (σ ω i)) (x (σ ω i) ⬝ᵥ s i) √(x (σ ω i) ⬝ᵥ P *ᵥ x (σ ω i) + V) - hoped q G (u (π ω i)) (x (π ω i) ⬝ᵥ s i) √(x (π ω i) ⬝ᵥ P *ᵥ x (π ω i) + V))
      ≤ l * ∑ a, (√(x a ⬝ᵥ C *ᵥ x a - x a ⬝ᵥ P *ᵥ x a) + (√(2 / Fintype.card j) * (x a ⬝ᵥ C *ᵥ x a) + (x a ⬝ᵥ C *ᵥ x a - x a ⬝ᵥ P *ᵥ x a)) / √(x a ⬝ᵥ C *ᵥ x a + V)) := by
  classical
  set c : A → ℝ := fun a => x a ⬝ᵥ C *ᵥ x a with hc
  set d : A → ℝ := fun a => c a - x a ⬝ᵥ P *ᵥ x a with hd
  have hc0 : ∀ a, 0 ≤ c a := fun a => by simp only [hc, ← hv]; exact dot_nonneg _
  have hP0 : ∀ a, 0 ≤ x a ⬝ᵥ P *ᵥ x a := fun a => by rw [← T.best]; exact sum_nonneg fun i _ => mul_nonneg (T.nn i) (mul_self_nonneg _)
  have hd0 : ∀ a, 0 ≤ d a := fun a => by simp only [hd, hc]; rw [← T.apart]; exact sum_nonneg fun i _ => mul_nonneg (T.nn i) (sq_nonneg _)
  set rd : (j → Ω) → A → ℝ := fun ω a => cols ζ ω *ᵥ v a ⬝ᵥ cols ζ ω *ᵥ v a with hrd
  set E : (j → Ω) → Ω' → A → ℝ := fun ω i a => l * (|x a ⬝ᵥ (s i - m i)| + (|rd ω a - c a| + d a) / √(c a + V)) with hE
  have hE0 : ∀ ω i a, 0 ≤ E ω i a := fun ω i a => mul_nonneg hl (add_nonneg (abs_nonneg _) (div_nonneg (add_nonneg (abs_nonneg _) (hd0 a)) (Real.sqrt_nonneg _)))
  have near : ∀ ω i a, |hoped q G (u a) (x a ⬝ᵥ s i) √(x a ⬝ᵥ P *ᵥ x a + V) - hoped q G (u a) (x a ⬝ᵥ m i) √(rd ω a + V)| ≤ E ω i a := fun ω i a => by
    refine (hoped_near nn one hG hl (hu a) _ _ _ _).trans (mul_le_mul_of_nonneg_left ?_ hl)
    rw [← dotProduct_sub]
    refine add_le_add le_rfl ?_
    have h1 := root_gap (hP0 a) (hc0 a) hV
    have h2 := root_gap (dot_nonneg (cols ζ ω *ᵥ v a)) (hc0 a) hV
    have h3 : |x a ⬝ᵥ P *ᵥ x a - c a| = d a := by rw [abs_sub_comm]; exact abs_of_nonneg (hd0 a)
    rw [h3] at h1
    rw [add_div]
    have h4 := abs_sub_le √(x a ⬝ᵥ P *ᵥ x a + V) √(c a + V) √(rd ω a + V)
    rw [abs_sub_comm √(c a + V)] at h4
    linarith
  have lose : ∀ ω i, hoped q G (u (σ ω i)) (x (σ ω i) ⬝ᵥ s i) √(x (σ ω i) ⬝ᵥ P *ᵥ x (σ ω i) + V) - hoped q G (u (π ω i)) (x (π ω i) ⬝ᵥ s i) √(x (π ω i) ⬝ᵥ P *ᵥ x (π ω i) + V) ≤ ∑ a, E ω i a := fun ω i => by
    by_cases h : σ ω i = π ω i
    · rw [h, sub_self]; exact sum_nonneg fun a _ => hE0 ω i a
    · have h1 := le_of_abs_le (near ω i (σ ω i))
      have h2 := neg_le_of_abs_le (near ω i (π ω i))
      have h3 := sum_le_sum_of_subset_of_nonneg (subset_univ {σ ω i, π ω i}) fun a _ _ => hE0 ω i a
      rw [sum_pair h] at h3
      linarith [hπ ω i (σ ω i)]
  have m1 : ∀ a, ∑ i, ρ' i * |x a ⬝ᵥ (s i - m i)| ≤ √(d a) := fun a => by
    refine (mean_root T.nn T.one).trans (le_of_eq ?_); rw [T.apart]
  have m2 : ∀ a, ∑ ω, draw ρ ω * |rd ω a - c a| ≤ √(2 / Fintype.card j) * c a := fun a => by
    refine (mean_root (draw_nonneg F.nn) (draw_one F.one)).trans ?_
    have h1 := mean_miss (j := j) F (v a)
    rw [hv] at h1
    refine (Real.sqrt_le_sqrt h1).trans (le_of_eq ?_)
    rw [Real.sqrt_mul (by positivity)]; congr 1; exact Real.sqrt_sq (hc0 a)
  calc _ ≤ ∑ ω, draw ρ ω * ∑ i, ρ' i * ∑ a, E ω i a := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lose ω i) (T.nn i)) (draw_nonneg F.nn ω)
    _ = l * ∑ a, (∑ i, ρ' i * |x a ⬝ᵥ (s i - m i)| + (∑ ω, draw ρ ω * |rd ω a - c a| + d a) / √(c a + V)) := by
        have e1 : ∀ ω, ∑ i, ρ' i * ∑ a, E ω i a = ∑ a, l * (∑ i, ρ' i * |x a ⬝ᵥ (s i - m i)| + (|rd ω a - c a| + d a) / √(c a + V)) := fun ω => by
          simp only [mul_sum]; rw [sum_comm]
          refine sum_congr rfl fun a _ => ?_
          have : ∀ i, ρ' i * E ω i a = l * (ρ' i * |x a ⬝ᵥ (s i - m i)|) + l * ((|rd ω a - c a| + d a) / √(c a + V)) * ρ' i := fun i => by simp only [hE]; ring
          simp only [this, sum_add_distrib, ← mul_sum, T.one]; ring
        rw [sum_congr rfl fun ω _ => congrArg (draw ρ ω * ·) (e1 ω)]
        rw [sum_congr rfl fun ω _ => mul_sum univ _ (draw ρ ω), sum_comm, mul_sum]
        refine sum_congr rfl fun a _ => ?_
        have : ∀ ω : j → Ω, draw ρ ω * (l * (∑ i, ρ' i * |x a ⬝ᵥ (s i - m i)| + (|rd ω a - c a| + d a) / √(c a + V))) = l * (∑ i, ρ' i * |x a ⬝ᵥ (s i - m i)| + d a / √(c a + V)) * draw ρ ω + l / √(c a + V) * (draw ρ ω * |rd ω a - c a|) := fun ω => by ring
        simp only [← mul_sum, this, sum_add_distrib, draw_one F.one]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (sum_le_sum fun a _ => add_le_add (m1 a) (div_le_div_of_nonneg_right (add_le_add (m2 a) le_rfl) (Real.sqrt_nonneg _))) hl

end Look

end OwnDoubt
end Bamdp

#print axioms Bamdp.OwnDoubt.keen_behind
#print axioms Bamdp.OwnDoubt.keen_bound
#print axioms Bamdp.OwnDoubt.mind
#print axioms Bamdp.OwnDoubt.Write.sketch
#print axioms Bamdp.OwnDoubt.foretold
#print axioms Bamdp.OwnDoubt.second_step
#print axioms Bamdp.OwnDoubt.mean_read
#print axioms Bamdp.OwnDoubt.low
#print axioms Bamdp.OwnDoubt.listed
#print axioms Bamdp.OwnDoubt.blind
#print axioms Bamdp.OwnDoubt.all_keys
#print axioms Bamdp.OwnDoubt.sgn_fair
#print axioms Bamdp.OwnDoubt.held_draws
#print axioms Bamdp.OwnDoubt.keen_split
#print axioms Bamdp.OwnDoubt.keen_any
#print axioms Bamdp.OwnDoubt.keen_columns
#print axioms Bamdp.OwnDoubt.cheap_life
#print axioms Bamdp.OwnDoubt.keen_filter
#print axioms Bamdp.OwnDoubt.between
#print axioms Bamdp.OwnDoubt.Told.step
#print axioms Bamdp.OwnDoubt.Told.apart
#print axioms Bamdp.OwnDoubt.Told.honest
#print axioms Bamdp.OwnDoubt.honest_step
#print axioms Bamdp.OwnDoubt.honest_two
#print axioms Bamdp.OwnDoubt.own_step
#print axioms Bamdp.OwnDoubt.row_more
#print axioms Bamdp.OwnDoubt.which
#print axioms Bamdp.OwnDoubt.one_look
