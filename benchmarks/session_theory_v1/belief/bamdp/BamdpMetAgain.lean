import BamdpActByAct

/-!
# One life without a break: what has to come back

`ActByAct.covered_own` bounds what an agent lacks by `C` times what single acts still better on its own way, `C` over visits with the same acts left; and `tremble` counts the changes over all of the life. Here neither is asked for.

**Visits put together.** `pooled`: any key in place of memory and acts left. `C` is then over how often a value is met in all. The price is `δ` an act: what the other's act betters may differ by that between any two moments and records the key holds for the same. `drift`: if it moves by at most `v` for each act the moments lie apart, windows of `w` acts cost `v w` an act.

**Coming home.** Call any set of records home.
* `one_round`: whatever another agent does in `N` acts from home on, it meets at most `N (|A| / ε) ^ h c`, where `c` is what one round of the own trembling way holds, from home to home, and `h` the changes that matter between two times the OTHER is at home. The own way needn't come home for this; `c` is large then.
* `goes_round`: who is home again in `τ` acts in the mean goes `N / τ` rounds.
* `met_again`: so what is lacking an act is at most `ε D + q τ (|A| / ε) ^ h` times what single acts still better an act, and once `(|A| / ε) ^ h w c`. The life's length isn't in it.

**What must come back for `met_again`, exactly.** Not a record, and not a place. From wherever the own trembling way gets, it has to be again, in `τ` acts in the mean, in some set of records from which its rounds are ALIKE in one number: how much single acts still better on them, to a factor `q`. Which acts these are may differ.
* `reads`: it is enough that the own acts, home and what is still to better read the memory, and the memory foretells its own next value. Then rounds begun at one moment with one value are the same (`q = 1`). A round's hanging on the acts left is in `q`, and in `w` for those cut short.
* If all records are alike in that number, home may be everywhere: `τ = 1`, `h = 0`.
* `inn_again`: `UntilWrongHeld.no_past` says nothing is come to twice where a place holds the past, and so `HeldPlan.Near` fails. That is no objection here: `Near` asks for one place, home is a set. There a clock grows for ever, any agent is home every 2 acts, and what is lacking is bounded by one round. `tremble` alone has `(2 / ε) ^ (N / 2)`. If home is a single record, the objection holds.

**If nothing comes back.** Two things then fail, and they are not the same.
* `climbs`: `C` has no bound. Each wrong act costs at most 1 in all of the life, and one agent is met `((2 - ε) / ε) ^ n` times as often where it goes as the other, trembling as much. But that is `C` over places. At any one moment to climb betters by the same from every step, so a memory that keeps nothing has `C = 1` and `δ = 0` in `covered_own` (by hand). (If each step has a right act of its own, of two, about `N / 6` of `N / 2` is lost by trying, by hand.)
* `never_back`: a new place each moment, with one right act, told or shown nothing before. `C = 1`, each place is harmless, each answer is shown after the act, and yet ANY agent lacks `1 - 1 / |A|` of all, in the mean over the worlds. What never falls is what is left to better. All the pay in the first act: a door for good.
* `comes_back`: if the right act hangs on one of `|M|` values, at most `|M| (|A| - 1)` acts are wrong, in however long a life and whatever order.
* So for finding WHICH act betters, values must come back only where the answers don't hang together: then one pays for each different value met, whoever acts (`UntilWrongAgain.first_times`). Where one rule serves all of them nothing need come back, and one act is wrong in all (`UntilWrongAgain.one_rule`).

**Who goes on learning** is one agent here: its weights are part of the record, and `gain` is by its own later acts, later learning with them. **`met_again` holds for it but gives it nothing.** `q` has to cover the first round as well as the last, so it grows by as much as what is left falls (`UntilWrongAgain.as_at_first`): the bound is for who has little left to better from the start. `UntilWrongAgain.homes` asks for alike rounds only under the same value read at home, and needs no `τ`. For learning, rounds may be compared only while what is known stands still, as in `BamdpBetween`. For `pooled` the drift costs `v w`: 0.01 an act for `v = 1e-4` and windows of 100.

**Sizes** (`D = 1`, `q = 1`, 4 acts, `τ = 100`, best `ε`). For what is left an act at 1e-6 of an act's pay, 0.04 an act is lacking for `h = 1`, and 0.22 for `h = 2`. So `h` is all that matters, and what is left must be very small.

What it does not say.
* `Back` is asked of the own trembling way from every record there is, not only those it meets. A body that falls and stays down has none.
* `h` counts the other's changes until it is home. If the best never comes home, that is over all of its life. As in `stairs`, one may take a nearer agent in place of the best.
* How `left` falls. `comes_back` is for acts that pay at once and don't change what comes; what is found by trying in a life with moves isn't here.
* That a memory's values do come back, or how to have it so.
* `alike` can't be seen by the agent beforehand.

Beside the older files. `NoChance.one_life`, `Loops.one_life` and `HeldPlan.sure_near` need a way back to EVERY place, for an agent that plans. Here one set is enough, no plan is made, and the price is the factor `(|A| / ε) ^ h`. `BamdpReturn` is on something else, a state that goes back to its claims at birth. `BamdpNearReturn` has what a near return tells of a claim.
Known in kind: rounds between returns (regeneration, renewal reward), ratio of visits (Kakade, Langford 2002), diameter (Jaksch, Ortner, Auer 2010).
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace MetAgain
open Ladder LossyMemory ActByAct

/-! ### Visits put together over moments -/

section Pooled
variable {H A O M : Type*} [Fintype O] {L : Life H A O} {α σ : ℕ → H → A} {N : ℕ} {h₀ : H} {k : ℕ → H → M} [DecidableEq M]

/-- How often `σ` comes to act where the key reads `μ`, over all the life, in the mean. The key may read the acts left, or not, or coarsely. -/
noncomputable def often (L : Life H A O) (σ : ℕ → H → A) (k : ℕ → H → M) (N : ℕ) (h₀ : H) (μ : M) : ℝ := toll L σ (fun n h => if k n h = μ then 1 else 0) N h₀

/-- What act `a` betters where the key reads `μ`, added up over the own way. -/
noncomputable def adds (L : Life H A O) (α : ℕ → H → A) (k : ℕ → H → M) (N : ℕ) (h₀ : H) (μ : M) (a : A) : ℝ := toll L α (fun n h => if k n h = μ then gain L α n h a else 0) N h₀

lemma often_nonneg (μ : M) : 0 ≤ often L σ k N h₀ μ := toll_nonneg (fun _ _ => by split_ifs <;> norm_num) _ _

lemma by_key [Fintype M] (g : M → ℝ) : toll L σ (fun n h => g (k n h)) N h₀ = ∑ μ, g μ * often L σ k N h₀ μ := by
  have : (fun n h => g (k n h)) = fun n h => ∑ μ, g μ * if k n h = μ then 1 else 0 := by funext n h; simp
  rw [this, toll_sum]; exact sum_congr rfl fun μ _ => toll_mul (e := fun n h => if k n h = μ then 1 else 0) (g μ) N h₀

variable [Fintype A] [Nonempty A]

/-- All that single acts still better on the own way, one act for each value of the key. -/
noncomputable def rest [Fintype M] (L : Life H A O) (α : ℕ → H → A) (k : ℕ → H → M) (N : ℕ) (h₀ : H) : ℝ := ∑ μ, max 0 (univ.sup' univ_nonempty (adds L α k N h₀ μ))

/-- **Visits in all.** As `covered_own`, with any key in place of memory and acts left. `C` is over how often a value is met in all. The price: what an act betters may differ by `δ` between any two moments and records that the key holds for the same. -/
theorem pooled [Fintype M] {C δ : ℝ} (hC0 : 0 ≤ C) (hC : ∀ μ, often L σ k N h₀ μ ≤ C * often L α k N h₀ μ)
    (like : ∀ n h n' h', Way L σ N h₀ (n + 1) h → Way L α N h₀ (n' + 1) h' → k n h = k n' h' → gain L α n h (σ n h) ≤ gain L α n' h' (σ n h) + δ) :
    earn L σ N h₀ - earn L α N h₀ ≤ C * rest L α k N h₀ + N * δ := by
  set t : M → ℝ := fun μ => max 0 (univ.sup' univ_nonempty (adds L α k N h₀ μ))
  set g : M → ℝ := fun μ => t μ / often L α k N h₀ μ with hg
  have g0 : ∀ μ, 0 ≤ g μ := fun μ => div_nonneg (le_max_left _ _) (often_nonneg _)
  have key : ∀ n h, Way L σ N h₀ (n + 1) h → gain L α n h (σ n h) ≤ g (k n h) + δ := fun n h hh => by
    have p1 : 0 < often L σ k N h₀ (k n h) := toll_pos (fun _ _ => by split_ifs <;> norm_num) hh (by simp)
    have p2 : 0 < often L α k N h₀ (k n h) := by
      refine (often_nonneg _).lt_of_ne fun h0 => ?_
      have := hC (k n h); rw [← h0, mul_zero] at this; linarith
    rw [← sub_le_iff_le_add, hg, le_div_iff₀ p2]
    refine le_trans ?_ (le_max_right _ _)
    refine le_trans ?_ (le_sup' (adds L α k N h₀ (k n h)) (mem_univ (σ n h)))
    rw [often, ← toll_mul]
    refine toll_le (fun n' h' hh' => ?_) N h₀ .start
    by_cases hc : k n' h' = k n h
    · have := like _ h _ h' hh hh' hc.symm
      simp only [hc, ite_true]; linarith
    · simp [hc]
  have h1 := toll_le key N h₀ .start
  rw [toll_gain, toll_add, by_key, toll_const] at h1
  refine h1.trans (add_le_add ?_ le_rfl)
  rw [rest, mul_sum]
  refine sum_le_sum fun μ _ => ?_
  refine (mul_le_mul_of_nonneg_left (hC μ) (g0 μ)).trans (le_of_eq_of_le (by ring : _ = C * (g μ * often L α k N h₀ μ)) (mul_le_mul_of_nonneg_left ?_ hC0))
  rw [hg]; rcases (often_nonneg (L := L) (σ := α) (k := k) (N := N) (h₀ := h₀) μ).lt_or_eq with h | h
  · exact (div_mul_cancel₀ _ h.ne').le
  · rw [← h]; simp [t]

/-- **A slow drift.** If what an act betters moves by at most `v` for each act the moments lie apart, moments are put together in windows of `w` acts at a price of `v w` an act. -/
theorem drift {m : H → M} [Fintype M] {C v : ℝ} {w : ℕ} (hw : 0 < w) (hv : 0 ≤ v) (hC0 : 0 ≤ C) (hC : ∀ μ, often L σ (fun n h => ((Fin.ofNat (N + 1) (n / w), m h) : Fin (N + 1) × M)) N h₀ μ ≤ C * often L α (fun n h => (Fin.ofNat (N + 1) (n / w), m h)) N h₀ μ)
    (slow : ∀ n h n' h' a, Way L σ N h₀ (n + 1) h → Way L α N h₀ (n' + 1) h' → m h = m h' → gain L α n h a ≤ gain L α n' h' a + v * |(n : ℝ) - n'|) :
    earn L σ N h₀ - earn L α N h₀ ≤ C * rest L α (fun n h => ((Fin.ofNat (N + 1) (n / w), m h) : Fin (N + 1) × M)) N h₀ + N * (v * w) := by
  have lt : ∀ {π : ℕ → H → A} {n h}, Way L π N h₀ n h → n ≤ N := fun h => by
    induction h with
    | start => exact le_rfl
    | next _ _ _ ih => omega
  refine pooled hC0 hC fun n h n' h' hh hh' e => (slow n h n' h' _ hh hh' (Prod.mk.inj e).2).trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left ?_ hv))
  have e1 := congrArg Fin.val (Prod.mk.inj e).1
  have l1 := lt hh; have l2 := lt hh'
  simp only [Fin.ofNat_eq_cast, Fin.val_natCast] at e1
  rw [Nat.mod_eq_of_lt (by have := Nat.div_le_self n w; omega), Nat.mod_eq_of_lt (by have := Nat.div_le_self n' w; omega)] at e1
  have a1 := Nat.div_add_mod n w; have a2 := Nat.div_add_mod n' w
  have b1 := Nat.mod_lt n hw; have b2 := Nat.mod_lt n' hw
  rw [e1] at a1
  have c1 : (n : ℝ) ≤ n' + w := by exact_mod_cast (by omega : n ≤ n' + w)
  have c2 : (n' : ℝ) ≤ n + w := by exact_mod_cast (by omega : n' ≤ n + w)
  rw [abs_le]; constructor <;> linarith
end Pooled

/-! ### Rounds from home to home -/

section Rounds
variable {H A O : Type*} [Fintype O] {home : H → Prop} [DecidablePred home] {f : ℕ → H → ℝ}

/-- What `f` adds up to until the next time at home; at home nothing. -/
noncomputable def away (L : Life H A O) (α : ℕ → H → A) (home : H → Prop) [DecidablePred home] (f : ℕ → H → ℝ) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => if home h then 0 else f n h + ∑ o, L.p h (α n h) o * away L α home f n (L.next h (α n h) o)

/-- One round: from here, with this act, until the next time at home. -/
noncomputable def round (L : Life H A O) (α : ℕ → H → A) (home : H → Prop) [DecidablePred home] (f : ℕ → H → ℝ) (n : ℕ) (h : H) : ℝ := f n h + ∑ o, L.p h (α n h) o * away L α home f n (L.next h (α n h) o)

lemma away_nonneg {L : Life H A O} {α : ℕ → H → A} (hf : ∀ n h, 0 ≤ f n h) : ∀ (n : ℕ) h, 0 ≤ away L α home f n h
  | 0, _ => le_rfl
  | n + 1, h => by
    rw [away]; split_ifs
    · exact le_rfl
    · exact add_nonneg (hf _ _) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (away_nonneg hf n _))

/-- **It comes home.** `T n h` acts in the mean at most, and a round from home takes `τ`. -/
structure Back (L : Life H A O) (α : ℕ → H → A) (home : H → Prop) (T : ℕ → H → ℝ) (τ : ℝ) : Prop where
  pos : ∀ n h, 0 ≤ T n h
  off : ∀ n h, ¬home h → 1 + ∑ o, L.p h (α n h) o * T n (L.next h (α n h) o) ≤ T (n + 1) h
  on : ∀ n h, home h → 1 + ∑ o, L.p h (α n h) o * T n (L.next h (α n h) o) ≤ τ

/-- **Who comes home in `τ` acts goes `N / τ` rounds.** Each finds at least `c`, but for those begun with `w` acts left or fewer. -/
theorem goes_round {L : Life H A O} {α : ℕ → H → A} {T : ℕ → H → ℝ} {τ c : ℝ} {w : ℕ} (B : Back L α home T τ) (hτ : 0 < τ) (hf : ∀ n h, 0 ≤ f n h) (hc : 0 ≤ c) (finds : ∀ n h, w ≤ n → home h → c ≤ round L α home f n h) :
    ∀ (n : ℕ) h, away L α home f n h + c * (n - w - if home h then 0 else T n h) / τ ≤ toll L α f n h
  | 0, h => by
    have h1 : (0 : ℝ) ≤ if home h then 0 else T 0 h := by split_ifs <;> [exact le_rfl; exact B.pos _ _]
    have : c * (((0 : ℕ) : ℝ) - w - if home h then 0 else T 0 h) / τ ≤ 0 := div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hc (by push_cast; linarith [(Nat.cast_nonneg w : (0 : ℝ) ≤ w)])) hτ.le
    simp only [away, toll]; linarith
  | n + 1, h => by
    have ih : ∑ o, L.p h (α n h) o * (away L α home f n (L.next h (α n h) o) + c * (n - w - T n (L.next h (α n h) o)) / τ) ≤ ∑ o, L.p h (α n h) o * toll L α f n (L.next h (α n h) o) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (le_trans (add_le_add le_rfl (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (by have := B.pos n (L.next h (α n h) o); split_ifs <;> linarith) hc) hτ.le)) (goes_round B hτ hf hc finds n _)) (L.nn _ _ _)
    set E := ∑ o, L.p h (α n h) o * T n (L.next h (α n h) o) with hE
    have e : ∑ o, L.p h (α n h) o * (away L α home f n (L.next h (α n h) o) + c * (n - w - T n (L.next h (α n h) o)) / τ) = ∑ o, L.p h (α n h) o * away L α home f n (L.next h (α n h) o) + c * (n - w - E) / τ := by
      simp only [mul_add, sum_add_distrib]; congr 1
      have : ∀ o, L.p h (α n h) o * (c * (n - w - T n (L.next h (α n h) o)) / τ) = c * (n - w) / τ * L.p h (α n h) o - c / τ * (L.p h (α n h) o * T n (L.next h (α n h) o)) := fun o => by ring
      simp only [this, sum_sub_distrib, ← mul_sum, L.one]; ring
    rw [e] at ih
    have r0 : 0 ≤ ∑ o, L.p h (α n h) o * away L α home f n (L.next h (α n h) o) := sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (away_nonneg hf n _)
    have r1 : ∑ o, L.p h (α n h) o * away L α home f n (L.next h (α n h) o) ≤ ∑ o, L.p h (α n h) o * toll L α f n (L.next h (α n h) o) := by
      refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (L.nn _ _ _)
      have : ∀ (n : ℕ) h, away L α home f n h ≤ toll L α f n h := fun n => by
        induction n with
        | zero => intro h; exact le_rfl
        | succ n ih => intro h; rw [away, toll]; split_ifs
                       · exact add_nonneg (hf _ _) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nonneg hf n _))
                       · exact add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _) (L.nn _ _ _))
      exact this _ _
    rw [away, toll]
    by_cases hh : home h
    · simp only [hh, ite_true]; push_cast
      by_cases hw : w ≤ n
      · have h1 := finds n h hw hh
        have h2 := B.on n h hh
        rw [round] at h1
        have h3 : c * (n + 1 - w - 0) / τ ≤ c + c * (n - w - E) / τ := by
          rw [add_div' _ _ _ hτ.ne', div_le_div_iff_of_pos_right hτ]; have := mul_le_mul_of_nonneg_left h2 hc; linarith
        linarith
      · have h1 : (n : ℝ) + 1 ≤ w := by exact_mod_cast (by omega : n + 1 ≤ w)
        have h2 : c * (n + 1 - w - 0) / τ ≤ 0 := div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hc (by linarith)) hτ.le
        have := hf n h; linarith
    · simp only [hh, ite_false]; push_cast
      have h3 : c * (n + 1 - w - T (n + 1) h) / τ ≤ c * (n - w - E) / τ := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (by have := B.off n h hh; linarith) hc) hτ.le
      linarith

/-- **What has to come back.** The own acts, home and `f` read a memory, and the memory foretells its own next value. Then a round finds the same from any two records with the same value, whatever else is in them. -/
theorem reads {M : Type*} {L : Life H A O} {m : H → M} {α : ℕ → M → A} {f : ℕ → M → ℝ} {home : M → Prop} [DecidablePred home] (own : ∀ h h' a, m h = m h' → ∀ F : M → ℝ, step L h a (F ∘ m) = step L h' a (F ∘ m)) (n : ℕ) {h h' : H} (e : m h = m h') :
    round L (fun n h => α n (m h)) (fun h => home (m h)) (fun n h => f n (m h)) n h = round L (fun n h => α n (m h)) (fun h => home (m h)) (fun n h => f n (m h)) n h' := by
  classical
  have key : ∀ n : ℕ, ∃ F : M → ℝ, away L (fun n h => α n (m h)) (fun h => home (m h)) (fun n h => f n (m h)) n = F ∘ m := fun n => by
    induction n with
    | zero => exact ⟨fun _ => 0, rfl⟩
    | succ n ih =>
      obtain ⟨F, hF⟩ := ih
      refine ⟨fun μ => if h : ∃ x, m x = μ then away L (fun n h => α n (m h)) (fun h => home (m h)) (fun n h => f n (m h)) (n + 1) h.choose else 0, funext fun x => ?_⟩
      have hx : ∃ y, m y = m x := ⟨x, rfl⟩
      simp only [Function.comp, hx, dite_true]
      simp only [away, hx.choose_spec, hF]
      split_ifs
      · rfl
      · congr 1; exact own _ _ _ hx.choose_spec.symm F
  obtain ⟨F, hF⟩ := key n
  simp only [round, e, hF]; congr 1; exact own _ _ _ e F
end Rounds

/-! ### The count of changes begins anew at home -/

section Anew
variable {H A O : Type*} [Fintype O] [Fintype A] [Nonempty A] [DecidableEq A] {L : Life H A O} {α σ : ℕ → H → A} {ε : ℝ} {h0 : 0 ≤ ε} {h1 : ε ≤ 1} {home : H → Prop} [DecidablePred home]

/-- As `Changes`, but only until the next time at home: `b n h` is a bound on the changes that matter before that. -/
structure Between (L : Life H A O) (α σ : ℕ → H → A) (home : H → Prop) (b : ℕ → H → ℕ) : Prop where
  keep : ∀ n h a o, ¬home (L.next h a o) → b n (L.next h a o) ≤ b (n + 1) h
  count : ∀ n h, (∀ f, step L h (σ n h) f = step L h (α n h) f) ∨ ∀ o, ¬home (L.next h (σ n h) o) → b n (L.next h (σ n h) o) < b (n + 1) h

/-- One act: a factor `|A| / ε` if it is a change that matters. `F` is nothing at home. -/
lemma one_act (hε : 0 < ε) {F : H → ℝ} (F0 : ∀ x, 0 ≤ F x) (Fh : ∀ x, home x → F x = 0) {u : H → ℕ} {B : ℕ} {h : H} {a a' : A} (keep : ∀ b o, ¬home (L.next h b o) → u (L.next h b o) ≤ B)
    (count : (∀ f, step L h a f = step L h a' f) ∨ ∀ o, ¬home (L.next h a o) → u (L.next h a o) < B) :
    ∑ x, (shake L ε h0 h1).p h a x * ((Fintype.card A / ε) ^ u ((shake L ε h0 h1).next h a x) * F ((shake L ε h0 h1).next h a x)) ≤ (Fintype.card A / ε) ^ B * ∑ x, (shake L ε h0 h1).p h a' x * F ((shake L ε h0 h1).next h a' x) := by
  have hA := card_pos' (A := A)
  have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
  set r : ℝ := Fintype.card A / ε with hr
  have r1 : 1 ≤ r := by rw [hr, one_le_div hε]; linarith
  have rε : r * (ε / Fintype.card A) = 1 := by rw [hr]; field_simp
  have s0 : ∀ b, 0 ≤ step L h b F := fun b => sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (F0 _)
  have up : ∀ (b) (j : ℕ), (∀ o, ¬home (L.next h b o) → u (L.next h b o) ≤ j) → step L h b (fun x => r ^ u x * F x) ≤ r ^ j * step L h b F := fun b j hj => by
    rw [step, step, mul_sum]
    refine sum_le_sum fun o _ => ?_
    by_cases hh : home (L.next h b o)
    · rw [Fh _ hh]; simp
    · have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hj o hh)) (F0 (L.next h b o))) (L.nn h b o)
      linarith
  have e : ∀ a (G : H → ℝ), ∑ x, (shake L ε h0 h1).p h a x * G ((shake L ε h0 h1).next h a x) = (1 - ε) * step L h a G + ε / Fintype.card A * ∑ b, step L h b G := fun a G => shake_sum h a fun b o => G (L.next h b o)
  rw [e a fun x => r ^ u x * F x, e a' F, mul_add]
  have q0 : 0 ≤ ε / Fintype.card A := div_nonneg h0 hA.le
  have all : ∀ b, step L h b (fun x => r ^ u x * F x) ≤ r ^ B * step L h b F := fun b => up b B (keep b)
  have h6 : 0 ≤ r ^ B * ((1 - ε) * step L h a' F) := mul_nonneg (by positivity) (mul_nonneg (sub_nonneg.2 h1) (s0 _))
  rcases count with hs | hs
  · have h2 := mul_le_mul_of_nonneg_left (all a) (sub_nonneg.2 h1)
    have h3 := mul_le_mul_of_nonneg_left (sum_le_sum fun b (_ : b ∈ univ) => all b) q0
    rw [← mul_sum] at h3; rw [hs F] at h2; linarith
  · rcases Nat.eq_zero_or_pos B with hB | hB
    · have z : step L h a (fun x => r ^ u x * F x) = 0 := sum_eq_zero fun o _ => by
        beta_reduce; rw [Fh (L.next h a o) (by by_contra hn; have := hs o hn; omega)]; simp
      have h3 := mul_le_mul_of_nonneg_left (sum_le_sum fun b (_ : b ∈ univ) => all b) q0
      rw [← mul_sum] at h3; rw [z]; linarith
    · obtain ⟨j, hj⟩ : ∃ j, B = j + 1 := ⟨B - 1, by omega⟩
      have h2 := up a j fun o ho => by have := hs o ho; omega
      have h3 := mul_le_mul_of_nonneg_left (sum_le_sum fun b (_ : b ∈ univ.erase a) => all b) q0
      rw [← mul_sum] at h3
      rw [← add_sum_erase univ _ (mem_univ a), ← add_sum_erase univ (fun b => step L h b F) (mem_univ a)]
      set x := step L h a F
      have h4 : (1 - ε + ε / Fintype.card A) * step L h a (fun x => r ^ u x * F x) ≤ r ^ j * x := by
        have c1 : 1 - ε + ε / Fintype.card A ≤ 1 := by have : ε / Fintype.card A ≤ ε := div_le_self h0 hA1
                                                       linarith
        exact (mul_le_mul_of_nonneg_left h2 (by linarith)).trans (mul_le_of_le_one_left (mul_nonneg (by positivity) (s0 _)) c1)
      have h5 : r ^ B * (ε / Fintype.card A * x) = r ^ j * x := by rw [hj, pow_succ]; linear_combination r ^ j * x * rε
      linarith

/-- **Whatever another agent meets, in one round of the own way.** `c`: what `f` adds up to on a round of the own trembling way, from home to home. `h`: the changes that matter between two times that `σ` is at home. Over all of the life `σ` meets no more than `N (|A| / ε) ^ h c`, and what is on the way to the first time at home. -/
theorem one_round {b : ℕ → H → ℕ} (hb : Between L α σ home b) {h : ℕ} (hh : ∀ n x, b n x ≤ h) (hε : 0 < ε) {f : ℕ → H → ℝ} (hf : ∀ n x, 0 ≤ f n x) {c : ℝ} (c0 : 0 ≤ c) (hc : ∀ n x, home x → round (shake L ε h0 h1) α home f n x ≤ c) : ∀ (n : ℕ) x,
    toll (shake L ε h0 h1) σ f n x ≤ (Fintype.card A / ε) ^ b n x * away (shake L ε h0 h1) α home f n x + n * ((Fintype.card A / ε) ^ h * c)
  | 0, x => by simp [toll, away]
  | n + 1, x => by
    have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
    have r1 : (1 : ℝ) ≤ Fintype.card A / ε := by rw [one_le_div hε]; linarith
    set r : ℝ := Fintype.card A / ε
    set S := shake L ε h0 h1
    have h2 : ∑ y, S.p x (σ n x) y * toll S σ f n (S.next x (σ n x) y) ≤ ∑ y, S.p x (σ n x) y * (r ^ b n (S.next x (σ n x) y) * away S α home f n (S.next x (σ n x) y)) + n * (r ^ h * c) := by
      refine (sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (one_round hb hh hε hf c0 hc n _) (S.nn _ _ _)).trans (le_of_eq ?_)
      simp only [mul_add, sum_add_distrib, ← sum_mul, S.one, one_mul]; rfl
    have h3 := one_act (h0 := h0) (h1 := h1) hε (away_nonneg (L := S) (α := α) (home := home) hf n) (fun y hy => by cases n <;> simp [away, hy]) (u := b n) (B := b (n + 1) x) (a := σ n x) (a' := α n x) (hb.keep n x) (hb.count n x)
    have h4 : f n x ≤ r ^ b (n + 1) x * f n x := le_mul_of_one_le_left (hf _ _) (one_le_pow₀ r1)
    have h5 : toll S σ f (n + 1) x ≤ r ^ b (n + 1) x * round S α home f n x + n * (r ^ h * c) := by rw [toll, round, mul_add]; linarith
    refine h5.trans ?_
    rw [away]; split_ifs with hx
    · have r0 : 0 ≤ round S α home f n x := add_nonneg (hf _ _) (sum_nonneg fun _ _ => mul_nonneg (S.nn _ _ _) (away_nonneg hf n _))
      have := (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hh (n + 1) x)) r0).trans (mul_le_mul_of_nonneg_left (hc n x hx) (by positivity : 0 ≤ r ^ h))
      push_cast; linarith
    · have : 0 ≤ r ^ h * c := by positivity
      rw [round]; push_cast; linarith

/-- **Met again.** One life, no break, begun at home. Between two times at home the other agent makes at most `h` changes that matter; the own trembling way is home again in `τ` acts in the mean; and its rounds are alike: what single acts still better on one is at most `q` times that on another, whatever the record and the moment, if `w` acts are left. Then what the best is ahead by is `ε N D`, and `q τ (|A| / ε) ^ h` times what single acts still better on the own way, and once `w c`. -/
theorem met_again {b : ℕ → H → ℕ} (hb : Between L α σ home b) {h : ℕ} (hh : ∀ n x, b n x ≤ h) (hε : 0 < ε) {D : ℝ} (hD : ∀ n h, ∑ a, price L (earn L σ) n h a ≤ Fintype.card A * D) {g : ℕ → H → ℝ} (g0 : ∀ n x, 0 ≤ g n x)
    {T : ℕ → H → ℝ} {τ : ℝ} (hτ : 0 < τ) (B : Back (shake L ε h0 h1) α home T τ) {c q : ℝ} (c0 : 0 ≤ c) (q0 : 0 < q) {w : ℕ} (hc : ∀ n x, home x → round (shake L ε h0 h1) α home g n x ≤ c)
    (alike : ∀ n x, w ≤ n → home x → c ≤ q * round (shake L ε h0 h1) α home g n x) (N : ℕ) {x : H} (hx : home x) (hg : ∀ n y, Way (shake L ε h0 h1) σ N x (n + 1) y → gain (shake L ε h0 h1) α n y (σ n y) ≤ g n y) :
    earn L σ N x - earn (shake L ε h0 h1) α N x ≤ ε * N * D + (Fintype.card A / ε) ^ h * (q * τ * toll (shake L ε h0 h1) α g N x + w * c) := by
  have hA := card_pos' (A := A)
  have t1 := shaken (h0 := h0) (h1 := h1) hD N x
  have t2 := (toll_le hg N x .start).trans (one_round hb hh hε g0 c0 hc N x)
  have z : away (shake L ε h0 h1) α home g N x = 0 := by cases N <;> simp [away, hx]
  rw [toll_gain, z, mul_zero, zero_add] at t2
  have t3 := goes_round B hτ g0 (c := c / q) (by positivity) (fun n y hn hy => (div_le_iff₀' q0).2 (alike n y hn hy)) N x
  rw [z, zero_add] at t3; simp only [hx, ite_true, sub_zero] at t3
  rw [div_le_iff₀ hτ, div_mul_eq_mul_div, div_le_iff₀ q0] at t3
  have t4 : (N : ℝ) * c ≤ q * τ * toll (shake L ε h0 h1) α g N x + w * c := by linarith
  have t5 := mul_le_mul_of_nonneg_left t4 (show 0 ≤ (Fintype.card A / ε) ^ h by positivity)
  linarith
end Anew

/-! ### A record that never comes back, and a home that does -/

section Inn
open UntoldPrior (gives)

/-- Rooms for ever. Outside every act pays 1/2 and `true` goes in; inside `true` pays 1 and `false` nothing, and one is outside again. The place holds a clock, so none is ever come to twice. -/
noncomputable def inn : Life (ℕ × Bool) Bool Unit := ⟨fun _ _ _ => 1, fun x a _ => (x.1 + 1, !x.2 && a), fun x a _ => gives x.2 a, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

def well : ℕ → ℕ × Bool → Bool := fun _ _ => true

lemma inn_step (n k i) : earn inn well (n + 1) (k, i) = (if i then 1 else 1 / 2) + earn inn well n (k + 1, !i) := by simp [earn, inn, well, gives]

lemma inn_apart : ∀ (n k : ℕ), 0 ≤ earn inn well n (k, true) - earn inn well n (k, false) ∧ earn inn well n (k, true) - earn inn well n (k, false) ≤ 1 / 2
  | 0, k => by simp [earn]
  | n + 1, k => by
    have := inn_apart n (k + 1)
    rw [inn_step, inn_step]; simp only [Bool.not_true, Bool.not_false, ite_true, Bool.false_eq_true, ite_false]; constructor <;> linarith

/-- **No place is met twice, and all is well.** The clock only grows. But every agent, trembling or not, that may read it, is outside again after 2 acts at most, and one change matters between. So for ANY agent: what it lacks to the best is at most `ε / 2` an act, and `2 / ε` times what single acts still better on ONE round. `tremble` alone has `(2 / ε) ^ (N / 2)` there. -/
theorem inn_again {ε : ℝ} (hε : 0 < ε) (h1 : ε ≤ 1) (α : ℕ → ℕ × Bool → Bool) : (∀ x a o, x.1 < (inn.next x a o).1) ∧
    Back (shake inn ε hε.le h1) α (fun x => x.2 = false) (fun _ x => if x.2 then 1 else 0) 2 ∧
    ∀ {g : ℕ → ℕ × Bool → ℝ}, (∀ n x, 0 ≤ g n x) → (∀ n x a, gain (shake inn ε hε.le h1) α n x a ≤ g n x) → ∀ {c : ℝ}, 0 ≤ c → (∀ n x, x.2 = false → round (shake inn ε hε.le h1) α (fun x => x.2 = false) g n x ≤ c) →
      ∀ N k, earn inn well N (k, false) - earn (shake inn ε hε.le h1) α N (k, false) ≤ N * (ε / 2 + 2 / ε * c) := by
  refine ⟨fun x a o => Nat.lt_succ_self _, ⟨fun _ _ => by split_ifs <;> norm_num, fun n x hx => ?_, fun n x _ => ?_⟩, fun {g} g0 hg {c} c0 hc N k => ?_⟩
  · have hx : x.2 = true := by simpa using hx
    simp [shake, inn, hx]
  · have : ∑ o, (shake inn ε hε.le h1).p x (α n x) o * (if ((shake inn ε hε.le h1).next x (α n x) o).2 then (1 : ℝ) else 0) ≤ ∑ o, (shake inn ε hε.le h1).p x (α n x) o * 1 :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by split_ifs <;> norm_num) ((shake inn ε hε.le h1).nn _ _ _)
    simp only [mul_one, (shake inn ε hε.le h1).one] at this; linarith
  · have hb : Between inn α well (fun x => x.2 = false) fun _ x => if x.2 then 0 else 1 := by
      refine ⟨fun n x a o hh => ?_, fun n x => ?_⟩
      · obtain ⟨j, i⟩ := x; cases i <;> cases a <;> simp [inn] at hh ⊢
      · obtain ⟨j, i⟩ := x; cases i
        · right; intro o _; simp [inn, well]
        · left; intro f; simp [step, inn]
    have hD : ∀ n x, ∑ a, price inn (earn inn well) n x a ≤ Fintype.card Bool * (1 / 2 : ℝ) := fun n x => by
      obtain ⟨j, i⟩ := x
      have p : ∀ a, price inn (earn inn well) n (j, i) a = earn inn well (n + 1) (j, i) - (gives i a + earn inn well n (j + 1, !i && a)) := fun a => by simp [price, inn]
      have := inn_apart n (j + 1)
      rw [Fintype.sum_bool, p, p, inn_step]
      cases i <;> simp [gives]
      linarith
    have t1 := shaken (h0 := hε.le) (h1 := h1) hD N (k, false)
    have t2 := (toll_le (fun n x _ => hg n x (well n x)) N (k, false) .start).trans (one_round (h0 := hε.le) (h1 := h1) hb (h := 1) (fun _ _ => by split_ifs <;> norm_num) hε g0 c0 hc N (k, false))
    have z : away (shake inn ε hε.le h1) α (fun x => x.2 = false) g N (k, false) = 0 := by cases N <;> simp [away]
    rw [toll_gain, z] at t2; simp at t2; linarith
end Inn

/-! ### Harmless places, and no bound on how much more often -/

section Climb

/-- `true` goes one up, `false` waits. An act pays `v` for each step one is up. No step is come to again once left. -/
def climb (v : ℝ) : Life ℕ Bool Unit := ⟨fun _ _ _ => 1, fun j a _ => if a then j + 1 else j, fun j _ _ => v * j, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

lemma climb_up (v : ℝ) : ∀ n j : ℕ, earn (climb v) (fun _ _ => true) n (j + 1) = earn (climb v) (fun _ _ => true) n j + n * v
  | 0, j => by simp [earn]
  | n + 1, j => by
    have h : ∀ j, earn (climb v) (fun _ _ => true) (n + 1) j = v * j + earn (climb v) (fun _ _ => true) n (j + 1) := fun j => by simp [earn, climb]
    rw [h, h, climb_up v n (j + 1)]; push_cast; ring

/-- **Each act harmless, and no bound.** With `v = 1 / N` a wrong act costs 1 at most of all the life. Yet `n` acts on, the one that climbs is `n` up with chance `(1 - ε / 2) ^ n`, and the one that waits, trembling as much, with `(ε / 2) ^ n`. -/
theorem climbs {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) : (∀ (N n j : ℕ) a, n ≤ N → 0 < N → price (climb (1 / N)) (earn (climb (1 / N)) fun _ _ => true) n j a ≤ 1) ∧
    ∀ (v : ℝ) (a : Bool) (n : ℕ), meets (shake (climb v) ε h0 h1) (fun _ _ => a) id (n + 1) 0 0 n = (if a then 1 - ε / 2 else ε / 2) ^ n := by
  refine ⟨fun N n j a hn hN => ?_, fun v a n => ?_⟩
  · have hN' : (0 : ℝ) < N := by exact_mod_cast hN
    have h2 : (n : ℝ) * (1 / N) ≤ 1 := by rw [mul_one_div, div_le_one hN']; exact_mod_cast hn
    have h3 := climb_up (1 / N) n j
    have p : ∀ v : ℝ, price (climb v) (earn (climb v) fun _ _ => true) n j a = v * j + earn (climb v) (fun _ _ => true) n (j + 1) - (v * j + earn (climb v) (fun _ _ => true) n (if a then j + 1 else j)) := fun v => by simp [price, earn, climb]
    rw [p]; cases a
    · simp only [Bool.false_eq_true, ite_false]; linarith
    · simp only [ite_true]; linarith
  · have st : ∀ (F : ℕ → ℝ) j, ∑ x, (shake (climb v) ε h0 h1).p j a x * F ((shake (climb v) ε h0 h1).next j a x) = (if a then 1 - ε / 2 else ε / 2) * F (j + 1) + (1 - if a then 1 - ε / 2 else ε / 2) * F j := fun F j => by
      
      rw [show ∑ x, (shake (climb v) ε h0 h1).p j a x * F ((shake (climb v) ε h0 h1).next j a x) = _ from shake_sum j a fun b o => F ((climb v).next j b o)]
      cases a <;> simp only [climb, Fintype.sum_bool, univ_unique, sum_singleton, Fintype.card_bool, ite_true, Bool.false_eq_true, ite_false] <;> push_cast <;> ring
    have far : ∀ (n k j : ℕ), j + n < k → toll (shake (climb v) ε h0 h1) (fun _ _ => a) (fun n' x => if n' = 0 ∧ id x = k then 1 else 0) (n + 1) j = 0 := fun n => by
      induction n with
      | zero => intro k j h; rw [toll]; simp [toll]; omega
      | succ n ih => intro k j h; rw [toll, st, ih k (j + 1) (by omega), ih k j (by omega)]; simp
    have go : ∀ (n j : ℕ), toll (shake (climb v) ε h0 h1) (fun _ _ => a) (fun n' x => if n' = 0 ∧ id x = j + n then 1 else 0) (n + 1) j = (if a then 1 - ε / 2 else ε / 2) ^ n := fun n => by
      induction n with
      | zero => intro j; rw [toll]; simp [toll]
      | succ n ih =>
        intro j
        have := ih (j + 1)
        rw [show j + 1 + n = j + (n + 1) by ring] at this
        rw [toll, st, this, far n _ j (by omega), pow_succ, ite_eq_right (by simp)]; ring
    simpa [meets] using go n 0
end Climb

/-! ### If nothing comes back -/

section Never
variable {A : Type*} [Fintype A] [DecidableEq A]

/-- Every moment brings a place of its own, with one act `θ` that is right and pays `v`. After the act the agent is shown which it was. What it does has no effect on what comes. -/
def fresh (v : ℕ → ℝ) (does : List A → A) : (n : ℕ) → (Fin n → A) → List A → ℝ
  | 0, _, _ => 0
  | n + 1, θ, R => (if does R = θ 0 then v R.length else 0) + fresh v does n (Fin.tail θ) (θ 0 :: R)

lemma fresh_mean (v : ℕ → ℝ) (does : List A → A) : ∀ (n : ℕ) R, Fintype.card A * ∑ θ, fresh v does n θ R = (Fintype.card A : ℝ) ^ n * ∑ k ∈ range n, v (R.length + k)
  | 0, R => by simp [fresh]
  | n + 1, R => by
    have h1 : ∑ θ, fresh v does (n + 1) θ R = ∑ a, ∑ θ : Fin n → A, ((if does R = a then v R.length else 0) + fresh v does n θ (a :: R)) := by
      rw [← (Fin.consEquiv fun _ => A).sum_comp, Fintype.sum_prod_type]; simp [Fin.consEquiv, fresh]
    have h2 : ∀ a, Fintype.card A * ∑ θ, fresh v does n θ (a :: R) = (Fintype.card A : ℝ) ^ n * ∑ k ∈ range n, v (R.length + (k + 1)) := fun a => by
      rw [fresh_mean v does n (a :: R)]; congr 1; exact sum_congr rfl fun k _ => by congr 1; simp; ring
    rw [h1]; simp only [sum_add_distrib, mul_add, sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul]
    rw [← mul_sum, sum_ite_eq]; simp only [mem_univ, ite_true]
    rw [mul_sum (f := fun a => ∑ θ, fresh v does n θ (a :: R)), sum_congr rfl fun a _ => h2 a, sum_range_succ']
    simp; ring

/-- **What never comes back can't be learned**, by anyone, even shown the answer each time: `1 - 1 / |A|` of all is lost in the mean over the worlds. What is done changes nothing after it, so each place is harmless and any two agents meet the same: `C = 1`. With `v` all in the first act it is a door for good. -/
theorem never_back [Nonempty A] (v : ℕ → ℝ) (does : List A → A) (N : ℕ) : ∑ θ, (∑ k ∈ range N, v k - fresh v does N θ []) = (Fintype.card A : ℝ) ^ N * ((1 - 1 / Fintype.card A) * ∑ k ∈ range N, v k) := by
  have hA := card_pos' (A := A)
  have h := fresh_mean v does N []
  simp only [List.length_nil, zero_add] at h
  have h2 : ∑ θ, fresh v does N θ [] = (Fintype.card A : ℝ) ^ N * (1 / Fintype.card A * ∑ k ∈ range N, v k) := by field_simp; linarith
  rw [sum_sub_distrib, h2]; simp; ring

variable {M : Type*} [Fintype M] [DecidableEq M]

/-- How often the act was wrong at each value, for the agent that keeps what was right there and else takes the next. -/
def wrongs (e : Fin (Fintype.card A) ≃ A) [NeZero (Fintype.card A)] (θ : M → A) (x : ℕ → M) : ℕ → M → ℕ
  | 0, _ => 0
  | t + 1, μ => wrongs e θ x t μ + if x t = μ ∧ e (Fin.ofNat _ (wrongs e θ x t μ)) ≠ θ μ then 1 else 0

/-- **What does come back can.** Whatever values come, in any order, for however long: `|M| (|A| - 1)` wrong acts in all, reading own pay only. -/
theorem comes_back (e : Fin (Fintype.card A) ≃ A) [NeZero (Fintype.card A)] (θ : M → A) (x : ℕ → M) (N : ℕ) :
    #{t ∈ range N | e (Fin.ofNat _ (wrongs e θ x t (x t))) ≠ θ (x t)} ≤ Fintype.card M * (Fintype.card A - 1) := by
  have h1 : ∀ N, #{t ∈ range N | e (Fin.ofNat _ (wrongs e θ x t (x t))) ≠ θ (x t)} = ∑ μ, wrongs e θ x N μ := fun N => by
    induction N with
    | zero => simp [wrongs]
    | succ N ih =>
      simp only [wrongs, sum_add_distrib, ← ih]
      rw [range_add_one, filter_insert]
      have : ∑ μ, (if x N = μ ∧ e (Fin.ofNat _ (wrongs e θ x N μ)) ≠ θ μ then 1 else 0) = if e (Fin.ofNat _ (wrongs e θ x N (x N))) ≠ θ (x N) then 1 else 0 := by
        rw [sum_eq_single (x N) (fun μ _ hμ => by simp [Ne.symm hμ]) (by simp)]; simp
      rw [this]; split_ifs <;> simp
  have h2 : ∀ N μ, wrongs e θ x N μ ≤ (e.symm (θ μ) : ℕ) := fun N μ => by
    induction N with
    | zero => exact Nat.zero_le _
    | succ N ih =>
      rw [wrongs]; split_ifs with hc
      · refine Nat.lt_of_le_of_ne ih fun he => hc.2 ?_
        rw [he, Fin.ofNat_eq_cast, Fin.cast_val_eq_self, Equiv.apply_symm_apply]
      · exact ih
  rw [h1]
  refine (sum_le_sum fun μ _ => (h2 N μ).trans (Nat.le_sub_one_of_lt (e.symm (θ μ)).2)).trans (by simp)
end Never
end MetAgain
end Bamdp

#print axioms Bamdp.MetAgain.pooled
#print axioms Bamdp.MetAgain.drift
#print axioms Bamdp.MetAgain.goes_round
#print axioms Bamdp.MetAgain.reads
#print axioms Bamdp.MetAgain.one_round
#print axioms Bamdp.MetAgain.met_again
#print axioms Bamdp.MetAgain.inn_again
#print axioms Bamdp.MetAgain.climbs
#print axioms Bamdp.MetAgain.never_back
#print axioms Bamdp.MetAgain.comes_back
