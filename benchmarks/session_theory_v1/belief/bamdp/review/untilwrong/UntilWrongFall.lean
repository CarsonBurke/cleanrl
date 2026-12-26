import BamdpFallWrite

/-!
# A reading of `BamdpFallWrite`

* `cut_bites`, `cut_passes`: nothing is hoped above 5/8 in any room. If what is told is cut at the most there is, as in the files before, and that most is under 3/4, `square` loses nothing. It needs an act somewhere that may pay more than 3/4; with 1 there, all three doubts still pass the cut.
* `on_the_pays_account`: in each episode lost the agent does an act hoped to pay over a half that pays nothing. What `square` loses is at most 3/2 of what its hopes of the pay were too high at its own acts, which every bound here pays already, once for each kind of pay.
* `later`: "whichever slot is given up" holds for a write by the hopes from BEFORE the room was lived. Written after it, with the slot of the part `-1` given up, the next day nothing is told as much as staying: one episode is lost and no more.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FallWrite
namespace Checks
open Ladder Account HeldPlan
open Episodes hiding kept
variable {K : ℕ}

/-- **Cut at the most a room is ever hoped to pay, no act at the door is told as much as staying**, whatever the doubt, the day and what is kept. -/
theorem cut_bites (δ : ℝ → ℝ → ℝ → ℝ) (t : ℕ) (s : Kept K) (e : Fin 4) : (∀ t y, top (hope (K := K) t) y ≤ 5 / 8) ∧ min (told δ t s (some e)) (5 / 8) < told δ t s none := by
  refine ⟨fun t y => sup'_le _ _ fun k _ => ?_, (min_le_right _ _).trans_lt (by simp only [told]; norm_num)⟩
  unfold hope; split_ifs
  · norm_num
  · exact v_high k

/-- **Cut at 1, `square` stands** for all three doubts: its premise on `δ` holds. The words are 0 there, so the cut falls on the doubt alone. -/
theorem cut_passes : (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < min (a + b + c) 1) ∧ (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < min √(a ^ 2 + b ^ 2 + c ^ 2) 1) ∧
    (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < min (a + c) 1) :=
  ⟨fun a b c ha hb hc => lt_min (all_three.1 a b c ha hb hc) (by norm_num), fun a b c ha hb hc => lt_min (all_three.2.1 a b c ha hb hc) (by norm_num), fun a b c ha hb hc => lt_min (all_three.2.2 a b c ha hb hc) (by norm_num)⟩

/-- **The pay's hopes pay for it.** The loss of `square` against the sum of what was hoped of the acts done in the rooms, all of which pay nothing. -/
theorem on_the_pays_account {δ : ℝ → ℝ → ℝ → ℝ} (hδ : ∀ a b c, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < δ a b c) {own : ℕ → Kept K → Option (Fin 4)} (best : ∀ t s a, told δ t s a ≤ told δ t s (own t s))
    (drop : ℕ → Kept K → Fin 4) (n t : ℕ) (s : Kept K) (h : Written t s) (hn : t + n ≤ K + 1) (y : Fin 4) : lost own drop n t s ≤ 3 / 2 * ∑ i ∈ range n, top (hope (K := K) (t + i)) y := by
  rw [square hδ best drop n t s h hn, mul_sum]
  calc (n : ℝ) * (3 / 4) = ∑ _i ∈ range n, (3 / 4 : ℝ) := by simp
    _ ≤ _ := sum_le_sum fun i hi => by
      have := mem_range.1 hi
      rw [top_hope (by omega)]; linarith [v_low (t + i)]

/-- `wrote`, but by the hopes there are once the room was lived. -/
noncomputable def wroteLate (d : Fin 4) (t : ℕ) (s : Kept K) (e : Fin 4) : Kept K :=
  ⟨if e = s.out then d else s.out, Function.update s.z e fun y => Episodes.best (hope (K := K) (t + 1)) y, Function.update s.hi e (so K (t + 1) e)⟩

/-- **One choice of the slot ends it**, if the write comes after what the room showed: the fourth takes the slot it has the part `-1` of. The next day every act at the door is told less than staying, so the agent stays, and learns and changes nothing more. For any doubt that is no more than the sum of the gaps. -/
theorem later {δ : ℝ → ℝ → ℝ → ℝ} (hδ : ∀ a b c, 0 ≤ a → 0 ≤ b → 0 ≤ c → δ a b c ≤ a + b + c) {t : ℕ} (ht : t + 1 ≤ K) {s : Kept K} (h : Written t s) (e : Fin 4) :
    told δ (t + 1) (wroteLate (s.out + 2) t s s.out) (some e) < told δ (t + 1) (wroteLate (s.out + 2) t s s.out) none := by
  set s' := wroteLate (s.out + 2) t s s.out with hs'
  have ne : ∀ o : Fin 4, o + 2 + 1 ≠ o ∧ o + 2 + 2 = o ∧ o + 2 + 3 ≠ o := by decide
  obtain ⟨n1, n2, n3⟩ := ne s.out
  have ho : s'.out = s.out + 2 := by simp [hs', wroteLate]
  have old : ∀ i, i ≠ s.out → low (t + 1) s' i = 0 ∧ s'.hi i = s.hi i := fun i hi => by
    refine ⟨sum_eq_zero fun y _ => ?_, by simp [hs', wroteLate, Function.update_of_ne hi]⟩
    have := (h i hi).1 y
    simp only [hs', wroteLate, Function.update_of_ne hi, hope]
    rw [ite_eq_left (by omega), mul_zero]
  have new : low (t + 1) s' s.out = so K (t + 1) s.out ∧ s'.hi s.out = so K (t + 1) s.out := by
    refine ⟨?_, by simp [hs', wroteLate]⟩
    simp only [low, so, hs', wroteLate, Function.update_self]
    exact sum_congr rfl fun y _ => by rw [Episodes.best_top (hope (K := K) (t + 1)) y]
  have w := so_eq ht s.out
  have w1 := v_low (t + 1); have w2 := v_high (t + 1)
  push_cast at w w1 w2
  by_cases he : e = s'.out
  · subst he
    have g1 := (h _ n1).2; have g3 := (h _ n3).2
    have d := hδ (gap (t + 1) s' (s'.out + 1)) (gap (t + 1) s' (s'.out + 2)) (gap (t + 1) s' (s'.out + 3))
    rw [ho] at d ⊢
    simp only [told, ho, ite_true]
    rw [n2] at d ⊢
    simp only [gap, (old _ n1).1, (old _ n1).2, (old _ n3).1, (old _ n3).2, new.1, new.2, sub_self, sub_zero] at d ⊢
    have := d (by linarith) le_rfl (by linarith)
    linarith
  · simp only [told, ite_eq_right he, gap, add_sub_cancel]
    by_cases h1 : e = s.out
    · subst h1; rw [new.2, w]; linarith
    · rw [(old e h1).2]; linarith [(h e h1).2.2]
end Checks
end FallWrite
end Bamdp

#print axioms Bamdp.FallWrite.Checks.cut_bites
#print axioms Bamdp.FallWrite.Checks.cut_passes
#print axioms Bamdp.FallWrite.Checks.on_the_pays_account
#print axioms Bamdp.FallWrite.Checks.later
