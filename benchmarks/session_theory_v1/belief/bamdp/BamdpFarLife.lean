import BamdpFarAct

/-!
# The loss of a whole life when acts in doubt are tried

No chance, no discount, one state; ends are links.

* `life`: at most `room / log (1 + u / v)` stretches of a life lack anything, `p` directions times logarithms. What the state claims at first is only in the term `Belief.energy P0 w0 θ`; no claim need be high.
* `fair`: the learner sees only what its own acts did. `life_met`: the premises hold for episodes of any length.

What it doesn't say, and what is put in by hand: the learner takes an act in doubt by more than `u` before it goes by its claims, and writes one sum from the last such act on, not every link. `BamdpFarPlain` has the learner without either. `clear` asks for a gap between the best act and the others, and for noise and misfit small against it; continuous acts have no gap. That few episodes are lost in worlds without chance is known (Wen, Van Roy 2013); new here is one stream, ends as links, and noise and misfit in the state.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarLife
open Finset LifeList Far FarAct Gaussian

variable {S A k : Type*} [Fintype A] [Nonempty A] [Fintype k] [DecidableEq k]

/-- What a state is: weights, and the doubt about them. -/
abbrev Mem (k : Type*) := (k → ℝ) × Matrix k k ℝ

open Classical in
/-- The act, from the state and the keys of the acts at hand: one that is in doubt by more than `u`, if there is any; else the best by the claims. -/
noncomputable def act (u : ℝ) (m : Mem k) (φ : A → k → ℝ) : A :=
  if h : ∃ a, u < φ a ⬝ᵥ m.2 *ᵥ φ a then h.choose else (exists_max_image univ (fun a => φ a ⬝ᵥ m.1) univ_nonempty).choose

lemma act_spec (u : ℝ) (m : Mem k) (φ : A → k → ℝ) : u < φ (act u m φ) ⬝ᵥ m.2 *ᵥ φ (act u m φ) ∨ ∀ a, φ a ⬝ᵥ m.2 *ᵥ φ a ≤ u ∧ φ a ⬝ᵥ m.1 ≤ φ (act u m φ) ⬝ᵥ m.1 := by
  by_cases h : ∃ a, u < φ a ⬝ᵥ m.2 *ᵥ φ a
  · left; rw [act, dite_eq_left h]; exact h.choose_spec
  · right; intro a
    refine ⟨not_lt.1 fun g => h ⟨a, g⟩, ?_⟩
    rw [act, dite_eq_right h]
    exact (exists_max_image univ (fun a => φ a ⬝ᵥ m.1) univ_nonempty).choose_spec.2 a (mem_univ a)

open Classical in
/-- The one thing written after a stretch of `T` acts with keys `φ i` and pays `p i`: all that came from the last act in doubt on, at the key of that act. The keys of the links in between add up to it. Nothing if no act was in doubt. -/
noncomputable def news (u : ℝ) (P : Matrix k k ℝ) (φ : ℕ → k → ℝ) (p : ℕ → ℝ) (T : ℕ) : (k → ℝ) × ℝ :=
  if h : {i ∈ range T | u < φ i ⬝ᵥ P *ᵥ φ i}.Nonempty then (φ (max' _ h), ∑ i ∈ Ico (max' _ h) T, p i) else (0, 0)

lemma news_spec (u : ℝ) (P : Matrix k k ℝ) (φ : ℕ → k → ℝ) (p : ℕ → ℝ) (T : ℕ) :
    (∃ i < T, u < φ i ⬝ᵥ P *ᵥ φ i ∧ (∀ l < T, i < l → φ l ⬝ᵥ P *ᵥ φ l ≤ u) ∧ news u P φ p T = (φ i, ∑ l ∈ Ico i T, p l)) ∨ (∀ i < T, φ i ⬝ᵥ P *ᵥ φ i ≤ u) ∧ news u P φ p T = (0, 0) := by
  classical
  by_cases h : {i ∈ range T | u < φ i ⬝ᵥ P *ᵥ φ i}.Nonempty
  · left
    have h1 := mem_filter.1 (max'_mem _ h)
    refine ⟨max' _ h, mem_range.1 h1.1, h1.2, fun l hl hi => not_lt.1 fun g => absurd hi (not_lt.2 (le_max' _ l (mem_filter.2 ⟨mem_range.2 hl, g⟩))), ?_⟩
    rw [news, dite_eq_left h]
  · right
    refine ⟨fun i hi => not_lt.1 fun g => h ⟨i, mem_filter.2 ⟨mem_range.2 hi, g⟩⟩, ?_⟩
    rw [news, dite_eq_right h]

section Learner
variable (f : S → A → S) (r : S → A → ℝ) (K : ℕ → ℕ → S → A → k → ℝ) (u v : ℝ) (T : ℕ) (z : ℕ → S) (noise : ℕ → ℕ → ℝ)

/-- Where the learner is after `i` acts of stretch `j`, with the state `m`. -/
noncomputable def way (m : Mem k) (j : ℕ) : ℕ → S
  | 0 => z j
  | i + 1 => f (way m j i) (act u m (K j i (way m j i)))

/-- The key of its act `i` in stretch `j`. -/
noncomputable def key (m : Mem k) (j i : ℕ) : k → ℝ := K j i (way f K u z m j i) (act u m (K j i (way f K u z m j i)))

/-- The pay of that act. -/
noncomputable def pay (m : Mem k) (j i : ℕ) : ℝ := r (way f K u z m j i) (act u m (K j i (way f K u z m j i)))

/-- What stretch `j` gives to write, from the pays as shown. -/
noncomputable def came (m : Mem k) (j : ℕ) : (k → ℝ) × ℝ := news u m.2 (key f K u z m j) (fun i => pay f r K u z m j i + noise j i) T

/-- One state, one write, one error: what came less what was told, along the doubt. -/
noncomputable def mem (w0 : k → ℝ) (P0 : Matrix k k ℝ) : ℕ → Mem k
  | 0 => (w0, P0)
  | j + 1 =>
    let m := mem w0 P0 j
    let e := came f r K u T z noise m j
    (m.1 + (e.2 - e.1 ⬝ᵥ m.1) • Belief.gain v m.2 e.1, Belief.stepP v e.1 m.2)

variable {f r K u v T z noise} {w0 : k → ℝ} {P0 : Matrix k k ℝ}

lemma mem_eq (j : ℕ) : mem f r K u v T z noise w0 P0 j = (told v P0 w0 (fun t => (came f r K u T z noise (mem f r K u v T z noise w0 P0 t) t).1) (fun t => (came f r K u T z noise (mem f r K u v T z noise w0 P0 t) t).2) j, cov v P0 (fun t => (came f r K u T z noise (mem f r K u v T z noise w0 P0 t) t).1) j) := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have h1 := congrArg Prod.fst ih
    have h2 := congrArg Prod.snd ih
    dsimp only at h1 h2
    rw [told, cov, ← h1, ← h2, mem]

/-- **It sees of the world only what its own acts did.** In two worlds in which it met the same places and was shown the same pays in all stretches before `j`, it has the same state, and so does the same. -/
theorem fair {f' : S → A → S} {r' : S → A → ℝ} {noise' : ℕ → ℕ → ℝ} (j : ℕ)
    (same : ∀ l < j, ∀ i < T, way f' K u z (mem f r K u v T z noise w0 P0 l) l i = way f K u z (mem f r K u v T z noise w0 P0 l) l i ∧
      pay f' r' K u z (mem f r K u v T z noise w0 P0 l) l i + noise' l i = pay f r K u z (mem f r K u v T z noise w0 P0 l) l i + noise l i) :
    mem f' r' K u v T z noise' w0 P0 j = mem f r K u v T z noise w0 P0 j := by
  classical
  induction j with
  | zero => rfl
  | succ j ih =>
    have e := ih fun l hl => same l (by omega)
    have h := same j j.lt_succ_self
    have c : came f' r' K u T z noise' (mem f r K u v T z noise w0 P0 j) j = came f r K u T z noise (mem f r K u v T z noise w0 P0 j) j := by
      set m := mem f r K u v T z noise w0 P0 j
      have k1 : ∀ i < T, key f' K u z m j i = key f K u z m j i := fun i hi => by rw [key, key, (h i hi).1]
      have k2 : {i ∈ range T | u < key f' K u z m j i ⬝ᵥ m.2 *ᵥ key f' K u z m j i} = {i ∈ range T | u < key f K u z m j i ⬝ᵥ m.2 *ᵥ key f K u z m j i} := filter_congr fun i hi => by rw [k1 i (mem_range.1 hi)]
      unfold came news
      simp only [k2]
      split_ifs with g
      · have hi := mem_range.1 (mem_filter.1 (max'_mem _ g)).1
        exact Prod.ext (k1 _ hi) (sum_congr rfl fun i hi => (h i (mem_Ico.1 hi).2).2)
      · rfl
    rw [mem, mem, e]; dsimp only; rw [c]

lemma comes_way (m : Mem k) (j : ℕ) {x : S} : ∀ (n i : ℕ), Comes f n (way f K u z m j i) x → way f K u z m j (i + n) = x
  | 0, _, h => h
  | n + 1, i, h => by rw [show i + (n + 1) = i + 1 + n by ring]; exact comes_way m j n (i + 1) (h _)

lemma way_on {G : ℕ → S → Prop} (start : ∀ j, G 0 (z j)) (on : ∀ i x a, G i x → G (i + 1) (f x a)) (m : Mem k) (j : ℕ) : ∀ i, G i (way f K u z m j i)
  | 0 => start j
  | i + 1 => on _ _ _ (way_on start on m j i)

variable {H L Δ ζ ν : ℝ} {E : ℕ} {θ : k → ℝ}

/-- **The loss of a whole life of one state with one write**, against the best that knows the world, and so against the Bayes optimum. A world without chance; a life of `E` stretches of `T` acts, at whose ends all ways lead to the next start; pays shown with noise; claims over the rest of the life. `K j i x a` is the key of an act less the key read for the next start, so ends are links like any other.
What is asked of the world and keys, at places `G i` that can be met at act `i` of a stretch: some `θ` gives the worth of acts up to `ζ`, against the next start (`fit`); keys are at most `L` long; noise in a sum of pays within a stretch is at most `ν`; an act that isn't best is short by at least `Δ` (`gap`); and what the state can be wrong by where it isn't in doubt is less than half of `Δ` (`clear`).
Then at most `room / log (1 + u / v)` stretches lack anything, each at most its own `T H`. -/
theorem life (hv : 0 < v) (hu : 0 < u) (hP : P0.PosDef) [Nonempty k] (hL : 0 ≤ L) (h : ∀ x a, 0 ≤ r x a ∧ r x a ≤ H) (back : ∀ j, Comes f T (z j) (z (j + 1)))
    (G : ℕ → S → Prop) (start : ∀ j, G 0 (z j)) (on : ∀ i x a, G i x → G (i + 1) (f x a))
    (long : ∀ j, ∀ i < T, ∀ x a, K j i x a ⬝ᵥ K j i x a ≤ L)
    (fit : ∀ j < E, ∀ i < T, ∀ x a, G i x → |K j i x a ⬝ᵥ θ - (r x a + Loops.best f r ((E - j) * T - (i + 1)) (f x a) - Loops.best f r ((E - (j + 1)) * T) (z (j + 1)))| ≤ ζ)
    (quiet : ∀ j, ∀ i < T, |∑ l ∈ Ico i T, noise j l| ≤ ν)
    (gap : ∀ j < E, ∀ i < T, ∀ x a, G i x → short f r ((E - j) * T - (i + 1)) x a = 0 ∨ Δ ≤ short f r ((E - j) * T - (i + 1)) x a)
    (clear : 2 * (√(u * (Belief.energy P0 w0 θ + v⁻¹ * (room v L E P0 / Real.log (1 + u / v) * (ν + ζ) ^ 2))) + ζ) < Δ) :
    Loops.best f r (E * T) (z 0) - ∑ j ∈ range E, ∑ i ∈ range T, pay f r K u z (mem f r K u v T z noise w0 P0 j) j i ≤ room v L E P0 / Real.log (1 + u / v) * (T * H) := by
  classical
  set m := mem f r K u v T z noise w0 P0 with hm
  let d : ℕ → k → ℝ := fun t => (came f r K u T z noise (m t) t).1
  let y : ℕ → ℝ := fun t => (came f r K u T z noise (m t) t).2
  have hme : ∀ j, m j = (told v P0 w0 d y j, cov v P0 d j) := mem_eq
  have hlog : 0 < Real.log (1 + u / v) := Real.log_pos (by linarith [div_pos hu hv])
  set M := room v L E P0 / Real.log (1 + u / v) with hM
  let U : ℕ → Prop := fun j => u < d j ⬝ᵥ cov v P0 d j *ᵥ d j
  have dl : ∀ t, d t ⬝ᵥ d t ≤ L := fun t => by
    rcases news_spec u (m t).2 (key f K u z (m t) t) (fun i => pay f r K u z (m t) t i + noise t i) T with ⟨i, hi, _, _, e⟩ | ⟨_, e⟩
    · simp only [d, came, e]; exact long _ _ hi _ _
    · simp only [d, came, e, zero_dotProduct]; exact hL
  -- few stretches are in doubt
  have few : ∀ n ≤ E, (#{j ∈ range n | U j} : ℝ) ≤ M := fun n hn => by
    rw [hM, le_div_iff₀ hlog]
    have h0 : ∀ t, 0 ≤ Real.log (1 + d t ⬝ᵥ cov v P0 d t *ᵥ d t / v) := fun t => Real.log_nonneg (by linarith [div_nonneg (Gaussian.form_nonneg (cov_pos (φ := d) hv hP t) (d t)) hv.le])
    calc _ = ∑ j ∈ {j ∈ range n | U j}, Real.log (1 + u / v) := by rw [sum_const, nsmul_eq_mul]
      _ ≤ ∑ j ∈ {j ∈ range n | U j}, Real.log (1 + d j ⬝ᵥ cov v P0 d j *ᵥ d j / v) := sum_le_sum fun j hj => by
        have := (mem_filter.1 hj).2
        exact Real.log_le_log (by positivity) (by have := div_le_div_of_nonneg_right (le_of_lt this) hv.le; linarith)
      _ ≤ ∑ j ∈ range E, Real.log (1 + d j ⬝ᵥ cov v P0 d j *ᵥ d j / v) := sum_le_sum_of_subset_of_nonneg (fun j hj => mem_range.2 ((mem_range.1 (mem_filter.1 hj).1).trans_le hn)) fun t _ _ => h0 t
      _ ≤ _ := by rw [bits hv hP]; exact bits_le hv hP hL dl E
  let V : ℕ → ℝ := fun j => Loops.best f r ((E - j) * T) (z j)
  let R : ℕ → ℝ := fun j => ∑ i ∈ range T, pay f r K u z (m j) j i
  -- if what was written so far was right but for noise and misfit, a stretch does as it should
  have one : ∀ j < E, (∀ t < j, |y t - d t ⬝ᵥ θ| ≤ (if U t then ν + ζ else 0)) → |y j - d j ⬝ᵥ θ| ≤ (if U j then ν + ζ else 0) ∧ V j - V (j + 1) - R j ≤ if U j then T * H else 0 := fun j hj past => by
    set P := cov v P0 d j with hPd
    set w := told v P0 w0 d y j with hw
    have m2 : (m j).2 = P := by rw [hme]
    have m1 : (m j).1 = w := by rw [hme]
    let s := way f K u z (m j) j
    let a := fun i => act u (m j) (K j i (s i))
    let φ := key f K u z (m j) j
    have hφ : ∀ i, φ i = K j i (s i) (a i) := fun _ => rfl
    have wo : ∀ i, G i (s i) := way_on start on (m j) j
    set B := Belief.energy P0 w0 θ + v⁻¹ * (M * (ν + ζ) ^ 2) with hB
    -- reading
    have read : ∀ c : k → ℝ, c ⬝ᵥ P *ᵥ c ≤ u → |c ⬝ᵥ w - c ⬝ᵥ θ| ≤ √(u * B) := fun c hc => by
      have h1 := far_error (w0 := w0) (d := d) (r := y) hv hP θ c j
      have h2 : ∑ t ∈ range j, (y t - d t ⬝ᵥ θ) ^ 2 ≤ M * (ν + ζ) ^ 2 := by
        calc _ ≤ ∑ t ∈ range j, (if U t then (ν + ζ) ^ 2 else 0) := sum_le_sum fun t ht => by
              have := past t (mem_range.1 ht)
              split_ifs with g
              · rw [ite_eq_left g] at this; exact sq_le_sq' (by linarith [(abs_le.1 this).1]) (abs_le.1 this).2
              · rw [ite_eq_right g] at this; rw [abs_nonpos_iff.1 this]; norm_num
          _ = #{t ∈ range j | U t} * (ν + ζ) ^ 2 := by rw [← sum_filter, sum_const, nsmul_eq_mul]
          _ ≤ _ := mul_le_mul_of_nonneg_right (few j hj.le) (sq_nonneg _)
      rw [← dotProduct_sub]
      refine Real.abs_le_sqrt (h1.trans ?_)
      have h3 : 0 ≤ Belief.energy P0 w0 θ := by rw [Belief.energy]; exact Gaussian.form_nonneg hP.inv _
      have h4 : 0 ≤ ∑ t ∈ range j, (y t - d t ⬝ᵥ θ) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
      exact mul_le_mul hc (by rw [hB]; gcongr) (by positivity) hu.le
    -- acts not in doubt are best
    have good : ∀ i < T, φ i ⬝ᵥ P *ᵥ φ i ≤ u → short f r ((E - j) * T - (i + 1)) (s i) (a i) = 0 := fun i hi hs => by
      rcases act_spec u (m j) (K j i (s i)) with g | g
      · rw [m2] at g; exact absurd g (not_lt.2 hs)
      rcases gap j hj i hi (s i) (a i) (wo i) with g2 | g2
      · exact g2
      exfalso
      obtain ⟨b, _, hb⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) fun b => r (s i) b + Loops.best f r ((E - j) * T - (i + 1)) (f (s i) b)
      have e1 := (g b).2
      have e2 := (g b).1
      rw [m1] at e1
      rw [m2] at e2
      have r1 := abs_le.1 (read _ e2)
      have r2 := abs_le.1 (read _ hs)
      have f1 := abs_le.1 (fit j hj i hi (s i) b (wo i))
      have f2 := abs_le.1 (fit j hj i hi (s i) (a i) (wo i))
      have e3 : K j i (s i) b ⬝ᵥ w ≤ K j i (s i) (a i) ⬝ᵥ w := e1
      have e4 : Loops.best f r ((E - j) * T - (i + 1) + 1) (s i) = r (s i) b + Loops.best f r ((E - j) * T - (i + 1)) (f (s i) b) := hb
      rw [short, e4] at g2
      rw [hφ] at r2
      linarith [r1.1, r2.2, f1.1, f2.2]
    have hET : T ≤ (E - j) * T := Nat.le_mul_of_pos_left T (by omega)
    have hET2 : (E - j) * T - T = (E - (j + 1)) * T := by rw [show E - j = E - (j + 1) + 1 by omega, Nat.succ_mul, Nat.add_sub_cancel]
    have hsT : s T = z (j + 1) := by have := comes_way (f := f) (K := K) (u := u) (z := z) (m j) j T 0 (back j); rwa [zero_add] at this
    let b : ℕ → ℝ := fun i => Loops.best f r ((E - j) * T - i) (s i)
    have bT : b T = V (j + 1) := by simp only [b, V, hET2, hsT]
    have step : ∀ i < T, φ i ⬝ᵥ P *ᵥ φ i ≤ u → r (s i) (a i) = b i - b (i + 1) := fun i hi hs => by
      have := good i hi hs
      rw [short, show (E - j) * T - (i + 1) + 1 = (E - j) * T - i by omega] at this
      have e : s (i + 1) = f (s i) (a i) := rfl
      simp only [b, e]; linarith
    have tail : ∀ i ≤ T, (∀ l < T, i ≤ l → φ l ⬝ᵥ P *ᵥ φ l ≤ u) → ∑ l ∈ Ico i T, r (s l) (a l) = b i - b T := fun i hi hs => by
      rw [sum_congr rfl fun l hl => step l (mem_Ico.1 hl).2 (hs l (mem_Ico.1 hl).2 (mem_Ico.1 hl).1), sum_Ico_eq_sub _ hi, sum_range_sub', sum_range_sub']; ring
    have hR : R j = ∑ l ∈ Ico 0 T, r (s l) (a l) := by rw [← range_eq_Ico]; rfl
    have b0 : b 0 = V j := rfl
    rcases news_spec u (m j).2 φ (fun i => pay f r K u z (m j) j i + noise j i) T with ⟨i, hi, c1, c2, e⟩ | ⟨c, e⟩
    · have ed : d j = φ i := congrArg Prod.fst e
      have ey : y j = ∑ l ∈ Ico i T, (r (s l) (a l) + noise j l) := congrArg Prod.snd e
      rw [m2] at c1 c2
      have hU : U j := by change u < d j ⬝ᵥ P *ᵥ d j; rw [ed]; exact c1
      rw [ite_eq_left hU, ite_eq_left hU]
      constructor
      · have t1 := tail (i + 1) hi fun l hl hil => c2 l hl hil
        have f1 := fit j hj i hi (s i) (a i) (wo i)
        have q := quiet j i hi
        have e5 : y j = r (s i) (a i) + (b (i + 1) - b T) + ∑ l ∈ Ico i T, noise j l := by rw [ey, sum_add_distrib, sum_eq_sum_Ico_succ_bot hi (fun l => r (s l) (a l)), t1]
        have e6 : b (i + 1) = Loops.best f r ((E - j) * T - (i + 1)) (f (s i) (a i)) := rfl
        rw [e5, ed, hφ, bT, e6]
        rw [abs_le] at f1 q ⊢
        simp only [V]
        constructor <;> linarith [f1.1, f1.2, q.1, q.2]
      · have c3 := (comes_best h ((E - (j + 1)) * T) T (z j) (back j)).2
        rw [show T + (E - (j + 1)) * T = (E - j) * T by rw [← hET2]; omega] at c3
        have c4 : 0 ≤ R j := sum_nonneg fun l _ => (h _ _).1
        simp only [V]; linarith
    · have ed : d j = 0 := congrArg Prod.fst e
      have ey : y j = 0 := congrArg Prod.snd e
      rw [m2] at c
      have hU : ¬ U j := by change ¬ u < d j ⬝ᵥ P *ᵥ d j; rw [ed, zero_dotProduct]; exact not_lt.2 hu.le
      rw [ite_eq_right hU, ite_eq_right hU, ey, ed, zero_dotProduct, hR, tail 0 (Nat.zero_le _) fun l hl _ => c l hl, b0, bT]
      simp
  have all : ∀ j ≤ E, ∀ t < j, |y t - d t ⬝ᵥ θ| ≤ (if U t then ν + ζ else 0) := fun j => by
    induction j with
    | zero => exact fun _ t ht => absurd ht (Nat.not_lt_zero _)
    | succ j ih =>
      intro hj t ht
      rcases Nat.lt_succ_iff_lt_or_eq.1 ht with g | rfl
      · exact ih (by omega) t g
      · exact (one t (by omega) (ih (by omega))).1
  have sum : V 0 - ∑ j ∈ range E, R j ≤ ∑ j ∈ range E, if U j then T * H else 0 := by
    have e1 : V 0 = ∑ j ∈ range E, (V j - V (j + 1)) := by rw [sum_range_sub']; simp [V, Loops.best]
    rw [e1, ← sum_sub_distrib]
    exact sum_le_sum fun j hj => (one j (mem_range.1 hj) (all j (mem_range.1 hj).le)).2
  have hH : 0 ≤ H := by obtain ⟨a⟩ := ‹Nonempty A›; exact (h (z 0) a).1.trans (h _ _).2
  have e0 : V 0 = Loops.best f r (E * T) (z 0) := by simp only [V, Nat.sub_zero]
  rw [← e0]
  refine sum.trans ?_
  rw [← sum_filter, sum_const, nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (few E le_rfl) (by positivity)

end Learner

/-! ### The premises can be met, at any length -/

section Instance
variable {p T : ℕ} [NeZero p] (b : Fin p)

/-- The way that is being gone after act `a`: the first act of an episode picks it. -/
def picks (x : ℕ × Fin p) (a : Fin p) : Fin p := if x.1 = 0 then a else x.2

/-- Episodes of `T` acts. The first act picks one of `p` ways, the last leads back to the start. -/
def ways (T : ℕ) (x : ℕ × Fin p) (a : Fin p) : ℕ × Fin p := if x.1 + 1 = T then (0, 0) else (x.1 + 1, picks x a)

/-- Way `b` pays 1 an act, the others nothing. -/
def pays (x : ℕ × Fin p) (a : Fin p) : ℝ := if picks x a = b then 1 else 0

lemma ways_best (hT : 2 ≤ T) : ∀ (n l m : ℕ) (c : Fin p), n = m * T + l → l < T → Loops.best (ways T) (pays b) n (if l = 0 then (0, 0) else (T - l, c)) = m * T + if c = b then (l:ℝ) else 0
  | 0, l, m, c, h, _ => by
    have hl : l = 0 := by omega
    have hm : m = 0 := by rcases Nat.eq_zero_or_pos m with g | g; exacts [g, by nlinarith]
    subst hl hm; simp [Loops.best]
  | n + 1, l, m, c, h, hl => by
    rcases Nat.eq_zero_or_pos l with rfl | h0
    · -- the start of an episode
      obtain ⟨m, rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by rcases m with _ | m <;> simp at h ⊢⟩
      have e : ∀ a : Fin p, pays b (0, 0) a + Loops.best (ways T) (pays b) n (ways T (0, 0) a) = m * T + if a = b then (T:ℝ) else 0 := fun a => by
        have ih := ways_best hT n (T - 1) m a (by rw [Nat.succ_mul] at h; omega) (by omega)
        rw [ite_eq_right (by omega), show T - (T - 1) = 1 by omega] at ih
        have e1 : ways T ((0, 0) : ℕ × Fin p) a = (1, a) := by simp [ways, picks]; omega
        rw [e1, ih, Nat.cast_sub (by omega)]
        simp only [pays, picks]; split_ifs <;> simp <;> ring
      simp only [ite_true, Loops.best, e]
      refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans ?_ (le_sup' _ (mem_univ b)))
      · push_cast; split_ifs <;> simp <;> linarith
      · push_cast; simp; ring_nf; exact le_rfl
    · -- on the way
      have e : ∀ a : Fin p, pays b (T - l, c) a + Loops.best (ways T) (pays b) n (ways T (T - l, c) a) = m * T + if c = b then (l:ℝ) else 0 := fun a => by
        have ih := ways_best hT n (l - 1) m c (by omega) (by omega)
        have hk : picks (T - l, c) a = c := by simp only [picks]; rw [ite_eq_right (by omega)]
        have e1 : ways T (T - l, c) a = if l - 1 = 0 then (0, 0) else (T - (l - 1), c) := by
          simp only [ways, hk]
          by_cases g : l = 1
          · subst g; rw [ite_eq_left (by omega)]; simp
          · rw [ite_eq_right (by omega), ite_eq_right (by omega)]; congr 1; omega
        rw [e1, ih, Nat.cast_sub h0, pays, hk]; split_ifs <;> simp <;> ring
      rw [ite_eq_right (by omega), Loops.best]
      simp only [e]; exact sup'_const _ _

/-- The keys: the way, and how much of it is left. They hold nothing of which way is good. -/
noncomputable def left (p T : ℕ) (_ i : ℕ) (x : ℕ × Fin p) (a : Fin p) : Fin p → ℝ := ((T - i : ℝ) / T) • Pi.single (picks x a) 1

/-- **`life` is not empty**: `E` episodes of `T` acts, `p` ways that look alike and of which one pays. One state over `p` numbers, begun at 0 with doubt 1, finds it and keeps to it, whichever it is: at most `p log (1 + E / (p v)) / log (1 + 1 / (5 v))` episodes of the life are lost. -/
theorem life_met (hT : 2 ≤ T) {E : ℕ} {v : ℝ} (hv : 0 < v) :
    Loops.best (ways T) (pays b) (E * T) (0, 0) - ∑ j ∈ range E, ∑ i ∈ range T, pay (ways T) (pays b) (left p T) (1 / 5) (fun _ => (0, 0)) (mem (ways T) (pays b) (left p T) (1 / 5) v T (fun _ => (0, 0)) (fun _ _ => 0) 0 1 j) j i
      ≤ p * Real.log (1 + E / (p * v)) / Real.log (1 + 1 / (5 * v)) * T := by
  have hT0 : (0:ℝ) < T := Nat.cast_pos.2 (by omega)
  have hp : (0:ℝ) < p := Nat.cast_pos.2 (NeZero.pos p)
  have eR : room v 1 E (1 : Matrix (Fin p) (Fin p) ℝ) = p * Real.log (1 + E / (p * v)) := by
    simp only [room, det_one, Real.log_one, inv_one, trace_one, Fintype.card_fin, zero_add]; congr 2; field_simp
  -- worth of an act, against the next start
  have worth : ∀ j < E, ∀ i < T, ∀ (x : ℕ × Fin p) (a : Fin p), x.1 = i → pays b x a + Loops.best (ways T) (pays b) ((E - j) * T - (i + 1)) (ways T x a) = ((E - (j + 1) : ℕ):ℝ) * T + if picks x a = b then (T - i : ℝ) else 0 := fun j hj i hi x a hx => by
    have h := ways_best b hT ((E - j) * T - (i + 1)) (T - (i + 1)) (E - (j + 1)) (picks x a) (by rw [show E - j = E - (j + 1) + 1 by omega, Nat.succ_mul]; omega) (by omega)
    have e1 : ways T x a = if T - (i + 1) = 0 then (0, 0) else (T - (T - (i + 1)), picks x a) := by
      simp only [ways, hx]
      by_cases g : i + 1 = T
      · rw [ite_eq_left g, ite_eq_left (by omega)]
      · rw [ite_eq_right g, ite_eq_right (by omega)]; congr 1; omega
    rw [e1, h, pays, Nat.cast_sub (show i + 1 ≤ T by omega)]; push_cast; split_ifs <;> ring
  have top : ∀ j < E, ∀ i < T, ∀ x : ℕ × Fin p, x.1 = i → Loops.best (ways T) (pays b) ((E - j) * T - (i + 1) + 1) x = ((E - (j + 1) : ℕ):ℝ) * T + if i = 0 ∨ x.2 = b then (T - i : ℝ) else 0 := fun j hj i hi x hx => by
    rw [Loops.best]; simp only [worth j hj i hi x _ hx]
    have hi' : (0:ℝ) ≤ T - i := sub_nonneg.2 (Nat.cast_le.2 hi.le)
    by_cases g : i = 0
    · refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans ?_ (le_sup' _ (mem_univ b)))
      · rw [ite_eq_left (Or.inl g)]; split_ifs <;> linarith
      · simp [picks, hx, g]
    · simp only [picks, hx, g, ite_false, false_or]; exact sup'_const _ _
  have next : ∀ j < E, Loops.best (ways T) (pays b) ((E - (j + 1)) * T) (0, 0) = ((E - (j + 1) : ℕ):ℝ) * T := fun j _ => by
    have := ways_best b hT ((E - (j + 1)) * T) 0 (E - (j + 1)) b (by simp) (by omega); simpa using this
  have back : ∀ m i (c : Fin p), i + m = T → 0 < m → Comes (ways T) m (i, c) (0, 0) := fun m => by
    induction m with
    | zero => intro _ _ _ h; omega
    | succ m ih =>
      intro i c h _ a
      by_cases g : m = 0
      · subst g; change ways T (i, c) a = _; simp only [ways]; rw [ite_eq_left (by omega)]
      · have : ways T (i, c) a = (i + 1, picks (i, c) a) := by simp only [ways]; rw [ite_eq_right (by omega)]
        rw [this]; exact ih _ _ (by omega) (by omega)
  have keyθ : ∀ j i (x : ℕ × Fin p) a, left p T j i x a ⬝ᵥ (Pi.single b (T:ℝ)) = if picks x a = b then (T - i : ℝ) else 0 := fun j i x a => by
    rw [left, smul_dotProduct, single_one_dotProduct, Pi.single_apply, smul_eq_mul]; split_ifs
    · field_simp
    · rw [mul_zero]
  have energy : Belief.energy (1 : Matrix (Fin p) (Fin p) ℝ) 0 (Pi.single b (T:ℝ)) = (T:ℝ) ^ 2 := by
    rw [Belief.energy, sub_zero, inv_one, one_mulVec, single_dotProduct, Pi.single_eq_same]; ring
  have h := life (f := ways T) (r := pays b) (K := left p T) (u := 1 / 5) (v := v) (T := T) (z := fun _ => (0, 0)) (noise := fun _ _ => 0) (w0 := 0) (P0 := 1) (H := 1) (L := 1) (Δ := T) (ζ := 0) (ν := 0) (E := E) (θ := Pi.single b (T:ℝ))
    hv (by norm_num) PosDef.one zero_le_one (fun x a => by simp only [pays]; split_ifs <;> norm_num) (fun _ => back T 0 0 (by omega) (by omega))
    (fun i x => i < T → x.1 = i) (fun _ _ => rfl) (fun i x a hx hi => by simp only [ways, hx (by omega)]; rw [ite_eq_right (by omega)])
    (fun j i hi x a => by
      have hi' : (i:ℝ) ≤ T := Nat.cast_le.2 hi.le
      have h0 : 0 ≤ ((T:ℝ) - i) / T := div_nonneg (sub_nonneg.2 hi') hT0.le
      have h1 : ((T:ℝ) - i) / T ≤ 1 := (div_le_one hT0).2 (by linarith [Nat.cast_nonneg (α := ℝ) i])
      rw [left, smul_dotProduct, dotProduct_smul, single_one_dotProduct, Pi.single_eq_same, smul_eq_mul, smul_eq_mul, mul_one]
      nlinarith)
    (fun j hj i hi x a hx => by
      rw [keyθ, worth j hj i hi x a (hx hi), next j hj]; simp)
    (fun _ _ _ => by simp)
    (fun j hj i hi x a hx => by
      rw [short, top j hj i hi x (hx hi), worth j hj i hi x a (hx hi)]
      by_cases g : i = 0
      · subst g
        by_cases g2 : picks x a = b
        · left; simp [g2]
        · right; simp [g2]
      · left; simp [picks, hx hi, g])
    (by
      rw [energy]; simp only [add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
      have : √(1 / 5 * (T:ℝ) ^ 2) < T / 2 := by rw [Real.sqrt_lt' (by positivity)]; nlinarith [sq_nonneg (T:ℝ), pow_pos hT0 2]
      linarith)
  rw [eR, show (1:ℝ) / 5 / v = 1 / (5 * v) by field_simp, mul_one] at h
  exact h
end Instance
end FarLife
end Bamdp

#print axioms Bamdp.FarLife.fair
#print axioms Bamdp.FarLife.life
#print axioms Bamdp.FarLife.life_met
