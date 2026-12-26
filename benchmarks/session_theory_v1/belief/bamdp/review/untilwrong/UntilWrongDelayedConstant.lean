import BamdpDelayedConstant

/-!
# A reading of `BamdpDelayedConstant`

* `loop`: what `g` is in the body's own terms. Round any course of places and pushes that ends where it began, strays tell at most `g` times what those places and pushes are charged; the settled rule isn't in it. `course`: the same with open ends.
* `one_le`: `g` is never below 1, so the factor of `near_best` is never below `6 m / (m - 1)`. `flip_least`: `(2 S - 1)²` is the least `g` in `flip`; the file shows only that it will do.
* `stores_push`: where only the paid place is charged for, `g` is at most 1 and what the push that holds a place costs over what the place does. `stores_free`: 1 where no push is needed to rest, for any masses and any price of a push.
* `near_best_by`: the floor may be taken by any `m'` of the `m` missed directions, factor `6 √g m / (m' - 1)` with the `g` of those. So one line that strays tell of cheaply doesn't by itself make holding bad.
* `near_best_all_told`: `near_best_all` with what `g` is in it.
* `beside_keeps`, `beside_below`: the belief may be written beside any record, so the floors hold for agents whose record it can't be read off.
* `hold_least_all`, `swings_beat_told`: who holds may be told `N` as well, and pick stray and length by it, up to `N / 100` acts.

Not here: that waves reach the least `g` in every body; holds shorter than `2 S`; the sum beside the log.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace DelayedConstant
namespace Checks
open Delayed NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian Body

/-! ### What `g` is -/

section Price
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {P : Moves s u} {Z S : Matrix s s ℝ} {M : Matrix k k ℝ} {g m : ℝ}

/-- **`g` bounds what any course of strays tells, for what it is charged itself**: its places and its pushes, with the body left alone and no settled rule in it. -/
theorem course (h : Settled P Z D) (hS : Stores D M S g) {z : ℕ → s → ℝ} {a : ℕ → u → ℝ} (go : ∀ i, z (i + 1) = P.A *ᵥ z i + P.B *ᵥ a i) (n : ℕ) :
    ∑ i ∈ range n, (D.H *ᵥ z (i + 1)) ⬝ᵥ M *ᵥ (D.H *ᵥ z (i + 1)) + z n ⬝ᵥ S *ᵥ z n ≤
      z 0 ⬝ᵥ S *ᵥ z 0 + g * (∑ i ∈ range n, (z (i + 1) ⬝ᵥ P.Q *ᵥ z (i + 1) + a i ⬝ᵥ P.R *ᵥ a i) + z n ⬝ᵥ Z *ᵥ z n - z 0 ⬝ᵥ Z *ᵥ z 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    set e := a n + D.K *ᵥ z n with he
    have e0 : drive D (z n) e = z (n + 1) := by
      rw [go, ← h.A, ← h.B, drive, Slow.L, sub_mulVec, he, mulVec_add, mulVec_mulVec]; abel
    have e1 : 2 * D.lacks 0 (z n) (a n) = e ⬝ᵥ D.M *ᵥ e := by rw [Slow.lacks, Slow.act, mulVec_zero, zero_sub, sub_neg_eq_add]; ring
    have l := lacks_split h (z n) (a n)
    rw [h.A, h.B, ← go] at l
    have hh := hS.hears (z n) e
    rw [e0, ← e1, l] at hh
    linarith

/-- So round any loop. -/
theorem loop (h : Settled P Z D) (hS : Stores D M S g) {z : ℕ → s → ℝ} {a : ℕ → u → ℝ} (go : ∀ i, z (i + 1) = P.A *ᵥ z i + P.B *ᵥ a i) {n : ℕ} (back : z n = z 0) :
    ∑ i ∈ range n, (D.H *ᵥ z (i + 1)) ⬝ᵥ M *ᵥ (D.H *ᵥ z (i + 1)) ≤ g * ∑ i ∈ range n, (z (i + 1) ⬝ᵥ P.Q *ᵥ z (i + 1) + a i ⬝ᵥ P.R *ᵥ a i) := by
  have := course h hS go n
  rw [back] at this
  linarith [this, show g * (∑ i ∈ range n, (z (i + 1) ⬝ᵥ P.Q *ᵥ z (i + 1) + a i ⬝ᵥ P.R *ᵥ a i) + z 0 ⬝ᵥ Z *ᵥ z 0 - z 0 ⬝ᵥ Z *ᵥ z 0) = g * ∑ i ∈ range n, (z (i + 1) ⬝ᵥ P.Q *ᵥ z (i + 1) + a i ⬝ᵥ P.R *ᵥ a i) by ring]

/-- **It is never below 1**, what a held one tells, so the factor of `near_best` is never below `6 m / (m - 1)`. -/
theorem one_le (hP : Missed D M m) (m0 : 0 < m) (hS : Stores D M S g) : 1 ≤ g := by
  by_contra hg
  have hg := not_le.1 hg
  have zero : ∀ q, (D.E *ᵥ q) ⬝ᵥ M *ᵥ (D.E *ᵥ q) ≤ g * (q ⬝ᵥ D.E *ᵥ q) := fun q => by
    have h1 := hS.hears (D.rest q) (D.G *ᵥ q)
    rw [drive, D.rest_stays, D.rest_paid, ← D.E_form] at h1
    linarith
  -- a direction of `M` tells by it what it costs
  have none : ∀ v, v ⬝ᵥ M *ᵥ v = 0 := fun v => by
    set q := M *ᵥ v with hq
    have e1 : M *ᵥ (D.E *ᵥ q) = q := by rw [hq, mulVec_mulVec, mulVec_mulVec, hP.proj]
    have h2 := zero q
    rw [e1, dotProduct_comm] at h2
    have n0 := form_nonneg D.E_pos q
    have z0 : q ⬝ᵥ D.E *ᵥ q = 0 := by nlinarith
    have : q = 0 := by
      by_contra hne
      have := D.E_pos.dotProduct_mulVec_pos hne
      rw [star_trivial] at this; linarith
    rw [this, dotProduct_zero]
  have tr : (D.E * M).trace = 0 := by
    obtain ⟨J, _, hJ⟩ := Belief.exists_factor D.E_pos
    rw [hJ, tr_form]; exact sum_eq_zero fun i _ => none _
  rw [hP.many] at tr; linarith

/-- What it costs to rest: the place, and the push that holds it there. -/
theorem rest_cost (h : Settled P Z D) (q : k → ℝ) : q ⬝ᵥ D.E *ᵥ q = D.rest q ⬝ᵥ P.Q *ᵥ D.rest q + D.act q (D.rest q) ⬝ᵥ P.R *ᵥ D.act q (D.rest q) := by
  have l := lacks_split h (D.rest q) (D.act q (D.rest q))
  have stay : D.A *ᵥ D.rest q + D.B *ᵥ D.act q (D.rest q) = D.rest q := by
    nth_rw 3 [← D.rest_stays q]; rw [Slow.act, Slow.L, mulVec_sub, sub_mulVec, mulVec_mulVec (D.rest q)]; abel
  have e : D.lacks 0 (D.rest q) (D.act q (D.rest q)) = q ⬝ᵥ D.E *ᵥ q / 2 := by
    rw [D.lacks_eq, sub_zero]
  rw [stay, e] at l; linarith

/-- **What bounds `g` in a body one can look at**: only the paid place is charged for, and to push so as to rest there costs at most `g - 1` times what the place does. Any masses, springs and lengths of an act; no matter how the body rings. -/
theorem stores_push (h : Settled P Z D) (hZ : Z.PosDef) (hR : P.R.PosSemidef) {Q₀ : Matrix k k ℝ} (hQ : P.Q = D.Hᵀ * Q₀ * D.H) (hg : 0 < g)
    (push : ∀ q, D.act q (D.rest q) ⬝ᵥ P.R *ᵥ D.act q (D.rest q) ≤ (g - 1) * (D.rest q ⬝ᵥ P.Q *ᵥ D.rest q)) : Stores D D.E⁻¹ (g • Z) g := by
  refine stores_rest h hZ hR hg fun x => ?_
  have hQx : ∀ y, y ⬝ᵥ P.Q *ᵥ y = (D.H *ᵥ y) ⬝ᵥ Q₀ *ᵥ (D.H *ᵥ y) := fun y => by
    rw [hQ, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y, vecMul_transpose]
  set q := D.E⁻¹ *ᵥ (D.H *ᵥ x) with hq
  have e : D.E *ᵥ q = D.H *ᵥ x := by rw [hq, mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
  have c := rest_cost h q
  have p := push q
  rw [hQx, D.rest_paid, e] at c p
  rw [hQx, dotProduct_comm]
  linarith

/-- **Where no push is needed to rest, `g = 1`**, however dear pushes are. -/
theorem stores_free (h : Settled P Z D) (hZ : Z.PosDef) (hR : P.R.PosSemidef) {Q₀ : Matrix k k ℝ} (hQ : P.Q = D.Hᵀ * Q₀ * D.H) (free : ∀ q, D.act q (D.rest q) = 0) : Stores D D.E⁻¹ ((1 : ℝ) • Z) 1 :=
  stores_push h hZ hR hQ one_pos fun q => by rw [free]; simp

end Price

section FlipLeast
variable {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι] {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y}

/-- **`(2 S - 1)²` is the least `g` there**: to swing tells that much for its price. -/
theorem flip_least {T : Matrix ι ι ℝ} {g : ℝ} (h : Stores (flip ι S hS Y hY) (flip ι S hS Y hY).E⁻¹ T g) : (2 * S - 1) ^ 2 ≤ g := by
  have d0 : 0 < 2 * S - 1 := by linarith
  have hE : (flip ι S hS Y hY).E⁻¹ = ((2 * S - 1) ^ 2) • 1 := by
    refine inv_eq_right_inv ?_
    rw [flip_E, smul_mul_smul_comm, Matrix.one_mul, bit, one_div_mul_cancel (pow_pos d0 2).ne', one_smul]
  have l := loop (flip_settled (hS := hS) (hY := hY)) h (z := fun i => (-1 : ℝ) ^ i • fun _ => (1 : ℝ)) (a := fun _ => 0) (fun i => by
    change _ = ((-1 : ℝ) • (1 : Matrix ι ι ℝ)) *ᵥ _ + _
    rw [mulVec_zero, add_zero, smul_mulVec, one_mulVec, smul_smul, pow_succ']) (n := 2) (by simp)
  rw [hE] at l
  have hH : ∀ y : ι → ℝ, (flip ι S hS Y hY).H *ᵥ y = y := fun y => one_mulVec y
  have hQ : ∀ y : ι → ℝ, (flipP ι S).Q *ᵥ y = y := fun y => one_mulVec y
  simp only [hH, hQ, smul_mulVec, one_mulVec, sum_range_succ, sum_range_zero, dotProduct_smul, smul_dotProduct, mulVec_zero, dotProduct_zero, smul_eq_mul] at l
  have c : (fun _ : ι => (1 : ℝ)) ⬝ᵥ (fun _ => 1) = Fintype.card ι := by simp [dotProduct]
  rw [c] at l
  have c0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  norm_num at l
  nlinarith
end FlipLeast

/-! ### Any record at all -/

section Record
variable {s u k O L R : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L]
variable {D : Slow s u k O} {P : Moves s u} {top : (k → ℝ) → ℝ} {nx : R → L → (s → ℝ) → ℝ → R} {σ : ℕ → R → L → u → ℝ}

/-- A record with the belief written beside it, and never looked at. -/
noncomputable def beside (D : Slow s u k O) (nx : R → L → (s → ℝ) → ℝ → R) (r : R × St k) (l : L) (x : s → ℝ) (y : ℝ) : R × St k := (nx r.1 l x y, D.eye.nx r.2 (D.H *ᵥ x) y)

lemma beside_keeps [MeasurableSpace R] (mn : ∀ l, Measurable fun p : R × (s → ℝ) × ℝ => nx p.1 l p.2.1 p.2.2) (ms : ∀ t l, Measurable fun r => σ t r l) : Keeps D (beside D nx) Prod.snd fun t r l => σ t r.1 l where
  mn l := ((mn l).comp (measurable_fst.fst.prodMk measurable_snd)).prodMk (write_meas measurable_fst.snd (meas_mulVec measurable_const measurable_snd.fst) measurable_snd.snd)
  ms t l := (ms t l).comp measurable_fst
  goes _ _ _ _ := rfl

/-- **So the floors hold for records the belief can't be read off**, however short: the agent earns the same. -/
theorem beside_below (n) : ∀ t x w r h, below D P top (beside D nx) (fun t r l => σ t r.1 l) n t x w (r, h) = below D P top nx σ n t x w r := by
  induction n with
  | zero => intros; rfl
  | succ n ih => intro t x w r h; simp only [below, beside, ih]
end Record

/-! ### Fewer directions for the floor -/

section Near
universe v v'
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}
variable [Nonempty k] {S : Matrix s s ℝ} {g m m' : ℝ} {M M' : Matrix k k ℝ}

/-- **`near_best`, with the price of telling taken where it is least**: `g` for any `m'` of the `m` missed directions, factor `6 √g m / (m' - 1)`. So one line that rings among many that don't says little against holding. The proof is the file's. -/
theorem near_best_by (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) (hP : Missed D M m) (hP' : Missed D M' m') (hS : Stores D M' S g) (two : 1 < m') (m0 : 0 ≤ m) (m1 : m ≤ Fintype.card k) (own : ∀ (r : ℕ) (c : ℕ → ℝ) (hc : ∑ j ∈ range (r + 1), c j = 1), c r ≠ 0 → Fintype.card s ≤ r →
      ∃ β : ℝ, 0 < β ∧ ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ M *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ (D.as hc).W *ᵥ x) {ε : ℝ} (hε : 0 < ε) :
    ∃ r : ℕ, ∀ (h₀ : St k) (q₀ : k → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (ownNext D coin r) (ownAct D coin) N 0 x₀ w (h₀, q₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * (6 * √g * m / (m' - 1))) * X + ENNReal.ofReal (C * (1 + Real.log (N + 1))) := by
  have hY := D.hY
  have g0 := hS.pos
  have d0 : 0 < m' - 1 := by linarith
  have CH := H.charged
  set θ := min 1 (ε / 4) with hθd
  have hθ : 0 < θ := lt_min one_pos (by linarith)
  have θ1 : θ ≤ 1 := min_le_left _ _
  have θ2 : θ ≤ ε / 4 := min_le_right _ _
  obtain ⟨r, c, hc, top', long, price⟩ := long_hold D hθ
  obtain ⟨β, hβ, lit⟩ := own r c hc.one top' long
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (show 0 < (ε / 4) / (1 + ε) by positivity) CH.st1
  set e := 1 - (1 - η / b) ^ J with he
  have e3 : 1 + 3 * θ ≤ (1 + ε) * e := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < 1 + ε)).1 hJ
    rw [he]; nlinarith
  have e0 : 0 < e := by by_contra hn; nlinarith [mul_nonneg (by linarith : 0 ≤ 1 + ε) (neg_nonneg.2 (not_lt.1 hn))]
  refine ⟨r, fun h₀ q₀ x₀ => ?_⟩
  set F := 5 * (Fintype.card O : ℝ) with hF
  set B := (r + 1) * ((1 + θ) * (4 * (D.Y ^ 2 * ∑ j ∈ range (r + 1), c j ^ 2) * (Fintype.card k - m) / β) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * F * sizes (D.as hc.one) h₀) with hB
  set A := (1 + θ) * (3 * D.Y * m * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2)) with hA
  set fl := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D Z W w x₀ + slack D Z W cap w + brings D Z W * (b / η)) with hfl
  set fi := ∫⁻ w, bel h₀ w * ENNReal.ofReal (cap w - D.worth Z w x₀) with hfi
  have fl_fin : fl ≠ ⊤ := modest_mean (((off_modest x₀).add (slack_modest mc)).add (modest_const _)) h₀
  have fi_fin : fi ≠ ⊤ := modest_mean (first_modest mc x₀) h₀
  set c0 := (D.Y ^ 2 * (D.E⁻¹ * (spr h₀)⁻¹).trace + far D S h₀ x₀) / (2 * g) with hc0
  set F0 := A * √g / ((m' - 1) * D.Y) with hF0
  have A0 : 0 ≤ A := by positivity
  have F00 : 0 ≤ F0 := by positivity
  set C := |B| + A * √(J + r + 1) + fi.toReal + F0 * |c0| + 2 * F0 / e * fl.toReal with hCd
  have fin_J := A0
  refine ⟨C, fun {L R} _ _ _ {nx b' σ} K r₀ hr N X hX => ?_⟩
  set Eb := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w) with hEb
  have Eb_fin : Eb ≠ ⊤ := modest_mean (gap_modest mt) h₀
  have hτ : ∀ (t : ℕ) (l : k → Bool), Measurable fun h : St k => coin t h l := coin_meas
  have lg : 1 ≤ 1 + Real.log (N + 1) := by have := Real.log_nonneg (show (1 : ℝ) ≤ N + 1 by have := Nat.cast_nonneg (α := ℝ) N; linarith); linarith
  -- the agent itself
  have up1 := below_most (b' := Prod.fst) (nx := ownNext D coin r) (σ := ownAct D coin) H mt mc N x₀ (h₀, q₀, 0, 0, x₀)
  simp only [lost_own] at up1
  have up2 := loses_dark hc (tame_any D) hθ hτ (coin_fair hc.one) hP m0 m1 hβ lit h₀ N q₀ x₀
  rw [← hB] at up2
  have n0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have J0 : (0 : ℝ) ≤ J := Nat.cast_nonneg _
  have r00 : (0 : ℝ) ≤ r := Nat.cast_nonneg _
  -- the floor under the other, on all but the last acts
  have lo : ENNReal.ofReal (A * √(N - J : ℕ)) ≤ ENNReal.ofReal (2 * F0 / e) * X + ENNReal.ofReal (2 * F0 / e * fl.toReal + F0 * |c0|) := by
    rcases le_or_gt N J with hNJ | hNJ
    · rw [Nat.sub_eq_zero_of_le hNJ]; simp
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt hNJ
    set n' := n + 1 with hn'
    have e1 : J + n + 1 - J = n' := by omega
    have e2 : J + n + 1 = J + n' := by omega
    rw [e1]
    rw [e2] at hX
    have b1 := below_least H mt mc K J n' x₀ r₀
    rw [hr] at b1
    have b2 := b1.trans (add_le_add hX le_rfl)
    rw [add_assoc] at b2
    have b3 := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) Eb_fin)).1 b2
    have f := floor_slow K hP' hS n' r₀ x₀
    rw [hr] at f
    set Lo := ∫⁻ w, bel h₀ w * lostR D nx σ n' 0 x₀ w r₀ with hLo
    have q1 : A * √(n' : ℕ) = F0 * ((m' - 1) * (D.Y * √(n' / g))) := by
      rw [hF0, Real.sqrt_div (Nat.cast_nonneg _)]; field_simp
    calc _ = ENNReal.ofReal F0 * ENNReal.ofReal ((m' - 1) * (D.Y * √(n' / g))) := by rw [q1, ENNReal.ofReal_mul F00]
      _ ≤ ENNReal.ofReal F0 * (2 * Lo + ENNReal.ofReal c0) := mul_le_mul_right f _
      _ = ENNReal.ofReal (2 * F0 / e) * (ENNReal.ofReal e * Lo) + ENNReal.ofReal F0 * ENNReal.ofReal c0 := by
        rw [mul_add, ← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul F00]
        rw [show F0 * 2 = 2 * F0 / e * e by field_simp, ENNReal.ofReal_mul (by positivity)]
      _ ≤ ENNReal.ofReal (2 * F0 / e) * (X + fl) + ENNReal.ofReal F0 * ENNReal.ofReal |c0| := add_le_add (mul_le_mul_right b3 _) (mul_le_mul_right (ENNReal.ofReal_le_ofReal (le_abs_self _)) _)
      _ = _ := by
        have : fl = ENNReal.ofReal fl.toReal := (ENNReal.ofReal_toReal fl_fin).symm
        rw [mul_add, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by positivity : 0 ≤ 2 * F0 / e), ENNReal.ofReal_mul F00, ← this, add_assoc]
  have fac : 2 * F0 / e ≤ (1 + ε) * (6 * √g * m / (m' - 1)) := by
    have p1 : √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) ≤ 1 + θ := by
      refine (Real.sqrt_le_sqrt price).trans ?_
      rw [Real.sqrt_le_left (by positivity)]; nlinarith
    have p2 : (1 + θ) * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) ≤ (1 + ε) * e := by
      refine (mul_le_mul_of_nonneg_left p1 (by positivity)).trans ?_; nlinarith
    have p3 : 2 * F0 = (1 + θ) * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) * (6 * √g * m / (m' - 1)) := by rw [hF0, hA]; field_simp; ring
    rw [div_le_iff₀ e0, p3]
    calc _ ≤ (1 + ε) * e * (6 * √g * m / (m' - 1)) := mul_le_mul_of_nonneg_right p2 (by positivity)
      _ = _ := by ring
  have root : A * √(N + r + 1) ≤ A * √(N - J : ℕ) + A * √(J + r + 1) := by
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩) A0
    have h1 : (N : ℝ) ≤ (N - J : ℕ) + J := by exact_mod_cast Nat.sub_le_iff_le_add.1 le_rfl
    rw [add_sq, Real.sq_sqrt (Nat.cast_nonneg _), Real.sq_sqrt (by positivity)]
    have : 0 ≤ 2 * √((N - J : ℕ) : ℝ) * √(J + r + 1) := by positivity
    linarith
  have up3 : ENNReal.ofReal ((1 + θ) * (3 * D.Y * m * √((r + 1) * (∑ j ∈ range (r + 1), c j ^ 2) * (N + r + 1))) + B * (1 + Real.log (N + 1))) ≤ ENNReal.ofReal (A * √(N - J : ℕ)) + ENNReal.ofReal (A * √(J + r + 1) + |B| * (1 + Real.log (N + 1))) := by
    rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [Real.sqrt_mul (by positivity)]
    have := mul_le_mul_of_nonneg_right (le_abs_self B) (by linarith : 0 ≤ 1 + Real.log (N + 1 : ℝ))
    calc _ = A * √(N + r + 1) + B * (1 + Real.log (N + 1)) := by rw [hA]; ring
      _ ≤ _ := by linarith
  have fi' : fi = ENNReal.ofReal fi.toReal := (ENNReal.ofReal_toReal fi_fin).symm
  refine up1.trans ((add_le_add le_rfl (up2.trans (up3.trans (add_le_add lo le_rfl)))).trans ?_)
  change N * Eb + fi + _ ≤ _
  rw [fi']
  calc _ = N * Eb + ENNReal.ofReal (2 * F0 / e) * X + (ENNReal.ofReal fi.toReal + ENNReal.ofReal (2 * F0 / e * fl.toReal + F0 * |c0|) + ENNReal.ofReal (A * √(J + r + 1) + |B| * (1 + Real.log (N + 1)))) := by ring
    _ ≤ _ := by
      refine add_le_add (add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal fac) _)) ?_
      rw [← ENNReal.ofReal_add ENNReal.toReal_nonneg (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      set y := 1 + Real.log (N + 1 : ℝ)
      have a1 : A * √(J + r + 1) ≤ A * √(J + r + 1) * y := le_mul_of_one_le_right (by positivity) lg
      have a2 : fi.toReal ≤ fi.toReal * y := le_mul_of_one_le_right ENNReal.toReal_nonneg lg
      have a3 : F0 * |c0| ≤ F0 * |c0| * y := le_mul_of_one_le_right (by positivity) lg
      have a4 : 2 * F0 / e * fl.toReal ≤ 2 * F0 / e * fl.toReal * y := le_mul_of_one_le_right (by positivity) lg
      rw [hCd]; linarith
/-- `near_best_all` with what its `g` is: a price that strays keep to, never below 1. As the file states it `g` is only some number above 0, any one that is large enough. -/
theorem near_best_all_told (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) : ∃ (m : ℕ) (g : ℝ) (M : Matrix k k ℝ) (S : Matrix s s ℝ), Missed D M m ∧ Stores D M S g ∧ (0 < m → 1 ≤ g) ∧ (2 ≤ m → ∀ ε : ℝ, 0 < ε → ∃ r : ℕ, ∀ (h₀ : St k) (q₀ : k → ℝ) (x₀ : s → ℝ), ∃ C : ℝ,
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (ownNext D coin r) (ownAct D coin) N 0 x₀ w (h₀, q₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * (6 * √g * m / (m - 1))) * X + ENNReal.ofReal (C * (1 + Real.log (N + 1)))) := by
  obtain ⟨m, M, hm, hM, lit⟩ := missed_any D
  obtain ⟨g, S, hS⟩ := stores_charged H.settled H.charged
  exact ⟨m, g, M, S, hM, hS.some hM, fun m0 => one_le hM (by exact_mod_cast m0) (hS.some hM), fun two ε hε => near_best H mt mc hM (hS.some hM) (by exact_mod_cast two) (by exact_mod_cast hm) lit hε⟩
end Near

/-! ### Both told `N` -/

section Hold
universe v
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y}

/-- `hold_least` with one number for all who hold, whatever they hold and for how long. The proof is the file's. -/
theorem hold_least_all (hS : 1 < S) (h₀ : St ι) (q₀ x₀ : ι → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ {Λ : Type v} [Fintype Λ] [Nonempty Λ] {τ : ℕ → St ι → Λ → ι → ℝ} {r : ℕ} (_ : ∀ t l, Measurable fun h => τ t h l) (_ : 2 * S ≤ r + 1) (M : ℕ),
    ENNReal.ofReal ((Fintype.card ι - 1) * (Y * √((M * (r + 1) : ℕ) / 14))) ≤ 2 * (∫⁻ w, bel h₀ w * lostR (flip ι S hS Y hY) (ownNext (flip ι S hS Y hY) τ r) (ownAct (flip ι S hS Y hY) τ) (M * (r + 1)) 0 x₀ w (h₀, q₀, 0, 0, x₀)) + ENNReal.ofReal C := by
  set D := flip ι S hS Y hY with hD
  have b0 := bit_pos hS
  have hP : Missed D D.E⁻¹ (Fintype.card ι) := missed_still fun _ => rfl
  have hE := hP.eye
  obtain ⟨ge, hg⟩ := D.eye.rows
  have hg' : ∀ C : Matrix ι ι ℝ, (D.E * C).trace = ∑ i, ge i ⬝ᵥ C *ᵥ ge i := fun C => by rw [← hg, eye_E]
  set P := D.E⁻¹ with hPd
  have hp := fun w : ι → ℝ => rest_proj hE (D.E *ᵥ w)
  have sP := fun w : ι → ℝ => rest_symm hP.symm (D.E *ᵥ w)
  have Einv : P = (bit S)⁻¹ • 1 := by
    rw [hPd, hD, flip_E]; exact inv_eq_right_inv (by rw [smul_mul_smul_comm, Matrix.one_mul, mul_inv_cancel₀ b0.ne', one_smul])
  have sees : ∀ w z, ∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i ⬝ᵥ z) ^ 2 ≤ (bit S)⁻¹ * ∑ j, z j ^ 2 := fun w z => by
    have h1 : z ⬝ᵥ P *ᵥ z = (bit S)⁻¹ * ∑ j, z j ^ 2 := by rw [Einv, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct]; congr 1; exact sum_congr rfl fun j _ => (sq _).symm
    rw [← h1, ask_tells hg (hp w) (sP w), rest_vec, dotProduct_sub, dotProduct_smul, smul_eq_mul, dotProduct_comm z (P *ᵥ (D.E *ᵥ w))]
    have := mul_nonneg (inv_nonneg.2 (dark_nn hE (D.E *ᵥ w))) (mul_self_nonneg ((P *ᵥ (D.E *ᵥ w)) ⬝ᵥ z))
    linarith
  have mr : Measurable fun w => x₀ - D.rest w := ((flat_const x₀).sub (flat_rest D)).meas
  -- where a held stray leads, and what it costs
  have lead : ∀ (q w x z : ι → ℝ) j, drive D z (D.act q x - D.act w x) j = back S * z j + (1 - back S) * (bit S * (q j - w j)) := fun q w x z j => by
    rw [hD, flip_drive, flip_act, flip_act]; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have cost : ∀ q w x : ι → ℝ, 28 * D.lacks w x (D.act q x) = (bit S)⁻¹ * (14 * ∑ j, (bit S * (q j - w j)) ^ 2) := fun q w x => by
    rw [D.lacks_eq, hD, flip_E, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct]
    have : ∑ j, (bit S * (q j - w j)) ^ 2 = bit S ^ 2 * ∑ j, (q - w) j * (q - w) j := by rw [mul_sum]; exact sum_congr rfl fun j _ => by simp only [Pi.sub_apply]; ring
    rw [this]; field_simp; ring
  set V : ℝ≥0∞ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w)) with hV
  have V_fin : V ≠ ⊤ := by
    have hy := (flat_const x₀).sub (flat_rest D)
    have h := ((modest_dot hy hy).mul (c := 8 * S) (by linarith)).mul (inv_nonneg.2 b0.le)
    have e : (fun w => laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w)) = fun w => (bit S)⁻¹ * (8 * S * ((x₀ - D.rest w) ⬝ᵥ (x₀ - D.rest w))) := by
      funext w; simp only [laid, yet, ite_true]; rw [dotProduct, ← mul_sum]; congr 2; exact sum_congr rfl fun j _ => sq _
    rw [hV]; simp only [show ∀ w, laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w) = _ from fun w => congrFun e w]; exact modest_mean h h₀
  refine ⟨Y ^ 2 / 28 * |(D.E⁻¹ * (spr h₀)⁻¹).trace| + 1 / 28 * V.toReal, by positivity, fun {Λ} _ _ {τ r} hτ hr M => ?_⟩
  have K := own_keeps (D := D) (r := r) hτ
  set N := M * (r + 1) with hN
  rcases Nat.eq_zero_or_pos N with h0 | hNp
  · rw [h0]; simp
  have nn : (0 : ℝ) < N := by exact_mod_cast hNp
  set a : ℝ := Y * √(N / 14) / N with ha
  have a0 : 0 ≤ a := by positivity
  have aN : N * a = Y * √(N / 14) := by rw [ha]; field_simp
  have a2 : N * a ^ 2 = Y ^ 2 / 14 := by rw [ha, div_pow, mul_pow, Real.sq_sqrt (by positivity)]; field_simp
  have key := floor_path (G := fun n _ (R : Own ι ι) x => (∃ m, n = m * (r + 1) + R.2.2.1) ∧ R.2.2.2.2 = x) (V := laid S) (Q := owed S) (ρ := 28) (q := fun t => if t < N then a else 0) (C := 1 / 28) K hg' (v := fun i w => rest P (D.E *ᵥ w) *ᵥ ge i) (fun i => by have := rest_meas (D := D.eye) P (ge i); simpa only [eye_E] using this)
    (fun i w => by rw [← move (sP w), rest_best hE, dotProduct_zero]) (fun i w j o => by rw [← move (sP w), rest_deaf hP, dotProduct_zero]) (fun _ _ z => mul_nonneg (inv_nonneg.2 b0.le) (sum_nonneg fun j _ => yet_nn hS _ _ _)) (fun _ _ => mul_nonneg (inv_nonneg.2 b0.le) (by positivity))
    (fun R {ζ} hζ => by
      have mj : ∀ j, Measurable fun w => ζ w j := fun j => (measurable_pi_apply j).comp hζ
      refine (Finset.measurable_sum _ fun j _ => ?_).const_mul _
      have mw : Measurable fun w : ι → ℝ => bit S * (R.2.1 j - w j) := ((measurable_pi_apply j).const_sub _).const_mul _
      have mz := mj j
      unfold yet; split_ifs
      · exact (mz.pow_const 2).const_mul _
      · exact (((mw.pow_const 2).const_mul _).add (((mz.sub mw).pow_const 2).const_mul _)).add (((mw.pow_const 2).add (((mz.sub mw).pow_const 2).const_mul _)).const_mul _))
    (fun R => (owed_modest R hS).1) (fun R h => modest_mean (owed_modest R hS) h) (fun _ _ _ _ => ⟨rfl, rfl⟩) (by norm_num)
    (fun _ R _ w z ⟨⟨m, hm⟩, _⟩ => by
      have : R.2.2.1 = 0 := by omega
      have e : owed S R w = 0 := by rw [owed, this]; simp
      rw [e]; exact mul_nonneg (inv_nonneg.2 b0.le) (sum_nonneg fun j _ => yet_nn hS _ _ _))
    (fun n _ R _ l _ _ ⟨⟨m, hm⟩, _⟩ => ⟨by
      by_cases h : R.2.2.1 = 0
      · obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by rcases m with _ | m <;> simp_all⟩
        refine ⟨m', ?_⟩; simp only [ownNext, h, ite_true]; rw [h] at hm; ring_nf at hm ⊢; omega
      · refine ⟨m, ?_⟩; simp only [ownNext, h, ite_false]; omega, rfl⟩)
    (fun n t R x l o w z hG => by
      obtain ⟨-, hx⟩ := hG
      have hH : ∀ y : ι → ℝ, D.H *ᵥ y = y := fun y => one_mulVec y
      have eA : ownAct D τ t R l = D.act (holds τ R l) x := by rw [ownAct, hx]
      rw [eA, hH]
      set p := holds τ R l with hpdef
      have h1 := sees w (drive D z (D.act p x - D.act w x))
      refine (add_le_add (add_le_add h1 le_rfl) le_rfl).trans ?_
      rw [cost p w x]
      set X : ι → ℝ := fun j => bit S * (p j - w j) with hX
      have hz : ∀ j, drive D z (D.act p x - D.act w x) j = back S * z j + (1 - back S) * X j := lead p w x z
      have la : ∀ y, laid S (ownNext D τ r R l (come D x (D.act p x) o) 0) w y = (bit S)⁻¹ * ∑ j, yet S (if R.2.2.1 = 0 then r else R.2.2.1 - 1) (X j) (y j) := fun y => rfl
      have ow : owed S (ownNext D τ r R l (come D x (D.act p x) o) 0) w = (bit S)⁻¹ * (14 * (if R.2.2.1 = 0 then r else R.2.2.1 - 1 : ℕ) * ∑ j, X j ^ 2) := rfl
      rw [la, ow]
      simp only [hz]
      by_cases h : R.2.2.1 = 0
      · have o0 : owed S R w = 0 := by rw [owed, h]; simp
        have l0 : laid S R w z = (bit S)⁻¹ * ∑ j, yet S 0 (X j) (z j) := by rw [laid, h]; simp only [yet, ite_true]
        rw [o0, l0, ite_eq_left h, add_zero, ← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.2 b0.le)
        have := sum_le_sum fun j (_ : j ∈ univ) => yet_start hS hr (X j) (z j)
        rw [sum_add_distrib, sum_add_distrib, ← mul_sum] at this
        linarith
      · obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h
        have hq : p = R.2.1 := by rw [hpdef, holds, ite_eq_right h]
        have o1 : owed S R w = (bit S)⁻¹ * (14 * (i + 1 : ℕ) * ∑ j, X j ^ 2) := by rw [owed, hi, ← hq]
        have l1 : laid S R w z = (bit S)⁻¹ * ∑ j, yet S (i + 1) (X j) (z j) := by rw [laid, hi, ← hq]
        rw [o1, l1, ite_eq_right h, hi, Nat.succ_sub_one, ← mul_add, ← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.2 b0.le)
        have := sum_le_sum fun j (_ : j ∈ univ) => yet_step hS i (X j) (z j)
        rw [sum_add_distrib] at this
        push_cast; linarith)
    (fun t => by split_ifs <;> positivity) (by positivity) (fun t n => by
      calc ∑ i ∈ range n, (if t + 1 + i < N then a else 0) ^ 2 = ∑ i ∈ (range n).filter (fun i => t + 1 + i < N), a ^ 2 := by rw [sum_filter]; exact sum_congr rfl fun i _ => by split_ifs <;> simp
        _ ≤ ∑ i ∈ range N, a ^ 2 := sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [mem_filter, mem_range] at hi ⊢; omega) fun _ _ _ => sq_nonneg _
        _ = N * a ^ 2 := by simp
        _ = _ := by rw [a2]; change _ = 2 * Y ^ 2 * _; ring) N 0 (h₀, q₀, 0, 0, x₀) x₀ mr (fun i w j => by simp) ⟨⟨M, by simp [hN]⟩, rfl⟩
  have e2 : ∑ i ∈ range N, (if 0 + i < N then a else 0) = N * a := by
    rw [sum_congr rfl fun i hi => ite_eq_left (by simpa using mem_range.1 hi)]; simp
  have e3 : ∑ i ∈ range N, (if 0 + i < N then a else 0) ^ 2 = N * a ^ 2 := by
    rw [sum_congr rfl fun i hi => by rw [ite_eq_left (by simpa using mem_range.1 hi)]]; simp
  simp only [e2, e3, aN, a2] at key
  rw [show (1 : ℝ) + 1 / 28 * 28 = 2 by norm_num] at key
  have low : ENNReal.ofReal (Fintype.card ι - 1) ≤ ∫⁻ w, bel h₀ w * ENNReal.ofReal (∑ i, ge i ⬝ᵥ rest P (D.E *ᵥ w) *ᵥ ge i) := by
    calc _ = ∫⁻ w, ENNReal.ofReal (Fintype.card ι - 1) * bel h₀ w := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
      _ ≤ _ := lintegral_mono fun w => by
        rw [mul_comm]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
        rw [← hg]; exact rest_many hE _
  have high : ∫⁻ w, bel h₀ w * ENNReal.ofReal (∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i) ⬝ᵥ (spr h₀)⁻¹ *ᵥ (rest P (D.E *ᵥ w) *ᵥ ge i)) ≤ ENNReal.ofReal |(D.E⁻¹ * (spr h₀)⁻¹).trace| := by
    calc _ ≤ ∫⁻ w, ENNReal.ofReal |(D.E⁻¹ * (spr h₀)⁻¹).trace| * bel h₀ w := lintegral_mono fun w => by
          rw [mul_comm (ENNReal.ofReal _)]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          rw [ask_cost hg (hp w) (sP w)]; exact (ask_low (D := D.eye) (hp w) (sP w) (spr_pos _).inv).trans (le_abs_self _)
      _ = _ := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
  have aa : 0 ≤ Y * √(N / 14) := by positivity
  calc _ = ENNReal.ofReal (Y * √(N / 14)) * ENNReal.ofReal (Fintype.card ι - 1) := by rw [← ENNReal.ofReal_mul aa]; congr 1; ring
    _ ≤ _ := (mul_le_mul_right low _).trans le_self_add
    _ ≤ _ := key
    _ ≤ _ := by
      rw [add_assoc]
      refine add_le_add (le_of_eq (by norm_num)) ?_
      rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 28), ENNReal.ofReal_toReal V_fin, ENNReal.ofReal_mul (by positivity : 0 ≤ Y ^ 2 / 28)]
      refine add_le_add ((mul_le_mul_right high _).trans (le_of_eq ?_)) le_rfl
      congr 2; ring
end Hold

section Beat
universe v
variable {S Y b : ℝ} {hS : 1 < S} {hY : 0 < Y} {top cap : (Fin 2 → ℝ) → ℝ}

/-- **`swings_beat` for those who hold and are told `N` as well**, and pick stray and length by it: `N₀` is one for all of them. The proof is the file's. -/
theorem swings_beat_told (H : Roofed (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) (flipP (Fin 2) S).Q 1 b top cap) (mt : Modest top) (mc : Modest cap) (h₀ : St (Fin 2)) (q₀ x₀ : Fin 2 → ℝ) :
    ∃ N₀ : ℕ, ∀ N : ℕ, N₀ ≤ N → ∃ U : ℕ → Fin 2 → ℝ,
      ∫⁻ w, bel h₀ w * below (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) top (swingNext (flip (Fin 2) S hS Y hY)) (swingAct S U) N 0 x₀ w (h₀, 0, 0, x₀) ≤
        N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) w)) + ENNReal.ofReal (10 * (Y * √N) / (2 * S - 1))
      ∧ ∀ {Λ : Type v} [Fintype Λ] [Nonempty Λ] {τ : ℕ → St (Fin 2) → Λ → Fin 2 → ℝ} {r : ℕ} (_ : ∀ t l, Measurable fun h => τ t h l) (_ : 2 * S ≤ r + 1) (_ : 100 * r ≤ N),
      N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) w)) + ENNReal.ofReal ((2 * S - 1) / 200 * (10 * (Y * √N) / (2 * S - 1))) ≤
        ∫⁻ w, bel h₀ w * below (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) top (ownNext (flip (Fin 2) S hS Y hY) τ r) (ownAct (flip (Fin 2) S hS Y hY) τ) N 0 x₀ w (h₀, q₀, 0, 0, x₀) := by
  set D := flip (Fin 2) S hS Y hY with hD
  have d0 : 0 < 2 * S - 1 := by linarith
  set Ē := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D (flipP (Fin 2) S) ((S - 1) • 1) w)
  -- who swings
  obtain ⟨C₁, C₁0, up⟩ := swings_most (Y := Y) (hY := hY) hS h₀ x₀
  have fin1 := modest_mean (first_modest (D := D) (Z := (S - 1) • 1) mc x₀) h₀
  set T₁ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (cap w - D.worth ((S - 1) • 1) w x₀)
  have e1 : T₁ = ENNReal.ofReal T₁.toReal := (ENNReal.ofReal_toReal fin1).symm
  have T₁0 : 0 ≤ T₁.toReal := ENNReal.toReal_nonneg
  -- who holds
  obtain ⟨C₂, C₂0, lo⟩ := hold_least_all.{v} (hY := hY) hS h₀ q₀ x₀
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (by norm_num : (0 : ℝ) < 1 / 2) H.charged.st1
  have fin2 := modest_mean (((off_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) x₀).add (slack_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) mc)).add (modest_const (brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)))) h₀
  set T₂ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D ((S - 1) • 1) (flipP (Fin 2) S).Q w x₀ + slack D ((S - 1) • 1) (flipP (Fin 2) S).Q cap w + brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)) with hT₂
  have e2 : T₂ = ENNReal.ofReal T₂.toReal := (ENNReal.ofReal_toReal fin2).symm
  have T₂0 : 0 ≤ T₂.toReal := ENNReal.toReal_nonneg
  obtain ⟨N₁, big₁⟩ := big ((2 * S - 1) * (T₁.toReal + C₁) * 10 / Y)
  obtain ⟨N₂, big₂⟩ := big (80 * (T₂.toReal + C₂ / 4) / Y)
  refine ⟨max (max N₁ N₂) (20 * J + 200), fun N hN => ?_⟩
  have n1 : N₁ ≤ N := (le_max_left _ _).trans ((le_max_left _ _).trans hN)
  have n2 : N₂ ≤ N := (le_max_right _ _).trans ((le_max_left _ _).trans hN)
  have n3 : 20 * J + 200 ≤ N := (le_max_right _ _).trans hN
  have b1 := big₁ N n1
  have b2 := big₂ N n2
  rw [div_le_iff₀ hY] at b1 b2
  have n100 : (100 : ℝ) ≤ N := by exact_mod_cast (show 100 ≤ N by omega)
  obtain ⟨U, hU⟩ := up ((N + 1) / 2)
  refine ⟨U, ?_, ?_⟩
  · have A := below_most (b' := Prod.fst) (nx := swingNext D) (σ := swingAct S U) H mt mc N x₀ (h₀, 0, 0, x₀)
    refine A.trans ?_
    rw [add_assoc]
    refine add_le_add le_rfl ?_
    have L : ∫⁻ w, bel h₀ w * lostR D (swingNext D) (swingAct S U) N 0 x₀ w (h₀, 0, 0, x₀) ≤ ENNReal.ofReal (13 * (Y * √(bit S * ((N + 1) / 2 : ℕ))) + C₁) :=
      (lintegral_mono fun w => mul_le_mul_right (lost_mono (by omega) _ _ _ _) _).trans hU
    refine (add_le_add (le_of_eq e1) L).trans ?_
    rw [← ENNReal.ofReal_add T₁0 (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have s1 : √(bit S * ((N + 1) / 2 : ℕ)) ≤ 3 / 4 * √N / (2 * S - 1) := by
      refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
      have h1 : (((N + 1) / 2 : ℕ) : ℝ) ≤ (N + 1) / 2 := by exact_mod_cast Nat.cast_div_le (m := N + 1) (n := 2) (α := ℝ)
      rw [bit, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), one_div, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right (by linarith) (by positivity)
    have s2 : T₁.toReal + C₁ ≤ 1 / 10 * (Y * √N) / (2 * S - 1) := by rw [le_div_iff₀ d0]; linarith
    have s3 := mul_le_mul_of_nonneg_left s1 (by positivity : 0 ≤ 13 * Y)
    have s4 : 13 * Y * (3 / 4 * √N / (2 * S - 1)) = 39 / 4 * (Y * √N) / (2 * S - 1) := by ring
    have s5 : 10 * (Y * √N) / (2 * S - 1) = 39 / 4 * (Y * √N) / (2 * S - 1) + 1 / 10 * (Y * √N) / (2 * S - 1) + 3 / 20 * (Y * √N) / (2 * S - 1) := by ring
    have s6 : 0 ≤ 3 / 20 * (Y * √N) / (2 * S - 1) := by positivity
    linarith
  · intro Λ _ _ τ r hτ hr long
    have K := own_keeps (D := D) (r := r) hτ
    obtain ⟨n, hn⟩ : ∃ n, N = J + n := ⟨N - J, by omega⟩
    have A := below_least H mt mc K J n x₀ (h₀, q₀, 0, 0, x₀)
    have B := lo hτ hr (n / (r + 1))
    set L := ∫⁻ w, bel h₀ w * lostR D (ownNext D τ r) (ownAct D τ) n 0 x₀ w (h₀, q₀, 0, 0, x₀) with hL
    have B1 := B.trans (add_le_add (mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (lost_mono (Nat.div_mul_le_self n (r + 1)) _ _ _ _) _) 2) le_rfl)
    change _ ≤ 2 * L + _ at B1
    have e3 : (2 * S - 1) / 200 * (10 * (Y * √N) / (2 * S - 1)) = Y * √N / 20 := by have := d0.ne'; field_simp; norm_num
    rw [e3]
    have near : (N : ℝ) * (9 / 10) ≤ (n / (r + 1) * (r + 1) : ℕ) := by
      have := Nat.div_add_mod n (r + 1); have h2 : n % (r + 1) < r + 1 := Nat.mod_lt n (Nat.succ_pos r)
      have h3 : 9 * N ≤ 10 * (n / (r + 1) * (r + 1)) := by rw [mul_comm (r + 1)] at this; omega
      have h4 : (9 : ℝ) * N ≤ 10 * ((n / (r + 1) * (r + 1) : ℕ) : ℝ) := by exact_mod_cast h3
      linarith
    have s1 : √N / 4 ≤ √((n / (r + 1) * (r + 1) : ℕ) / 14) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]; linarith
    have s2 := mul_le_mul_of_nonneg_left s1 hY.le
    have key : ENNReal.ofReal (Y * √N / 20) + T₂ ≤ ENNReal.ofReal (1 - (1 - 1 / b) ^ J) * L := by
      have h1 : ENNReal.ofReal (Y * √N / 20 + T₂.toReal) + ENNReal.ofReal (C₂ / 4) ≤ ENNReal.ofReal (1 / 4) * (2 * L) + ENNReal.ofReal (C₂ / 4) := by
        have h2 : ENNReal.ofReal (C₂ / 4) = ENNReal.ofReal (1 / 4) * ENNReal.ofReal C₂ := by rw [← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), h2, ← mul_add]
        refine le_trans ?_ (mul_le_mul_right B1 _)
        rw [← ENNReal.ofReal_mul (by norm_num)]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [Fintype.card_fin]; push_cast at s2 ⊢
        linarith
      have h3 := (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h1
      rw [ENNReal.ofReal_add (by positivity) T₂0, ← e2] at h3
      refine h3.trans ?_
      rw [← mul_assoc]
      refine mul_le_mul_left ?_ L
      rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_mul (by norm_num)]
      exact ENNReal.ofReal_le_ofReal (by linarith)
    have F := (add_le_add_right key (N * Ē))
    rw [← add_assoc] at F
    rw [hn] at F ⊢
    exact (ENNReal.add_le_add_iff_right fin2).1 (F.trans A)
end Beat

end Checks
end DelayedConstant
end Bamdp

#print axioms Bamdp.DelayedConstant.Checks.loop
#print axioms Bamdp.DelayedConstant.Checks.one_le
#print axioms Bamdp.DelayedConstant.Checks.stores_push
#print axioms Bamdp.DelayedConstant.Checks.stores_free
#print axioms Bamdp.DelayedConstant.Checks.flip_least
#print axioms Bamdp.DelayedConstant.Checks.beside_keeps
#print axioms Bamdp.DelayedConstant.Checks.beside_below
#print axioms Bamdp.DelayedConstant.Checks.near_best_by
#print axioms Bamdp.DelayedConstant.Checks.near_best_all_told
#print axioms Bamdp.DelayedConstant.Checks.hold_least_all
#print axioms Bamdp.DelayedConstant.Checks.swings_beat_told
