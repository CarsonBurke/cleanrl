import BamdpFarAct

/-!
# A whole life of the plain state: what the first claims cost stands as a term

One state `(w, P)`, one write along the doubt for every link, one error, acts best by the claims. No discount, no try of what is in doubt, nothing asked of the claims at first. A body without chance; that there is none is an assumption.

* `entry`: the pay of an act is its claim, less the claim read for the next act after the write, plus a share of the error met. No right weights, no fit is asked.
* `gathered`: those shares sum to at most `√(B + R / v) (√(n v) + √(κ G))` over `n` links: `B` what the first guess is off by, `R` what the best weights leave over on the record, `κ` the first doubt at a key, `G` the log of what the record took from the doubt.
* `plain_life`: so a life lacks at most that, plus, for each stretch, what the claim at its start is short of its worth. `plain_fair`: the learner sees only what its own acts did.
* `plain_even`: with `v` set to `κ G / n` the first part is `2 √(κ G B) + 2 n e` for keys that leave at most `e` over at a link: a misfit costs its own size at each act and isn't multiplied by the length.

What it doesn't say: that the claims at the starts of stretches are high enough later on. `FarAct.stale` is a life where they are high at first and fall short for ever (there with `v = 0`; this learner in that world, with `v > 0` and claims of 1 at first, did the same in a run, which isn't a proof). The worth of a stretch is counted against the next start the learner came to, so where starts differ that term also holds what a worse start costs. And `R` holds the learner's own changes of mind (`FarAct.mistakes_are_left`): a link written with an act that is no longer taken leaves over what that act was short of. It is dear here: a single one of size `T` puts up to `2 T √n` into `plain_even`'s setting, all of a life of `T` stretches of `T` acts. Whether the learner can lose that much by it, or only the bound does, is open. Reading the next act of old links again with today's act would take that out; it isn't treated here. `G` in `plain_even` depends on `v` in turn when it is taken from `room`, so `v` is a fixed point there and needs the length of the life.

The sum over writes is the usual log-determinant count of linear bandits (Abbasi-Yadkori, Pal, Szepesvari 2011) and the fit that of Kalman temporal differences (Geist, Pietquin 2010).
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarPlain
open Finset LifeList Far FarAct Gaussian

variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ}

/-- The error met at link `t`, before it is written. -/
noncomputable def err (v : ℝ) (P0 : Matrix k k ℝ) (w0 : k → ℝ) (d : ℕ → k → ℝ) (r : ℕ → ℝ) (t : ℕ) : ℝ := r t - d t ⬝ᵥ told v P0 w0 d r t

/-- **One entry of the ledger.** A link from key `c` to key `c'`. What it paid is the claim at `c` before the write, less the claim at `c'` after it, plus a share of the error met. -/
theorem entry (hv : 0 < v) (hP : P0.PosDef) (t : ℕ) {c c' : k → ℝ} (h : d t = c - c') :
    r t = c ⬝ᵥ told v P0 w0 d r t - c' ⬝ᵥ told v P0 w0 d r (t + 1) + err v P0 w0 d r t * ((v + c ⬝ᵥ cov v P0 d t *ᵥ d t) / Belief.spread v (cov v P0 d t) (d t)) := by
  have h0 := form_nonneg (cov_pos (φ := d) hv hP t) (d t)
  have hS : Belief.spread v (cov v P0 d t) (d t) = v + (c ⬝ᵥ cov v P0 d t *ᵥ d t - c' ⬝ᵥ cov v P0 d t *ᵥ d t) := by
    rw [← sub_dotProduct, ← h]; rfl
  have hS0 : 0 < Belief.spread v (cov v P0 d t) (d t) := by change 0 < v + _; linarith
  have e : r t = err v P0 w0 d r t + (c ⬝ᵥ told v P0 w0 d r t - c' ⬝ᵥ told v P0 w0 d r t) := by rw [err, ← sub_dotProduct, ← h]; ring
  have e2 : c' ⬝ᵥ told v P0 w0 d r (t + 1) = c' ⬝ᵥ told v P0 w0 d r t + err v P0 w0 d r t * (c' ⬝ᵥ cov v P0 d t *ᵥ d t / Belief.spread v (cov v P0 d t) (d t)) := by
    rw [told, dotProduct_add, dotProduct_smul, Belief.gain, dotProduct_smul, smul_eq_mul, smul_eq_mul, err]; ring
  have e3 : (v + c ⬝ᵥ cov v P0 d t *ᵥ d t) / Belief.spread v (cov v P0 d t) (d t) = 1 + c' ⬝ᵥ cov v P0 d t *ᵥ d t / Belief.spread v (cov v P0 d t) (d t) := by
    rw [div_eq_iff hS0.ne', add_mul, div_mul_cancel₀ _ hS0.ne', hS]; ring
  rw [e2, e3]; linarith

/-- **What all errors met can cost.** `c t` are the keys the claims are read at, in doubt by at most `κ` at first. -/
theorem gathered (hv : 0 < v) (hP : P0.PosDef) (θ : k → ℝ) {κ G : ℝ} (hκ : 0 ≤ κ) (c : ℕ → k → ℝ) (n : ℕ) (hc : ∀ t, c t ⬝ᵥ P0 *ᵥ c t ≤ κ) (hG : Real.log P0.det - Real.log (cov v P0 d n).det ≤ G) :
    -∑ t ∈ range n, err v P0 w0 d r t * ((v + c t ⬝ᵥ cov v P0 d t *ᵥ d t) / Belief.spread v (cov v P0 d t) (d t))
      ≤ √(Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2) * (√(n * v) + √(κ * G)) := by
  set s : ℕ → ℝ := fun t => Belief.spread v (cov v P0 d t) (d t) with hs
  set q : ℕ → ℝ := fun t => c t ⬝ᵥ cov v P0 d t *ᵥ d t with hq
  have h0 : ∀ t, 0 ≤ d t ⬝ᵥ cov v P0 d t *ᵥ d t := fun t => form_nonneg (cov_pos (φ := d) hv hP t) (d t)
  have es : ∀ t, s t = v + d t ⬝ᵥ cov v P0 d t *ᵥ d t := fun _ => rfl
  have s0 : ∀ t, 0 < s t := fun t => by rw [es]; linarith [h0 t]
  have sq : ∀ t, √(s t) ^ 2 = s t := fun t => Real.sq_sqrt (s0 t).le
  have rs : ∀ t, √(s t) ≠ 0 := fun t => (Real.sqrt_pos.2 (s0 t)).ne'
  have a1 : ∑ t ∈ range n, (-err v P0 w0 d r t / √(s t)) ^ 2 ≤ Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2 := by
    have h1 : 0 ≤ Belief.energy (cov v P0 d n) (told v P0 w0 d r n) θ := by rw [Belief.energy]; exact form_nonneg (cov_pos hv hP n).inv _
    rw [← met hv hP θ n]
    refine le_trans (le_of_eq (sum_congr rfl fun t _ => ?_)) (le_add_of_nonneg_right h1)
    rw [div_pow, sq, neg_sq, div_eq_inv_mul]; rfl
  have a2 : ∑ t ∈ range n, (v / √(s t)) ^ 2 ≤ n * v := by
    calc _ ≤ ∑ t ∈ range n, v := sum_le_sum fun t _ => by
          rw [div_pow, sq, div_le_iff₀ (s0 t), es]; nlinarith [mul_nonneg hv.le (h0 t)]
      _ = _ := by simp
  have a3 : ∑ t ∈ range n, (q t / √(s t)) ^ 2 ≤ κ * G := by
    refine le_trans ?_ (mul_le_mul_of_nonneg_left ((mends hv hP n).trans hG) hκ)
    rw [mul_sum]
    refine sum_le_sum fun t _ => ?_
    have hPt := cov_pos (φ := d) hv hP t
    have g1 := cauchy hPt (c t) (cov v P0 d t *ᵥ d t)
    rw [inv_mulVec hPt, dotProduct_comm (cov v P0 d t *ᵥ d t)] at g1
    have g2 := put_together (d := d) hv hP (c t) (fun _ => 0) t
    simp at g2
    have g3 : q t ^ 2 ≤ κ * (d t ⬝ᵥ cov v P0 d t *ᵥ d t) := g1.trans (mul_le_mul_of_nonneg_right (g2.trans (hc t)) (h0 t))
    rw [div_pow, sq, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right g3 (s0 t).le
  have e : -∑ t ∈ range n, err v P0 w0 d r t * ((v + q t) / s t) = ∑ t ∈ range n, (-err v P0 w0 d r t / √(s t)) * (v / √(s t)) + ∑ t ∈ range n, (-err v P0 w0 d r t / √(s t)) * (q t / √(s t)) := by
    rw [← sum_add_distrib, ← sum_neg_distrib]
    refine sum_congr rfl fun t _ => ?_
    have := sq t
    rw [div_mul_div_comm, div_mul_div_comm, ← pow_two, this]; ring
  change -∑ t ∈ range n, err v P0 w0 d r t * ((v + q t) / s t) ≤ _
  rw [e, mul_add]
  refine add_le_add ((Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_) ((Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_)
  · exact mul_le_mul (Real.sqrt_le_sqrt a1) (Real.sqrt_le_sqrt a2) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  · exact mul_le_mul (Real.sqrt_le_sqrt a1) (Real.sqrt_le_sqrt a3) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)

/-- Claims along stretches of `T` acts: within one, what is read for the next act is at most what that act claims; at its end nothing is read. -/
lemma stretches {T : ℕ} (hT : 0 < T) (c e : ℕ → ℝ) (within : ∀ t, (t + 1) % T ≠ 0 → e t ≤ c (t + 1)) (ends : ∀ t, (t + 1) % T = 0 → e t = 0) : ∀ E : ℕ, ∑ j ∈ range E, c (j * T) ≤ ∑ t ∈ range (E * T), (c t - e t)
  | 0 => by simp
  | E + 1 => by
    have one : ∀ i < T, c (E * T) - e (E * T + i) ≤ ∑ l ∈ range (i + 1), (c (E * T + l) - e (E * T + l)) := fun i => by
      induction i with
      | zero => intro _; simp
      | succ i ih =>
        intro hi
        have := within (E * T + i) (by rw [add_assoc, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hi]; omega)
        rw [sum_range_succ]; have := ih (by omega); rw [← add_assoc] at *; linarith
    have h := one (T - 1) (by omega)
    rw [Nat.sub_add_cancel hT, ends (E * T + (T - 1)) (by rw [show E * T + (T - 1) + 1 = (E + 1) * T by rw [Nat.succ_mul]; omega]; exact Nat.mul_mod_left _ _), sub_zero] at h
    rw [sum_range_succ, Nat.succ_mul, sum_range_add]
    exact add_le_add (stretches hT c e within ends E) h

section Learner
variable {S A : Type*} [Fintype A] [Nonempty A]

/-- The act that claims most. -/
noncomputable def top (w : k → ℝ) (φ : A → k → ℝ) : A := (exists_max_image univ (fun a => φ a ⬝ᵥ w) univ_nonempty).choose

lemma top_le (w : k → ℝ) (φ : A → k → ℝ) (a : A) : φ a ⬝ᵥ w ≤ φ (top w φ) ⬝ᵥ w := (exists_max_image univ (fun a => φ a ⬝ᵥ w) univ_nonempty).choose_spec.2 a (mem_univ a)

variable (f : S → A → S) (r : S → A → ℝ) (K : ℕ → S → A → k → ℝ) (v : ℝ) (T : ℕ) (w0 : k → ℝ) (P0 : Matrix k k ℝ) (x0 : S)

/-- The key of the act taken at `x`, less the key of the act that claims most where it led; nothing is read past the end of a stretch. With `T` the whole life there is one stretch. -/
noncomputable def link (t : ℕ) (x : S) (w : k → ℝ) : k → ℝ :=
  K t x (top w (K t x)) - if (t + 1) % T = 0 then 0 else K (t + 1) (f x (top w (K t x))) (top w (K (t + 1) (f x (top w (K t x)))))

/-- The learner's life: where it is, and its one state. It takes the act that claims most, and writes the link along the doubt. -/
noncomputable def live : ℕ → S × (k → ℝ) × Matrix k k ℝ
  | 0 => (x0, w0, P0)
  | t + 1 =>
    let m := live t
    let a := top m.2.1 (K t m.1)
    let d := link f K T t m.1 m.2.1
    (f m.1 a, m.2.1 + (r m.1 a - d ⬝ᵥ m.2.1) • Belief.gain v m.2.2 d, Belief.stepP v d m.2.2)

/-- What it is paid. -/
noncomputable def paid (t : ℕ) : ℝ := let m := live f r K v T w0 P0 x0 t; r m.1 (top m.2.1 (K t m.1))

variable {f r K v T w0 P0 x0}

/-- **It sees of the world only what its own acts did.** -/
theorem plain_fair {f' : S → A → S} {r' : S → A → ℝ} (n : ℕ)
    (same : ∀ t < n, let m := live f r K v T w0 P0 x0 t; f' m.1 (top m.2.1 (K t m.1)) = f m.1 (top m.2.1 (K t m.1)) ∧ r' m.1 (top m.2.1 (K t m.1)) = r m.1 (top m.2.1 (K t m.1))) :
    live f' r' K v T w0 P0 x0 n = live f r K v T w0 P0 x0 n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have e := ih fun t ht => same t (by omega)
    obtain ⟨h1, h2⟩ := same n n.lt_succ_self
    simp only [live, e, link, h1, h2]

/-- **A whole life of the plain state, whatever it claims at first.** `E` stretches of `T` acts, no chance; `b j` any acts, as the best ones at the starts. The life lacks, against the best that knows the world and so against the Bayes optimum:
what the claim at `b j` is short of the worth of stretch `j`, summed over the stretches; and the errors met, for any weights `θ`. -/
theorem plain_life [Nonempty k] (hv : 0 < v) (hP : P0.PosDef) (hT : 0 < T) {κ L : ℝ} (hL : 0 ≤ L) (hκ : ∀ t x a, K t x a ⬝ᵥ P0 *ᵥ K t x a ≤ κ) (long : ∀ t x a, K t x a ⬝ᵥ K t x a ≤ L) (θ : k → ℝ) (E : ℕ) (b : ℕ → A) :
    let m := live f r K v T w0 P0 x0
    let s := fun j => (m (j * T)).1
    Loops.best f r (E * T) x0 - ∑ t ∈ range (E * T), paid f r K v T w0 P0 x0 t
      ≤ ∑ j ∈ range E, (Loops.best f r ((E - j) * T) (s j) - Loops.best f r ((E - (j + 1)) * T) (s (j + 1)) - K (j * T) (s j) (b j) ⬝ᵥ (m (j * T)).2.1)
        + √(Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range (E * T), (paid f r K v T w0 P0 x0 t - link f K T t (m t).1 (m t).2.1 ⬝ᵥ θ) ^ 2) * (√((E * T : ℕ) * v) + √(κ * room v (4 * L) (E * T) P0)) := by
  intro m s
  let d : ℕ → k → ℝ := fun t => link f K T t (m t).1 (m t).2.1
  let p : ℕ → ℝ := paid f r K v T w0 P0 x0
  have hm : ∀ t, (m t).2 = (told v P0 w0 d p t, cov v P0 d t) := fun t => by
    induction t with
    | zero => rfl
    | succ t ih =>
      have h1 := congrArg Prod.fst ih
      have h2 := congrArg Prod.snd ih
      dsimp only at h1 h2
      rw [told, cov, ← h1, ← h2]; rfl
  let c : ℕ → k → ℝ := fun t => K t (m t).1 (top (m t).2.1 (K t (m t).1))
  let c' : ℕ → k → ℝ := fun t => if (t + 1) % T = 0 then 0 else K (t + 1) (m (t + 1)).1 (top (m t).2.1 (K (t + 1) (m (t + 1)).1))
  have hd : ∀ t, d t = c t - c' t := fun _ => rfl
  obtain ⟨a0⟩ := ‹Nonempty A›
  have κ0 : 0 ≤ κ := (form_nonneg hP _).trans (hκ 0 x0 a0)
  have c'L : ∀ t, c' t ⬝ᵥ c' t ≤ L := fun t => by
    simp only [c']; split_ifs
    · simpa using hL
    · exact long _ _ _
  have dL : ∀ t, d t ⬝ᵥ d t ≤ 4 * L := fun t => by
    have h1 : 0 ≤ (c t + c' t) ⬝ᵥ (c t + c' t) := by simpa using dotProduct_star_self_nonneg (c t + c' t)
    have h2 := long t (m t).1 (top (m t).2.1 (K t (m t).1))
    have h3 := c'L t
    have h2 : c t ⬝ᵥ c t ≤ L := h2
    rw [hd]; simp only [dotProduct_add, add_dotProduct, dotProduct_sub, sub_dotProduct] at h1 ⊢
    linarith
  have g := gathered (w0 := w0) (d := d) (r := p) hv hP θ κ0 c (E * T) (fun t => hκ _ _ _) (bits_le hv hP (by linarith) dL _)
  have st := stretches hT (fun t => c t ⬝ᵥ (m t).2.1) (fun t => c' t ⬝ᵥ (m (t + 1)).2.1)
    (fun t ht => by simp only [c', c]; rw [ite_eq_right ht]; exact top_le _ _ _) (fun t ht => by simp only [c']; rw [ite_eq_left ht, zero_dotProduct]) E
  have led : ∑ t ∈ range (E * T), p t = ∑ t ∈ range (E * T), (c t ⬝ᵥ (m t).2.1 - c' t ⬝ᵥ (m (t + 1)).2.1) + ∑ t ∈ range (E * T), err v P0 w0 d p t * ((v + c t ⬝ᵥ cov v P0 d t *ᵥ d t) / Belief.spread v (cov v P0 d t) (d t)) := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    rw [show (m t).2.1 = told v P0 w0 d p t by rw [hm], show (m (t + 1)).2.1 = told v P0 w0 d p (t + 1) by rw [hm]]
    exact entry hv hP t (hd t)
  have tele : ∑ j ∈ range E, (Loops.best f r ((E - j) * T) (s j) - Loops.best f r ((E - (j + 1)) * T) (s (j + 1))) = Loops.best f r (E * T) x0 := by
    rw [sum_range_sub' (fun j => Loops.best f r ((E - j) * T) (s j))]; simp [Loops.best, s, m, live]
  have low : ∑ j ∈ range E, K (j * T) (s j) (b j) ⬝ᵥ (m (j * T)).2.1 ≤ ∑ j ∈ range E, c (j * T) ⬝ᵥ (m (j * T)).2.1 := sum_le_sum fun j _ => top_le _ _ _
  rw [sum_sub_distrib, tele]
  change _ - ∑ t ∈ range (E * T), p t ≤ _
  rw [led]
  have g' := g
  linarith

/-- **With `v` in keeping with the length**, `v n = κ G`, and weights that leave at most `e` over at each link, the errors met cost at most `2 √(κ G B) + 2 n e`. -/
theorem plain_even {κ G B R e : ℝ} {n : ℕ} (hv : 0 < v) (hB : 0 ≤ B) (he : 0 ≤ e) (hR : R ≤ n * e ^ 2) (hn : n * v = κ * G) :
    √(B + v⁻¹ * R) * (√(n * v) + √(κ * G)) ≤ 2 * √(κ * G * B) + 2 * (n * e) := by
  have h0 : 0 ≤ (n:ℝ) * v := by positivity
  rw [← hn, ← two_mul, mul_left_comm, ← mul_add, ← Real.sqrt_mul' _ h0]
  refine mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩) (by norm_num)
  have h1 := Real.sq_sqrt (show 0 ≤ (n:ℝ) * v * B by positivity)
  have h2 : (B + v⁻¹ * R) * (n * v) = n * v * B + n * R := by field_simp
  have h3 : (n:ℝ) * R ≤ (n * e) ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left hR (Nat.cast_nonneg (α := ℝ) n)]
  have h4 : 0 ≤ √((n:ℝ) * v * B) * (n * e) := by positivity
  rw [h2]; nlinarith
end Learner
end FarPlain
end Bamdp

#print axioms Bamdp.FarPlain.entry
#print axioms Bamdp.FarPlain.gathered
#print axioms Bamdp.FarPlain.plain_fair
#print axioms Bamdp.FarPlain.plain_life
#print axioms Bamdp.FarPlain.plain_even
