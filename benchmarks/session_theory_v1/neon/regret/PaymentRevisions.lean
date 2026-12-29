import MemoryBill

/-!
# Delayed act contrasts from revisions to forecasts of real payments

Use two instants per turn, one for revealing the issued command and
one for the real landing, payment and write. The history can include
any further randomisation. A coordinate Y can be a single future payment
or any fixed linear combination, including the whole life's return.

On command instants F must be centred over the issuing law. On every
other instant its conditional change can have arbitrary drift. The
drifts are defined using the actual law, not an empirical mean. The
proof allows an unfinished tape, in which case the terminal error
remains. No assumption of independent rows or a frozen reader.
-/

namespace PaymentRevisions
noncomputable section
open Finset MemoryBill

variable {Ω X U : Type*} [Fintype Ω] {n : ℕ}
    {p : Ω → ℝ} {x : ℕ → Ω → X} {Y : Ω → ℝ} {F : ℕ → Ω → ℝ}

/-- Later histories determine earlier ones. -/
def records (x : ℕ → Ω → X) (n : ℕ) : Prop :=
  ∀ t ≤ n, ∀ s ≤ t, ∀ i l, x t i = x t l → x s i = x s l

def err (p : Ω → ℝ) (x : ℕ → Ω → X) (Y : Ω → ℝ)
    (F : ℕ → Ω → ℝ) (t : ℕ) (i : Ω) :=
  mean p Y (x t) i - F t i

def drift (p : Ω → ℝ) (x : ℕ → Ω → X) (F : ℕ → Ω → ℝ) (t : ℕ) :=
  mean p (fun i => F (t+1) i - F t i) (x t)

def adjusted (p : Ω → ℝ) (x : ℕ → Ω → X) (Y : Ω → ℝ)
    (F : ℕ → Ω → ℝ) (t : ℕ) (i : Ω) :=
  err p x Y F t i + ∑ s ∈ range t, drift p x F s i

theorem known (hx : records x n) (hf : ∀ t ≤ n, visible (x t) (F t))
    {t : ℕ} (ht : t ≤ n) : visible (x t) (adjusted p x Y F t) := by
  intro i l h
  unfold adjusted err
  rw [hf t ht i l h, visible_mean p Y (x t) i l h]
  congr 1
  exact sum_congr rfl fun s hs =>
    visible_mean _ _ (x s) i l (hx t ht s (mem_range.mp hs).le i l h)

theorem innovation (hp : ∀ i, 0 ≤ p i) (hx : records x n) {t : ℕ} (ht : t < n)
    {v : Ω → ℝ} (hv : visible (x t) v) :
    ∑ i, p i * (adjusted p x Y F (t+1) i - adjusted p x Y F t i) * v i = 0 := by
  have hv' : visible (x (t+1)) v :=
    fun i l h => hv i l (hx (t+1) ht t (Nat.le_succ t) i l h)
  have h₀ := orthogonal hp Y hv
  have h₁ := orthogonal hp Y hv'
  have h₂ := orthogonal hp (fun i => F (t+1) i - F t i) hv
  have a := congrArg₂ (· - ·) (congrArg₂ (· - ·) h₀ h₁) h₂
  rw [sub_zero, sub_zero, ← sum_sub_distrib, ← sum_sub_distrib] at a
  refine Eq.trans ?_ a
  refine sum_congr rfl fun i _ => ?_
  simp only [adjusted, err, drift, sum_range_succ]
  ring

/-- Projection onto a command (or any other) instant. The total drift
plus terminal error has the same contrast as the adjusted forecast error. -/
theorem project (hp : ∀ i, 0 ≤ p i) (hx : records x n)
    {t : ℕ} (ht : t ≤ n) {v : Ω → ℝ} (hv : visible (x t) v) :
    ∑ i, p i * (adjusted p x Y F n i - adjusted p x Y F t i) * v i = 0 := by
  induction n, ht using Nat.le_induction with
  | base => simp
  | succ m hm ih =>
    have a : records x m := fun u hu => hx u (by omega)
    have b : visible (x m) v :=
      fun i l h => hv i l (hx m (by omega) t hm i l h)
    have c := innovation (Y := Y) (F := F) hp hx (Nat.lt_succ_self m) b
    have d := congrArg₂ (· + ·) c (ih a)
    rw [add_zero, ← sum_add_distrib] at d
    refine Eq.trans ?_ d
    exact sum_congr rfl fun i _ => by ring

/-- Exact accounting on a prefix, centred at any initial reading. -/
theorem energy (hp : ∀ i, 0 ≤ p i) (hx : records x n)
    (hf : ∀ t ≤ n, visible (x t) (F t)) {v : Ω → ℝ} (hv : visible (x 0) v) :
    (∑ t ∈ range n, cost p (adjusted p x Y F (t+1)) (adjusted p x Y F t)) +
      cost p (err p x Y F 0) v = cost p (adjusted p x Y F n) v := by
  let z := adjusted p x Y F
  have step (t : ℕ) (ht : t ∈ range n) :
      cost p (z (t+1)) (z t) = cost p (z (t+1)) v - cost p (z t) v := by
    have ht' := (mem_range.mp ht).le
    have h : visible (x t) (fun i => 2 * (z t i - v i)) := by
      intro i l he
      have ha : z t i = z t l := known hx hf ht' i l he
      simp only [ha, hv i l (hx t ht' 0 (Nat.zero_le _) i l he)]
    have a := innovation (Y := Y) (F := F) hp hx (mem_range.mp ht) h
    rw [← add_zero (cost p (z (t+1)) (z t)), ← a]
    unfold cost
    rw [← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by dsimp only [z]; ring
  have total : (∑ t ∈ range n, cost p (z (t+1)) (z t)) = cost p (z n) v - cost p (z 0) v :=
    (sum_congr rfl step).trans (sum_range_sub (fun t => cost p (z t) v) n)
  have start : z 0 = err p x Y F 0 := by funext i; simp [z, adjusted]
  rw [start] at total
  exact (congrArg (· + cost p (err p x Y F 0) v) total).trans (sub_add_cancel _ _)

def errors (p : Ω → ℝ) (x : ℕ → Ω → X) (Y : Ω → ℝ)
    (F : ℕ → Ω → ℝ) (acts : Finset ℕ) :=
  ∑ t ∈ acts, cost p (err p x Y F (t+1)) (err p x Y F t)

/-- Keep only command instants. The last forecast equals the realised
target on a completed tape. No averaging over commands is needed here
for the other instants, including updates with extra randomness. -/
theorem acts_le (hp : ∀ i, 0 ≤ p i) (hx : records x n)
    (hf : ∀ t ≤ n, visible (x t) (F t))
    (hend : mean p Y (x n) = F n)
    {acts : Finset ℕ} (ha : acts ⊆ range n)
    (hc : ∀ t ∈ acts, drift p x F t = 0)
    {v : Ω → ℝ} (hv : visible (x 0) v) :
    errors p x Y F acts + cost p (err p x Y F 0) v ≤
      cost p (fun i => ∑ t ∈ range n, drift p x F t i) v := by
  have e := energy (Y := Y) hp hx hf hv
  have eq : adjusted p x Y F n = fun i => ∑ t ∈ range n, drift p x F t i := by
    funext i
    simp [adjusted, err, hend]
  rw [eq] at e
  rw [← e]
  apply add_le_add_left
  refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg ha
    (fun t _ _ => cost_nonneg hp (adjusted p x Y F (t+1)) (adjusted p x Y F t)))
  apply le_of_eq
  refine sum_congr rfl fun t ht => sum_congr rfl fun i _ => ?_
  simp only [adjusted, sum_range_succ, hc t ht, Pi.zero_apply, add_zero, add_sub_add_right_eq_sub]

variable [Fintype U]

/-- The sum over dates of the mean squared error of the accumulated drifts. -/
def amount (p : Ω → ℝ) (a : U → ℕ → Ω → ℝ) (n : ℕ) :=
  ∑ u, cost p (fun i => ∑ t ∈ range n, a u t i) 0

private theorem triangle (hp : ∀ i, 0 ≤ p i) (a b : U → ℕ → Ω → ℝ) (n : ℕ) :
    √(amount p a n) ≤ √(amount p b n) + √(amount p (a-b) n) := by
  let g (c : U → ℕ → Ω → ℝ) (j : U × Ω) := √(p j.2) * ∑ t ∈ range n, c j.1 t j.2
  have eq (c : U → ℕ → Ω → ℝ) : amount p c n = ∑ i, (g c i)^2 := by
    simp only [amount, cost, Pi.zero_apply, sub_zero, Fintype.sum_prod_type,
      g, mul_pow, Real.sq_sqrt (hp _)]
  have split (i : U × Ω) : (g a i)^2 =
      (g b i)^2 + 2 * (g b i * g (a-b) i) + (g (a-b) i)^2 := by
    simp only [g, Pi.sub_apply, sum_sub_distrib]
    ring
  rw [eq a, eq b, eq (a-b), Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  simp only [split, sum_add_distrib, ← mul_sum]
  rw [add_sq, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
  linarith only [Real.sum_mul_le_sqrt_mul_sqrt univ (g b) (g (a-b))]

/-- Squared operator norm bound for a matrix of response ranges, on
each individual tape. There is no restriction on its number of rows. -/
def controls (L : Ω → U → ℕ → ℝ) (n : ℕ) (K : Ω → ℝ) : Prop :=
  ∀ i (v : ℕ → ℝ), (∑ u, (∑ t ∈ range n, L i u t * v t)^2) ≤
    K i * ∑ t ∈ range n, (v t)^2

private theorem transfer (hp : ∀ i, 0 ≤ p i) {a : U → ℕ → Ω → ℝ}
    {q : Ω → ℕ → ℝ} {L : Ω → U → ℕ → ℝ} {K : Ω → ℝ} (hk : controls L n K)
    (bound : ∀ i u t, t < n → |a u t i| ≤ L i u t * q i t) :
    amount p a n ≤ ∑ i, p i * (K i * ∑ t ∈ range n, (q i t)^2) := by
  simp only [amount, cost, Pi.zero_apply, sub_zero]
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  rw [← mul_sum]
  refine mul_le_mul_of_nonneg_left (le_trans ?_ (hk i (q i))) (hp i)
  refine sum_le_sum fun u _ => ?_
  have h := le_trans (abs_sum_le_sum_abs _ (range n))
    (sum_le_sum (fun t ht => bound i u t (mem_range.mp ht)))
  exact sq_le_sq.mpr (h.trans (le_abs_self _))

/-- One payment per coordinate. h is the forecast drift under the
reader's own law. With conditional ranges L, Pinsker gives the premise
with q² equal to half the corresponding row KL. This use of Pinsker and
the mixture bound on total KL are separate probabilistic inputs. -/
theorem all_dates (hp : ∀ i, 0 ≤ p i) (hx : records x n)
    {outcome : U → Ω → ℝ} {f h : U → ℕ → Ω → ℝ}
    (hf : ∀ u t, t ≤ n → visible (x t) (f u t))
    (hend : ∀ u, mean p (outcome u) (x n) = f u n)
    {acts : Finset ℕ} (ha : acts ⊆ range n)
    (hc : ∀ u t, t ∈ acts → drift p x (f u) t = 0)
    {q : Ω → ℕ → ℝ} {L : Ω → U → ℕ → ℝ} {K : Ω → ℝ} (hk : controls L n K)
    (bound : ∀ i u t, t < n → |drift p x (f u) t i - h u t i| ≤ L i u t * q i t) :
    √(∑ u, errors p x (outcome u) (f u) acts) ≤
    √(amount p h n) + √(∑ i, p i * (K i * ∑ t ∈ range n, (q i t)^2)) := by
  let b := fun u => drift p x (f u)
  have e : (∑ u, errors p x (outcome u) (f u) acts) ≤ amount p b n := by
    refine sum_le_sum fun u _ => ?_
    have z : visible (x 0) (0 : Ω → ℝ) := fun _ _ _ => rfl
    exact le_trans (le_add_of_nonneg_right (cost_nonneg hp _ _))
      (acts_le hp hx (hf u) (hend u) ha (hc u) z)
  exact le_trans (Real.sqrt_le_sqrt e) <| le_trans (triangle hp b h n)
    (add_le_add_right (Real.sqrt_le_sqrt (transfer (a := b-h) hp hk bound)) _)

omit [Fintype Ω] in
/-- A directly checkable sufficient bound on the spectral factor.
Small overlaps on both sides matter. The size of the delay does not
enter separately. -/
theorem row_column {L : Ω → U → ℕ → ℝ} {a b : Ω → ℝ}
    (nn : ∀ i u t, t < n → 0 ≤ L i u t)
    (ha : ∀ i, 0 ≤ a i)
    (rows : ∀ i u, ∑ t ∈ range n, L i u t ≤ a i)
    (cols : ∀ i t, t < n → ∑ u, L i u t ≤ b i) :
    controls L n (fun i => a i * b i) := by
  intro i v
  have one (u : U) : (∑ t ∈ range n, L i u t * v t)^2 ≤
      a i * ∑ t ∈ range n, L i u t * (v t)^2 := by
    have e := sum_mul_sq_le_sq_mul_sq (range n)
      (fun t => √(L i u t)) (fun t => √(L i u t) * v t)
    have f (t : ℕ) (ht : t ∈ range n) : √(L i u t) ^ 2 = L i u t :=
      Real.sq_sqrt (nn i u t (mem_range.mp ht))
    simp only [← mul_assoc, ← sq, mul_pow] at e
    have e₁ : (∑ t ∈ range n, √(L i u t) ^ 2 * v t) =
        ∑ t ∈ range n, L i u t * v t :=
      sum_congr rfl fun t ht => by rw [f t ht]
    have e₂ : (∑ t ∈ range n, √(L i u t) ^ 2 * (v t)^2) =
        ∑ t ∈ range n, L i u t * (v t)^2 :=
      sum_congr rfl fun t ht => by rw [f t ht]
    rw [e₁, sum_congr rfl f, e₂] at e
    exact e.trans <| mul_le_mul_of_nonneg_right (rows i u)
      (sum_nonneg fun t ht => mul_nonneg (nn i u t (mem_range.mp ht)) (sq_nonneg _))
  refine (sum_le_sum (fun u _ => one u)).trans ?_
  rw [← mul_sum, mul_assoc, sum_comm]
  apply mul_le_mul_of_nonneg_left _ (ha i)
  rw [mul_sum]
  refine sum_le_sum fun t ht => ?_
  rw [← sum_mul]
  exact mul_le_mul_of_nonneg_right (cols i t (mem_range.mp ht)) (sq_nonneg _)

end
end PaymentRevisions

#print axioms PaymentRevisions.project
#print axioms PaymentRevisions.energy
#print axioms PaymentRevisions.acts_le
#print axioms PaymentRevisions.all_dates
#print axioms PaymentRevisions.row_column
