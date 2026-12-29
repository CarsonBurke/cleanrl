import DelayedPool

/-!
# Above the delayed pool's coefficient, excess can grow linearly

Two equally weighted readers take turns forecasting 1 and 1-ε in blocks
of length m. All payments are zero. Every completed period after the
first costs the arithmetic pool a strictly positive excess over *each*
reader. The tape is deterministic. The rest of the proof uses only
elementary exponential inequalities, without an asymptotic expansion.
-/

namespace DelayedCycle
noncomputable section
open DelayedPool Finset Real

def wave (m t : ℕ) : ℝ := if t % (m+m) < m then 1 else -1

def centre (ε : ℝ) := 1-ε/2

def reader (m : ℕ) (ε : ℝ) (b : Bool) (t : ℕ) :=
  centre ε + (if b then 1 else -1) * (ε/2) * wave m t

def diff (m : ℕ) (ε : ℝ) (n : ℕ) :=
  loss (reader m ε true) 0 n - loss (reader m ε false) 0 n

def steer (u : ℝ) := (exp (2*u) - 1) / (exp (2*u) + 1)

def mix (j m : ℕ) (η ε : ℝ) :=
  pooled j η (fun _ => 1/2) (reader m ε) 0

variable {m j t : ℕ} {η ε : ℝ}

theorem bounded (m : ℕ) (h : ε ∈ Set.Icc (0:ℝ) 1) (b : Bool) (t : ℕ) :
    reader m ε b t ∈ Set.Icc (0:ℝ) 1 := by
  cases b <;> simp only [reader, centre, wave, Bool.false_eq_true, ite_false, ite_true] <;>
    split <;> constructor <;> linarith [h.1,h.2]

private theorem up (ht : t < m) (k : ℕ) : wave m (k*(m+m)+t) = 1 := by
  simp only [wave, Nat.mul_add_mod', Nat.mod_eq_of_lt (by omega : t < m+m), ite_eq_left ht]

private theorem down (ht : t < m) (k : ℕ) : wave m (k*(m+m)+m+t) = -1 := by
  rw [Nat.add_assoc]
  simp only [wave, Nat.mul_add_mod', Nat.mod_eq_of_lt (by omega : m+t < m+m),
    ite_eq_right (by omega : ¬m+t<m)]

private theorem increment (m t : ℕ) (ε : ℝ) :
    diff m ε (t+1) = diff m ε t + 2*centre ε*ε*wave m t := by
  simp only [diff, loss, sum_range_succ, Pi.zero_apply, sub_zero, reader, Bool.false_eq_true,
    ite_true, ite_false]
  ring

private theorem rise (ht : t ≤ m) (k : ℕ) (ε : ℝ) :
    diff m ε (k*(m+m)+t) = diff m ε (k*(m+m)) + 2*centre ε*ε*t := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [← Nat.add_assoc, increment, ih (by omega), up (by omega : t < m)]
    push_cast
    ring

private theorem fall (ht : t ≤ m) (k : ℕ) (ε : ℝ) :
    diff m ε (k*(m+m)+m+t) = diff m ε (k*(m+m)+m) - 2*centre ε*ε*t := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [← Nat.add_assoc, increment, ih (by omega), down (by omega : t < m)]
    push_cast
    ring

theorem tied (k m : ℕ) (ε : ℝ) : diff m ε (k*(m+m)) = 0 := by
  induction k with
  | zero => simp [diff, loss]
  | succ k ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc, fall le_rfl, rise le_rfl, ih]
    ring

private theorem lag_up (ht : t < m) (hj : j ≤ m) (k : ℕ) (ε : ℝ) :
    diff m ε ((k+1)*(m+m)+t-j) = 2*centre ε*ε*|(t:ℝ)-j| := by
  rcases le_total j t with h | h
  · rw [show (k+1)*(m+m)+t-j = (k+1)*(m+m)+(t-j) by omega,
      rise (by omega : t-j ≤ m), tied, Nat.cast_sub h, abs_of_nonneg
        (sub_nonneg.mpr (by exact_mod_cast h : (j:ℝ) ≤ t)), zero_add]
  · rw [show (k+1)*(m+m)+t-j = k*(m+m)+m+(m+t-j) by rw [Nat.succ_mul]; omega,
      fall (by omega : m+t-j ≤ m), rise le_rfl, tied,
      Nat.cast_sub (by omega : j ≤ m+t), Nat.cast_add,
      abs_of_nonpos (sub_nonpos.mpr (by exact_mod_cast h : (t:ℝ) ≤ j))]
    ring

private theorem lag_down (ht : t < m) (hj : j ≤ m) (k : ℕ) (ε : ℝ) :
    diff m ε ((k+1)*(m+m)+m+t-j) = 2*centre ε*ε*(m-|(t:ℝ)-j|) := by
  rcases le_total j t with h | h
  · rw [show (k+1)*(m+m)+m+t-j = (k+1)*(m+m)+m+(t-j) by omega,
      fall (by omega : t-j ≤ m), rise le_rfl, tied, Nat.cast_sub h,
      abs_of_nonneg (sub_nonneg.mpr (by exact_mod_cast h : (j:ℝ) ≤ t))]
    ring
  · rw [show (k+1)*(m+m)+m+t-j = (k+1)*(m+m)+(m+t-j) by omega,
      rise (by omega : m+t-j ≤ m), tied, Nat.cast_sub (by omega : j ≤ m+t), Nat.cast_add,
      abs_of_nonpos (sub_nonpos.mpr (by exact_mod_cast h : (t:ℝ) ≤ j))]
    ring

private theorem odds (a b c k : ℝ) :
    (1/2 * exp a * (c+k) + 1/2 * exp b * (c-k)) /
        (1/2 * exp a + 1/2 * exp b) = c-k*steer ((b-a)/2) := by
  rw [steer, mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0), exp_sub]
  have ha : 0 < exp a := exp_pos _
  have hb : 0 < exp b := exp_pos _
  field_simp
  ring

private theorem issued (m j t : ℕ) (η ε : ℝ) :
    mix j m η ε t =
      centre ε - ε/2 * wave m t * steer (η * diff m ε (t-j)/2) := by
  let a := -η * loss (reader m ε true) 0 (t-j)
  let b := -η * loss (reader m ε false) 0 (t-j)
  have e : η * diff m ε (t-j) = b-a := by unfold diff a b; ring
  rw [e]
  simp only [mix, pooled, Fintype.sum_bool, weight]
  rw [show reader m ε true t = centre ε + ε/2 * wave m t by simp [reader],
      show reader m ε false t = centre ε - ε/2 * wave m t by simp [reader]; ring]
  exact odds a b _ _

private theorem accuracy {u : ℝ} (hu : 0 ≤ u) :
    u-u^2 ≤ steer u ∧ steer u ≤ u+2*u^2 := by
  have he : 1+2*u ≤ exp (2*u) := by linarith [add_one_le_exp (2*u)]
  have hn := add_one_le_exp (-(2*u))
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)] at hn
  unfold steer
  have hp : 0 < exp (2*u)+1 := by positivity
  constructor
  · rw [le_div_iff₀ hp]
    have hh : 0 ≤ 1-u+u^2 := by nlinarith [sq_nonneg (u-1/2)]
    linarith only [mul_le_mul_of_nonneg_left he hh, pow_nonneg hu 3]
  · rw [div_le_iff₀ hp]
    linarith only [mul_le_mul_of_nonneg_right hn (show 0 ≤ 1+u by positivity),
      sq_nonneg u]

/-- The weighted excess of one pair of opposite reader predictions. -/
private theorem pair (he : ε ∈ Set.Icc (0:ℝ) 1) (ha : 0 < η)
    {x y M : ℝ} (hx : x ∈ Set.Icc (0:ℝ) M) (hy : y ∈ Set.Icc (0:ℝ) M) :
    ε^2*(η*(y-x) - 1/2 - ε*(η*M+3*η^2*M^2)) ≤
    (centre ε - ε/2 * steer (η*centre ε*ε*x))^2 +
    (centre ε + ε/2 * steer (η*centre ε*ε*y))^2 -
    ((centre ε + ε/2)^2 + (centre ε - ε/2)^2) := by
  let b := centre ε
  have hn : 0 ≤ ε := he.1
  have hb : 0 ≤ b := by unfold b centre; linarith [he.2]
  have hb' : b ≤ 1 := by unfold b centre; linarith
  have hb₂ : 1-ε ≤ b^2 := by unfold b centre; nlinarith
  have hb₃ : b^3 ≤ 1 := by simpa using pow_le_pow_left₀ hb hb' 3
  have bx : b^2*x ≤ x := mul_le_of_le_one_left hx.1 (by nlinarith)
  have by' : (1-ε)*y ≤ b^2*y := mul_le_mul_of_nonneg_right hb₂ hy.1
  have xl : b^3*x^2 ≤ M^2 := (mul_le_of_le_one_left (sq_nonneg x) hb₃).trans
      (pow_le_pow_left₀ hx.1 hx.2 2)
  have yl : b^3*y^2 ≤ M^2 := (mul_le_of_le_one_left (sq_nonneg y) hb₃).trans
      (pow_le_pow_left₀ hy.1 hy.2 2)
  have h₁ := (accuracy (mul_nonneg (mul_nonneg (mul_nonneg ha.le hb) hn) hx.1)).2
  have h₂ := (accuracy (mul_nonneg (mul_nonneg (mul_nonneg ha.le hb) hn) hy.1)).1
  have hu : 0 ≤ η*ε^2 := by positivity
  have hv : 0 ≤ η^2*ε^3 := by positivity
  have hw : 0 ≤ b*ε := by positivity
  have hq := mul_le_mul_of_nonneg_left hy.2 (show 0 ≤ η*ε^3 by positivity)
  change _ ≤ (b - ε/2 * steer (η*b*ε*x))^2 + (b + ε/2 * steer (η*b*ε*y))^2 -
    ((b + ε/2)^2 + (b - ε/2)^2)
  linarith only [mul_le_mul_of_nonneg_left h₁ hw, mul_le_mul_of_nonneg_left h₂ hw,
    mul_le_mul_of_nonneg_left bx hu, mul_le_mul_of_nonneg_left by' hu, hq,
    mul_le_mul_of_nonneg_left xl hv, mul_le_mul_of_nonneg_left yl hv,
    sq_nonneg (ε * steer (η*b*ε*x)), sq_nonneg (ε * steer (η*b*ε*y))]

private theorem distance_sum (hj : j ≤ m) :
    ∑ t ∈ range m, |(t:ℝ)-j| =
      (m:ℝ)*(m-1)/2 - m*j + j*(j+1) := by
  induction m, hj using Nat.le_induction with
  | base =>
    have h : 2 * (∑ t ∈ range j, (t:ℝ)) = (j:ℝ)*(j-1) := by
      induction j with
      | zero => simp
      | succ j ih => rw [sum_range_succ]; push_cast; linarith
    have eq : ∑ t ∈ range j, |(t:ℝ)-j| = ∑ t ∈ range j, ((j:ℝ)-t) := by
      refine sum_congr rfl fun i hi => ?_
      rw [abs_of_nonpos (sub_nonpos.mpr (by exact_mod_cast (mem_range.mp hi).le))]
      ring
    rw [eq, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul]
    linarith
  | succ m hm ih =>
    rw [sum_range_succ, ih, abs_of_nonneg (sub_nonneg.mpr (by exact_mod_cast hm))]
    push_cast
    ring

/-- A complete period beginning after the initial delay. -/
def periodGap (j m : ℕ) (η ε : ℝ) :=
  ε^2 * ((η*(2*j+1)-1/2)*m - 2*η*j*(j+1) - ε*m*(η*m+3*η^2*m^2))

def regret (j m : ℕ) (η ε : ℝ) (b : Bool) (n : ℕ) :=
  loss (mix j m η ε) 0 n - loss (reader m ε b) 0 n

private theorem pair_at (ht : t < m) (hj : j ≤ m)
    (he : ε ∈ Set.Icc (0:ℝ) 1) (ha : 0 < η) (k : ℕ) (b : Bool) :
    let p := (k+1)*(m+m)
    ε^2*(η*(m-2*|(t:ℝ)-j|) - 1/2 - ε*(η*m+3*η^2*m^2)) ≤
      (mix j m η ε (p+t))^2 - (reader m ε b (p+t))^2 +
      ((mix j m η ε (p+m+t))^2 - (reader m ε b (p+m+t))^2) := by
  dsimp only
  rw [issued, issued, lag_up ht hj, lag_down ht hj]
  unfold reader
  rw [up ht, down ht]
  let x := |(t:ℝ)-j|
  have hx : x ∈ Set.Icc (0:ℝ) m := by
    have h₁ : (t:ℝ) < m := by exact_mod_cast ht
    have h₂ : (j:ℝ) ≤ m := by exact_mod_cast hj
    exact ⟨abs_nonneg _, abs_le.mpr ⟨by linarith [Nat.cast_nonneg (α:=ℝ) t],
      by linarith [Nat.cast_nonneg (α:=ℝ) j]⟩⟩
  have hy : (m:ℝ)-x ∈ Set.Icc (0:ℝ) m :=
    ⟨sub_nonneg.mpr hx.2, sub_le_self _ hx.1⟩
  have h := pair he ha hx hy
  rw [show η*(2*centre ε*ε*x)/2 = η*centre ε*ε*x by ring,
      show η*(2*centre ε*ε*(m-x))/2 = η*centre ε*ε*(m-x) by ring]
  unfold x at *
  cases b <;> simp only [Bool.false_eq_true, ite_true, ite_false] <;> linarith only [h]

theorem per_period (hj : j ≤ m) (he : ε ∈ Set.Icc (0:ℝ) 1) (ha : 0 < η)
    (k : ℕ) (b : Bool) :
    let p := (k+1)*(m+m)
    periodGap j m η ε ≤ regret j m η ε b (p + (m+m)) - regret j m η ε b p := by
  let c := fun t => (mix j m η ε t)^2 - (reader m ε b t)^2
  have hsum (n : ℕ) : regret j m η ε b n = ∑ t ∈ range n, c t := by
    simp only [regret, loss, Pi.zero_apply, sub_zero, c, sum_sub_distrib]
  dsimp only
  rw [hsum, hsum, sum_range_add, add_sub_cancel_left, sum_range_add, ← sum_add_distrib]
  have lower := sum_le_sum (s := range m) fun i hi => pair_at (mem_range.mp hi) hj he ha k b
  simp only [← Nat.add_assoc]
  apply le_trans _ lower
  simp only [← mul_sum, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, distance_sum hj]
  unfold periodGap
  exact le_of_eq (by ring)

private theorem gap_exists (fast : 1 < (4*(j:ℝ)+2)*η) :
    ∃ (m : ℕ) (ε : ℝ), 0 < m ∧ j ≤ m ∧ ε ∈ Set.Icc (0:ℝ) 1 ∧ 0 < periodGap j m η ε := by
  let a := η*(2*(j:ℝ)+1)-1/2
  let b := 2*η*j*(j+1)
  have ha : 0 < a := by unfold a; linarith
  have hη : 0 < η :=
    pos_of_mul_pos_right (lt_trans zero_lt_one fast) (by positivity)
  obtain ⟨m,hm⟩ := exists_nat_gt (max (j:ℝ) (b/a))
  have hj : j < m := by exact_mod_cast (max_lt_iff.mp hm).1
  have h₁ := (div_lt_iff₀ ha).mp (max_lt_iff.mp hm).2
  let gap := a*m-b
  let c := (m:ℝ)*(η*m+3*η^2*m^2)
  let ε := gap/(1+gap+c)
  have hg : 0 < gap := by unfold gap; linarith
  have hc : 0 ≤ c := by unfold c; positivity
  have hd : 0 < 1+gap+c := by positivity
  have he : 0 < ε := div_pos hg hd
  refine ⟨m,ε,by omega,hj.le,⟨he.le, (div_le_iff₀ hd).mpr (by linarith)⟩,?_⟩
  have small : ε*c < gap := by
    rw [show ε*c = gap*c/(1+gap+c) by unfold ε; ring, div_lt_iff₀ hd]
    nlinarith only [hg,sq_nonneg gap]
  unfold periodGap
  apply mul_pos (by positivity)
  change 0 < gap - ε*m*(η*m+3*η^2*m^2)
  unfold c at small
  linarith only [small]

/-- At any faster coefficient one fixed pair has positive excess per
period forever. Both readers are bounded and tied at every period end. -/
theorem sharp (fast : 1 < (4*(j:ℝ)+2)*η) :
    ∃ (m : ℕ) (ε c : ℝ), 0 < m ∧ 0 < c ∧
      (∀ b t, reader m ε b t ∈ Set.Icc (0:ℝ) 1) ∧
      ∀ (b : Bool) (k : ℕ),
        regret j m η ε b (m+m) + (k:ℝ)*c ≤ regret j m η ε b ((k+1)*(m+m)) := by
  obtain ⟨m,ε,hm,hj,he,hg⟩ := gap_exists fast
  have hη : 0 < η :=
    pos_of_mul_pos_right (lt_trans zero_lt_one fast) (by positivity)
  refine ⟨m, ε, periodGap j m η ε, hm, hg, bounded m he, ?_⟩
  intro b k
  induction k with
  | zero => simp
  | succ k ih =>
    have hs := per_period hj he hη k b
    dsimp only at hs
    rw [Nat.succ_mul (k+1)]
    push_cast
    linarith only [hs, ih]

/-- Even if the allowed excess is set independently of the coefficient,
no fixed bill can hold on all tapes above the endpoint. -/
theorem no_bill (fast : 1 < (4*(j:ℝ)+2)*η) (B : ℝ) :
    ∃ (f : Bool → ℕ → ℝ) (n : ℕ), (∀ b t, f b t ∈ Set.Icc (0:ℝ) 1) ∧
      ∀ b, loss (f b) 0 n + B < loss (pooled j η (fun _ => 1/2) f 0) 0 n := by
  obtain ⟨m,ε,c,_,hc,hf,h⟩ := sharp fast
  obtain ⟨k,hk⟩ := exists_nat_gt ((B-regret j m η ε true (m+m))/c)
  have high := (div_lt_iff₀ hc).mp hk
  have a := h true k
  have eq := tied (k+1) m ε
  unfold diff at eq
  refine ⟨reader m ε, (k+1)*(m+m), hf, ?_⟩
  unfold regret mix at high a
  intro b
  cases b <;> linarith only [high, a, eq]

/-- A necessary and sufficient condition already for two equally
weighted readers. The upper half holds for arbitrary finite priors. -/
theorem threshold (he : 0 < η) :
    ((4*(j:ℝ)+2)*η ≤ 1) ↔
      ∀ f : Bool → ℕ → ℝ, (∀ b t, f b t ∈ Set.Icc (0:ℝ) 1) →
        ∀ (n : ℕ) (b : Bool),
          loss (pooled j η (fun _ => 1/2) f 0) 0 n ≤ loss (f b) 0 n + log 2/η := by
  constructor
  · intro rate f hf n b
    have h := guarantee rate he (prior := fun _ : Bool => 1/2)
      (by intro i; norm_num) (by norm_num [Fintype.sum_bool]) hf
      (y := 0) (by intro t; simp) n b (by norm_num)
    norm_num at h
    exact h
  · intro ok
    by_contra! fast
    obtain ⟨f,n,hf,h⟩ := no_bill fast (log 2/η)
    exact (not_lt_of_ge (ok f hf n true)) (h true)

end
end DelayedCycle

#print axioms DelayedCycle.tied
#print axioms DelayedCycle.per_period
#print axioms DelayedCycle.sharp
#print axioms DelayedCycle.no_bill
#print axioms DelayedCycle.threshold
