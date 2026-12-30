import IndexHistory

/-!
# The cost of an unknown index even with full messages

Item 311. The adaptive trees, uniform prior, fair null, and pay convention
are those of `IndexHistory`. The bounds here do not depend on the capacity R.
In particular a writer can retain the entire fresh sign vector at every step.
Expectations are under the finite transcript laws, including all past writes.

A single label multiplies the null second moment of the likelihood ratio
by at most 1 + ρ². A quadratic test bounds naming success and therefore
the expected pay of any reader of a fresh message. A telescoping potential
then gives a logarithmic cumulative floor for every horizon.
-/

namespace IndexLogFloor
open Finset Real IndexNews IndexHistory
noncomputable section

variable {I W : Type*} {R n : ℕ}

private theorem split_sum [Fintype W] (f : Tape W (n+1) → ℝ) :
    (∑ x, f x) = ∑ w, ∑ y, ∑ xs : Tape W n, f (Fin.cons (w,y) xs) := by
  rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => W × Bool)) f,
    Fintype.sum_prod_type, Fintype.sum_prod_type]
  rfl

private theorem scalar {p q f : ℝ} (hs : Support p q) (hf : f ∈ Set.Icc (0 : ℝ) 1)
    (a : ℝ) : 2*a*(q*f) ≤ q^2/p + a^2*(p*f) := by
  rcases hs with ⟨rfl,rfl⟩ | ⟨hp,_⟩
  · simp
  apply le_of_mul_le_mul_left _ hp
  rw [mul_add, mul_div_cancel₀ _ hp.ne']
  linarith only [mul_nonneg hf.1 (sq_nonneg (q-p*a)),
    mul_nonneg (sub_nonneg.mpr hf.2) (sq_nonneg q)]

variable [Fintype I] [DecidableEq I]

/-- Exact cost at a message, including the case of zero probability. -/
theorem joint_moment (C : Channel I W) (ρ : ℝ) (i : I) (w : W) :
    (∑ y, C.joint ρ i w y ^ 2 / C.joint 0 i w y) =
      C.prob w * (1 + (ρ * C.mean w i)^2) := by
  rcases (C.prob_nonneg w).eq_or_lt with h | h
  · simp [C.joint_eq, ← h]
  rw [Fintype.sum_bool]
  simp only [C.joint_eq, label, CellBits.sign, ite_true, Bool.false_eq_true,
    ite_false, zero_mul, mul_zero, add_zero, one_mul, neg_one_mul]
  field_simp
  ring

variable [Fintype W] [DecidableEq W]

theorem row_moment (C : Channel I W) (ρ : ℝ) (i : I) :
    (∑ w, ∑ y, Tree.row C ρ i w y ^ 2 / Tree.row C 0 i w y) ≤ 1 + ρ^2 := by
  have hb (w : W) : (∑ y, Tree.row C ρ i w y ^ 2 / Tree.row C 0 i w y) ≤
      if w ∈ C.messages then C.prob w * (1 + ρ^2) else 0 := by
    by_cases hw : w ∈ C.messages
    · simp only [Tree.row, ite_eq_left hw, joint_moment, mul_pow]
      have hs : C.mean w i ^ 2 ≤ 1 := by
        nlinarith [C.mean_bound w i, abs_nonneg (C.mean w i), sq_abs (C.mean w i)]
      exact mul_le_mul_of_nonneg_left (by
        linarith [mul_le_mul_of_nonneg_left hs (sq_nonneg ρ)]) (C.prob_nonneg w)
    simp [Tree.row, hw]
  refine (sum_le_sum (s := univ) fun w _ => hb w).trans_eq ?_
  rw [← sum_filter, filter_mem_eq_inter, univ_inter, ← sum_mul, C.prob_total, one_mul]

/-- Null expectation of the squared likelihood ratio for a fixed index. -/
def moment (T : Tree I W R n) (ρ : ℝ) (i : I) :=
  ∑ x, T.law ρ i x ^ 2 / T.law 0 i x

theorem chain (C : Channel I W) (cap : C.messages.card ≤ 2^R)
    (next : W → Bool → Tree I W R n) (ρ : ℝ) (i : I) :
    moment (.step C cap next) ρ i = ∑ w, ∑ y,
      (Tree.row C ρ i w y ^ 2 / Tree.row C 0 i w y) * moment (next w y) ρ i := by
  unfold moment
  rw [split_sum]
  refine sum_congr rfl fun w _ => sum_congr rfl fun y _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun xs _ => ?_
  rw [Tree.law_cons, Tree.law_cons, mul_pow, mul_div_mul_comm]

/-- This applies pointwise in the true index, for adaptive writers. -/
theorem second (T : Tree I W R n) (ρ : ℝ) (i : I) :
    moment T ρ i ≤ (1 + ρ^2)^n := by
  induction T with
  | done => simp [moment, Tree.law]
  | @step n C cap next ih =>
    rw [chain]
    calc
      _ ≤ ∑ w, ∑ y, (Tree.row C ρ i w y ^ 2 / Tree.row C 0 i w y) * (1 + ρ^2)^n := by
        refine sum_le_sum fun w _ => sum_le_sum fun y _ => ?_
        have hn : 0 ≤ Tree.row C 0 i w y := by
          rcases Tree.row_support C le_rfl zero_lt_one i w y with ⟨h,_⟩ | ⟨h,_⟩
          · exact h.ge
          exact h.le
        exact mul_le_mul_of_nonneg_left (ih w y) (div_nonneg (sq_nonneg _) hn)
      _ ≤ _ := by
        simp only [← sum_mul]
        rw [pow_succ' (1 + ρ^2) n]
        exact mul_le_mul_of_nonneg_right (row_moment C ρ i) (by positivity)

theorem total_second (T : Tree I W R n) (ρ : ℝ) :
    (∑ i, moment T ρ i) ≤ (Fintype.card I : ℝ) * (1 + ρ^2)^n := by
  simpa using sum_le_sum (s := univ) fun i _ => second T ρ i

variable [Nonempty I]

/-- Any randomized report from the entire past. The quadratic test is
Cauchy-Schwarz with a common scale across hypotheses and transcripts. -/
theorem naming (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (report : Tape W n → I → ℝ) (hn : ∀ x i, 0 ≤ report x i)
    (ht : ∀ x, ∑ i, report x i = 1) :
    T.accuracy ρ report ≤ √((1 + ρ^2)^n / Fintype.card I) := by
  let a := T.correctMass ρ report
  have hf (x : Tape W n) (i : I) : report x i ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨hn x i, (single_le_sum (f := report x) (fun k _ => hn x k) (mem_univ i)).trans_eq
      (ht x)⟩
  have h := sum_le_sum (s := univ) fun i _ =>
    sum_le_sum (s := univ) fun x _ => scalar (T.support hρ h1 i x) (hf x i) a
  simp only [sum_add_distrib, ← mul_sum] at h
  change 2*a*a ≤ (∑ i, moment T ρ i) + a^2 * T.correctMass 0 report at h
  rw [T.null_mass report ht] at h
  have hq : a^2 ≤ (Fintype.card I : ℝ) * (1 + ρ^2)^n := by
    linarith [total_second T ρ]
  apply Real.le_sqrt_of_sq_le
  change (a / (Fintype.card I : ℝ))^2 ≤ _
  field_simp
  linarith

/-- No restriction on the new writer or act beyond their stated inputs. -/
theorem payoff (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (C : Tape W n → Channel I W) (act : Tape W n → W → ℝ) :
    ρ^2 / 2 * (1 - √((1 + ρ^2)^n / Fintype.card I)) ≤ T.excess ρ C act := by
  have h := naming T hρ h1 (T.posterior ρ) (T.posterior_nonneg hρ h1) (T.posterior_total ρ)
  exact (mul_le_mul_of_nonneg_left (sub_le_sub_left h 1) (by positivity : 0 ≤ ρ^2 / 2)).trans
    (T.posterior_floor hρ h1 C act)

theorem accuracy_le_one (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (report : Tape W n → I → ℝ) (hn : ∀ x i, 0 ≤ report x i)
    (ht : ∀ x, ∑ i, report x i = 1) : T.accuracy ρ report ≤ 1 := by
  unfold Tree.accuracy Tree.correctMass
  rw [div_le_one (by positivity)]
  calc
    _ ≤ ∑ i, ∑ x, T.law ρ i x := by
      refine sum_le_sum fun i _ => sum_le_sum fun x _ => ?_
      exact mul_le_of_le_one_right (T.law_nonneg hρ h1 i x)
        ((single_le_sum (f := report x) (fun k _ => hn x k) (mem_univ i)).trans_eq (ht x))
    _ = _ := by simp [Tree.law_total]

/-- Remaining distance to the log threshold, on the square-root scale. -/
private def u (N ρ : ℝ) (n : ℕ) := max 0 ((log N - n * ρ^2) / 2)

private def potential (N ρ : ℝ) (n : ℕ) := u N ρ n + exp (-u N ρ n)

/-- A discrete tangent bound up to and across the clipping point. -/
private theorem potential_step (N ρ : ℝ) (n : ℕ) :
    potential N ρ n - potential N ρ (n+1) ≤ ρ^2/2 * (1 - exp (-u N ρ n)) := by
  have hd : u N ρ n - u N ρ (n+1) ≤ ρ^2 / 2 := by
    unfold u
    push_cast
    rw [sub_le_iff_le_add]
    exact max_le (by linarith [le_max_left (0:ℝ) ((log N - (n+1:ℝ)*ρ^2)/2), sq_nonneg ρ])
      (by linarith [le_max_right (0:ℝ) ((log N - (n+1:ℝ)*ρ^2)/2)])
  have he : 0 ≤ 1 - exp (-u N ρ n) :=
    sub_nonneg.mpr (exp_le_one_iff.mpr (neg_nonpos.mpr (le_max_left _ _)))
  have ht := mul_le_mul_of_nonneg_right (add_one_le_exp (u N ρ n - u N ρ (n+1)))
    (exp_pos (-u N ρ n)).le
  rw [← exp_add, show u N ρ n - u N ρ (n+1) + -u N ρ n = -u N ρ (n+1) by ring] at ht
  unfold potential
  linarith only [ht, mul_le_mul_of_nonneg_right hd he]

private theorem payoff_step (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (C : Tape W n → Channel I W) (act : Tape W n → W → ℝ) :
    potential (Fintype.card I) ρ n - potential (Fintype.card I) ρ (n+1) ≤
      T.excess ρ C act := by
  refine (potential_step _ _ _).trans (le_trans ?_ (T.posterior_floor hρ h1 C act))
  refine mul_le_mul_of_nonneg_left (sub_le_sub_left ?_ 1) (by positivity)
  let N := (Fintype.card I : ℝ)
  have hN : 0 < N := by unfold N; positivity
  change T.accuracy ρ (T.posterior ρ) ≤ exp (-max 0 ((log N - n * ρ^2)/2))
  rcases le_total ((log N - n * ρ^2)/2) 0 with h | h
  · rw [max_eq_left h, neg_zero, exp_zero]
    exact accuracy_le_one T hρ h1 _ (T.posterior_nonneg hρ h1) (T.posterior_total ρ)
  rw [max_eq_right h]
  refine (naming T hρ h1 _ (T.posterior_nonneg hρ h1) (T.posterior_total ρ)).trans ?_
  apply Real.sqrt_le_iff.mpr
  refine ⟨(exp_pos _).le, ?_⟩
  rw [sq (exp _), ← exp_add, show -((log N - n * ρ^2)/2) + -((log N - n * ρ^2)/2) =
    n * ρ^2 - log N by ring, exp_sub, exp_log hN, exp_natCast_mul]
  exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (by positivity)
    (by linarith [add_one_le_exp (ρ^2)]) n) hN.le

private theorem potential_bound {N : ℝ} (hN : 1 ≤ N) (ρ : ℝ) (n : ℕ) :
    min (n * ρ^2) (log N) / 2 + 1 / √N - 1 ≤ potential N ρ 0 - potential N ρ n := by
  have hp := zero_lt_one.trans_le hN
  have hl := log_nonneg hN
  have h0 : u N ρ 0 = log N / 2 := by simp [u, max_eq_right (show 0 ≤ log N / 2 by positivity)]
  have he : exp (-(log N / 2)) = 1 / √N := by
    rw [exp_neg, ← Real.log_sqrt hp.le, exp_log (sqrt_pos.mpr hp), one_div]
  have hu : exp (-u N ρ n) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (le_max_left _ _))
  have hb : log N / 2 - u N ρ n = min (n * ρ^2) (log N) / 2 := by
    unfold u
    rcases le_total (n * ρ^2) (log N) with h | h
    · rw [min_eq_left h, max_eq_right (by linarith)]
      ring
    rw [min_eq_right h, max_eq_left (by linarith)]
    ring
  unfold potential
  rw [h0, he]
  linarith only [hu, hb]

/-- The sum of expected gaps at all ages before n. The trees may be the
successive prefixes of a single program. No compatibility premise is needed
since each age is bounded separately before taking the sum. -/
theorem cumulative {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) (n : ℕ)
    (T : ∀ t, Tree I W R t) (C : ∀ t, Tape W t → Channel I W)
    (act : ∀ t, Tape W t → W → ℝ) :
    min (n * ρ^2) (log (Fintype.card I)) / 2 + 1 / √(Fintype.card I : ℝ) - 1 ≤
      ∑ t ∈ range n, (T t).excess ρ (C t) (act t) := by
  have h := sum_le_sum (s := range n) fun t _ => payoff_step (T t) hρ h1 (C t) (act t)
  rw [sum_range_sub'] at h
  have hN : (1 : ℝ) ≤ Fintype.card I := by
    exact_mod_cast (show 1 ≤ Fintype.card I from Fintype.card_pos)
  exact (potential_bound hN ρ n).trans h

/-- At the integer log threshold, rounding costs at most ρ²/2. -/
theorem at_threshold {ρ : ℝ} (hρ : 0 < ρ) (h1 : ρ < 1)
    (T : ∀ t, Tree I W R t) (C : ∀ t, Tape W t → Channel I W)
    (act : ∀ t, Tape W t → W → ℝ) :
    (log (Fintype.card I) - ρ^2) / 2 + 1 / √(Fintype.card I : ℝ) - 1 ≤
      ∑ t ∈ range ⌊log (Fintype.card I) / ρ^2⌋₊, (T t).excess ρ (C t) (act t) := by
  refine le_trans ?_ (cumulative hρ.le h1 _ T C act)
  have h := (div_lt_iff₀ (by positivity : 0 < ρ^2)).mp
    (Nat.lt_floor_add_one (log (Fintype.card I) / ρ^2))
  gcongr
  exact le_min (by linarith) (sub_le_self _ (sq_nonneg ρ))

end
end IndexLogFloor

#print axioms IndexLogFloor.second
#print axioms IndexLogFloor.total_second
#print axioms IndexLogFloor.naming
#print axioms IndexLogFloor.payoff
#print axioms IndexLogFloor.cumulative
#print axioms IndexLogFloor.at_threshold
