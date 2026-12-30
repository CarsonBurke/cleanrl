import IndexNews
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# Reverse information and naming a hidden index over an adaptive history

Item 311. At each of n steps a fresh vector of independent signs is compressed
by a common channel before seeing the outcome. The channel can be chosen from
the entire past record of messages and outcomes, with no memory limit on that
past. Only its current set of messages is constrained to at most 2^R elements.
The null law is the same experiment with fair independent outcomes.

Both the reverse KL and naming probability below are sums over actual tapes.
The law at an unused message is zero under all the hypotheses.
-/

namespace IndexHistory
open Finset Real IndexNews
noncomputable section

section Pinsker

/-- This scalar inequality gives the sharp quadratic coefficient at 1.
The derivative of the difference has the sign of (x-1)³. -/
private theorem log_lower {x : ℝ} (hx : 0 < x) :
    (x-1) * (5*x+1) / (2*x*(x+2)) ≤ log x := by
  let g (t : ℝ) := log t - (t-1) * (5*t+1) / (2*t*(t+2))
  have hd (t : ℝ) (ht : 0 < t) :
      HasDerivAt g ((t-1)^3 / (t^2 * (t+2)^2)) t := by
    have hi := hasDerivAt_id' t
    have hu := ((hi.sub_const 1).mul ((hi.const_mul 5).add_const 1)).div
      ((hi.const_mul 2).mul (hi.add_const 2)) (by simp only [Pi.mul_apply]; positivity)
    unfold g
    convert (Real.hasDerivAt_log ht.ne').sub hu using 1
    simp only [Pi.mul_apply]
    field_simp
    ring
  have hleft : AntitoneOn g (Set.Ioc 0 1) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioc 0 1)
      (fun t ht => (hd t ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (hd t (interior_subset ht).1).hasDerivWithinAt) ?_
    intro t ht
    have h : t - 1 ≤ 0 := sub_nonpos.mpr (interior_subset ht).2
    exact div_nonpos_of_nonpos_of_nonneg (by
      rw [show 3 = 2 + 1 by rfl, pow_succ]
      exact mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) h) (by positivity)
  have hright : MonotoneOn g (Set.Ici 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 1)
      (fun t ht => (hd t (zero_lt_one.trans_le ht)).continuousAt.continuousWithinAt)
      (fun t ht => (hd t (zero_lt_one.trans_le (interior_subset ht))).hasDerivWithinAt) ?_
    intro t ht
    have h : 0 ≤ t - 1 := sub_nonneg.mpr (interior_subset ht)
    positivity
  have h : g 1 ≤ g x := by
    rcases le_total x 1 with h | h
    · exact hleft ⟨hx,h⟩ ⟨zero_lt_one,le_rfl⟩ h
    exact hright (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr h) h
  simpa [g, sub_nonneg] using h

/-- Common support includes pairs of zero masses. -/
def Support (p q : ℝ) : Prop := (p = 0 ∧ q = 0) ∨ (0 < p ∧ 0 < q)

private theorem scalar {p q : ℝ} (hs : Support p q) (v : ℝ) :
    p - q + v*(q-p) - (p+2*q)*v^2/6 ≤ p * log (p/q) := by
  rcases hs with ⟨rfl, rfl⟩ | ⟨hp, hq⟩
  · simp
  have h := log_lower (div_pos hp hq)
  rw [show (p/q-1) * (5*(p/q)+1) / (2*(p/q)*(p/q+2)) =
      (p-q) * (5*p+q) / (2*p*(p+2*q)) by field_simp] at h
  have hu := (div_le_iff₀ (by positivity : 0 < 2*p*(p+2*q))).mp h
  apply le_of_mul_le_mul_left _ (by positivity : 0 < p + 2*q)
  nlinarith only [hu, sq_nonneg (3*(q-p) - (p+2*q)*v)]

private theorem scalar_test {p q f : ℝ} (hs : Support p q) (hf : f ∈ Set.Icc (0 : ℝ) 1)
    (t : ℝ) : p - q + t*(q*f - p*f) - t/2*(q-p) - (p+2*q)*(t^2/24) ≤
      p * log (p/q) := by
  have hn : 0 ≤ p + 2*q := by
    rcases hs with ⟨rfl, rfl⟩ | ⟨hp,hq⟩ <;> positivity
  have hh := mul_nonneg (mul_nonneg hn (sq_nonneg t)) (mul_nonneg hf.1 (sub_nonneg.mpr hf.2))
  linarith only [scalar hs (t*(f-1/2)), hh]

/-- Dual form of Pinsker for any test taking values in [0,1].
Choosing t = 4 times the difference of expectations gives the usual form. -/
theorem test_bound {X : Type*} [Fintype X] (p q f : X → ℝ)
    (hs : ∀ x, Support (p x) (q x)) (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hf : ∀ x, f x ∈ Set.Icc (0 : ℝ) 1) (t : ℝ) :
    t*((∑ x, q x * f x) - ∑ x, p x * f x) - t^2/8 ≤ ∑ x, p x * log (p x/q x) := by
  have h := sum_le_sum (s := univ) fun x _ => scalar_test (hs x) (hf x) t
  simp only [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, hp, hq] at h
  linarith

theorem pinsker {X : Type*} [Fintype X] (p q f : X → ℝ)
    (hs : ∀ x, Support (p x) (q x)) (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hf : ∀ x, f x ∈ Set.Icc (0 : ℝ) 1) :
    2 * ((∑ x, q x * f x) - ∑ x, p x * f x)^2 ≤ ∑ x, p x * log (p x/q x) := by
  refine le_trans ?_ (test_bound p q f hs hp hq hf
    (4 * ((∑ x, q x * f x) - ∑ x, p x * f x)))
  exact le_of_eq (by ring)

end Pinsker

private theorem product_kl {p q u v : ℝ} (hp : Support p q) (hu : Support u v) :
    p*u * log ((p*u)/(q*v)) = p * log (p/q) * u + p * (u * log (u/v)) := by
  rcases hp with ⟨rfl,rfl⟩ | ⟨hp,hq⟩
  · simp
  rcases hu with ⟨rfl,rfl⟩ | ⟨hu,hv⟩
  · simp
  rw [mul_div_mul_comm, log_mul (div_pos hp hq).ne' (div_pos hu hv).ne']
  ring

variable {I W : Type*} {R n : ℕ}

abbrev Tape (W : Type*) (n : ℕ) := Fin n → W × Bool

/-- A writer at each node followed by one continuation for each possible
reported pair. A common finite ambient alphabet may contain unused messages. -/
inductive Tree (I W : Type*) (R : ℕ) : ℕ → Type _ where
  | done : Tree I W R 0
  | step {n : ℕ} (C : Channel I W) (cap : C.messages.card ≤ 2^R)
      (next : W → Bool → Tree I W R n) : Tree I W R (n+1)

private theorem split_sum [Fintype W] (f : Tape W (n+1) → ℝ) :
    (∑ x, f x) = ∑ w, ∑ y, ∑ xs : Tape W n, f (Fin.cons (w,y) xs) := by
  rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => W × Bool)) f,
    Fintype.sum_prod_type, Fintype.sum_prod_type]
  rfl

namespace Tree
variable [Fintype I] [DecidableEq I] [DecidableEq W]

/-- Extend each channel by zero outside its own message set. -/
def row (C : Channel I W) (ρ : ℝ) (i : I) (w : W) (y : Bool) :=
  if w ∈ C.messages then C.joint ρ i w y else 0

theorem row_null (C : Channel I W) (i j : I) (w : W) (y : Bool) :
    row C 0 i w y = row C 0 j w y := by simp [row, C.joint_eq]

theorem row_support (C : Channel I W) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (i : I) (w : W) (y : Bool) : Support (row C 0 i w y) (row C ρ i w y) := by
  unfold row
  split
  · rcases (C.prob_nonneg w).eq_or_lt with h | h
    · left
      simp only [C.joint_eq, ← h, zero_mul, and_self]
    · exact Or.inr ⟨(C.joint_pos le_rfl zero_lt_one i w y).mpr h, (C.joint_pos hρ h1 i w y).mpr h⟩
  exact Or.inl ⟨rfl,rfl⟩

/-- The probability of a particular complete transcript. -/
def law : {n : ℕ} → Tree I W R n → ℝ → I → Tape W n → ℝ
  | 0, .done, _, _, _ => 1
  | _+1, .step C _ next, ρ, i, x =>
      row C ρ i (x 0).1 (x 0).2 * law (next (x 0).1 (x 0).2) ρ i (Fin.tail x)

theorem law_cons (C : Channel I W) (cap : C.messages.card ≤ 2^R)
    (next : W → Bool → Tree I W R n) (ρ : ℝ) (i : I) (w : W) (y : Bool) (xs : Tape W n) :
    (step C cap next).law ρ i (Fin.cons (w,y) xs) =
      row C ρ i w y * (next w y).law ρ i xs := by simp [law]

theorem null_eq (T : Tree I W R n) (i j : I) (x : Tape W n) :
    T.law 0 i x = T.law 0 j x := by
  induction T with
  | done => rfl
  | step C cap next ih =>
    rw [law, law, row_null C i j, ih _ _ (Fin.tail x)]

theorem support (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (i : I) (x : Tape W n) : Support (T.law 0 i x) (T.law ρ i x) := by
  induction T with
  | done => exact Or.inr ⟨zero_lt_one, zero_lt_one⟩
  | step C cap next ih =>
    rw [law, law]
    rcases row_support C hρ h1 i (x 0).1 (x 0).2 with ⟨h, h'⟩ | ⟨h, h'⟩
    · left
      simp [h, h']
    rcases ih (x 0).1 (x 0).2 (Fin.tail x) with ⟨hx,hx'⟩ | ⟨hx,hx'⟩
    · left
      simp [hx, hx']
    exact Or.inr ⟨mul_pos h hx, mul_pos h' hx'⟩

variable [Fintype W]

theorem row_total (C : Channel I W) (ρ : ℝ) (i : I) :
    (∑ w, ∑ y, row C ρ i w y) = 1 := by
  simp only [row, ← ite_sum_zero]
  rw [← sum_filter, filter_mem_eq_inter, univ_inter, C.joint_total]

theorem law_total (T : Tree I W R n) (ρ : ℝ) (i : I) :
    ∑ x, T.law ρ i x = 1 := by
  induction T with
  | done => simp [law]
  | step C cap next ih =>
    rw [split_sum]
    simp only [law_cons, ← mul_sum, ih, mul_one, row_total]

def reverseKL (T : Tree I W R n) (ρ : ℝ) (i : I) :=
  ∑ x, T.law 0 i x * log (T.law 0 i x / T.law ρ i x)

private theorem row_kl (C : Channel I W) (ρ : ℝ) (i : I) :
    (∑ w, ∑ y, row C 0 i w y * log (row C 0 i w y / row C ρ i w y)) =
      C.reverseKL ρ i := by
  have hw (w : W) : (∑ y, row C 0 i w y * log (row C 0 i w y / row C ρ i w y)) =
      if w ∈ C.messages then
        ∑ y, C.joint 0 i w y * log (C.joint 0 i w y / C.joint ρ i w y) else 0 := by
    by_cases h : w ∈ C.messages <;> simp [row, h]
  simp_rw [hw]
  rw [← sum_filter, filter_mem_eq_inter, univ_inter]
  rfl

/-- Chain rule on the full record. The continuation is averaged under
the null, so the same branch weights work for every candidate index. -/
theorem chain (C : Channel I W) (cap : C.messages.card ≤ 2^R)
    (next : W → Bool → Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) (i : I) :
    (step C cap next).reverseKL ρ i = C.reverseKL ρ i +
      ∑ w, ∑ y, row C 0 i w y * (next w y).reverseKL ρ i := by
  unfold reverseKL
  rw [split_sum, ← row_kl C ρ i, ← sum_add_distrib]
  refine sum_congr rfl fun w _ => ?_
  rw [← sum_add_distrib]
  refine sum_congr rfl fun y _ => ?_
  simp_rw [law_cons, fun xs => product_kl (row_support C hρ h1 i w y)
    ((next w y).support hρ h1 i xs)]
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, law_total, mul_one]

/-- The sum of reverse divergences costs at most n one-round budgets,
even if each channel was picked using every previous message and label. -/
theorem total_news [Nonempty I] (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) :
    ∑ i, T.reverseKL ρ i ≤ (n : ℝ) * price ρ * R * log 2 := by
  induction T with
  | done => simp [reverseKL, law]
  | @step n C cap next ih =>
    let i₀ := Classical.choice (inferInstance : Nonempty I)
    have hk (i : I) : (step C cap next).reverseKL ρ i = C.reverseKL ρ i +
        ∑ w, ∑ y, row C 0 i₀ w y * (next w y).reverseKL ρ i := by
      rw [chain C cap next hρ h1 i]
      simp_rw [row_null C i i₀]
    have ht : (∑ i, ∑ w, ∑ y, row C 0 i₀ w y * (next w y).reverseKL ρ i) ≤
        (n : ℝ) * price ρ * R * log 2 := by
      rw [sum_comm]
      calc
        _ ≤ ∑ w, ∑ y, row C 0 i₀ w y * (n * price ρ * R * log 2) := by
          refine sum_le_sum fun w _ => ?_
          rw [sum_comm]
          refine sum_le_sum fun y _ => ?_
          rw [← mul_sum]
          have hn : 0 ≤ row C 0 i₀ w y := by
            rcases row_support C hρ h1 i₀ w y with ⟨h,_⟩ | ⟨h,_⟩
            · exact h.ge
            exact h.le
          exact mul_le_mul_of_nonneg_left (ih w y) hn
        _ = _ := by simp only [← sum_mul, row_total, one_mul]
    simp_rw [hk]
    rw [sum_add_distrib]
    push_cast
    have hc := C.total_news R cap hρ h1
    unfold price at *
    linarith

/-- Sum of conditional success probabilities before dividing by the number
of candidate indices. A report is a distribution of names given a tape. -/
def correctMass (T : Tree I W R n) (ρ : ℝ) (report : Tape W n → I → ℝ) :=
  ∑ i, ∑ x, T.law ρ i x * report x i

/-- Probability of naming the index correctly under the uniform prior. -/
def accuracy (T : Tree I W R n) (ρ : ℝ) (report : Tape W n → I → ℝ) :=
  T.correctMass ρ report / Fintype.card I

variable [Nonempty I]

theorem null_mass (T : Tree I W R n) (report : Tape W n → I → ℝ)
    (hreport : ∀ x, ∑ i, report x i = 1) : T.correctMass 0 report = 1 := by
  let i₀ := Classical.choice (inferInstance : Nonempty I)
  unfold correctMass
  rw [sum_comm]
  have he (x : Tape W n) : (∑ i, T.law 0 i x * report x i) = T.law 0 i₀ x := by
    calc
      _ = ∑ i, T.law 0 i₀ x * report x i :=
        sum_congr rfl fun i _ => by rw [T.null_eq i i₀ x]
      _ = _ := by rw [← mul_sum, hreport, mul_one]
  simp_rw [he]
  exact T.law_total 0 i₀

/-- Apply the same test scale to every name and then optimize that scale.
This gives Pinsker directly for the uniform average. -/
theorem naming_sq (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (report : Tape W n → I → ℝ) (hn : ∀ x i, 0 ≤ report x i)
    (hreport : ∀ x, ∑ i, report x i = 1) :
    2 * Fintype.card I * (T.accuracy ρ report - 1 / Fintype.card I)^2 ≤
      ∑ i, T.reverseKL ρ i := by
  let N := (Fintype.card I : ℝ)
  have hN : 0 < N := by unfold N; positivity
  let d := T.accuracy ρ report - 1 / N
  have hr (i : I) (x : Tape W n) : report x i ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨hn x i, (single_le_sum (f := report x) (fun k _ => hn x k) (mem_univ i)).trans_eq
      (hreport x)⟩
  have h := sum_le_sum (s := univ) fun i _ =>
    test_bound (T.law 0 i) (T.law ρ i) (fun x => report x i)
      (T.support hρ h1 i) (T.law_total 0 i) (T.law_total ρ i) (hr i) (4*d)
  simp only [sum_sub_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul] at h
  change 4*d * (T.correctMass ρ report - T.correctMass 0 report) - N*((4*d)^2/8) ≤
    ∑ i, T.reverseKL ρ i at h
  have hd : T.correctMass ρ report - 1 = N*d := by
    change T.correctMass ρ report - 1 = N*(T.correctMass ρ report / N - 1 / N)
    field_simp
  rw [T.null_mass report hreport, hd] at h
  change 2*N*d^2 ≤ _
  exact (le_of_eq (by ring : 2*N*d^2 = 4*d * (N*d) - N*((4*d)^2/8))).trans h

/-- Any randomized final report from the entire retained record. -/
theorem naming (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (report : Tape W n → I → ℝ) (hn : ∀ x i, 0 ≤ report x i)
    (hreport : ∀ x, ∑ i, report x i = 1) :
    T.accuracy ρ report ≤ 1 / Fintype.card I +
      √(n * price ρ * R * log 2 / (2 * Fintype.card I)) := by
  have h := (T.naming_sq hρ h1 report hn hreport).trans (T.total_news hρ h1)
  rw [← sub_le_iff_le_add']
  exact Real.le_sqrt_of_sq_le ((le_div_iff₀ (by positivity)).mpr (by rwa [mul_comm]))

/-- In particular, a deterministic naming rule takes one name from each tape.
For a maximum-likelihood rule the sum on the left is a sum of pathwise maxima. -/
theorem deterministic (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (guess : Tape W n → I) :
    (∑ x, T.law ρ (guess x) x) / Fintype.card I ≤ 1 / Fintype.card I +
      √(n * price ρ * R * log 2 / (2 * Fintype.card I)) := by
  let report (x : Tape W n) (i : I) : ℝ := if guess x = i then 1 else 0
  have h := T.naming hρ h1 report (by intros; unfold report; split <;> norm_num)
    (by intro x; simp [report])
  unfold accuracy correctMass at h
  rw [sum_comm] at h
  simpa [report, mul_ite] using h

/-- N times the prior probability of this particular transcript. -/
def mass (T : Tree I W R n) (ρ : ℝ) (x : Tape W n) := ∑ i, T.law ρ i x

/-- Posterior under a uniform prior. Use the prior on impossible histories. -/
def posterior (T : Tree I W R n) (ρ : ℝ) (x : Tape W n) (i : I) :=
  if T.mass ρ x = 0 then 1 / (Fintype.card I : ℝ) else T.law ρ i x / T.mass ρ x

omit [Nonempty I] in
theorem mass_total (T : Tree I W R n) (ρ : ℝ) :
    ∑ x, T.mass ρ x = (Fintype.card I : ℝ) := by
  unfold mass
  rw [sum_comm]
  simp [law_total]

omit [Fintype W] [Nonempty I] in
theorem law_nonneg (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (i : I) (x : Tape W n) : 0 ≤ T.law ρ i x := by
  rcases T.support hρ h1 i x with ⟨_,h⟩ | ⟨_,h⟩
  · exact h.ge
  exact h.le

omit [Fintype W] [Nonempty I] in
theorem mass_nonneg (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (x : Tape W n) : 0 ≤ T.mass ρ x :=
  sum_nonneg fun i _ => T.law_nonneg hρ h1 i x

omit [Fintype W] [Nonempty I] in
theorem posterior_nonneg (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (x : Tape W n) (i : I) : 0 ≤ T.posterior ρ x i := by
  unfold posterior
  split
  · positivity
  exact div_nonneg (T.law_nonneg hρ h1 i x) (T.mass_nonneg hρ h1 x)

omit [Fintype W] in
theorem posterior_total (T : Tree I W R n) (ρ : ℝ) (x : Tape W n) :
    ∑ i, T.posterior ρ x i = 1 := by
  by_cases h : T.mass ρ x = 0
  · simp only [posterior, ite_eq_left h, sum_const, card_univ, nsmul_eq_mul]
    field_simp
  simp only [posterior, ite_eq_right h, ← sum_div]
  exact div_self h

omit [Fintype W] [Nonempty I] in
theorem mass_posterior (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (x : Tape W n) (i : I) : T.mass ρ x * T.posterior ρ x i = T.law ρ i x := by
  by_cases h : T.mass ρ x = 0
  · have hi : T.law ρ i x ≤ T.mass ρ x := single_le_sum
      (f := fun j => T.law ρ j x) (fun j _ => T.law_nonneg hρ h1 j x) (mem_univ i)
    rw [h, zero_mul]
    exact le_antisymm (T.law_nonneg hρ h1 i x) (hi.trans h.le)
  rw [posterior, ite_eq_right h, mul_div_cancel₀ _ h]

/-- Contribution of one tape to the unnormalized expected squared error.
The new writer and act may be chosen from this tape before the fresh signs. -/
def pathLoss (T : Tree I W R n) (ρ : ℝ) (x : Tape W n) (C : Channel I W) (act : W → ℝ) :=
  ∑ w ∈ C.messages, ∑ i, T.law ρ i x *
    ∑ y, C.joint ρ i w y * (act w - CellBits.sign y)^2

/-- Expected forgone pay on the next use, relative to a reader told i
and its corresponding fresh sign. Its expected squared loss is 1-ρ². -/
def excess (T : Tree I W R n) (ρ : ℝ) (C : Tape W n → Channel I W)
    (act : Tape W n → W → ℝ) :=
  ((∑ x, T.pathLoss ρ x (C x) (act x)) / Fintype.card I - (1 - ρ^2)) / 2

omit [Fintype W] in
private theorem path_floor (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (x : Tape W n) (C : Channel I W) (act : W → ℝ) :
    T.mass ρ x - ρ^2 * (∑ i, T.law ρ i x * T.posterior ρ x i) ≤
      T.pathLoss ρ x C act := by
  have h := C.payoff_floor (T.posterior ρ x) (T.posterior_total ρ x) ρ act
  have he : T.mass ρ x * (∑ i, T.posterior ρ x i ^ 2) =
      ∑ i, T.law ρ i x * T.posterior ρ x i := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by rw [sq, ← mul_assoc, T.mass_posterior hρ h1]
  have hl : T.mass ρ x * (∑ w ∈ C.messages, ∑ i, T.posterior ρ x i *
      ∑ y, C.joint ρ i w y * (act w - CellBits.sign y)^2) = T.pathLoss ρ x C act := by
    unfold pathLoss
    rw [mul_sum]
    refine sum_congr rfl fun w _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by rw [← mul_assoc, T.mass_posterior hρ h1]
  linarith only [mul_le_mul_of_nonneg_left h (T.mass_nonneg hρ h1 x),
    congrArg (fun z => ρ^2 * z) he, hl]

/-- A posterior draw as the reported name exactly accounts for the
posterior squared norm. This identity is used only to compare risks. -/
theorem posterior_floor (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (C : Tape W n → Channel I W) (act : Tape W n → W → ℝ) :
    ρ^2 / 2 * (1 - T.accuracy ρ (T.posterior ρ)) ≤ T.excess ρ C act := by
  have h := sum_le_sum (s := univ) fun x _ => T.path_floor hρ h1 x (C x) (act x)
  have he : (∑ x, ∑ i, T.law ρ i x * T.posterior ρ x i) = T.correctMass ρ (T.posterior ρ) :=
    sum_comm
  rw [sum_sub_distrib, ← mul_sum, T.mass_total, he] at h
  unfold excess accuracy
  field_simp
  linarith

/-- The current channel need not itself be small. Uncertainty in the index
already limits the attainable expected pay after n compressed rounds. -/
theorem payoff (T : Tree I W R n) {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (C : Tape W n → Channel I W) (act : Tape W n → W → ℝ) :
    ρ^2 / 2 * (1 - (1 / Fintype.card I +
      √(n * price ρ * R * log 2 / (2 * Fintype.card I)))) ≤ T.excess ρ C act := by
  have h := T.naming hρ h1 (T.posterior ρ) (T.posterior_nonneg hρ h1) (T.posterior_total ρ)
  exact (mul_le_mul_of_nonneg_left (sub_le_sub_left h 1) (by positivity : 0 ≤ ρ^2 / 2)).trans
    (T.posterior_floor hρ h1 C act)

end Tree
end
end IndexHistory

#print axioms IndexHistory.test_bound
#print axioms IndexHistory.pinsker
#print axioms IndexHistory.Tree.law_total
#print axioms IndexHistory.Tree.chain
#print axioms IndexHistory.Tree.total_news
#print axioms IndexHistory.Tree.naming_sq
#print axioms IndexHistory.Tree.naming
#print axioms IndexHistory.Tree.deterministic
#print axioms IndexHistory.Tree.posterior_floor
#print axioms IndexHistory.Tree.payoff
