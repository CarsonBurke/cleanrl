import Mathlib.Tactic

/-!
# What one tape can tell about several simultaneous updates

For each sign vector h, the benchmark knows h. The learner receives a single
adaptive transcript and issues d signs (possibly randomized). It need not know
which of the point-mass laws produced the transcript. All observed outcomes,
including landings and any private randomization, must be accounted for in
the transcript. The comparison is against the different law-specific Bayes
learners. For a single prior known to both parties their gap can be zero.

We use squared Hellinger distance with no factor 1/2. The distance between
neighboring full tapes is charged to the conditional row laws at the same
past, along the two actual distributions of pasts. There is no restriction
to a fixed design. A continuation held after the tape incurs the resulting
one-use loss on each remaining use. A learner that continues updating must
be charged separately at each new tape length.
-/

namespace TapeLimits
open Finset
noncomputable section

structure Law (X : Type) [Fintype X] where
  p : X → ℝ
  nonneg : ∀ x, 0 ≤ p x
  total : ∑ x, p x = 1

namespace Law
variable {X Y : Type} [Fintype X] [Fintype Y]

def avg (P : Law X) (f : X → ℝ) := ∑ x, P.p x * f x

def dist (P Q : Law X) :=
  ∑ x, (Real.sqrt (P.p x) - Real.sqrt (Q.p x)) ^ 2

theorem dist_nonneg (P Q : Law X) : 0 ≤ P.dist Q :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem dist_self (P : Law X) : P.dist P = 0 := by simp [dist]

theorem dist_comm (P Q : Law X) : P.dist Q = Q.dist P :=
  sum_congr rfl fun x _ => by ring

theorem avg_le (P : Law X) (f : X → ℝ) (c : ℝ) (h : ∀ x, f x ≤ c) :
    P.avg f ≤ c := by
  calc
    _ ≤ ∑ x, P.p x * c :=
      sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (h x) (P.nonneg x)
    _ = c := by rw [← sum_mul, P.total, one_mul]

/-- A randomized terminal sign is represented by its mean f ∈ [−1,1]. -/
theorem contrast (P Q : Law X) (f : X → ℝ) (hf : ∀ x, |f x| ≤ 1) :
    (P.avg f - Q.avg f) ^ 2 ≤ 4 * P.dist Q := by
  unfold avg
  rw [← sum_sub_distrib]
  have hl : ∀ x, (P.p x * f x - Q.p x * f x) ^ 2 ≤
      (Real.sqrt (P.p x) - Real.sqrt (Q.p x)) ^ 2 * (2 * (P.p x + Q.p x)) := by
    intro x
    have h1 := Real.sq_sqrt (P.nonneg x)
    have h2 := Real.sq_sqrt (Q.nonneg x)
    have hc : (Real.sqrt (P.p x) + Real.sqrt (Q.p x)) ^ 2 ≤ 2 * (P.p x + Q.p x) := by
      nlinarith [sq_nonneg (Real.sqrt (P.p x) - Real.sqrt (Q.p x))]
    have hsq : (f x)^2 ≤ 1 := by
      simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hf x) 2
    calc
      _ = (Real.sqrt (P.p x) - Real.sqrt (Q.p x)) ^ 2 *
          (Real.sqrt (P.p x) + Real.sqrt (Q.p x)) ^ 2 * (f x) ^ 2 := by
        rw [← mul_pow, show
            (Real.sqrt (P.p x) - Real.sqrt (Q.p x)) *
              (Real.sqrt (P.p x) + Real.sqrt (Q.p x)) = P.p x - Q.p x by nlinarith]
        ring
      _ ≤ _ := (mul_le_of_le_one_right (by positivity) hsq).trans
        (mul_le_mul_of_nonneg_left hc (sq_nonneg _))
  have hu : ∑ x, 2 * (P.p x + Q.p x) = 4 := by
    rw [← mul_sum, sum_add_distrib, P.total, Q.total]
    norm_num
  calc
    _ ≤ P.dist Q * ∑ x, 2 * (P.p x + Q.p x) := by
      apply sum_sq_le_sum_mul_sum_of_sq_le_mul
      · exact fun x _ => sq_nonneg _
      · exact fun x _ => mul_nonneg (by norm_num) (add_nonneg (P.nonneg x) (Q.nonneg x))
      · exact fun x _ => hl x
    _ = _ := by rw [hu, mul_comm]

/-- Append one outcome, whose entire conditional law may depend on the tape. -/
def append (P : Law X) (K : X → Law Y) : Law (X × Y) where
  p v := P.p v.1 * (K v.1).p v.2
  nonneg v := mul_nonneg (P.nonneg _) ((K v.1).nonneg _)
  total := by
    rw [Fintype.sum_prod_type]
    simp only [← mul_sum, Law.total, mul_one]

theorem append_dist (P Q : Law X) (K J : X → Law Y) :
    (P.append K).dist (Q.append J) = P.dist Q +
      ∑ x, Real.sqrt (P.p x) * Real.sqrt (Q.p x) * (K x).dist (J x) := by
  unfold dist
  rw [Fintype.sum_prod_type, ← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  let u := Real.sqrt (P.p x)
  let v := Real.sqrt (Q.p x)
  calc
    _ = ∑ y, ((u^2 - u*v) * (K x).p y + (v^2 - u*v) * (J x).p y +
        u*v * (Real.sqrt ((K x).p y) - Real.sqrt ((J x).p y))^2) := by
      refine sum_congr rfl fun y _ => ?_
      simp only [append, Real.sqrt_mul (P.nonneg x), Real.sqrt_mul (Q.nonneg x)]
      change (u * _ - v * _)^2 = _
      have h1 := Real.sq_sqrt ((K x).nonneg y)
      have h2 := Real.sq_sqrt ((J x).nonneg y)
      linear_combination (u^2-u*v)*h1 + (v^2-u*v)*h2
    _ = _ := by
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum,
          Law.total, Law.total]
      dsimp [u,v]
      ring

theorem append_bound (P Q : Law X) (K J : X → Law Y) :
    (P.append K).dist (Q.append J) ≤ P.dist Q +
      (P.avg (fun x => (K x).dist (J x)) + Q.avg (fun x => (K x).dist (J x))) / 2 := by
  rw [append_dist, avg, avg, ← sum_add_distrib, Finset.sum_div]
  apply add_le_add_right
  refine sum_le_sum fun x _ => ?_
  have h : Real.sqrt (P.p x) * Real.sqrt (Q.p x) ≤ (P.p x + Q.p x) / 2 := by
    nlinarith [sq_nonneg (Real.sqrt (P.p x) - Real.sqrt (Q.p x)),
      Real.sq_sqrt (P.nonneg x), Real.sq_sqrt (Q.nonneg x)]
  exact (mul_le_mul_of_nonneg_right h ((K x).dist_nonneg (J x))).trans_eq (by ring)

end Law

/-! ## Sequential tapes -/

/-- A fresh seed, if needed, may be kept in the first observation. -/
def Tape (Y : Type) : ℕ → Type
  | 0 => Unit
  | k+1 => Tape Y k × Y

instance tapeFinite (Y : Type) [Fintype Y] : (k : ℕ) → Fintype (Tape Y k)
  | 0 => inferInstanceAs (Fintype Unit)
  | k+1 => by
    letI : Fintype (Tape Y k) := tapeFinite Y k
    exact inferInstanceAs (Fintype (Tape Y k × Y))

variable {Y H : Type} [Fintype Y]

/-- At each past, the law of the entire observation given the true parameter.
    Under a common learner the command issued at that same past has the same
    conditional law. The observation may include the issued command. -/
abbrev Experiment (H Y : Type) [Fintype Y] :=
  (i : ℕ) → Tape Y i → H → Law Y

namespace Experiment
variable (K : Experiment H Y)

def initial : Law Unit where
  p _ := 1
  nonneg _ := zero_le_one
  total := by simp

def run (h : H) : (k : ℕ) → Law (Tape Y k)
  | 0 => initial
  | k+1 => (run h k).append (fun x => K k x h)

/-- Expected sum of one-row discrepancies on the walk under h. Each
    conditional comparison is at the same past and uses the full row law. -/
def budget (h g : H) (k : ℕ) :=
  ∑ i ∈ range k, (K.run h i).avg fun x => (K i x h).dist (K i x g)

theorem path_bound (h g : H) (k : ℕ) :
    (K.run h k).dist (K.run g k) ≤ (K.budget h g k + K.budget g h k) / 2 := by
  induction k with
  | zero =>
    change initial.dist initial ≤ _
    simp [Law.dist_self, budget]
  | succ k ih =>
    rw [run, run]
    refine (Law.append_bound _ _ _ _).trans ?_
    unfold budget at *
    rw [sum_range_succ, sum_range_succ]
    have he : (fun x => (K k x g).dist (K k x h)) =
        (fun x => (K k x h).dist (K k x g)) := funext fun _ => Law.dist_comm _ _
    rw [he]
    linarith

theorem uniform_bound (h g : H) (k : ℕ) (ε : ℝ)
    (he : ∀ i (x : Tape Y i), (K i x h).dist (K i x g) ≤ ε) :
    (K.run h k).dist (K.run g k) ≤ k * ε := by
  have h1 : K.budget h g k ≤ k * ε := by
    calc
      _ ≤ ∑ _ ∈ range k, ε := sum_le_sum fun i _ =>
        Law.avg_le _ _ _ (he i)
      _ = _ := by simp
  have h2 : K.budget g h k ≤ k * ε := by
    calc
      _ ≤ ∑ _ ∈ range k, ε := sum_le_sum fun i _ =>
        Law.avg_le _ _ _ fun x => by rw [Law.dist_comm]; exact he i x
      _ = _ := by simp
  linarith [K.path_bound h g k]

end Experiment

/-! ## A lower bound for simultaneous unknown signs -/

variable {I X : Type} [Fintype I] [DecidableEq I] [Fintype X]

def sign (u : Bool) : ℝ := if u then 1 else -1

def flip (j : I) : (I → Bool) ≃ (I → Bool) where
  toFun h i := if i = j then !(h i) else h i
  invFun h i := if i = j then !(h i) else h i
  left_inv h := funext fun i => by by_cases e : i = j <;> simp [e]
  right_inv h := funext fun i => by by_cases e : i = j <;> simp [e]

omit [Fintype I] in
@[simp] theorem flip_sign (h : I → Bool) (j : I) :
    sign (flip j h j) = -sign (h j) := by
  change sign (if j = j then !(h j) else h j) = _
  cases h j <;> norm_num [sign]

/-- f j x is a conditional *mean* of a sign after seeing x. The loss of
    a wrong sign is 2 in these units. The informed benchmark earns d. -/
def shortfall (P : (I → Bool) → Law X) (f : I → X → ℝ) (h : I → Bool) :=
  ∑ j, (1 - sign (h j) * (P h).avg (f j))

omit [DecidableEq I] in
theorem point_mass_gap (P : (I → Bool) → Law X) (f : I → X → ℝ)
    (h : I → Bool) (δ n : ℝ) :
    n * (δ * Fintype.card I - δ * ∑ j, sign (h j) * (P h).avg (f j)) =
      n * δ * shortfall P f h := by
  simp only [shortfall, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  ring

omit [Fintype I] in
/-- Pair the two worlds that differ only at j. No independence of the
    learner's errors across coordinates is used. -/
theorem pair_bound (P : (I → Bool) → Law X) (f : I → X → ℝ)
    (hf : ∀ j x, |f j x| ≤ 1) (h : I → Bool) (j : I) (r : ℝ) :
    r * (sign (h j) * (P h).avg (f j) +
      sign (flip j h j) * (P (flip j h)).avg (f j)) ≤
        r^2 + (P h).dist (P (flip j h)) := by
  rw [flip_sign]
  have hsq : sign (h j) ^ 2 = 1 := by cases h j <;> norm_num [sign]
  have ht := Law.contrast (P h) (P (flip j h)) (f j) (hf j)
  have he : (sign (h j) * ((P h).avg (f j) - (P (flip j h)).avg (f j)))^2 ≤
      4 * (P h).dist (P (flip j h)) := by rw [mul_pow, hsq, one_mul]; exact ht
  nlinarith only [he, sq_nonneg (2*r - sign (h j) *
    ((P h).avg (f j) - (P (flip j h)).avg (f j)))]

/-- Information averaged along the actual walks. This is a property of
    the family of laws. It need not be identifiable from one realized tape. -/
def information (K : Experiment (I → Bool) Y) (k : ℕ) :=
  ∑ j : I, ∑ h : I → Bool, K.budget h (flip j h) k

/-- Average over all worlds for a single sign. The reverse path budgets
    sum to the forward ones because a coordinate flip is an involution. -/
lemma coordinate_bound (K : Experiment (I → Bool) Y) (k : ℕ)
    (f : I → Tape Y k → ℝ) (hf : ∀ j x, |f j x| ≤ 1) (j : I) (r : ℝ) :
    2*r * (∑ h : I → Bool, sign (h j) * (K.run h k).avg (f j)) ≤
      (Fintype.card (I → Bool) : ℝ) * r^2 + ∑ h, K.budget h (flip j h) k := by
  let g := fun h : I → Bool => sign (h j) * (K.run h k).avg (f j)
  let b := fun h : I → Bool => K.budget h (flip j h) k
  have hi (h : I → Bool) : flip j (flip j h) = h := (flip j).left_inv h
  have h1 (h : I → Bool) :
      r * (g h + g (flip j h)) ≤ r^2 + (b h + b (flip j h)) / 2 := by
    apply (pair_bound (fun u => K.run u k) f hf h j r).trans
    simp only [b, hi]
    exact add_le_add_right (K.path_bound h (flip j h) k) _
  have h2 := sum_le_sum (s := univ) (fun h _ => h1 h)
  rw [← mul_sum, sum_add_distrib, Equiv.sum_comp (flip j) g,
    sum_add_distrib, ← sum_div, sum_add_distrib, Equiv.sum_comp (flip j) b,
    sum_const, card_univ, nsmul_eq_mul] at h2
  change 2*r * (∑ h, g h) ≤ _ * r^2 + ∑ h, b h
  linarith

/-- Small aggregate distinguishability forces large average regret.
    At information ≤ d/4 per world, at least d/2 units are lost in the mean.
    All coordinates may have been taught by the very same rows. -/
theorem mean_floor (K : Experiment (I → Bool) Y) (k : ℕ)
    (f : I → Tape Y k → ℝ) (hf : ∀ j x, |f j x| ≤ 1)
    (r : ℝ) (hr : 0 < r)
    (hb : information K k ≤ Fintype.card (I → Bool) * (Fintype.card I : ℝ) * r^2) :
    Fintype.card (I → Bool) * ((Fintype.card I : ℝ) * (1-r)) ≤
      ∑ h, shortfall (fun u => K.run u k) f h := by
  have he := sum_le_sum (s := univ) (fun j _ => coordinate_bound K k f hf j r)
  rw [← mul_sum, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul] at he
  simp only [shortfall, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one]
  rw [sum_comm (s := univ) (t := univ) (f := fun h j =>
    sign (h j) * (K.run h k).avg (f j))]
  unfold information at hb
  apply le_of_mul_le_mul_left _ (show 0 < 2 * r by positivity)
  linarith

/-- Some point-mass law incurs the loss. Other laws may be free. -/
theorem some_law (K : Experiment (I → Bool) Y) (k : ℕ)
    (f : I → Tape Y k → ℝ) (hf : ∀ j x, |f j x| ≤ 1)
    (r : ℝ) (hr : 0 < r)
    (hb : information K k ≤ Fintype.card (I → Bool) * (Fintype.card I : ℝ) * r^2) :
    ∃ h, (Fintype.card I : ℝ) * (1-r) ≤ shortfall (fun u => K.run u k) f h := by
  by_contra! bad
  have hlt := sum_lt_sum_of_nonempty (s := univ) univ_nonempty (fun h _ => bad h)
  rw [sum_const, card_univ, nsmul_eq_mul] at hlt
  exact (mean_floor K k f hf r hr hb).not_gt hlt

/-- A coarse check from the per-row distinguishability of each unknown.
    The path bound also permits much more uneven information flow. -/
lemma uniform_information (K : Experiment (I → Bool) Y) (k : ℕ) (ε : ℝ)
    (he : ∀ i (x : Tape Y i) h j, (K i x h).dist (K i x (flip j h)) ≤ ε) :
    information K k ≤ Fintype.card (I → Bool) * (Fintype.card I : ℝ) * (k * ε) := by
  calc
    _ ≤ ∑ _j : I, ∑ _h : I → Bool, ∑ _ ∈ range k, ε :=
      sum_le_sum fun j _ => sum_le_sum fun h _ => sum_le_sum fun i _ =>
        Law.avg_le _ _ _ (fun x => he i x h j)
    _ = _ := by simp; ring

/-- Pay cost for a continuation fixed at the end of k observations.
    δ is the contribution to mean pay per correctly aligned sign. -/
theorem held_floor (K : Experiment (I → Bool) Y) (k : ℕ)
    (f : I → Tape Y k → ℝ) (hf : ∀ j x, |f j x| ≤ 1)
    (ε : ℝ) (he : ∀ i (x : Tape Y i) h j, (K i x h).dist (K i x (flip j h)) ≤ ε)
    (hk : k * ε ≤ (1/2:ℝ)^2) (δ n : ℝ) (hd : 0 ≤ δ) (hn : 0 ≤ n) :
    ∃ h : I → Bool, n * δ * Fintype.card I / 2 ≤
      n * (δ * Fintype.card I - δ * ∑ j, sign (h j) * (K.run h k).avg (f j)) := by
  have hi := (uniform_information K k ε he).trans
    (mul_le_mul_of_nonneg_left hk (by positivity))
  obtain ⟨h, hh⟩ := some_law K k f hf (1/2) (by norm_num) hi
  refine ⟨h, ?_⟩
  rw [point_mass_gap (fun h => K.run h k)]
  apply le_trans _ (mul_le_mul_of_nonneg_left hh (mul_nonneg hn hd))
  exact le_of_eq (by ring)

/-- A single adverse law for an entire supplied sequence of decisions. The
    learner may use the growing tape on every turn. This conclusion does
    not follow by choosing a different adverse law at each tape length. -/
theorem moving_floor (K : Experiment (I → Bool) Y) (times : Finset ℕ)
    (f : (i : ℕ) → I → Tape Y i → ℝ) (hf : ∀ i j x, |f i j x| ≤ 1)
    (r : ℕ → ℝ) (hr : ∀ i ∈ times, 0 < r i)
    (hb : ∀ i ∈ times, information K i ≤
      Fintype.card (I → Bool) * (Fintype.card I : ℝ) * (r i)^2) :
    ∃ h, (∑ i ∈ times, (Fintype.card I : ℝ) * (1-r i)) ≤
      ∑ i ∈ times, shortfall (fun u => K.run u i) (f i) h := by
  have hall := sum_le_sum (s := times)
    (fun i hi => mean_floor K i (f i) (hf i) (r i) (hr i hi) (hb i hi))
  rw [← mul_sum, sum_comm (s := times) (t := univ)] at hall
  by_contra! bad
  have hlt := sum_lt_sum_of_nonempty (s := univ) univ_nonempty (fun h _ => bad h)
  rw [sum_const, card_univ, nsmul_eq_mul] at hlt
  exact hall.not_gt hlt

#print axioms Law.contrast
#print axioms Law.append_dist
#print axioms Experiment.path_bound
#print axioms mean_floor
#print axioms held_floor
#print axioms moving_floor

end
end TapeLimits
