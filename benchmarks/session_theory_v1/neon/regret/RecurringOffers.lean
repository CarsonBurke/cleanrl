import SmallMemoryPay

/-! Finite algebra for the recurring-offer theorem. The probability
hypotheses about occupied rows and posterior updates are in NOTES_RULE. -/
namespace RecurringOffers
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- w counts expected visits, d the row residual and v squared row TV.
The mean duration D includes the offer. -/
theorem propagation (w d v : I → ℝ) (D : ℝ) (pos : 0 < D)
    (mass : ∑ i, w i = D) (hw : ∀ i, 0 ≤ w i)
    (row : ∀ i, (d i)^2 ≤ 4*D^2*v i) :
    (∑ i, w i*d i)^2 ≤ 4*D^3*∑ i, w i*v i := by
  let e := ∑ i, w i*d i
  have centered : 0 ≤ ∑ i, w i*(D*d i-e)^2 :=
    sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  have expand (i : I) : w i*(D*d i-e)^2 =
      D^2*(w i*(d i)^2) - (2*D*e)*(w i*d i) + w i*e^2 := by ring
  have mean : (∑ i, w i*d i) = e := rfl
  simp only [expand, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul,
    mass, mean] at centered
  have bound : (∑ i, w i*(d i)^2) ≤ 4*D^2*∑ i, w i*v i := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    linarith only [mul_le_mul_of_nonneg_left (row i) (hw i)]
  rw [mean]
  apply le_of_mul_le_mul_left _ pos
  linarith only [centered, mul_le_mul_of_nonneg_left bound (sq_nonneg D)]

/-- The best and issued classes have errors a and b. -/
theorem two_errors (gap a b : ℝ) (pos : 0 ≤ gap) (greedy : gap ≤ a-b) :
    gap^2 ≤ 2*(a^2+b^2) := by
  linarith only [pow_le_pow_left₀ pos greedy 2, sq_nonneg (a+b)]

/-- Restrict to exposed classes. c is the chance of availability,
p the chance used, e the squared comparison error on this class and
v the expected sum of squared factual errors on its own rows. -/
theorem transfer (c p e v : I → ℝ) (D k : ℝ)
    (hk : 1 ≤ k) (hp : ∀ i, 0 ≤ p i) (he : ∀ i, 0 ≤ e i)
    (cover : ∀ i, c i ≤ k*p i) (paid : ∀ i, e i ≤ 4*D^3*v i) :
    (∑ i, 2*(c i+p i)*e i) ≤ 16*k*D^3*∑ i, p i*v i := by
  have h : 0 ≤ k := by linarith
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  have a : c i+p i ≤ 2*k*p i := by
    linarith only [cover i, mul_le_mul_of_nonneg_right hk (hp i)]
  linarith only [mul_le_mul_of_nonneg_right a (he i),
    mul_le_mul_of_nonneg_left (paid i) (mul_nonneg h (hp i))]

/-- Split an actual occupied-row error at the full posterior just
before the row and the full posterior at the start of its block. -/
theorem moving (x y z e : ℝ) (lo : 0 ≤ e) (tri : e ≤ x+y+z) :
    e^2 ≤ 3*(x^2+y^2+z^2) := by
  linarith only [pow_le_pow_left₀ lo tri 2, sq_nonneg (x-y),
    sq_nonneg (x-z), sq_nonneg (y-z)]

theorem visits (I H W x y E : ℝ) (row : x ≤ I/2)
    (survival : y ≤ H*I/2) (tri : E ≤ 3*(x+y+W)) :
    E ≤ 3/2*(1+H)*I + 3*W := by linarith

/-- Each earlier innovation's information is nonnegative after
expectation and is charged for at most H subsequent visits on average. -/
theorem survival (info mult : I → ℝ) (H : ℝ)
    (pos : ∀ i, 0 ≤ info i) (bound : ∀ i, mult i ≤ H) :
    (∑ i, mult i*info i) ≤ H*∑ i, info i := by
  rw [mul_sum]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (bound i) (pos i)

/-- Row information and the erased information use the same
conditional entropy at the intermediate fine signal. -/
theorem erasure (n : ℕ) (prior after info lost : ℕ → ℝ)
    (row : ∀ i < n, info i = prior i - after i)
    (write : ∀ i < n, lost i = prior (i+1) - after i) :
    (∑ i ∈ range n, info i) = prior 0 - prior n + ∑ i ∈ range n, lost i := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun i hi => row i (Nat.lt_succ_of_lt hi))
      (fun i hi => write i (Nat.lt_succ_of_lt hi))
    rw [sum_range_succ, sum_range_succ]
    linarith only [prev, row n (Nat.lt_succ_self n), write n (Nat.lt_succ_self n)]

/-- The posterior variance is at least 16e/81 on the central interval.
Here e is the squared separation parameter. -/
theorem central (p e : ℝ) (lo : 1/3 ≤ p) (hi : p ≤ 2/3)
    (pos : 0 < e) (small : e ≤ 1/4) :
    16*e/81 ≤ 4*e*p^2*(1-p)^2/(1-e*(2*p-1)^2) := by
  have hp : 2/9 ≤ p*(1-p) := by
    nlinarith [mul_nonneg (sub_nonneg.mpr lo) (sub_nonneg.mpr hi)]
  have hsq : (2*p-1)^2 ≤ 1 := by nlinarith
  have hd : 0 < 1-e*(2*p-1)^2 := by
    linarith only [mul_le_mul_of_nonneg_left hsq pos.le, small]
  apply (le_div_iff₀ hd).mpr
  have h := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 2/9) hp 2
  linarith only [mul_le_mul_of_nonneg_left h pos.le, sq_nonneg (e*(2*p-1))]

def g (p : ℝ) := p^2-1/8

/-- The quadratic subsolution's induction step where the initial
zero bound does not already suffice. -/
theorem certificate (p n e a v : ℝ) (hp : 0 ≤ p)
    (useful : 0 < g p) (age : 3 ≤ n*e) (hn : 0 ≤ n)
    (ha : a ≤ 1/8) (hv : 0 ≤ v)
    (spread : 1/3 ≤ p → p ≤ 2/3 → 16*e/81 ≤ v) (h1 : p ≤ 1) :
    (n+1)*g p ≤ 2*p-1 + n*(g p+(1-a)*v) := by
  unfold g at *
  have wa : 7/8 ≤ 1-a := by linarith
  have nn : 0 ≤ n*v := mul_nonneg hn hv
  have scale := mul_le_mul_of_nonneg_right wa nn
  by_cases big : p ≤ 2/3
  · have low : 1/3 ≤ p := by nlinarith
    have sq : (1-p)^2 ≤ 4/9 := by nlinarith
    linarith only [sq, age, scale, mul_le_mul_of_nonneg_left (spread low big) hn]
  · have sq : (1-p)^2 ≤ 1/9 := by nlinarith
    linarith only [sq, scale, nn]

/-- A posterior signal under the active class. variance is the
second moment of the increment. The bound uses only that moment,
not a formula for the value or an exposure policy. -/
structure Signal (I : Type*) [Fintype I] (e : ℝ) where
  prob : ℝ → I → ℝ
  next : ℝ → I → ℝ
  variance : ℝ → ℝ
  pos : ∀ p ∈ Set.Icc (0:ℝ) 1, ∀ i, 0 ≤ prob p i
  support : ∀ p ∈ Set.Icc (0:ℝ) 1, ∀ i, next p i ∈ Set.Icc (0:ℝ) 1
  mass : ∀ p ∈ Set.Icc (0:ℝ) 1, ∑ i, prob p i = 1
  moment : ∀ p ∈ Set.Icc (0:ℝ) 1,
    ∑ i, prob p i * g (next p i) = g p + variance p
  nonneg : ∀ p ∈ Set.Icc (0:ℝ) 1, 0 ≤ variance p
  central : ∀ p, 1/3 ≤ p → p ≤ 2/3 → 16*e/81 ≤ variance p

/-- Full finite-life subsolution, from the two inequalities for
normalized value in (126). -/
theorem lower (e a : ℝ) (he : 0 < e) (small : e ≤ 1)
    (ha : 0 ≤ a) (rare : a ≤ 1/8) (S : Signal I e) (U : ℕ → ℝ → ℝ)
    (base : ∀ n p, p ∈ Set.Icc (0:ℝ) 1 → 0 ≤ U n p)
    (value : ∀ n p, p ∈ Set.Icc (0:ℝ) 1 →
      2*p-1+(1-a)*(∑ i, S.prob p i*U n (S.next p i))+a*U n p ≤ U (n+1) p)
    (n : ℕ) : ∀ p ∈ Set.Icc (0:ℝ) 1, (n:ℝ)*g p-4/e ≤ U n p := by
  have h4 : 0 ≤ 4/e := by positivity
  induction n with
  | zero =>
    intro p hp
    rw [Nat.cast_zero, zero_mul]
    linarith only [base 0 p hp, h4]
  | succ n ih =>
    intro p hp
    have h0 := base (n+1) p hp
    have hn : 0 ≤ (n:ℝ) := by positivity
    rw [Nat.cast_succ]
    by_cases good : 0 < g p
    · by_cases old : 3 ≤ (n:ℝ)*e
      · have use := certificate p n e a (S.variance p) hp.1 good old hn
          rare (S.nonneg p hp) (S.central p) hp.2
        have avg : (n:ℝ)*(g p+S.variance p)-4/e ≤
            ∑ i, S.prob p i*U n (S.next p i) := by
          have cmp : (∑ i, S.prob p i*((n:ℝ)*g (S.next p i)-4/e)) ≤
              ∑ i, S.prob p i*U n (S.next p i) :=
            sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
              (ih _ (S.support p hp i)) (S.pos p hp i)
          simp only [mul_sub, mul_left_comm (S.prob p _) (n:ℝ), sum_sub_distrib,
            ← mul_sum, ← sum_mul, S.moment p hp, S.mass p hp, one_mul] at cmp
          exact cmp
        have h1 : 0 ≤ 1-a := by linarith
        linarith only [use, value n p hp, mul_le_mul_of_nonneg_left avg h1,
          mul_le_mul_of_nonneg_left (ih p hp) ha]
      · have age : (n:ℝ)+1 ≤ 4/e := by
          apply (le_div_iff₀ he).mpr
          linarith
        have top : g p ≤ 1 := by
          unfold g
          nlinarith [hp.1, hp.2]
        linarith only [h0, age, mul_le_mul_of_nonneg_left top (add_nonneg hn zero_le_one)]
    · linarith only [h0, h4, mul_nonpos_of_nonneg_of_nonpos
        (add_nonneg hn zero_le_one) (le_of_not_gt good)]

/-- A passive stretch leaves the same birth state. The active branch
in the comparison has mean -1/10 then 1/5 for each remaining stretch. -/
def lockedValue : ℕ → ℝ
  | 0 => 0
  | n+1 => max (lockedValue n) (-1/10+(n:ℝ)/5)

theorem locked (n : ℕ) : lockedValue n = max 0 ((n:ℝ)/5-3/10) := by
  induction n with
  | zero => norm_num [lockedValue]
  | succ n ih =>
    rw [lockedValue, ih, Nat.cast_succ, max_assoc,
      max_eq_right (show (n:ℝ)/5-3/10 ≤ -1/10+(n:ℝ)/5 by linarith)]
    congr 1
    ring

/-- The one-public-place failure, now counting rows rather than offers. -/
def neutralValue : ℕ → ℝ
  | 0 => 0
  | n+1 => max (neutralValue n) (-1/2+(n:ℝ)/2)

theorem neutral (n : ℕ) : neutralValue n = max 0 (((n:ℝ)-2)/2) := by
  induction n with
  | zero => norm_num [neutralValue]
  | succ n ih =>
    rw [neutralValue, ih, Nat.cast_succ, max_assoc,
      max_eq_right (show ((n:ℝ)-2)/2 ≤ -1/2+(n:ℝ)/2 by linarith)]
    congr 1
    ring

/-- Excess over the passive benchmark when even the passive row
sometimes resolves the local bit, independently of the shared type. -/
def recurrentValue : ℕ → ℝ
  | 0 => 0
  | n+1 => max (recurrentValue n) (-7/20+(n:ℝ)/10)

theorem recurrent (n : ℕ) : recurrentValue n = max 0 ((n:ℝ)/10-9/20) := by
  induction n with
  | zero => norm_num [recurrentValue]
  | succ n ih =>
    rw [recurrentValue, ih, Nat.cast_succ, max_assoc,
      max_eq_right (show (n:ℝ)/10-9/20 ≤ -7/20+(n:ℝ)/10 by linarith)]
    congr 1
    ring

theorem constants :
    g (2/5)-4/400 = 1/40 ∧
    100*(1:ℝ)/8000000*400 = 1/200 ∧
    (1:ℝ)/40-1/200 = 1/50 ∧
    -(1:ℝ)/2+2/5 = -1/10 := by norm_num [g]

end
end RecurringOffers
