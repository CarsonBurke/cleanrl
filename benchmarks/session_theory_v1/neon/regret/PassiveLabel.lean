import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Tactic

/-!
# One unknown sign across many resets

A sign J is fixed at birth. Conditional on J, independent resets have
signals Y,H₀,H₁ with mass (1 + Y(ρJ H₀ + b H₁))/8. The first command x
pays −x²/2, then a label Y is observed. After a blank, command u pays
u(H₀+xH₁)−u²/2. The last observation reveals both H's regardless of the
commands. Thus comparing commands within a reset leaves future evidence
unchanged. Without this last premise the argument does not apply.

Write m for the current conditional mean of J. Before the next reset
the statistic R=Y H₁ has law (1+bR)/2 independent of J. Given R, the
other statistic A=Y H₀ is a sign of mean J t, with t=ρ/(1+bR).
The update below uses only outcomes of the actual reset. No information
reward appears in the program. Entropy bounds the *cost* of learning.
-/

namespace PassiveLabel
noncomputable section
open Set Real

/-- Mean of a function of the signs H₀,H₁ given Y=y and the past. -/
def average (p b y : ℝ) (f : ℝ → ℝ → ℝ) : ℝ :=
  ((1+y*(p+b))*f 1 1 + (1+y*(p-b))*f 1 (-1)
   + (1+y*(-p+b))*f (-1) 1 + (1+y*(-p-b))*f (-1) (-1)) / 4

theorem mass (p b y : ℝ) : average p b y (fun _ _ => 1) = 1 := by
  unfold average
  ring

theorem sign_means (p b y : ℝ) :
    average p b y (fun a _ => a) = y*p ∧ average p b y (fun _ a => a) = y*b := by
  unfold average
  constructor <;> ring

def value (p b x : ℝ) := -x^2/2 + (p+b*x)^2/2

theorem last_square (p b x u y : ℝ) (hy : y^2 = 1) :
    -x^2/2 + average p b y (fun h k => u*(h+x*k)-u^2/2) =
      value p b x - (u-y*(p+b*x))^2/2 := by
  unfold average value
  linear_combination (p+b*x)^2/2 * hy

def first (p b : ℝ) := p*b/(1-b^2)
def rate (p b : ℝ) := p^2/(2*(1-b^2))

theorem first_square (p b x : ℝ) (hb : b^2 < 1) :
    value p b x = rate p b - (1-b^2)*(x-first p b)^2/2 := by
  have h := sub_ne_zero.mpr hb.ne'
  unfold value rate first
  field_simp
  ring

theorem issued_in_box {ρ b m y : ℝ} (hρ : 0 < ρ) (hb : 0 < b) (h : ρ+b < 1)
    (hm : |m| ≤ 1) (hy : |y| = 1) :
    |first (ρ*m) b| < 1 ∧ |y*(ρ*m+b*first (ρ*m) b)| < 1 := by
  have small : b^2 < 1 := by nlinarith
  have p : |ρ*m| ≤ ρ := by
    rw [abs_mul, abs_of_pos hρ]
    exact mul_le_of_le_one_right hρ.le hm
  have q : |first (ρ*m) b| < 1 := by
    unfold first
    rw [abs_div, abs_mul, abs_of_pos hb, abs_of_pos (by linarith : 0 < 1-b^2),
        div_lt_iff₀ (by linarith)]
    nlinarith [mul_le_mul_of_nonneg_right p hb.le]
  refine ⟨q, ?_⟩
  rw [abs_mul, hy, one_mul]
  refine lt_of_le_of_lt (abs_add_le _ _) ?_
  rw [abs_mul b, abs_of_pos hb]
  nlinarith

theorem supplied (ρ b m : ℝ) (hb : b^2 < 1) :
    rate ρ b - value (ρ*m) b (first (ρ*m) b) = rate ρ b * (1 - m^2) := by
  rw [first_square _ _ _ hb, sub_self]
  unfold rate
  ring

/-- Even giving the hidden sign back for the last command, a common
first command on opposite contexts has positive mean loss. -/
theorem merge (ρ b x : ℝ) :
    rate ρ b - (value ρ b x + value (-ρ) b x)/2 =
      rate ρ b - ρ^2/2 + (1-b^2)*x^2/2 := by
  unfold value
  ring

theorem example_loss (x : ℝ) :
    rate (1/3) (1/3) - (value (1/3) (1/3) x + value (-(1/3)) (1/3) x)/2 =
      1/144 + 4/9*x^2 := by
  rw [merge]
  unfold rate
  ring

/-- Binary entropy expressed in the mean coordinate. -/
def bit (m : ℝ) : ℝ := (1+m)/2
def entropy (m : ℝ) : ℝ := binEntropy (bit m)

lemma entropy_even (m : ℝ) : entropy (-m) = entropy m := by
  unfold entropy
  rw [show bit (-m) = 1-bit m by unfold bit; ring, binEntropy_one_sub]

lemma entropy_nonneg {m : ℝ} (hm : |m| ≤ 1) : 0 ≤ entropy m := by
  apply binEntropy_nonneg
  all_goals unfold bit; linarith [(abs_le.mp hm).1, (abs_le.mp hm).2]

private def der (m : ℝ) : ℝ := log (bit (-m)) - log (bit m) + 2*m

private lemma der_diff {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1) :
    HasDerivAt der (2 - 1/(1-x) - 1/(1+x)) x := by
  have h₁ : bit (-x) ≠ 0 := by unfold bit; linarith [hx.2]
  have h₂ : bit x ≠ 0 := by unfold bit; linarith [hx.1]
  have p := (hasDerivAt_id' x).const_add (1:ℝ)
  have q := (hasDerivAt_id' x).neg.const_add (1:ℝ)
  unfold der bit
  convert (((q.div_const 2).log h₁).sub ((p.div_const 2).log h₂)).add
    ((hasDerivAt_id' x).const_mul 2) using 1
  have hx₁ : 1 - x ≠ 0 := by linarith [hx.2]
  have hx₂ : 1 + x ≠ 0 := by linarith [hx.1]
  simp only [Pi.neg_apply, ← sub_eq_add_neg]
  field_simp
  ring

private lemma der_nonpos {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1) : der x ≤ 0 := by
  have h : AntitoneOn der (Ico (0:ℝ) 1) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ico 0 1)
    · exact fun _ hz => (der_diff hz).continuousAt.continuousWithinAt
    · exact fun _ hz => (der_diff (interior_subset hz)).differentiableAt.differentiableWithinAt
    · intro z hz
      have hz' : z ∈ Ico (0:ℝ) 1 := interior_subset hz
      rw [(der_diff hz').deriv]
      have a : 0 < 1-z := by linarith [hz'.2]
      have b : 0 < 1+z := by linarith [hz'.1]
      field_simp
      nlinarith [sq_nonneg z]
  simpa [der] using h (left_mem_Ico.mpr zero_lt_one) hx hx.1

private lemma entropy_deriv {x : ℝ} (hx : x ∈ Ico (0:ℝ) 1) :
    HasDerivAt (fun z => entropy z + z^2/2) (der x/2) x := by
  have a : bit x ≠ 0 := by unfold bit; linarith [hx.1]
  have b : bit x ≠ 1 := by unfold bit; linarith [hx.2]
  have p : HasDerivAt bit (1/2) x := ((hasDerivAt_id' x).const_add (1:ℝ)).div_const 2
  convert ((hasDerivAt_binEntropy a b).comp x p).add
    (((hasDerivAt_id' x).pow 2).div_const 2) using 1
  · rfl
  unfold der
  rw [show 1 - bit x = bit (-x) by unfold bit; ring]
  ring

/-- Lower bound on the entropy decrease from one sign channel. -/
theorem channel_gap {m t : ℝ} (hm : |m| ≤ 1) (ht : |t| < 1) :
    t^2/2*(1-m^2) ≤ entropy (m*t) - entropy t := by
  have mono : AntitoneOn (fun z => entropy z + z^2/2) (Ico (0:ℝ) 1) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ico 0 1)
    · exact fun _ hz => (entropy_deriv hz).continuousAt.continuousWithinAt
    · exact fun _ hz =>
        (entropy_deriv (interior_subset hz)).differentiableAt.differentiableWithinAt
    · intro z hz
      rw [(entropy_deriv (interior_subset hz)).deriv]
      exact div_nonpos_of_nonpos_of_nonneg (der_nonpos (interior_subset hz)) (by norm_num)
  have h (z : ℝ) : entropy |z| = entropy z := by
    rcases le_total 0 z with hz | hz
    · rw [abs_of_nonneg hz]
    · rw [abs_of_nonpos hz, entropy_even]
  have le : |m*t| ≤ |t| := by
    rw [abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) hm
  have g := mono ⟨abs_nonneg _, lt_of_le_of_lt le ht⟩ ⟨abs_nonneg _, ht⟩ le
  simp only [h, sq_abs] at g
  linarith

/-- The conditional triple law factors into the fair label, R and A.
In either of the two R branches the denominator is strictly positive. -/
theorem observation (ρ b m y h k : ℝ) (pos : 0 < 1+b*(y*k)) :
    1/2 * bit (b*(y*k)) * bit ((y*h) * (ρ*m/(1+b*(y*k)))) =
      (1+y*(ρ*m*h+b*k))/8 := by
  unfold bit
  generalize hz : 1+b*(y*k) = z at pos ⊢
  rw [show 1+y*(ρ*m*h+b*k) = z+y*h*(ρ*m) by rw [← hz]; ring]
  field_simp
  ring

/-- Posterior mean after observing a positive sign in a channel of
strength t. A negative observation uses the same formula at -t. -/
def updated (m t : ℝ) := (m+t)/(1+m*t)

theorem bit_pos {x : ℝ} (hx : |x| < 1) : 0 < bit x := by
  unfold bit
  linarith [(abs_lt.mp hx).1]

private lemma prod_lt {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1) : |m*t| < 1 := by
  rw [abs_mul]
  exact lt_of_le_of_lt (mul_le_of_le_one_left (abs_nonneg _) hm.le) ht

theorem bayes {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1) :
    bit (updated m t) = bit m * bit t / bit (m*t) ∧
    bit (-(updated m t)) = bit (-m) * bit (-t) / bit (m*t) := by
  have pos := bit_pos (prod_lt hm ht)
  unfold bit at pos
  have h : 0 < 1+m*t := by linarith
  unfold updated bit
  constructor <;> field_simp <;> ring

theorem updated_lt {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1) : |updated m t| < 1 := by
  have pos := bit_pos (prod_lt hm ht)
  have a := (bayes hm ht).1.symm ▸
    div_pos (mul_pos (bit_pos hm) (bit_pos ht)) pos
  have b := (bayes hm ht).2.symm ▸
    div_pos (mul_pos (bit_pos (x := -m) (by rwa [abs_neg]))
      (bit_pos (x := -t) (by rwa [abs_neg]))) pos
  unfold bit at a b
  rw [abs_lt]
  constructor <;> linarith

def channel (m t : ℝ) (f : ℝ → ℝ) : ℝ :=
  bit (m*t) * f (updated m t) + bit (-(m*t)) * f (updated m (-t))

private def term (x : ℝ) := -x*log x

private lemma entropy_terms (m : ℝ) : entropy m = term (bit m) + term (bit (-m)) := by
  unfold entropy term binEntropy
  rw [show 1 - bit m = bit (-m) by unfold bit; ring]
  simp only [log_inv]
  ring

private lemma term_mul {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    term (p*q) = p * term q + q * term p := by
  unfold term
  rw [log_mul hp.ne' hq.ne']
  ring

private lemma join_terms {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1) :
    bit (m*t) * entropy (updated m t) =
      term (bit m * bit t) + term (bit (-m) * bit (-t)) - term (bit (m*t)) := by
  have pos := bit_pos (prod_lt hm ht)
  have a := mul_pos (bit_pos hm) (bit_pos ht)
  have b := mul_pos (bit_pos (x := -m) (by rwa [abs_neg]))
    (bit_pos (x := -t) (by rwa [abs_neg]))
  rw [entropy_terms, (bayes hm ht).1, (bayes hm ht).2]
  unfold term
  rw [log_div a.ne' pos.ne', log_div b.ne' pos.ne']
  set v := log (bit m * bit t)
  set w := log (bit (-m) * bit (-t))
  set z := log (bit (m*t))
  field_simp
  unfold bit
  ring

theorem information {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1) :
    entropy m - channel m t entropy = entropy (m*t) - entropy t := by
  have hn : |(-t)| < 1 := by rwa [abs_neg]
  have hm' : |(-m)| < 1 := by rwa [abs_neg]
  have j := join_terms hm hn
  rw [neg_neg, mul_neg] at j
  unfold channel
  rw [join_terms hm ht, j, entropy_terms m, entropy_terms (m*t), entropy_terms t,
    term_mul (bit_pos hm) (bit_pos ht), term_mul (bit_pos hm') (bit_pos hn),
    term_mul (bit_pos hm) (bit_pos hn), term_mul (bit_pos hm') (bit_pos ht)]
  unfold bit
  ring

/-- A reset consists of revealing R and observing the associated
binary channel. Commands are absent from this law. -/
def after (ρ b m : ℝ) (f : ℝ → ℝ) :=
  bit b * channel m (ρ/(1+b)) f + bit (-b) * channel m (ρ/(1-b)) f

private lemma strength {ρ b : ℝ} (hρ : 0 < ρ) (hb : 0 < b) (h : ρ+b < 1) :
    |ρ/(1+b)| < 1 ∧ |ρ/(1-b)| < 1 := by
  have g : 0 < 1 - b := by linarith
  constructor <;> rw [abs_of_pos (by positivity), div_lt_iff₀ (by positivity)] <;> linarith

theorem reset_bound {ρ b m : ℝ} (hρ : 0 < ρ) (hb : 0 < b) (h : ρ+b < 1)
    (hm : |m| < 1) :
    rate ρ b * (1 - m^2) + after ρ b m entropy ≤ entropy m := by
  obtain ⟨hp, hn⟩ := strength hρ hb h
  have cost {t : ℝ} (ht : |t| < 1) :
      t^2/2*(1-m^2) ≤ entropy m - channel m t entropy := by
    rw [information hm ht]
    exact channel_gap hm.le ht
  have h₁ : 0 < 1-b := by linarith
  have h₂ : 0 < 1+b := by linarith
  have weights : bit b + bit (-b) = 1 := by unfold bit; ring
  have mul : rate ρ b =
      bit b * ((ρ/(1+b))^2/2) + bit (-b) * ((ρ/(1-b))^2/2) := by
    unfold rate bit
    rw [show 1-b^2 = (1-b)*(1+b) by ring]
    field_simp
    ring
  have p := mul_le_mul_of_nonneg_left (cost hp) (show 0 ≤ bit b by unfold bit; linarith)
  have n := mul_le_mul_of_nonneg_left (cost hn) (show 0 ≤ bit (-b) by unfold bit; linarith)
  unfold after
  rw [mul]
  linarith only [p, n, congrArg (· * entropy m) weights]

/-- Expected loss to being told J at birth. The told agent still has
to wait for Y, and the two agents receive the same terminal evidence. -/
def loss (ρ b : ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n+1, m => rate ρ b - value (ρ*m) b (first (ρ*m) b) + after ρ b m (loss ρ b n)

private lemma channel_mono {m t : ℝ} (hm : |m| < 1) (ht : |t| < 1)
    {f g : ℝ → ℝ} (hfg : ∀ z, |z| < 1 → f z ≤ g z) :
    channel m t f ≤ channel m t g := by
  have prod := prod_lt hm ht
  apply add_le_add
  · exact mul_le_mul_of_nonneg_left (hfg _ (updated_lt hm ht)) (bit_pos prod).le
  · exact mul_le_mul_of_nonneg_left (hfg _ (updated_lt hm (by rwa [abs_neg])))
      (bit_pos (by rwa [abs_neg])).le

theorem loss_le_entropy {ρ b : ℝ} (hρ : 0 < ρ) (hb : 0 < b) (h : ρ+b < 1)
    (n : ℕ) (m : ℝ) (hm : |m| < 1) : loss ρ b n m ≤ entropy m := by
  induction n generalizing m with
  | zero => exact entropy_nonneg hm.le
  | succ n ih =>
    have small : b^2 < 1 := by nlinarith
    rw [loss, supplied _ _ _ small]
    refine le_trans (add_le_add le_rfl ?_) (reset_bound hρ hb h hm)
    obtain ⟨hp, hn⟩ := strength hρ hb h
    exact add_le_add
      (mul_le_mul_of_nonneg_left (channel_mono hm hp ih) (by unfold bit; linarith))
      (mul_le_mul_of_nonneg_left (channel_mono hm hn ih) (by unfold bit; linarith))

theorem any_length {ρ b : ℝ} (hρ : 0 < ρ) (hb : 0 < b) (h : ρ+b < 1)
    (n : ℕ) : loss ρ b n 0 ≤ log 2 :=
  le_trans (loss_le_entropy hρ hb h n 0 (by norm_num)) binEntropy_le_log_two

/-- At ρ=b=1/3 even the full-memory program loses at most log 2
to a J-told one. If every first command is identical in paired opposite
contexts, return J for free for every last command. The paired loss of
these first commands relative to the full learner still grows linearly.
Pairing is a premise about the read, not a restriction on the dynamics. -/
theorem merged_loss (n : ℕ) (x : ℕ → ℝ) :
    (n : ℝ)/144 - log 2 ≤
      (∑ i ∈ Finset.range n, (rate (1/3) (1/3) -
        (value (1/3) (1/3) (x i) + value (-(1/3)) (1/3) (x i))/2)) -
      loss (1/3) (1/3) n 0 := by
  apply sub_le_sub _ (any_length (by norm_num) (by norm_num) (by norm_num) n)
  rw [show (n : ℝ)/144 = ∑ _i ∈ Finset.range n, (1:ℝ)/144 by simp; ring]
  apply Finset.sum_le_sum
  intro i _
  rw [example_loss]
  exact le_add_of_nonneg_right (by positivity)

end
end PassiveLabel

#print axioms PassiveLabel.observation
#print axioms PassiveLabel.issued_in_box
#print axioms PassiveLabel.first_square
#print axioms PassiveLabel.last_square
#print axioms PassiveLabel.supplied
#print axioms PassiveLabel.example_loss
#print axioms PassiveLabel.channel_gap
#print axioms PassiveLabel.bayes
#print axioms PassiveLabel.information
#print axioms PassiveLabel.reset_bound
#print axioms PassiveLabel.any_length
#print axioms PassiveLabel.merged_loss
