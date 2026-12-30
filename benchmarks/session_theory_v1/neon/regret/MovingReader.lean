import SmallMemoryPay

/-!
Expected maxima at successive information sets and two comparisons at
the read. All quantities used by the course bound are accounting values.
-/
namespace MovingReader
open Finset
noncomputable section

/-- On one coarser cell the picked fine score of the coarse winner
averages to the coarse maximum. The excess is a sum of regrets. -/
theorem merge {I : Type*} [Fintype I] (w best picked : I → ℝ)
    (coarse : ℝ) (law : ∑ i, w i * picked i = coarse)
    (pos : ∀ i, 0 ≤ w i) (wins : ∀ i, picked i ≤ best i) :
    (∑ i, w i * best i) - coarse = ∑ i, w i * (best i - picked i) ∧
    0 ≤ (∑ i, w i * best i) - coarse := by
  have h : (∑ i, w i * best i) - coarse = ∑ i, w i * (best i - picked i) := by
    simp only [mul_sub, sum_sub_distrib, law]
  exact ⟨h, h.symm ▸ sum_nonneg fun i _ =>
    mul_nonneg (pos i) (sub_nonneg.mpr (wins i))⟩

/-- Each argument after 'paidGap' is a difference between two actions,
the best judged one minus the executed one. -/
theorem read_gap (paidGap actual fitted used hErr fErr scaleErr : ℝ)
    (continuation : paidGap - actual ≤ hErr)
    (fact : actual - fitted ≤ fErr)
    (scale : fitted - used ≤ scaleErr) (greedy : used ≤ 0) :
    paidGap ≤ hErr + fErr + scaleErr := by linarith

/-- full, extra, small and judged are expectations of the corresponding
maxima. actual is the expectation of the full score of the chosen act. -/
theorem course (rate : ℝ)
    (H paid full extra small judged actual hErr fErr scaleErr : ℕ → ℝ)
    (n : ℕ)
    (opt : ∀ i < n, full i = rate + H i)
    (use : ∀ i < n, actual i = paid i + H (i+1))
    (reader : ∀ i < n, judged i - actual i ≤ hErr i + fErr i + scaleErr i) :
    n * rate + H 0 - ((∑ i ∈ range n, paid i) + H n) ≤
      ∑ i ∈ range n, ((full i-extra i) + (extra i-small i+scaleErr i) +
                      fErr i + hErr i + (small i-judged i)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun i hi => opt i (Nat.lt_succ_of_lt hi))
      (fun i hi => use i (Nat.lt_succ_of_lt hi))
      (fun i hi => reader i (Nat.lt_succ_of_lt hi))
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ]
    have hn := Nat.lt_succ_self n
    linarith only [prev, opt n hn, use n hn, reader n hn]

/-- A continuation difference cannot increase the span of a score
error. Only two actions are needed, even on an infinite action set. -/
theorem contrast (a b lo hi : ℝ) (ha : a ≤ hi) (hb : lo ≤ b) :
    a - b ≤ hi - lo := sub_le_sub ha hb

/-- A scalar frame supplies a correct coefficient on the paid row.
After an untransported reversal it gives the wrong read at both places. -/
theorem frame (m x : ℝ) (hm : m*m = 1) :
    m*(m*x) = x ∧ m*((-m)*x) = -x ∧
    (m*(m*(1/2)) - m*(m*(-1/2)) = 1) ∧
    (m*((-m)*(1/2)) - m*((-m)*(-1/2)) = -1) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [← mul_assoc, hm] <;> ring

/-- If both coordinate derivatives are integrated along lines, a
triangular dependence forces a nonzero rectangle integral. -/
theorem no_rectangle (P00 P10 P01 P11 f g coupling : ℝ)
    (x0 : P10-P00 = f) (x1 : P11-P01 = f)
    (y0 : P01-P00 = g) (y1 : P11-P10 = g+coupling) :
    coupling = 0 := by linarith

/-- The two horizontal integrals of a scalar mean write with y=0
and precisions 1 and 2 differ. Vertical integrals agree. -/
theorem scalar_rectangle (P00 P10 P01 P11 u v : ℝ)
    (x0 : P10-P00 = -u/4) (x1 : P11-P01 = -u/6)
    (y0 : P01-P00 = v) (y1 : P11-P10 = v) :
    u = 0 := by linarith

/-- With a fixed linear transform of the two increments,
two values of the mean already kill its first column. -/
theorem scalar_curl (u w : ℝ)
    (at_zero : u * (0:ℝ)/4 = -w/2)
    (at_one : u * (1:ℝ)/4 = -w/2) :
    u = 0 ∧ w = 0 := by constructor <;> linarith

/-- The active increment through the two observed arguments in 355
has this quadratic cost in its free parameter. -/
theorem active_cost (a b c : ℝ) (hi : a+b = 0)
    (fresh : 2/5*a + 6/25*c = -6/25) :
    a^2 + b^2 + c^2 = 18/43 + 43/9*(a+15/43)^2 := by
  have hb : b = -a := by linarith
  have hc : c = -1-5/3*a := by linarith
  rw [hb,hc]
  ring

theorem negative_variance :
    (21:ℝ)/100 + (-15/43 + 15/43*(3/10) - 18/43*(21/100)) < 0 := by
  norm_num

/-- Three phases of the ring. At phase one the reverse score ties
the forward score and the reverse landing repeats phase one. -/
theorem ring_backup :
    max (0:ℝ) (-1+0) = 0 ∧ max (0:ℝ) (-1+1) = 0 ∧
    max (1:ℝ) (-1+0) = 1 ∧ (-1:ℝ)+1 = 0 := by
  norm_num [max_def]

end
end MovingReader
