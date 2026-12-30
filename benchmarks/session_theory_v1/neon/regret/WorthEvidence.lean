import SmallMemoryPay

/-! Exact cost algebra for a piecewise-affine score.
n is the number of first rows, l those assigned the left branch,
k the good final rows. p is prior precision in units of row precision. -/
namespace WorthEvidence
noncomputable section

def cost (w n l k p m : ℝ) :=
  p*(w-m)^2 + l*(w+1)^2 + (n-l)*w^2 + 4*k*w^2

theorem complete (w n l k p m : ℝ) :
    (p+n+4*k) * cost w n l k p m =
      ((p+n+4*k)*w - (p*m-l))^2 + (p+n+4*k)*(l+p*m^2) - (p*m-l)^2 := by
  unfold cost
  ring

theorem difference (n k p m : ℝ) :
    (p+n+4*k)*(n+p*m^2) - (p*m-n)^2 -
    ((p+n+4*k)*(p*m^2) - (p*m)^2) = n*(p + 4*k + 2*p*m) := by
  ring

theorem lock (w n p : ℝ) :
    cost w n n (n/8) p (-2/3) =
      n/3 + (p + 3*n/2)*(w+2/3)^2 := by
  unfold cost
  ring

theorem exact_hit (w : ℝ) (h : 1+w - max (1+2*w) 0 = 0) :
    w = -1 ∨ w = 0 := by
  rcases le_total (1+2*w) 0 with h1 | h1
  · rw [max_eq_right h1] at h
    exact Or.inl (by linarith)
  rw [max_eq_left h1] at h
  exact Or.inr (by linarith)

/-- The zero set of the two frequent rows in the second example. -/
theorem common (u v : ℝ) (h : v = max 0 u) (k : v = max 0 (2*u-1)) :
    (u ≤ 0 ∧ v = 0) ∨ (u = 1 ∧ v = 1) := by
  rcases le_total u 0 with hu | hu
  · exact Or.inl ⟨hu, h.trans (max_eq_left hu)⟩
  rw [max_eq_right hu] at h
  rcases le_total (2*u-1) 0 with hv | hv
  · rw [max_eq_left hv] at k
    exact Or.inl ⟨by linarith,k⟩
  rw [max_eq_right hv] at k
  exact Or.inr ⟨by linarith,by linarith⟩

theorem rotate (x y : ℝ) :
    ((x-y)^2 + (x+y)^2)/2 + ((2*x-y)^2+(x+2*y)^2)/10 =
      (3/2)*(x^2+y^2) := by ring

end
end WorthEvidence

#print axioms WorthEvidence.complete
#print axioms WorthEvidence.difference
#print axioms WorthEvidence.lock
#print axioms WorthEvidence.exact_hit
#print axioms WorthEvidence.common
#print axioms WorthEvidence.rotate
