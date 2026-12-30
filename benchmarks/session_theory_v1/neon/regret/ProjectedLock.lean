import SmallMemoryPay

/-! An off-center mean can fall too quickly to let its variance learn.
    m denotes absolute mean. The sign is preserved in the local box. -/
namespace ProjectedLock
noncomputable section

def bill (m v b : ℝ) := m + |v-b|

/-- For predicted chance q above truth t, both mean multipliers can
    be positive while the expected absolute mean contracts. -/
theorem step (m v b q t h C v₁ v₀ : ℝ)
    (hm : 0 ≤ m) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (gap : C * m ≤ h * (q-t))
    (d₁ : |v₁-v| ≤ C*m^2) (d₀ : |v₀-v| ≤ C*m^2) :
    t * bill (m*(1+h*(1-q))) v₁ b +
      (1-t) * bill (m*(1-h*q)) v₀ b ≤ bill m v b := by
  have aux (w : ℝ) (hw : |w-v| ≤ C*m^2) : |w-b| ≤ C*m^2 + |v-b| := by
    calc
      _ = |(w-v)+(v-b)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add_left hw _)
  unfold bill
  linarith only [mul_le_mul_of_nonneg_left (aux v₁ d₁) ht,
    mul_le_mul_of_nonneg_left (aux v₀ d₀) (sub_nonneg.mpr ht'),
    mul_le_mul_of_nonneg_left gap hm]

variable {S : Type*}

/-- e is the probability of exit by n. Both children of a stopped
    node can be taken equal to that node. -/
theorem exit_bound (t rad : ℝ) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (J : S → ℝ) (f g : S → S) (e : ℕ → S → ℝ)
    (init : ∀ s, rad * e 0 s ≤ J s)
    (law : ∀ n s, e (n+1) s = t * e n (f s) + (1-t) * e n (g s))
    (drift : ∀ s, t * J (f s) + (1-t) * J (g s) ≤ J s)
    (n : ℕ) (s : S) : rad * e n s ≤ J s := by
  induction n generalizing s with
  | zero => exact init s
  | succ n ih =>
    rw [law]
    linarith only [mul_le_mul_of_nonneg_left (ih (f s)) ht,
      mul_le_mul_of_nonneg_left (ih (g s)) (sub_nonneg.mpr ht'), drift s]

end
end ProjectedLock
#print axioms ProjectedLock.step
#print axioms ProjectedLock.exit_bound
