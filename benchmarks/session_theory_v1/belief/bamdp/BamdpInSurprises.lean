import BamdpWorthOfLearning

/-!
# A course told in surprises is a line in the weights, learning and all

What ties the worth of weights the agent never had to those it had? The idea is Astra's, for one unknown arm; here it is for a whole KDA memory `(m, P)`.

Pay at key `f` is `m · f` in the mean, and what comes is that and a surprise, `z` times its foreseen width, `z` with one law whatever the weights are, as in the normal case. Let a course be told by surprises: `σ h` is the key it goes to after the surprises `h`. It may stop, turn back, or go elsewhere on bad news, so it learns.

* `line`: by the agent's own forecast such a course brings `m · keys + extra`. `keys` is the mean sum of the keys it goes through and hangs on neither `m` nor `P`. `extra`, what it gains by heeding news, hangs on `P` and not on `m`.
* `elsewhere`: so its worth at one readout gives its worth at every other, by its keys alone.
* `pays_iff`: where it goes to one key or rests, it beats resting just when the mean pay at that key is above `- extra / turns there`. How far behind a course may be and still be worth a try is one number for each sureness and turns left.
* `heeds_nothing`: a course that takes no heed of news has no `extra`.

**Reading.** The value is the greatest of these lines over all courses told in surprises. So it bends up in `m`, and any list of them gives a value that is never too high. `σ` and the law of `z` are the agent's own, so `keys` needs no life to be known. It corrects what I had said of `BamdpWorthOfSwitching`: courses that learn are lines in the readout too, if told so.

By hand, by Astra, and in my simulation: one arm half a unit behind, noise 100, 400 turns. Go on after 5, 15 and 40 more tries only if the mean rose over them. That brings 7.9, where one look ahead says never try; the best agent has 23.8.

## Limits

* The keys to come may hang on the surprises, not on the weights. With moves not known, where the body lands hangs on `m` too, and then the course is no line. This is the largest gap.
* The mean is by the agent's own forecast, over the bodies it thinks there may be. In one body the surprises don't have that law unless its weights are the ones held, so a life there reads other `keys`.
* It says nothing of a course never gone, but for what the memory itself foresees of it.
* The law of `z` is the same at every turn: known noise, normal belief.
-/

namespace BamdpInSurprises

open Finset Matrix BamdpWorthOfLearning

variable {k O : Type*} [Fintype k] [Fintype O]

/-- What a course brings by the agent's own forecast. `p`, `z` the law of a surprise; `h` those so far. -/
noncomputable def brings (v : ℝ) (p z : O → ℝ) (σ : List O → k → ℝ) :
    ℕ → List O → (k → ℝ) → Matrix k k ℝ → ℝ
  | 0, _, _, _ => 0
  | n + 1, h, m, P => m ⬝ᵥ σ h + ∑ o, p o *
      brings v p z σ n (o :: h) (write v P (σ h) m (z o * √(width v P (σ h)))) (left v P (σ h))

/-- The mean sum of the keys it goes through. -/
def keys (p : O → ℝ) (σ : List O → k → ℝ) : ℕ → List O → k → ℝ
  | 0, _ => 0
  | n + 1, h => σ h + ∑ o, p o • keys p σ n (o :: h)

/-- What it gains by heeding news. -/
noncomputable def extra (v : ℝ) (p z : O → ℝ) (σ : List O → k → ℝ) :
    ℕ → List O → Matrix k k ℝ → ℝ
  | 0, _, _ => 0
  | n + 1, h, P => ∑ o, p o * (z o * √(width v P (σ h)) / width v P (σ h)
      * ((P *ᵥ σ h) ⬝ᵥ keys p σ n (o :: h)) + extra v p z σ n (o :: h) (left v P (σ h)))

variable {v : ℝ} {p z : O → ℝ}

/-- **A course told in surprises is a line in the readout.** -/
theorem line (σ : List O → k → ℝ) (n : ℕ) :
    ∀ h m P, brings v p z σ n h m P = m ⬝ᵥ keys p σ n h + extra v p z σ n h P := by
  induction n with
  | zero => intro h m P; simp [brings, keys, extra]
  | succ n ih =>
    intro h m P
    have e : ∀ o, p o * brings v p z σ n (o :: h)
          (write v P (σ h) m (z o * √(width v P (σ h)))) (left v P (σ h))
        = p o * (m ⬝ᵥ keys p σ n (o :: h))
          + p o * (z o * √(width v P (σ h)) / width v P (σ h)
            * ((P *ᵥ σ h) ⬝ᵥ keys p σ n (o :: h)) + extra v p z σ n (o :: h) (left v P (σ h))) := by
      intro o
      rw [ih, write, add_dotProduct, smul_dotProduct, smul_eq_mul]
      ring
    simp_rw [brings, e, sum_add_distrib, keys, extra, dotProduct_add, dotProduct_sum,
      dotProduct_smul, smul_eq_mul]
    ring

/-- **What it is worth at one readout tells what it is worth at any other.** -/
theorem elsewhere (σ : List O → k → ℝ) (n : ℕ) (h : List O) (m m' : k → ℝ)
    (P : Matrix k k ℝ) :
    brings v p z σ n h m' P = brings v p z σ n h m P + (m' - m) ⬝ᵥ keys p σ n h := by
  rw [line, line, sub_dotProduct]; ring

/-- **How far behind may a course be and still be worth a try?** `τ` is the mean number of turns at `f`. -/
theorem pays_iff (σ : List O → k → ℝ) (n : ℕ) (h : List O) (m : k → ℝ)
    (P : Matrix k k ℝ) {τ : ℝ} {f : k → ℝ} (hk : keys p σ n h = τ • f) (hτ : 0 < τ) :
    0 < brings v p z σ n h m P ↔ -(extra v p z σ n h P / τ) < m ⬝ᵥ f := by
  have e : brings v p z σ n h m P = τ * (m ⬝ᵥ f - -(extra v p z σ n h P / τ)) := by
    rw [line, hk, dotProduct_smul, smul_eq_mul]
    field_simp
    ring
  rw [e, mul_pos_iff_of_pos_left hτ, sub_pos]

/-- **Who heeds no news gains nothing by it.** -/
theorem heeds_nothing (h1 : ∑ o, p o = 1) (h0 : ∑ o, p o * z o = 0) (f : ℕ → k → ℝ) (n : ℕ) :
    ∀ h P, extra v p z (fun h => f h.length) n h P = 0 := by
  have same : ∀ n (h h' : List O), h.length = h'.length →
      keys p (fun h => f h.length) n h = keys p (fun h => f h.length) n h' := by
    intro n
    induction n with
    | zero => intro h h' _; rfl
    | succ n ih =>
      intro h h' e
      simp only [keys, e]
      congr 1
      exact sum_congr rfl fun o _ => by rw [ih (o :: h) (o :: h') (by simp [e])]
  induction n with
  | zero => intro h P; rfl
  | succ n ih =>
    intro h P
    rcases isEmpty_or_nonempty O with hO | ⟨⟨o₀⟩⟩
    · simp at h1
    · simp only [extra, ih, add_zero]
      have e : ∀ o, p o * (z o * √(width v P (f h.length)) / width v P (f h.length)
            * ((P *ᵥ f h.length) ⬝ᵥ keys p (fun h => f h.length) n (o :: h)))
          = p o * z o * (√(width v P (f h.length)) / width v P (f h.length)
            * ((P *ᵥ f h.length) ⬝ᵥ keys p (fun h => f h.length) n (o₀ :: h))) := by
        intro o
        rw [same n (o :: h) (o₀ :: h) (by simp)]
        ring
      simp_rw [e, ← sum_mul, h0, zero_mul]

end BamdpInSurprises

#print axioms BamdpInSurprises.line
#print axioms BamdpInSurprises.elsewhere
#print axioms BamdpInSurprises.pays_iff
#print axioms BamdpInSurprises.heeds_nothing
