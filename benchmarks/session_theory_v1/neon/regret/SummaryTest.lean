import MergeCharge

/-!
# Which differences between states may a critic forget?

The full state includes the weights. Its transition includes their actual write.
Index k means there are k more turns *after* the current one. A summary may
depend on the time left. F is any reference value, for example that of a
held rule. It need not factor through the summary.

We use the dual definition of total variation on the next summary. A bound δ
means every function of that summary with span at most B changes in expectation
by at most δ B. This lets the summary type itself be infinite.
-/

open Finset
namespace SummaryTest
noncomputable section

structure Kernel (S A : Type*) [Fintype S] where
  reward : ℕ → S → A → ℝ
  p : ℕ → S → A → S → ℝ
  nn : ∀ k s a t, 0 ≤ p k s a t
  mass : ∀ k s a, ∑ t, p k s a t = 1

variable {S A K : Type*} [Fintype S] (M : Kernel S A)

def Kernel.next (k : ℕ) (s : S) (a : A) (f : S → ℝ) :=
  ∑ t, M.p k s a t * f t

def TV (κ : S → K) (k : ℕ) (s t : S) (a : A) (δ : ℝ) : Prop :=
  ∀ (f : S → ℝ) (B : ℝ), (∀ u v, κ u = κ v → f u = f v) →
    (∀ u v, f u - f v ≤ B) → M.next k s a f - M.next k t a f ≤ δ * B

lemma next_bound {κ : S → K} {k : ℕ} {s t : S} {a : A} {δ B D : ℝ}
    (htv : TV M κ k s t a δ) (f : S → ℝ) (hb : ∀ i j, f i - f j ≤ B)
    (hd : ∀ i j, κ i = κ j → f i - f j ≤ D) :
    M.next k s a f - M.next k t a f ≤ D + δ * B := by
  classical
  have ex (i : S) : ∃ j, κ j = κ i ∧ ∀ l, κ l = κ i → f j ≤ f l := by
    obtain ⟨j, hj, h⟩ := exists_min_image (univ.filter (fun j => κ j = κ i)) f
      ⟨i, by simp⟩
    exact ⟨j, (mem_filter.mp hj).2, fun l hl => h l (by simp [hl])⟩
  choose rep key low using ex
  have tv := htv (f ∘ rep) B
    (fun i j h => le_antisymm (low i _ ((key j).trans h.symm)) (low j _ ((key i).trans h)))
    (fun _ _ => hb _ _)
  have aux (x : S) : M.next k x a (f ∘ rep) ≤ M.next k x a f ∧
      M.next k x a f - M.next k x a (f ∘ rep) ≤ D := by
    constructor
    · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (low i i rfl) (M.nn ..)
    · unfold Kernel.next
      rw [← sum_sub_distrib]
      calc
        _ ≤ ∑ i, M.p k x a i * D := sum_le_sum fun i _ => by
          rw [← mul_sub]
          exact mul_le_mul_of_nonneg_left (hd i _ (key i).symm) (M.nn ..)
        _ = D := by rw [← sum_mul, M.mass, one_mul]
  linarith [(aux s).2, (aux t).1]

variable [Fintype A] [Nonempty A]

def Kernel.V (M : Kernel S A) : ℕ → S → ℝ
  | 0, _ => 0
  | k + 1, s => univ.sup' univ_nonempty fun a => M.reward k s a + M.next k s a (M.V k)

def Kernel.Q (k : ℕ) (s : S) (a : A) := M.reward k s a + M.next k s a (M.V k)

lemma Kernel.best (k : ℕ) (s : S) :
    M.V (k+1) s = univ.sup' univ_nonempty (M.Q k s) := by rw [Kernel.V]; rfl

lemma Kernel.le_best (k : ℕ) (s : S) (a : A) : M.Q k s a ≤ M.V (k+1) s := by
  rw [M.best]
  exact le_sup' _ (mem_univ a)

variable (F : ℕ → S → ℝ)

def surprise (k : ℕ) (s : S) (a : A) := M.reward k s a + M.next k s a (F k) - F (k+1) s

lemma split (k : ℕ) (s : S) (a : A) :
    M.Q k s a - F (k+1) s = surprise M F k s a + M.next k s a (M.V k - F k) := by
  simp only [Kernel.Q, surprise, Kernel.next, Pi.sub_apply, mul_sub, sum_sub_distrib]
  ring

/-- All three hypotheses concern one turn. B bounds the span of the remaining
advantage over the reference. It need not bound either value separately. -/
structure Test (κ : ℕ → S → K) (ε δ B : ℕ → ℝ) : Prop where
  terminal : ∀ s, F 0 s = 0
  immediate : ∀ k s t a, κ (k+1) s = κ (k+1) t →
    surprise M F k s a - surprise M F k t a ≤ ε k
  future : ∀ k s t a, κ (k+1) s = κ (k+1) t → TV M (κ k) k s t a (δ k)
  span : ∀ k s t, (M.V k - F k) s - (M.V k - F k) t ≤ B k

def budget (ε δ B : ℕ → ℝ) (h : ℕ) := ∑ j ∈ range h, (ε j + δ j * B j)

variable {M F} {κ : ℕ → S → K} {ε δ B : ℕ → ℝ}

lemma Test.action (T : Test M F κ ε δ B) {k : ℕ} {s t : S}
    (h : κ (k+1) s = κ (k+1) t) (a : A)
    (prev : ∀ i j, κ k i = κ k j →
      (M.V k - F k) i - (M.V k - F k) j ≤ budget ε δ B k) :
    (M.Q k s a - F (k+1) s) - (M.Q k t a - F (k+1) t) ≤ budget ε δ B (k+1) := by
  rw [split, split, budget, sum_range_succ]
  have hnext := next_bound M (T.future k s t a h) _ (T.span k) prev
  unfold budget at hnext
  linarith [T.immediate k s t a h]

theorem Test.value (T : Test M F κ ε δ B) :
    ∀ k i j, κ k i = κ k j → (M.V k - F k) i - (M.V k - F k) j ≤ budget ε δ B k
  | 0, i, j, _ => by simp [Kernel.V, T.terminal, budget]
  | k+1, i, j, h => by
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty (M.Q k i)
    rw [Pi.sub_apply, Pi.sub_apply, M.best k i, ha]
    linarith [T.action h a (T.value k), M.le_best k j a]

theorem Test.contrast (T : Test M F κ ε δ B) {k : ℕ} {s t : S}
    (h : κ (k+1) s = κ (k+1) t) (a b : A) :
    |(M.Q k s a - M.Q k s b) - (M.Q k t a - M.Q k t b)| ≤ 2 * budget ε δ B (k+1) := by
  rw [abs_le]
  constructor
  · linarith [T.action h.symm a (T.value k), T.action h b (T.value k)]
  · linarith [T.action h a (T.value k), T.action h.symm b (T.value k)]

theorem Test.exact (T : Test M F κ (fun _ => 0) (fun _ => 0) B) {k : ℕ} {s t : S}
    (h : κ (k+1) s = κ (k+1) t) (a b : A) :
    M.Q k s a - M.Q k s b = M.Q k t a - M.Q k t b := by
  simpa [budget, sub_eq_zero] using T.contrast h a b

#print axioms Test.contrast
#print axioms Test.exact

/-! The lower bound uses the state distribution under the decisions being
assessed. Changing an earlier decision can change all later class masses. -/

section Walk
variable [Fintype K] [DecidableEq K]
  (M : Kernel S A) (κ : ℕ → S → K) (π : ℕ → K → A)

def advance (k : ℕ) (μ : S → ℝ) (t : S) :=
  ∑ s, μ s * M.p k s (π k (κ (k+1) s)) t

/-- Sum a charge over the induced occupancies, beginning with distribution μ. -/
def walk (charge : ℕ → (S → ℝ) → ℝ) : ℕ → (S → ℝ) → ℝ
  | 0, _ => 0
  | k+1, μ => charge k μ + walk charge k (advance M κ π k μ)

def pay (k : ℕ) (μ : S → ℝ) :=
  ∑ s, μ s * M.reward k s (π k (κ (k+1) s))

def merged (k : ℕ) (μ : S → ℝ) := MergeCharge.cost μ (κ (k+1)) (M.Q k)

/-- This also holds for unnormalized nonnegative state masses. -/
theorem loss_ge_merges : ∀ h μ, walk M κ π (merged M κ) h μ ≤
    (∑ s, μ s * M.V h s) - walk M κ π (pay M κ π) h μ
  | 0, μ => by simp [walk, Kernel.V]
  | k+1, μ => by
    have one := MergeCharge.lower μ (κ (k+1)) (M.Q k) (π k)
    have hs : (∑ s, μ s * (MergeCharge.best (M.Q k) s -
        M.Q k s (π k (κ (k+1) s)))) =
        (∑ s, μ s * M.V (k+1) s) - pay M κ π k μ -
        ∑ t, advance M κ π k μ t * M.V k t := by
      simp only [MergeCharge.best, M.best, Kernel.Q, Kernel.next, advance, pay,
        mul_sub, mul_add, sum_sub_distrib, sum_add_distrib, sum_mul, mul_sum, mul_assoc]
      rw [sub_add_eq_sub_sub, sum_comm (f := fun s t =>
        μ s * (M.p k s (π k (κ (k+1) s)) t * M.V k t))]
    rw [hs] at one
    rw [walk, walk]
    unfold merged
    have ih := loss_ge_merges k (advance M κ π k μ)
    unfold merged at ih
    linarith

#print axioms loss_ge_merges
end Walk

end
end SummaryTest
