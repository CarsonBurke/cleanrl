import BootstrappedLearnerError
import Mathlib.LinearAlgebra.Dual.Lemmas

/-!
# What a lived record settles about the best learner's path

`BootstrappedLearnerError` bounds the loss of a learner that acts on its own claims by its
inconsistencies along its own path and along the best learner's, which it does not see.
Suppose the inconsistency carries over between situations: it is `θ (φ k b)` for some unknown
linear `θ` and known features `φ`. Then

* the whole unseen part is `θ` of ONE vector, the summed features of the best learner's path;
* if that vector lies in the span of the lived features, consistency on the lived rows alone
  makes the learner lose nothing;
* if it does not, some `θ` agrees with every lived row and gives that vector any value. This is a
  statement on the record alone: a learner that acts on its claims stays on the same path only
  for some of these `θ` (`course_gap_eq`, Astra);
* within the span, the unseen part is at most the root sum of squares of the lived errors, times
  the size of the weights that make the vector out of the lived ones.

`mixture_le_of_lived_consistent` asks less: any mixture of courses whose mean feature sum lies in
the lived span earns no more than the learner (Astra).

The linear form is assumed, not derived. The best learner's path is not known to the learner.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret

/-! ## Records of finitely many rows -/

section Record

variable {V I : Type*} [AddCommGroup V] [Module ℝ V] [Fintype I]

/-- Outside the span, every value of the unseen part agrees with a faultless record. -/
theorem unseen_free_of_notMem (S : Set V) {g : V} (hg : g ∉ Submodule.span ℝ S) (c : ℝ) :
    ∃ θ : V →ₗ[ℝ] ℝ, (∀ v ∈ S, θ v = 0) ∧ θ g = c := by
  obtain ⟨f, hf, hmap⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hg inferInstance
  refine ⟨(c / f g) • f, fun v hv => ?_, ?_⟩
  · have : f v ∈ (Submodule.span ℝ S).map f :=
      Submodule.mem_map_of_mem (Submodule.subset_span hv)
    rw [hmap, Submodule.mem_bot] at this
    simp [this]
  · simp [div_mul_cancel₀ _ hf]

theorem unseen_zero_of_mem {S : Set V} {g : V} (hg : g ∈ Submodule.span ℝ S)
    (θ : V →ₗ[ℝ] ℝ) (h : ∀ v ∈ S, θ v = 0) : θ g = 0 := by
  have hle : Submodule.span ℝ S ≤ LinearMap.ker θ :=
    Submodule.span_le.mpr fun v hv => LinearMap.mem_ker.mpr (h v hv)
  exact LinearMap.mem_ker.mp (hle hg)

/-- A record settles the unseen part exactly when its features lie in the lived span. -/
theorem settled_iff_mem_span (S : Set V) (g : V) :
    (∀ θ : V →ₗ[ℝ] ℝ, (∀ v ∈ S, θ v = 0) → θ g = 0) ↔ g ∈ Submodule.span ℝ S := by
  refine ⟨fun h => ?_, fun hg θ h => unseen_zero_of_mem hg θ h⟩
  by_contra hg
  obtain ⟨θ, h0, h1⟩ := unseen_free_of_notMem S hg 1
  linarith [h θ h0]

/-- Within the span the unseen part is paid for by the lived errors and the weights used. -/
theorem unseen_sq_le (φ : I → V) (c : I → ℝ) (θ : V →ₗ[ℝ] ℝ) :
    (θ (∑ i, c i • φ i)) ^ 2 ≤ (∑ i, c i ^ 2) * ∑ i, (θ (φ i)) ^ 2 := by
  have : θ (∑ i, c i • φ i) = ∑ i, c i * θ (φ i) := by simp [map_sum]
  rw [this]
  exact sum_mul_sq_le_sq_mul_sq _ _ _

end Record

/-! ## The learner that is run -/

namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  {V : Type*} [AddCommGroup V] [Module ℝ V]

variable (M : EpisodicBayesModel Ω X O)

/-- Summed features of the situations policy `π` meets, in the mean. -/
noncomputable def featSum (π : Policy Ω X) (φ : ℕ → Belief Ω → V) : ℕ → Belief Ω → V
  | 0, _ => 0
  | L + 1, b => φ L b + ∑ o, M.obsProb b (π L b) o • featSum π φ L (M.post b (π L b) o)

/-- Situations policy `π` can meet from `b` with `L` episodes left. -/
noncomputable def Lived (π : Policy Ω X) : ℕ → Belief Ω → Set (ℕ × Belief Ω)
  | 0, _ => ∅
  | L + 1, b => {(L, b)} ∪
      ⋃ o ∈ {o : O | M.obsProb b (π L b) o ≠ 0}, Lived π L (M.post b (π L b) o)

lemma polSum_linear (π : Policy Ω X) (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.polSum π (fun k b' => θ (φ k b')) (fun _ => 0) L b = θ (M.featSum π φ L b)
  | 0, _ => by simp [polSum, featSum]
  | L + 1, b => by
      simp only [polSum, featSum, after, map_add, map_sum, map_smul, smul_eq_mul]
      simp_rw [polSum_linear π φ θ L]

/-- A policy's own summed features always lie in the span of what it can live. -/
lemma featSum_mem_span (π : Policy Ω X) (φ : ℕ → Belief Ω → V) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.featSum π φ L b ∈ Submodule.span ℝ ((fun s => φ s.1 s.2) '' M.Lived π L b)
  | 0, _ => Submodule.zero_mem _
  | L + 1, b => by
      refine Submodule.add_mem _ (Submodule.subset_span ⟨(L, b), by simp [Lived], rfl⟩) ?_
      refine Submodule.sum_mem _ fun o _ => ?_
      by_cases ho : M.obsProb b (π L b) o = 0
      · simp [ho]
      · refine Submodule.smul_mem _ _ (Submodule.span_mono (Set.image_mono ?_)
          (featSum_mem_span π φ L (M.post b (π L b) o)))
        intro s hs
        exact Or.inr (Set.mem_biUnion (show o ∈ {o : O | M.obsProb b (π L b) o ≠ 0} from ho) hs)

/-- With claims anchored at the end of life and inconsistencies `θ (φ k b)`, the loss is at most
`θ` of the difference between the two paths' summed features. -/
theorem loss_le_feature_gap (Ghat : ℕ → Belief Ω → ℝ) (π πstar : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (hstar : M.IsGreedyFor M.G πstar)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, Ghat 0 b = 0)
    (hslack : ∀ k b, M.T_boot Ghat k b - Ghat (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤ θ (M.featSum πstar φ L b - M.featSum π φ L b) := by
  have h := M.loss_le_bellman_defect Ghat π πstar hπ hstar L b
  have e1 : (fun k b' => M.T_boot Ghat k b' - Ghat (k + 1) b') = fun k b' => θ (φ k b') := by
    funext k b'; exact hslack k b'
  have e2 : (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') =
      fun k b' => (-θ) (φ k b') := by
    funext k b'; rw [LinearMap.neg_apply, ← hslack k b']; ring
  have e3 : (fun b' => -Ghat 0 b') = fun _ => 0 := by funext b'; simp [h0]
  have e4 : Ghat 0 = fun _ => 0 := funext h0
  rw [e1, e2, e3, e4, M.polSum_linear, M.polSum_linear] at h
  rw [map_sub]
  simpa [sub_eq_add_neg] using h

/-- **Consistency on the learner's own path is enough when the best path's summed features lie in
the span of it.** No single situation of the best path need have been lived. -/
theorem optimal_of_lived_consistent (Ghat : ℕ → Belief Ω → ℝ) (π πstar : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (hstar : M.IsGreedyFor M.G πstar)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, Ghat 0 b = 0)
    (hslack : ∀ k b, M.T_boot Ghat k b - Ghat (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω)
    (hlived : ∀ s ∈ M.Lived π L b, θ (φ s.1 s.2) = 0)
    (hspan : M.featSum πstar φ L b ∈
      Submodule.span ℝ ((fun s => φ s.1 s.2) '' M.Lived π L b)) :
    M.V_pol π L b = M.W L b := by
  have hS : ∀ v ∈ (fun s => φ s.1 s.2) '' M.Lived π L b, θ v = 0 := by
    rintro _ ⟨s, hs, rfl⟩; exact hlived s hs
  have h := M.loss_le_feature_gap Ghat π πstar hπ hstar φ θ h0 hslack L b
  rw [map_sub, unseen_zero_of_mem hspan θ hS,
    unseen_zero_of_mem (M.featSum_mem_span π φ L b) θ hS] at h
  linarith [M.V_pol_le_W π L b]

/-- What course `σ` gives up, by the claims, against the way the claims prefer. -/
noncomputable def forgone (Ghat : ℕ → Belief Ω → ℝ) (σ : Policy Ω X) : ℕ → Belief Ω → ℝ :=
  M.polSum σ (fun k b => M.T_boot Ghat k b - M.Qhat Ghat k b (σ k b)) (fun _ => 0)

lemma forgone_nonneg (Ghat : ℕ → Belief Ω → ℝ) (σ : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    0 ≤ M.forgone Ghat σ L b := by
  have h := M.polSum_mono σ (f₁ := fun _ _ => 0) (t₁ := fun _ => 0) (t₂ := fun _ => 0)
    (fun k b' => sub_nonneg.mpr (M.Qhat_le_T_boot Ghat k b' (σ k b'))) (fun _ => le_rfl) L b
  rwa [M.polSum_zero] at h

lemma forgone_greedy (Ghat : ℕ → Belief Ω → ℝ) {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π)
    (L : ℕ) (b : Belief Ω) : M.forgone Ghat π L b = 0 := by
  have : (fun k b' => M.T_boot Ghat k b' - M.Qhat Ghat k b' (π k b')) = fun _ _ => 0 := by
    funext k b'; rw [hπ k b', sub_self]
  rw [forgone, this, M.polSum_zero]

lemma claim_sub_course (Ghat : ℕ → Belief Ω → ℝ) (σ : Policy Ω X)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, Ghat 0 b = 0)
    (hslack : ∀ k b, M.T_boot Ghat k b - Ghat (k + 1) b = θ (φ k b)) :
    ∀ (L : ℕ) (b : Belief Ω),
      Ghat L b - M.G_pol σ L b = M.forgone Ghat σ L b - θ (M.featSum σ φ L b)
  | 0, b => by simp [h0, G_pol_zero, forgone, polSum, featSum]
  | L + 1, b => by
      have hq : M.Qhat Ghat L b (σ L b) - M.G_pol σ (L + 1) b =
          M.after (fun b' => Ghat L b' - M.G_pol σ L b') b (σ L b) := by
        rw [M.G_pol_succ σ L b, M.after_sub]; unfold Qhat; ring
      have ih : (fun b' => Ghat L b' - M.G_pol σ L b') =
          fun b' => M.forgone Ghat σ L b' - θ (M.featSum σ φ L b') :=
        funext (claim_sub_course Ghat σ φ θ h0 hslack L)
      rw [ih, M.after_sub] at hq
      have hf : M.forgone Ghat σ (L + 1) b = M.T_boot Ghat L b - M.Qhat Ghat L b (σ L b) +
          M.after (M.forgone Ghat σ L) b (σ L b) := rfl
      have hθ : θ (M.featSum σ φ (L + 1) b) = θ (φ L b) +
          M.after (fun b' => θ (M.featSum σ φ L b')) b (σ L b) := by
        simp only [featSum, after, map_add, map_sum, map_smul, smul_eq_mul]
      rw [hf, hθ, ← hslack L b]
      linarith

/-- **Exact gap between any course and the learner that is run** (Astra). -/
theorem course_gap_eq (Ghat : ℕ → Belief Ω → ℝ) (π σ : Policy Ω X) (hπ : M.IsGreedyFor Ghat π)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, Ghat 0 b = 0)
    (hslack : ∀ k b, M.T_boot Ghat k b - Ghat (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω) :
    M.V_pol σ L b - M.V_pol π L b =
      θ (M.featSum σ φ L b - M.featSum π φ L b) - M.forgone Ghat σ L b := by
  have h1 := M.claim_sub_course Ghat σ φ θ h0 hslack L b
  have h2 := M.claim_sub_course Ghat π φ θ h0 hslack L b
  rw [M.forgone_greedy Ghat hπ] at h2
  unfold G_pol at h1 h2
  rw [map_sub]; linarith

/-- **A learner consistent on its own path earns at least any mixture of courses whose mean
feature sum lies in the span of what it lived** (Astra). None of them need lie there alone. -/
theorem mixture_le_of_lived_consistent {J : Type*} [Fintype J]
    (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X) (hπ : M.IsGreedyFor Ghat π)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, Ghat 0 b = 0)
    (hslack : ∀ k b, M.T_boot Ghat k b - Ghat (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω)
    (hlived : ∀ s ∈ M.Lived π L b, θ (φ s.1 s.2) = 0)
    (σ : J → Policy Ω X) (m : J → ℝ) (hm : ∀ j, 0 ≤ m j) (hm1 : ∑ j, m j = 1)
    (hspan : ∑ j, m j • M.featSum (σ j) φ L b ∈
      Submodule.span ℝ ((fun s => φ s.1 s.2) '' M.Lived π L b)) :
    ∑ j, m j * M.V_pol (σ j) L b ≤ M.V_pol π L b := by
  have hS : ∀ v ∈ (fun s => φ s.1 s.2) '' M.Lived π L b, θ v = 0 := by
    rintro _ ⟨s, hs, rfl⟩; exact hlived s hs
  have hmix := unseen_zero_of_mem hspan θ hS
  simp only [map_sum, map_smul, smul_eq_mul] at hmix
  have hown := unseen_zero_of_mem (M.featSum_mem_span π φ L b) θ hS
  have hterm : ∀ j, m j * M.V_pol (σ j) L b ≤
      m j * M.V_pol π L b + m j * θ (M.featSum (σ j) φ L b) := fun j => by
    have h := M.course_gap_eq Ghat π (σ j) hπ φ θ h0 hslack L b
    rw [map_sub, hown] at h
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (by linarith [M.forgone_nonneg Ghat (σ j) L b]) (hm j)
  calc ∑ j, m j * M.V_pol (σ j) L b
      ≤ ∑ j, (m j * M.V_pol π L b + m j * θ (M.featSum (σ j) φ L b)) :=
        sum_le_sum fun j _ => hterm j
    _ = M.V_pol π L b := by rw [sum_add_distrib, ← sum_mul, hm1, hmix]; ring

end EpisodicBayesModel
end SelfBootstrapRegret
