import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Topology.Order.Compact
import Mathlib.Analysis.Normed.Operator.BoundedLinearMaps
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Data.Finset.Sort
import Mathlib.Tactic

/-!
# Deterministic MDP Optimistic Planning, Eluder Dimension, BAMDP, and OCP

Formalization of the MDP form of near-optimal Bayes-adaptive control in one lifetime:
1. Exact (0-scale) eluder dimension `EluderDimLe` and structural bounds
   (monotonicity, vector-valued linear models with arbitrary codomain and known drift,
   injective post-composition, products/separate-coordinate models, finite domains, finite classes).
2. Deterministic MDP rollouts (both open-loop plans and closed-loop deterministic policies),
   the first-divergence lemma, and midway span-exit dimension-increase lemmas.
3. General episodic optimistic planning over any finite-eluder dynamics class:
   at most `d` suboptimal episodes for every `N`, every horizon `H`, and arbitrary varying
   start states, for both exact maximizers and `ε`-near-maximizers (with geometric schedule).
4. Compactness existence theorem for exact optimistic maximizers.
5. Unknown linear and finite-eluder rewards (shared features, separate features,
   and trajectory-level episode-sum feedback).
6. Bayes-adaptive MDP (BAMDP) additive bound against all causal intra-episode adaptive policies
   (both discrete finite-support priors and general probability measures).
7. Value-based Optimistic Constraint Propagation (OCP; Wen & Van Roy 2013/2017) with bound
   `∑ h, d h`.
8. Concrete satisfiable instances verifying non-vacuity of hypotheses.
-/

open scoped BigOperators
open MeasureTheory

noncomputable section

namespace SessionTheoryMDP

/-! ## Section 1: Exact (0-Scale) Eluder Dimension -/

section Eluder

variable {Z Y Y₁ Y₂ : Type*}

/-- `z` is 0-dependent on `D` w.r.t. `F`: any two functions in `F` agreeing on `D` agree on `z`. -/
def EluderDependent (F : Set (Z → Y)) (D : Set Z) (z : Z) : Prop :=
  ∀ f₁ ∈ F, ∀ f₂ ∈ F, (∀ x ∈ D, f₁ x = f₂ x) → f₁ z = f₂ z

/-- `z` is 0-independent of `D` w.r.t. `F`: there exist two functions in `F` agreeing on `D`
that disagree on `z`. -/
def EluderIndependent (F : Set (Z → Y)) (D : Set Z) (z : Z) : Prop :=
  ∃ f₁ ∈ F, ∃ f₂ ∈ F, (∀ x ∈ D, f₁ x = f₂ x) ∧ f₁ z ≠ f₂ z

lemma eluderIndependent_iff_not_dependent (F : Set (Z → Y)) (D : Set Z) (z : Z) :
    EluderIndependent F D z ↔ ¬ EluderDependent F D z := by
  unfold EluderIndependent EluderDependent
  push Not
  rfl

lemma EluderIndependent.mono_set {F : Set (Z → Y)} {D₁ D₂ : Set Z} {z : Z}
    (hsub : D₁ ⊆ D₂) (h : EluderIndependent F D₂ z) : EluderIndependent F D₁ z := by
  rcases h with ⟨f₁, hf₁, f₂, hf₂, hagree, hne⟩
  exact ⟨f₁, hf₁, f₂, hf₂, fun x hx => hagree x (hsub hx), hne⟩

lemma EluderIndependent.mono_class {F₁ F₂ : Set (Z → Y)} {D : Set Z} {z : Z}
    (hsub : F₁ ⊆ F₂) (h : EluderIndependent F₁ D z) : EluderIndependent F₂ D z := by
  rcases h with ⟨f₁, hf₁, f₂, hf₂, hagree, hne⟩
  exact ⟨f₁, hsub hf₁, f₂, hsub hf₂, hagree, hne⟩

/-- A finite sequence `z : Fin k → Z` is a 0-independent (eluder) sequence for `F` if every
`z i` is 0-independent of its predecessors `{z j | j < i}`. -/
def IsEluderSeq (F : Set (Z → Y)) {k : ℕ} (z : Fin k → Z) : Prop :=
  ∀ i : Fin k, EluderIndependent F {x | ∃ j : Fin k, j < i ∧ z j = x} (z i)

/-- `EluderDimLe F d` means the exact (0-scale) eluder dimension of `F` is at most `d`:
every 0-independent sequence for `F` has length at most `d`. -/
def EluderDimLe (F : Set (Z → Y)) (d : ℕ) : Prop :=
  ∀ {k : ℕ} (z : Fin k → Z), IsEluderSeq F z → k ≤ d

lemma EluderDimLe.mono {F₁ F₂ : Set (Z → Y)} {d : ℕ} (hsub : F₁ ⊆ F₂) (h : EluderDimLe F₂ d) :
    EluderDimLe F₁ d := by
  intro k z hz
  exact h z (fun i => (hz i).mono_class hsub)

lemma eluderDimLe_iff_no_succ (F : Set (Z → Y)) (d : ℕ) :
    EluderDimLe F d ↔ ¬ ∃ z : Fin (d + 1) → Z, IsEluderSeq F z := by
  constructor
  · intro h ⟨z, hz⟩
    have := h z hz
    omega
  · intro h k z hz
    by_contra hlt
    push Not at hlt
    have hle : d + 1 ≤ k := hlt
    let z' : Fin (d + 1) → Z := fun i => z (Fin.castLE hle i)
    apply h
    refine ⟨z', fun i => ?_⟩
    have hi := hz (Fin.castLE hle i)
    refine hi.mono_set ?_
    rintro x ⟨j, hj, rfl⟩
    exact ⟨Fin.castLE hle j, hj, rfl⟩

/-- Subsequence extraction: any order-preserving subsequence of an eluder sequence is an eluder
sequence, provided each chosen element is independent of all predecessors in the original sequence. -/
lemma isEluderSeq_subseq {F : Set (Z → Y)} {k : ℕ} {z : Fin k → Z}
    (I : Finset (Fin k))
    (hI : ∀ i ∈ I, EluderIndependent F {x | ∃ j : Fin k, j < i ∧ z j = x} (z i)) :
    IsEluderSeq F (fun r : Fin I.card => z (I.orderIsoOfFin rfl r).1) := by
  intro r
  have hr_mem : (I.orderIsoOfFin rfl r).1 ∈ I := (I.orderIsoOfFin rfl r).2
  refine (hI _ hr_mem).mono_set ?_
  rintro x ⟨s, hs, rfl⟩
  have hlt : (I.orderIsoOfFin rfl s).1 < (I.orderIsoOfFin rfl r).1 :=
    (I.orderIsoOfFin rfl).strictMono hs
  exact ⟨(I.orderIsoOfFin rfl s).1, hlt, rfl⟩

/-- Helper: a sequence of vectors where each element lies outside the span of its predecessors
is linearly independent. -/
lemma linearIndependent_of_not_mem_span {K E : Type*} [Field K] [AddCommGroup E] [Module K E]
    {k : ℕ} (v : Fin k → E)
    (hv : ∀ i : Fin k, v i ∉ Submodule.span K {x | ∃ j : Fin k, j < i ∧ v j = x}) :
    LinearIndependent K v := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c hc
  by_contra hne
  push Not at hne
  let S : Finset (Fin k) := Finset.univ.filter (fun i => c i ≠ 0)
  have hSne : S.Nonempty := by
    rcases hne with ⟨i, hi⟩
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩⟩
  let m : Fin k := S.max' hSne
  have hm_mem : m ∈ S := Finset.max'_mem S hSne
  have hcm : c m ≠ 0 := (Finset.mem_filter.mp hm_mem).2
  have hzero_gt : ∀ j : Fin k, m < j → c j = 0 := by
    intro j hj
    by_contra hcj
    have hjS : j ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcj⟩
    exact not_lt_of_ge (Finset.le_max' S j hjS) hj
  have hsplit : c m • v m + ∑ j ∈ Finset.univ.filter (· < m), c j • v j = 0 := by
    rw [← hc]
    have h1 : ∑ i : Fin k, c i • v i =
        ∑ i ∈ insert m (Finset.univ.filter (· < m)), c i • v i := by
      symm
      refine Finset.sum_subset (Finset.subset_univ _) ?_
      intro j _ hjnot
      simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and, not_or,
        not_lt] at hjnot
      have hgt : m < j := lt_of_le_of_ne hjnot.2 (Ne.symm hjnot.1)
      simp [hzero_gt j hgt]
    rw [h1, Finset.sum_insert]
    simp
  have hvm_eq : v m = ∑ j ∈ Finset.univ.filter (· < m), (-(c m)⁻¹ * c j) • v j := by
    have hneg : c m • v m = -(∑ j ∈ Finset.univ.filter (· < m), c j • v j) :=
      eq_neg_of_add_eq_zero_left hsplit
    have hsmul : (c m)⁻¹ • (c m • v m) =
        (c m)⁻¹ • (-(∑ j ∈ Finset.univ.filter (· < m), c j • v j)) :=
      congrArg ((c m)⁻¹ • ·) hneg
    rw [inv_smul_smul₀ hcm, smul_neg, Finset.smul_sum, ← Finset.sum_neg_distrib] at hsmul
    rw [hsmul]
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [smul_smul, neg_mul, neg_smul]
  have hmem : v m ∈ Submodule.span K {x | ∃ j : Fin k, j < m ∧ v j = x} := by
    rw [hvm_eq]
    refine Submodule.sum_mem _ ?_
    intro j hj
    refine Submodule.smul_mem _ _ (Submodule.subset_span ?_)
    exact ⟨j, (Finset.mem_filter.mp hj).2, rfl⟩
  exact hv m hmem

/-- **Vector-valued linear models with optional known drift** `z ↦ f₀ z + W (φ z)` have
exact eluder dimension at most `Module.finrank K E`, completely independent of the output
vector space `V` (which need not even be finite-dimensional). -/
theorem eluderDimLe_linear_affine {K E V : Type*} [Field K] [AddCommGroup E] [Module K E]
    [Module.Finite K E] [AddCommGroup V] [Module K V]
    (φ : Z → E) (f₀ : Z → V) :
    EluderDimLe {f : Z → V | ∃ W : E →ₗ[K] V, ∀ z, f z = f₀ z + W (φ z)}
      (Module.finrank K E) := by
  intro k z hz
  have hnotmem : ∀ i : Fin k,
      φ (z i) ∉ Submodule.span K {x | ∃ j : Fin k, j < i ∧ φ (z j) = x} := by
    intro i hmem
    rcases hz i with ⟨f₁, ⟨W₁, hf₁⟩, f₂, ⟨W₂, hf₂⟩, hagree, hne⟩
    have hker : Submodule.span K {x | ∃ j : Fin k, j < i ∧ φ (z j) = x} ≤
        LinearMap.ker (W₁ - W₂) := by
      rw [Submodule.span_le]
      rintro x ⟨j, hj, rfl⟩
      rw [SetLike.mem_coe, LinearMap.mem_ker, LinearMap.sub_apply, sub_eq_zero]
      have h := hagree (z j) ⟨j, hj, rfl⟩
      rw [hf₁, hf₂] at h
      exact add_left_cancel h
    have hzero := hker hmem
    rw [LinearMap.mem_ker, LinearMap.sub_apply, sub_eq_zero] at hzero
    apply hne
    rw [hf₁, hf₂, hzero]
  have hli : LinearIndependent K (fun i : Fin k => φ (z i)) :=
    linearIndependent_of_not_mem_span (fun i => φ (z i)) hnotmem
  have hcard := hli.fintype_card_le_finrank
  simpa using hcard

/-- Specialization to homogeneous vector-valued linear dynamics `s' = W φ(s, a)`. -/
theorem eluderDimLe_linear {K E V : Type*} [Field K] [AddCommGroup E] [Module K E]
    [Module.Finite K E] [AddCommGroup V] [Module K V]
    (φ : Z → E) :
    EluderDimLe {f : Z → V | ∃ W : E →ₗ[K] V, ∀ z, f z = W (φ z)}
      (Module.finrank K E) := by
  exact EluderDimLe.mono (by rintro f ⟨W, hf⟩; exact ⟨W, fun z => by simp [hf z]⟩)
    (eluderDimLe_linear_affine (K := K) (E := E) (V := V) φ (fun _ => 0))

/-- Injective post-composition preserves exact eluder dimension
(e.g., known invertible nonlinear link `s' = g(W φ(s, a))`). -/
theorem eluderDimLe_comp_injective {V : Type*} {F : Set (Z → V)} {d : ℕ}
    {g : V → Y} (hg : Function.Injective g) (hF : EluderDimLe F d) :
    EluderDimLe ((fun f => g ∘ f) '' F) d := by
  intro k z hz
  refine hF z (fun i => ?_)
  rcases hz i with ⟨_, ⟨f₁, hf₁, rfl⟩, _, ⟨f₂, hf₂, rfl⟩, hagree, hne⟩
  refine ⟨f₁, hf₁, f₂, hf₂, ?_, ?_⟩
  · intro x hx
    exact hg (hagree x hx)
  · intro heq
    exact hne (congrArg g heq)

/-- Product of two model classes has exact eluder dimension at most the sum of their dimensions. -/
theorem eluderDimLe_prod {F₁ : Set (Z → Y₁)} {F₂ : Set (Z → Y₂)} {d₁ d₂ : ℕ}
    (h₁ : EluderDimLe F₁ d₁) (h₂ : EluderDimLe F₂ d₂) :
    EluderDimLe {f : Z → Y₁ × Y₂ | ∃ f₁ ∈ F₁, ∃ f₂ ∈ F₂, ∀ z, f z = (f₁ z, f₂ z)}
      (d₁ + d₂) := by
  classical
  intro k z hz
  let P₁ : Fin k → Prop := fun i => EluderIndependent F₁ {x | ∃ j : Fin k, j < i ∧ z j = x} (z i)
  let P₂ : Fin k → Prop := fun i => EluderIndependent F₂ {x | ∃ j : Fin k, j < i ∧ z j = x} (z i)
  have hcover : ∀ i : Fin k, P₁ i ∨ P₂ i := by
    intro i
    rcases hz i with ⟨f, ⟨f₁, hf₁, g₁, hg₁, hfeq⟩, f', ⟨f₂, hf₂, g₂, hg₂, hf'eq⟩, hagree, hne⟩
    have h1 : ∀ x ∈ {x | ∃ j : Fin k, j < i ∧ z j = x}, f₁ x = f₂ x := by
      intro x hx
      have h := hagree x hx
      rw [hfeq, hf'eq] at h
      exact congrArg Prod.fst h
    have h2 : ∀ x ∈ {x | ∃ j : Fin k, j < i ∧ z j = x}, g₁ x = g₂ x := by
      intro x hx
      have h := hagree x hx
      rw [hfeq, hf'eq] at h
      exact congrArg Prod.snd h
    rw [hfeq, hf'eq] at hne
    by_cases hneq1 : f₁ (z i) ≠ f₂ (z i)
    · exact Or.inl ⟨f₁, hf₁, f₂, hf₂, h1, hneq1⟩
    · push Not at hneq1
      have hneq2 : g₁ (z i) ≠ g₂ (z i) := by
        intro heq2
        exact hne (Prod.ext hneq1 heq2)
      exact Or.inr ⟨g₁, hg₁, g₂, hg₂, h2, hneq2⟩
  let I₁ := Finset.univ.filter P₁
  let I₂ := Finset.univ.filter P₂
  have hunion : (Finset.univ : Finset (Fin k)) ⊆ I₁ ∪ I₂ := by
    intro i _
    rcases hcover i with hi | hi
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)
  have hc1 : I₁.card ≤ d₁ :=
    h₁ _ (isEluderSeq_subseq I₁ (fun i hi => (Finset.mem_filter.mp hi).2))
  have hc2 : I₂.card ≤ d₂ :=
    h₂ _ (isEluderSeq_subseq I₂ (fun i hi => (Finset.mem_filter.mp hi).2))
  calc k = (Finset.univ : Finset (Fin k)).card := by simp
    _ ≤ (I₁ ∪ I₂).card := Finset.card_le_card hunion
    _ ≤ I₁.card + I₂.card := Finset.card_union_le I₁ I₂
    _ ≤ d₁ + d₂ := Nat.add_le_add hc1 hc2

/-- Coordinate-wise product of `Fintype`-indexed model classes (e.g., separate features per
state coordinate `s'_j = ⟨w_j, φ_j(s, a)⟩`) has exact eluder dimension at most `∑ j, d j`. -/
theorem eluderDimLe_pi {ι : Type*} [Fintype ι] {Yi : ι → Type*}
    (Fi : ∀ j : ι, Set (Z → Yi j)) (di : ι → ℕ)
    (hFi : ∀ j : ι, EluderDimLe (Fi j) (di j)) :
    EluderDimLe {f : Z → (∀ j : ι, Yi j) | ∀ j : ι, (fun z => f z j) ∈ Fi j}
      (∑ j : ι, di j) := by
  classical
  intro k z hz
  let P : ι → Fin k → Prop := fun j i =>
    EluderIndependent (Fi j) {x | ∃ r : Fin k, r < i ∧ z r = x} (z i)
  have hcover : ∀ i : Fin k, ∃ j : ι, P j i := by
    intro i
    rcases hz i with ⟨f₁, hf₁, f₂, hf₂, hagree, hne⟩
    have hne' : ∃ j : ι, f₁ (z i) j ≠ f₂ (z i) j := by
      by_contra hall
      push Not at hall
      exact hne (funext hall)
    rcases hne' with ⟨j, hj⟩
    refine ⟨j, fun z => f₁ z j, hf₁ j, fun z => f₂ z j, hf₂ j, ?_, hj⟩
    intro x hx
    exact congrFun (hagree x hx) j
  let I : ι → Finset (Fin k) := fun j => Finset.univ.filter (P j)
  have hunion : (Finset.univ : Finset (Fin k)) ⊆ Finset.univ.biUnion I := by
    intro i _
    rcases hcover i with ⟨j, hj⟩
    exact Finset.mem_biUnion.mpr ⟨j, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hj⟩⟩
  have hcj : ∀ j : ι, (I j).card ≤ di j := fun j =>
    hFi j _ (isEluderSeq_subseq (I j) (fun i hi => (Finset.mem_filter.mp hi).2))
  calc k = (Finset.univ : Finset (Fin k)).card := by simp
    _ ≤ (Finset.univ.biUnion I).card := Finset.card_le_card hunion
    _ ≤ ∑ j : ι, (I j).card := Finset.card_biUnion_le
    _ ≤ ∑ j : ι, di j := Finset.sum_le_sum (fun j _ => hcj j)

/-- Any model class on a finite domain `Z` (e.g., tabular deterministic MDP) has exact eluder
dimension at most `|Z|`. -/
theorem eluderDimLe_finite_domain [Fintype Z] (F : Set (Z → Y)) :
    EluderDimLe F (Fintype.card Z) := by
  intro k z hz
  have hinj : Function.Injective z := by
    intro i j hij
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · rcases hz j with ⟨f₁, _, f₂, _, hagree, hdis⟩
      exact hdis (hagree (z j) ⟨i, hlt, hij⟩)
    · rcases hz i with ⟨f₁, _, f₂, _, hagree, hdis⟩
      exact hdis (hagree (z i) ⟨j, hgt, hij.symm⟩)
  simpa using Fintype.card_le_of_injective z hinj

/-- Any finite model class `F` of size `M` has exact eluder dimension at most `M - 1`. -/
theorem eluderDimLe_finite_class (F : Finset (Z → Y)) :
    EluderDimLe (F : Set (Z → Y)) (F.card - 1) := by
  classical
  intro k z hz
  by_cases hk : k = 0
  · omega
  -- Signature of `f` on the first `m` points of `z`
  let sig : ℕ → (Z → Y) → (Fin k → Option Y) := fun m f j =>
    if j.1 < m then some (f (z j)) else none
  let C : ℕ → Finset (Fin k → Option Y) := fun m => F.image (sig m)
  have hFne : F.Nonempty := by
    have h0 : 0 < k := Nat.pos_of_ne_zero hk
    rcases hz ⟨0, h0⟩ with ⟨f₁, hf₁, _⟩
    exact ⟨f₁, hf₁⟩
  have hC0 : (C 0).card = 1 := by
    have hsig0 : ∀ f ∈ F, sig 0 f = fun _ => none := by
      intro f _
      funext j
      simp [sig]
    have hEq : C 0 = {fun _ => none} := by
      ext g
      simp only [C, Finset.mem_image, Finset.mem_singleton]
      constructor
      · rintro ⟨f, hf, rfl⟩
        exact hsig0 f hf
      · rintro rfl
        rcases hFne with ⟨f, hf⟩
        exact ⟨f, hf, hsig0 f hf⟩
    rw [hEq, Finset.card_singleton]
  have hstep : ∀ i : Fin k, (C i.1).card < (C (i.1 + 1)).card := by
    intro i
    let proj : (Fin k → Option Y) → (Fin k → Option Y) := fun g j =>
      if j.1 < i.1 then g j else none
    have hproj_comp : ∀ f : Z → Y, proj (sig (i.1 + 1) f) = sig i.1 f := by
      intro f
      funext j
      simp only [proj, sig]
      by_cases hj : j.1 < i.1
      · have hj' : j.1 < i.1 + 1 := Nat.lt_succ_of_lt hj
        simp [hj, hj']
      · simp [hj]
    have himg : (C (i.1 + 1)).image proj = C i.1 := by
      ext g
      simp only [C, Finset.mem_image]
      constructor
      · rintro ⟨_, ⟨f, hf, rfl⟩, rfl⟩
        exact ⟨f, hf, (hproj_comp f).symm⟩
      · rintro ⟨f, hf, rfl⟩
        exact ⟨sig (i.1 + 1) f, ⟨f, hf, rfl⟩, hproj_comp f⟩
    rcases hz i with ⟨f₁, hf₁, f₂, hf₂, hagree, hne⟩
    have h1mem : sig (i.1 + 1) f₁ ∈ C (i.1 + 1) := Finset.mem_image_of_mem _ hf₁
    have h2mem : sig (i.1 + 1) f₂ ∈ C (i.1 + 1) := Finset.mem_image_of_mem _ hf₂
    have hne_sig : sig (i.1 + 1) f₁ ≠ sig (i.1 + 1) f₂ := by
      intro heq
      have hval := congrFun heq i
      simp only [sig, Nat.lt_succ_self, ↓reduceIte, Option.some.injEq] at hval
      exact hne hval
    have hproj_eq : proj (sig (i.1 + 1) f₁) = proj (sig (i.1 + 1) f₂) := by
      rw [hproj_comp, hproj_comp]
      funext j
      simp only [sig]
      split_ifs with hj
      · exact congrArg some (hagree (z j) ⟨j, hj, rfl⟩)
      · rfl
    have hsub : (C (i.1 + 1)).erase (sig (i.1 + 1) f₂) ⊂ C (i.1 + 1) :=
      Finset.erase_ssubset h2mem
    have himg_erase : ((C (i.1 + 1)).erase (sig (i.1 + 1) f₂)).image proj = C i.1 := by
      rw [← himg]
      ext g
      simp only [Finset.mem_image, Finset.mem_erase]
      constructor
      · rintro ⟨x, ⟨_, hx⟩, rfl⟩
        exact ⟨x, hx, rfl⟩
      · rintro ⟨x, hx, rfl⟩
        by_cases hxf : x = sig (i.1 + 1) f₂
        · subst hxf
          exact ⟨sig (i.1 + 1) f₁, ⟨hne_sig, h1mem⟩, hproj_eq⟩
        · exact ⟨x, ⟨hxf, hx⟩, rfl⟩
    calc (C i.1).card
        = (((C (i.1 + 1)).erase (sig (i.1 + 1) f₂)).image proj).card := by rw [himg_erase]
      _ ≤ ((C (i.1 + 1)).erase (sig (i.1 + 1) f₂)).card := Finset.card_image_le
      _ < (C (i.1 + 1)).card := Finset.card_lt_card hsub
  have hlb : ∀ m ≤ k, m + 1 ≤ (C m).card := by
    intro m hm
    induction m with
    | zero => simp [hC0]
    | succ m ih =>
      have hlt : (C m).card < (C (m + 1)).card := hstep ⟨m, hm⟩
      have hprev := ih (Nat.le_of_succ_le hm)
      omega
  have hCk_le : (C k).card ≤ F.card := Finset.card_image_le
  have hklb := hlb k le_rfl
  omega

end Eluder

/-! ## Section 2: Deterministic MDP Rollouts, First Divergence, and Midway Span-Exit -/

section Rollout

variable {S A : Type*} {H : ℕ}

/-- Embed an open-loop action sequence `a : Fin H → A` as a deterministic policy. -/
def openLoop (a : Fin H → A) : Fin H → S → A := fun h _ => a h

/-- Recursive state rollout indexed by `ℕ` (constant after `H`). -/
def rolloutStateNat (f : S × A → S) (π : Fin H → S → A) (s₀ : S) : ℕ → S
  | 0 => s₀
  | h + 1 =>
      if hh : h < H then
        let s := rolloutStateNat f π s₀ h
        f (s, π ⟨h, hh⟩ s)
      else
        rolloutStateNat f π s₀ h

/-- State sequence `s_0, ..., s_H` of policy `π` under dynamics `f` from start state `s₀`. -/
def trajState (f : S × A → S) (π : Fin H → S → A) (s₀ : S) (h : Fin (H + 1)) : S :=
  rolloutStateNat f π s₀ h.1

/-- Action sequence `a_0, ..., a_{H-1}` executed by `π` under `f` from `s₀`. -/
def trajAction (f : S × A → S) (π : Fin H → S → A) (s₀ : S) (h : Fin H) : A :=
  π h (trajState f π s₀ h.castSucc)

/-- Visited state-action pair `(s_h, a_h)` at step `h`. -/
def trajPair (f : S × A → S) (π : Fin H → S → A) (s₀ : S) (h : Fin H) : S × A :=
  (trajState f π s₀ h.castSucc, trajAction f π s₀ h)

@[simp]
lemma trajState_zero (f : S × A → S) (π : Fin H → S → A) (s₀ : S) :
    trajState f π s₀ 0 = s₀ := rfl

lemma trajState_succ (f : S × A → S) (π : Fin H → S → A) (s₀ : S) (h : Fin H) :
    trajState f π s₀ h.succ = f (trajPair f π s₀ h) := by
  simp [trajState, trajPair, trajAction, rolloutStateNat, h.2]

/-- Return of policy `π` under dynamics `f` from start state `s₀` for an arbitrary trajectory
return functional `R`. -/
def episodeReturn (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (f : S × A → S) (π : Fin H → S → A) (s₀ : S) : ℝ :=
  R (trajState f π s₀) (trajAction f π s₀)

/-- Standard additive per-step return functional `∑ h, r (s_h, a_h)`. -/
def addReturn (r : S × A → ℝ) (states : Fin (H + 1) → S) (actions : Fin H → A) : ℝ :=
  ∑ h : Fin H, r (states h.castSucc, actions h)

/-- Optimal clairvoyant return from start state `s₀` under dynamics `f`
(supremum over open-loop action sequences). -/
def optimalReturn (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (f : S × A → S) (s₀ : S) : ℝ :=
  sSup (Set.range (fun a : Fin H → A => episodeReturn R f (openLoop a) s₀))

/-- Executing the open-loop action sequence extracted from a closed-loop policy `π`
produces the exact same state and action trajectories. -/
lemma trajState_openLoop_trajAction (f : S × A → S) (π : Fin H → S → A) (s₀ : S) :
    trajState f (openLoop (trajAction f π s₀)) s₀ = trajState f π s₀ := by
  have hnat : ∀ n ≤ H,
      rolloutStateNat f (openLoop (trajAction f π s₀)) s₀ n = rolloutStateNat f π s₀ n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n < H := hn
      simp only [rolloutStateNat, hn', ↓reduceDIte, openLoop, trajAction, trajState,
        Fin.val_castSucc]
      rw [ih (Nat.le_of_lt hn')]
  funext h
  exact hnat h.1 (Nat.lt_succ_iff.mp h.2)

lemma episodeReturn_openLoop_trajAction (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (f : S × A → S) (π : Fin H → S → A) (s₀ : S) :
    episodeReturn R f (openLoop (trajAction f π s₀)) s₀ = episodeReturn R f π s₀ := by
  unfold episodeReturn
  rw [trajState_openLoop_trajAction]
  rfl

lemma episodeReturn_le_optimalReturn (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (hR : BddAbove (Set.range (Function.uncurry R)))
    (f : S × A → S) (π : Fin H → S → A) (s₀ : S) :
    episodeReturn R f π s₀ ≤ optimalReturn R f s₀ := by
  rw [← episodeReturn_openLoop_trajAction]
  refine le_csSup ?_ ⟨trajAction f π s₀, rfl⟩
  rcases hR with ⟨M, hM⟩
  refine ⟨M, ?_⟩
  rintro _ ⟨a, rfl⟩
  exact hM ⟨(trajState f (openLoop a) s₀, trajAction f (openLoop a) s₀), rfl⟩

/-- Agreement lemma: if two models agree on every state-action pair visited by `f₁`,
then they produce identical trajectories and identical returns. -/
lemma trajState_eq_of_agree {f₁ f₂ : S × A → S} {π : Fin H → S → A} {s₀ : S}
    (hagree : ∀ h : Fin H, f₁ (trajPair f₁ π s₀ h) = f₂ (trajPair f₁ π s₀ h)) :
    trajState f₁ π s₀ = trajState f₂ π s₀ := by
  have hnat : ∀ n ≤ H, rolloutStateNat f₁ π s₀ n = rolloutStateNat f₂ π s₀ n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n < H := hn
      simp only [rolloutStateNat, hn', ↓reduceDIte]
      have hprev := ih (Nat.le_of_lt hn')
      have hstep := hagree ⟨n, hn'⟩
      simpa [trajPair, trajAction, trajState, hprev] using hstep
  funext h
  exact hnat h.1 (Nat.lt_succ_iff.mp h.2)

lemma trajAction_eq_of_trajState_eq {f₁ f₂ : S × A → S} {π : Fin H → S → A} {s₀ : S}
    (h : trajState f₁ π s₀ = trajState f₂ π s₀) :
    trajAction f₁ π s₀ = trajAction f₂ π s₀ := by
  funext k
  simp [trajAction, h]

lemma episodeReturn_eq_of_agree {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {f₁ f₂ : S × A → S} {π : Fin H → S → A} {s₀ : S}
    (hagree : ∀ h : Fin H, f₁ (trajPair f₁ π s₀ h) = f₂ (trajPair f₁ π s₀ h)) :
    episodeReturn R f₁ π s₀ = episodeReturn R f₂ π s₀ := by
  have hs := trajState_eq_of_agree hagree
  have ha := trajAction_eq_of_trajState_eq hs
  simp [episodeReturn, hs, ha]

/-- **First Divergence Lemma**: if the realized trajectory under `f₁` differs from the predicted
trajectory under `f₂`, there is a first step `h : Fin H` where both trajectories visit the exact
same state-action pair `(s_h, a_h)` yet `f₁ (s_h, a_h) ≠ f₂ (s_h, a_h)`. -/
theorem exists_first_divergence {f₁ f₂ : S × A → S} {π : Fin H → S → A} {s₀ : S}
    (hne : trajState f₁ π s₀ ≠ trajState f₂ π s₀) :
    ∃ h : Fin H,
      (∀ k : Fin H, k ≤ h → trajPair f₁ π s₀ k = trajPair f₂ π s₀ k) ∧
      f₁ (trajPair f₁ π s₀ h) ≠ f₂ (trajPair f₁ π s₀ h) := by
  classical
  have hex : ∃ h : Fin H, f₁ (trajPair f₁ π s₀ h) ≠ f₂ (trajPair f₁ π s₀ h) := by
    by_contra hall
    push Not at hall
    exact hne (trajState_eq_of_agree hall)
  let B : Finset (Fin H) := Finset.univ.filter (fun h => f₁ (trajPair f₁ π s₀ h) ≠ f₂ (trajPair f₁ π s₀ h))
  have hBne : B.Nonempty := by
    rcases hex with ⟨h, hh⟩
    exact ⟨h, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hh⟩⟩
  let h₀ : Fin H := B.min' hBne
  have hh₀_ne : f₁ (trajPair f₁ π s₀ h₀) ≠ f₂ (trajPair f₁ π s₀ h₀) :=
    (Finset.mem_filter.mp (Finset.min'_mem B hBne)).2
  have hprefix : ∀ n ≤ h₀.1, rolloutStateNat f₁ π s₀ n = rolloutStateNat f₂ π s₀ n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn_lt : n < h₀.1 := hn
      have hnH : n < H := lt_trans hn_lt h₀.2
      have hnotB : (⟨n, hnH⟩ : Fin H) ∉ B := fun hm =>
        not_lt_of_ge (Finset.min'_le B ⟨n, hnH⟩ hm) hn_lt
      have heq_step : f₁ (trajPair f₁ π s₀ ⟨n, hnH⟩) = f₂ (trajPair f₁ π s₀ ⟨n, hnH⟩) := by
        by_contra hdis
        exact hnotB (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hdis⟩)
      simp only [rolloutStateNat, hnH, ↓reduceDIte]
      have hprev := ih (Nat.le_of_lt hn_lt)
      simpa [trajPair, trajAction, trajState, hprev] using heq_step
  refine ⟨h₀, ?_, hh₀_ne⟩
  intro k hk
  have hsk : trajState f₁ π s₀ k.castSucc = trajState f₂ π s₀ k.castSucc := hprefix k.1 hk
  simp [trajPair, trajAction, hsk]

/-- **Linear Midway Span-Exit (Realized Divergence)**: if `W₁` and `W₂` agree on subspace `U`,
and their rollouts under `π` diverge (even midway through the episode), then the realized
trajectory visits a feature outside `U` and strictly increases `Module.finrank K U`. -/
theorem finrank_lt_of_divergence {K E V : Type*} [Field K] [AddCommGroup E] [Module K E]
    [Module.Finite K E] [AddCommGroup V] [Module K V]
    {φ : V × A → E} {W₁ W₂ : E →ₗ[K] V} {U : Submodule K E}
    (hagree : ∀ x ∈ U, W₁ x = W₂ x)
    {π : Fin H → V → A} {s₀ : V}
    (hne : trajState (fun z => W₁ (φ z)) π s₀ ≠ trajState (fun z => W₂ (φ z)) π s₀) :
    Module.finrank K U <
      Module.finrank K
        ↥(U ⊔ Submodule.span K (Set.range (fun h : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ h)))) := by
  rcases exists_first_divergence hne with ⟨h, _, hdis⟩
  have hnotmem : φ (trajPair (fun z => W₁ (φ z)) π s₀ h) ∉ U := fun hm => hdis (hagree _ hm)
  have hlt : U < U ⊔ Submodule.span K
      (Set.range (fun k : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ k))) := by
    refine lt_of_le_of_ne le_sup_left ?_
    intro heq
    have hmem_sup : φ (trajPair (fun z => W₁ (φ z)) π s₀ h) ∈
        U ⊔ Submodule.span K (Set.range (fun k : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ k))) :=
      Submodule.mem_sup_right (Submodule.subset_span ⟨h, rfl⟩)
    rw [← heq] at hmem_sup
    exact hnotmem hmem_sup
  exact Submodule.finrank_lt_finrank_of_lt hlt

/-- **Linear Midway Span-Exit (Predicted Trajectory)**: if the *predicted* trajectory under a
consistent model `W₂` leaves the known span `U` at ANY step `h₁` (even midway), its first
exit step `h₀` is actually reached by the *realized* trajectory under `W₁`, so the realized
episode STILL adds a dimension to `U`. -/
theorem finrank_lt_of_predicted_span_exit {K E V : Type*} [Field K] [AddCommGroup E] [Module K E]
    [Module.Finite K E] [AddCommGroup V] [Module K V]
    {φ : V × A → E} {W₁ W₂ : E →ₗ[K] V} {U : Submodule K E}
    (hagree : ∀ x ∈ U, W₁ x = W₂ x)
    {π : Fin H → V → A} {s₀ : V}
    (hexit : ∃ h₁ : Fin H, φ (trajPair (fun z => W₂ (φ z)) π s₀ h₁) ∉ U) :
    Module.finrank K U <
      Module.finrank K
        ↥(U ⊔ Submodule.span K (Set.range (fun h : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ h)))) := by
  classical
  let B : Finset (Fin H) :=
    Finset.univ.filter (fun h => φ (trajPair (fun z => W₂ (φ z)) π s₀ h) ∉ U)
  have hBne : B.Nonempty := by
    rcases hexit with ⟨h₁, hh₁⟩
    exact ⟨h₁, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hh₁⟩⟩
  let h₀ : Fin H := B.min' hBne
  have hh₀_out : φ (trajPair (fun z => W₂ (φ z)) π s₀ h₀) ∉ U :=
    (Finset.mem_filter.mp (Finset.min'_mem B hBne)).2
  have hprefix : ∀ n ≤ h₀.1,
      rolloutStateNat (fun z => W₁ (φ z)) π s₀ n = rolloutStateNat (fun z => W₂ (φ z)) π s₀ n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn_lt : n < h₀.1 := hn
      have hnH : n < H := lt_trans hn_lt h₀.2
      have hnotB : (⟨n, hnH⟩ : Fin H) ∉ B := fun hm =>
        not_lt_of_ge (Finset.min'_le B ⟨n, hnH⟩ hm) hn_lt
      have hinU : φ (trajPair (fun z => W₂ (φ z)) π s₀ ⟨n, hnH⟩) ∈ U := by
        by_contra hout
        exact hnotB (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hout⟩)
      simp only [rolloutStateNat, hnH, ↓reduceDIte]
      have hprev := ih (Nat.le_of_lt hn_lt)
      have hstep := hagree _ hinU
      simpa [trajPair, trajAction, trajState, hprev] using hstep
  have hpair_eq : trajPair (fun z => W₁ (φ z)) π s₀ h₀ = trajPair (fun z => W₂ (φ z)) π s₀ h₀ := by
    have hs : trajState (fun z => W₁ (φ z)) π s₀ h₀.castSucc =
        trajState (fun z => W₂ (φ z)) π s₀ h₀.castSucc := hprefix h₀.1 le_rfl
    simp [trajPair, trajAction, hs]
  have hnotmem : φ (trajPair (fun z => W₁ (φ z)) π s₀ h₀) ∉ U := by
    rw [hpair_eq]
    exact hh₀_out
  have hlt : U < U ⊔ Submodule.span K
      (Set.range (fun k : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ k))) := by
    refine lt_of_le_of_ne le_sup_left ?_
    intro heq
    have hmem_sup : φ (trajPair (fun z => W₁ (φ z)) π s₀ h₀) ∈
        U ⊔ Submodule.span K (Set.range (fun k : Fin H => φ (trajPair (fun z => W₁ (φ z)) π s₀ k))) :=
      Submodule.mem_sup_right (Submodule.subset_span ⟨h₀, rfl⟩)
    rw [← heq] at hmem_sup
    exact hnotmem hmem_sup
  exact Submodule.finrank_lt_finrank_of_lt hlt

end Rollout

/-! ## Section 3: General Episodic Optimistic Planning (Finite Eluder Dimension) -/

section OptimisticPlanning

variable {S A : Type*} {H : ℕ}

/-- State-action pairs observed before episode `t`. -/
def observedBefore (fStar : S × A → S) (π : ℕ → Fin H → S → A) (s₀ : ℕ → S) (t : ℕ) :
    Set (S × A) :=
  {z | ∃ k < t, ∃ h : Fin H, trajPair fStar (π k) (s₀ k) h = z}

/-- Models in `F` consistent with all transitions observed before episode `t`. -/
def consistentModels (F : Set (S × A → S)) (fStar : S × A → S)
    (π : ℕ → Fin H → S → A) (s₀ : ℕ → S) (t : ℕ) : Set (S × A → S) :=
  {f ∈ F | ∀ z ∈ observedBefore fStar π s₀ t, f z = fStar z}

lemma self_mem_consistentModels {F : Set (S × A → S)} {fStar : S × A → S}
    (hfStar : fStar ∈ F) (π : ℕ → Fin H → S → A) (s₀ : ℕ → S) (t : ℕ) :
    fStar ∈ consistentModels F fStar π s₀ t :=
  ⟨hfStar, fun _ _ => rfl⟩

/-- Per-episode clairvoyant regret at episode `t`. -/
def epRegret (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (fStar : S × A → S) (π : ℕ → Fin H → S → A) (s₀ : ℕ → S) (t : ℕ) : ℝ :=
  optimalReturn R fStar (s₀ t) - episodeReturn R fStar (π t) (s₀ t)

/-- If episode `t` is `ε t`-optimistic and executes identically to its optimistic model `fHat t`,
then its regret is at most `ε t`. -/
lemma epRegret_le_of_traj_eq
    {F : Set (S × A → S)} {fStar : S × A → S} (hfStar : fStar ∈ F)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ} {t : ℕ}
    (hopt : ∀ f ∈ consistentModels F fStar π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π t) (s₀ t) + ε t)
    (heq : trajState fStar (π t) (s₀ t) = trajState (fHat t) (π t) (s₀ t)) :
    epRegret R fStar π s₀ t ≤ ε t := by
  have hret_eq : episodeReturn R fStar (π t) (s₀ t) = episodeReturn R (fHat t) (π t) (s₀ t) := by
    have ha := trajAction_eq_of_trajState_eq heq
    simp [episodeReturn, heq, ha]
  have hle : optimalReturn R fStar (s₀ t) ≤ episodeReturn R fStar (π t) (s₀ t) + ε t := by
    unfold optimalReturn
    have hne : (Set.range (fun a : Fin H → A => episodeReturn R fStar (openLoop a) (s₀ t))).Nonempty :=
      ⟨_, ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
    refine csSup_le hne ?_
    rintro _ ⟨a, rfl⟩
    rw [hret_eq]
    exact hopt fStar (self_mem_consistentModels hfStar π s₀ t) (openLoop a) (hopen a)
  unfold epRegret
  linarith

/-- **Main Suboptimal-Episode Bound (General Finite-Eluder Dynamics)**:
Under near-optimistic planning with tolerances `ε t`, for EVERY horizon `H`, EVERY number of
episodes `N`, and EVERY (fixed or adversarially varying) start-state sequence `s₀`, at most `d`
episodes have regret strictly exceeding `ε t`. -/
theorem card_suboptimal_episodes_le
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {fStar : S × A → S} (hfStar : fStar ∈ F)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ}
    (hcons : ∀ t, fHat t ∈ consistentModels F fStar π s₀ t)
    (hopt : ∀ t, ∀ f ∈ consistentModels F fStar π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter (fun t => ε t < epRegret R fStar π s₀ t)).card ≤ d := by
  classical
  let bad := (Finset.range N).filter (fun t => ε t < epRegret R fStar π s₀ t)
  let e : Fin bad.card ≃o bad := bad.orderIsoOfFin rfl
  have hdiv : ∀ i : Fin bad.card,
      ∃ h : Fin H, fStar (trajPair fStar (π (e i).1) (s₀ (e i).1) h) ≠
        fHat (e i).1 (trajPair fStar (π (e i).1) (s₀ (e i).1) h) := by
    intro i
    have hgt : ε (e i).1 < epRegret R fStar π s₀ (e i).1 := (Finset.mem_filter.mp (e i).2).2
    have hne : trajState fStar (π (e i).1) (s₀ (e i).1) ≠
        trajState (fHat (e i).1) (π (e i).1) (s₀ (e i).1) := by
      intro heq
      have hle := epRegret_le_of_traj_eq hfStar hopen (hopt (e i).1) heq
      linarith
    rcases exists_first_divergence hne with ⟨h, _, hdis⟩
    exact ⟨h, hdis⟩
  let z : Fin bad.card → S × A := fun i =>
    trajPair fStar (π (e i).1) (s₀ (e i).1) (Classical.choose (hdiv i))
  have helud : IsEluderSeq F z := by
    intro i
    refine ⟨fStar, hfStar, fHat (e i).1, (hcons (e i).1).1, ?_, Classical.choose_spec (hdiv i)⟩
    rintro x ⟨j, hj, rfl⟩
    have hlt : (e j).1 < (e i).1 := e.strictMono hj
    have hobs : z j ∈ observedBefore fStar π s₀ (e i).1 :=
      ⟨(e j).1, hlt, Classical.choose (hdiv j), rfl⟩
    exact ((hcons (e i).1).2 (z j) hobs).symm
  exact hdim z helud

/-- **Total Regret Bound (General Finite-Eluder Dynamics, Exact or Near-Maximizers)**:
If single-episode regret is bounded by `Δ ≥ 0` and `ε t ≥ 0`, then for every `N` and `H`:
`∑_{t < N} regret_t ≤ d * Δ + ∑_{t < N} ε_t`. -/
theorem total_regret_le
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {fStar : S × A → S} (hfStar : fStar ∈ F)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ}
    (hε : ∀ t, 0 ≤ ε t)
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ) (hΔ : ∀ t, epRegret R fStar π s₀ t ≤ Δ)
    (hcons : ∀ t, fHat t ∈ consistentModels F fStar π s₀ t)
    (hopt : ∀ t, ∀ f ∈ consistentModels F fStar π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ∑ t ∈ Finset.range N, epRegret R fStar π s₀ t ≤
      (d : ℝ) * Δ + ∑ t ∈ Finset.range N, ε t := by
  classical
  let bad := (Finset.range N).filter (fun t => ε t < epRegret R fStar π s₀ t)
  let good := (Finset.range N).filter (fun t => ¬ ε t < epRegret R fStar π s₀ t)
  have hsplit : ∑ t ∈ Finset.range N, epRegret R fStar π s₀ t =
      (∑ t ∈ bad, epRegret R fStar π s₀ t) + ∑ t ∈ good, epRegret R fStar π s₀ t :=
    (Finset.sum_filter_add_sum_filter_not (Finset.range N)
      (fun t => ε t < epRegret R fStar π s₀ t) (epRegret R fStar π s₀)).symm
  have hbad_card : bad.card ≤ d :=
    card_suboptimal_episodes_le hdim hfStar hopen hcons hopt N
  have hbad_sum : ∑ t ∈ bad, epRegret R fStar π s₀ t ≤ (d : ℝ) * Δ := by
    calc ∑ t ∈ bad, epRegret R fStar π s₀ t
        ≤ ∑ _t ∈ bad, Δ := Finset.sum_le_sum (fun t _ => hΔ t)
      _ = (bad.card : ℝ) * Δ := by simp
      _ ≤ (d : ℝ) * Δ := mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hbad_card) hΔ0
  have hgood_sum : ∑ t ∈ good, epRegret R fStar π s₀ t ≤ ∑ t ∈ Finset.range N, ε t := by
    calc ∑ t ∈ good, epRegret R fStar π s₀ t
        ≤ ∑ t ∈ good, ε t := Finset.sum_le_sum (fun t ht => not_lt.mp (Finset.mem_filter.mp ht).2)
      _ ≤ ∑ t ∈ Finset.range N, ε t :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun t _ _ => hε t)
  linarith

/-- Geometric tolerance schedule `ε t = δ / 2^(t + 1)` has partial sums `< δ` for every `N`. -/
lemma sum_geom_tol_le {δ : ℝ} (hδ : 0 ≤ δ) (N : ℕ) :
    ∑ t ∈ Finset.range N, δ / (2 : ℝ) ^ (t + 1) ≤ δ := by
  have hgeom : ∀ n : ℕ, ∑ t ∈ Finset.range n, (1 / 2 : ℝ) ^ (t + 1) = 1 - (1 / 2 : ℝ) ^ n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih]
      ring
  have hsum : ∑ t ∈ Finset.range N, δ / (2 : ℝ) ^ (t + 1) =
      δ * ∑ t ∈ Finset.range N, (1 / 2 : ℝ) ^ (t + 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro t _
    rw [one_div, inv_pow, div_eq_mul_inv]
  rw [hsum, hgeom N]
  have hpow : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ N := by positivity
  nlinarith

/-- Exact-maximizer corollary (`ε = 0`): at most `d` strictly suboptimal episodes, and total
regret `≤ d * Δ` for every `N`, every `H`, and arbitrary varying start states. -/
theorem total_regret_exact_le
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {fStar : S × A → S} (hfStar : fStar ∈ F)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {π : ℕ → Fin H → S → A} {s₀ : ℕ → S}
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ) (hΔ : ∀ t, epRegret R fStar π s₀ t ≤ Δ)
    (hcons : ∀ t, fHat t ∈ consistentModels F fStar π s₀ t)
    (hopt : ∀ t, ∀ f ∈ consistentModels F fStar π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π t) (s₀ t))
    (N : ℕ) :
    ((Finset.range N).filter (fun t => 0 < epRegret R fStar π s₀ t)).card ≤ d ∧
    ∑ t ∈ Finset.range N, epRegret R fStar π s₀ t ≤ (d : ℝ) * Δ := by
  have hopt' : ∀ t, ∀ f ∈ consistentModels F fStar π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π t) (s₀ t) + (fun _ => (0 : ℝ)) t := by
    intro t f hf p hp
    simpa using hopt t f hf p hp
  refine ⟨card_suboptimal_episodes_le hdim hfStar hopen hcons hopt' N, ?_⟩
  have hreg := total_regret_le hdim hfStar hopen (fun _ => le_rfl) hΔ0 hΔ hcons hopt' N
  simpa using hreg

/-- **Specialization to Vector-Valued Linear Dynamics `s' = W φ(s, a)`**:
For ANY vector space `V` (any dimension, even infinite-dimensional), feature map `φ : V × A → E`
with `d = finrank K E`, and ANY subclass `W₀` of linear maps `E →ₗ[K] V`, optimistic planning
has at most `d` suboptimal episodes and total regret `≤ d * Δ` (or `+ δ` with geometric
near-maximizers), independent of `dim(V)`, `H`, `N`, return landscape `R`, and start states `s₀`. -/
theorem linear_mdp_suboptimal_and_regret
    {K E V : Type*} [Field K] [AddCommGroup E] [Module K E] [Module.Finite K E]
    [AddCommGroup V] [Module K V]
    (φ : V × A → E) (W₀ : Set (E →ₗ[K] V))
    {WStar : E →ₗ[K] V} (hWStar : WStar ∈ W₀)
    {R : (Fin (H + 1) → V) → (Fin H → A) → ℝ}
    {Pol : Set (Fin H → V → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {WHat : ℕ → E →ₗ[K] V} {π : ℕ → Fin H → V → A} {s₀ : ℕ → V} {ε : ℕ → ℝ}
    (hε : ∀ t, 0 ≤ ε t)
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ t, epRegret R (fun z => WStar (φ z)) π s₀ t ≤ Δ)
    (hWcons : ∀ t, WHat t ∈ W₀ ∧
      ∀ z ∈ observedBefore (fun z => WStar (φ z)) π s₀ t, WHat t (φ z) = WStar (φ z))
    (hopt : ∀ t, ∀ W ∈ W₀,
      (∀ z ∈ observedBefore (fun z => WStar (φ z)) π s₀ t, W (φ z) = WStar (φ z)) →
      ∀ p ∈ Pol,
        episodeReturn R (fun z => W (φ z)) p (s₀ t) ≤
          episodeReturn R (fun z => WHat t (φ z)) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter (fun t => ε t < epRegret R (fun z => WStar (φ z)) π s₀ t)).card ≤
      Module.finrank K E ∧
    ∑ t ∈ Finset.range N, epRegret R (fun z => WStar (φ z)) π s₀ t ≤
      (Module.finrank K E : ℝ) * Δ + ∑ t ∈ Finset.range N, ε t := by
  let F : Set (V × A → V) := {f | ∃ W ∈ W₀, ∀ z, f z = W (φ z)}
  have hdim : EluderDimLe F (Module.finrank K E) :=
    EluderDimLe.mono (by rintro f ⟨W, _, hf⟩; exact ⟨W, hf⟩)
      (eluderDimLe_linear (K := K) (E := E) (V := V) φ)
  have hfStar : (fun z => WStar (φ z)) ∈ F := ⟨WStar, hWStar, fun _ => rfl⟩
  have hcons : ∀ t, (fun z => WHat t (φ z)) ∈ consistentModels F (fun z => WStar (φ z)) π s₀ t := by
    intro t
    exact ⟨⟨WHat t, (hWcons t).1, fun _ => rfl⟩, (hWcons t).2⟩
  have hopt' : ∀ t, ∀ f ∈ consistentModels F (fun z => WStar (φ z)) π s₀ t, ∀ p ∈ Pol,
      episodeReturn R f p (s₀ t) ≤
        episodeReturn R (fun z => WHat t (φ z)) (π t) (s₀ t) + ε t := by
    intro t f ⟨⟨W, hW₀, hfW⟩, hagree⟩ p hp
    have hf_eq : f = fun z => W (φ z) := funext hfW
    rw [hf_eq] at hagree ⊢
    exact hopt t W hW₀ hagree p hp
  exact ⟨card_suboptimal_episodes_le hdim hfStar hopen hcons hopt' N,
    total_regret_le hdim hfStar hopen hε hΔ0 hΔ hcons hopt' N⟩

end OptimisticPlanning

/-! ## Section 4: Existence of Near-Maximizers and Compactness Existence of Exact Maximizers -/

section Existence

variable {S A : Type*} {H : ℕ}

/-- **Existence of Near-Maximizers (No Compactness Needed)**:
For ANY nonempty set of consistent models `C`, nonempty policy class `Pol`, bounded-above
return functional `R`, and any tolerance `ε > 0`, there exists a pair `(fHat, π) ∈ C × Pol`
within `ε` of the optimistic supremum. -/
theorem exists_near_optimistic_pair
    {C : Set (S × A → S)} (hC : C.Nonempty)
    {Pol : Set (Fin H → S → A)} (hPol : Pol.Nonempty)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR : BddAbove (Set.range (Function.uncurry R)))
    (s₀ : S) {ε : ℝ} (hε : 0 < ε) :
    ∃ fHat ∈ C, ∃ π ∈ Pol, ∀ f ∈ C, ∀ p ∈ Pol,
      episodeReturn R f p s₀ ≤ episodeReturn R fHat π s₀ + ε := by
  let vals : Set ℝ := {v | ∃ f ∈ C, ∃ p ∈ Pol, episodeReturn R f p s₀ = v}
  have hne : vals.Nonempty := by
    rcases hC with ⟨f, hf⟩
    rcases hPol with ⟨p, hp⟩
    exact ⟨episodeReturn R f p s₀, f, hf, p, hp, rfl⟩
  have hbdd : BddAbove vals := by
    rcases hR with ⟨M, hM⟩
    refine ⟨M, ?_⟩
    rintro v ⟨f, _, p, _, rfl⟩
    exact hM ⟨(trajState f p s₀, trajAction f p s₀), rfl⟩
  have hlt : sSup vals - ε < sSup vals := by linarith
  rcases exists_lt_of_lt_csSup hne hlt with ⟨v, ⟨fHat, hfHat, π, hπ, rfl⟩, hv⟩
  refine ⟨fHat, hfHat, π, hπ, fun f hf p hp => ?_⟩
  have hle : episodeReturn R f p s₀ ≤ sSup vals := le_csSup hbdd ⟨f, hf, p, hp, rfl⟩
  linarith

/-- Continuity of the open-loop `n`-step rollout map `(θ, a) ↦ s_n`. -/
lemma continuous_rolloutStateNat_openLoop
    {Θ : Type*} [TopologicalSpace Θ] [TopologicalSpace S] [TopologicalSpace A]
    (model : Θ → S × A → S)
    (hmodel : Continuous (fun p : Θ × S × A => model p.1 p.2))
    (s₀ : S) (n : ℕ) :
    Continuous (fun p : Θ × (Fin H → A) => rolloutStateNat (model p.1) (openLoop p.2) s₀ n) := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
    by_cases hn : n < H
    · have heq : (fun p : Θ × (Fin H → A) => rolloutStateNat (model p.1) (openLoop p.2) s₀ (n + 1)) =
          fun p => model p.1 (rolloutStateNat (model p.1) (openLoop p.2) s₀ n, p.2 ⟨n, hn⟩) := by
        funext p
        simp [rolloutStateNat, hn, openLoop]
      rw [heq]
      exact hmodel.comp (continuous_fst.prodMk (ih.prodMk ((continuous_apply ⟨n, hn⟩).comp continuous_snd)))
    · have heq : (fun p : Θ × (Fin H → A) => rolloutStateNat (model p.1) (openLoop p.2) s₀ (n + 1)) =
          fun p => rolloutStateNat (model p.1) (openLoop p.2) s₀ n := by
        funext p
        simp [rolloutStateNat, hn]
      rw [heq]
      exact ih

/-- **Compactness Existence Theorem for Exact Optimistic Maximizers**:
If the parameter class `W₀ ⊆ Θ` is compact, the action space `A` is compact and nonempty,
`S` is Hausdorff (`T2Space`), `(θ, s, a) ↦ model θ (s, a)` is continuous, and the trajectory
return `R` is continuous, then for ANY finite observation list `hist` satisfied by some
`θStar ∈ W₀` and ANY start state `s₀`, the consistent subset `C ⊆ W₀` is compact and nonempty,
and an EXACT maximizing pair `(θHat, aHat) ∈ C × (Fin H → A)` exists. -/
theorem exists_exact_optimistic_plan
    {Θ : Type*} [TopologicalSpace Θ] [TopologicalSpace S] [T2Space S]
    [TopologicalSpace A] [CompactSpace A] [Nonempty A]
    (model : Θ → S × A → S)
    (hmodel : Continuous (fun p : Θ × S × A => model p.1 p.2))
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (hR : Continuous (Function.uncurry R))
    (W₀ : Set Θ) (hW₀ : IsCompact W₀)
    (hist : List ((S × A) × S))
    {θStar : Θ} (hθStar : θStar ∈ W₀)
    (hhist : ∀ o ∈ hist, model θStar o.1 = o.2)
    (s₀ : S) :
    let C : Set Θ := {θ ∈ W₀ | ∀ o ∈ hist, model θ o.1 = o.2}
    IsCompact C ∧
    ∃ θHat ∈ C, ∃ aHat : Fin H → A, ∀ θ ∈ C, ∀ a : Fin H → A,
      episodeReturn R (model θ) (openLoop a) s₀ ≤
        episodeReturn R (model θHat) (openLoop aHat) s₀ := by
  classical
  intro C
  have hclosed : IsClosed {θ : Θ | ∀ o ∈ hist, model θ o.1 = o.2} := by
    have heq : {θ : Θ | ∀ o ∈ hist, model θ o.1 = o.2} =
        ⋂ o ∈ hist.toFinset, {θ : Θ | model θ o.1 = o.2} := by
      ext θ
      simp
    rw [heq]
    refine isClosed_biInter fun o _ => ?_
    exact isClosed_eq (hmodel.comp (continuous_id.prodMk continuous_const)) continuous_const
  have hC_compact : IsCompact C := hW₀.inter_right hclosed
  have hC_ne : C.Nonempty := ⟨θStar, hθStar, hhist⟩
  have hprod_compact : IsCompact (C ×ˢ (Set.univ : Set (Fin H → A))) :=
    hC_compact.prod isCompact_univ
  have hprod_ne : (C ×ˢ (Set.univ : Set (Fin H → A))).Nonempty :=
    hC_ne.prod Set.univ_nonempty
  have hcont_state : Continuous (fun p : Θ × (Fin H → A) => trajState (model p.1) (openLoop p.2) s₀) :=
    continuous_pi (fun h => continuous_rolloutStateNat_openLoop model hmodel s₀ h.1)
  have hcont_act : Continuous (fun p : Θ × (Fin H → A) => trajAction (model p.1) (openLoop p.2) s₀) := by
    have heq : (fun p : Θ × (Fin H → A) => trajAction (model p.1) (openLoop p.2) s₀) = Prod.snd := by
      funext p h
      rfl
    rw [heq]
    exact continuous_snd
  have hcont_ret : Continuous (fun p : Θ × (Fin H → A) => episodeReturn R (model p.1) (openLoop p.2) s₀) :=
    hR.comp (hcont_state.prodMk hcont_act)
  rcases hprod_compact.exists_isMaxOn hprod_ne hcont_ret.continuousOn with ⟨⟨θHat, aHat⟩, ⟨hθHat, _⟩, hmax⟩
  refine ⟨hC_compact, θHat, hθHat, aHat, fun θ hθ a => ?_⟩
  exact hmax (show (θ, a) ∈ C ×ˢ (Set.univ : Set (Fin H → A)) from ⟨hθ, Set.mem_univ a⟩)

/-- Specialization of compactness existence to vector-valued continuous linear dynamics
`s' = W φ(s, a)` with `W ∈ W₀ ⊆ (E →L[ℝ] S)`. -/
theorem exists_exact_optimistic_plan_linear
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup S] [NormedSpace ℝ S]
    [TopologicalSpace A] [CompactSpace A] [Nonempty A]
    (φ : S × A → E) (hφ : Continuous φ)
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (hR : Continuous (Function.uncurry R))
    (W₀ : Set (E →L[ℝ] S)) (hW₀ : IsCompact W₀)
    (hist : List ((S × A) × S))
    {WStar : E →L[ℝ] S} (hWStar : WStar ∈ W₀)
    (hhist : ∀ o ∈ hist, WStar (φ o.1) = o.2)
    (s₀ : S) :
    let C : Set (E →L[ℝ] S) := {W ∈ W₀ | ∀ o ∈ hist, W (φ o.1) = o.2}
    IsCompact C ∧
    ∃ WHat ∈ C, ∃ aHat : Fin H → A, ∀ W ∈ C, ∀ a : Fin H → A,
      episodeReturn R (fun z => W (φ z)) (openLoop a) s₀ ≤
        episodeReturn R (fun z => WHat (φ z)) (openLoop aHat) s₀ := by
  have hmodel : Continuous (fun p : (E →L[ℝ] S) × S × A => p.1 (φ p.2)) :=
    (isBoundedBilinearMap_apply (𝕜 := ℝ) (E := E) (F := S)).continuous.comp
      (continuous_fst.prodMk (hφ.comp continuous_snd))
  exact exists_exact_optimistic_plan (fun W z => W (φ z)) hmodel R hR W₀ hW₀ hist hWStar hhist s₀

end Existence

/-! ## Section 5: Unknown Linear and General Finite-Eluder Rewards -/

section UnknownReward

variable {S A : Type*} {H : ℕ}

/-- **Regime 1: Unknown Per-Step Reward (General Finite-Eluder Joint Class)**
Agent observes `(s_h, a_h, s_{h+1}, r_h)` at every step. If the joint transition-reward class
`F_joint ⊆ (S × A → S × ℝ)` has exact eluder dimension at most `d`, then optimistic planning over
consistent `(f, r)` has at most `d` episodes with regret `> ε t`. -/
theorem card_suboptimal_unknown_step_reward_joint_le
    {F_joint : Set (S × A → S × ℝ)} {d : ℕ} (hdim : EluderDimLe F_joint d)
    {fStar : S × A → S} {rStar : S × A → ℝ}
    (hStar : (fun z => (fStar z, rStar z)) ∈ F_joint)
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {rHat : ℕ → S × A → ℝ}
    {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ}
    (hcons : ∀ t, (fun z => (fHat t z, rHat t z)) ∈ F_joint ∧
      ∀ z ∈ observedBefore fStar π s₀ t, fHat t z = fStar z ∧ rHat t z = rStar z)
    (hopt : ∀ t, ∀ f r, (fun z => (f z, r z)) ∈ F_joint →
      (∀ z ∈ observedBefore fStar π s₀ t, f z = fStar z ∧ r z = rStar z) →
      ∀ p ∈ Pol,
        episodeReturn (addReturn r) f p (s₀ t) ≤
          episodeReturn (addReturn (rHat t)) (fHat t) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter
      (fun t => ε t < epRegret (addReturn rStar) fStar π s₀ t)).card ≤ d := by
  classical
  let bad := (Finset.range N).filter (fun t => ε t < epRegret (addReturn rStar) fStar π s₀ t)
  let e : Fin bad.card ≃o bad := bad.orderIsoOfFin rfl
  have hdiv : ∀ i : Fin bad.card,
      ∃ h : Fin H,
        let z := trajPair fStar (π (e i).1) (s₀ (e i).1) h
        (fStar z, rStar z) ≠ (fHat (e i).1 z, rHat (e i).1 z) := by
    intro i
    have hgt : ε (e i).1 < epRegret (addReturn rStar) fStar π s₀ (e i).1 :=
      (Finset.mem_filter.mp (e i).2).2
    by_cases htraj : trajState fStar (π (e i).1) (s₀ (e i).1) =
        trajState (fHat (e i).1) (π (e i).1) (s₀ (e i).1)
    · -- Trajectories coincide, so step rewards must disagree at some step `h`
      have hret_neq : episodeReturn (addReturn rStar) fStar (π (e i).1) (s₀ (e i).1) ≠
          episodeReturn (addReturn (rHat (e i).1)) (fHat (e i).1) (π (e i).1) (s₀ (e i).1) := by
        intro hret_eq
        have hle : optimalReturn (addReturn (H := H) rStar) fStar (s₀ (e i).1) ≤
            episodeReturn (addReturn (H := H) rStar) fStar (π (e i).1) (s₀ (e i).1) + ε (e i).1 := by
          unfold optimalReturn
          have hne : (Set.range (fun a : Fin H → A =>
              episodeReturn (addReturn (H := H) rStar) fStar (openLoop a) (s₀ (e i).1))).Nonempty :=
            ⟨_, ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
          refine csSup_le hne ?_
          rintro _ ⟨a, rfl⟩
          rw [hret_eq]
          exact hopt (e i).1 fStar rStar hStar (fun _ _ => ⟨rfl, rfl⟩) (openLoop a) (hopen a)
        unfold epRegret at hgt
        linarith
      have hact_eq := trajAction_eq_of_trajState_eq htraj
      have hex_r : ∃ h : Fin H,
          rStar (trajPair fStar (π (e i).1) (s₀ (e i).1) h) ≠
          rHat (e i).1 (trajPair fStar (π (e i).1) (s₀ (e i).1) h) := by
        by_contra hall
        push Not at hall
        apply hret_neq
        unfold episodeReturn addReturn
        rw [htraj, hact_eq]
        refine Finset.sum_congr rfl fun h _ => ?_
        have hp := hall h
        simpa [trajPair, htraj, hact_eq] using hp
      rcases hex_r with ⟨h, hrne⟩
      exact ⟨h, fun heq => hrne (congrArg Prod.snd heq)⟩
    · -- Trajectories diverge: first divergence step gives `fStar z ≠ fHat z`
      rcases exists_first_divergence htraj with ⟨h, _, hfne⟩
      exact ⟨h, fun heq => hfne (congrArg Prod.fst heq)⟩
  let z : Fin bad.card → S × A := fun i =>
    trajPair fStar (π (e i).1) (s₀ (e i).1) (Classical.choose (hdiv i))
  have helud : IsEluderSeq F_joint z := by
    intro i
    refine ⟨fun x => (fStar x, rStar x), hStar,
      fun x => (fHat (e i).1 x, rHat (e i).1 x), (hcons (e i).1).1, ?_,
      Classical.choose_spec (hdiv i)⟩
    rintro x ⟨j, hj, rfl⟩
    have hlt : (e j).1 < (e i).1 := e.strictMono hj
    have hobs : z j ∈ observedBefore fStar π s₀ (e i).1 :=
      ⟨(e j).1, hlt, Classical.choose (hdiv j), rfl⟩
    have hpair := (hcons (e i).1).2 (z j) hobs
    exact Prod.ext hpair.1.symm hpair.2.symm
  exact hdim z helud

/-- **Regime 1a: Separate Transition and Per-Step Reward Classes (`d_T + d_r`)**:
For independent classes `F_T` (`EluderDimLe F_T d_T`) and `F_r` (`EluderDimLe F_r d_r`),
optimistic planning has at most `d_T + d_r` suboptimal episodes. -/
theorem card_suboptimal_unknown_step_reward_le
    {F_T : Set (S × A → S)} {d_T : ℕ} (hdimT : EluderDimLe F_T d_T)
    {F_r : Set (S × A → ℝ)} {d_r : ℕ} (hdimr : EluderDimLe F_r d_r)
    {fStar : S × A → S} (hfStar : fStar ∈ F_T)
    {rStar : S × A → ℝ} (hrStar : rStar ∈ F_r)
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {rHat : ℕ → S × A → ℝ}
    {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ}
    (hcons : ∀ t, fHat t ∈ F_T ∧ rHat t ∈ F_r ∧
      ∀ z ∈ observedBefore fStar π s₀ t, fHat t z = fStar z ∧ rHat t z = rStar z)
    (hopt : ∀ t, ∀ f ∈ F_T, ∀ r ∈ F_r,
      (∀ z ∈ observedBefore fStar π s₀ t, f z = fStar z ∧ r z = rStar z) →
      ∀ p ∈ Pol,
        episodeReturn (addReturn r) f p (s₀ t) ≤
          episodeReturn (addReturn (rHat t)) (fHat t) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter
      (fun t => ε t < epRegret (addReturn rStar) fStar π s₀ t)).card ≤ d_T + d_r := by
  let F_joint : Set (S × A → S × ℝ) :=
    {g | ∃ f ∈ F_T, ∃ r ∈ F_r, ∀ z, g z = (f z, r z)}
  have hdim : EluderDimLe F_joint (d_T + d_r) := eluderDimLe_prod hdimT hdimr
  refine card_suboptimal_unknown_step_reward_joint_le (fHat := fHat) (rHat := rHat)
    hdim ⟨fStar, hfStar, rStar, hrStar, fun _ => rfl⟩ hopen ?_ ?_ N
  · intro t
    exact ⟨⟨fHat t, (hcons t).1, rHat t, (hcons t).2.1, fun _ => rfl⟩, (hcons t).2.2⟩
  · intro t f r ⟨f', hf', r', hr', hfg⟩ hagree p hp
    have hf_eq : f = f' := funext fun z => congrArg Prod.fst (hfg z)
    have hr_eq : r = r' := funext fun z => congrArg Prod.snd (hfg z)
    subst hf_eq; subst hr_eq
    exact hopt t f hf' r hr' hagree p hp

/-- **Regime 1b: Shared-Feature Linear Dynamics + Linear Step Reward (`d`, NOT `2d`!)**:
When `s' = W φ(s, a)` and `r(s, a) = θ φ(s, a)` share the SAME feature map `φ : V × A → E`,
the joint map `(s', r) = (W, θ) φ(s, a)` is a single linear map `E →ₗ[ℝ] (V × ℝ)`, so the bound
remains `Module.finrank ℝ E` (no factor of 2!). -/
theorem linear_unknown_step_reward_shared
    {E V : Type*} [AddCommGroup E] [Module ℝ E] [Module.Finite ℝ E]
    [AddCommGroup V] [Module ℝ V]
    (φ : V × A → E)
    (W₀ : Set (E →ₗ[ℝ] V)) (Θ₀ : Set (E →ₗ[ℝ] ℝ))
    {WStar : E →ₗ[ℝ] V} (hWStar : WStar ∈ W₀)
    {θStar : E →ₗ[ℝ] ℝ} (hθStar : θStar ∈ Θ₀)
    {Pol : Set (Fin H → V → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {WHat : ℕ → E →ₗ[ℝ] V} {θHat : ℕ → E →ₗ[ℝ] ℝ}
    {π : ℕ → Fin H → V → A} {s₀ : ℕ → V} {ε : ℕ → ℝ}
    (hcons : ∀ t, WHat t ∈ W₀ ∧ θHat t ∈ Θ₀ ∧
      ∀ z ∈ observedBefore (fun z => WStar (φ z)) π s₀ t,
        WHat t (φ z) = WStar (φ z) ∧ θHat t (φ z) = θStar (φ z))
    (hopt : ∀ t, ∀ W ∈ W₀, ∀ θ ∈ Θ₀,
      (∀ z ∈ observedBefore (fun z => WStar (φ z)) π s₀ t,
        W (φ z) = WStar (φ z) ∧ θ (φ z) = θStar (φ z)) →
      ∀ p ∈ Pol,
        episodeReturn (addReturn (fun z => θ (φ z))) (fun z => W (φ z)) p (s₀ t) ≤
          episodeReturn (addReturn (fun z => θHat t (φ z))) (fun z => WHat t (φ z)) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter
      (fun t => ε t < epRegret (addReturn (fun z => θStar (φ z)))
        (fun z => WStar (φ z)) π s₀ t)).card ≤ Module.finrank ℝ E := by
  let F_joint : Set (V × A → V × ℝ) :=
    {g | ∃ W ∈ W₀, ∃ θ ∈ Θ₀, ∀ z, g z = (W (φ z), θ (φ z))}
  have hdim : EluderDimLe F_joint (Module.finrank ℝ E) :=
    EluderDimLe.mono
      (by
        rintro g ⟨W, _, θ, _, hg⟩
        exact ⟨W.prod θ, fun z => by simpa [LinearMap.prod_apply] using hg z⟩)
      (eluderDimLe_linear (K := ℝ) (E := E) (V := V × ℝ) φ)
  refine card_suboptimal_unknown_step_reward_joint_le
    (fHat := fun t z => WHat t (φ z)) (rHat := fun t z => θHat t (φ z))
    hdim ⟨WStar, hWStar, θStar, hθStar, fun _ => rfl⟩ hopen ?_ ?_ N
  · intro t
    exact ⟨⟨WHat t, (hcons t).1, θHat t, (hcons t).2.1, fun _ => rfl⟩, (hcons t).2.2⟩
  · intro t f r ⟨W, hW, θ, hθ, hfg⟩ hagree p hp
    have hf_eq : f = fun z => W (φ z) := funext fun z => congrArg Prod.fst (hfg z)
    have hr_eq : r = fun z => θ (φ z) := funext fun z => congrArg Prod.snd (hfg z)
    subst hf_eq; subst hr_eq
    exact hopt t W hW θ hθ hagree p hp

/-- **Regime 2: Episode-End-Only (Trajectory-Level) Unknown Reward Feedback (`d_T + d_R`)**:
Agent observes transitions `(s_h, a_h, s_{h+1})` at each step, and ONLY observes the total episode
return `RStar (states, actions)` at the end of each episode (not individual step rewards).
Still at most `d_T + d_R` suboptimal episodes! -/
theorem card_suboptimal_unknown_traj_reward_le
    {F_T : Set (S × A → S)} {d_T : ℕ} (hdimT : EluderDimLe F_T d_T)
    {F_R : Set ((Fin (H + 1) → S) × (Fin H → A) → ℝ)} {d_R : ℕ} (hdimR : EluderDimLe F_R d_R)
    {fStar : S × A → S} (hfStar : fStar ∈ F_T)
    {RStar : (Fin (H + 1) → S) × (Fin H → A) → ℝ} (hRStar : RStar ∈ F_R)
    {Pol : Set (Fin H → S → A)} (hopen : ∀ a : Fin H → A, openLoop a ∈ Pol)
    [Nonempty A]
    {fHat : ℕ → S × A → S} {RHat : ℕ → (Fin (H + 1) → S) × (Fin H → A) → ℝ}
    {π : ℕ → Fin H → S → A} {s₀ : ℕ → S} {ε : ℕ → ℝ}
    (hconsT : ∀ t, fHat t ∈ F_T ∧
      ∀ z ∈ observedBefore fStar π s₀ t, fHat t z = fStar z)
    (hconsR : ∀ t, RHat t ∈ F_R ∧
      ∀ k < t,
        RHat t (trajState fStar (π k) (s₀ k), trajAction fStar (π k) (s₀ k)) =
        RStar (trajState fStar (π k) (s₀ k), trajAction fStar (π k) (s₀ k)))
    (hopt : ∀ t, ∀ f ∈ F_T, ∀ R ∈ F_R,
      (∀ z ∈ observedBefore fStar π s₀ t, f z = fStar z) →
      (∀ k < t,
        R (trajState fStar (π k) (s₀ k), trajAction fStar (π k) (s₀ k)) =
        RStar (trajState fStar (π k) (s₀ k), trajAction fStar (π k) (s₀ k))) →
      ∀ p ∈ Pol,
        episodeReturn (Function.curry R) f p (s₀ t) ≤
          episodeReturn (Function.curry (RHat t)) (fHat t) (π t) (s₀ t) + ε t)
    (N : ℕ) :
    ((Finset.range N).filter
      (fun t => ε t < epRegret (Function.curry RStar) fStar π s₀ t)).card ≤ d_T + d_R := by
  classical
  let bad := (Finset.range N).filter
    (fun t => ε t < epRegret (Function.curry RStar) fStar π s₀ t)
  let I_T := bad.filter (fun t => trajState fStar (π t) (s₀ t) ≠ trajState (fHat t) (π t) (s₀ t))
  let I_R := bad.filter (fun t => trajState fStar (π t) (s₀ t) = trajState (fHat t) (π t) (s₀ t))
  have hcover : bad ⊆ I_T ∪ I_R := by
    intro t ht
    by_cases heq : trajState fStar (π t) (s₀ t) = trajState (fHat t) (π t) (s₀ t)
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨ht, heq⟩)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨ht, heq⟩)
  -- Bound `I_T.card ≤ d_T`
  have hcardT : I_T.card ≤ d_T := by
    let eT : Fin I_T.card ≃o I_T := I_T.orderIsoOfFin rfl
    have hdiv : ∀ i : Fin I_T.card,
        ∃ h : Fin H, fStar (trajPair fStar (π (eT i).1) (s₀ (eT i).1) h) ≠
          fHat (eT i).1 (trajPair fStar (π (eT i).1) (s₀ (eT i).1) h) := by
      intro i
      have hne := (Finset.mem_filter.mp (eT i).2).2
      rcases exists_first_divergence hne with ⟨h, _, hdis⟩
      exact ⟨h, hdis⟩
    let zT : Fin I_T.card → S × A := fun i =>
      trajPair fStar (π (eT i).1) (s₀ (eT i).1) (Classical.choose (hdiv i))
    refine hdimT zT (fun i => ?_)
    refine ⟨fStar, hfStar, fHat (eT i).1, (hconsT (eT i).1).1, ?_, Classical.choose_spec (hdiv i)⟩
    rintro x ⟨j, hj, rfl⟩
    have hlt : (eT j).1 < (eT i).1 := eT.strictMono hj
    have hobs : zT j ∈ observedBefore fStar π s₀ (eT i).1 :=
      ⟨(eT j).1, hlt, Classical.choose (hdiv j), rfl⟩
    exact ((hconsT (eT i).1).2 (zT j) hobs).symm
  -- Bound `I_R.card ≤ d_R`
  have hcardR : I_R.card ≤ d_R := by
    let eR : Fin I_R.card ≃o I_R := I_R.orderIsoOfFin rfl
    let τ : Fin I_R.card → (Fin (H + 1) → S) × (Fin H → A) := fun i =>
      (trajState fStar (π (eR i).1) (s₀ (eR i).1), trajAction fStar (π (eR i).1) (s₀ (eR i).1))
    refine hdimR τ (fun i => ?_)
    have hmem : (eR i).1 ∈ I_R := (eR i).2
    have hbad : (eR i).1 ∈ bad := (Finset.mem_filter.mp hmem).1
    have hgt : ε (eR i).1 < epRegret (Function.curry RStar) fStar π s₀ (eR i).1 :=
      (Finset.mem_filter.mp hbad).2
    have htraj : trajState fStar (π (eR i).1) (s₀ (eR i).1) =
        trajState (fHat (eR i).1) (π (eR i).1) (s₀ (eR i).1) :=
      (Finset.mem_filter.mp hmem).2
    have hact := trajAction_eq_of_trajState_eq htraj
    have hdis : RStar (τ i) ≠ RHat (eR i).1 (τ i) := by
      intro heq
      have hle : optimalReturn (Function.curry RStar) fStar (s₀ (eR i).1) ≤
          episodeReturn (Function.curry RStar) fStar (π (eR i).1) (s₀ (eR i).1) + ε (eR i).1 := by
        unfold optimalReturn
        have hne : (Set.range (fun a : Fin H → A =>
            episodeReturn (Function.curry RStar) fStar (openLoop a) (s₀ (eR i).1))).Nonempty :=
          ⟨_, ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
        refine csSup_le hne ?_
        rintro _ ⟨a, rfl⟩
        have hstep := hopt (eR i).1 fStar hfStar RStar hRStar (fun _ _ => rfl) (fun _ _ => rfl)
          (openLoop a) (hopen a)
        have hret_eq : episodeReturn (Function.curry RStar) fStar (π (eR i).1) (s₀ (eR i).1) =
            episodeReturn (Function.curry (RHat (eR i).1)) (fHat (eR i).1) (π (eR i).1) (s₀ (eR i).1) := by
          unfold episodeReturn Function.curry
          rw [← htraj, ← hact]
          exact heq
        linarith
      unfold epRegret at hgt
      linarith
    refine ⟨RStar, hRStar, RHat (eR i).1, (hconsR (eR i).1).1, ?_, hdis⟩
    rintro x ⟨j, hj, rfl⟩
    have hlt : (eR j).1 < (eR i).1 := eR.strictMono hj
    exact ((hconsR (eR i).1).2 (eR j).1 hlt).symm
  calc bad.card ≤ (I_T ∪ I_R).card := Finset.card_le_card hcover
    _ ≤ I_T.card + I_R.card := Finset.card_union_le I_T I_R
    _ ≤ d_T + d_R := Nat.add_le_add hcardT hcardR

/-- Specialization of Regime 2: linear trajectory-sum reward `∑ h, θ (ψ (s_h, a_h))` has
exact eluder dimension at most `Module.finrank ℝ E_r` (even with episode-end-only feedback!). -/
theorem eluderDimLe_linear_traj_sum
    {E_r : Type*} [AddCommGroup E_r] [Module ℝ E_r] [Module.Finite ℝ E_r]
    (ψ : S × A → E_r) :
    EluderDimLe
      {R : (Fin (H + 1) → S) × (Fin H → A) → ℝ |
        ∃ θ : E_r →ₗ[ℝ] ℝ, ∀ τ, R τ = ∑ h : Fin H, θ (ψ (τ.1 h.castSucc, τ.2 h))}
      (Module.finrank ℝ E_r) := by
  let Ψ : (Fin (H + 1) → S) × (Fin H → A) → E_r :=
    fun τ => ∑ h : Fin H, ψ (τ.1 h.castSucc, τ.2 h)
  have hlin : EluderDimLe {f : (Fin (H + 1) → S) × (Fin H → A) → ℝ |
      ∃ θ : E_r →ₗ[ℝ] ℝ, ∀ τ, f τ = θ (Ψ τ)} (Module.finrank ℝ E_r) :=
    eluderDimLe_linear (K := ℝ) (E := E_r) (V := ℝ) Ψ
  intro k z hz
  refine hlin z (fun i => (hz i).mono_class ?_)
  rintro R ⟨θ, hR⟩
  exact ⟨θ, fun τ => by simp [hR τ, Ψ, map_sum]⟩

end UnknownReward

/-! ## Section 6: Bayes-Adaptive MDP (BAMDP) Additive Bound -/

section BAMDP

variable {S A : Type*} {H : ℕ}

/-- A fully general causal (history-dependent, intra-episode adaptive) deterministic policy:
at episode `t`, given the observed transitions of episodes `< t`, the current start state `s₀`,
step `h : Fin H`, and the current episode's state prefix `[s_0, ..., s_h]`, chooses action `a_h`. -/
structure AdaptivePolicy (S A : Type*) (H : ℕ) where
  act : (t : ℕ) → List (List ((S × A) × S)) → S → (h : Fin H) → List S → A

/-- Within-episode adaptive execution tracking `(current_state, state_prefix)`. -/
def adaptiveTrace (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S) :
    ℕ → S × List S
  | 0 => (s₀, [s₀])
  | n + 1 =>
      if hn : n < H then
        let p := adaptiveTrace f stepAct s₀ n
        let s' := f (p.1, stepAct ⟨n, hn⟩ p.2)
        (s', p.2 ++ [s'])
      else
        adaptiveTrace f stepAct s₀ n

def adaptiveState (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S)
    (h : Fin (H + 1)) : S :=
  (adaptiveTrace f stepAct s₀ h.1).1

def adaptiveAction (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S)
    (h : Fin H) : A :=
  stepAct h (adaptiveTrace f stepAct s₀ h.1).2

/-- Every intra-episode adaptive rollout in a deterministic world `f` follows the exact same
trajectory as the open-loop action sequence it generates. -/
lemma adaptiveState_eq_openLoop (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S) :
    adaptiveState f stepAct s₀ =
      trajState f (openLoop (adaptiveAction f stepAct s₀)) s₀ := by
  have hnat : ∀ n ≤ H,
      (adaptiveTrace f stepAct s₀ n).1 =
        rolloutStateNat f (openLoop (adaptiveAction f stepAct s₀)) s₀ n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n < H := hn
      simp only [adaptiveTrace, rolloutStateNat, hn', ↓reduceDIte, openLoop, adaptiveAction]
      rw [ih (Nat.le_of_lt hn')]
  funext h
  exact hnat h.1 (Nat.lt_succ_iff.mp h.2)

lemma adaptiveEpisodeReturn_le_optimalReturn
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (hR : BddAbove (Set.range (Function.uncurry R)))
    (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S) :
    R (adaptiveState f stepAct s₀) (adaptiveAction f stepAct s₀) ≤ optimalReturn R f s₀ := by
  have hs := adaptiveState_eq_openLoop f stepAct s₀
  have ha : adaptiveAction f stepAct s₀ =
      trajAction f (openLoop (adaptiveAction f stepAct s₀)) s₀ := rfl
  rw [hs, ha]
  exact episodeReturn_le_optimalReturn R hR f (openLoop (adaptiveAction f stepAct s₀)) s₀

/-- Observed transitions of one episode encoded as a list. -/
def episodeObsList (f : S × A → S) (stepAct : (h : Fin H) → List S → A) (s₀ : S) :
    List ((S × A) × S) :=
  List.ofFn fun h : Fin H =>
    let s := adaptiveState f stepAct s₀ h.castSucc
    let a := adaptiveAction f stepAct s₀ h
    ((s, a), f (s, a))

/-- Accumulated history (lists of transitions of episodes `0, ..., t - 1`) produced by running
causal policy `π` in world `f` with start-state sequence `s₀`. -/
def adaptiveHist (π : AdaptivePolicy S A H) (f : S × A → S) (s₀ : ℕ → S) :
    ℕ → List (List ((S × A) × S))
  | 0 => []
  | t + 1 =>
      let past := adaptiveHist π f s₀ t
      past ++ [episodeObsList f (π.act t past (s₀ t)) (s₀ t)]

/-- Realized return of causal policy `π` in episode `t`. -/
def adaptiveEpReturn (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (π : AdaptivePolicy S A H) (f : S × A → S) (s₀ : ℕ → S) (t : ℕ) : ℝ :=
  let stepAct := π.act t (adaptiveHist π f s₀ t) (s₀ t)
  R (adaptiveState f stepAct (s₀ t)) (adaptiveAction f stepAct (s₀ t))

/-- Total return of causal policy `π` over `N` episodes in world `f` with start states `s₀`. -/
def adaptiveTotalReturn (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (N : ℕ) (π : AdaptivePolicy S A H) (f : S × A → S) (s₀ : ℕ → S) : ℝ :=
  ∑ t ∈ Finset.range N, adaptiveEpReturn R π f s₀ t

/-- **Pointwise Clairvoyant Upper Bound**: EVERY causal intra-episode adaptive policy `π`
achieves total return at most `∑_{t < N} V*(f, s₀ t)` in EVERY world `f`. -/
theorem adaptiveTotalReturn_le_sum_optimal
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    (hR : BddAbove (Set.range (Function.uncurry R)))
    (N : ℕ) (π : AdaptivePolicy S A H) (f : S × A → S) (s₀ : ℕ → S) :
    adaptiveTotalReturn R N π f s₀ ≤ ∑ t ∈ Finset.range N, optimalReturn R f (s₀ t) := by
  refine Finset.sum_le_sum fun t _ => ?_
  exact adaptiveEpisodeReturn_le_optimalReturn R hR f _ (s₀ t)

/-- Models in `F` consistent with an explicit observation history `past` (no oracle access to `f*`). -/
def consistentWithHist (F : Set (S × A → S)) (past : List (List ((S × A) × S))) :
    Set (S × A → S) :=
  {f ∈ F | ∀ ep ∈ past, ∀ o ∈ ep, f o.1 = o.2}

/-- Explicit non-anticipating near-optimistic policy constructed purely from `(F, R, ε)`
and the observed history `past` and start state `s₀` — completely independent of `f*`. -/
def nearOptimisticChoice (F : Set (S × A → S))
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    [Nonempty A] (ε : ℕ → ℝ) (t : ℕ)
    (past : List (List ((S × A) × S))) (s₀ : S) : (S × A → S) × (Fin H → A) := by
  classical
  by_cases hex : ∃ fHat ∈ consistentWithHist F past, ∃ aHat : Fin H → A,
      ∀ f ∈ consistentWithHist F past, ∀ a : Fin H → A,
        episodeReturn R f (openLoop a) s₀ ≤
          episodeReturn R fHat (openLoop aHat) s₀ + ε t
  · exact (Classical.choose hex, Classical.choose (Classical.choose_spec hex).2)
  · exact (fun z => z.1, fun _ => Classical.arbitrary A)

/-- The non-anticipating episodic near-optimistic planner packaged as an `AdaptivePolicy`. -/
def nearOptimisticPolicy (F : Set (S × A → S))
    (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    [Nonempty A] (ε : ℕ → ℝ) : AdaptivePolicy S A H where
  act t past s₀ h _ := (nearOptimisticChoice F R ε t past s₀).2 h

/-- Helper: when an `AdaptivePolicy` acts open-loop (`stepAct h _ = a h`), its adaptive rollout
equals the open-loop `trajState` / `trajAction`. -/
lemma adaptiveState_const_eq_openLoop (f : S × A → S) (a : Fin H → A) (s₀ : S) :
    adaptiveState f (fun h _ => a h) s₀ = trajState f (openLoop a) s₀ := by
  have hact : adaptiveAction f (fun h _ => a h) s₀ = a := rfl
  rw [adaptiveState_eq_openLoop, hact]

/-- Characterization of `consistentWithHist` along the actual history of `nearOptimisticPolicy`
in world `fStar`. -/
lemma consistentWithHist_nearOptimistic_eq
    (F : Set (S × A → S)) (R : (Fin (H + 1) → S) → (Fin H → A) → ℝ)
    [Nonempty A] (ε : ℕ → ℝ) (fStar : S × A → S) (s₀ : ℕ → S) :
    let pol := nearOptimisticPolicy F R ε
    let π_ol : ℕ → Fin H → S → A := fun t => openLoop (fun h => (nearOptimisticChoice F R ε t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h)
    ∀ t, consistentWithHist F (adaptiveHist pol fStar s₀ t) =
      consistentModels F fStar π_ol s₀ t := by
  intro pol π_ol t
  ext f
  simp only [consistentWithHist, consistentModels, observedBefore, Set.mem_ofPred_eq]
  apply and_congr_right
  intro _
  induction t with
  | zero =>
    simp [adaptiveHist]
  | succ t ih =>
    constructor
    · intro hall z ⟨k, hk, h, hzk⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | rfl
      · exact ih.mp (fun ep hep o ho => hall ep (by simp [adaptiveHist, hep]) o ho) z ⟨k, hlt, h, hzk⟩
      · have hmem_ep : episodeObsList fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) ∈
            adaptiveHist pol fStar s₀ (k + 1) := by
          simp [adaptiveHist]
        have ho_mem : ((adaptiveState fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h.castSucc,
            adaptiveAction fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h),
            fStar (adaptiveState fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h.castSucc,
              adaptiveAction fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h)) ∈
            episodeObsList fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) := by
          unfold episodeObsList
          rw [List.mem_ofFn]
          exact ⟨h, rfl⟩
        have hstep := hall _ hmem_ep _ ho_mem
        have hpair_eq : (adaptiveState fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h.castSucc,
            adaptiveAction fStar (pol.act k (adaptiveHist pol fStar s₀ k) (s₀ k)) (s₀ k) h) =
            trajPair fStar (π_ol k) (s₀ k) h := by
          have hs := adaptiveState_const_eq_openLoop fStar
            (fun h' => (nearOptimisticChoice F R ε k (adaptiveHist pol fStar s₀ k) (s₀ k)).2 h') (s₀ k)
          simp only [trajPair, trajAction, π_ol, pol, nearOptimisticPolicy, adaptiveAction, openLoop] at hs ⊢
          exact Prod.ext (congrFun hs h.castSucc) rfl
        rw [← hzk, ← hpair_eq]
        exact hstep
    · intro hall ep hep o ho
      simp only [adaptiveHist, List.mem_append, List.mem_singleton] at hep
      rcases hep with hep_old | rfl
      · exact ih.mpr (fun z ⟨k, hk, h, hzk⟩ => hall z ⟨k, Nat.lt_succ_of_lt hk, h, hzk⟩) ep hep_old o ho
      · unfold episodeObsList at ho
        rw [List.mem_ofFn] at ho
        rcases ho with ⟨h, rfl⟩
        have hpair_eq : (adaptiveState fStar (pol.act t (adaptiveHist pol fStar s₀ t) (s₀ t)) (s₀ t) h.castSucc,
            adaptiveAction fStar (pol.act t (adaptiveHist pol fStar s₀ t) (s₀ t)) (s₀ t) h) =
            trajPair fStar (π_ol t) (s₀ t) h := by
          have hs := adaptiveState_const_eq_openLoop fStar
            (fun h' => (nearOptimisticChoice F R ε t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h') (s₀ t)
          simp only [trajPair, trajAction, π_ol, pol, nearOptimisticPolicy, adaptiveAction, openLoop] at hs ⊢
          exact Prod.ext (congrFun hs h.castSucc) rfl
        simpa [hpair_eq] using hall (trajPair fStar (π_ol t) (s₀ t) h) ⟨t, Nat.lt_succ_self t, h, rfl⟩

/-- **Pointwise Regret Guarantee for the Explicit Causal `nearOptimisticPolicy`**:
For ANY world `fStar ∈ F` and ANY start-state sequence `s₀ : ℕ → S`, if `R` is bounded with
range `≤ Δ` and `ε t > 0` (or `ε t ≥ 0` with attainment), the causal policy `nearOptimisticPolicy`
achieves total regret `≤ d * Δ + ∑_{t < N} ε t` for EVERY `N`. -/
theorem nearOptimisticPolicy_regret_le
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ st₁ act₁ st₂ act₂, R st₁ act₁ - R st₂ act₂ ≤ Δ)
    [Nonempty A]
    {ε : ℕ → ℝ} (hε : ∀ t, 0 < ε t)
    {fStar : S × A → S} (hfStar : fStar ∈ F)
    (s₀ : ℕ → S) (N : ℕ) :
    (∑ t ∈ Finset.range N, optimalReturn R fStar (s₀ t)) -
      adaptiveTotalReturn R N (nearOptimisticPolicy F R ε) fStar s₀ ≤
      (d : ℝ) * Δ + ∑ t ∈ Finset.range N, ε t := by
  let pol := nearOptimisticPolicy F R ε
  let π_ol : ℕ → Fin H → S → A := fun t =>
    openLoop (fun h => (nearOptimisticChoice F R ε t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h)
  let fHat : ℕ → S × A → S := fun t =>
    (nearOptimisticChoice F R ε t (adaptiveHist pol fStar s₀ t) (s₀ t)).1
  have hconsistent_eq := consistentWithHist_nearOptimistic_eq F R ε fStar s₀
  have hex : ∀ t, ∃ fH ∈ consistentWithHist F (adaptiveHist pol fStar s₀ t), ∃ aH : Fin H → A,
      ∀ f ∈ consistentWithHist F (adaptiveHist pol fStar s₀ t), ∀ a : Fin H → A,
        episodeReturn R f (openLoop a) (s₀ t) ≤
          episodeReturn R fH (openLoop aH) (s₀ t) + ε t := by
    intro t
    have hCne : (consistentWithHist F (adaptiveHist pol fStar s₀ t)).Nonempty := by
      rw [hconsistent_eq t]
      exact ⟨fStar, self_mem_consistentModels hfStar π_ol s₀ t⟩
    rcases exists_near_optimistic_pair hCne (Pol := Set.range (openLoop (S := S) (H := H)))
      ⟨openLoop (fun _ => Classical.arbitrary A), ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
      hR_bdd (s₀ t) (hε t) with
      ⟨fH, hfH, p, ⟨aH, rfl⟩, hp⟩
    exact ⟨fH, hfH, aH, fun f hf a => hp f hf (openLoop a) ⟨a, rfl⟩⟩
  have hcons : ∀ t, fHat t ∈ consistentModels F fStar π_ol s₀ t := by
    intro t
    rw [← hconsistent_eq t]
    have hspec := Classical.choose_spec (hex t)
    simpa [fHat, nearOptimisticChoice, hex t] using hspec.1
  have hopt : ∀ t, ∀ f ∈ consistentModels F fStar π_ol s₀ t, ∀ p ∈ Set.range (openLoop (S := S)),
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π_ol t) (s₀ t) + ε t := by
    intro t f hf p hp
    rcases hp with ⟨a, rfl⟩
    rw [← hconsistent_eq t] at hf
    have hspec := Classical.choose_spec (Classical.choose_spec (hex t)).2
    simpa [fHat, π_ol, nearOptimisticChoice, hex t] using hspec f hf a
  have hΔ_ep : ∀ t, epRegret R fStar π_ol s₀ t ≤ Δ := by
    intro t
    unfold epRegret optimalReturn
    have hne : (Set.range (fun a : Fin H → A => episodeReturn R fStar (openLoop a) (s₀ t))).Nonempty :=
      ⟨_, ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
    have hle : sSup (Set.range (fun a : Fin H → A => episodeReturn R fStar (openLoop a) (s₀ t))) ≤
        episodeReturn R fStar (π_ol t) (s₀ t) + Δ := by
      refine csSup_le hne ?_
      rintro _ ⟨a, rfl⟩
      have := hΔ (trajState fStar (openLoop a) (s₀ t)) (trajAction fStar (openLoop a) (s₀ t))
        (trajState fStar (π_ol t) (s₀ t)) (trajAction fStar (π_ol t) (s₀ t))
      unfold episodeReturn
      linarith
    linarith
  have hreg := total_regret_le hdim hfStar (Pol := Set.range openLoop) (fun a => ⟨a, rfl⟩)
    (fun t => le_of_lt (hε t)) hΔ0 hΔ_ep hcons hopt N
  have hret_eq : adaptiveTotalReturn R N pol fStar s₀ =
      ∑ t ∈ Finset.range N, episodeReturn R fStar (π_ol t) (s₀ t) := by
    refine Finset.sum_congr rfl fun t _ => ?_
    unfold adaptiveEpReturn episodeReturn
    have hs := adaptiveState_const_eq_openLoop fStar
      (fun h => (nearOptimisticChoice F R ε t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h) (s₀ t)
    simp only [pol, nearOptimisticPolicy, π_ol] at hs ⊢
    rw [hs]
    rfl
  rw [hret_eq, ← Finset.sum_sub_distrib]
  exact hreg

/-- **BAMDP Theorem (Finite-Support Prior, Arbitrary Exogenous Start States)**:
For ANY finite prior `(w, f)` supported on `F` (`EluderDimLe F d`), ANY exogenous start-state
process `s₀`, ANY horizon `H`, ANY number of episodes `N`, and ANY `δ > 0`:
1. The Bayes-adaptive optimum `V*_N` over ALL causal intra-episode adaptive policies satisfies
   `V*_N ≤ ∑ i, w i * ∑_{t < N} V*(f i, s₀ i t)`.
2. The explicit causal policy `π_opt = nearOptimisticPolicy F R (fun t => δ / 2^(t+1))` satisfies
   `V*_N - V_N(π_opt) ≤ d * Δ + δ`. -/
theorem bamdp_additive_bound_finite
    {ι : Type*} [Fintype ι]
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ st₁ act₁ st₂ act₂, R st₁ act₁ - R st₂ act₂ ≤ Δ)
    [Nonempty A]
    (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hwsum : ∑ i, w i = 1)
    (f : ι → S × A → S) (hf : ∀ i, f i ∈ F)
    (s₀ : ι → ℕ → S)
    {δ : ℝ} (hδ : 0 < δ) (N : ℕ) :
    let expVal : AdaptivePolicy S A H → ℝ :=
      fun π => ∑ i : ι, w i * adaptiveTotalReturn R N π (f i) (s₀ i)
    let VStarN : ℝ := sSup (Set.range expVal)
    let π_opt := nearOptimisticPolicy F R (fun t => δ / (2 : ℝ) ^ (t + 1))
    VStarN ≤ ∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) ∧
    VStarN - expVal π_opt ≤ (d : ℝ) * Δ + δ := by
  intro expVal VStarN π_opt
  have hupper : ∀ π : AdaptivePolicy S A H,
      expVal π ≤ ∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) := by
    intro π
    refine Finset.sum_le_sum fun i _ => ?_
    exact mul_le_mul_of_nonneg_left (adaptiveTotalReturn_le_sum_optimal R hR_bdd N π (f i) (s₀ i)) (hw i)
  have hV_le : VStarN ≤ ∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) := by
    refine csSup_le ⟨expVal π_opt, ⟨π_opt, rfl⟩⟩ ?_
    rintro _ ⟨π, rfl⟩
    exact hupper π
  have hε : ∀ t, 0 < δ / (2 : ℝ) ^ (t + 1) := fun t => by positivity
  have hgap : (∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t))) -
      expVal π_opt ≤ (d : ℝ) * Δ + δ := by
    calc (∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t))) - expVal π_opt
        = ∑ i : ι, w i * ((∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) -
            adaptiveTotalReturn R N π_opt (f i) (s₀ i)) := by
          simp only [expVal, ← Finset.sum_sub_distrib, ← mul_sub]
      _ ≤ ∑ i : ι, w i * ((d : ℝ) * Δ + δ) := by
          refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)
          have h1 := nearOptimisticPolicy_regret_le hdim hR_bdd hΔ0 hΔ hε (hf i) (s₀ i) N
          have h2 := sum_geom_tol_le (le_of_lt hδ) N
          linarith
      _ = (∑ i : ι, w i) * ((d : ℝ) * Δ + δ) := (Finset.sum_mul _ _ _).symm
      _ = (d : ℝ) * Δ + δ := by rw [hwsum, one_mul]
  exact ⟨hV_le, by linarith⟩

/-- Fixed-start corollary for the BAMDP clairvoyant upper bound:
`V*_N ≤ N * E[V*(f, s_init)]`. -/
lemma bamdp_fixed_start_upper_bound
    {ι : Type*} [Fintype ι]
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i)
    (f : ι → S × A → S) (s_init : S) (N : ℕ) (π : AdaptivePolicy S A H) :
    (∑ i : ι, w i * adaptiveTotalReturn R N π (f i) (fun _ => s_init)) ≤
      (N : ℝ) * ∑ i : ι, w i * optimalReturn R (f i) s_init := by
  calc ∑ i : ι, w i * adaptiveTotalReturn R N π (f i) (fun _ => s_init)
      ≤ ∑ i : ι, w i * (∑ _t ∈ Finset.range N, optimalReturn R (f i) s_init) := by
        refine Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (adaptiveTotalReturn_le_sum_optimal R hR_bdd N π (f i) _) (hw i)
    _ = ∑ i : ι, w i * ((N : ℝ) * optimalReturn R (f i) s_init) := by simp
    _ = (N : ℝ) * ∑ i : ι, w i * optimalReturn R (f i) s_init := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring

/-- **BAMDP Theorem (General Probability Measure `μ`, Including Continuous Priors & Randomized Policies)**:
For ANY probability space `(Ω, μ)`, world map `f : Ω → S × A → S` supported on `F`, exogenous
start states `s₀ : Ω → ℕ → S`, and ANY causal adaptive policy `π` (with integrable returns),
the expected return gap between `π` and `nearOptimisticPolicy` is at most `d * Δ + δ`. -/
theorem bamdp_additive_bound_measure
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ st₁ act₁ st₂ act₂, R st₁ act₁ - R st₂ act₂ ≤ Δ)
    [Nonempty A]
    (f : Ω → S × A → S) (hf : ∀ ω, f ω ∈ F)
    (s₀ : Ω → ℕ → S)
    {δ : ℝ} (hδ : 0 < δ) (N : ℕ)
    (π : AdaptivePolicy S A H)
    (hint_π : Integrable (fun ω => adaptiveTotalReturn R N π (f ω) (s₀ ω)) μ)
    (hint_opt : Integrable (fun ω => ∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) μ)
    (hint_pol : Integrable (fun ω =>
      adaptiveTotalReturn R N (nearOptimisticPolicy F R (fun t => δ / (2 : ℝ) ^ (t + 1)))
        (f ω) (s₀ ω)) μ) :
    let π_opt := nearOptimisticPolicy F R (fun t => δ / (2 : ℝ) ^ (t + 1))
    (∫ ω, adaptiveTotalReturn R N π (f ω) (s₀ ω) ∂μ) -
      (∫ ω, adaptiveTotalReturn R N π_opt (f ω) (s₀ ω) ∂μ) ≤
      (d : ℝ) * Δ + δ := by
  intro π_opt
  have hε : ∀ t, 0 < δ / (2 : ℝ) ^ (t + 1) := fun t => by positivity
  have h1 : (∫ ω, adaptiveTotalReturn R N π (f ω) (s₀ ω) ∂μ) ≤
      ∫ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) ∂μ :=
    integral_mono hint_π hint_opt (fun ω => adaptiveTotalReturn_le_sum_optimal R hR_bdd N π (f ω) (s₀ ω))
  have h2 : (∫ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) ∂μ) -
      (∫ ω, adaptiveTotalReturn R N π_opt (f ω) (s₀ ω) ∂μ) ≤ (d : ℝ) * Δ + δ := by
    rw [← integral_sub hint_opt hint_pol]
    have hpt : ∀ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) -
        adaptiveTotalReturn R N π_opt (f ω) (s₀ ω) ≤ (d : ℝ) * Δ + δ := by
      intro ω
      have ha := nearOptimisticPolicy_regret_le hdim hR_bdd hΔ0 hΔ hε (hf ω) (s₀ ω) N
      have hb := sum_geom_tol_le (le_of_lt hδ) N
      linarith
    calc ∫ ω, ((∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) -
            adaptiveTotalReturn R N π_opt (f ω) (s₀ ω)) ∂μ
        ≤ ∫ _ω, ((d : ℝ) * Δ + δ) ∂μ :=
          integral_mono (hint_opt.sub hint_pol) (integrable_const _) hpt
      _ = (d : ℝ) * Δ + δ := by simp
  linarith

/-- Randomized adaptive policies (arbitrary probability mixture `ν` over deterministic
`AdaptivePolicy`s via random seeds `ξ : Ξ`) obey the exact same upper bound. -/
theorem randomized_policy_bound_measure
    {Ω Ξ : Type*} [MeasurableSpace Ω] [MeasurableSpace Ξ]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (ν : Measure Ξ) [IsProbabilityMeasure ν]
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    (f : Ω → S × A → S) (s₀ : Ω → ℕ → S) (N : ℕ)
    (π_rand : Ξ → AdaptivePolicy S A H)
    (hint_ξ : ∀ ξ, Integrable (fun ω => adaptiveTotalReturn R N (π_rand ξ) (f ω) (s₀ ω)) μ)
    (hint_opt : Integrable (fun ω => ∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) μ)
    (hint_outer : Integrable (fun ξ => ∫ ω, adaptiveTotalReturn R N (π_rand ξ) (f ω) (s₀ ω) ∂μ) ν) :
    (∫ ξ, (∫ ω, adaptiveTotalReturn R N (π_rand ξ) (f ω) (s₀ ω) ∂μ) ∂ν) ≤
      ∫ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) ∂μ := by
  calc ∫ ξ, (∫ ω, adaptiveTotalReturn R N (π_rand ξ) (f ω) (s₀ ω) ∂μ) ∂ν
      ≤ ∫ _ξ, (∫ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) ∂μ) ∂ν := by
        refine integral_mono hint_outer (integrable_const _) fun ξ => ?_
        exact integral_mono (hint_ξ ξ) hint_opt
          (fun ω => adaptiveTotalReturn_le_sum_optimal R hR_bdd N (π_rand ξ) (f ω) (s₀ ω))
    _ = ∫ ω, (∑ t ∈ Finset.range N, optimalReturn R (f ω) (s₀ ω t)) ∂μ := by simp

/-- **Exact-Maximizer Pointwise Regret & BAMDP Bound (No `+ δ` slack!)**:
Whenever exact optimistic maximizers exist for every nonempty consistent set (for instance,
by `exists_exact_optimistic_plan` under compactness of `W₀` and `A`), the causal policy
`exactOptimisticPolicy := nearOptimisticPolicy F R (fun _ => 0)` suffers at most `d` strictly
suboptimal episodes and achieves exact total regret `≤ d * Δ` (and BAMDP gap `≤ d * Δ`). -/
theorem exactOptimisticPolicy_regret_le
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ st₁ act₁ st₂ act₂, R st₁ act₁ - R st₂ act₂ ≤ Δ)
    [Nonempty A]
    (hatt : ∀ past : List (List ((S × A) × S)), ∀ s₀ : S,
      (consistentWithHist F past).Nonempty →
      ∃ fHat ∈ consistentWithHist F past, ∃ aHat : Fin H → A,
        ∀ f ∈ consistentWithHist F past, ∀ a : Fin H → A,
          episodeReturn R f (openLoop a) s₀ ≤ episodeReturn R fHat (openLoop aHat) s₀)
    {fStar : S × A → S} (hfStar : fStar ∈ F)
    (s₀ : ℕ → S) (N : ℕ) :
    let pol := nearOptimisticPolicy F R (fun _ => 0)
    ((Finset.range N).filter fun t =>
      0 < optimalReturn R fStar (s₀ t) - adaptiveEpReturn R pol fStar s₀ t).card ≤ d ∧
    (∑ t ∈ Finset.range N, optimalReturn R fStar (s₀ t)) -
      adaptiveTotalReturn R N pol fStar s₀ ≤ (d : ℝ) * Δ := by
  intro pol
  let π_ol : ℕ → Fin H → S → A := fun t =>
    openLoop (fun h => (nearOptimisticChoice F R (fun _ => 0) t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h)
  let fHat : ℕ → S × A → S := fun t =>
    (nearOptimisticChoice F R (fun _ => 0) t (adaptiveHist pol fStar s₀ t) (s₀ t)).1
  have hconsistent_eq := consistentWithHist_nearOptimistic_eq F R (fun _ => 0) fStar s₀
  have hex : ∀ t, ∃ fH ∈ consistentWithHist F (adaptiveHist pol fStar s₀ t), ∃ aH : Fin H → A,
      ∀ f ∈ consistentWithHist F (adaptiveHist pol fStar s₀ t), ∀ a : Fin H → A,
        episodeReturn R f (openLoop a) (s₀ t) ≤
          episodeReturn R fH (openLoop aH) (s₀ t) + (0 : ℝ) := by
    intro t
    have hCne : (consistentWithHist F (adaptiveHist pol fStar s₀ t)).Nonempty := by
      rw [hconsistent_eq t]
      exact ⟨fStar, self_mem_consistentModels hfStar π_ol s₀ t⟩
    rcases hatt (adaptiveHist pol fStar s₀ t) (s₀ t) hCne with ⟨fH, hfH, aH, hmax⟩
    exact ⟨fH, hfH, aH, fun f hf a => by simpa using hmax f hf a⟩
  have hcons : ∀ t, fHat t ∈ consistentModels F fStar π_ol s₀ t := by
    intro t
    rw [← hconsistent_eq t]
    have hspec := Classical.choose_spec (hex t)
    dsimp only [fHat, nearOptimisticChoice]
    simp only [hex t, ↓reduceDIte]
    exact hspec.1
  have hopt : ∀ t, ∀ f ∈ consistentModels F fStar π_ol s₀ t, ∀ p ∈ Set.range (openLoop (S := S)),
      episodeReturn R f p (s₀ t) ≤ episodeReturn R (fHat t) (π_ol t) (s₀ t) := by
    intro t f hf p hp
    rcases hp with ⟨a, rfl⟩
    rw [← hconsistent_eq t] at hf
    have hspec := Classical.choose_spec (Classical.choose_spec (hex t)).2
    have hle : episodeReturn R f (openLoop a) (s₀ t) ≤
        episodeReturn R (fHat t) (π_ol t) (s₀ t) + (0 : ℝ) := by
      dsimp only [fHat, π_ol, nearOptimisticChoice]
      simp only [hex t, ↓reduceDIte]
      exact hspec f hf a
    linarith
  have hΔ_ep : ∀ t, epRegret R fStar π_ol s₀ t ≤ Δ := by
    intro t
    unfold epRegret optimalReturn
    have hne : (Set.range (fun a : Fin H → A => episodeReturn R fStar (openLoop a) (s₀ t))).Nonempty :=
      ⟨_, ⟨fun _ => Classical.arbitrary A, rfl⟩⟩
    have hle : sSup (Set.range (fun a : Fin H → A => episodeReturn R fStar (openLoop a) (s₀ t))) ≤
        episodeReturn R fStar (π_ol t) (s₀ t) + Δ := by
      refine csSup_le hne ?_
      rintro _ ⟨a, rfl⟩
      have := hΔ (trajState fStar (openLoop a) (s₀ t)) (trajAction fStar (openLoop a) (s₀ t))
        (trajState fStar (π_ol t) (s₀ t)) (trajAction fStar (π_ol t) (s₀ t))
      unfold episodeReturn
      linarith
    linarith
  have hmain := total_regret_exact_le hdim hfStar (Pol := Set.range openLoop) (fun a => ⟨a, rfl⟩)
    hΔ0 hΔ_ep hcons hopt N
  have hep_eq : ∀ t, adaptiveEpReturn R pol fStar s₀ t = episodeReturn R fStar (π_ol t) (s₀ t) := by
    intro t
    unfold adaptiveEpReturn episodeReturn
    have hs := adaptiveState_const_eq_openLoop fStar
      (fun h => (nearOptimisticChoice F R (fun _ => 0) t (adaptiveHist pol fStar s₀ t) (s₀ t)).2 h) (s₀ t)
    simp only [pol, nearOptimisticPolicy, π_ol] at hs ⊢
    rw [hs]
    rfl
  refine ⟨?_, ?_⟩
  · convert hmain.1 using 2
    ext t
    simp [Finset.mem_filter, epRegret, hep_eq]
  · unfold adaptiveTotalReturn
    simp_rw [hep_eq]
    rw [← Finset.sum_sub_distrib]
    exact hmain.2

/-- **Exact BAMDP Additive Bound (Zero `+ δ` Slack under Attainment / Compactness)**:
`V*_N - V_N(exactOptimisticPolicy) ≤ d * Δ` for every `N`, `H`, and finite prior. -/
theorem bamdp_additive_bound_finite_exact
    {ι : Type*} [Fintype ι]
    {F : Set (S × A → S)} {d : ℕ} (hdim : EluderDimLe F d)
    {R : (Fin (H + 1) → S) → (Fin H → A) → ℝ}
    (hR_bdd : BddAbove (Set.range (Function.uncurry R)))
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ)
    (hΔ : ∀ st₁ act₁ st₂ act₂, R st₁ act₁ - R st₂ act₂ ≤ Δ)
    [Nonempty A]
    (hatt : ∀ past : List (List ((S × A) × S)), ∀ s₀ : S,
      (consistentWithHist F past).Nonempty →
      ∃ fHat ∈ consistentWithHist F past, ∃ aHat : Fin H → A,
        ∀ f ∈ consistentWithHist F past, ∀ a : Fin H → A,
          episodeReturn R f (openLoop a) s₀ ≤ episodeReturn R fHat (openLoop aHat) s₀)
    (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hwsum : ∑ i, w i = 1)
    (f : ι → S × A → S) (hf : ∀ i, f i ∈ F)
    (s₀ : ι → ℕ → S) (N : ℕ) :
    let expVal : AdaptivePolicy S A H → ℝ :=
      fun π => ∑ i : ι, w i * adaptiveTotalReturn R N π (f i) (s₀ i)
    let VStarN : ℝ := sSup (Set.range expVal)
    let π_opt := nearOptimisticPolicy F R (fun _ => 0)
    VStarN - expVal π_opt ≤ (d : ℝ) * Δ := by
  intro expVal VStarN π_opt
  have hV_le : VStarN ≤ ∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) := by
    refine csSup_le ⟨expVal π_opt, ⟨π_opt, rfl⟩⟩ ?_
    rintro _ ⟨π, rfl⟩
    refine Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (adaptiveTotalReturn_le_sum_optimal R hR_bdd N π (f i) (s₀ i)) (hw i)
  have hgap : (∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t))) -
      expVal π_opt ≤ (d : ℝ) * Δ := by
    calc (∑ i : ι, w i * (∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t))) - expVal π_opt
        = ∑ i : ι, w i * ((∑ t ∈ Finset.range N, optimalReturn R (f i) (s₀ i t)) -
            adaptiveTotalReturn R N π_opt (f i) (s₀ i)) := by
          simp only [expVal, ← Finset.sum_sub_distrib, ← mul_sub]
      _ ≤ ∑ i : ι, w i * ((d : ℝ) * Δ) := by
          refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)
          exact (exactOptimisticPolicy_regret_le hdim hΔ0 hΔ hatt (hf i) (s₀ i) N).2
      _ = (∑ i : ι, w i) * ((d : ℝ) * Δ) := (Finset.sum_mul _ _ _).symm
      _ = (d : ℝ) * Δ := by rw [hwsum, one_mul]
  linarith

end BAMDP

/-! ## Section 7: Value-Based Optimistic Constraint Propagation (OCP; Wen & Van Roy 2013/2017) -/

section ValueBasedOCP

variable {S A : Type*} [Fintype A] [Nonempty A]

/-- Exact optimal value function indexed by remaining horizon `k : ℕ`, for a deterministic MDP
with dynamics `fStar` and per-step reward `rStar`. -/
def VStarRem (fStar : S × A → S) (rStar : S × A → ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | k + 1, s =>
      Finset.univ.sup' Finset.univ_nonempty (fun a : A => rStar (s, a) + VStarRem fStar rStar k (fStar (s, a)))

/-- Exact optimal state-action value function `Q*_h(s, a)` at stage `h : Fin H`. -/
def QStar (fStar : S × A → S) (rStar : S × A → ℝ) {H : ℕ} (h : Fin H) (z : S × A) : ℝ :=
  rStar z + VStarRem fStar rStar (H - 1 - h.1) (fStar z)

/-- Exact optimal state value function `V*_h(s)` at stage `h : ℕ` (`0` for `h ≥ H`). -/
def VStar (fStar : S × A → S) (rStar : S × A → ℝ) (H : ℕ) (h : ℕ) (s : S) : ℝ :=
  VStarRem fStar rStar (H - h) s

lemma QStar_eq_bellman (fStar : S × A → S) (rStar : S × A → ℝ) {H : ℕ} (h : Fin H) (z : S × A) :
    QStar fStar rStar h z = rStar z + VStar fStar rStar H (h.1 + 1) (fStar z) := by
  unfold QStar VStar
  congr 2
  omega

lemma VStar_eq_sup_QStar (fStar : S × A → S) (rStar : S × A → ℝ) {H : ℕ} (h : Fin H) (s : S) :
    VStar fStar rStar H h.1 s =
      Finset.univ.sup' Finset.univ_nonempty (fun a : A => QStar fStar rStar h (s, a)) := by
  unfold VStar QStar
  have hsub : H - h.1 = (H - 1 - h.1) + 1 := by omega
  rw [hsub]
  rfl

/-- Tail return of any trajectory starting from step `k` is at most `VStarRem (H - k) s_k`. -/
lemma tail_return_le_VStar (fStar : S × A → S) (rStar : S × A → ℝ) {H : ℕ}
    (s : Fin (H + 1) → S) (a : Fin H → A)
    (hstep : ∀ h : Fin H, s h.succ = fStar (s h.castSucc, a h)) :
    ∀ k : ℕ, (hk : k ≤ H) →
      (∑ j ∈ Finset.univ.filter (fun j : Fin H => k ≤ j.1), rStar (s j.castSucc, a j)) ≤
        VStar fStar rStar H k (s ⟨k, Nat.lt_succ_of_le hk⟩) := by
  -- Backward induction on remaining steps `m = H - k`
  suffices hrem : ∀ m : ℕ, ∀ k : ℕ, (hk : k ≤ H) → H - k = m →
      (∑ j ∈ Finset.univ.filter (fun j : Fin H => k ≤ j.1), rStar (s j.castSucc, a j)) ≤
        VStarRem fStar rStar m (s ⟨k, Nat.lt_succ_of_le hk⟩) by
    intro k hk
    exact hrem (H - k) k hk rfl
  intro m
  induction m with
  | zero =>
    intro k hk hHk
    have heq : k = H := by omega
    have hempty : Finset.univ.filter (fun j : Fin H => k ≤ j.1) = ∅ := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
        not_le]
      omega
    rw [hempty, Finset.sum_empty]
    simp [VStarRem]
  | succ m ih =>
    intro k hk hHk
    have hkH : k < H := by omega
    let kf : Fin H := ⟨k, hkH⟩
    have hsplit : Finset.univ.filter (fun j : Fin H => k ≤ j.1) =
        insert kf (Finset.univ.filter (fun j : Fin H => k + 1 ≤ j.1)) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff, kf]
      omega
    have hnotmem : kf ∉ Finset.univ.filter (fun j : Fin H => k + 1 ≤ j.1) := by
      simp [kf]
    rw [hsplit, Finset.sum_insert hnotmem]
    have hnext := ih (k + 1) (Nat.succ_le_of_lt hkH) (by omega)
    have hs_next : s ⟨k + 1, Nat.lt_succ_of_le (Nat.succ_le_of_lt hkH)⟩ =
        fStar (s kf.castSucc, a kf) := hstep kf
    rw [hs_next] at hnext
    calc rStar (s kf.castSucc, a kf) +
          ∑ j ∈ Finset.univ.filter (fun j : Fin H => k + 1 ≤ j.1), rStar (s j.castSucc, a j)
        ≤ rStar (s kf.castSucc, a kf) + VStarRem fStar rStar m (fStar (s kf.castSucc, a kf)) :=
          add_le_add_right hnext _
      _ ≤ VStarRem fStar rStar (m + 1) (s kf.castSucc) :=
          Finset.le_sup' (f := fun act : A => rStar (s kf.castSucc, act) +
            VStarRem fStar rStar m (fStar (s kf.castSucc, act))) (Finset.mem_univ (a kf))

/-- Equivalence between `VStar H 0 s₀` and `optimalReturn (addReturn rStar) fStar s₀`. -/
lemma VStar_zero_eq_optimalReturn (fStar : S × A → S) (rStar : S × A → ℝ) {H : ℕ} (s₀ : S) :
    VStar fStar rStar H 0 s₀ = optimalReturn (addReturn (H := H) rStar) fStar s₀ := by
  have hle : ∀ a : Fin H → A,
      episodeReturn (addReturn rStar) fStar (openLoop a) s₀ ≤ VStar fStar rStar H 0 s₀ := by
    intro a
    have htail := tail_return_le_VStar fStar rStar (trajState fStar (openLoop a) s₀)
      (trajAction fStar (openLoop a) s₀) (fun h => trajState_succ fStar (openLoop a) s₀ h) 0
      (Nat.zero_le H)
    have hall : Finset.univ.filter (fun j : Fin H => 0 ≤ j.1) = Finset.univ := by
      ext j; simp
    rw [hall] at htail
    exact htail
  -- Construct an optimal open-loop action sequence achieving `VStarRem H s₀`
  have hex : ∀ m : ℕ, ∀ s : S, ∃ a : Fin m → A,
      episodeReturn (addReturn rStar) fStar (openLoop a) s = VStarRem fStar rStar m s := by
    intro m
    induction m with
    | zero =>
      intro s
      exact ⟨Fin.elim0, by simp [episodeReturn, addReturn, VStarRem]⟩
    | succ m ih =>
      intro s
      rcases Finset.exists_mem_eq_sup' Finset.univ_nonempty
        (fun act : A => rStar (s, act) + VStarRem fStar rStar m (fStar (s, act))) with
        ⟨a₀, _, ha₀⟩
      rcases ih (fStar (s, a₀)) with ⟨a_tail, ha_tail⟩
      let a : Fin (m + 1) → A := Fin.cons a₀ a_tail
      refine ⟨a, ?_⟩
      have hstate_succ : ∀ k : Fin (m + 1),
          trajState fStar (openLoop a) s k.succ = trajState fStar (openLoop a_tail) (fStar (s, a₀)) k := by
        have hnat : ∀ n ≤ m,
            rolloutStateNat fStar (openLoop a) s (n + 1) =
              rolloutStateNat fStar (openLoop a_tail) (fStar (s, a₀)) n := by
          intro n hn
          induction n with
          | zero => simp [rolloutStateNat, openLoop, a]
          | succ n ihn =>
            have hn' : n < m := hn
            have hn1 : n + 1 < m + 1 := Nat.succ_lt_succ hn'
            conv_lhs => rw [rolloutStateNat]
            conv_rhs => rw [rolloutStateNat]
            simp only [hn', hn1, ↓reduceDIte, openLoop]
            rw [ihn (Nat.le_of_lt hn')]
            have hcons : a ⟨n + 1, hn1⟩ = a_tail ⟨n, hn'⟩ := by
              change Fin.cons (α := fun _ => A) a₀ a_tail (⟨n, hn'⟩ : Fin m).succ = a_tail ⟨n, hn'⟩
              exact Fin.cons_succ (α := fun _ => A) a₀ a_tail ⟨n, hn'⟩
            rw [hcons]
        intro k
        exact hnat k.1 (Nat.lt_succ_iff.mp k.2)
      unfold episodeReturn addReturn at ha_tail ⊢
      rw [Fin.sum_univ_succ]
      have htail_eq : ∑ i : Fin m,
          rStar (trajState fStar (openLoop a) s i.succ.castSucc,
            trajAction fStar (openLoop a) s i.succ) =
          ∑ i : Fin m,
          rStar (trajState fStar (openLoop a_tail) (fStar (s, a₀)) i.castSucc,
            trajAction fStar (openLoop a_tail) (fStar (s, a₀)) i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        have hs : trajState fStar (openLoop a) s i.succ.castSucc =
            trajState fStar (openLoop a_tail) (fStar (s, a₀)) i.castSucc := hstate_succ i.castSucc
        have ha_eq : trajAction fStar (openLoop a) s i.succ =
            trajAction fStar (openLoop a_tail) (fStar (s, a₀)) i := by
          simp [trajAction, openLoop, a]
        rw [hs, ha_eq]
      rw [htail_eq, ha_tail]
      have h0 : trajState fStar (openLoop a) s (0 : Fin (m + 1)).castSucc = s := rfl
      have ha0 : trajAction fStar (openLoop a) s 0 = a₀ := rfl
      rw [h0, ha0]
      exact ha₀.symm
  rcases hex H s₀ with ⟨aStar, haStar⟩
  unfold optimalReturn VStar
  simp only [Nat.sub_zero]
  apply le_antisymm
  · rw [← haStar]
    refine le_csSup ⟨VStarRem fStar rStar H s₀, ?_⟩ ⟨aStar, rfl⟩
    rintro _ ⟨a, rfl⟩
    exact hle a
  · refine csSup_le ⟨_, ⟨aStar, rfl⟩⟩ ?_
    rintro _ ⟨a, rfl⟩
    exact hle a

/-- Constraint database for OCP: at each stage `h : Fin H`, a chronological list of
exact equality constraints `(z, y)` requiring `Q_h(z) = y`. -/
abbrev OCPConstraints (S A : Type*) (H : ℕ) := Fin H → List ((S × A) × ℝ)

def ocpConsistent {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (D : OCPConstraints S A H) (h : Fin H) : Set (S × A → ℝ) :=
  {Q ∈ QClass h | ∀ p ∈ D h, Q p.1 = p.2}

def ocpQBar {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (D : OCPConstraints S A H) (h : Fin H) (z : S × A) : ℝ :=
  sSup ((fun Q : S × A → ℝ => Q z) '' ocpConsistent QClass D h)

def ocpVBar {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (D : OCPConstraints S A H) (h : ℕ) (s : S) : ℝ :=
  if hh : h < H then
    Finset.univ.sup' Finset.univ_nonempty (fun a : A => ocpQBar QClass D ⟨h, hh⟩ (s, a))
  else
    0

/-- Greedy action selector for OCP at stage `h` and state `s`, maximizing `ocpQBar`. -/
def ocpGreedyPolicy {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (D : OCPConstraints S A H) : Fin H → S → A := fun h s =>
  Classical.choose (Finset.exists_mem_eq_sup' Finset.univ_nonempty
    (fun a : A => ocpQBar QClass D h (s, a)))

lemma ocpQBar_greedy_eq_VBar {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (D : OCPConstraints S A H) (h : Fin H) (s : S) :
    ocpQBar QClass D h (s, ocpGreedyPolicy QClass D h s) = ocpVBar QClass D h.1 s := by
  have hspec := Classical.choose_spec (Finset.exists_mem_eq_sup' Finset.univ_nonempty
    (fun a : A => ocpQBar QClass D h (s, a)))
  simp only [ocpVBar, h.2, ↓reduceDIte, ocpGreedyPolicy]
  exact hspec.2.symm

/-- One episode update of **Optimistic Constraint Propagation (OCP)**:
Executes `ocpGreedyPolicy QClass D` from `s₀`, finds the LAST stage `h*` where
`ocpQBar h* (s_{h*}, a_{h*}) > r_{h*} + ocpVBar (h* + 1) s_{h*+1}`, and if one exists,
appends the exact tail-return equality constraint `((s_{h*}, a_{h*}), ∑_{k ≥ h*} r_k)` at stage `h*`.
Notice: depends ONLY on observed `(s_h, a_h, r_h, s_{h+1})`, never on `Q*` or `f*` directly! -/
def ocpStep {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (fStar : S × A → S) (rStar : S × A → ℝ) (s₀ : S)
    (D : OCPConstraints S A H) : OCPConstraints S A H := by
  classical
  let π := ocpGreedyPolicy QClass D
  let st := trajState fStar π s₀
  let act := trajAction fStar π s₀
  let viol : Finset (Fin H) := Finset.univ.filter fun h : Fin H =>
    rStar (st h.castSucc, act h) + ocpVBar QClass D (h.1 + 1) (st h.succ) <
      ocpQBar QClass D h (st h.castSucc, act h)
  exact if hne : viol.Nonempty then
    let hStar := viol.max' hne
    let y : ℝ := ∑ k ∈ Finset.univ.filter (fun k : Fin H => hStar.1 ≤ k.1),
      rStar (st k.castSucc, act k)
    fun h => if h = hStar then D h ++ [((st hStar.castSucc, act hStar), y)] else D h
  else
    D

/-- Sequence of OCP constraint databases across episodes `t = 0, 1, 2, ...`. -/
def ocpTrace {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (fStar : S × A → S) (rStar : S × A → ℝ) (s₀ : ℕ → S) :
    ℕ → OCPConstraints S A H
  | 0 => fun _ => []
  | t + 1 => ocpStep QClass fStar rStar (s₀ t) (ocpTrace QClass fStar rStar s₀ t)

/-- Validity invariant of OCP constraints:
1. Every stored `(z, y) ∈ D h` satisfies `QStar h z = y`.
2. For each `h : Fin H`, the constrained points `D h` form a 0-independent eluder sequence
   for `QClass h`. -/
def OCPValid {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (fStar : S × A → S) (rStar : S × A → ℝ) (D : OCPConstraints S A H) : Prop :=
  (∀ h : Fin H, ∀ p ∈ D h, QStar fStar rStar h p.1 = p.2) ∧
  (∀ h : Fin H, IsEluderSeq (QClass h) (fun i : Fin (D h).length => ((D h)[i]).1))

lemma ocp_optimism {H : ℕ} {QClass : Fin H → Set (S × A → ℝ)}
    {fStar : S × A → S} {rStar : S × A → ℝ}
    (hreal : ∀ h : Fin H, QStar fStar rStar h ∈ QClass h)
    (hbdd : ∀ h : Fin H, ∀ z : S × A, BddAbove ((fun Q : S × A → ℝ => Q z) '' QClass h))
    {D : OCPConstraints S A H} (hval : ∀ h : Fin H, ∀ p ∈ D h, QStar fStar rStar h p.1 = p.2) :
    (∀ h : Fin H, ∀ z, QStar fStar rStar h z ≤ ocpQBar QClass D h z) ∧
    (∀ k : ℕ, ∀ s, VStar fStar rStar H k s ≤ ocpVBar QClass D k s) := by
  have hQ : ∀ h : Fin H, ∀ z, QStar fStar rStar h z ≤ ocpQBar QClass D h z := by
    intro h z
    refine le_csSup ?_ ⟨QStar fStar rStar h, ⟨hreal h, hval h⟩, rfl⟩
    exact (hbdd h z).mono (Set.image_mono fun Q hQ => hQ.1)
  refine ⟨hQ, fun k s => ?_⟩
  by_cases hk : k < H
  · simp only [ocpVBar, hk, ↓reduceDIte]
    rw [VStar_eq_sup_QStar fStar rStar ⟨k, hk⟩ s]
    refine Finset.sup'_le _ _ fun a _ => ?_
    exact (hQ ⟨k, hk⟩ (s, a)).trans (Finset.le_sup' (f := fun a => ocpQBar QClass D ⟨k, hk⟩ (s, a))
      (Finset.mem_univ a))
  · simp only [ocpVBar, hk, ↓reduceDIte, VStar]
    have hzero : H - k = 0 := by omega
    rw [hzero]
    simp [VStarRem]

/-- Helper: telescoping sum of non-violations from step `k` to `H`. -/
lemma ocp_telescope_le {H : ℕ} (QClass : Fin H → Set (S × A → ℝ))
    (fStar : S × A → S) (rStar : S × A → ℝ) (s₀ : S) (D : OCPConstraints S A H)
    (k : ℕ) (hk : k ≤ H)
    (hnoviol : ∀ j : Fin H, k ≤ j.1 →
      ocpQBar QClass D j (trajState fStar (ocpGreedyPolicy QClass D) s₀ j.castSucc,
        trajAction fStar (ocpGreedyPolicy QClass D) s₀ j) ≤
      rStar (trajState fStar (ocpGreedyPolicy QClass D) s₀ j.castSucc,
        trajAction fStar (ocpGreedyPolicy QClass D) s₀ j) +
      ocpVBar QClass D (j.1 + 1) (trajState fStar (ocpGreedyPolicy QClass D) s₀ j.succ)) :
    ocpVBar QClass D k (trajState fStar (ocpGreedyPolicy QClass D) s₀ ⟨k, Nat.lt_succ_of_le hk⟩) ≤
      ∑ j ∈ Finset.univ.filter (fun j : Fin H => k ≤ j.1),
        rStar (trajState fStar (ocpGreedyPolicy QClass D) s₀ j.castSucc,
          trajAction fStar (ocpGreedyPolicy QClass D) s₀ j) := by
  let π := ocpGreedyPolicy QClass D
  let st := trajState fStar π s₀
  let act := trajAction fStar π s₀
  suffices hrem : ∀ m : ℕ, ∀ k : ℕ, (hk : k ≤ H) → H - k = m →
      (∀ j : Fin H, k ≤ j.1 →
        ocpQBar QClass D j (st j.castSucc, act j) ≤
          rStar (st j.castSucc, act j) + ocpVBar QClass D (j.1 + 1) (st j.succ)) →
      ocpVBar QClass D k (st ⟨k, Nat.lt_succ_of_le hk⟩) ≤
        ∑ j ∈ Finset.univ.filter (fun j : Fin H => k ≤ j.1), rStar (st j.castSucc, act j) by
    exact hrem (H - k) k hk rfl hnoviol
  intro m
  induction m with
  | zero =>
    intro k hk hHk _
    have hkH : ¬ k < H := by omega
    have hempty : Finset.univ.filter (fun j : Fin H => k ≤ j.1) = ∅ := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
        not_le]
      omega
    rw [hempty, Finset.sum_empty]
    simp [ocpVBar, hkH]
  | succ m ih =>
    intro k hk hHk hnov
    have hkH : k < H := by omega
    let kf : Fin H := ⟨k, hkH⟩
    have hsplit : Finset.univ.filter (fun j : Fin H => k ≤ j.1) =
        insert kf (Finset.univ.filter (fun j : Fin H => k + 1 ≤ j.1)) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff, kf]
      omega
    have hnotmem : kf ∉ Finset.univ.filter (fun j : Fin H => k + 1 ≤ j.1) := by
      simp [kf]
    rw [hsplit, Finset.sum_insert hnotmem]
    have hnext := ih (k + 1) (Nat.succ_le_of_lt hkH) (by omega)
      (fun j hj => hnov j (Nat.le_of_succ_le hj))
    have hstep_k := hnov kf le_rfl
    have hgreedy : ocpVBar QClass D k (st ⟨k, Nat.lt_succ_of_le hk⟩) =
        ocpQBar QClass D kf (st kf.castSucc, act kf) :=
      (ocpQBar_greedy_eq_VBar QClass D kf (st kf.castSucc)).symm
    have hkf_succ : (⟨k + 1, Nat.lt_succ_of_le (Nat.succ_le_of_lt hkH)⟩ : Fin (H + 1)) = kf.succ := rfl
    rw [hkf_succ] at hnext
    change ocpQBar QClass D kf (st kf.castSucc, act kf) ≤
      rStar (st kf.castSucc, act kf) + ocpVBar QClass D (k + 1) (st kf.succ) at hstep_k
    rw [hgreedy]
    linarith

omit [Fintype A] [Nonempty A] in
/-- Helper: appending a 0-independent point `(z, y)` to an eluder-sequence constraint list
preserves `IsEluderSeq`. -/
lemma isEluderSeq_append_singleton {F : Set (S × A → ℝ)}
    {L : List ((S × A) × ℝ)} {p : (S × A) × ℝ}
    (hL : IsEluderSeq F (fun i : Fin L.length => (L[i]).1))
    (hp : EluderIndependent F {x | ∃ q ∈ L, q.1 = x} p.1) :
    IsEluderSeq F (fun i : Fin (L ++ [p]).length => ((L ++ [p])[i]).1) := by
  intro i
  by_cases hi : i.1 < L.length
  · have hget_i : (L ++ [p])[i] = L[i.1]'hi := by
      simp [List.getElem_append_left hi]
    dsimp only
    rw [hget_i]
    refine (hL ⟨i.1, hi⟩).mono_set ?_
    rintro x ⟨j, hj, rfl⟩
    have hjL : j.1 < L.length := lt_trans hj hi
    have hget_j : (L ++ [p])[j] = L[j.1]'hjL := by
      simp [List.getElem_append_left hjL]
    rw [hget_j]
    exact ⟨⟨j.1, hjL⟩, hj, rfl⟩
  · have hi_eq : i.1 = L.length := by
      have hlt := i.2
      simp only [List.length_append, List.length_singleton] at hlt
      omega
    have hget_i : (L ++ [p])[i] = p := by
      simp [hi_eq]
    dsimp only
    rw [hget_i]
    refine hp.mono_set ?_
    rintro x ⟨j, hj, rfl⟩
    have hjL : j.1 < L.length := by
      have : j.1 < i.1 := hj
      omega
    have hget_j : (L ++ [p])[j] = L[j.1]'hjL := by
      simp [List.getElem_append_left hjL]
    rw [hget_j]
    exact ⟨L[j.1]'hjL, List.getElem_mem hjL, rfl⟩

/-- **Core OCP Step Theorem**:
If `D` is `OCPValid`, then `D' := ocpStep ... D` is STILL `OCPValid`; furthermore:
- If the episode is suboptimal (`return < VStar 0 s₀`), the total constraint count
  `∑ h, (D h).length` strictly increases by 1!
- In all cases, `∑ h, (D h).length ≤ ∑ h, (D' h).length`. -/
theorem ocpStep_valid_and_progress {H : ℕ}
    {QClass : Fin H → Set (S × A → ℝ)}
    {fStar : S × A → S} {rStar : S × A → ℝ}
    (hreal : ∀ h : Fin H, QStar fStar rStar h ∈ QClass h)
    (hbdd : ∀ h : Fin H, ∀ z : S × A, BddAbove ((fun Q : S × A → ℝ => Q z) '' QClass h))
    (s₀ : S) {D : OCPConstraints S A H}
    (hval : OCPValid QClass fStar rStar D) :
    let D' := ocpStep QClass fStar rStar s₀ D
    OCPValid QClass fStar rStar D' ∧
    (∑ h : Fin H, (D h).length) ≤ (∑ h : Fin H, (D' h).length) ∧
    (episodeReturn (addReturn rStar) fStar (ocpGreedyPolicy QClass D) s₀ <
        VStar fStar rStar H 0 s₀ →
      (∑ h : Fin H, (D h).length) + 1 = ∑ h : Fin H, (D' h).length) := by
  classical
  intro D'
  let π := ocpGreedyPolicy QClass D
  let st := trajState fStar π s₀
  let act := trajAction fStar π s₀
  let viol : Finset (Fin H) := Finset.univ.filter fun h : Fin H =>
    rStar (st h.castSucc, act h) + ocpVBar QClass D (h.1 + 1) (st h.succ) <
      ocpQBar QClass D h (st h.castSucc, act h)
  have hopt := ocp_optimism hreal hbdd hval.1
  by_cases hne : viol.Nonempty
  · let hStar := viol.max' hne
    let y : ℝ := ∑ k ∈ Finset.univ.filter (fun k : Fin H => hStar.1 ≤ k.1),
      rStar (st k.castSucc, act k)
    have hD'_eq : D' = fun h => if h = hStar then D h ++ [((st hStar.castSucc, act hStar), y)] else D h := by
      simp [D', ocpStep, hne, hStar, y, viol, π, st, act]
    -- 1. Prove exact equality `QStar hStar (s_{h*}, a_{h*}) = y`
    have hnov_after : ∀ j : Fin H, hStar.1 + 1 ≤ j.1 →
        ocpQBar QClass D j (st j.castSucc, act j) ≤
          rStar (st j.castSucc, act j) + ocpVBar QClass D (j.1 + 1) (st j.succ) := by
      intro j hj
      by_contra hlt
      push Not at hlt
      have hjv : j ∈ viol := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt⟩
      have hle := Finset.le_max' viol j hjv
      have : j.1 ≤ hStar.1 := hle
      omega
    have htel := ocp_telescope_le QClass fStar rStar s₀ D (hStar.1 + 1) (Nat.succ_le_of_lt hStar.2) hnov_after
    have htail_le := tail_return_le_VStar fStar rStar st act (fun h => trajState_succ fStar π s₀ h)
      (hStar.1 + 1) (Nat.succ_le_of_lt hStar.2)
    have hV_le_bar := hopt.2 (hStar.1 + 1) (st ⟨hStar.1 + 1, Nat.lt_succ_of_le (Nat.succ_le_of_lt hStar.2)⟩)
    have hV_eq_tail : VStar fStar rStar H (hStar.1 + 1) (st hStar.succ) =
        ∑ k ∈ Finset.univ.filter (fun k : Fin H => hStar.1 + 1 ≤ k.1),
          rStar (st k.castSucc, act k) := by
      have hs_eq : (⟨hStar.1 + 1, Nat.lt_succ_of_le (Nat.succ_le_of_lt hStar.2)⟩ : Fin (H + 1)) = hStar.succ := rfl
      rw [hs_eq] at htel htail_le hV_le_bar
      linarith
    have hVBar_eq_VStar : ocpVBar QClass D (hStar.1 + 1) (st hStar.succ) =
        VStar fStar rStar H (hStar.1 + 1) (st hStar.succ) := by
      have hs_eq : (⟨hStar.1 + 1, Nat.lt_succ_of_le (Nat.succ_le_of_lt hStar.2)⟩ : Fin (H + 1)) = hStar.succ := rfl
      rw [hs_eq] at htel htail_le hV_le_bar
      linarith
    have hsucc : fStar (st hStar.castSucc, act hStar) = st hStar.succ :=
      (trajState_succ fStar π s₀ hStar).symm
    have hy_eq : QStar fStar rStar hStar (st hStar.castSucc, act hStar) = y := by
      rw [QStar_eq_bellman, hsucc, hV_eq_tail]
      have hsplit : Finset.univ.filter (fun k : Fin H => hStar.1 ≤ k.1) =
          insert hStar (Finset.univ.filter (fun k : Fin H => hStar.1 + 1 ≤ k.1)) := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
        omega
      have hnotmem : hStar ∉ Finset.univ.filter (fun k : Fin H => hStar.1 + 1 ≤ k.1) := by
        simp
      simp only [y, hsplit, Finset.sum_insert hnotmem]
    -- 2. Prove `(s_{h*}, a_{h*})` is 0-independent of `D hStar` w.r.t. `QClass hStar`
    have hstrict : QStar fStar rStar hStar (st hStar.castSucc, act hStar) <
        ocpQBar QClass D hStar (st hStar.castSucc, act hStar) := by
      have hviol := (Finset.mem_filter.mp (Finset.max'_mem viol hne)).2
      rw [QStar_eq_bellman, hsucc, ← hVBar_eq_VStar]
      exact hviol
    have hne_cons : ((fun Q : S × A → ℝ => Q (st hStar.castSucc, act hStar)) ''
        ocpConsistent QClass D hStar).Nonempty :=
      ⟨_, ⟨QStar fStar rStar hStar, ⟨hreal hStar, hval.1 hStar⟩, rfl⟩⟩
    rcases exists_lt_of_lt_csSup hne_cons hstrict with
      ⟨_, ⟨QHat, ⟨hQHat_cls, hQHat_cons⟩, rfl⟩, hQgt⟩
    have hindep : EluderIndependent (QClass hStar)
        {x | ∃ q ∈ D hStar, q.1 = x} (st hStar.castSucc, act hStar) := by
      refine ⟨QStar fStar rStar hStar, hreal hStar, QHat, hQHat_cls, ?_, ne_of_lt hQgt⟩
      rintro x ⟨q, hq, rfl⟩
      rw [hval.1 hStar q hq, hQHat_cons q hq]
    -- 3. Prove `OCPValid D'` and exact length increase `+1`
    have hval' : OCPValid QClass fStar rStar D' := by
      constructor
      · intro h p hp
        by_cases hh : h = hStar
        · subst hh
          have hDh : D' hStar = D hStar ++ [((st hStar.castSucc, act hStar), y)] := by
            rw [hD'_eq]; simp
          rw [hDh] at hp
          simp only [List.mem_append, List.mem_singleton] at hp
          rcases hp with hp_old | rfl
          · exact hval.1 hStar p hp_old
          · exact hy_eq
        · have hDh : D' h = D h := by rw [hD'_eq]; simp [hh]
          rw [hDh] at hp
          exact hval.1 h p hp
      · intro h
        have htrans : ∀ {L₁ L₂ : List ((S × A) × ℝ)}, L₁ = L₂ →
            IsEluderSeq (QClass h) (fun i : Fin L₁.length => L₁[i].1) →
            IsEluderSeq (QClass h) (fun i : Fin L₂.length => L₂[i].1) := by
          intro L₁ L₂ hL
          subst hL
          exact id
        by_cases hh : h = hStar
        · subst hh
          have hDh : D hStar ++ [((st hStar.castSucc, act hStar), y)] = D' hStar := by
            rw [hD'_eq]; simp
          exact htrans hDh (isEluderSeq_append_singleton
            (p := ((st hStar.castSucc, act hStar), y)) (hval.2 hStar) hindep)
        · have hDh : D h = D' h := by rw [hD'_eq]; simp [hh]
          exact htrans hDh (hval.2 h)
    have hlen : (∑ h : Fin H, (D h).length) + 1 = ∑ h : Fin H, (D' h).length := by
      rw [hD'_eq]
      have hterm : ∀ h : Fin H,
          (if h = hStar then D h ++ [((st hStar.castSucc, act hStar), y)] else D h).length =
            (D h).length + if h = hStar then 1 else 0 := by
        intro h
        split_ifs <;> simp
      simp [hterm, Finset.sum_add_distrib]
    exact ⟨hval', by omega, fun _ => hlen⟩
  · -- No violation: `D' = D` AND episode has ZERO regret!
    have hD'_eq : D' = D := by
      simp [D', ocpStep, hne, viol, π, st, act]
    have hnov_all : ∀ j : Fin H, 0 ≤ j.1 →
        ocpQBar QClass D j (st j.castSucc, act j) ≤
          rStar (st j.castSucc, act j) + ocpVBar QClass D (j.1 + 1) (st j.succ) := by
      intro j _
      by_contra hlt
      push Not at hlt
      exact hne ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt⟩⟩
    have htel := ocp_telescope_le QClass fStar rStar s₀ D 0 (Nat.zero_le H) hnov_all
    have hall : Finset.univ.filter (fun j : Fin H => 0 ≤ j.1) = Finset.univ := by
      ext j; simp
    rw [hall] at htel
    have hV0 := hopt.2 0 s₀
    have hzero_reg : VStar fStar rStar H 0 s₀ ≤ episodeReturn (addReturn rStar) fStar π s₀ := by
      exact hV0.trans htel
    rw [hD'_eq]
    refine ⟨hval, le_rfl, fun hsub => ?_⟩
    linarith

/-- **Main Value-Based OCP Theorem (Wen & Van Roy 2013/2017)**:
If `Q*_h ∈ QClass h` and `EluderDimLe (QClass h) (d h)` for every stage `h : Fin H`,
then for EVERY number of episodes `N` and ANY (fixed or varying) start states `s₀ : ℕ → S`,
OCP suffers at most `∑ h : Fin H, d h` suboptimal episodes in total, without ever learning a model. -/
theorem ocp_card_suboptimal_le {H : ℕ}
    {QClass : Fin H → Set (S × A → ℝ)} {d : Fin H → ℕ}
    (hdim : ∀ h : Fin H, EluderDimLe (QClass h) (d h))
    {fStar : S × A → S} {rStar : S × A → ℝ}
    (hreal : ∀ h : Fin H, QStar fStar rStar h ∈ QClass h)
    (hbdd : ∀ h : Fin H, ∀ z : S × A, BddAbove ((fun Q : S × A → ℝ => Q z) '' QClass h))
    (s₀ : ℕ → S) (N : ℕ) :
    ((Finset.range N).filter fun t =>
      episodeReturn (addReturn rStar) fStar
        (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t) <
      VStar fStar rStar H 0 (s₀ t)).card ≤ ∑ h : Fin H, d h := by
  classical
  have hvalid : ∀ t, OCPValid QClass fStar rStar (ocpTrace QClass fStar rStar s₀ t) := by
    intro t
    induction t with
    | zero =>
      refine ⟨fun h p hp => by simp [ocpTrace] at hp, fun h => ?_⟩
      intro i
      exact Fin.elim0 i
    | succ t ih =>
      exact (ocpStep_valid_and_progress hreal hbdd (s₀ t) ih).1
  let totLen : ℕ → ℕ := fun t => ∑ h : Fin H, (ocpTrace QClass fStar rStar s₀ t h).length
  have hcount_le_len : ∀ n : ℕ,
      ((Finset.range n).filter fun t =>
        episodeReturn (addReturn rStar) fStar
          (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t) <
        VStar fStar rStar H 0 (s₀ t)).card ≤ totLen n := by
    intro n
    induction n with
    | zero => simp [totLen, ocpTrace]
    | succ n ih =>
      rw [Finset.range_add_one, Finset.filter_insert]
      have hstep := ocpStep_valid_and_progress hreal hbdd (s₀ n) (hvalid n)
      split_ifs with hsub
      · rw [Finset.card_insert_of_notMem (by simp)]
        have hinc : totLen n + 1 = totLen (n + 1) := hstep.2.2 hsub
        omega
      · have hmono : totLen n ≤ totLen (n + 1) := hstep.2.1
        omega
  have hlen_le_sum : totLen N ≤ ∑ h : Fin H, d h := by
    refine Finset.sum_le_sum fun h _ => ?_
    exact hdim h _ ((hvalid N).2 h)
  exact (hcount_le_len N).trans hlen_le_sum

/-- Total regret corollary for OCP: `∑_{t < N} (V*_0(s₀ t) - R_t) ≤ (∑ h, d h) * Δ`. -/
theorem ocp_total_regret_le {H : ℕ}
    {QClass : Fin H → Set (S × A → ℝ)} {d : Fin H → ℕ}
    (hdim : ∀ h : Fin H, EluderDimLe (QClass h) (d h))
    {fStar : S × A → S} {rStar : S × A → ℝ}
    (hreal : ∀ h : Fin H, QStar fStar rStar h ∈ QClass h)
    (hbdd : ∀ h : Fin H, ∀ z : S × A, BddAbove ((fun Q : S × A → ℝ => Q z) '' QClass h))
    {Δ : ℝ} (hΔ0 : 0 ≤ Δ) (s₀ : ℕ → S)
    (hΔ : ∀ t, VStar fStar rStar H 0 (s₀ t) -
      episodeReturn (addReturn rStar) fStar
        (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t) ≤ Δ)
    (N : ℕ) :
    ∑ t ∈ Finset.range N,
      (VStar fStar rStar H 0 (s₀ t) -
        episodeReturn (addReturn rStar) fStar
          (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t)) ≤
      ((∑ h : Fin H, d h : ℕ) : ℝ) * Δ := by
  classical
  let reg : ℕ → ℝ := fun t => VStar fStar rStar H 0 (s₀ t) -
    episodeReturn (addReturn rStar) fStar
      (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t)
  let bad := (Finset.range N).filter (fun t =>
    episodeReturn (addReturn rStar) fStar
      (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t) <
    VStar fStar rStar H 0 (s₀ t))
  let good := (Finset.range N).filter (fun t => ¬
    episodeReturn (addReturn rStar) fStar
      (ocpGreedyPolicy QClass (ocpTrace QClass fStar rStar s₀ t)) (s₀ t) <
    VStar fStar rStar H 0 (s₀ t))
  have hsplit : ∑ t ∈ Finset.range N, reg t = (∑ t ∈ bad, reg t) + ∑ t ∈ good, reg t :=
    (Finset.sum_filter_add_sum_filter_not _ _ reg).symm
  have hgood : ∑ t ∈ good, reg t ≤ 0 := by
    refine Finset.sum_nonpos fun t ht => ?_
    have hge := not_lt.mp (Finset.mem_filter.mp ht).2
    simp only [reg]
    linarith
  have hbad_card : bad.card ≤ ∑ h : Fin H, d h :=
    ocp_card_suboptimal_le hdim hreal hbdd s₀ N
  have hbad : ∑ t ∈ bad, reg t ≤ ((∑ h : Fin H, d h : ℕ) : ℝ) * Δ := by
    calc ∑ t ∈ bad, reg t
        ≤ ∑ _t ∈ bad, Δ := Finset.sum_le_sum fun t _ => hΔ t
      _ = (bad.card : ℝ) * Δ := by simp
      _ ≤ ((∑ h : Fin H, d h : ℕ) : ℝ) * Δ :=
          mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hbad_card) hΔ0
  change ∑ t ∈ Finset.range N, reg t ≤ _
  linarith

end ValueBasedOCP

/-! ## Section 8: Concrete Satisfiable Instances (Non-Vacuity Verification) -/

section ConcreteInstances

/-- Concrete 3D state space (`m = 3`), 2D feature space (`d = 2 < m`), 2 actions, horizon `H = 3`.
Demonstrates vector-valued next states where the bound is `d = 2` (independent of `m = 3`, `H = 3`,
and `N`), nonlinear continuous bounded reward, compact model class `W₀`, exact maximizer attainment,
and the exact BAMDP additive bound `V*_N - V_N(π_opt) ≤ 2 * 3 = 6`. -/
abbrev Vec3 := Fin 3 → ℝ
abbrev Vec2 := Fin 2 → ℝ

def exPhi (z : Vec3 × Bool) : Vec2 :=
  fun j => if j = 0 then z.1 0 else if z.2 then 1 else -1

/-- Smooth nonlinear bounded step reward `r(s, a) = 1 / (1 + (s 0)^2 + (s 1)^2 + (s 2)^2) ∈ (0, 1]`. -/
def exReward (z : Vec3 × Bool) : ℝ :=
  1 / (1 + (z.1 0) ^ 2 + (z.1 1) ^ 2 + (z.1 2) ^ 2)

def exReturn (st : Fin 4 → Vec3) (act : Fin 3 → Bool) : ℝ :=
  addReturn (H := 3) exReward st act

/-- Two concrete continuous linear dynamics matrices `W_A, W_B : Vec2 →L[ℝ] Vec3`. -/
def exWA : Vec2 →L[ℝ] Vec3 :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v j => if j = 0 then v 0 + v 1 else if j = 1 then v 0 - v 1 else 2 * v 1
      map_add' := fun x y => by funext j; fin_cases j <;> simp <;> ring
      map_smul' := fun c x => by funext j; fin_cases j <;> simp <;> ring }

def exWB : Vec2 →L[ℝ] Vec3 :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v j => if j = 0 then -v 0 + v 1 else if j = 1 then 2 * v 0 else v 0 + v 1
      map_add' := fun x y => by funext j; fin_cases j <;> simp <;> ring
      map_smul' := fun c x => by funext j; fin_cases j <;> simp <;> ring }

lemma exReward_mem_Icc (z : Vec3 × Bool) : 0 ≤ exReward z ∧ exReward z ≤ 1 := by
  unfold exReward
  have hpos : (0 : ℝ) < 1 + (z.1 0) ^ 2 + (z.1 1) ^ 2 + (z.1 2) ^ 2 := by positivity
  have hge : (1 : ℝ) ≤ 1 + (z.1 0) ^ 2 + (z.1 1) ^ 2 + (z.1 2) ^ 2 := by
    nlinarith [sq_nonneg (z.1 0), sq_nonneg (z.1 1), sq_nonneg (z.1 2)]
  exact ⟨by positivity, (div_le_one hpos).mpr hge⟩

lemma exReturn_range (st₁ : Fin 4 → Vec3) (act₁ : Fin 3 → Bool)
    (st₂ : Fin 4 → Vec3) (act₂ : Fin 3 → Bool) :
    exReturn st₁ act₁ - exReturn st₂ act₂ ≤ 3 := by
  unfold exReturn addReturn
  have h1 : ∑ h : Fin 3, exReward (st₁ h.castSucc, act₁ h) ≤ 3 := by
    calc ∑ h : Fin 3, exReward (st₁ h.castSucc, act₁ h)
        ≤ ∑ _h : Fin 3, (1 : ℝ) := Finset.sum_le_sum fun h _ => (exReward_mem_Icc _).2
      _ = 3 := by norm_num
  have h2 : 0 ≤ ∑ h : Fin 3, exReward (st₂ h.castSucc, act₂ h) :=
    Finset.sum_nonneg fun h _ => (exReward_mem_Icc _).1
  linarith

lemma exPhi_continuous : Continuous exPhi := by
  refine continuous_pi fun j => ?_
  by_cases hj : j = 0
  · subst hj
    simp only [exPhi, ↓reduceIte]
    exact (continuous_apply 0).comp continuous_fst
  · simp only [exPhi, hj, ↓reduceIte]
    exact (continuous_of_discreteTopology (f := fun b : Bool => if b then (1 : ℝ) else -1)).comp
      continuous_snd

lemma exReturn_continuous : Continuous (Function.uncurry exReturn) := by
  have hterm : ∀ h : Fin 3, Continuous (fun p : (Fin 4 → Vec3) × (Fin 3 → Bool) =>
      exReward (p.1 h.castSucc, p.2 h)) := by
    intro h
    unfold exReward
    have c0 : Continuous (fun p : (Fin 4 → Vec3) × (Fin 3 → Bool) => p.1 h.castSucc 0) :=
      (continuous_apply 0).comp ((continuous_apply h.castSucc).comp continuous_fst)
    have c1 : Continuous (fun p : (Fin 4 → Vec3) × (Fin 3 → Bool) => p.1 h.castSucc 1) :=
      (continuous_apply 1).comp ((continuous_apply h.castSucc).comp continuous_fst)
    have c2 : Continuous (fun p : (Fin 4 → Vec3) × (Fin 3 → Bool) => p.1 h.castSucc 2) :=
      (continuous_apply 2).comp ((continuous_apply h.castSucc).comp continuous_fst)
    have hden : Continuous (fun p : (Fin 4 → Vec3) × (Fin 3 → Bool) =>
        1 + (p.1 h.castSucc 0) ^ 2 + (p.1 h.castSucc 1) ^ 2 + (p.1 h.castSucc 2) ^ 2) :=
      ((continuous_const.add (c0.pow 2)).add (c1.pow 2)).add (c2.pow 2)
    have hne : ∀ p : (Fin 4 → Vec3) × (Fin 3 → Bool),
        1 + (p.1 h.castSucc 0) ^ 2 + (p.1 h.castSucc 1) ^ 2 + (p.1 h.castSucc 2) ^ 2 ≠ 0 :=
      fun p => ne_of_gt (by positivity)
    exact continuous_const.div hden hne
  have heq : Function.uncurry exReturn = fun p =>
      exReward (p.1 (0 : Fin 3).castSucc, p.2 0) +
      exReward (p.1 (1 : Fin 3).castSucc, p.2 1) +
      exReward (p.1 (2 : Fin 3).castSucc, p.2 2) := by
    funext p
    unfold Function.uncurry exReturn addReturn
    rw [Fin.sum_univ_three]
  rw [heq]
  exact ((hterm 0).add (hterm 1)).add (hterm 2)

/-- **Concrete Instance 1 (Vector-Valued Linear MDP + Compactness + Exact BAMDP Bound)**:
With 3D states (`Vec3`), 2D features (`Vec2`, `d = 2`), horizon `H = 3`, nonlinear reward in
`[0, 1]` (so `Δ = 3`), compact class `W₀ = {exWA, exWB}`, and uniform prior `(1/2, 1/2)`:
1. For EVERY `N` and ANY varying start states `s₀`, exact optimistic planning suffers at most `2`
   suboptimal episodes (independent of `m = 3`, `H = 3`, `N`) and total regret `≤ 6`.
2. Against ALL causal intra-episode adaptive policies, `V*_N - V_N(π_opt) ≤ 6` for every `N`. -/
theorem concrete_vector_linear_mdp_exact_and_bamdp (s₀ : Bool → ℕ → Vec3) (N : ℕ) :
    let W₀ : Set (Vec2 →L[ℝ] Vec3) := {exWA, exWB}
    let F : Set (Vec3 × Bool → Vec3) := {f | ∃ W ∈ W₀, ∀ z, f z = W (exPhi z)}
    let fPrior : Bool → Vec3 × Bool → Vec3 := fun b z => (if b then exWA else exWB) (exPhi z)
    let w : Bool → ℝ := fun _ => 1 / 2
    let expVal : AdaptivePolicy Vec3 Bool 3 → ℝ :=
      fun π => ∑ b : Bool, w b * adaptiveTotalReturn exReturn N π (fPrior b) (s₀ b)
    let π_opt := nearOptimisticPolicy F exReturn (fun _ => 0)
    EluderDimLe F 2 ∧
    (∀ b : Bool,
      ((Finset.range N).filter fun t =>
        0 < optimalReturn exReturn (fPrior b) (s₀ b t) -
          adaptiveEpReturn exReturn π_opt (fPrior b) (s₀ b) t).card ≤ 2) ∧
    sSup (Set.range expVal) - expVal π_opt ≤ 6 := by
  intro W₀ F fPrior w expVal π_opt
  have hfinrank : Module.finrank ℝ Vec2 = 2 := by simp [Vec2]
  have hdim : EluderDimLe F 2 := by
    rw [← hfinrank]
    have hlin : EluderDimLe {f : Vec3 × Bool → Vec3 | ∃ W : Vec2 →ₗ[ℝ] Vec3, ∀ z, f z = W (exPhi z)}
        (Module.finrank ℝ Vec2) :=
      eluderDimLe_linear (K := ℝ) (E := Vec2) (V := Vec3) exPhi
    intro k z hz
    exact hlin z (fun i => (hz i).mono_class (by rintro f ⟨W, _, hf⟩; exact ⟨W.toLinearMap, hf⟩))
  have hW₀_compact : IsCompact W₀ := (Set.toFinite W₀).isCompact
  have hatt : ∀ past : List (List ((Vec3 × Bool) × Vec3)), ∀ s_init : Vec3,
      (consistentWithHist F past).Nonempty →
      ∃ fHat ∈ consistentWithHist F past, ∃ aHat : Fin 3 → Bool,
        ∀ f ∈ consistentWithHist F past, ∀ a : Fin 3 → Bool,
          episodeReturn exReturn f (openLoop a) s_init ≤
            episodeReturn exReturn fHat (openLoop aHat) s_init := by
    intro past s_init ⟨f₀, ⟨⟨W₀_el, hW₀_mem, hf₀W⟩, hf₀_hist⟩⟩
    have hhistW : ∀ o ∈ past.flatten, W₀_el (exPhi o.1) = o.2 := by
      intro o ho
      rw [List.mem_flatten] at ho
      rcases ho with ⟨ep, hep, ho_ep⟩
      rw [← hf₀W o.1]
      exact hf₀_hist ep hep o ho_ep
    rcases (exists_exact_optimistic_plan_linear exPhi exPhi_continuous exReturn exReturn_continuous
      W₀ hW₀_compact past.flatten hW₀_mem hhistW s_init).2 with ⟨WHat, ⟨hWHat_W₀, hWHat_hist⟩, aHat, hmax⟩
    have hcons_Hat : (fun z => WHat (exPhi z)) ∈ consistentWithHist F past := by
      refine ⟨⟨WHat, hWHat_W₀, fun _ => rfl⟩, fun ep hep o ho => ?_⟩
      exact hWHat_hist o (List.mem_flatten.mpr ⟨ep, hep, ho⟩)
    refine ⟨fun z => WHat (exPhi z), hcons_Hat, aHat, fun f ⟨⟨W, hW_mem, hfW⟩, hf_hist⟩ a => ?_⟩
    have hW_hist : ∀ o ∈ past.flatten, W (exPhi o.1) = o.2 := by
      intro o ho
      rw [List.mem_flatten] at ho
      rcases ho with ⟨ep, hep, ho_ep⟩
      rw [← hfW o.1]
      exact hf_hist ep hep o ho_ep
    have hf_eq : f = fun z => W (exPhi z) := funext hfW
    rw [hf_eq]
    exact hmax W ⟨hW_mem, hW_hist⟩ a
  have hR_bdd : BddAbove (Set.range (Function.uncurry exReturn)) := by
    refine ⟨3, ?_⟩
    rintro _ ⟨⟨st, act⟩, rfl⟩
    unfold Function.uncurry exReturn addReturn
    calc ∑ h : Fin 3, exReward (st h.castSucc, act h)
        ≤ ∑ _h : Fin 3, (1 : ℝ) := Finset.sum_le_sum fun h _ => (exReward_mem_Icc _).2
      _ = 3 := by norm_num
  have hf_mem : ∀ b : Bool, fPrior b ∈ F := by
    intro b
    cases b
    · exact ⟨exWB, Set.mem_insert_of_mem _ rfl, fun _ => rfl⟩
    · exact ⟨exWA, Set.mem_insert _ _, fun _ => rfl⟩
  have hbamdp := bamdp_additive_bound_finite_exact hdim hR_bdd (Δ := 3) (by norm_num)
    exReturn_range hatt w (fun _ => by norm_num) (by simp [w]) fPrior hf_mem s₀ N
  refine ⟨hdim, fun b => (exactOptimisticPolicy_regret_le hdim (Δ := 3) (by norm_num)
    exReturn_range hatt (hf_mem b) (s₀ b) N).1, ?_⟩
  have h6 : ((2 : ℕ) : ℝ) * 3 = 6 := by norm_num
  have hbamdp' : sSup (Set.range expVal) - expVal π_opt ≤ ((2 : ℕ) : ℝ) * 3 := hbamdp
  linarith

/-- **Concrete Instance 2 (Value-Based OCP)**:
`S = ℝ`, `A = Bool`, `H = 2`, `f*(s, a) = s + (if a then 1 else -1)`,
`r*(s, a) = if a then 1 else 0`.
Then `Q*_1(s, a) = if a then 1 else 0` and `Q*_0(s, a) = (if a then 1 else 0) + 1`, both
realizable in a 2D bounded linear class `QClass h` (`d h = 2`), giving at most `2 + 2 = 4`
suboptimal episodes for every `N` and ANY varying start states `s₀`. -/
def ocpExF (z : ℝ × Bool) : ℝ := z.1 + if z.2 then 1 else -1
def ocpExR (z : ℝ × Bool) : ℝ := if z.2 then 1 else 0
def ocpExPsi (z : ℝ × Bool) : Vec2 := fun j => if j = 0 then (if z.2 then 1 else 0) else 1

def ocpExQClass (_h : Fin 2) : Set (ℝ × Bool → ℝ) :=
  {Q | ∃ θ : Vec2 →ₗ[ℝ] ℝ, (∀ z, Q z = θ (ocpExPsi z)) ∧ (∀ z, Q z ≤ 5)}

theorem concrete_value_based_ocp (s₀ : ℕ → ℝ) (N : ℕ) :
    ((Finset.range N).filter fun t =>
      episodeReturn (addReturn ocpExR) ocpExF
        (ocpGreedyPolicy ocpExQClass (ocpTrace ocpExQClass ocpExF ocpExR s₀ t)) (s₀ t) <
      VStar ocpExF ocpExR 2 0 (s₀ t)).card ≤ 4 := by
  have hfinrank : Module.finrank ℝ Vec2 = 2 := by simp [Vec2]
  have hdim : ∀ h : Fin 2, EluderDimLe (ocpExQClass h) 2 := by
    intro h
    rw [← hfinrank]
    have hlin : EluderDimLe {f : ℝ × Bool → ℝ | ∃ θ : Vec2 →ₗ[ℝ] ℝ, ∀ z, f z = θ (ocpExPsi z)}
        (Module.finrank ℝ Vec2) :=
      eluderDimLe_linear (K := ℝ) (E := Vec2) (V := ℝ) ocpExPsi
    intro k z hz
    exact hlin z (fun i => (hz i).mono_class (by rintro Q ⟨θ, hQ, _⟩; exact ⟨θ, hQ⟩))
  have hreal : ∀ h : Fin 2, QStar ocpExF ocpExR h ∈ ocpExQClass h := by
    intro h
    fin_cases h
    · -- Stage h = 0: Q*_0(s, a) = (if a then 1 else 0) + 1
      let θ₀ : Vec2 →ₗ[ℝ] ℝ :=
        { toFun := fun v => v 0 + v 1
          map_add' := fun x y => by simp; ring
          map_smul' := fun c x => by simp; ring }
      refine ⟨θ₀, fun ⟨s, a⟩ => ?_, fun ⟨s, a⟩ => ?_⟩
      · simp only [QStar, VStarRem, ocpExR, ocpExF, θ₀, ocpExPsi, LinearMap.coe_mk, AddHom.coe_mk]
        cases a <;> simp
      · simp only [QStar, VStarRem, ocpExR, ocpExF]
        have hsup : Finset.univ.sup' Finset.univ_nonempty
            (fun act : Bool => (if act then (1 : ℝ) else 0) + 0) ≤ 1 :=
          Finset.sup'_le _ _ fun act _ => by cases act <;> norm_num
        cases a <;> simp only [↓reduceIte, Bool.false_eq_true] <;> linarith
    · -- Stage h = 1: Q*_1(s, a) = if a then 1 else 0
      let θ₁ : Vec2 →ₗ[ℝ] ℝ :=
        { toFun := fun v => v 0
          map_add' := fun x y => by simp
          map_smul' := fun c x => by simp }
      refine ⟨θ₁, fun ⟨s, a⟩ => ?_, fun ⟨s, a⟩ => ?_⟩
      · cases a <;> simp [QStar, VStarRem, ocpExR, θ₁, ocpExPsi]
      · cases a <;> simp [QStar, VStarRem, ocpExR]
  have hbdd : ∀ h : Fin 2, ∀ z : ℝ × Bool, BddAbove ((fun Q : ℝ × Bool → ℝ => Q z) '' ocpExQClass h) := by
    intro h z
    refine ⟨5, ?_⟩
    rintro _ ⟨Q, ⟨_, _, hle⟩, rfl⟩
    exact hle z
  have hres := ocp_card_suboptimal_le (d := fun _ => 2) hdim hreal hbdd s₀ N
  simpa using hres

end ConcreteInstances

end SessionTheoryMDP

#print axioms SessionTheoryMDP.eluderDimLe_linear_affine
#print axioms SessionTheoryMDP.eluderDimLe_linear
#print axioms SessionTheoryMDP.eluderDimLe_comp_injective
#print axioms SessionTheoryMDP.eluderDimLe_prod
#print axioms SessionTheoryMDP.eluderDimLe_pi
#print axioms SessionTheoryMDP.eluderDimLe_finite_domain
#print axioms SessionTheoryMDP.eluderDimLe_finite_class
#print axioms SessionTheoryMDP.exists_first_divergence
#print axioms SessionTheoryMDP.finrank_lt_of_divergence
#print axioms SessionTheoryMDP.finrank_lt_of_predicted_span_exit
#print axioms SessionTheoryMDP.card_suboptimal_episodes_le
#print axioms SessionTheoryMDP.total_regret_le
#print axioms SessionTheoryMDP.total_regret_exact_le
#print axioms SessionTheoryMDP.linear_mdp_suboptimal_and_regret
#print axioms SessionTheoryMDP.exists_near_optimistic_pair
#print axioms SessionTheoryMDP.exists_exact_optimistic_plan
#print axioms SessionTheoryMDP.exists_exact_optimistic_plan_linear
#print axioms SessionTheoryMDP.card_suboptimal_unknown_step_reward_le
#print axioms SessionTheoryMDP.linear_unknown_step_reward_shared
#print axioms SessionTheoryMDP.card_suboptimal_unknown_traj_reward_le
#print axioms SessionTheoryMDP.eluderDimLe_linear_traj_sum
#print axioms SessionTheoryMDP.nearOptimisticPolicy_regret_le
#print axioms SessionTheoryMDP.exactOptimisticPolicy_regret_le
#print axioms SessionTheoryMDP.bamdp_additive_bound_finite
#print axioms SessionTheoryMDP.bamdp_additive_bound_finite_exact
#print axioms SessionTheoryMDP.bamdp_additive_bound_measure
#print axioms SessionTheoryMDP.randomized_policy_bound_measure
#print axioms SessionTheoryMDP.VStar_zero_eq_optimalReturn
#print axioms SessionTheoryMDP.ocp_card_suboptimal_le
#print axioms SessionTheoryMDP.ocp_total_regret_le
#print axioms SessionTheoryMDP.concrete_vector_linear_mdp_exact_and_bamdp
#print axioms SessionTheoryMDP.concrete_value_based_ocp

