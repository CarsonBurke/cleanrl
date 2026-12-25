import Mathlib.Tactic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Analysis.Normed.Field.Basic

/-!
One lifetime in one unknown world.

`Ω` worlds, `X` behaviors (what one whole episode does), `O` what is observed after an episode.
Part A: noiseless linear returns, any (possibly infinite) set of candidate worlds, a bare trajectory.
Part B: the Bayes-adaptive problem: finite worlds, arbitrary likelihood, randomized history-dependent policies.
Part C: optimism and Thompson sampling are within `d * Δ` of the Bayes optimum for every horizon.
-/

open Finset Module

set_option linter.unusedSectionVars false

namespace Bamdp

/-! ## Part A: optimism along a trajectory -/

section Trajectory

variable {E X : Type*} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]

/-- Span of the features of the first `t` behaviors. -/
def played (φ : X → E) (x : ℕ → X) (t : ℕ) : Submodule ℝ E := Submodule.span ℝ ((φ ∘ x) '' Set.Iio t)

omit [FiniteDimensional ℝ E] in
theorem played_mono (φ : X → E) (x : ℕ → X) (t : ℕ) : played φ x t ≤ played φ x (t + 1) :=
  Submodule.span_mono (Set.image_mono (Set.Iio_subset_Iio (Nat.le_succ t)))

omit [FiniteDimensional ℝ E] in
theorem mem_played_succ (φ : X → E) (x : ℕ → X) (t : ℕ) : φ (x t) ∈ played φ x (t + 1) :=
  Submodule.subset_span ⟨t, Nat.lt_succ_self t, rfl⟩

open Classical in
/-- Episodes whose feature is new number at most the dimension reached. -/
theorem card_new_le (φ : X → E) (x : ℕ → X) (N : ℕ) :
    ((range N).filter fun t => φ (x t) ∉ played φ x t).card ≤ finrank ℝ (played φ x N) := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [range_add_one, filter_insert]
    split_ifs with h
    · exact ih.trans (Submodule.finrank_mono (played_mono φ x N))
    · rw [card_insert_of_notMem (by simp)]
      have hlt : played φ x N < played φ x (N + 1) :=
        lt_of_le_of_ne (played_mono φ x N) fun e => h (e ▸ mem_played_succ φ x N)
      exact lt_of_le_of_lt ih (Submodule.finrank_lt_finrank_of_lt hlt)

/-- `x` is optimistic for the candidate worlds `C` when the true world is `θ`: each behavior is best for
the most favorable candidate that reproduces every return seen so far. -/
def OptimisticRun (φ : X → E) (C : Set (E →ₗ[ℝ] ℝ)) (θ : E →ₗ[ℝ] ℝ) (x : ℕ → X) : Prop :=
  ∀ t, ∃ η ∈ C, (∀ s < t, η (φ (x s)) = θ (φ (x s))) ∧
    ∀ ζ ∈ C, (∀ s < t, ζ (φ (x s)) = θ (φ (x s))) → ∀ y, ζ (φ y) ≤ η (φ (x t))

variable {φ : X → E} {C : Set (E →ₗ[ℝ] ℝ)} {θ : E →ₗ[ℝ] ℝ} {x : ℕ → X}

omit [FiniteDimensional ℝ E] in
/-- An optimistic episode with a feature in the known span is exactly optimal. -/
theorem optimal_of_mem (hθ : θ ∈ C) (hx : OptimisticRun φ C θ x) (t : ℕ) (h : φ (x t) ∈ played φ x t) (y : X) :
    θ (φ y) ≤ θ (φ (x t)) := by
  obtain ⟨η, -, hη, hbest⟩ := hx t
  have hle : played φ x t ≤ LinearMap.eqLocus η θ := by
    refine Submodule.span_le.mpr ?_
    rintro _ ⟨s, hs, rfl⟩
    exact hη s hs
  have : η (φ (x t)) = θ (φ (x t)) := hle h
  exact this ▸ hbest θ hθ (fun _ _ => rfl) y

open Classical in
/-- A1. At most `d` episodes are ever suboptimal. -/
theorem card_suboptimal_le (hθ : θ ∈ C) (hx : OptimisticRun φ C θ x) (N : ℕ) :
    ((range N).filter fun t => ∃ y, θ (φ (x t)) < θ (φ y)).card ≤ finrank ℝ E := by
  refine (card_le_card fun t ht => ?_).trans ((card_new_le φ x N).trans (Submodule.finrank_le _))
  simp only [mem_filter] at ht ⊢
  obtain ⟨hN, y, hy⟩ := ht
  exact ⟨hN, fun h => absurd (optimal_of_mem hθ hx t h y) (not_le.mpr hy)⟩

/-- A2. Total regret against any behavior is at most `d * Δ`, for every number of episodes. -/
theorem regret_le (hθ : θ ∈ C) (hx : OptimisticRun φ C θ x) {Δ : ℝ} (hΔ : ∀ y z, θ (φ y) - θ (φ z) ≤ Δ)
    (N : ℕ) (y : X) : ∑ t ∈ range N, (θ (φ y) - θ (φ (x t))) ≤ finrank ℝ E * Δ := by
  classical
  have h0 : 0 ≤ Δ := by simpa using hΔ y y
  calc ∑ t ∈ range N, (θ (φ y) - θ (φ (x t)))
      ≤ ∑ t ∈ range N, if φ (x t) ∉ played φ x t then Δ else 0 := by
        refine sum_le_sum fun t _ => ?_
        split_ifs with h
        · exact sub_nonpos.mpr (optimal_of_mem hθ hx t h y)
        · exact hΔ _ _
    _ = ((range N).filter fun t => φ (x t) ∉ played φ x t).card * Δ := by
        rw [← sum_filter, sum_const, nsmul_eq_mul]
    _ ≤ finrank ℝ E * Δ := by
        refine mul_le_mul_of_nonneg_right ?_ h0
        exact_mod_cast (card_new_le φ x N).trans (Submodule.finrank_le _)

end Trajectory

/-! ## Part B: the Bayes-adaptive problem -/

section BayesAdaptive

variable {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]

/-- Expected total return over `n` more episodes in the known world `w`, following a randomized
history-dependent policy `π` from history `h` (latest episode first). -/
def ret (r : Ω → X → ℝ) (lik : Ω → X → O → ℝ) (π : List (X × O) → X → ℝ) (w : Ω) : ℕ → List (X × O) → ℝ
  | 0, _ => 0
  | n + 1, h => ∑ x, π h x * (r w x + ∑ o, lik w x o * ret r lik π w n ((x, o) :: h))

/-- What a policy earns in expectation over the prior `p`. -/
def value (r : Ω → X → ℝ) (lik : Ω → X → O → ℝ) (p : Ω → ℝ) (π : List (X × O) → X → ℝ) (N : ℕ) : ℝ :=
  ∑ w, p w * ret r lik π w N []

/-- The Bellman recursion on beliefs. Beliefs are left unnormalized: `b w` is prior times likelihood. -/
noncomputable def Vopt [Nonempty X] (r : Ω → X → ℝ) (lik : Ω → X → O → ℝ) : ℕ → (Ω → ℝ) → ℝ
  | 0, _ => 0
  | n + 1, b => univ.sup' univ_nonempty fun x =>
      ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o

/-- Belief after a history. -/
def belief (lik : Ω → X → O → ℝ) (p : Ω → ℝ) : List (X × O) → Ω → ℝ
  | [], w => p w
  | (x, o) :: h, w => belief lik p h w * lik w x o

/-- A randomized policy: a probability vector at every history. -/
def IsPolicy (π : List (X × O) → X → ℝ) : Prop := (∀ h x, 0 ≤ π h x) ∧ ∀ h, ∑ x, π h x = 1

/-- A likelihood: a probability vector over observations for every world and behavior. -/
def IsLik (lik : Ω → X → O → ℝ) : Prop := (∀ w x o, 0 ≤ lik w x o) ∧ ∀ w x, ∑ o, lik w x o = 1

variable {r : Ω → X → ℝ} {lik : Ω → X → O → ℝ} {π : List (X × O) → X → ℝ} {p : Ω → ℝ}

/-- One Bellman step for a fixed policy, averaged over the belief. -/
theorem step (b : Ω → ℝ) (n : ℕ) (h : List (X × O)) :
    ∑ w, b w * ret r lik π w (n + 1) h =
      ∑ x, π h x * (∑ w, b w * r w x + ∑ o, ∑ w, b w * lik w x o * ret r lik π w n ((x, o) :: h)) := by
  simp only [ret, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm (s := (univ : Finset O)), ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun w _ => ?_
  simp_rw [mul_assoc, ← mul_sum]
  ring

theorem belief_nonneg (hl : IsLik lik) (hp : ∀ w, 0 ≤ p w) : ∀ h w, 0 ≤ belief lik p h w
  | [], w => hp w
  | (x, o) :: h, w => mul_nonneg (belief_nonneg hl hp h w) (hl.1 w x o)

variable [Nonempty X]

/-- No history-dependent policy beats the belief recursion. -/
theorem ret_le_Vopt (hl : IsLik lik) (hπ : IsPolicy π) : ∀ n h (b : Ω → ℝ), (∀ w, 0 ≤ b w) →
    ∑ w, b w * ret r lik π w n h ≤ Vopt r lik n b := by
  intro n
  induction n with
  | zero => intro h b _; simp [ret, Vopt]
  | succ n ih =>
    intro h b hb
    rw [step]
    calc _ ≤ ∑ x, π h x * Vopt r lik (n + 1) b := by
          refine sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hπ.1 h x)
          refine le_trans (add_le_add_right (sum_le_sum fun o _ =>
            ih ((x, o) :: h) (fun w => b w * lik w x o) fun w => mul_nonneg (hb w) (hl.1 w x o)) _) ?_
          exact le_sup' (fun x => ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o) (mem_univ x)
      _ = _ := by rw [← sum_mul, hπ.2 h, one_mul]

/-- The policy that always plays `a h`. -/
def always [DecidableEq X] (a : List (X × O) → X) (h : List (X × O)) (x : X) : ℝ := if x = a h then 1 else 0

omit [Nonempty X] in
theorem always_isPolicy [DecidableEq X] (a : List (X × O) → X) : IsPolicy (always a) :=
  ⟨fun h x => by unfold always; split_ifs <;> norm_num, fun h => by simp [always]⟩

/-- B1. The belief recursion is attained by a policy that looks at the history only through the belief
(and the number of episodes left). Together with `value_le_Vopt`: belief is a sufficient statistic. -/
theorem exists_belief_policy [DecidableEq X] (r : Ω → X → ℝ) (lik : Ω → X → O → ℝ) (p : Ω → ℝ) (N : ℕ) :
    ∃ act : ℕ → (Ω → ℝ) → X,
      value r lik p (always fun h => act (N - h.length) (belief lik p h)) N = Vopt r lik N p := by
  let Q (n : ℕ) (b : Ω → ℝ) (x : X) : ℝ := ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o
  have hQ : ∀ m b, ∃ x, Vopt r lik (m - 1 + 1) b = Q (m - 1) b x := fun m b => by
    obtain ⟨x, -, hx⟩ := exists_mem_eq_sup' univ_nonempty (Q (m - 1) b)
    exact ⟨x, hx⟩
  choose act hact using hQ
  refine ⟨act, ?_⟩
  have main : ∀ n (h : List (X × O)), h.length + n = N →
      ∑ w, belief lik p h w * ret r lik (always fun h => act (N - h.length) (belief lik p h)) w n h =
        Vopt r lik n (belief lik p h) := by
    intro n
    induction n with
    | zero => intro h _; simp [ret, Vopt]
    | succ n ih =>
      intro h hn
      have e : N - h.length = n + 1 := by omega
      rw [step]
      simp only [always, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true, e]
      have hv := hact (n + 1) (belief lik p h)
      simp only [Nat.add_sub_cancel] at hv
      rw [hv]
      simp only [Q]
      congr 1
      refine sum_congr rfl fun o _ => ?_
      exact ih ((act (n + 1) (belief lik p h), o) :: h) (by simp only [List.length_cons]; omega)
  simpa [value, belief] using main N [] (by simp)

/-- B2. `Vopt N p` is the Bayes optimum: an upper bound on every randomized history-dependent policy. -/
theorem value_le_Vopt (hl : IsLik lik) (hp : ∀ w, 0 ≤ p w) (hπ : IsPolicy π) (N : ℕ) :
    value r lik p π N ≤ Vopt r lik N p := ret_le_Vopt hl hπ N [] p hp

/-- B3. Only the normalized posterior matters: rescaling a belief rescales its value. -/
theorem Vopt_smul (c : ℝ) (hc : 0 ≤ c) : ∀ n (b : Ω → ℝ), Vopt r lik n (fun w => c * b w) = c * Vopt r lik n b := by
  intro n
  induction n with
  | zero => intro b; simp [Vopt]
  | succ n ih =>
    intro b
    have e : ∀ x, ∑ w, c * b w * r w x + ∑ o, Vopt r lik n (fun w => c * b w * lik w x o) =
        c * (∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o) := fun x => by
      simp_rw [mul_assoc, ih, ← mul_sum, ← mul_add]
    simp only [Vopt, e]
    apply le_antisymm
    · exact sup'_le _ _ fun x hx => mul_le_mul_of_nonneg_left (le_sup'
        (fun x => ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o) hx) hc
    · obtain ⟨x, hx, hm⟩ := exists_mem_eq_sup' univ_nonempty
        (fun x => ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o)
      rw [hm]
      exact le_sup' (fun x => c * (∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o)) hx

/-- Best return available in world `w`. -/
noncomputable def best (r : Ω → X → ℝ) (w : Ω) : ℝ := univ.sup' univ_nonempty (r w)

/-- B4. The Bayes optimum never exceeds knowing the world from the start. -/
theorem Vopt_le_clairvoyant (hl : IsLik lik) : ∀ n (b : Ω → ℝ), (∀ w, 0 ≤ b w) →
    Vopt r lik n b ≤ n * ∑ w, b w * best r w := by
  intro n
  induction n with
  | zero => intro b _; simp [Vopt]
  | succ n ih =>
    intro b hb
    refine sup'_le _ _ fun x _ => ?_
    have h1 : ∑ w, b w * r w x ≤ ∑ w, b w * best r w :=
      sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (le_sup' (r w) (mem_univ x)) (hb w)
    have h2 : ∑ o, Vopt r lik n (fun w => b w * lik w x o) ≤ n * ∑ w, b w * best r w := by
      calc _ ≤ ∑ o, n * ∑ w, b w * lik w x o * best r w :=
            sum_le_sum fun o _ => ih _ fun w => mul_nonneg (hb w) (hl.1 w x o)
        _ = _ := by
            rw [← mul_sum, sum_comm]
            congr 1
            refine sum_congr rfl fun w _ => ?_
            rw [← sum_mul, ← mul_sum, hl.2 w x, mul_one]
    push_cast
    linarith

/-- Total regret is the clairvoyant total minus the return. -/
theorem regret_eq (hl : IsLik lik) (hπ : IsPolicy π) (w : Ω) : ∀ n h,
    ret (fun w x => best r w - r w x) lik π w n h = n * best r w - ret r lik π w n h := by
  intro n
  induction n with
  | zero => intro h; simp [ret]
  | succ n ih =>
    intro h
    have e : ∀ x, best r w - r w x + ∑ o, lik w x o * (n * best r w - ret r lik π w n ((x, o) :: h)) =
        (n + 1) * best r w - (r w x + ∑ o, lik w x o * ret r lik π w n ((x, o) :: h)) := fun x => by
      simp_rw [mul_sub, sum_sub_distrib]
      rw [← sum_mul, hl.2 w x]
      ring
    simp only [ret, ih, e]
    simp only [mul_sub, sum_sub_distrib]
    rw [← sum_mul, hπ.2 h]
    push_cast
    ring

end BayesAdaptive

/-! ## Part C: near-optimality with noiseless linear returns -/

section NearOptimal

variable {Ω X O E : Type*} [Fintype Ω] [Fintype X] [Nonempty X] [Fintype O] [DecidableEq X] [DecidableEq O]
  [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]

/-- World `w` deterministically shows `obs w x` after behavior `x`. -/
def reveal (obs : Ω → X → O) (w : Ω) (x : X) (o : O) : ℝ := if obs w x = o then 1 else 0

omit [Fintype Ω] [Fintype X] [Nonempty X] [DecidableEq X] in
theorem reveal_isLik (obs : Ω → X → O) : IsLik (reveal obs) :=
  ⟨fun w x o => by unfold reveal; split_ifs <;> norm_num, fun w x => by simp [reveal]⟩

/-- World `w` reproduces history `h`. -/
def Fits (obs : Ω → X → O) (w : Ω) : List (X × O) → Prop
  | [] => True
  | (x, o) :: h => obs w x = o ∧ Fits obs w h

/-- Span of the features of behaviors in a history. -/
def known (φ : X → E) : List (X × O) → Submodule ℝ E
  | [] => ⊥
  | (x, _) :: h => known φ h ⊔ Submodule.span ℝ {φ x}

/-- Returns are linear in the features, and an observation reveals at least the return. -/
structure Linear (r : Ω → X → ℝ) (obs : Ω → X → O) (φ : X → E) (L : Ω → E →ₗ[ℝ] ℝ) : Prop where
  lin : ∀ w x, r w x = L w (φ x)
  sees : ∀ w w' x, obs w x = obs w' x → r w x = r w' x

variable {r : Ω → X → ℝ} {obs : Ω → X → O} {φ : X → E} {L : Ω → E →ₗ[ℝ] ℝ}

omit [Fintype Ω] [Fintype X] [Nonempty X] [Fintype O] [DecidableEq X] [DecidableEq O] [FiniteDimensional ℝ E] in
/-- Worlds that fit the same history agree on every behavior in the known span. -/
theorem agree (H : Linear r obs φ L) {w w' : Ω} : ∀ {h : List (X × O)}, Fits obs w h → Fits obs w' h →
    known φ h ≤ LinearMap.eqLocus (L w) (L w')
  | [], _, _ => bot_le
  | (x, o) :: h, hw, hw' => by
    refine sup_le (agree H hw.2 hw'.2) (Submodule.span_le.mpr ?_)
    rintro _ rfl
    have := H.sees w w' x (hw.1.trans hw'.1.symm)
    rwa [H.lin, H.lin] at this

omit [Fintype X] [Nonempty X] [Fintype O] [DecidableEq X] [DecidableEq O] [FiniteDimensional ℝ E] in
theorem rank_nil (φ : X → E) : finrank ℝ (known φ ([] : List (X × O))) = 0 := finrank_bot ℝ E

omit [Fintype X] [Nonempty X] [Fintype O] [DecidableEq X] [DecidableEq O] in
theorem rank_mono (φ : X → E) (x : X) (o : O) (h : List (X × O)) :
    finrank ℝ (known φ h) ≤ finrank ℝ (known φ ((x, o) :: h)) := Submodule.finrank_mono le_sup_left

omit [Fintype X] [Nonempty X] [Fintype O] [DecidableEq X] [DecidableEq O] in
theorem rank_new (φ : X → E) (x : X) (o : O) (h : List (X × O)) (hx : φ x ∉ known φ h) :
    finrank ℝ (known φ h) + 1 ≤ finrank ℝ (known φ ((x, o) :: h)) := by
  refine Submodule.finrank_lt_finrank_of_lt (lt_of_le_of_ne le_sup_left fun e => hx ?_)
  rw [e]
  exact Submodule.mem_sup_right (Submodule.mem_span_singleton_self _)

/-! ### Optimism -/

/-- `a` plays the best behavior of the most favorable world that fits the history. It ignores the prior. -/
def Optimistic (r : Ω → X → ℝ) (obs : Ω → X → O) (a : List (X × O) → X) : Prop :=
  ∀ h, (∃ w, Fits obs w h) → ∃ w', Fits obs w' h ∧ ∀ w, Fits obs w h → ∀ y, r w y ≤ r w' (a h)

omit [Fintype O] [DecidableEq X] [DecidableEq O] in
/-- Such a policy exists. -/
theorem exists_optimistic (r : Ω → X → ℝ) (obs : Ω → X → O) : ∃ a, Optimistic r obs a := by
  classical
  have : ∀ h : List (X × O), ∃ x, (∃ w, Fits obs w h) →
      ∃ w', Fits obs w' h ∧ ∀ w, Fits obs w h → ∀ y, r w y ≤ r w' x := fun h => by
    by_cases hne : ∃ w, Fits obs w h
    · obtain ⟨w0, h0⟩ := hne
      obtain ⟨⟨w', x⟩, hm, hmax⟩ := exists_max_image
        ((univ : Finset (Ω × X)).filter fun q => Fits obs q.1 h) (fun q => r q.1 q.2)
        ⟨(w0, Classical.arbitrary X), by simpa using h0⟩
      refine ⟨x, fun _ => ⟨w', by simpa using hm, fun w hw y => hmax (w, y) (by simpa using hw)⟩⟩
    · exact ⟨Classical.arbitrary X, fun h' => absurd h' hne⟩
  choose a ha using this
  exact ⟨a, ha⟩

/-- C1. In every world, optimism's total regret over any number of episodes is at most
`(d - known dimensions) * Δ`. -/
theorem optimism_regret (H : Linear r obs φ L) {a : List (X × O) → X} (ha : Optimistic r obs a) {Δ : ℝ}
    (hΔ : ∀ w x y, r w y - r w x ≤ Δ) (w : Ω) : ∀ n h, Fits obs w h →
    ret (fun w x => best r w - r w x) (reveal obs) (always a) w n h ≤
      (finrank ℝ E - finrank ℝ (known φ h)) * Δ := by
  have h0 : 0 ≤ Δ := by simpa using hΔ w (Classical.arbitrary X) (Classical.arbitrary X)
  intro n
  induction n with
  | zero =>
    intro h _
    have : (finrank ℝ (known φ h) : ℝ) ≤ finrank ℝ E := by exact_mod_cast Submodule.finrank_le _
    simpa [ret] using mul_nonneg (sub_nonneg.mpr this) h0
  | succ n ih =>
    intro h hw
    simp only [ret, always, reveal, ite_mul, one_mul, zero_mul, sum_ite_eq, sum_ite_eq', mem_univ, ite_true]
    have hnext := ih ((a h, obs w (a h)) :: h) ⟨rfl, hw⟩
    by_cases hx : φ (a h) ∈ known φ h
    · obtain ⟨w', hw', hmax⟩ := ha h ⟨w, hw⟩
      have he : r w' (a h) = r w (a h) := by rw [H.lin, H.lin]; exact agree H hw' hw hx
      have hz : best r w ≤ r w (a h) := sup'_le _ _ fun y _ => he ▸ hmax w hw y
      have hr : (finrank ℝ (known φ h) : ℝ) ≤ finrank ℝ (known φ ((a h, obs w (a h)) :: h)) := by
        exact_mod_cast rank_mono φ (a h) (obs w (a h)) h
      nlinarith [mul_le_mul_of_nonneg_right hr h0]
    · have hd : best r w - r w (a h) ≤ Δ :=
        sub_le_iff_le_add.mpr (sup'_le _ _ fun y _ => sub_le_iff_le_add.mp (hΔ w (a h) y))
      have hr : (finrank ℝ (known φ h) : ℝ) + 1 ≤ finrank ℝ (known φ ((a h, obs w (a h)) :: h)) := by
        exact_mod_cast rank_new φ (a h) (obs w (a h)) h hx
      nlinarith [mul_le_mul_of_nonneg_right hr h0]

/-- A policy with expected regret at most `B` is within `B` of the Bayes optimum. -/
theorem gap_of_regret {lik : Ω → X → O → ℝ} {p : Ω → ℝ} {π : List (X × O) → X → ℝ} (hl : IsLik lik)
    (hp : ∀ w, 0 ≤ p w) (hπ : IsPolicy π) (N : ℕ) {B : ℝ}
    (hB : ∑ w, p w * ret (fun w x => best r w - r w x) lik π w N [] ≤ B) :
    Vopt r lik N p - value r lik p π N ≤ B := by
  have h1 := Vopt_le_clairvoyant (r := r) hl N p hp
  have h2 : ∑ w, p w * ret (fun w x => best r w - r w x) lik π w N [] =
      N * ∑ w, p w * best r w - value r lik p π N := by
    simp only [regret_eq hl hπ, mul_sub, sum_sub_distrib, value, mul_sum]
    congr 1
    exact sum_congr rfl fun w _ => by ring
  linarith

/-- C2. Optimism is within `d * Δ` of the Bayes optimum, for every prior and every number of episodes. -/
theorem optimism_near_bayes_optimal (H : Linear r obs φ L) {a : List (X × O) → X} (ha : Optimistic r obs a)
    {Δ : ℝ} (hΔ : ∀ w x y, r w y - r w x ≤ Δ) {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) (h1 : ∑ w, p w = 1) (N : ℕ) :
    Vopt r (reveal obs) N p - value r (reveal obs) p (always a) N ≤ finrank ℝ E * Δ := by
  refine gap_of_regret (reveal_isLik obs) hp (always_isPolicy a) N ?_
  calc _ ≤ ∑ w, p w * (finrank ℝ E * Δ) := sum_le_sum fun w _ => mul_le_mul_of_nonneg_left
          (by simpa [rank_nil] using optimism_regret H ha hΔ w N [] trivial) (hp w)
    _ = _ := by rw [← sum_mul, h1, one_mul]

/-! ### Thompson sampling -/

/-- Draw a world from the posterior and play `top` of it. On impossible histories play anything. -/
noncomputable def thompson (obs : Ω → X → O) (p : Ω → ℝ) (top : Ω → X) (h : List (X × O)) (x : X) : ℝ :=
  if ∑ w, belief (reveal obs) p h w = 0 then (if x = Classical.arbitrary X then 1 else 0)
  else ∑ w, belief (reveal obs) p h w / (∑ w, belief (reveal obs) p h w) * if x = top w then 1 else 0

omit [Nonempty X] [Fintype Ω] [Fintype X] [Fintype O] [DecidableEq X] in
theorem fits_of_belief {p : Ω → ℝ} {w : Ω} : ∀ {h : List (X × O)}, belief (reveal obs) p h w ≠ 0 → Fits obs w h
  | [], _ => trivial
  | (x, o) :: h, hb => by
    simp only [belief, reveal, ne_eq, mul_eq_zero, not_or, ite_eq_right_iff, one_ne_zero, imp_false,
      not_not] at hb
    exact ⟨hb.2, fits_of_belief hb.1⟩

omit [Fintype O] in
/-- Averages under Thompson sampling are averages over a posterior draw. -/
theorem thompson_avg {p : Ω → ℝ} {top : Ω → X} {h : List (X × O)}
    (hZ : ∑ w, belief (reveal obs) p h w ≠ 0) (f : X → ℝ) :
    ∑ x, thompson obs p top h x * f x =
      ∑ w, belief (reveal obs) p h w / (∑ w, belief (reveal obs) p h w) * f (top w) := by
  simp only [thompson, ite_eq_right hZ, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun w _ => ?_
  simp

theorem thompson_isPolicy {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) (top : Ω → X) : IsPolicy (thompson obs p top) := by
  have hb := belief_nonneg (reveal_isLik obs) hp
  refine ⟨fun h x => ?_, fun h => ?_⟩
  · unfold thompson
    split_ifs
    · norm_num
    · norm_num
    · exact sum_nonneg fun w _ => mul_nonneg (div_nonneg (hb h w) (sum_nonneg fun w _ => hb h w))
        (by split_ifs <;> norm_num)
  · by_cases hZ : ∑ w, belief (reveal obs) p h w = 0
    · simp [thompson, hZ]
    · have := thompson_avg (top := top) hZ fun _ => 1
      simp only [mul_one] at this
      rw [this, ← sum_div, div_self hZ]

/-- C3. Thompson sampling's expected regret from any reachable belief. `Δ` bounds return differences
across all worlds, not only within one world. -/
theorem thompson_regret (H : Linear r obs φ L) {top : Ω → X} (htop : ∀ w, r w (top w) = best r w) {Δ : ℝ}
    (hΔ : ∀ w w' x y, r w y - r w' x ≤ Δ) (h0 : 0 ≤ Δ) {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) : ∀ n h,
    ∑ w, belief (reveal obs) p h w *
        ret (fun w x => best r w - r w x) (reveal obs) (thompson obs p top) w n h ≤
      (∑ w, belief (reveal obs) p h w) * ((finrank ℝ E - finrank ℝ (known φ h)) * Δ) := by
  classical
  have hb := belief_nonneg (reveal_isLik obs) hp
  intro n
  induction n with
  | zero =>
    intro h
    have : (finrank ℝ (known φ h) : ℝ) ≤ finrank ℝ E := by exact_mod_cast Submodule.finrank_le _
    simpa [ret] using mul_nonneg (sum_nonneg fun w _ => hb h w) (mul_nonneg (sub_nonneg.mpr this) h0)
  | succ n ih =>
    intro h
    by_cases hZ : ∑ w, belief (reveal obs) p h w = 0
    · have hz : ∀ w, belief (reveal obs) p h w = 0 := fun w =>
        (sum_eq_zero_iff_of_nonneg fun w _ => hb h w).mp hZ w (mem_univ w)
      simp [hz]
    set b := belief (reveal obs) p h with hbdef
    set Z := ∑ w, b w with hZdef
    have hZpos : 0 < Z := lt_of_le_of_ne (sum_nonneg fun w _ => hb h w) (Ne.symm hZ)
    set k : ℝ := finrank ℝ E - finrank ℝ (known φ h)
    let new (x : X) : ℝ := if φ x ∈ known φ h then 0 else 1
    -- future regret after playing `x`
    have hfut : ∀ x, ∑ o, ∑ w, b w * reveal obs w x o *
        ret (fun w x => best r w - r w x) (reveal obs) (thompson obs p top) w n ((x, o) :: h) ≤
          Z * ((k - new x) * Δ) := fun x => by
      have hk : ∀ o, (finrank ℝ E - finrank ℝ (known φ ((x, o) :: h)) : ℝ) ≤ k - new x := fun o => by
        simp only [new, k]
        split_ifs with hx
        · have : (finrank ℝ (known φ h) : ℝ) ≤ finrank ℝ (known φ ((x, o) :: h)) := by
            exact_mod_cast rank_mono φ x o h
          linarith
        · have : (finrank ℝ (known φ h) : ℝ) + 1 ≤ finrank ℝ (known φ ((x, o) :: h)) := by
            exact_mod_cast rank_new φ x o h hx
          linarith
      calc _ ≤ ∑ o, (∑ w, b w * reveal obs w x o) * ((k - new x) * Δ) := by
            refine sum_le_sum fun o _ => (ih ((x, o) :: h)).trans ?_
            exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hk o) h0)
              (sum_nonneg fun w _ => hb ((x, o) :: h) w)
        _ = _ := by
            rw [← sum_mul, sum_comm]
            congr 1
            refine sum_congr rfl fun w _ => ?_
            rw [← mul_sum, (reveal_isLik obs).2 w x, mul_one]
    -- present regret, by probability matching
    have hnow : ∑ x, thompson obs p top h x * ∑ w, b w * (best r w - r w x) ≤
        ∑ x, thompson obs p top h x * (Z * (new x * Δ)) := by
      rw [thompson_avg hZ, thompson_avg hZ]
      have hswap : ∑ w', b w' / Z * ∑ w, b w * (best r w - r w (top w')) =
          ∑ w', b w' / Z * ∑ w, b w * (best r w' - r w (top w')) := by
        simp only [mul_sub, sum_sub_distrib]
        congr 1
        rw [← sum_mul, ← sum_div, div_self hZ, one_mul]
        simp only [← sum_mul]
        refine sum_congr rfl fun w _ => ?_
        rw [← hZdef]
        field_simp
      rw [hswap]
      refine sum_le_sum fun w' _ => ?_
      by_cases hw' : b w' = 0
      · simp [show belief (reveal obs) p h w' = 0 from hw', hw']
      refine mul_le_mul_of_nonneg_left ?_ (div_nonneg (hb h w') hZpos.le)
      rw [hZdef, sum_mul]
      refine sum_le_sum fun w _ => ?_
      by_cases hw : b w = 0
      · simp [hw]
      refine mul_le_mul_of_nonneg_left ?_ (hb h w)
      rw [← htop w']
      simp only [new]
      split_ifs with hx
      · have : r w' (top w') = r w (top w') := by
          rw [H.lin, H.lin]; exact agree H (fits_of_belief hw') (fits_of_belief hw) hx
        rw [this]; simp
      · simpa using hΔ w' w (top w') (top w')
    rw [step]
    calc _ = ∑ x, thompson obs p top h x * ∑ w, b w * (best r w - r w x) +
          ∑ x, thompson obs p top h x * ∑ o, ∑ w, b w * reveal obs w x o *
            ret (fun w x => best r w - r w x) (reveal obs) (thompson obs p top) w n ((x, o) :: h) := by
          rw [← sum_add_distrib]; exact sum_congr rfl fun x _ => by ring
      _ ≤ ∑ x, thompson obs p top h x * (Z * (new x * Δ)) +
          ∑ x, thompson obs p top h x * (Z * ((k - new x) * Δ)) :=
          add_le_add hnow (sum_le_sum fun x _ =>
            mul_le_mul_of_nonneg_left (hfut x) ((thompson_isPolicy hp top).1 h x))
      _ = ∑ x, thompson obs p top h x * (Z * (k * Δ)) := by
          rw [← sum_add_distrib]; exact sum_congr rfl fun x _ => by ring
      _ = _ := by rw [← sum_mul, (thompson_isPolicy hp top).2 h, one_mul]

/-- C4. Thompson sampling is within `d * Δ` of the Bayes optimum, for every number of episodes. -/
theorem thompson_near_bayes_optimal (H : Linear r obs φ L) {top : Ω → X} (htop : ∀ w, r w (top w) = best r w)
    {Δ : ℝ} (hΔ : ∀ w w' x y, r w y - r w' x ≤ Δ) (h0 : 0 ≤ Δ) {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w)
    (h1 : ∑ w, p w = 1) (N : ℕ) :
    Vopt r (reveal obs) N p - value r (reveal obs) p (thompson obs p top) N ≤ finrank ℝ E * Δ := by
  refine gap_of_regret (reveal_isLik obs) hp (thompson_isPolicy hp top) N ?_
  simpa [belief, rank_nil, h1] using thompson_regret H htop hΔ h0 hp N []

/-- C5. Any policy within `B` of the Bayes optimum in total is within `B / N` per episode. -/
theorem per_episode {V v B : ℝ} (h : V - v ≤ B) {N : ℕ} (hN : 0 < N) : V / N - v / N ≤ B / N := by
  rw [← sub_div]
  exact div_le_div_of_nonneg_right h (by positivity)

end NearOptimal

/-! ## A concrete instance -/

section Instance

/-- Two worlds, two behaviors, one feature: return is `+1` if behavior matches world, else `-1`. -/
def sign (b : Bool) : ℝ := if b then 1 else -1

noncomputable def world (w : Bool) : ℝ →ₗ[ℝ] ℝ := sign w • LinearMap.id

theorem instance_linear :
    Linear (fun w x : Bool => sign w * sign x) (fun w x : Bool => w == x) sign world where
  lin w x := by simp [world]
  sees w w' x h := by cases w <;> cases w' <;> cases x <;> simp_all [sign]

theorem instance_range (w w' x y : Bool) : sign w * sign y - sign w' * sign x ≤ 2 := by
  cases w <;> cases w' <;> cases x <;> cases y <;> norm_num [sign]

/-- The theorem applies: over any number of episodes optimism loses at most 2 in total. -/
theorem instance_bound (N : ℕ) : ∃ a : List (Bool × Bool) → Bool,
    Vopt (fun w x : Bool => sign w * sign x) (reveal fun w x : Bool => w == x) N (fun _ => 1 / 2) -
      value (fun w x : Bool => sign w * sign x) (reveal fun w x : Bool => w == x) (fun _ => 1 / 2) (always a) N ≤ 2 := by
  obtain ⟨a, ha⟩ := exists_optimistic (fun w x : Bool => sign w * sign x) (fun w x : Bool => w == x)
  refine ⟨a, ?_⟩
  simpa using optimism_near_bayes_optimal instance_linear ha (fun w x y => instance_range w w x y)
    (p := fun _ => 1 / 2) (fun _ => by norm_num) (by norm_num) N

/-- The regret constant is tight: whatever is tried first, one world makes it cost the full `d * Δ = 2`. -/
theorem instance_tight (x : Bool) : ∃ w : Bool, best (fun w x : Bool => sign w * sign x) w - sign w * sign x = 2 := by
  refine ⟨!x, ?_⟩
  have : best (fun w x : Bool => sign w * sign x) (!x) = 1 := by
    apply le_antisymm
    · exact sup'_le _ _ fun y _ => by cases x <;> cases y <;> norm_num [sign]
    · refine le_trans ?_ (le_sup' (fun y => sign (!x) * sign y) (mem_univ (!x)))
      cases x <;> norm_num [sign]
  rw [this]
  cases x <;> norm_num [sign]

end Instance

/-! ## The Thompson claim fails if `Δ` only bounds the range inside each world -/

section Counterexample

/-- Do nothing, a cheap probe, or commit. Only the sign of the payoff is unknown. -/
noncomputable def cφ : Fin 3 → ℝ := ![0, 1 / 10, 1]
noncomputable def cr (w : Bool) (x : Fin 3) : ℝ := sign w * cφ x
def cobs (w : Bool) (x : Fin 3) : Bool := decide (x ≠ 0) && w
noncomputable def cp (w : Bool) : ℝ := if w then 1 / 5 else 4 / 5
def ctop (w : Bool) : Fin 3 := if w then 2 else 0

theorem c_linear : Linear cr cobs cφ world where
  lin w x := by simp [world, cr]
  sees w w' x h := by cases w <;> cases w' <;> fin_cases x <;> simp_all [cr, cobs, cφ]

/-- Inside each world, returns differ by at most 1. -/
theorem c_range (w : Bool) (x y : Fin 3) : cr w y - cr w x ≤ 1 := by
  cases w <;> fin_cases x <;> fin_cases y <;> norm_num [cr, sign, cφ]

theorem c_best (w : Bool) : cr w (ctop w) = best cr w := by
  refine le_antisymm (le_sup' (cr w) (mem_univ _)) (sup'_le _ _ fun y _ => ?_)
  cases w <;> fin_cases y <;> norm_num [cr, sign, cφ, ctop]

theorem ret_nonneg {Ω X O : Type*} [Fintype X] [Fintype O] {r : Ω → X → ℝ} {lik : Ω → X → O → ℝ}
    {π : List (X × O) → X → ℝ} (hr : ∀ w x, 0 ≤ r w x) (hl : IsLik lik) (hπ : IsPolicy π) (w : Ω) :
    ∀ n h, 0 ≤ ret r lik π w n h
  | 0, _ => le_rfl
  | n + 1, h => sum_nonneg fun x _ => mul_nonneg (hπ.1 h x) (add_nonneg (hr w x)
      (sum_nonneg fun o _ => mul_nonneg (hl.1 w x o) (ret_nonneg hr hl hπ w n _)))

/-- Repeating one behavior is a lower bound on the Bayes optimum. -/
theorem Vopt_ge_repeat {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O] [Nonempty X] {r : Ω → X → ℝ}
    {lik : Ω → X → O → ℝ} (hl : IsLik lik) (x : X) : ∀ n (b : Ω → ℝ), n * ∑ w, b w * r w x ≤ Vopt r lik n b := by
  intro n
  induction n with
  | zero => intro b; simp [Vopt]
  | succ n ih =>
    intro b
    refine le_trans ?_ (le_sup' (fun x => ∑ w, b w * r w x + ∑ o, Vopt r lik n fun w => b w * lik w x o) (mem_univ x))
    have h2 : n * ∑ w, b w * r w x ≤ ∑ o, Vopt r lik n (fun w => b w * lik w x o) := by
      calc _ = ∑ o, n * ∑ w, b w * lik w x o * r w x := by
            rw [← mul_sum, sum_comm]
            congr 1
            refine sum_congr rfl fun w _ => ?_
            rw [← sum_mul, ← mul_sum, hl.2 w x, mul_one]
        _ ≤ _ := sum_le_sum fun o _ => ih _
    push_cast
    linarith

theorem cp_nonneg (w : Bool) : 0 ≤ cp w := by cases w <;> norm_num [cp]

/-- Until it commits, Thompson keeps its prior: it does nothing with probability 4/5, commits with 1/5. -/
theorem c_thompson {h : List (Fin 3 × Bool)} (hb : belief (reveal cobs) cp h = cp) :
    thompson cobs cp ctop h 0 = 4 / 5 ∧ thompson cobs cp ctop h 1 = 0 ∧ thompson cobs cp ctop h 2 = 1 / 5 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [thompson, hb, cp, ctop]

/-- Regret of one episode. -/
noncomputable def cgap (w : Bool) (x : Fin 3) : ℝ := best cr w - cr w x

theorem c_regret (n : ℕ) : ∀ h : List (Fin 3 × Bool), belief (reveal cobs) cp h = cp →
    4 * (1 - (4 / 5 : ℝ) ^ n) ≤ ret cgap (reveal cobs) (thompson cobs cp ctop) true n h ∧
    1 - (4 / 5 : ℝ) ^ n ≤ ret cgap (reveal cobs) (thompson cobs cp ctop) false n h := by
  have hnn := fun w => ret_nonneg (r := cgap)
    (fun w x => sub_nonneg.mpr (le_sup' (cr w) (mem_univ x))) (reveal_isLik cobs)
    (thompson_isPolicy (obs := cobs) cp_nonneg ctop) w
  have g1 : cgap true 0 = 1 := by norm_num [cgap, ← c_best, cr, ctop, cφ, sign]
  have g2 : cgap false 2 = 1 := by norm_num [cgap, ← c_best, cr, ctop, cφ, sign]
  have g3 : cgap true 2 = 0 := by norm_num [cgap, ← c_best, cr, ctop, cφ, sign]
  have g4 : cgap false 0 = 0 := by norm_num [cgap, ← c_best, cr, ctop, cφ, sign]
  induction n with
  | zero => intro h _; simp [ret]
  | succ n ih =>
    intro h hb
    obtain ⟨t0, t1, t2⟩ := c_thompson hb
    have hb' : belief (reveal cobs) cp ((0, false) :: h) = cp := by
      funext w; simp [belief, hb, reveal, cobs]
    obtain ⟨i1, i2⟩ := ih _ hb'
    have n1 := hnn true n ((2, true) :: h)
    have n2 := hnn false n ((2, false) :: h)
    constructor
    · simp only [ret, Fin.sum_univ_three, t0, t1, t2, g1, g3, Fintype.sum_bool, pow_succ]
      simp [reveal, cobs]
      linarith
    · simp only [ret, Fin.sum_univ_three, t0, t1, t2, g2, g4, Fintype.sum_bool, pow_succ]
      simp [reveal, cobs]
      linarith

/-- With `d = 1` and every world's own return range at most 1, Thompson sampling still falls more than
`d * Δ = 1` short of the Bayes optimum, for every horizon of at least 10. -/
theorem thompson_within_world_range_fails (N : ℕ) (hN : 10 ≤ N) :
    finrank ℝ ℝ * 1 < Vopt cr (reveal cobs) N cp - value cr (reveal cobs) cp (thompson cobs cp ctop) N := by
  have hl := reveal_isLik cobs
  obtain ⟨g1, g2⟩ := c_regret N [] rfl
  have e : ∀ w, ret cgap (reveal cobs) (thompson cobs cp ctop) w N [] = _ :=
    fun w => regret_eq hl (thompson_isPolicy cp_nonneg ctop) w N []
  rw [e] at g1 g2
  have hT : value cr (reveal cobs) cp (thompson cobs cp ctop) N ≤ N * (1 / 5) - 8 / 5 * (1 - (4 / 5 : ℝ) ^ N) := by
    simp only [value, Fintype.sum_bool, ← c_best] at g1 g2 ⊢
    norm_num [cp, cr, ctop, cφ, sign] at g1 g2 ⊢
    linarith
  obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
  have hV : m * (1 / 5) - 6 / 100 ≤ Vopt cr (reveal cobs) (m + 1) cp := by
    refine le_trans ?_ (le_sup' (fun x => ∑ w, cp w * cr w x +
      ∑ o, Vopt cr (reveal cobs) m fun w => cp w * reveal cobs w x o) (mem_univ 1))
    have v1 := Vopt_ge_repeat (r := cr) hl 2 m fun w => cp w * reveal cobs w 1 true
    have v2 := Vopt_ge_repeat (r := cr) hl 0 m fun w => cp w * reveal cobs w 1 false
    simp only [Fintype.sum_bool] at v1 v2 ⊢
    norm_num [cp, cr, cφ, sign, reveal, cobs] at v1 v2 ⊢
    linarith
  have hpow : (4 / 5 : ℝ) ^ (m + 1) ≤ (4 / 5) ^ 10 := pow_le_pow_of_le_one (by norm_num) (by norm_num) hN
  norm_num at hpow
  push_cast at hT
  rw [finrank_self]
  push_cast
  linarith

end Counterexample

end Bamdp

#print axioms Bamdp.card_suboptimal_le
#print axioms Bamdp.regret_le
#print axioms Bamdp.exists_belief_policy
#print axioms Bamdp.value_le_Vopt
#print axioms Bamdp.Vopt_smul
#print axioms Bamdp.Vopt_le_clairvoyant
#print axioms Bamdp.optimism_regret
#print axioms Bamdp.optimism_near_bayes_optimal
#print axioms Bamdp.thompson_near_bayes_optimal
#print axioms Bamdp.per_episode
#print axioms Bamdp.instance_bound
#print axioms Bamdp.instance_tight
#print axioms Bamdp.thompson_within_world_range_fails
