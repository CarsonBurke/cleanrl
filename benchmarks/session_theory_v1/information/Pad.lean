import Info

/-!
# One-episode information is the wrong currency, whatever it is information about

The best arm `b` is hidden by a one-time pad `k`. Probe `fst` shows `k`; probe `snd` shows `b + k`. Each alone says nothing
about `b`; together they give it. Both pay 0. `arm g` pays 1 if `g = b`, else 0, and also shows a fresh irrelevant number.

So before the first probe every untried arm beats every probe on expected return, AND on information about the target
(the probe has none, for every measure of uncertainty), AND on information about the world (the noise is worth as much
as the pad). A rule that scores one episode ahead by return and any of these never probes and loses `(K-1)/2`; probing
twice loses 2. `K` is the number of arms and all returns lie in `[0, 1]`.
-/

open Finset Info

namespace Pad

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {N : ℕ}

inductive Act (G : Type*) where
  | fst | snd | arm (g : G)
  deriving DecidableEq

/-- Best arm, pad, and one irrelevant number per episode. -/
abbrev World (G : Type*) (N : ℕ) := G × G × (Fin N → G)
abbrev Obs (G : Type*) := G × Bool

def noise (z : Fin N → G) (t : ℕ) : G := if h : t < N then z ⟨t, h⟩ else 0

def env : Env (World G N) (Act G) (Obs G) where
  obs ω h
    | .fst => (ω.2.1, false)
    | .snd => (ω.1 + ω.2.1, false)
    | .arm g => (noise ω.2.2 h.length, decide (g = ω.1))
  ret ω _
    | .arm g => if g = ω.1 then 1 else 0
    | _ => 0

/-- Uniform prior. -/
noncomputable def prior (_ : World G N) : ℝ := 1 / Fintype.card (World G N)

local notation "H" => hist (env (G := G) (N := N))
local notation "Cell" => cell (env (G := G) (N := N))

/-- Another behaviour has strictly higher expected return and at least as much one-episode information. -/
def Dominated {X : Type*} [Fintype X] [DecidableEq X] (χ : World G N → X) (U : (X → ℝ) → ℝ) (E : Finset (World G N))
    (h : Hist (Act G) (Obs G)) (a : Act G) : Prop :=
  ∃ a', ∑ ω ∈ E, prior ω * env.ret ω h a < ∑ ω ∈ E, prior ω * env.ret ω h a' ∧
    gain env prior χ U E h a ≤ gain env prior χ U E h a'

/-- At every history it meets, the rule avoids dominated behaviours, for return against information about the target
(any convex homogeneous measure, which may change with the history) or against Shannon information about the world.
Every maximiser of return + price * information does so, at every price `≥ 0` (`infoRule_oneStep`). -/
def OneStep (π : Hist (Act G) (Obs G) → Act G) : Prop :=
  ∀ ω, ∀ t < N, (∃ U, Sublinear U ∧ ¬ Dominated Prod.fst U (Cell π t (H π ω t)) (H π ω t) (π (H π ω t))) ∨
    ¬ Dominated id negEnt (Cell π t (H π ω t)) (H π ω t) (π (H π ω t))

omit [AddCommGroup G] [Fintype G] [DecidableEq G] in
theorem not_better_of_score {r r' g g' lam : ℝ} (hlam : 0 ≤ lam) (h : r' + lam * g' ≤ r + lam * g) :
    ¬ (r < r' ∧ g ≤ g') := fun ⟨h1, h2⟩ => by nlinarith [mul_le_mul_of_nonneg_left h2 hlam]

/-- The rule of `Info.info_rule_near_bayes_optimal`, aimed at the best arm or at the whole world, at any price. -/
theorem infoRule_oneStep (π : Hist (Act G) (Obs G) → Act G) {lam : ℝ} (hlam : 0 ≤ lam)
    (h : IsInfoRule (env (G := G) (N := N)) prior Prod.fst negEnt lam π ∨
      IsInfoRule (env (G := G) (N := N)) prior id negEnt lam π) : OneStep (N := N) π := fun ω t _ =>
  h.imp (fun h => ⟨negEnt, negEnt_sublinear, fun ⟨a, ha⟩ => not_better_of_score hlam (h ω t a) ha⟩)
    fun h ⟨a, ha⟩ => not_better_of_score hlam (h ω t a) ha

/-! ### Symmetries of what is still possible -/

/-- If shifting `v` maps `F` to itself, `v` is uniform on `F`. -/
theorem card_fiber {Ω : Type*} [DecidableEq Ω] (F : Finset Ω) (T : G → Ω → Ω) (v : Ω → G)
    (hT : ∀ c, ∀ ω ∈ F, T c ω ∈ F) (hinj : ∀ c, Function.Injective (T c)) (hv : ∀ c ω, v (T c ω) = v ω + c) (o : G) :
    (F.filter fun ω => v ω = o).card * Fintype.card G = F.card := by
  have hle : ∀ a b : G, (F.filter fun ω => v ω = a).card ≤ (F.filter fun ω => v ω = b).card := fun a b =>
    card_le_card_of_injOn (T (b - a)) (fun ω hω => by
      have h := mem_filter.mp hω
      exact mem_filter.mpr ⟨hT _ _ h.1, by rw [hv, h.2]; abel⟩) (hinj _).injOn
  rw [card_eq_sum_card_fiberwise (s := F) (f := v) (t := univ) fun ω _ => mem_univ _,
    sum_congr rfl fun a _ => le_antisymm (hle a o) (hle o a)]
  simp [mul_comm]

def shiftPad (c : G) (ω : World G N) : World G N := (ω.1, ω.2.1 + c, ω.2.2)
def shiftNoise (i : Fin N) (c : G) (ω : World G N) : World G N :=
  (ω.1, ω.2.1, Function.update ω.2.2 i (ω.2.2 i + c))

omit [Fintype G] [DecidableEq G] in
theorem shiftPad_inj (c : G) : Function.Injective (shiftPad (N := N) c) := by
  rintro ⟨b, k, z⟩ ⟨b', k', z'⟩ h
  simpa [shiftPad] using h

omit [Fintype G] [DecidableEq G] in
theorem shiftNoise_inj (i : Fin N) (c : G) : Function.Injective (shiftNoise i c) := by
  rintro ⟨b, k, z⟩ ⟨b', k', z'⟩ h
  simp only [shiftNoise, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, h⟩ := h
  simp only [Prod.mk.injEq, true_and]
  funext j
  have hj := congrFun h j
  by_cases hij : j = i
  · subst hij; simpa using hj
  · simpa [Function.update_of_ne hij] using hj

def IsArm : Act G → Prop
  | .arm _ => True
  | _ => False

omit [Fintype G] in
theorem hist_shiftPad (π : Hist (Act G) (Obs G) → Act G) (c : G) (ω : World G N) :
    ∀ t, (∀ s < t, IsArm (π (H π ω s))) → H π (shiftPad c ω) t = H π ω t
  | 0, _ => rfl
  | t + 1, h => by
    have ih := hist_shiftPad π c ω t fun s hs => h s (by omega)
    have ha := h t (by omega)
    simp only [hist, ih]
    cases hπ : π (H π ω t) with
    | arm g => simp [env, shiftPad]
    | _ => simp [hπ, IsArm] at ha

omit [Fintype G] in
theorem hist_shiftNoise (π : Hist (Act G) (Obs G) → Act G) (i : Fin N) (c : G) (ω : World G N) :
    ∀ t ≤ i.val, H π (shiftNoise i c ω) t = H π ω t
  | 0, _ => rfl
  | t + 1, h => by
    have ih := hist_shiftNoise π i c ω t (by omega)
    have hn : noise (Function.update ω.2.2 i (ω.2.2 i + c)) t = noise ω.2.2 t := by
      unfold noise
      split_ifs with ht
      · rw [Function.update_of_ne]; intro e; rw [← e] at h; simp at h
      · rfl
    simp only [hist, ih]
    cases π (H π ω t) <;> simp [env, shiftNoise, hist_length, hn]

/-! ### The probe is dominated -/

/-- What a probe shows. -/
def reading (a : Act G) (ω : World G N) : G := match a with
  | .snd => ω.1 + ω.2.1
  | _ => ω.2.1

omit [Fintype G] in
theorem obs_probe {a : Act G} (ha : ¬ IsArm a) (ω : World G N) (h : Hist (Act G) (Obs G)) :
    env.obs ω h a = (reading a ω, false) := by
  cases a <;> simp_all [IsArm, env, reading]

omit [Fintype G] [DecidableEq G] in
theorem reading_shift (a : Act G) (c : G) (ω : World G N) : reading a (shiftPad c ω) = reading a ω + c := by
  cases a <;> simp [reading, shiftPad, add_assoc]

omit [Fintype G] in
theorem probe_cell_eq {a : Act G} (ha : ¬ IsArm a) (E : Finset (World G N)) (h : Hist (Act G) (Obs G)) (o : G) :
    (E.filter fun ω => env.obs ω h a = (o, false)) = E.filter fun ω => reading a ω = o :=
  filter_congr fun ω _ => by rw [obs_probe ha]; simp

omit [DecidableEq G] in
theorem prior_nonneg (ω : World G N) : 0 ≤ prior ω := by unfold prior; positivity

/-- A probe gives no information about the best arm, whatever measures the uncertainty. -/
theorem probe_target_gain {a : Act G} (ha : ¬ IsArm a) {U : (G → ℝ) → ℝ} (hU : Sublinear U) (E : Finset (World G N))
    (hE : E.Nonempty) (hs : ∀ c, ∀ ω ∈ E, shiftPad c ω ∈ E) (h : Hist (Act G) (Obs G)) :
    gain env prior Prod.fst U E h a = 0 := by
  have hK : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hlaw : ∀ o, law prior Prod.fst (E.filter fun ω => reading a ω = o) =
      fun x => 1 / (Fintype.card G : ℝ) * law prior Prod.fst E x := by
    intro o; funext x
    have hc := card_fiber (E.filter fun ω : World G N => ω.1 = x) shiftPad (reading a)
      (fun c ω hω => mem_filter.mpr ⟨hs c ω (mem_filter.mp hω).1, (mem_filter.mp hω).2⟩) shiftPad_inj (reading_shift a) o
    have hc' : ((((E.filter fun ω => ω.1 = x).filter fun ω => reading a ω = o).card : ℕ) : ℝ) * Fintype.card G =
      (E.filter fun ω => ω.1 = x).card := by exact_mod_cast hc
    simp only [law, prior, sum_const, nsmul_eq_mul]
    rw [filter_comm, ← hc']
    field_simp
  have himg : E.image (fun ω => env.obs ω h a) = univ.image fun o : G => (o, false) := by
    ext ⟨o, r⟩
    simp only [mem_image, mem_univ, true_and, obs_probe ha, Prod.mk.injEq]
    constructor
    · rintro ⟨ω, _, h1, h2⟩; exact ⟨o, rfl, h2⟩
    · rintro ⟨o', rfl, h2⟩
      obtain ⟨ω, hω⟩ := hE
      exact ⟨shiftPad (o' - reading a ω) ω, hs _ _ hω, by rw [reading_shift]; abel, h2⟩
  unfold gain
  rw [himg, sum_image fun _ _ _ _ h => (Prod.mk.inj h).1]
  simp only [probe_cell_eq ha, hlaw]
  rw [hU.smul _ _ (by positivity) (law_nonneg prior_nonneg _ _), sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- Information about the world, in counts. -/
theorem negEnt_world (E : Finset (World G N)) :
    negEnt (law prior id E) = -(1 / Fintype.card (World G N) * (E.card * Real.log E.card)) := by
  have hc : (0 : ℝ) < Fintype.card (World G N) := by exact_mod_cast Fintype.card_pos
  have hl : ∀ x, law prior id E x = if x ∈ E then 1 / (Fintype.card (World G N) : ℝ) else 0 := by
    intro x
    unfold law prior
    rw [← sum_filter_add_sum_filter_not (E.filter fun ω => id ω = x) (fun ω => ω = x)]
    simp only [id, filter_filter, and_self, and_not_self, filter_false, sum_empty, add_zero]
    by_cases hx : x ∈ E <;> simp [hx, filter_eq']
  unfold negEnt
  rw [sum_law]
  simp only [hl, ite_mul, zero_mul, sum_ite_mem, univ_inter]
  simp only [prior, sum_const, nsmul_eq_mul]
  rcases E.eq_empty_or_nonempty with rfl | hE
  · simp
  · have hE' : (0 : ℝ) < E.card := by exact_mod_cast hE.card_pos
    rw [sum_congr rfl fun x hx => by rw [ite_eq_left hx]]
    rw [show 1 / (Fintype.card (World G N) : ℝ) / (E.card * (1 / Fintype.card (World G N))) = (E.card : ℝ)⁻¹ by
      field_simp, Real.log_inv]
    rw [sum_const, nsmul_eq_mul]; ring

theorem world_gain (E : Finset (World G N)) (h : Hist (Act G) (Obs G)) (a : Act G) :
    gain env prior id negEnt E h a = 1 / Fintype.card (World G N) * ∑ o ∈ E.image fun ω => env.obs ω h a,
      ((E.filter fun ω => env.obs ω h a = o).card : ℝ) *
        (Real.log E.card - Real.log (E.filter fun ω => env.obs ω h a = o).card) := by
  have hs : (E.card : ℝ) = ∑ o ∈ E.image fun ω => env.obs ω h a, ((E.filter fun ω => env.obs ω h a = o).card : ℝ) := by
    exact_mod_cast card_eq_sum_card_image (fun ω => env.obs ω h a) E
  unfold gain
  simp only [negEnt_world, mul_sub, sum_sub_distrib, sum_neg_distrib, ← mul_sum, ← sum_mul]
  rw [← hs]; ring

omit [DecidableEq G] in
theorem fiber_log {E F : Finset (World G N)} (hF : F.Nonempty) (hc : F.card * Fintype.card G ≤ E.card) :
    Real.log (Fintype.card G) ≤ Real.log E.card - Real.log F.card := by
  have hK : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hF' : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have h1 : (F.card : ℝ) * Fintype.card G ≤ E.card := by exact_mod_cast hc
  have := Real.log_le_log (by positivity) h1
  rw [Real.log_mul hF'.ne' hK.ne'] at this
  linarith

/-- A probe tells no more about the world than one more noisy arm pull. -/
theorem probe_world_gain_le {a : Act G} (ha : ¬ IsArm a) (E : Finset (World G N)) (g : G) (i : Fin N)
    (hs : ∀ c, ∀ ω ∈ E, shiftPad c ω ∈ E) (hz : ∀ c, ∀ ω ∈ E, shiftNoise i c ω ∈ E) (h : Hist (Act G) (Obs G))
    (hi : h.length = i) : gain env prior id negEnt E h a ≤ gain env prior id negEnt E h (.arm g) := by
  have hsum : ∀ a, ∑ o ∈ E.image fun ω => env.obs ω h a, ((E.filter fun ω => env.obs ω h a = o).card : ℝ) = E.card :=
    fun a => by exact_mod_cast (card_eq_sum_card_image (fun ω => env.obs ω h a) E).symm
  have hne : ∀ a, ∀ o ∈ E.image fun ω => env.obs ω h a, (E.filter fun ω => env.obs ω h a = o).Nonempty := by
    intro a o ho
    obtain ⟨ω, hω, e⟩ := mem_image.mp ho
    exact ⟨ω, mem_filter.mpr ⟨hω, e⟩⟩
  have hsum' : ∀ a, (E.card : ℝ) * Real.log (Fintype.card G) = ∑ o ∈ E.image fun ω => env.obs ω h a,
      ((E.filter fun ω => env.obs ω h a = o).card : ℝ) * Real.log (Fintype.card G) := fun a => by rw [← sum_mul, hsum]
  rw [world_gain, world_gain]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  trans (E.card : ℝ) * Real.log (Fintype.card G)
  · rw [hsum' a]
    refine sum_le_sum fun o ho => mul_le_mul_of_nonneg_left ?_ (by positivity)
    have hF := hne a o ho
    obtain ⟨ω, hω, e⟩ := mem_image.mp ho
    have e' : o = (reading a ω, false) := by rw [← e, obs_probe ha]
    subst e'
    rw [probe_cell_eq ha] at hF ⊢
    have hc := card_fiber E shiftPad (reading a) hs shiftPad_inj (reading_shift a) (reading a ω)
    have hF' : ((E.filter fun ω' => reading a ω' = reading a ω).card : ℝ) ≠ 0 := by exact_mod_cast hF.card_pos.ne'
    have hK : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    rw [← hc]; push_cast
    rw [Real.log_mul hF' hK]; linarith
  · rw [hsum' (.arm g)]
    refine sum_le_sum fun o ho => mul_le_mul_of_nonneg_left (fiber_log (hne _ o ho) ?_) (by positivity)
    rw [← card_fiber E (shiftNoise i) (fun ω => ω.2.2 i) hz (shiftNoise_inj i) (by simp [shiftNoise]) o.1]
    refine Nat.mul_le_mul_right _ (card_le_card fun ω hω => ?_)
    obtain ⟨h1, h2⟩ := mem_filter.mp hω
    refine mem_filter.mpr ⟨h1, ?_⟩
    rw [← h2]; simp [env, noise, hi]

theorem never_probes (π : Hist (Act G) (Obs G) → Act G) (hπ : OneStep (N := N) π) :
    ∀ t < N, ∀ ω : World G N, IsArm (π (H π ω t)) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht ω
    by_contra ha
    set E := Cell π t (H π ω t) with hE
    have hω : ω ∈ E := mem_filter.mpr ⟨mem_univ _, rfl⟩
    have hs : ∀ c, ∀ ω' ∈ E, shiftPad c ω' ∈ E := fun c ω' h => mem_filter.mpr ⟨mem_univ _, by
      rw [hist_shiftPad π c ω' t fun s hs => ih s hs (hs.trans ht) ω']; exact (mem_filter.mp h).2⟩
    have hz : ∀ c, ∀ ω' ∈ E, shiftNoise ⟨t, ht⟩ c ω' ∈ E := fun c ω' h => mem_filter.mpr ⟨mem_univ _, by
      rw [hist_shiftNoise π ⟨t, ht⟩ c ω' t le_rfl]; exact (mem_filter.mp h).2⟩
    have hret : ∑ ω' ∈ E, prior ω' * env.ret ω' (H π ω t) (π (H π ω t)) <
        ∑ ω' ∈ E, prior ω' * env.ret ω' (H π ω t) (.arm ω.1) := by
      have h0 : ∀ ω' : World G N, env.ret ω' (H π ω t) (π (H π ω t)) = 0 := by
        intro ω'; cases hp : π (H π ω t) <;> simp_all [IsArm, env]
      simp only [h0, mul_zero, sum_const_zero]
      refine sum_pos' (fun ω' _ => mul_nonneg (prior_nonneg _) ?_) ⟨ω, hω, ?_⟩
      · simp only [env]; split_ifs <;> norm_num
      · simp only [env, prior, ite_true, mul_one]; positivity
    rcases hπ ω t ht with ⟨U, hU, hd⟩ | hd
    · refine hd ⟨.arm ω.1, hret, ?_⟩
      rw [probe_target_gain ha hU E ⟨ω, hω⟩ hs]
      exact gain_nonneg env prior_nonneg _ hU _ _ _
    · exact hd ⟨.arm ω.1, hret, probe_world_gain_le ha E ω.1 ⟨t, ht⟩ hs hz _ (hist_length _ _ _ _)⟩

/-! ### What that costs -/

/-- What `π` sees while every arm it tries is wrong. -/
def blind (π : Hist (Act G) (Obs G) → Act G) (z : Fin N → G) : ℕ → Hist (Act G) (Obs G)
  | 0 => []
  | t + 1 => (π (blind π z t), (noise z t, false)) :: blind π z t

omit [Fintype G] in
theorem hist_eq_blind (π : Hist (Act G) (Obs G) → Act G) (hπ : ∀ t < N, ∀ ω : World G N, IsArm (π (H π ω t)))
    (ω : World G N) : ∀ t ≤ N, (∀ s < t, π (blind π ω.2.2 s) ≠ .arm ω.1) → H π ω t = blind π ω.2.2 t
  | 0, _, _ => rfl
  | t + 1, ht, h => by
    have ih := hist_eq_blind π hπ ω t (by omega) fun s hs => h s (by omega)
    have h1 := h t (by omega)
    have h2 := hπ t (by omega) ω
    have h3 := hist_length (env (G := G) (N := N)) π ω t
    simp only [hist, blind]
    rw [ih] at h2 h3 ⊢
    cases hp : π (blind π ω.2.2 t) with
    | arm g => simp_all [env]
    | _ => simp [hp, IsArm] at h2

theorem arms_only_lose (π : Hist (Act G) (Obs G) → Act G) (hπ : ∀ t < N, ∀ ω : World G N, IsArm (π (H π ω t)))
    (hN : Fintype.card G ≤ N) (k : G) (z : Fin N → G) :
    (Fintype.card G : ℝ) * (Fintype.card G - 1) / 2 ≤ ∑ b, ∑ t ∈ range N, (1 - pay env π ((b, k, z) : World G N) t) := by
  set K := Fintype.card G with hK
  have nn : ∀ (ω : World G N) t, 0 ≤ 1 - pay env π ω t := by
    intro ω t; unfold pay; cases π (H π ω t) <;> simp only [env] <;> (try split_ifs) <;> norm_num
  have count : ∀ t < N, (K : ℝ) - (t + 1) ≤ ∑ b, (1 - pay env π ((b, k, z) : World G N) t) := by
    intro t ht
    let seen : Finset (Act G) := (range (t + 1)).image fun s => π (blind π z s)
    let F : Finset G := univ.filter fun b => Act.arm b ∉ seen
    have hF : K ≤ F.card + (t + 1) := by
      have h1 : (univ.filter fun b : G => ¬ Act.arm b ∉ seen).card ≤ seen.card :=
        card_le_card_of_injOn Act.arm (fun w hw => by simpa using hw) (fun _ _ _ _ h => by injection h)
      have h2 : seen.card ≤ t + 1 := card_image_le.trans (card_range _).le
      have h3 := card_filter_add_card_filter_not (s := (univ : Finset G)) fun b => Act.arm b ∉ seen
      rw [card_univ] at h3
      show K ≤ (univ.filter fun b => Act.arm b ∉ seen).card + (t + 1)
      omega
    have hone : ∀ b ∈ F, 1 - pay env π ((b, k, z) : World G N) t = 1 := by
      intro b hb
      have hn : ∀ s < t + 1, π (blind π z s) ≠ .arm b := fun s hs e =>
        (mem_filter.mp hb).2 (mem_image.mpr ⟨s, mem_range.mpr hs, e⟩)
      have := hist_eq_blind π hπ (b, k, z) t ht.le fun s hs => hn s (by omega)
      have h1 := hn t (by omega)
      rw [pay, this]
      cases hp : π (blind π z t) <;> simp_all [env]
    calc (K : ℝ) - (t + 1) ≤ F.card := by have : (K : ℝ) ≤ F.card + (t + 1) := by exact_mod_cast hF
                                          linarith
      _ = ∑ b ∈ F, (1 - pay env π ((b, k, z) : World G N) t) := by rw [sum_congr rfl hone]; simp
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun b _ _ => nn _ _
  have tri : ∀ n : ℕ, ∑ t ∈ range n, ((K : ℝ) - (t + 1)) = n * K - n * (n + 1) / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
  rw [sum_comm]
  calc (K : ℝ) * (K - 1) / 2 = ∑ t ∈ range K, ((K : ℝ) - (t + 1)) := by rw [tri]; ring
    _ ≤ ∑ t ∈ range K, ∑ b, (1 - pay env π ((b, k, z) : World G N) t) :=
        sum_le_sum fun t ht => count t ((mem_range.mp ht).trans_le hN)
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr hN) fun t _ _ => sum_nonneg fun b _ => nn _ _

/-- Probe both, then play the arm they give. -/
def probeTwice : Hist (Act G) (Obs G) → Act G
  | [] => .fst
  | [_] => .snd
  | (.arm g, _) :: _ => .arm g
  | (_, (s, _)) :: (_, (k, _)) :: _ => .arm (s - k)

omit [Fintype G] in
theorem probeTwice_plays (ω : World G N) : ∀ t, probeTwice (H probeTwice ω (t + 2)) = .arm ω.1
  | 0 => by simp [hist, probeTwice, env]
  | t + 1 => by rw [hist, probeTwice_plays ω t]; simp [hist, probeTwice]

omit [Fintype G] in
theorem probeTwice_pay (ω : World G N) (N' : ℕ) : (N' : ℝ) - 2 ≤ ∑ t ∈ range N', pay env probeTwice ω t := by
  have h1 : ∀ t, pay env probeTwice ω (t + 2) = 1 := fun t => by rw [pay, probeTwice_plays]; simp [env]
  match N' with
  | 0 => simp
  | 1 => simp [pay, hist, probeTwice, env]
  | n + 2 =>
    rw [sum_range_succ', sum_range_succ', sum_congr rfl fun t _ => h1 t]
    simp [pay, hist, probeTwice, env]

/-- MAIN. Every one-episode return-and-information rule is worse than an available policy, hence than the Bayes-adaptive
optimum, by at least `(K-1)/2 - 2` in expected total return. `K = |G|` is free and returns stay in `[0, 1]`. -/
theorem one_step_information_fails (π : Hist (Act G) (Obs G) → Act G) (hπ : OneStep (N := N) π)
    (hN : Fintype.card G ≤ N) :
    ((Fintype.card G : ℝ) - 1) / 2 - 2 ≤
      value (env (G := G) (N := N)) prior probeTwice N - value (env (G := G) (N := N)) prior π N := by
  have hK : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hM : (0 : ℝ) < Fintype.card (G × (Fin N → G)) := by exact_mod_cast Fintype.card_pos
  have hc : (Fintype.card (World G N) : ℝ) = Fintype.card G * Fintype.card (G × (Fin N → G)) := by
    rw [Fintype.card_prod]; push_cast; ring
  have hlose := arms_only_lose π (never_probes π hπ) hN
  have h1 : (Fintype.card (G × (Fin N → G)) : ℝ) * (Fintype.card G * (Fintype.card G - 1) / 2) ≤
      ∑ ω : World G N, ∑ t ∈ range N, (1 - pay env π ω t) := by
    rw [Fintype.sum_prod_type_right]
    calc _ = ∑ _y : G × (Fin N → G), (Fintype.card G : ℝ) * (Fintype.card G - 1) / 2 := by
          rw [sum_const, card_univ, nsmul_eq_mul]
      _ ≤ _ := sum_le_sum fun y _ => hlose y.1 y.2
  have h2 : (Fintype.card (World G N) : ℝ) * (N - 2) ≤ ∑ ω : World G N, ∑ t ∈ range N, pay env probeTwice ω t := by
    calc _ = ∑ _ω : World G N, ((N : ℝ) - 2) := by rw [sum_const, card_univ, nsmul_eq_mul]
      _ ≤ _ := sum_le_sum fun ω _ => probeTwice_pay ω N
  simp only [sum_sub_distrib, sum_const, card_range, card_univ, nsmul_eq_mul, mul_one] at h1
  unfold value prior
  rw [← mul_sum, ← mul_sum, ← mul_sub, one_div_mul_eq_div, le_div_iff₀ (by rw [hc]; positivity)]
  rw [hc] at h1 h2 ⊢
  nlinarith

/-- The same instance is easy for `Info.probe_then_commit_near_bayes_optimal`: a two-episode plan leaves no entropy about
the best arm, so probing and then committing loses at most 2 against every policy, hence against `V*_N`. -/
theorem two_step_plan_suffices (σ : Hist (Act G) (Obs G) → Act G) (n : ℕ) :
    value (env (G := G) (N := N)) prior σ (2 + n) -
      value (env (G := G) (N := N)) prior 
        (commit (env (G := G) (N := N)) prior Prod.fst .arm probeTwice 2) (2 + n) ≤ 2 := by
  have h1 : ∑ ω : World G N, prior ω = 1 := by
    have : (Fintype.card (World G N) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    simp only [prior, sum_const, card_univ, nsmul_eq_mul]
    field_simp
  have hres : residual (env (G := G) (N := N)) prior Prod.fst probeTwice 2 = 0 := by
    refine residual_eq_zero _ _ _ _ _ fun ω ω' h => ?_
    simp only [hist, probeTwice, env, List.cons.injEq, Prod.mk.injEq, and_true, true_and] at h
    have := h.1
    rw [h.2] at this
    exact add_right_cancel this
  have hle : ∀ (ω : World G N) h a, env.ret ω h a ≤ 1 := by
    intro ω h a; cases a <;> simp only [env] <;> (try split_ifs) <;> norm_num
  have hnn : 0 ≤ value (env (G := G) (N := N)) prior probeTwice 2 :=
    sum_nonneg fun ω _ => mul_nonneg (prior_nonneg ω) (by simpa using probeTwice_pay ω 2)
  have main := probe_then_commit_near_bayes_optimal (env (G := G) (N := N)) prior_nonneg Prod.fst Act.arm probeTwice 2 n
    (b := 1) (ε := 0) (Δ := 1) zero_le_one
    (fun ω h x => by simp only [env]; split_ifs <;> norm_num)
    (fun s _ => by simp [env, h1]) σ
    (by simpa [h1] using value_le (env (G := G) (N := N)) prior_nonneg (top := fun _ => 1) hle σ (2 + n))
  rw [hres] at main
  push_cast at main
  linarith

/-- The value of deciding now, `max_a E[r_a]`, is one of the measures covered, so scoring a behaviour by how much one
episode of it improves the best later decision (the knowledge gradient, at any horizon weight) fails too. -/
theorem decision_value_sublinear {X B : Type*} [Fintype X] [Fintype B] [Nonempty B] (r : B → X → ℝ) :
    Sublinear fun u : X → ℝ => univ.sup' univ_nonempty fun a => ∑ x, u x * r a x where
  add_le u v _ _ := sup'_le _ _ fun a _ => by
    simp only [Pi.add_apply, add_mul, sum_add_distrib]
    exact add_le_add (le_sup' (fun a => ∑ x, u x * r a x) (mem_univ a)) (le_sup' (fun a => ∑ x, v x * r a x) (mem_univ a))
  smul c u hc _ := by
    simp only [mul_assoc, ← mul_sum]
    obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' univ_nonempty fun a => ∑ x, u x * r a x
    refine le_antisymm (sup'_le _ _ fun a' _ => mul_le_mul_of_nonneg_left
      (le_sup' (fun a => ∑ x, u x * r a x) (mem_univ a')) hc) ?_
    rw [ha]
    exact le_sup' (fun a => c * ∑ x, u x * r a x) (mem_univ a)

end Pad
#print axioms Pad.probe_target_gain
#print axioms Pad.probe_world_gain_le
#print axioms Pad.never_probes
#print axioms Pad.one_step_information_fails
#print axioms Pad.infoRule_oneStep
#print axioms Pad.two_step_plan_suffices
#print axioms Pad.decision_value_sublinear
