import BamdpLeastPlan

/-!
# A reading of `BamdpLeastPlan`

**Which bodies it is about.**
* `bounded_flat`, `finite_flat`: where the mean keys are bounded, or the ways finitely many, and `top` is the best pay, `Bends` leaves `g = 0`: nothing to learn. So it is about bodies whose keys have no bound.
* `courses_alike`: `Paid`, with any `λ`, asks that by the falls no course of a best way tells more than four times another. `coin_none`: one push that doubles or comes to nothing by a coin, and no agent has its price paid. `coin_bends`: its best pay bends as it should.

**What stands beside.**
* `lose_ge`: what is given away and what isn't known are together no more than the loss; `lose_split` is the other side. `quarter_given`: if at most a quarter of the loss is given away, within `10 κ (1 + λ κ)` and nothing beside.
* `given_hides`: in the chain, agents with the mean's own `λ` that lose as many times more than the mean as one likes.
* `any_lots`: the other agent may draw lots.

**A second body.**
* `lq_paid`: any keys linear in what is done, with a square cost: `κ = 1` and `λ = θ α / (ρ Y²) · Σ 1 / a_m²`. `lq_by_mean`: where each episode shows `f` whatever is done, living by the mean is near Bayes by a factor without `N`.

**The chain without `S²`.**
* `slow_loses`, `slow_within`: the same agent asking by slow sways is within `10 + 10240 d³ / |J|` of any agent, for a chain of any length.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LeastPlan
open Gaussian PricedEpisodes KeepLiving
namespace Checks

section Any
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {κ lam : ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {σ σ' : ℕ → H → U} {N : ℕ}

/-! ### Which bodies `Bends` lets in -/

/-- **Bounded keys: nothing to learn.** If `top` is the best pay (come as near as one likes) and the mean keys are bounded along `g l`, then `g l = 0`. -/
theorem bounded_flat (R : Bends B top g κ) (best : ∀ v, ∃ u, top v ≤ B.pay v u + 1) (l : ι) {c : ℝ} (hc : ∀ u, B.keys u ⬝ᵥ g l ≤ c) : g l = 0 := by
  obtain ⟨x, hx⟩ := R.low 0
  set e := g l ⬝ᵥ g l with he
  have key : ∀ t : ℝ, 0 < t → t * (t * (e ^ 2 / 2)) ≤ t * |c - x ⬝ᵥ g l| + 1 := fun t ht => by
    obtain ⟨u, h1⟩ := best (t • g l)
    have h3 := hx (t • g l)
    have h4 := R.up 0 u
    have h5 := mul_le_mul_of_nonneg_left (hc u) ht.le
    have h7 : (g l ⬝ᵥ (t • g l)) ^ 2 ≤ ∑ i, (g i ⬝ᵥ (t • g l)) ^ 2 := single_le_sum (f := fun i => (g i ⬝ᵥ (t • g l)) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ l)
    simp only [Body.pay, dotProduct_smul, dotProduct_zero, smul_eq_mul, sub_zero, ← he] at h1 h3 h4 h7
    have h8 := mul_le_mul_of_nonneg_left (le_abs_self (c - x ⬝ᵥ g l)) ht.le
    nlinarith
  have e0 : e ^ 2 = 0 := by
    by_contra h0
    have p : 0 < e ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm h0)
    set b := |c - x ⬝ᵥ g l| with hb
    have b0 : 0 ≤ b := abs_nonneg _
    set t := 2 * (b + 1) / e ^ 2 + 1 with ht
    have t1 : 1 ≤ t := by rw [ht]; have : 0 ≤ 2 * (b + 1) / e ^ 2 := by positivity
                          linarith
    have h1 := key t (by linarith)
    have h2 : t * (e ^ 2 / 2) = b + 1 + e ^ 2 / 2 := by
      have h3 : 2 * (b + 1) / e ^ 2 * e ^ 2 = 2 * (b + 1) := div_mul_cancel₀ _ p.ne'
      rw [ht]; linear_combination h3 / 2
    rw [h2] at h1; nlinarith
  exact dotProduct_self_eq_zero.1 (pow_eq_zero_iff (two_ne_zero) |>.1 e0)

/-- So also where there are finitely many ways. -/
theorem finite_flat [Finite U] (R : Bends B top g κ) (best : ∀ v, ∃ u, top v ≤ B.pay v u + 1) (l : ι) : g l = 0 := by
  obtain ⟨c, hc⟩ := (Set.finite_range fun u => B.keys u ⬝ᵥ g l).bddAbove
  exact bounded_flat R best l fun u => hc ⟨u, rfl⟩

/-! ### Chance in the course -/

/-- **The courses of a best way must tell alike**: `Paid`, with any `λ`, holds only where, by the falls of each life, no course of a way that is best somewhere tells more than four times another. -/
theorem courses_alike (R : Bends B top g κ) (D : Beside B Y F Δ) {h} (hp : Paid B M top g Δ lam σ N h) {r} (hr : Life B M σ N h r) {n} (hn : n < N) {w u} (hu : top w ≤ B.pay w u) (o o') :
    ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * B.told Y L u o).trace ≤ 4 * ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * B.told Y L u o').trace := by
  have e : top w - B.pay w u = 0 := by linarith [R.up w u]
  have h1 := hp r hr n hn w u o
  have h2 := hp r hr n hn w u o'
  rw [e, mul_zero] at h1 h2
  have h3 : ∀ m ∈ range n, (fall g (M.C (r m))⁻¹ * B.told Y L u o).trace ≤ 4 * (fall g (M.C (r m))⁻¹ * B.told Y L u o').trace + 2 * (fall g (M.C (r m))⁻¹ * Δ w u o).trace + 4 * (fall g (M.C (r m))⁻¹ * Δ w u o').trace := fun m _ => by
    have a1 := asks_under (fall_shape (g := g) (M.C (r m))⁻¹) (D.more w u o)
    have a2 := asks_under (fall_shape (g := g) (M.C (r m))⁻¹) (D.less w u o')
    simp only [mul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul] at a1 a2
    linarith
  have h4 := sum_le_sum h3
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at h4
  linarith

lemma life_up (h₀ : H) (n) : ∀ m h' r, m ≤ n → Life B M σ m h' r → Life B M σ m h' (Function.update r n h₀) := fun m => by
  induction m with
  | zero => exact fun _ _ _ _ => trivial
  | succ m ihm =>
    rintro h' r hm ⟨e, o, h'', h1, h2, h3⟩
    exact ⟨by rw [Function.update_of_ne (by omega)]; exact e, o, h'', h1, h2, ihm _ _ (by omega) h3⟩

lemma life_some (n) : ∀ h, ∃ r, Life B M σ n h r := by
  induction n with
  | zero => exact fun h => ⟨fun _ => h, trivial⟩
  | succ n ih =>
    intro h
    obtain ⟨o, ho⟩ : ∃ o, 0 < B.p (σ n h) o := by
      by_contra hc
      push Not at hc
      have := sum_nonpos fun o (_ : o ∈ univ) => hc o
      rw [B.one] at this; linarith
    obtain ⟨h', hg⟩ := goes_some B M (σ n h) o L h
    obtain ⟨r, hr⟩ := ih h'
    exact ⟨Function.update r n h, by simp, o, h', ho, hg, life_up h n n h' r le_rfl hr⟩

/-! ### What is given away -/

/-- **An agent's loss is what it gives away and what it doesn't know, up to `κ`**; `lose_split` is the other side. -/
theorem lose_ge (R : Bends B top g κ) (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (h) : given B M top σ N h + unknown B M g σ N h ≤ ∫⁻ w, M.bel h w * B.lose M top σ N w h := by
  have mh : ∀ h : H, Measurable fun w : k → ℝ => (w, h) := fun h => measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (PricedEpisodes.doubt g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have mg : ∀ m : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (top (M.mean p.2) - B.pay (M.mean p.2) (σ m p.2)) := fun m =>
    ((R.mtop.comp M.mmean).sub ((meas_dot (B.keys_meas.comp (hσ m)) M.mmean).sub (B.mfare.comp (hσ m)))).ennreal_ofReal.comp measurable_snd
  rw [lose_count]
  refine le_trans (le_of_eq ?_) (count_le B M hY (f := fun m w h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h)) + ENNReal.ofReal (PricedEpisodes.doubt g (M.C h)⁻¹)) (fun m => (mg m).add (mc m)) (loss_meas R hσ) hσ (fun n h => ?_) N h)
  · have m1 : Measurable fun w => M.bel h w * count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h))) σ N w h := (M.bel_meas h).mul ((count_meas B M mg hσ N).comp (mh h))
    rw [count_add B M mg hσ, given, unknown, ← lintegral_add_left m1]
    exact lintegral_congr fun w => (mul_add _ _ _).symm
  · rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, ← ENNReal.ofReal_add (sub_nonneg.2 (R.up _ _)) (sure_nn h)]
    exact lacks_ge R hY h (σ n h)

/-- **If no more than a quarter of its loss is given away, nothing stands beside.** -/
theorem quarter_given (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) {h} (hp : Paid B M top g Δ lam σ N h)
    (hf : ∫⁻ w, M.bel h w * B.lose M top σ N w h ≠ ⊤) (hg : 4 * given B M top σ N h ≤ ∫⁻ w, M.bel h w * B.lose M top σ N w h) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ 2 * (ENNReal.ofReal (5 * κ * (1 + lam * κ)) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h) := by
  have h1 := near_bayes R D hY hl hσ hσ' hp
  set V := ∫⁻ w, M.bel h w * B.lose M top σ N w h
  set X := ENNReal.ofReal (5 * κ * (1 + lam * κ)) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h
  have h2 : 2 * V ≤ 2 * X + V := by
    calc 2 * V ≤ 2 * (X + 2 * given B M top σ N h) := mul_le_mul_right h1 _
      _ = 2 * X + 4 * given B M top σ N h := by ring
      _ ≤ _ := add_le_add le_rfl hg
  rw [two_mul V] at h2
  exact (ENNReal.add_le_add_iff_right hf).1 h2

/-- Lots drawn by the other agent change nothing: `c` is its lot. -/
theorem any_lots {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) (hσ : ∀ n, Measurable (σ n)) {τ : Ω → ℕ → H → U} (hτ : ∀ c n, Measurable (τ c n)) {h} (hp : Paid B M top g Δ lam σ N h) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (5 * κ * (1 + lam * κ)) * (∫⁻ c, (∫⁻ w, M.bel h w * B.lose M top (τ c) N w h) ∂μ) + 2 * given B M top σ N h := by
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  calc _ = ∫⁻ _, (∫⁻ w, M.bel h w * B.lose M top σ N w h) ∂μ := by simp
    _ ≤ ∫⁻ c, (ENNReal.ofReal (5 * κ * (1 + lam * κ)) * (∫⁻ w, M.bel h w * B.lose M top (τ c) N w h) + 2 * given B M top σ N h) ∂μ := lintegral_mono fun c => near_bayes R D hY hl hσ (hτ c) hp
    _ = _ := by rw [lintegral_add_right _ measurable_const]; simp
end Any

/-! ### A body where nobody's price is paid -/

section Coin
variable {H ι : Type*} [MeasurableSpace H] [Fintype ι] {Y : ℝ}

/-- One act, a push `u` at the cost `u² / 2`. At one coin it doubles, at the other it comes to nothing. -/
noncomputable def coin : Body Unit ℝ Bool 1 where
  p _ _ := 1 / 2
  key _ u o _ := if o then 2 * u else 0
  fare u := u ^ 2 / 2
  nn _ _ := by norm_num
  one _ := by norm_num
  mp _ := measurable_const
  mkey _ o := by cases o <;> simp; fun_prop
  mfare := by fun_prop

lemma coin_pay (v : Unit → ℝ) (u) : coin.pay v u = v () ^ 2 / 2 - (v () - u) ^ 2 / 2 := by
  have : coin.keys u () = u := by simp [Body.keys, coin]
  simp only [Body.pay, dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit, this]; simp only [coin]; ring

/-- Its best pay bends, evenly, and there is something to learn. -/
lemma coin_bends : Bends coin (fun v => v () ^ 2 / 2) (fun _ : Unit => fun _ => 1) 1 := by
  have e : ∀ m v : Unit → ℝ, v () ^ 2 / 2 = m () ^ 2 / 2 + m ⬝ᵥ (v - m) + 1 / 2 * ∑ _l : Unit, ((fun _ => (1 : ℝ)) ⬝ᵥ (v - m)) ^ 2 := fun m v => by simp [dotProduct]; ring
  exact ⟨le_rfl, by fun_prop, fun v u => by rw [coin_pay]; linarith [sq_nonneg (v () - u)], fun m => ⟨m, fun v => (e m v).ge⟩, fun m => ⟨m, fun v => by rw [one_mul]; exact (e m v).le⟩⟩

/-- **Chance in the course can leave `Paid` empty**: here no agent, no belief, no `λ` and no choice of `F` and `Δ` meets it, though pay is `u v - u² / 2`. -/
theorem coin_none (M : Mind Unit H Y) (hY : 0 < Y) {g : ι → Unit → ℝ} {κ : ℝ} (R : Bends coin (fun v => v () ^ 2 / 2) g κ) {i : ι} (hi : g i ≠ 0) {F Δ} (D : Beside coin Y F Δ) {N : ℕ} (hN : 2 ≤ N) (lam : ℝ) (σ : ℕ → H → ℝ) (h : H) :
    ¬ Paid coin M (fun v => v () ^ 2 / 2) g Δ lam σ N h := fun hp => by
  obtain ⟨r, hr⟩ := life_some (B := coin) (M := M) (σ := σ) N h
  have h1 := courses_alike R D hp hr (n := 1) (by omega) (w := fun _ => 1) (u := 1) (by rw [coin_pay]; norm_num) true false
  have P0 := (M.pos (r 0)).inv
  have t0 : coin.told Y 1 1 false = 0 := by ext; simp [Body.told, coin, vecMulVec_apply]
  rw [sum_range_one, sum_range_one, t0, mul_zero, trace_zero, mul_zero, fall_asks] at h1
  have h2 : ∀ l, ((M.C (r 0))⁻¹⁻¹ *ᵥ g l) ⬝ᵥ coin.told Y 1 1 true *ᵥ ((M.C (r 0))⁻¹⁻¹ *ᵥ g l) = 4 / Y ^ 2 * ((M.C (r 0))⁻¹⁻¹ *ᵥ g l) () ^ 2 := fun l => by
    generalize (M.C (r 0))⁻¹⁻¹ *ᵥ g l = z
    have e : z ⬝ᵥ (vecMulVec (coin.key 0 1 true) (coin.key 0 1 true)) *ᵥ z = (2 * z ()) ^ 2 := by rw [form_vec]; simp [coin, dotProduct]
    rw [Body.told, sum_range_one, smul_mulVec, dotProduct_smul, e, smul_eq_mul]; ring
  simp only [h2] at h1
  have h3 := single_le_sum (f := fun l => 4 / Y ^ 2 * ((M.C (r 0))⁻¹⁻¹ *ᵥ g l) () ^ 2) (fun l _ => by positivity) (mem_univ i)
  have h4 : 4 / Y ^ 2 * ((M.C (r 0))⁻¹⁻¹ *ᵥ g i) () ^ 2 ≤ 0 := by linarith
  have h5 : ((M.C (r 0))⁻¹⁻¹ *ᵥ g i) () = 0 := by
    by_contra h0
    have : 0 < 4 / Y ^ 2 * ((M.C (r 0))⁻¹⁻¹ *ᵥ g i) () ^ 2 := by positivity
    linarith
  refine hi ?_
  rw [← (undo P0 (g i)).1, show (M.C (r 0))⁻¹⁻¹ *ᵥ g i = 0 from funext fun _ => h5, mulVec_zero]
end Coin

/-! ### A second body: any keys linear in what is done, and a square cost -/

section Square
variable {k ι H : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [DecidableEq ι] [MeasurableSpace H] {Y ρ θ α : ℝ} {L N : ℕ}

/-- **Linear moves, square cost.** What is done in an episode is one list `u`; the key of the act `l` is `b l + A l u`, any matrices. -/
noncomputable def lq (L : ℕ) (A : ℕ → Matrix k ι ℝ) (b : ℕ → k → ℝ) (ρ : ℝ) : Body k (ι → ℝ) Unit L where
  p _ _ := 1
  key l u _ := b l + A l *ᵥ u
  fare u := ρ / 2 * (u ⬝ᵥ u)
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := (meas_mulVec measurable_const measurable_id).const_add _
  mfare := (meas_dot measurable_id measurable_id).const_mul _

variable {A : ℕ → Matrix k ι ℝ} {b : ℕ → k → ℝ}

/-- The best for `v`. -/
noncomputable def aim (L : ℕ) (A : ℕ → Matrix k ι ℝ) (ρ : ℝ) (v : k → ℝ) : ι → ℝ := ρ⁻¹ • (v ᵥ* ∑ l ∈ range L, A l)

noncomputable def lqtop (L : ℕ) (A : ℕ → Matrix k ι ℝ) (b : ℕ → k → ℝ) (ρ : ℝ) (v : k → ℝ) : ℝ := (∑ l ∈ range L, b l) ⬝ᵥ v + 1 / (2 * ρ) * ((v ᵥ* ∑ l ∈ range L, A l) ⬝ᵥ (v ᵥ* ∑ l ∈ range L, A l))

noncomputable def lqrays (L : ℕ) (A : ℕ → Matrix k ι ℝ) (ρ : ℝ) (i : ι) : k → ℝ := (√ρ)⁻¹ • fun j => (∑ l ∈ range L, A l) j i

lemma lq_loss (hρ : 0 < ρ) (v : k → ℝ) (u) : lqtop L A b ρ v - (lq L A b ρ).pay v u = ρ / 2 * ((u - aim L A ρ v) ⬝ᵥ (u - aim L A ρ v)) := by
  have e : (lq L A b ρ).keys u = (∑ l ∈ range L, b l) + (∑ l ∈ range L, A l) *ᵥ u := by
    simp only [Body.keys, univ_unique, sum_singleton, lq, one_smul, sum_add_distrib, sum_mulVec]
  have e2 : ((∑ l ∈ range L, A l) *ᵥ u) ⬝ᵥ v = (v ᵥ* ∑ l ∈ range L, A l) ⬝ᵥ u := by rw [dotProduct_comm, dotProduct_mulVec]
  rw [Body.pay, e, add_dotProduct, e2, lqtop]
  simp only [lq, aim, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm u]
  field_simp; ring

lemma lqrays_sq (hρ : 0 < ρ) (y : k → ℝ) : ∑ i, (lqrays L A ρ i ⬝ᵥ y) ^ 2 = ρ⁻¹ * ((y ᵥ* ∑ l ∈ range L, A l) ⬝ᵥ (y ᵥ* ∑ l ∈ range L, A l)) := by
  have e : ∀ i, lqrays L A ρ i ⬝ᵥ y = (√ρ)⁻¹ * (y ᵥ* ∑ l ∈ range L, A l) i := fun i => by
    rw [lqrays, smul_dotProduct, smul_eq_mul, dotProduct_comm]; rfl
  simp only [e, mul_pow, inv_pow, Real.sq_sqrt hρ.le, ← mul_sum]
  simp only [dotProduct, ← sq]

lemma lq_bends (hρ : 0 < ρ) : Bends (lq L A b ρ) (lqtop L A b ρ) (lqrays L A ρ) 1 := by
  have e : ∀ m v : k → ℝ, lqtop L A b ρ v = lqtop L A b ρ m + ((∑ l ∈ range L, b l) + ρ⁻¹ • ((∑ l ∈ range L, A l) *ᵥ (m ᵥ* ∑ l ∈ range L, A l))) ⬝ᵥ (v - m) + 1 / 2 * ∑ i, (lqrays L A ρ i ⬝ᵥ (v - m)) ^ 2 := fun m v => by
    rw [lqrays_sq hρ, add_dotProduct, smul_dotProduct, dotProduct_comm (_ *ᵥ _), dotProduct_mulVec]
    simp only [lqtop, sub_vecMul, dotProduct_sub, sub_dotProduct, smul_eq_mul, dotProduct_comm (v ᵥ* _) (m ᵥ* _)]
    field_simp; ring
  have mt : Measurable (lqtop L A b ρ) := by
    have : Measurable fun v : k → ℝ => v ᵥ* ∑ l ∈ range L, A l := by
      simp only [← mulVec_transpose]; exact meas_mulVec measurable_const measurable_id
    exact (meas_dot measurable_const measurable_id).add ((meas_dot this this).const_mul _)
  refine ⟨le_rfl, mt, fun v u => ?_, fun m => ⟨_, fun v => (e m v).ge⟩, fun m => ⟨_, fun v => by rw [one_mul]; exact (e m v).le⟩⟩
  have : 0 ≤ lqtop L A b ρ v - (lq L A b ρ).pay v u := by rw [lq_loss hρ]; exact mul_nonneg (by positivity) (self_nonneg' _)
  linarith

/-- **Its price, for any linear body**: `λ = θ α / (ρ Y²) · Σ 1 / a_m²`, where at the episode with `m` left every direction is known `a m` at least. `α`: how far the keys move with what is done; `ρ θ`: how far their sum does. -/
theorem lq_paid (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (h0 : 0 ≤ θ) (hθ : ∀ y : k → ℝ, (y ᵥ* ∑ l ∈ range L, A l) ⬝ᵥ (y ᵥ* ∑ l ∈ range L, A l) ≤ ρ * θ * (y ⬝ᵥ y))
    (hα : ∀ z : ι → ℝ, ∑ l ∈ range L, (A l *ᵥ z) ⬝ᵥ (A l *ᵥ z) ≤ α * (z ⬝ᵥ z)) {a : ℕ → ℝ} (ha : ∀ m, 0 < a m) {σ : ℕ → H → ι → ℝ} {h}
    (hk : ∀ r, Life (lq L A b ρ) M σ N h r → ∀ m, m + 1 < N → ∀ y : k → ℝ, a m * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C (r m))⁻¹ *ᵥ y) :
    Paid (lq L A b ρ) M (lqtop L A b ρ) (lqrays L A ρ) (fun w u o => apart (lq L A b ρ) Y (aim L A ρ w) u o) (θ * α / (ρ * Y ^ 2) * ∑ m ∈ range N, 1 / a m ^ 2) σ N h := fun r hr n hn w u o => by
  set z := u - aim L A ρ w with hz
  have h1 : ∀ m ∈ range n, (fall (lqrays L A ρ) (M.C (r m))⁻¹ * apart (lq L A b ρ) Y (aim L A ρ w) u o).trace ≤ θ * α / (2 * Y ^ 2) * (z ⬝ᵥ z) * (1 / a m ^ 2) := fun m hm => by
    have P0 := (M.pos (r m)).inv
    have hk' := hk r hr m (by have := mem_range.1 hm; omega)
    have am := ha m
    set P := (M.C (r m))⁻¹
    have e : ∀ l, (lq L A b ρ).key l u o - (lq L A b ρ).key l (aim L A ρ w) o = A l *ᵥ z := fun l => by simp only [lq, hz, mulVec_sub, add_sub_add_left_eq_sub]
    have s1 : ∀ d : k → ℝ, ∑ i, (d ⬝ᵥ P⁻¹ *ᵥ lqrays L A ρ i) ^ 2 ≤ θ * (1 / a m ^ 2) * (d ⬝ᵥ d) := fun d => by
      have e1 : ∀ i, d ⬝ᵥ P⁻¹ *ᵥ lqrays L A ρ i = lqrays L A ρ i ⬝ᵥ P⁻¹ *ᵥ d := fun i => form_swap P0.inv.isHermitian _ _
      simp only [e1, lqrays_sq hρ]
      set x := P⁻¹ *ᵥ d with hx
      have q1 := hk' x
      rw [hx, (undo P0 d).1, ← hx] at q1
      have q2 : 0 ≤ (a m • x - d) ⬝ᵥ (a m • x - d) := self_nonneg' _
      simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm d x] at q2
      have q3 : x ⬝ᵥ x ≤ 1 / a m ^ 2 * (d ⬝ᵥ d) := by rw [one_div, ← div_eq_inv_mul, le_div_iff₀ (by positivity)]; nlinarith
      have q4 := mul_le_mul_of_nonneg_left (hθ x) (inv_nonneg.2 hρ.le)
      have q5 : ρ⁻¹ * (ρ * θ * (x ⬝ᵥ x)) = θ * (x ⬝ᵥ x) := by field_simp
      have q6 := mul_le_mul_of_nonneg_left q3 h0
      linarith
    simp only [fall, smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, trace_form, smul_eq_mul, apart, form_sum, e]
    rw [← mul_sum, sum_comm]
    have s2 := (sum_le_sum fun l (_ : l ∈ range L) => s1 (A l *ᵥ z)).trans (le_of_eq (mul_sum _ _ _).symm)
    have s3 := s2.trans (mul_le_mul_of_nonneg_left (hα z) (by positivity))
    have s4 := mul_le_mul_of_nonneg_left s3 (by positivity : 0 ≤ 1 / 2 * (Y ^ 2)⁻¹)
    refine le_trans (le_of_eq (by ring)) (s4.trans (le_of_eq ?_))
    field_simp
  have z0 := self_nonneg' z
  have α0 : 0 ≤ α * (z ⬝ᵥ z) := (sum_nonneg fun l _ => self_nonneg' _).trans (hα z)
  refine (sum_le_sum h1).trans ?_
  rw [← mul_sum, lq_loss hρ, ← hz]
  have s5 : ∑ m ∈ range n, 1 / a m ^ 2 ≤ ∑ m ∈ range N, 1 / a m ^ 2 := sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hn.le) fun _ _ _ => by positivity
  have c0 : 0 ≤ θ * α / (2 * Y ^ 2) * (z ⬝ᵥ z) := by
    have : θ * α / (2 * Y ^ 2) * (z ⬝ᵥ z) = θ * (α * (z ⬝ᵥ z)) / (2 * Y ^ 2) := by ring
    rw [this]; positivity
  refine (mul_le_mul_of_nonneg_left s5 c0).trans (le_of_eq ?_)
  field_simp

lemma lq_beside : Beside (lq L A b ρ) Y (fun w => (lq L A b ρ).told Y L (aim L A ρ w) ()) (fun w u o => apart (lq L A b ρ) Y (aim L A ρ w) u o) := beside_best _ () (fun _ => rfl) _

/-- If each episode shows `f` whatever is done, so much is known. -/
lemma comes_in (M : Mind k H Y) (hY : 0 < Y) {f : ℝ} (hf : ∀ u, ∀ y : k → ℝ, f * (y ⬝ᵥ y) ≤ y ⬝ᵥ (lq L A b ρ).told Y L u () *ᵥ y) (σ : ℕ → H → ι → ℝ) (n) : ∀ (h : H) (r : ℕ → H) (q : ℝ), Life (lq L A b ρ) M σ n h r → (∀ y : k → ℝ, q * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) →
    ∀ m < n, ∀ y : k → ℝ, (q + (n - 1 - m : ℕ) * f) * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C (r m))⁻¹ *ᵥ y := by
  induction n with
  | zero => intro h r q _ _ m hm; omega
  | succ n ih =>
    rintro h r q ⟨rfl, o, h', _, hg, hl⟩ hq m hm y
    rcases (Nat.lt_succ_iff.1 hm).eq_or_lt with rfl | hm
    · simpa using hq y
    have h1 := ih h' r (q + f) hl (fun y => by
      have a1 := hq y; have a2 := hf (σ n (r n)) y
      rw [goes_told _ M hY _ o L _ h' hg, add_mulVec, dotProduct_add, add_mul]; exact add_le_add a1 a2) m hm y
    have e : ((n + 1 - 1 - m : ℕ) : ℝ) = (n - 1 - m : ℕ) + 1 := by exact_mod_cast (by omega : n + 1 - 1 - m = n - 1 - m + 1)
    rw [e]; linarith

/-- **Where living shows, the mean alone is near Bayes for lives of any length**, in any linear body with a square cost: the factor has no `N` in it. `p`: known at the start; `f`: what an episode shows whatever is done. -/
theorem lq_by_mean (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (h0 : 0 ≤ θ) (hθ : ∀ y : k → ℝ, (y ᵥ* ∑ l ∈ range L, A l) ⬝ᵥ (y ᵥ* ∑ l ∈ range L, A l) ≤ ρ * θ * (y ⬝ᵥ y))
    (h0' : 0 ≤ α) (hα : ∀ z : ι → ℝ, ∑ l ∈ range L, (A l *ᵥ z) ⬝ᵥ (A l *ᵥ z) ≤ α * (z ⬝ᵥ z)) {p f : ℝ} (hp : 0 < p) (hf0 : 0 < f)
    (hf : ∀ u, ∀ y : k → ℝ, f * (y ⬝ᵥ y) ≤ y ⬝ᵥ (lq L A b ρ).told Y L u () *ᵥ y) {h : H} (hh : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) {σ' : ℕ → H → ι → ℝ} (hσ' : ∀ n, Measurable (σ' n)) :
    ∫⁻ w, M.bel h w * (lq L A b ρ).lose M (lqtop L A b ρ) (fun _ h => aim L A ρ (M.mean h)) N w h ≤ ENNReal.ofReal (5 * (1 + θ * α / (ρ * Y ^ 2) * (1 / p ^ 2 + 1 / (p * f)))) * ∫⁻ w, M.bel h w * (lq L A b ρ).lose M (lqtop L A b ρ) σ' N w h := by
  have mσ : ∀ _ : ℕ, Measurable fun h => aim L A ρ (M.mean h) := fun _ => by
    simp only [aim, ← mulVec_transpose]; exact (show Measurable fun h => (∑ l ∈ range L, A l)ᵀ *ᵥ M.mean h from meas_mulVec measurable_const M.mmean).const_smul ρ⁻¹
  have hp1 := lq_paid (b := b) (N := N) M hY hρ h0 hθ hα (a := fun m => p + (N - 1 - m : ℕ) * f) (fun m => by positivity) (σ := fun _ h => aim L A ρ (M.mean h)) (h := h) fun r hr m hm y => comes_in M hY hf _ N h r p hr hh m (by omega) y
  have h2 := near_bayes (lq_bends hρ) (lq_beside (Y := Y)) hY (mul_nonneg (by positivity) (sum_nonneg fun _ _ => by positivity)) mσ hσ' hp1
  have g0 : given (lq L A b ρ) M (lqtop L A b ρ) (fun _ h => aim L A ρ (M.mean h)) N h = 0 := by
    have e := count_none (lq L A b ρ) M hY (σ := fun _ h => aim L A ρ (M.mean h)) (f := fun m _ h => ENNReal.ofReal (lqtop L A b ρ (M.mean h) - (lq L A b ρ).pay (M.mean h) (aim L A ρ (M.mean h)))) N fun m _ w h => by rw [lq_loss hρ]; simp
    simp only [given, e, mul_zero, lintegral_zero]
  rw [g0, mul_zero, add_zero, mul_one, mul_one] at h2
  refine h2.trans (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _)
  have s1 : ∑ m ∈ range N, 1 / (p + (N - 1 - m : ℕ) * f) ^ 2 = ∑ i ∈ range N, 1 / (p + i * f) ^ 2 := sum_range_reflect (fun i => 1 / (p + (i : ℝ) * f) ^ 2) N
  have s2 := sum_falls hp hf0 N
  rw [s1]
  have := mul_le_mul_of_nonneg_left s2 (by positivity : 0 ≤ θ * α / (ρ * Y ^ 2))
  linarith
end Square

/-! ### The chain: giving away without end, and an ask without `S²` -/

section Slow
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ p : ℝ} {S N : ℕ}

/-- **`given` can hide anything.** In the chain, from any belief that knows `p`: for every `C` an agent whose price is paid at the same `λ` as the mean's, and that loses `C` times what the mean does. `near_bayes` holds of it, by its last term alone. -/
theorem given_hides [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 0 < S) (hN : 0 < N) (hp : 0 < p) {h : H} (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) (C : ℝ) :
    ∃ σ : ℕ → H → Fin S → k → ℝ, (∀ n, Measurable (σ n)) ∧ Paid (chain S ρ) M (crown S ρ) (rays S ρ) (fun w u o => apart (chain S ρ) Y (go ρ w) u o) (N * reach S ρ * S ^ 2 / (ρ * p ^ 2 * Y ^ 2)) σ N h ∧
      ENNReal.ofReal C * (∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (fun _ h => go ρ (M.mean h)) N w h) ≤ ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ N w h := by
  set V := ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (fun _ h => go ρ (M.mean h)) N w h with hV
  have Vf : ENNReal.ofReal C * V ≠ ⊤ := by
    refine ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ne_top_of_le_ne_top ?_ (lose_split (chain_bends hρ) hY (fun _ => go_meas M) h))
    have g0 : given (chain S ρ) M (crown S ρ) (fun _ h => go ρ (M.mean h)) N h = 0 := by
      have e := count_none (chain S ρ) M hY (σ := fun _ h => go ρ (M.mean h)) (f := fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (go ρ (M.mean h)))) N fun m _ w h => by rw [chain_loss hρ]; simp
      simp only [given, e, mul_zero, lintegral_zero]
    rw [g0, zero_add]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (unknown_ne M hY N h)
  set W := (ENNReal.ofReal C * V).toReal with hW
  have W0 : 0 ≤ W := ENNReal.toReal_nonneg
  have S0 : (0 : ℝ) < S := by exact_mod_cast hS
  obtain ⟨j⟩ := ‹Nonempty k›
  set E := √(2 * W / (ρ * S)) with hE
  have E2 : E * E = 2 * W / (ρ * S) := Real.mul_self_sqrt (by positivity)
  set σ : ℕ → H → Fin S → k → ℝ := fun _ h => go ρ (M.mean h) + fun _ => Pi.single j E with hσ
  have mσ : ∀ n, Measurable (σ n) := fun _ => (go_meas M).add_const _
  refine ⟨σ, mσ, chain_paid M hY hρ hp fun r hr m hm y => (h1 y).trans (chain_more M hY _ N h r hr m (by omega) y), ?_⟩
  refine le_trans ?_ ((le_add_of_nonneg_right zero_le).trans (lose_ge (chain_bends hρ) hY mσ h))
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  have l1 : ∀ h, crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ n h) = W := fun h => by
    rw [chain_loss hρ]
    simp only [hσ, Pi.add_apply, add_sub_cancel_left, single_dotProduct, Pi.single_eq_same, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, E2]
    field_simp
  calc _ = ENNReal.ofReal W := (ENNReal.ofReal_toReal Vf).symm
    _ = ∫⁻ w, M.bel h w * ENNReal.ofReal W := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
    _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (by simp only [count, l1]; exact le_self_add) _

/-- Which place in the order the direction `j` has. -/
noncomputable def nth (j : k) : ℕ := (Fintype.equivFin k j : ℕ)

/-- A slow sway: along `j` for `b` moves on end, from the move `4 b j + 2 b` on. -/
noncomputable def sway (S b : ℕ) (s : Fin S) : k → ℝ := fun j => if 4 * (b * nth j) + 2 * b ≤ (s : ℕ) ∧ (s : ℕ) < 4 * (b * nth j) + 3 * b then 1 else 0

variable {b : ℕ}

lemma nth_lt (j : k) : b * nth j + b ≤ b * Fintype.card k := by
  have : nth j + 1 ≤ Fintype.card k := (Fintype.equivFin k j).2
  calc _ = b * (nth j + 1) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ this

lemma nth_apart {i j : k} (h : i ≠ j) : b * nth i + b ≤ b * nth j ∨ b * nth j + b ≤ b * nth i := by
  have : nth i ≠ nth j := fun e => h ((Fintype.equivFin k).injective (Fin.ext e))
  rcases lt_or_gt_of_ne this with h | h
  · left; calc _ = b * (nth i + 1) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ h
  · right; calc _ = b * (nth j + 1) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ h

lemma sway_sum (hS : 4 * (b * Fintype.card k) ≤ S) : ∑ s : Fin S, sway S b s ⬝ᵥ (sway S b s : k → ℝ) = Fintype.card k * b := by
  simp only [dotProduct]
  rw [sum_comm]
  have : ∀ j : k, ∑ s : Fin S, sway S b s j * sway S b s j = b := fun j => by
    have hj := nth_lt (b := b) j
    have e : ∀ s : Fin S, sway S b s j * sway S b s j = if 4 * (b * nth j) + 2 * b ≤ (s : ℕ) ∧ (s : ℕ) < 4 * (b * nth j) + 3 * b then 1 else 0 := fun s => by simp only [sway]; split_ifs <;> norm_num
    simp only [e]
    rw [Fin.sum_univ_eq_sum_range (fun s => if 4 * (b * nth j) + 2 * b ≤ s ∧ s < 4 * (b * nth j) + 3 * b then (1 : ℝ) else 0) S, ← sum_filter, sum_const, nsmul_eq_mul, mul_one]
    have : (range S).filter (fun s => 4 * (b * nth j) + 2 * b ≤ s ∧ s < 4 * (b * nth j) + 3 * b) = Ico (4 * (b * nth j) + 2 * b) (4 * (b * nth j) + 3 * b) := by
      ext s; simp only [mem_filter, mem_range, mem_Ico]; omega
    rw [this, Nat.card_Ico]; congr 1; omega
  simp [this]

/-- How far the sway along `j` has gone. -/
noncomputable def gone (b : ℕ) (j : k) (l : ℕ) : ℕ := min (l + 1) (4 * (b * nth j) + 3 * b) - (4 * (b * nth j) + 2 * b)

lemma places (E : ℝ) (v y : k → ℝ) (l) (hl : l < S) : place (go ρ v + E • sway S b) l ⬝ᵥ y = (v ⬝ᵥ y) / ρ * ((l + 1) * S - l * (l + 1) / 2) + E * ∑ j, y j * gone b j l := by
  have mv : ∀ l (h : l < S), (go ρ v + E • sway S b : Fin S → k → ℝ) ⟨l, h⟩ ⬝ᵥ y = (S - l : ℝ) / ρ * (v ⬝ᵥ y) + E * ∑ j, y j * (if 4 * (b * nth j) + 2 * b ≤ l ∧ l < 4 * (b * nth j) + 3 * b then 1 else 0) := fun l h => by
    simp only [Pi.add_apply, Pi.smul_apply, go, left, add_dotProduct, smul_dotProduct, smul_eq_mul]
    congr 2; simp only [dotProduct, sway]; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  induction l with
  | zero =>
    have e : place (go ρ v + E • sway S b : Fin S → k → ℝ) 0 = (go ρ v + E • sway S b : Fin S → k → ℝ) ⟨0, hl⟩ := by
      rw [place, sum_eq_single (⟨0, hl⟩ : Fin S)] <;> simp +contextual [Fin.ext_iff]
    rw [e, mv]
    have : ∀ j : k, (gone b j 0 : ℝ) = if 4 * (b * nth j) + 2 * b ≤ 0 ∧ 0 < 4 * (b * nth j) + 3 * b then 1 else 0 := fun j => by
      split_ifs with h
      · rw [gone, show min (0 + 1) (4 * (b * nth j) + 3 * b) - (4 * (b * nth j) + 2 * b) = 1 by omega]; simp
      · rw [gone, show min (0 + 1) (4 * (b * nth j) + 3 * b) - (4 * (b * nth j) + 2 * b) = 0 by omega]; simp
    simp only [this]; push_cast; ring
  | succ l ih =>
    rw [place_step _ hl, add_dotProduct, ih (by omega), mv]
    have : ∀ j : k, (gone b j (l + 1) : ℝ) = gone b j l + if 4 * (b * nth j) + 2 * b ≤ l + 1 ∧ l + 1 < 4 * (b * nth j) + 3 * b then 1 else 0 := fun j => by
      split_ifs with h
      · have : gone b j (l + 1) = gone b j l + 1 := by simp only [gone]; omega
        rw [this]; push_cast; ring
      · have : gone b j (l + 1) = gone b j l := by simp only [gone]; omega
        rw [this, add_zero]
    simp only [this, mul_add, sum_add_distrib]; push_cast; ring

lemma ramp (b n : ℕ) : ∑ i ∈ range n, ((b : ℝ) - 3 * (i + 1)) ^ 2 = (n : ℝ) * b ^ 2 - 3 * b * n * (n + 1) + 3 * n * (n + 1) * (2 * n + 1) / 2 := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; push_cast; ring

/-- The sway tells `b³ / 20` in every direction, wherever the best moves lead. -/
lemma sway_tells (hb : 0 < b) (hS : 4 * (b * Fintype.card k) ≤ S) (E : ℝ) (v y : k → ℝ) : E ^ 2 * b ^ 3 / 20 * (y ⬝ᵥ y) ≤ ∑ l ∈ range S, (place (go ρ v + E • sway S b) l ⬝ᵥ y) ^ 2 := by
  set x : ℕ → ℝ := fun l => place (go ρ v + E • sway S b : Fin S → k → ℝ) l ⬝ᵥ y with hx
  set at' : k → ℕ → ℕ → ℕ := fun j i c => i + b * (c + 4 * nth j) with hat
  have at_is : ∀ j i c, at' j i c = 4 * (b * nth j) + i + b * c := fun j i c => by simp only [hat]; ring
  have h1 : ∀ j, ∀ i < b, x (at' j i 3) - 3 * x (at' j i 2) + 3 * x (at' j i 1) - x (at' j i 0) = E * (b - 3 * (i + 1)) * y j := fun j i hi => by
    have hj := nth_lt (b := b) j
    have ls : ∀ c ≤ 3, at' j i c < S := fun c hc => by rw [at_is]; have := Nat.mul_le_mul_left b hc; omega
    simp only [hx]
    rw [places _ _ _ _ (ls 3 le_rfl), places _ _ _ _ (ls 2 (by norm_num)), places _ _ _ _ (ls 1 (by norm_num)), places _ _ _ _ (ls 0 (by norm_num))]
    have g : ∀ i', (y i' * gone b i' (at' j i 3) - 3 * (y i' * gone b i' (at' j i 2)) + 3 * (y i' * gone b i' (at' j i 1)) - y i' * gone b i' (at' j i 0) : ℝ) = if i' = j then (b - 3 * (i + 1)) * y j else 0 := fun i' => by
      split_ifs with h
      · subst h
        have g3 : gone b i' (at' i' i 3) = b := by simp only [gone, at_is]; omega
        have g2 : gone b i' (at' i' i 2) = i + 1 := by simp only [gone, at_is]; omega
        have g1 : gone b i' (at' i' i 1) = 0 := by simp only [gone, at_is]; omega
        have g0 : gone b i' (at' i' i 0) = 0 := by simp only [gone, at_is]; omega
        rw [g3, g2, g1, g0]; push_cast; ring
      · have ha := nth_apart (b := b) h
        have g3 : gone b i' (at' j i 3) = gone b i' (at' j i 0) := by simp only [gone, at_is]; omega
        have g2 : gone b i' (at' j i 2) = gone b i' (at' j i 0) := by simp only [gone, at_is]; omega
        have g1 : gone b i' (at' j i 1) = gone b i' (at' j i 0) := by simp only [gone, at_is]; omega
        rw [g3, g2, g1]; ring
    have g' := Finset.sum_congr rfl fun i' (_ : i' ∈ univ) => g i'
    rw [sum_sub_distrib, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, sum_ite_eq' univ j, ite_eq_left (mem_univ j)] at g'
    simp only [at_is]; push_cast
    simp only [at_is] at g'
    linear_combination E * g'
  have h2 : ∀ j, E ^ 2 * b ^ 3 / 20 * y j ^ 2 ≤ ∑ i ∈ range b, ∑ c ∈ range 4, x (at' j i c) ^ 2 := fun j => by
    have h3 : ∀ i ∈ range b, E ^ 2 * y j ^ 2 / 20 * ((b : ℝ) - 3 * (i + 1)) ^ 2 ≤ ∑ c ∈ range 4, x (at' j i c) ^ 2 := fun i hi => by
      have := h1 j i (mem_range.1 hi)
      simp only [sum_range_succ, sum_range_zero, zero_add]
      set a := x (at' j i 0); set b' := x (at' j i 1); set c := x (at' j i 2); set d := x (at' j i 3)
      have h3 : (d - 3 * c + 3 * b' - a) ^ 2 ≤ 20 * (a ^ 2 + b' ^ 2 + c ^ 2 + d ^ 2) := by
        nlinarith [sq_nonneg (3 * d + c), sq_nonneg (3 * d - b'), sq_nonneg (d + a), sq_nonneg (c + b'), sq_nonneg (c - 3 * a), sq_nonneg (b' + 3 * a)]
      rw [this] at h3; nlinarith
    refine le_trans ?_ (sum_le_sum h3)
    rw [← mul_sum, ramp]
    have b0 : (0 : ℝ) < b := by exact_mod_cast hb
    have : (b : ℝ) ^ 3 ≤ b * b ^ 2 - 3 * b * b * (b + 1) + 3 * b * (b + 1) * (2 * b + 1) / 2 := by nlinarith [sq_nonneg (b : ℝ)]
    calc _ = E ^ 2 * y j ^ 2 / 20 * (b : ℝ) ^ 3 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left this (by positivity)
  calc _ = ∑ j, E ^ 2 * b ^ 3 / 20 * y j ^ 2 := by simp only [dotProduct, mul_sum, sq]
    _ ≤ ∑ j, ∑ i ∈ range b, ∑ c ∈ range 4, x (at' j i c) ^ 2 := sum_le_sum fun j _ => h2 j
    _ = ∑ l ∈ (univ ×ˢ (range b ×ˢ range 4) : Finset (k × ℕ × ℕ)).image fun q => at' q.1 q.2.1 q.2.2, x l ^ 2 := by
      rw [sum_image, sum_product]
      · exact Finset.sum_congr rfl fun j _ => (sum_product (range b) (range 4) fun q : ℕ × ℕ => x (at' j q.1 q.2) ^ 2).symm
      rintro ⟨i, a, c⟩ hi ⟨j, a', c'⟩ hj h
      simp only [coe_product, coe_univ, coe_range, Set.mem_prod, Set.mem_univ, Set.mem_Iio, true_and] at hi hj h
      have q1 := congrArg (· % b) h
      have q2 := congrArg (· / b) h
      simp only [hat, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi.1, Nat.mod_eq_of_lt hj.1] at q1
      simp only [hat, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt hi.1, Nat.div_eq_of_lt hj.1, zero_add] at q2
      have h3 : nth i = nth j := by omega
      have h4 : i = j := (Fintype.equivFin k).injective (Fin.ext h3)
      subst h4; subst q1; simp; omega
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun l hl => by
      obtain ⟨⟨j, i, c⟩, hq, rfl⟩ := mem_image.1 hl
      have hj := nth_lt (b := b) j
      simp only [mem_product, mem_univ, mem_range, true_and] at hq ⊢
      rw [at_is]; have := Nat.mul_le_mul_left b (Nat.lt_succ_iff.1 hq.2); omega) fun _ _ _ => sq_nonneg _

/-- **The same agent, asking by a slow sway.** -/
noncomputable def slow (M : Mind k H Y) (ρ : ℝ) (N b n : ℕ) (h : H) : Fin S → k → ℝ := go ρ (M.mean h) + (if n + 1 = N then √(20 * Y ^ 2 * enough S N Y ρ / b ^ 3) else 0) • sway S b

theorem slow_loses (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS0 : 0 < S) (hb : 0 < b) (hS : 4 * (b * Fintype.card k) ≤ S) (hN : 0 < N) {σ' : ℕ → H → Fin S → k → ℝ} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (slow M ρ N b) N w h ≤ ENNReal.ofReal 10 * (∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h) + ENNReal.ofReal (20 * Fintype.card k * Y * S * √(N * reach S ρ * ρ) / b ^ 2) := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  have a0 := enough_pos hY hρ hS0 hN
  have a2 := enough_sq (S := S) (N := n + 1) hY hρ
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  set a := enough S (n + 1) Y ρ with ha
  set σ : ℕ → H → Fin S → k → ℝ := slow M ρ (n + 1) b with hσ
  set E := √(20 * Y ^ 2 * a / b ^ 3) with hE'
  have s0 : σ n h = go ρ (M.mean h) + E • sway S b := by simp [hσ, slow, hE', ha]
  have hE : E ^ 2 = 20 * Y ^ 2 * a / b ^ 3 := Real.sq_sqrt (by positivity)
  have hp := chain_paid (N := n + 1) M hY hρ a0 (σ := σ) (h := h) fun r hr m hm y => by
    obtain ⟨_, o, h', _, hg, hl⟩ := hr
    refine le_trans ?_ (chain_more M hY σ n h' r hl m (by omega) y)
    rw [goes_told _ M hY _ o S _ h' hg, add_mulVec, dotProduct_add, Body.told, form_sum, s0]
    have h2 := mul_le_mul_of_nonneg_left (sway_tells (ρ := ρ) hb hS E (M.mean h) y) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    rw [hE] at h2
    have h3 := form_nonneg (M.pos h).inv y
    have h4 : (Y ^ 2)⁻¹ * (20 * Y ^ 2 * a / b ^ 3 * b ^ 3 / 20 * (y ⬝ᵥ y)) = a * (y ⬝ᵥ y) := by field_simp
    rw [h4] at h2
    simp only [chain] at h2 ⊢; linarith
  have mσ : ∀ n, Measurable (σ n) := fun n => (go_meas M).add_const _
  have h2 := near_bayes (chain_bends hρ) (chain_beside (Y := Y)) hY (by have := reach_nonneg (S := S) hρ; positivity) mσ hσ' hp
  have l1 : ((n + 1 : ℕ) : ℝ) * reach S ρ * S ^ 2 / (ρ * a ^ 2 * Y ^ 2) = 1 := by rw [← a2]; exact div_self (by positivity)
  have g0 : given (chain S ρ) M (crown S ρ) σ (n + 1) h = ENNReal.ofReal (ρ / 2 * (Fintype.card k * b * (20 * Y ^ 2 * a / b ^ 3))) := by
    have e := count_none (chain S ρ) M hY (σ := σ) (f := fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) n fun m hm w h => by
      rw [chain_loss hρ]; simp [hσ, slow, hm.ne]
    have e' : count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ n = fun _ _ => 0 := by funext w h; exact e w h
    have e1 : ∀ w, count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ (n + 1) w h = ENNReal.ofReal (ρ / 2 * (Fintype.card k * b * (20 * Y ^ 2 * a / b ^ 3))) := fun w => by
      rw [count, e']
      simp only [tell_same _ M hY, mul_zero, sum_const_zero, add_zero, chain_loss hρ, s0, Pi.add_apply, add_sub_cancel_left, Pi.smul_apply, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum, sway_sum hS]
      rw [← hE]; congr 1; ring
    simp only [given, e1]
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one h, one_mul]
  rw [g0, l1] at h2
  refine h2.trans (add_le_add (le_of_eq (by norm_num)) (le_of_eq ?_))
  rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num), ha, enough]
  congr 1; field_simp

/-- **`chain_within` without `S`**: asked slowly, once and then the mean is within `10 + 10240 d³ / |J|` of any agent, on a chain of any length. -/
theorem slow_within (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 4 * Fintype.card k ≤ S) (hN : 0 < N) (h : H) (J : Finset k) (hJ : 2 ≤ J.card)
    (hk : ∀ y : k → ℝ, (∀ i ∉ J, y i = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ enough S N Y ρ / 2 * (y ⬝ᵥ y)) :
    ∃ b, ∀ σ' : ℕ → H → Fin S → k → ℝ, (∀ n, Measurable (σ' n)) →
      ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (slow M ρ N b) N w h ≤ ENNReal.ofReal (10 + 10240 * Fintype.card k ^ 3 / J.card) * ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h := by
  have d2 : 2 ≤ Fintype.card k := hJ.trans (card_le_univ J)
  have hS0 : 0 < S := by omega
  set d := Fintype.card k with hd
  refine ⟨S / (4 * d), fun σ' hσ' => ?_⟩
  set b := S / (4 * d) with hb'
  have hb : 0 < b := Nat.div_pos hS (by omega)
  have b1 : 4 * (b * d) ≤ S := by have := Nat.div_mul_le_self S (4 * d); rw [← hb'] at this; linarith
  have b2 : S ≤ 8 * d * b := by
    have := Nat.lt_div_mul_add (a := S) (show 0 < 4 * d by omega)
    rw [← hb'] at this
    have h1 : 4 * d ≤ b * (4 * d) := Nat.le_mul_of_pos_left _ hb
    linarith
  have hj : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have b0 : (0 : ℝ) < b := by exact_mod_cast hb
  have S0 : (0 : ℝ) < S := by exact_mod_cast hS0
  refine (slow_loses M hY hρ hS0 hb b1 hN hσ' h).trans ?_
  rw [ENNReal.ofReal_add (by norm_num) (by positivity), add_mul]
  refine add_le_add le_rfl (le_trans ?_ (mul_le_mul_right (chain_floor M hY hρ hS0 hN hσ' h J hk) _))
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have q0 := Real.sqrt_nonneg (N * reach S ρ * ρ)
  set q := √(N * reach S ρ * ρ)
  have b3 : (S : ℝ) ^ 2 ≤ 64 * d ^ 2 * b ^ 2 := by
    have : (S : ℝ) ≤ 8 * d * b := by exact_mod_cast b2
    calc (S : ℝ) ^ 2 ≤ (8 * d * b) ^ 2 := pow_le_pow_left₀ S0.le this 2
      _ = _ := by ring
  have j1 : (1 : ℝ) / 2 ≤ (J.card - 1) / J.card := by rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
  calc 20 * (d : ℝ) * Y * S * q / b ^ 2 = 20 * d * Y * q / (S * b ^ 2) * (S : ℝ) ^ 2 := by field_simp
    _ ≤ 20 * d * Y * q / (S * b ^ 2) * (64 * d ^ 2 * b ^ 2) := by gcongr
    _ = 2560 * d ^ 3 * Y * q / S * (1 / 2) := by field_simp; ring
    _ ≤ 2560 * d ^ 3 * Y * q / S * ((J.card - 1) / J.card) := by gcongr
    _ = _ := by field_simp; ring
end Slow

end Checks
end LeastPlan
end Bamdp

#print axioms Bamdp.LeastPlan.Checks.bounded_flat
#print axioms Bamdp.LeastPlan.Checks.finite_flat
#print axioms Bamdp.LeastPlan.Checks.courses_alike
#print axioms Bamdp.LeastPlan.Checks.coin_bends
#print axioms Bamdp.LeastPlan.Checks.coin_none
#print axioms Bamdp.LeastPlan.Checks.lose_ge
#print axioms Bamdp.LeastPlan.Checks.quarter_given
#print axioms Bamdp.LeastPlan.Checks.any_lots
#print axioms Bamdp.LeastPlan.Checks.given_hides
#print axioms Bamdp.LeastPlan.Checks.lq_paid
#print axioms Bamdp.LeastPlan.Checks.lq_by_mean
#print axioms Bamdp.LeastPlan.Checks.slow_loses
#print axioms Bamdp.LeastPlan.Checks.slow_within
