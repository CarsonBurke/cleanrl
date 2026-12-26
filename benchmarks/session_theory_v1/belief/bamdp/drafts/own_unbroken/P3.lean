import P2

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnUnbroken
open Gaussian PricedEpisodes OneLine

section Whole
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}
variable {B : Land k X U O} {M : Mind k H Y} {act : ℕ → X → H → U} {W r c d : ℕ → X → H → ℝ≥0∞} {x₀ : X} {P : H → ℝ≥0∞} {s : ℝ≥0∞}

lemma act_meas [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] {α : Type*} [MeasurableSpace α] {a : α → U} (ha : Measurable a) {G : U → α → ℝ≥0∞} (hG : ∀ u, Measurable (G u)) : Measurable fun q => G (a q) q :=
  (measurable_from_prod_countable_right (f := fun q : U × α => G q.1 q.2) hG).comp (ha.prodMk measurable_id)

lemma tally_meas [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] (ha : ∀ t x, Measurable (act t x)) (hd : ∀ t x, Measurable (d t x)) (n) : ∀ t x, Measurable (tally B M act d n t x) := by
  induction n with
  | zero => exact fun _ _ => measurable_const
  | succ n ih => exact fun t x => (hd t x).add (act_meas (ha t x) fun u => step_meas (ih _) x u)

/-- The mean of `f` over the place and the record `n` acts later. -/
noncomputable def later (B : Land k X U O) (M : Mind k H Y) (act : ℕ → X → H → U) (f : X → H → ℝ≥0∞) : ℕ → ℕ → X → H → ℝ≥0∞
  | 0, _, x, h => f x h
  | n + 1, t, x, h => step B M (later B M act f n (t + 1)) x h (act t x h)

section
variable [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] {f g : X → H → ℝ≥0∞}

lemma later_meas (ha : ∀ t x, Measurable (act t x)) (hf : ∀ x, Measurable (f x)) (n) : ∀ t x, Measurable (later B M act f n t x) := by
  induction n with
  | zero => exact fun _ => hf
  | succ n ih => exact fun t x => act_meas (ha t x) fun u => step_meas (ih _) x u

lemma later_mono (h : ∀ x h, f x h ≤ g x h) (n) : ∀ t x h, later B M act f n t x h ≤ later B M act g n t x h := by
  induction n with
  | zero => exact fun _ => h
  | succ n ih => exact fun t x h => step_mono (ih _) x h _

lemma later_fair (hP : Fair M P) (n) : ∀ t x h, later B M act (fun _ => P) n t x h ≤ P h := by
  induction n with
  | zero => exact fun _ _ _ => le_rfl
  | succ n ih => exact fun t x h => (step_mono (ih _) x h _).trans (step_fair hP x h _)

lemma later_add (ha : ∀ t x, Measurable (act t x)) (hf : ∀ x, Measurable (f x)) (n) : ∀ t x h, later B M act (fun x h => f x h + g x h) n t x h = later B M act f n t x h + later B M act g n t x h := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro t x h
    rw [later, show later B M act (fun x h => f x h + g x h) n (t + 1) = fun x h => later B M act f n (t + 1) x h + later B M act g n (t + 1) x h from funext fun x => funext (ih _ x), step_add (later_meas ha hf n _)]; rfl

/-- A life cut in two. -/
lemma tally_add (ha : ∀ t x, Measurable (act t x)) (hc : ∀ t x, Measurable (c t x)) (m n) : ∀ t x h, tally B M act c (n + m) t x h = tally B M act c n t x h + later B M act (tally B M act c m (t + n)) n t x h := by
  induction n with
  | zero => intro t x h; rw [Nat.zero_add, tally, zero_add]; rfl
  | succ n ih =>
    intro t x h
    have e : tally B M act c (n + m) (t + 1) = fun x h => tally B M act c n (t + 1) x h + later B M act (tally B M act c m (t + (n + 1))) n (t + 1) x h := funext fun x => funext fun h => by rw [ih, show t + 1 + n = t + (n + 1) by omega]
    rw [show n + 1 + m = (n + m) + 1 by omega, tally, tally, later, e, step_add (tally_meas ha hc n _), add_assoc]

/-- **From each doubling to a life of any length**, with shortfalls that sum along the life. -/
theorem doublings (hY : 0 < Y) (hP : Fair M P) (ha : ∀ t x, Measurable (act t x)) (hc : ∀ t x, Measurable (c t x)) (hd : ∀ t x, Measurable (d t x)) {K : ℝ≥0∞} (hK : K ≠ ⊤)
    (hb : ∀ t n, n ≤ t + 1 → ∀ x h, tally B M act c n t x h ≤ K * (best B M (t + 1) x₀ h + P h) + tally B M act d n t x h) {N : ℕ} (hN : 0 < N) (x h) :
    tally B M act c N 0 x h ≤ K * ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x₀ h + P h) + tally B M act d N 0 x h := by
  have key : ∀ J i n, 0 < n → n ≤ 2 ^ i * (2 ^ J - 1) → ∀ x h, tally B M act c n (2 ^ i - 1) x h ≤ (∑ j ∈ range J, K * (best B M (2 ^ (i + j)) x₀ h + P h)) + tally B M act d n (2 ^ i - 1) x h := fun J => by
    induction J with
    | zero => intro i n n0 hn; simp at hn; omega
    | succ J ih =>
      intro i n n0 hn x h
      have i0 : 0 < 2 ^ i := by positivity
      have J0 : 0 < 2 ^ J := by positivity
      have e1 : 2 ^ i * (2 ^ (J + 1) - 1) = 2 ^ i + 2 ^ (i + 1) * (2 ^ J - 1) := by
        obtain ⟨a, ha⟩ : ∃ a, 2 ^ J = a + 1 := ⟨2 ^ J - 1, by omega⟩
        rw [pow_succ, pow_succ, ha, show (a + 1) * 2 - 1 = 2 * a + 1 by omega, Nat.add_sub_cancel]; ring
      have b0 : ∀ m ≤ 2 ^ i, ∀ x h, tally B M act c m (2 ^ i - 1) x h ≤ K * (best B M (2 ^ i) x₀ h + P h) + tally B M act d m (2 ^ i - 1) x h := fun m hm x h => by
        have := hb (2 ^ i - 1) m (by omega) x h
        rwa [Nat.sub_add_cancel i0] at this
      rcases le_or_gt n (2 ^ i) with h1 | h1
      · refine (b0 n h1 x h).trans (add_le_add ?_ le_rfl)
        rw [sum_range_succ', add_zero]; exact le_add_self
      obtain ⟨m, rfl⟩ : ∃ m, n = 2 ^ i + m := ⟨n - 2 ^ i, by omega⟩
      have e2 : 2 ^ i - 1 + 2 ^ i = 2 ^ (i + 1) - 1 := by rw [pow_succ]; omega
      have f1 : Fair M fun h => ∑ j ∈ range J, K * (best B M (2 ^ (i + 1 + j)) x₀ h + P h) := fair_sum hY _ fun j => ((best_fair hY best_meas _ x₀).add hP).mul hK
      rw [tally_add ha hc, tally_add ha hd, sum_range_succ', add_zero, e2]
      have h2 := (later_mono (B := B) (M := M) (act := act) (ih (i + 1) m (by omega) (by omega)) (2 ^ i) (2 ^ i - 1) x h).trans (later_add (f := fun _ h => ∑ j ∈ range J, K * (best B M (2 ^ (i + 1 + j)) x₀ h + P h)) ha (fun _ => f1.meas) _ _ x h).le
      refine (add_le_add (b0 _ le_rfl x h) (h2.trans (add_le_add (later_fair f1 _ _ x h) le_rfl))).trans (le_of_eq ?_)
      rw [Finset.sum_congr rfl fun j _ => by rw [show i + 1 + j = i + (j + 1) by omega]]
      ring
  have h1 := key (Nat.log 2 N + 1) 0 N hN (by have := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) N; omega) x h
  simpa only [pow_zero, one_mul, Nat.sub_self, zero_add, ← mul_sum] using h1

/-- **Any critic, any agent.** `W` is any function of the acts done, the place and the record. If it isn't too gloomy (`W ≤ R` times what the best loses in as many acts again, and the price of a place), the agent loses, but for the logs, `4 R / s` times what the best does, and four times the shortfalls summed along its own life. No single act or record is asked anything. -/
theorem near_by_life (hY : 0 < Y) (hP : Fair M P) (ha : ∀ t x, Measurable (act t x)) (hW : ∀ t x, Measurable (W t x)) (hr : ∀ t x, Measurable (r t x)) (hs : s ≠ ⊤) {R : ℝ≥0∞} (hR : R ≠ ⊤)
    (hS : ∀ t x h, W t x h ≤ R * (best B M (t + 1) x₀ h + P h)) (hg : Goes B M W s r act) {N : ℕ} (hN : 0 < N) (x h) :
    s * lost B M act N 0 x h ≤ 4 * R * ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x₀ h + P h) + 4 * tally B M act r N 0 x h := by
  have sc : ∀ {q : ℝ≥0∞} {c : ℕ → X → H → ℝ≥0∞}, q ≠ ⊤ → ∀ n t x h, tally B M act (fun t x h => q * c t x h) n t x h = q * tally B M act c n t x h := fun {q c} hq n => by
    induction n with
    | zero => exact fun _ _ _ => (mul_zero _).symm
    | succ n ih => exact fun t x h => by rw [tally, tally, show tally B M act (fun t x h => q * c t x h) n (t + 1) = fun x h => q * tally B M act c n (t + 1) x h from funext fun x => funext (ih _ x), step_mul hq, mul_add]
  have hb : ∀ t n, n ≤ t + 1 → ∀ x h, tally B M act (fun t x h => s * miss B M x h (act t x h)) n t x h ≤ 4 * R * (best B M (t + 1) x₀ h + P h) + tally B M act (fun t x h => 4 * r t x h) n t x h := fun t n hn x h => by
    rw [sc hs, sc (by simp)]
    have h1 := falls (S := t + t) hs hW hg n t x h (by omega)
    have h2 := h1.trans (mul_le_mul_left (wgt_far t) _)
    rw [mul_comm 4, mul_assoc] at h2
    refine ((ENNReal.mul_le_mul_iff_right (wgt0 _) (wgtt _)).1 h2).trans ?_
    rw [mul_add, mul_assoc]
    exact add_le_add (mul_le_mul_right (hS t x h) _) le_rfl
  have := doublings hY hP ha (fun t x => (act_meas (ha t x) fun u => miss_meas x u).const_mul _) (fun t x => (hr t x).const_mul _) (by finiteness) hb hN x h
  rwa [sc hs, sc (by simp)] at this

lemma own_le [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (t x h) : own B M t x h ≤ 2 * (best B M (t + 1) x₀ h + P h) := iSup_le fun d => look_le hY best_meas hP hB d t x h

/-- The sum over the doublings by one number: a log times what any agent loses. -/
lemma by_log {N : ℕ} (hN : 0 < N) (x h) (act' : ℕ → X → H → U) : ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x h + P h) ≤ (Nat.log 2 N + 1 : ℕ) * (lost B M act' N 0 x h + P h) := by
  refine (sum_le_card_nsmul _ _ (lost B M act' N 0 x h + P h) fun j hj => add_le_add ((best_mono ((Nat.pow_le_pow_right (by norm_num) (Nat.lt_succ_iff.1 (mem_range.1 hj))).trans (Nat.pow_log_le_self 2 hN.ne')) x h).trans (best_le N 0 x h)) le_rfl).trans ?_
  rw [card_range, nsmul_eq_mul]

/-- The least act by the critic itself has no shortfall. -/
lemma own_goes [Finite U] [Nonempty U] (hf : ∀ t x h, now B M (own B M) t x h (act t x h) = ⨅ u, now B M (own B M) t x h u) : Goes B M (own B M) 1 (fun _ _ _ => 0) act := fun t x h => by
  rw [one_mul, add_zero]; exact (hf t x h).le.trans (own_is.1 t x h).ge

/-- **Near every agent, act by act, in one unbroken life**, over the doublings. The agent takes the least act by the critic, answers all that was told, and isn't told how long it lives. -/
theorem near_sum [Finite U] [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (ha : ∀ t x, Measurable (act t x)) (hf : ∀ t x h, now B M (own B M) t x h (act t x h) = ⨅ u, now B M (own B M) t x h u) {N : ℕ} (hN : 0 < N) (x h) :
    lost B M act N 0 x h ≤ 8 * ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x₀ h + P h) := by
  have z : ∀ n t x h, tally B M act (fun _ _ _ => 0) n t x h = 0 := fun n => by
    induction n with
    | zero => exact fun _ _ _ => rfl
    | succ n ih =>
      intro t x h
      rw [tally, zero_add]
      exact le_antisymm ((step_mono (g := fun _ _ => 0) (fun x h => (ih _ x h).le) x h _).trans (step_fair (fair_const hY 0) x h _)) zero_le
  have h1 := near_by_life hY hP ha own_is.2 (fun _ _ => measurable_const) ENNReal.one_ne_top (by simp) (own_le hY hP hB) (own_goes hf) hN x h
  rw [z, mul_zero, add_zero, one_mul] at h1
  exact h1.trans (le_of_eq (by norm_num))

/-- **Within `8 (log₂ N + 1)`** of what any agent loses and the price `P` of a place, for every length `N`. -/
theorem near [Finite U] [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (ha : ∀ t x, Measurable (act t x)) (hf : ∀ t x h, now B M (own B M) t x h (act t x h) = ⨅ u, now B M (own B M) t x h u)
    (act' : ℕ → X → H → U) {N : ℕ} (hN : 0 < N) (h) : lost B M act N 0 x₀ h ≤ 8 * (Nat.log 2 N + 1 : ℕ) * (lost B M act' N 0 x₀ h + P h) := by
  rw [mul_assoc]
  exact (near_sum hY hP hB ha hf hN x₀ h).trans (mul_le_mul_right (by_log hN x₀ h act') _)

/-- **No log where the best agent loses by a power.** If the best loses at most `a n ^ p` in `n ≤ N` acts, the agent loses at most `8 a / (1 - 2 ^ (-p))` times `N ^ p`, and a log times the price of a place. -/
theorem near_power [Finite U] [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (ha : ∀ t x, Measurable (act t x)) (hf : ∀ t x h, now B M (own B M) t x h (act t x h) = ⨅ u, now B M (own B M) t x h u)
    {N : ℕ} (hN : 0 < N) (h) {a : ℝ≥0∞} {p : ℝ} (hp : 0 < p) (hV : ∀ n, 0 < n → n ≤ N → best B M n x₀ h ≤ a * ENNReal.ofReal ((n : ℝ) ^ p)) :
    lost B M act N 0 x₀ h ≤ 8 * a * ENNReal.ofReal ((1 - (2 : ℝ) ^ (-p))⁻¹ * (N : ℝ) ^ p) + 8 * (Nat.log 2 N + 1 : ℕ) * P h := by
  have g0 : 0 < 1 - (2 : ℝ) ^ (-p) := sub_pos.2 (Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by linarith))
  have q0 : (0 : ℝ) < 2 ^ p := by positivity
  have geo : ∀ J : ℕ, ∑ j ∈ range (J + 1), ((2 : ℝ) ^ p) ^ j ≤ (1 - (2 : ℝ) ^ (-p))⁻¹ * ((2 : ℝ) ^ p) ^ J := fun J => by
    induction J with
    | zero => 
      have : (0 : ℝ) < 2 ^ (-p) := by positivity
      simp only [zero_add, range_one, sum_singleton, pow_zero, mul_one]
      exact (one_le_inv₀ g0).2 (by linarith)
    | succ J ih =>
      rw [sum_range_succ]
      have e : (2 : ℝ) ^ (-p) * 2 ^ p = 1 := by rw [← Real.rpow_add (by norm_num)]; simp
      have e2 : ((2 : ℝ) ^ p) ^ J = 2 ^ (-p) * ((2 : ℝ) ^ p) ^ (J + 1) := by rw [pow_succ, mul_comm (_ ^ J), ← mul_assoc, e, one_mul]
      have e3 : (1 - (2 : ℝ) ^ (-p))⁻¹ * ((2 : ℝ) ^ p) ^ (J + 1) = (1 - (2 : ℝ) ^ (-p))⁻¹ * (2 ^ (-p) * ((2 : ℝ) ^ p) ^ (J + 1)) + ((2 : ℝ) ^ p) ^ (J + 1) := by field_simp; ring
      rw [e3, ← e2]; linarith
  have top : ((2 : ℝ) ^ p) ^ Nat.log 2 N ≤ (N : ℝ) ^ p := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num), mul_comm, Real.rpow_mul (by norm_num), Real.rpow_natCast]
    exact Real.rpow_le_rpow (by positivity) (by exact_mod_cast Nat.pow_log_le_self 2 hN.ne') hp.le
  refine (near_sum hY hP hB ha hf hN x₀ h).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, mul_add, ← mul_assoc, mul_assoc 8 a]
  refine add_le_add (mul_le_mul_right ?_ _) le_rfl
  calc _ ≤ ∑ j ∈ range (Nat.log 2 N + 1), a * ENNReal.ofReal (((2 : ℝ) ^ p) ^ j) := sum_le_sum fun j hj => by
        refine (hV _ (by positivity) ((Nat.pow_le_pow_right (by norm_num) (Nat.lt_succ_iff.1 (mem_range.1 hj))).trans (Nat.pow_log_le_self 2 hN.ne'))).trans (le_of_eq ?_)
        congr 2; push_cast
        rw [← Real.rpow_natCast, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num), ← Real.rpow_mul (by norm_num), mul_comm]
    _ = a * ENNReal.ofReal (∑ j ∈ range (Nat.log 2 N + 1), ((2 : ℝ) ^ p) ^ j) := by rw [← mul_sum, ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity]
    _ ≤ _ := mul_le_mul_right (ENNReal.ofReal_le_ofReal ((geo _).trans (mul_le_mul_of_nonneg_left top (inv_nonneg.2 g0.le)))) _

/-! ### A critic that is wrong -/

/-- **What the critic must be right about: the falls of single acts.** The agent goes by any numbers `v t x h u` and takes what is lost now at the price `θ`. The told fall is `C - v`, with any `C` common to all acts. If by one best act it is at least `θ` of the true one, and by the act taken at most `K` times it, but for shortfalls `d` that count by their sum over the life, the agent loses `K / θ` times as much as one with the exact critic. The number of acts isn't in it. -/
theorem near_by_falls [Finite U] [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (ha : ∀ t x, Measurable (act t x)) (hd : ∀ t x, Measurable (d t x)) (fin : ∀ t x h, own B M t x h ≠ ⊤)
    {θ K : ℝ≥0} {v : ℕ → X → H → U → ℝ≥0∞} {C : ℕ → X → H → ℝ≥0∞} (hC : ∀ t x h, C t x h ≠ ⊤) {b : ℕ → X → H → U} (hb : ∀ t x h, now B M (own B M) t x h (b t x h) = ⨅ u, now B M (own B M) t x h u)
    (least : ∀ t x h, θ * miss B M x h (act t x h) + v t x h (act t x h) ≤ θ * miss B M x h (b t x h) + v t x h (b t x h))
    (told_best : ∀ t x h, v t x h (b t x h) + θ * own B M t x h ≤ C t x h + θ * (fade t * step B M (own B M (t + 1)) x h (b t x h)))
    (told_taken : ∀ t x h, C t x h + K * (fade t * step B M (own B M (t + 1)) x h (act t x h)) ≤ v t x h (act t x h) + K * own B M t x h + d t x h) {N : ℕ} (hN : 0 < N) (x h) :
    θ * lost B M act N 0 x h ≤ 8 * K * ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x₀ h + P h) + 4 * tally B M act d N 0 x h := by
  have hg : Goes B M (fun t x h => K * own B M t x h) θ d act := fun t x h => by
    have b1 : miss B M x h (b t x h) + fade t * step B M (own B M (t + 1)) x h (b t x h) = own B M t x h := (hb t x h).trans (own_is.1 t x h).symm
    have ft : C t x h + θ * own B M t x h ≠ ⊤ := ENNReal.add_ne_top.2 ⟨hC t x h, ENNReal.mul_ne_top ENNReal.coe_ne_top (fin t x h)⟩
    rw [← ENNReal.add_le_add_iff_right ft, step_mul ENNReal.coe_ne_top]
    set I := own B M t x h
    set A := step B M (own B M (t + 1)) x h (act t x h)
    set D := step B M (own B M (t + 1)) x h (b t x h)
    calc _ = θ * miss B M x h (act t x h) + (C t x h + K * (fade t * A)) + θ * I := by ring
      _ ≤ θ * miss B M x h (act t x h) + (v t x h (act t x h) + K * I + d t x h) + θ * I := add_le_add (add_le_add le_rfl (told_taken t x h)) le_rfl
      _ = (θ * miss B M x h (act t x h) + v t x h (act t x h)) + (K * I + d t x h) + θ * I := by ring
      _ ≤ (θ * miss B M x h (b t x h) + v t x h (b t x h)) + (K * I + d t x h) + θ * I := add_le_add (add_le_add (least t x h) le_rfl) le_rfl
      _ = θ * miss B M x h (b t x h) + (v t x h (b t x h) + θ * I) + (K * I + d t x h) := by ring
      _ ≤ θ * miss B M x h (b t x h) + (C t x h + θ * (fade t * D)) + (K * I + d t x h) := add_le_add (add_le_add le_rfl (told_best t x h)) le_rfl
      _ = θ * (miss B M x h (b t x h) + fade t * D) + C t x h + (K * I + d t x h) := by ring
      _ = _ := by rw [b1]; ring
  refine (near_by_life hY hP ha (fun t x => (own_is.2 t x).const_mul _) hd ENNReal.coe_ne_top (R := K * 2) (by finiteness) (fun t x h => ?_) hg hN x h).trans (le_of_eq (by ring))
  rw [mul_assoc]; exact mul_le_mul_right (own_le hY hP hB t x h) _

/-- **By the height**: a critic within `e t` of the exact one after `t` acts, too high or too low, costs `8` times the sum of `e` over the life. So it must be right to what is lost by one act. -/
theorem near_by_height [Finite U] [Nonempty U] (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (ha : ∀ t x, Measurable (act t x)) (hf : ∀ t x h, now B M W t x h (act t x h) = ⨅ u, now B M W t x h u) {e : ℕ → ℝ≥0∞}
    (lo : ∀ t x h, own B M t x h ≤ W t x h + e t) (hi : ∀ t x h, W t x h ≤ own B M t x h + e t) {N : ℕ} (hN : 0 < N) (x h) :
    lost B M act N 0 x h ≤ 8 * ∑ j ∈ range (Nat.log 2 N + 1), (best B M (2 ^ j) x₀ h + P h) + 8 * ∑ t ∈ range N, e (t + 1) := by
  have f1 : ∀ t, fade t ≤ 1 := fun t => by
    refine pow_le_one₀ zero_le ?_
    calc ((t + 1 : ℕ) : ℝ≥0∞) * ((t + 2 : ℕ) : ℝ≥0∞)⁻¹ ≤ ((t + 2 : ℕ) : ℝ≥0∞) * ((t + 2 : ℕ) : ℝ≥0∞)⁻¹ := mul_le_mul_left (by exact_mod_cast Nat.le_succ _) _
      _ = 1 := ENNReal.mul_inv_cancel (num0 _) (ENNReal.natCast_ne_top _)
  have one : ∀ {f g : X → H → ℝ≥0∞} {q : ℝ≥0∞} t x h u, (∀ x h, f x h ≤ g x h + q) → miss B M x h u + fade t * step B M f x h u ≤ miss B M x h u + fade t * step B M g x h u + q := fun {f g q} t x h u hfg => by
    rw [add_assoc]
    refine add_le_add le_rfl ((mul_le_mul_right ((step_mono (fun x h => (hfg x h).trans (add_comm _ _).le) x h u).trans (step_add (f := fun _ _ => q) (fun _ => measurable_const) x h u).le) _).trans ?_)
    rw [mul_add, add_comm]
    exact add_le_add le_rfl ((mul_le_mul_left (f1 t) _).trans (by rw [one_mul]; exact step_fair (fair_const hY q) x h u))
  have hg : Goes B M (own B M) 1 (fun t _ _ => 2 * e (t + 1)) act := fun t x h => by
    rw [one_mul]
    refine (one t x h _ (lo (t + 1))).trans ((add_le_add (hf t x h).le le_rfl).trans ?_)
    have : ⨅ u, now B M W t x h u ≤ own B M t x h + e (t + 1) := by
      rw [own_is.1 t x h, ENNReal.iInf_add]; exact iInf_mono fun u => one t x h u (hi (t + 1))
    refine (add_le_add this le_rfl).trans (le_of_eq (by ring))
  have ts : ∀ n t x h, tally B M act (fun t _ _ => 2 * e (t + 1)) n t x h ≤ 2 * ∑ i ∈ range n, e (t + i + 1) := fun n => by
    induction n with
    | zero => exact fun _ _ _ => zero_le
    | succ n ih =>
      intro t x h
      rw [tally, sum_range_succ', mul_add, add_comm]
      refine add_le_add ((step_mono (ih (t + 1)) x h _).trans ((step_fair (fair_const hY _) x h _).trans (le_of_eq ?_))) le_rfl
      exact congrArg _ (Finset.sum_congr rfl fun i _ => by rw [show t + 1 + i = t + (i + 1) by omega])
  have h1 := near_by_life hY hP ha own_is.2 (fun _ _ => measurable_const) ENNReal.one_ne_top (by simp) (own_le hY hP hB) hg hN x h
  rw [one_mul] at h1
  refine h1.trans (add_le_add (le_of_eq (by norm_num)) ((mul_le_mul_right (ts N 0 x h) _).trans (le_of_eq ?_)))
  simp only [Nat.zero_add]; rw [← mul_assoc]; norm_num
end
end Whole
end OwnUnbroken
end Bamdp
