import BamdpOneObjective

/-!
# Claims that only nearly close

As `BamdpOneObjective`, with mean targets read up to `ζ` and no claim exactly true. The misfit costs about `ζ √J` an act.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntilWrong

variable {X A O ι κ : Type*} [Fintype O]

/-- `T i` reads the mean target of claim `i` up to `ζ`, at every state and act. No claim need be exactly true. -/
def Near (w : World X A O) (c : Claims X A ι κ) (T : ι → κ) (ζ : ℝ) : Prop :=
  ∀ i x a, |c.h (T i) x a - ∑ o, w.p x a o * c.target i (w.step x a o)| ≤ ζ

section Chance
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {B b b₀ ζ : ℝ}

lemma luck_near (hT : Near w c T ζ) (i : ι) (x : X) (a : A) : |∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ ζ := by
  have h := hT i x a
  simp only [luck, World.step, mul_sub, sum_sub_distrib] at h ⊢
  rwa [avg_const]

variable [Fintype ι] [Fintype κ]

/-- The bets, with room for the misfit of the record so far. -/
noncomputable def betsNear (c : Claims X A ι κ) (T : ι → κ) (B b₀ ζ : ℝ) (R : List (Step X A)) : ℝ :=
  ∑ i, ∑ k, (Real.exp (-(cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2))
    + Real.exp (-(-cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)))

lemma betsNear_nonneg (R) : 0 ≤ betsNear c T B b₀ ζ R := sum_nonneg fun _ _ => sum_nonneg fun _ _ => by positivity

lemma betsNear_nil : betsNear c T B b₀ ζ [] = 2 * Fintype.card ι * Fintype.card κ * Real.exp (-b₀ / (8 * B ^ 2)) := by
  simp [betsNear, cross, sq]; ring

lemma one_le_betsNear (hB : 0 < B) {R} (hb : b₀ + 4 * ζ ^ 2 * R.length ≤ b) (h : ¬ Good c T b R) : 1 ≤ betsNear c T B b₀ ζ R := by
  simp only [Good, not_forall, not_le, lt_abs] at h
  obtain ⟨i, k, h⟩ := h
  refine le_trans ?_ (single_le_sum (f := fun i => ∑ k, _) (fun _ _ => sum_nonneg fun _ _ => by positivity) (mem_univ i))
  refine le_trans ?_ (single_le_sum (f := fun k => _) (fun _ _ => by positivity) (mem_univ k))
  have hB' : 0 < 8 * B ^ 2 := by positivity
  rcases h with h | h
  · have : 1 ≤ Real.exp (-(-cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)) := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    have := Real.exp_pos (-(cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)); linarith
  · have : 1 ≤ Real.exp (-(cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)) := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    have := Real.exp_pos (-(-cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)); linarith

lemma betNear_step (hT : Near w c T ζ) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B)
    (i : ι) (k : κ) (R) (x : X) (a : A) {σ : ℝ} (hσ : σ ^ 2 = 1) :
    ∑ o, w.p x a o * Real.exp (-(σ * cross c T k i (w.step x a o :: R) + sq c T k i (w.step x a o :: R) / 2 + b₀ + 4 * ζ ^ 2 * (w.step x a o :: R).length) / (8 * B ^ 2))
      ≤ Real.exp (-(σ * cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)) := by
  set e := c.h k x a - c.h (T i) x a with he
  set β := ∑ o, w.p x a o * luck c T i (w.step x a o) with hβ
  have hbias : |β| ≤ ζ := luck_near hT i x a
  have hB' : B ≠ 0 := hB.ne'
  have h0 : ∑ o, w.p x a o * (luck c T i (w.step x a o) - β) = 0 := by simp only [mul_sub, sum_sub_distrib, avg_const]; rw [← hβ, sub_self]
  have h := hoeffding (w.pos x a) (w.one x a) h0 hB (hl i x a) (-(σ * e) / (4 * B ^ 2))
  set K := Real.exp (-(σ * cross c T k i R + sq c T k i R / 2 + b₀ + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2)) with hK
  set G := Real.exp (-(2 * σ * e * β + e ^ 2 / 2 + 4 * ζ ^ 2) / (8 * B ^ 2)) with hG
  have split : ∀ o, Real.exp (-(σ * cross c T k i (w.step x a o :: R) + sq c T k i (w.step x a o :: R) / 2 + b₀ + 4 * ζ ^ 2 * (w.step x a o :: R).length) / (8 * B ^ 2))
      = K * G * Real.exp (-(σ * e) / (4 * B ^ 2) * (luck c T i (w.step x a o) - β)) := fun o => by
    rw [hK, hG, ← Real.exp_add, ← Real.exp_add]
    congr 1
    have : off c T k i (w.step x a o) = e := rfl
    simp only [cross, sq, tot_cons, this, List.length_cons]
    push_cast
    field_simp; ring
  calc _ = K * G * ∑ o, w.p x a o * Real.exp (-(σ * e) / (4 * B ^ 2) * (luck c T i (w.step x a o) - β)) := by
        rw [mul_sum]; exact sum_congr rfl fun o _ => by rw [split o]; ring
    _ ≤ K * G * Real.exp ((-(σ * e) / (4 * B ^ 2) * B) ^ 2 / 2) := mul_le_mul_of_nonneg_left h (by positivity)
    _ ≤ K * 1 := by
        rw [mul_assoc, hG, ← Real.exp_add]
        refine mul_le_mul_of_nonneg_left (Real.exp_le_one_iff.2 ?_) (by positivity)
        have h1 : (-(σ * e) / (4 * B ^ 2) * B) ^ 2 / 2 = (e ^ 2 / 4) / (8 * B ^ 2) := by
          rw [show (-(σ * e) / (4 * B ^ 2) * B) ^ 2 = σ ^ 2 * (e ^ 2 * B ^ 2 / (4 * B ^ 2) ^ 2) by ring, hσ]; field_simp; ring
        rw [h1, ← add_div]
        refine div_nonpos_of_nonpos_of_nonneg ?_ (by positivity)
        have h2 : β ^ 2 ≤ ζ ^ 2 := sq_le_sq' (abs_le.1 hbias).1 (abs_le.1 hbias).2
        have h3 : (σ * e) ^ 2 = e ^ 2 := by rw [mul_pow, hσ, one_mul]
        nlinarith [sq_nonneg (σ * e / 2 + 2 * β)]
    _ = K := mul_one _

lemma betsNear_step (hT : Near w c T ζ) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B) (R) (x : X) (a : A) :
    ∑ o, w.p x a o * betsNear c T B b₀ ζ (w.step x a o :: R) ≤ betsNear c T B b₀ ζ R := by
  simp only [betsNear, mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  rw [sum_comm]
  refine sum_le_sum fun k _ => ?_
  simp only [mul_add, sum_add_distrib]
  have h1 := betNear_step (b₀ := b₀) hT hB hl i k R x a (σ := 1) (by norm_num)
  have h2 := betNear_step (b₀ := b₀) hT hB hl i k R x a (σ := -1) (by norm_num)
  simp only [one_mul, neg_one_mul, List.length_cons, mul_add] at h1 h2 ⊢
  exact add_le_add h1 h2

lemma misled_near (hT : Near w c T ζ) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B) (π) {N : ℕ}
    (hb : b₀ + 4 * ζ ^ 2 * N ≤ b) : ∀ n R x, R.length + n = N → Always c T b R → w.mean π (misled c T b) n R x ≤ betsNear c T B b₀ ζ R
  | 0, R, x, _, h => by simp [World.mean, misled, h, betsNear_nonneg]
  | n + 1, R, x, hn, h => by
    refine le_trans (avg_le fun o => ?_) (betsNear_step hT hB hl R x (π R x))
    by_cases hg : Good c T b (w.step x (π R x) o :: R)
    · exact misled_near hT hB hl π hb n _ _ (by simp only [List.length_cons]; omega) ⟨hg, h⟩
    · have hlen : ((w.step x (π R x) o :: R).length : ℝ) ≤ N := by exact_mod_cast (by simp only [List.length_cons]; omega : (w.step x (π R x) o :: R).length ≤ N)
      refine le_trans ?_ (one_le_betsNear hB ((add_le_add le_rfl (mul_le_mul_of_nonneg_left hlen (by positivity))).trans hb) hg)
      have : ∀ n R x, w.mean π (misled c T b) n R x ≤ 1 := by
        intro n
        induction n with
        | zero => intro R x; simp only [World.mean, misled]; split_ifs <;> norm_num
        | succ n ih => intro R x; exact (avg_le fun o => ih _ _).trans (avg_const _).le
      exact this _ _ _
end Chance

section Life
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {b b₀ D η ε ζ : ℝ} {pick : List (Step X A) → ι}

lemma no_more_near (hT : Near w c T ζ) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (π : List (Step X A) → X → A) {m : ℝ} (hm : ∀ y, m ≤ c.v i₀ y) :
    ∀ n R x, w.mean π (tot Step.r) n R x ≤ tot Step.r R + n * (c.rate i₀ + ζ) + c.v i₀ x - m
  | 0, R, x => by simp only [World.mean, Nat.cast_zero, zero_mul, add_zero]; linarith [hm x]
  | n + 1, R, x => by
    refine (avg_le fun o => no_more_near hT hi₀ π hm n _ _).trans ?_
    have h1 := (abs_le.1 (hT i₀ x (π R x))).1
    rw [hi₀, c.own_eq] at h1
    have h2 := c.top i₀ x (π R x)
    have e : ∀ o, tot Step.r (w.step x (π R x) o :: R) + n * (c.rate i₀ + ζ) + c.v i₀ (w.next x (π R x) o) - m
        = c.target i₀ (w.step x (π R x) o) + (tot Step.r R + n * (c.rate i₀ + ζ) + c.rate i₀ - m) := fun o => by simp only [tot_cons, Claims.target, World.step]; ring
    have h3 : ∑ o, w.p x (π R x) o * (tot Step.r (w.step x (π R x) o :: R) + n * (c.rate i₀ + ζ) + c.v i₀ (w.next x (π R x) o) - m)
        = ∑ o, w.p x (π R x) o * c.target i₀ (w.step x (π R x) o) + (tot Step.r R + n * (c.rate i₀ + ζ) + c.rate i₀ - m) := by
      simp only [e]; rw [← avg_const (w := w) (x := x) (a := π R x) (tot Step.r R + n * (c.rate i₀ + ζ) + c.rate i₀ - m), ← sum_add_distrib]
      exact sum_congr rfl fun o _ => by rw [avg_const]; ring
    refine h3.le.trans ?_
    unfold Claims.v; push_cast; linarith

variable [Fintype κ] [Nonempty κ]

lemma lucks'_near (hT : Near w c T ζ) : ∀ n R x, w.mean (live c pick b) (lucks' c T pick b) n R x ≤ lucks' c T pick b R + n * ζ
  | 0, R, _ => by simp [World.mean]
  | n + 1, R, x => by
    refine (avg_le fun o => lucks'_near hT n _ _).trans ?_
    have h := (abs_le.1 (luck_near hT (held c pick b R).1 x (live c pick b R x))).2
    simp only [lucks', mul_add, sum_add_distrib, avg_const]
    push_cast; linarith

variable [Fintype ι]

/-- **One objective, claims that only nearly close.** As `one_objective`, with every mean target met by some reading up to `ζ`, and one claim that solves its own equation up to `ζ`.
`b` then has to hold `4 N ζ²` beside what chance needs, so with the best `η` the misfit costs about `ζ √J` an act. -/
theorem one_objective_near (hT : Near w c T ζ) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) {B M J : ℝ} (hB : 0 < B) (hζ : 0 ≤ ζ) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hp : ∀ R j, c.score η j R ≤ c.score η (pick R) R + ε) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b)
    (W : New c T b) (N : ℕ) (hbN : b₀ + 4 * ζ ^ 2 * N ≤ b) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c pick b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (37 / 12 * η * b + ε + 2 * ζ) + 9 / 2 * J / η + N * (M + B + ζ) * (2 * Fintype.card ι * Fintype.card κ * Real.exp (-b₀ / (8 * B ^ 2))) := by
  haveI : Nonempty ι := ⟨i₀⟩
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more_near hT hi₀ π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have hl' : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B + ζ := fun i x a o => by
    have h1 := abs_le.1 (hl i x a o)
    have h2 := abs_le.1 (luck_near hT i x a)
    exact abs_le.2 ⟨by linarith, by linarith⟩
  have low : ∀ R x, R.length = N → w.Lived (live c pick b) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 1) + N * (37 / 12 * η * b + ε) + 9 / 2 / η * J) + (-1 * lucks' c T pick b R + -(N * (M + B + ζ)) * misled c T b R) ≤ tot Step.r R := by
    intro R x hn hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hn)
    by_cases h : Always c T b R
    · obtain ⟨y, hy⟩ := short_le' hη hb hp hi₀ W hr hD R x h hR
      have h1 := hD (held c pick b R).1 x y
      have h2 := mul_le_mul_of_nonneg_left ((taken_le' (pick := pick) hb W h).trans (by linarith [hJ R hn] : _ ≤ 2 * J)) hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hn) (by positivity : 0 ≤ 9 / 2 / η)
      rw [hsum, hn] at hy
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (live c pick b) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks' c T pick b R ≤ R.length * (M + B + ζ) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks']
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl' (held c pick b R).1 s.x (live c pick b R s.x) o : |luck c T (held c pick b R).1 s| ≤ B + ζ)).1
          simp only [tot_cons, lucks', List.length_cons]; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hn] at h1
      have h2 : 0 ≤ D * (2 * J + 1) := by positivity
      have h3 : 0 ≤ 9 / 2 / η * J := by positivity
      have h4 : 0 ≤ N * (37 / 12 * η * b + ε) := by positivity
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul] at h
  have hlk := lucks'_near (pick := pick) (b := b) hT N [] x₀
  have hbad := misled_near (b := b) hT hB hl (live c pick b) hbN N [] x₀ (by simp) trivial
  rw [betsNear_nil] at hbad
  simp only [lucks', tot_nil] at h up hlk
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B + ζ))
  have e : 9 / 2 * J / η = 9 / 2 / η * J := by ring
  rw [e]; linarith
end Life

end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.one_objective_near
