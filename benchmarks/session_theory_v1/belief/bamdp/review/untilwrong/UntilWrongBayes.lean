import BamdpBayesFactor

/-!
`BamdpBayesFactor`, read against its prose.

* `law_exact`, `law_best`: under what `law_near` asks for, critic plus doubt is not within `4 b` of Bayes, it IS Bayes-optimal, for every even prior. There is nothing to weigh there: at the first meeting of a weight all acts cost the same in the mean.
* `once`: where no weight comes back within the life EVERY agent, the worst one too, loses the same. So on separate forks `law_near` says nothing of the rule.
* `anyone`: with known pay that differs, and no weight that comes back, every agent is within `4 b / γ` of every other: twice the factor of `forks_near`.
* `silence`: `γ` has to count what an act passes by. An act that speaks of the weight costs at least 1/2 for each unit, and yet the rule loses `(1 + b) / (1 - b)` times what the silent act does.
* `least_short`: `least` is right for acts done over and over, but counts one miss only: for `arm` no choice of `C`, `u`, `must` gives more than `(1 - b) / 2`, where every agent loses the less of `(1 + b) / 2` and `(n + 1) (1 - b) / 2`.
* `one_bit`: `not_near` needs no digits. One weight, one sign in the answer, all pays on a grid of `1 / (8 K)`.
* `is_index`: the claim that `Fits` is the index of a one-armed bandit with an end, to the letter.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset Matrix MeasureTheory
namespace Bamdp
namespace BayesFactor
namespace Checks
open UntilWrong (Step)

variable {X k : Type*} [Fintype k] [DecidableEq k]

section Road
variable {G : Ground X Bool k} {nx : X → X} {c : X → k} {S v : k → ℝ} {b γ : ℝ} {π σ : ℕ → List (Step X Bool) × X → Bool}

/-- What sets the acts of a fork apart. -/
def dif (G : Ground X Bool k) (c : X → k) (x : X) (a : Bool) : ℝ := G.φ x (!a) (c x) - G.φ x a (c x)

lemma dif_abs (x a) : |dif G c x a| = |dif G c x false| := by cases a <;> simp [dif, abs_sub_comm]

lemma pay_eq (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (w : k → ℝ) (x a) : G.pay w x a = G.base x a + G.φ x a (c x) * w (c x) := by
  rw [Ground.pay]; congr 1
  exact sum_eq_single (c x) (fun j _ hj => by rw [show G.φ x a j = 0 from by_contra fun h1 => hj (hc x a j h1), zero_mul]) (by simp)

/-- What an act gives away if known pay is the same. -/
lemma gap_even (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (w : k → ℝ) (n x a) :
    G.gap w n x a = |dif G c x false| * |w (c x)| / 2 + dif G c x a / 2 * w (c x) := by
  have e : |dif G c x false| * |w (c x)| / 2 + dif G c x a / 2 * w (c x) = max 0 (dif G c x a * w (c x)) := by
    rw [← dif_abs x a, ← abs_mul]
    rcases le_total 0 (dif G c x a * w (c x)) with h | h
    · rw [abs_of_nonneg h, max_eq_right h]; ring
    · rw [abs_of_nonpos h, max_eq_left h]; ring
  have h1 : G.pay w x (!a) - G.pay w x a = dif G c x a * w (c x) := by
    rw [pay_eq hc, pay_eq hc, dif]; have := even x; cases a <;> simp only [Bool.not_true, Bool.not_false] <;> linarith
  rw [e]
  refine le_antisymm (Ground.road_le hn w n x a fun d => ?_) (max_le (Ground.gap_nonneg _ _ _ _) (h1 ▸ Ground.road_ge hn w n x a (!a)))
  rcases eq_or_ne d a with rfl | hd
  · linarith [le_max_left 0 (dif G c x d * w (c x))]
  · rw [show d = !a by cases d <;> cases a <;> simp_all]
    linarith [le_max_right 0 (dif G c x a * w (c x))]

/-- What must be paid: half of what sets the acts apart, when a weight is met first. -/
noncomputable def due (G : Ground X Bool k) (nx : X → X) (c : X → k) (v : k → ℝ) : ℕ → X → Finset k → ℝ
  | 0, _, _ => 0
  | n + 1, x, T => (if c x ∈ T then 0 else |dif G c x false| * v (c x) / 2) + due G nx c v n (nx x) ({c x} ∪ T)

lemma first (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) {T : Finset k} {w : k → ℝ} (hw : ∀ i, |w i| = v i) {x} (h : c x ∉ T) (n a) :
    av T (fun w => G.gap w n x a) w = |dif G c x false| * v (c x) / 2 := by
  rw [av_congr (F' := fun w' => |dif G c x false| * v (c x) / 2 + dif G c x a / 2 * w' (c x)) fun ε => by rw [gap_even hn hc even, turn_abs, hw], av_add, av_const, av_mul, av_odd h, mul_zero, add_zero]

/-- Every agent pays it, -/
theorem due_least (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (σ) :
    ∀ n R x w, (∀ i, |w i| = v i) → due G nx c v n x (Ground.touched (fun x _ => {c x}) R) ≤ av (Ground.touched (fun x _ => {c x}) R) (fun w => G.lost w σ n (R, x)) w
  | 0, R, x, w, _ => by simp [due, Ground.lost_zero, av_const]
  | n + 1, R, x, w, hw => by
    rw [one_act (C := fun x _ => {c x}) (fun x a i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) n R x w rfl, due]
    refine add_le_add ?_ ?_
    · split_ifs with h
      · rw [← av_const (T := Ground.touched (fun x _ => {c x}) R) (w := w) 0]; exact av_le fun ε => Ground.gap_nonneg _ _ _ _
      · exact (first hn hc even hw h n _).ge
    · refine (av_const (T := Ground.touched (fun x _ => {c x}) R) (w := w) _).ge.trans (av_le fun ε => ?_)
      have := due_least hn hc even σ n (G.step (turn (Ground.touched (fun x _ => {c x}) R) ε w) x (σ n (R, x)) :: R) (nx x) (turn (Ground.touched (fun x _ => {c x}) R) ε w) (fun i => (turn_abs ε i).trans (hw i))
      rw [hn]; exact this

/-- and where no weight comes back no agent pays more. -/
theorem due_once (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (σ) :
    ∀ n R x w, (∀ i, |w i| = v i) → (∀ j < n, c (nx^[j] x) ∉ Ground.touched (fun x _ => {c x}) R) → (∀ i j, i < j → j < n → c (nx^[i] x) ≠ c (nx^[j] x)) →
      av (Ground.touched (fun x _ => {c x}) R) (fun w => G.lost w σ n (R, x)) w ≤ due G nx c v n x (Ground.touched (fun x _ => {c x}) R)
  | 0, R, x, w, _, _, _ => by simp [due, Ground.lost_zero, av_const]
  | n + 1, R, x, w, hw, h, h' => by
    have h0 : c x ∉ Ground.touched (fun x _ => {c x}) R := h 0 (Nat.succ_pos n)
    rw [one_act (C := fun x _ => {c x}) (fun x a i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) n R x w rfl, due, ite_eq_right h0]
    refine add_le_add (first hn hc even hw h0 n _).le ?_
    refine (av_le fun ε => ?_).trans (av_const (T := Ground.touched (fun x _ => {c x}) R) (w := w) _).le
    have := due_once hn hc even σ n (G.step (turn (Ground.touched (fun x _ => {c x}) R) ε w) x (σ n (R, x)) :: R) (nx x) (turn (Ground.touched (fun x _ => {c x}) R) ε w) (fun i => (turn_abs ε i).trans (hw i))
      (fun j hn hj => (mem_union.1 hj).elim (fun h1 => h' 0 (j + 1) (Nat.succ_pos j) (Nat.succ_lt_succ hn) (mem_singleton.1 h1).symm) (h (j + 1) (Nat.succ_lt_succ hn))) (fun i j hij hn => h' (i + 1) (j + 1) (Nat.succ_lt_succ hij) (Nat.succ_lt_succ hn))
    rw [hn]; exact this

/-- **Where no weight comes back all agents lose the same**, doubt or none, right or wrong. -/
theorem once (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (n x) (h : ∀ i j, i < j → j < n → c (nx^[i] x) ≠ c (nx^[j] x)) (π σ) (w : k → ℝ) :
    av ∅ (fun w => G.lost w π n ([], x)) w = av ∅ (fun w => G.lost w σ n ([], x)) w :=
  have e := fun π => le_antisymm (due_once hn hc even π n [] x w (fun _ => rfl) (fun _ _ => notMem_empty _) h) (due_least hn hc even π n [] x w fun _ => rfl)
  (e π).trans (e σ).symm

/-- Critic plus doubt pays no more either, weights that come back or not. -/
theorem due_rule (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (hd : ∀ x, G.φ x true (c x) ≠ G.φ x false (c x)) (hS : ∀ i, 0 < S i) (hπ : Greedy G S π) :
    ∀ n R x w, (∀ i, |w i| = v i) → Ground.touched (fun x _ => {c x}) R = Ground.touched G.supp R → (∀ i ∈ Ground.touched G.supp R, read G R i = w i) →
      av (Ground.touched (fun x _ => {c x}) R) (fun w => G.lost w π n (R, x)) w ≤ due G nx c v n x (Ground.touched (fun x _ => {c x}) R)
  | 0, R, x, w, _, _, _ => by simp [due, Ground.lost_zero, av_const]
  | n + 1, R, x, w, hw, hT, hr => by
    rw [one_act (C := fun x _ => {c x}) (fun x a i hi => mem_singleton.2 (hc x a i (mem_filter.1 hi).2)) n R x w rfl, due]
    have h1 := hπ n R x
    generalize π n (R, x) = a at h1 ⊢
    set T := Ground.touched (fun x _ => {c x}) R with hTd
    have own : ∀ x a i j, G.φ x a i ≠ 0 → G.φ x a j ≠ 0 → i = j := fun x a i j hi hj => (hc x a i hi).trans (hc x a j hj).symm
    have zero : ∀ a i, i ≠ c x → G.φ x a i = 0 := fun a i hi => by_contra fun h => hi (hc x a i h)
    have right : ∀ ε, ∀ i ∈ Ground.touched G.supp R, read G R i = turn T ε w i := fun ε i hi => by rw [turn_in (hT ▸ hi), hr i hi]
    have cl : ∀ ε a, claim G S R x a = G.pay (turn T ε w) x a + if c x ∈ T then 0 else |G.φ x a (c x)| * S (c x) - G.φ x a (c x) * turn T ε w (c x) := fun ε a => by
      rw [claim_sub (right ε), hT]; congr 1
      split_ifs with h2
      · exact sum_eq_zero fun i hi => by rw [zero a i fun h3 => mem_compl.1 hi (h3 ▸ h2)]; simp
      · exact sum_eq_single (c x) (fun j _ hj => by rw [zero a j hj]; simp) fun h3 => absurd (mem_compl.2 h2) h3
    have hs : {c x} ∪ T = G.supp x a ∪ Ground.touched G.supp R := by
      by_cases h : c x ∈ T
      · rw [union_eq_right.2 (singleton_subset_iff.2 h), ← hT]
        exact (union_eq_right.2 fun i hi => hc x a i (mem_filter.1 hi).2 ▸ h).symm
      · have h2 := h1 (!a)
        rw [cl (fun _ => false), cl (fun _ => false), ite_eq_right h, ite_eq_right h, pay_eq hc, pay_eq hc] at h2
        have h3 : G.φ x a (c x) ≠ 0 := fun h0 => by
          have h4 : G.φ x (!a) (c x) ≠ 0 := fun h5 => hd x (by cases a <;> simp_all)
          have h5 := mul_pos (abs_pos.2 h4) (hS (c x))
          have h6 : G.base x (!a) = G.base x a := by have := even x; cases a <;> simp [this]
          rw [h0, h6] at h2; simp at h2; linarith
        rw [← hT]; congr 1
        ext i; rw [mem_singleton]
        exact ⟨fun h4 => mem_filter.2 ⟨mem_univ i, h4 ▸ h3⟩, fun h4 => hc x a i (mem_filter.1 h4).2⟩
    refine add_le_add ?_ ?_
    · split_ifs with h
      · refine (av_le fun ε => ?_).trans (av_const (T := T) (w := w) 0).le
        refine Ground.road_le hn _ n x a fun d => ?_
        have h2 := h1 d
        rw [cl ε, cl ε, ite_eq_left h, ite_eq_left h] at h2; linarith
      · exact (first hn hc even hw h n a).le
    · refine (av_le fun ε => ?_).trans (av_const (T := T) (w := w) _).le
      have := due_rule hn hc even hd hS hπ n (G.step (turn T ε w) x a :: R) (nx x) (turn T ε w) (fun i => (turn_abs ε i).trans (hw i)) hs (read_in own R x a (right ε))
      rw [hn]; exact this

/-- **What `law_near` asks for makes the rule Bayes-optimal**: factor 1, not `4 b`; and `b` and `far` aren't needed, only that the acts differ. -/
theorem law_exact (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (hd : ∀ x, G.φ x true (c x) ≠ G.φ x false (c x)) (hS : ∀ i, 0 < S i) (hπ : Greedy G S π) (σ) (n x) (w : k → ℝ) :
    av ∅ (fun w => G.lost w π n ([], x)) w ≤ av ∅ (fun w => G.lost w σ n ([], x)) w :=
  (due_rule hn hc even hd hS hπ n [] x w (fun _ => rfl) rfl fun i hi => absurd hi (notMem_empty i)).trans (due_least hn hc even σ n [] x w fun _ => rfl)

theorem law_best {μ : Measure (k → ℝ)} (hμ : Even μ) (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (even : ∀ x, G.base x true = G.base x false) (hd : ∀ x, G.φ x true (c x) ≠ G.φ x false (c x)) (hS : ∀ i, 0 < S i) (hπ : Greedy G S π) (σ) (n x)
    (h1 : Integrable (fun w => G.lost w π n ([], x)) μ) (h2 : Integrable (fun w => G.lost w σ n ([], x)) μ) : ∫ w, G.lost w π n ([], x) ∂μ ≤ ∫ w, G.lost w σ n ([], x) ∂μ := by
  have i1 : ∀ {F : (k → ℝ) → ℝ}, Integrable F μ → Integrable (av ∅ F) μ := fun {F} hF => (integrable_finsetSum _ fun ε _ => (hμ ε).integrable_comp_of_integrable hF).div_const _
  rw [← mean_av hμ h1, ← mean_av hμ h2]
  exact integral_mono (i1 h1) (i1 h2) fun w => law_exact hn hc even hd hS hπ σ n x w

/-- Whoever acts gives away `4 b S` at most for each place. -/
lemma anyone_most (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hγ : 0 ≤ γ) (hb : ∀ x a i, |G.φ x a i| ≤ b)
    (even : ∀ x, |G.base x true - G.base x false| ≤ (1 - 2 * γ) * (|G.φ x true (c x) - G.φ x false (c x)| * v (c x))) (σ) {w : k → ℝ} (hw : ∀ i, |w i| = v i) :
    ∀ n R x, G.lost w σ n (R, x) ≤ ∑ j ∈ range n, 4 * b * v (c (nx^[j] x))
  | 0, R, x => by simp [Ground.lost_zero]
  | n + 1, R, x => by
    rw [Ground.lost_succ, sum_range_succ', add_comm]
    refine add_le_add ?_ ?_
    · rw [hn]; exact anyone_most hn hc hγ hb even σ hw n _ (nx x)
    · generalize σ n (R, x) = a
      have hv : 0 ≤ v (c x) := hw (c x) ▸ abs_nonneg _
      set δ := |G.φ x true (c x) - G.φ x false (c x)|
      have h0 : 0 ≤ δ * v (c x) := by positivity
      have h1 : δ ≤ 2 * b := (abs_sub _ _).trans (by linarith [hb x true (c x), hb x false (c x)])
      have h2 := abs_le.1 (even x)
      have h3 := mul_le_mul_of_nonneg_right h1 hv
      have h4 : |(G.φ x true (c x) - G.φ x false (c x)) * w (c x)| ≤ δ * v (c x) := by rw [abs_mul, hw]
      have h5 := abs_le.1 h4
      have h6 := mul_nonneg hγ h0
      refine Ground.road_le hn w n x a fun d => ?_
      rw [pay_eq hc, pay_eq hc]
      simp only [Function.iterate_zero, id]
      cases a <;> cases d <;> nlinarith

/-- **On separate forks everyone is near Bayes**: any agent loses at most `4 b / γ` times any other, twice the factor of `forks_near`. -/
theorem anyone (hn : ∀ x a, G.next x a = nx x) (hc : ∀ x a i, G.φ x a i ≠ 0 → i = c x) (hγ : 0 < γ) (hb : ∀ x a i, |G.φ x a i| ≤ b)
    (far : ∀ x, 1 ≤ |G.φ x true (c x) - G.φ x false (c x)|)
    (even : ∀ x, |G.base x true - G.base x false| ≤ (1 - 2 * γ) * (|G.φ x true (c x) - G.φ x false (c x)| * v (c x)))
    (n x) (h : ∀ i j, i < j → j < n → c (nx^[i] x) ≠ c (nx^[j] x)) (π σ) (w : k → ℝ) (hw : ∀ i, |w i| = v i) :
    av ∅ (fun w => G.lost w π n ([], x)) w ≤ 4 * b / γ * av ∅ (fun w => G.lost w σ n ([], x)) w := by
  have hb0 : 0 ≤ b := (abs_nonneg _).trans (hb x true (c x))
  have met_eq : ∀ n x, (∀ i j, i < j → j < n → c (nx^[i] x) ≠ c (nx^[j] x)) → ∑ i ∈ met nx c n x, v i = ∑ j ∈ range n, v (c (nx^[j] x)) := by
    have mem : ∀ n x i, i ∈ met nx c n x → ∃ j < n, i = c (nx^[j] x) := by
      intro n; induction n with
      | zero => exact fun x i hi => absurd hi (notMem_empty i)
      | succ n ih => exact fun x i hi => (mem_union.1 hi).elim (fun h => ⟨0, Nat.succ_pos n, mem_singleton.1 h⟩) fun h => let ⟨j, hn, hj⟩ := ih _ i h; ⟨j + 1, Nat.succ_lt_succ hn, hj⟩
    intro n; induction n with
    | zero => simp [met]
    | succ n ih =>
      intro x h
      have hx : c x ∉ met nx c n (nx x) := fun h1 => let ⟨j, hn, hj⟩ := mem _ _ _ h1; h 0 (j + 1) (Nat.succ_pos j) (Nat.succ_lt_succ hn) hj
      rw [met, sum_union (disjoint_singleton_left.2 hx), sum_singleton, ih (nx x) (fun i j hij hn => h (i + 1) (j + 1) (Nat.succ_lt_succ hij) (Nat.succ_lt_succ hn)), sum_range_succ', add_comm]
      rfl
  have h1 := forks_least hn hc hγ.le far even σ n x w hw
  calc _ ≤ ∑ j ∈ range n, 4 * b * v (c (nx^[j] x)) := (av_le fun ε => anyone_most hn hc hγ.le hb even π (fun i => (turn_abs ε i).trans (hw i)) n [] x).trans (av_const _).le
    _ = 4 * b / γ * (γ * ∑ i ∈ met nx c n x, v i) := by rw [met_eq n x h, ← mul_sum]; field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)
end Road

/-! ### One known act, one unknown -/

section Arm
variable {b : ℝ}

lemma coin_try (h0 : -1 ≤ b) (h1 : b ≤ 1) : tryCost {1, -1} (fun _ => 1 / 2) b = (1 + b) / 2 := by
  rw [tryCost, sum_pair (by norm_num), max_eq_right (by linarith), max_eq_left (by linarith)]; ring
lemma coin_miss (h0 : -1 ≤ b) (h1 : b ≤ 1) : missCost {1, -1} (fun _ => 1 / 2) b = (1 - b) / 2 := by
  rw [missCost, sum_pair (by norm_num), max_eq_left (by linarith), max_eq_right (by linarith)]; ring

/-- **What an act passes by has to count.** One act, sign of `w` unknown. The act that speaks of `w` costs `(1 + b) / 2`, at least 1/2 for each unit; the rule takes it. The other speaks of nothing and costs `(1 - b) / 2`, as little as one likes. -/
theorem silence (h0 : 0 ≤ b) (h1 : b < 1) : 1 / 2 ≤ tryCost {1, -1} (fun _ => 1 / 2) b ∧
    mean {1, -1} (fun _ => 1 / 2) b (index b 1) 1 [] = (1 + b) / 2 ∧ mean {1, -1} (fun _ => 1 / 2) b (index b (-1)) 1 [] = (1 - b) / 2 := by
  have h2 := index_mean (W := {1, -1}) (ρ := fun _ => 1 / 2) (b := b) (q := 1) 0
  have h3 := index_mean (W := {1, -1}) (ρ := fun _ => 1 / 2) (b := b) (q := -1) 0
  rw [ite_eq_left h1.le, coin_try (by linarith) h1.le] at h2
  rw [ite_eq_right (by linarith), coin_miss (by linarith) h1.le] at h3
  refine ⟨by rw [coin_try (by linarith) h1.le]; linarith, h2, by rw [h3]; simp⟩

/-- **`least` counts a miss once.** Whatever is held to be spent (`C`), what for (`u`) and what must be (`must`): if its conditions hold for who never tries, it gives `(1 - b) / 2` at most, for any length. -/
theorem least_short (h0 : -1 ≤ b) (h1 : b ≤ 1) {C : Unit → Bool → Finset Unit} {u : Unit → ℝ}
    (dear : ∀ n w, (∀ i, |w i| = 1) → ∑ i ∈ C () false, u i ≤ av ∅ (fun w => (arm b).gap w n () false) w)
    {must : ℕ → Unit → Finset Unit} (m0 : ∀ x, must 0 x = ∅) (hm : ∀ n x a, must (n + 1) x ⊆ C x a ∪ must n ((arm b).next x a)) (n) : ∑ i ∈ must n (), u i ≤ (1 - b) / 2 := by
  have h2 : ∀ n, must n () ⊆ C () false := by
    intro n; induction n with
    | zero => rw [m0]; exact empty_subset _
    | succ n ih => exact (hm n () false).trans (union_subset subset_rfl ih)
  have h3 : ∑ i ∈ C () false, u i ≤ (1 - b) / 2 := (dear 0 (fun _ => 1) (by simp)).trans (le_of_eq (by
    rw [av_congr (F' := fun w => (1 - b) / 2 + (1 - b) / 2 * w ()) fun ε => ?_, av_add, av_const, av_mul, av_odd (notMem_empty ()), mul_zero, add_zero]
    have e : turn ∅ ε (fun _ : Unit => (1 : ℝ)) = fun _ => turn ∅ ε (fun _ => (1 : ℝ)) () := funext fun _ => rfl
    rw [e, arm_gap]
    rcases abs_eq (zero_le_one (α := ℝ)) |>.1 ((turn_abs (T := ∅) (w := fun _ : Unit => (1 : ℝ)) ε ()).trans abs_one) with h | h <;> rw [h]
    · simp [h1]
    · simp only [Bool.false_eq_true, ite_false]; rw [max_eq_right (by linarith)]; ring))
  rcases (must n ()).eq_empty_or_nonempty with h | ⟨i, hi⟩
  · rw [h, sum_empty]; linarith
  · have e : must n () = C () false := (h2 n).antisymm fun j _ => by cases i; cases j; exact hi
    rw [e]; exact h3

/-- What `Fits` says: to try once and then take the better of the two is worth as much as to stay with `q`. That is how the index of a one-armed bandit with an end is set. -/
theorem is_index {W : Finset ℝ} {ρ : ℝ → ℝ} (h1 : ∑ v ∈ W, ρ v = 1) (n : ℕ) (q : ℝ) : Fits W ρ n q ↔ ∑ v ∈ W, ρ v * (v + n * max v q) = (n + 1) * q := by
  have e1 : tryCost W ρ q - missCost W ρ q = q - ∑ v ∈ W, ρ v * v := by
    rw [tryCost, missCost, ← sum_sub_distrib, show q = ∑ v ∈ W, ρ v * q by rw [← sum_mul, h1, one_mul], ← sum_sub_distrib, ← show q = ∑ v ∈ W, ρ v * q by rw [← sum_mul, h1, one_mul]]
    refine sum_congr rfl fun v _ => ?_
    rcases le_total q v with h | h
    · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring
    · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
  have e2 : ∑ v ∈ W, ρ v * (v + n * max v q) = ∑ v ∈ W, ρ v * v + n * (missCost W ρ q + q) := by
    rw [missCost, show (∑ v ∈ W, ρ v * max (v - q) 0) + q = ∑ v ∈ W, ρ v * max v q by
      nth_rw 2 [show q = ∑ v ∈ W, ρ v * q by rw [← sum_mul, h1, one_mul]]
      rw [← sum_add_distrib]; refine sum_congr rfl fun v _ => ?_
      rcases le_total q v with h | h
      · rw [max_eq_left (by linarith), max_eq_left h]; ring
      · rw [max_eq_right (by linarith), max_eq_right h]; ring, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [Fits, e2]; constructor <;> intro h <;> linarith
end Arm

/-! ### No digits -/

/-- **One sign in the answer is enough.** One weight, all pays multiples of `1 / (8 K)`: the rule still loses more than `K` times what the asker does. -/
theorem one_bit {K : ℕ} (hK : 0 < K) : ∃ lam η ε : ℝ, (∀ w : Fin 1 → ℝ, |w 0| = 1 → ∀ x a, ∃ z : ℤ, (ask 1 lam η ε).pay w x a = z * (1 / (8 * K))) ∧
    ∀ π, Greedy (ask 1 lam η ε) (fun _ => 1) π →
      K * av ∅ (fun w => (ask 1 lam η ε).lost w (asker lam η ε) (1 + 1) ([], 0)) (fun _ => 1) < av ∅ (fun w => (ask 1 lam η ε).lost w π (1 + 1) ([], 0)) fun _ => 1 := by
  have h1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have h0 : (0 : ℝ) < K := by linarith
  have h2 : 1 / (8 * (K : ℝ)) ≤ 1 := by rw [div_le_one (by positivity)]; linarith
  refine ⟨1 / (4 * K), 1 / (8 * K), 1 / (8 * K), fun w hw x a => ?_, fun π hπ => ?_⟩
  · obtain ⟨s, hs⟩ : ∃ s : ℤ, w 0 = s := by
      rcases abs_eq (zero_le_one (α := ℝ)) |>.1 hw with h | h
      exacts [⟨1, by simp [h]⟩, ⟨-1, by simp [h]⟩]
    rcases x with _ | j
    · cases a
      · exact ⟨0, by rw [ask_zero]; simp⟩
      · exact ⟨-2 + s, by rw [ask_zero]; simp [tail, hs]; field_simp; ring⟩
    · rcases j with _ | j
      · cases a
        · exact ⟨-(8 * K * s), by rw [ask_fork]; simp [at', hs]; field_simp⟩
        · exact ⟨8 * K * s, by rw [ask_fork]; simp [at', hs]; field_simp⟩
      · exact ⟨0, by rw [ask_fork]; simp [at']⟩
  have h3 := ask_least (w := fun _ : Fin 1 => (1 : ℝ)) (γ := 1) (ε := 1 / (8 * K)) (η := 1 / (8 * K)) (lam := 1 / (4 * K)) π zero_le_one le_rfl
    (Or.inl (rule_passes hπ (by positivity) (by positivity) h2 (fun _ => zero_le_one) (by
      simp only [univ_unique, sum_singleton, mul_one]
      exact one_div_lt_one_div_of_lt (by positivity) (by linarith))))
  have h4 : av ∅ (fun w => (ask 1 (1 / (4 * K)) (1 / (8 * K)) (1 / (8 * K))).lost w (asker (1 / (4 * K)) (1 / (8 * K)) (1 / (8 * K))) (1 + 1) ([], 0)) (fun _ => 1) ≤ 5 / (8 * K) := by
    rw [← av_const (T := (∅ : Finset (Fin 1))) (w := fun _ => (1 : ℝ)) (5 / (8 * K))]
    refine av_le fun ε' => (asker_most (by positivity) (by positivity) h2 (by positivity)).trans (le_of_eq ?_)
    simp only [turn_abs, abs_one, univ_unique, sum_singleton]
    push_cast; field_simp; norm_num
  simp only [abs_one, univ_unique, sum_singleton, one_mul] at h3
  refine lt_of_lt_of_le ?_ h3
  calc _ ≤ K * (5 / (8 * (K : ℝ))) := mul_le_mul_of_nonneg_left h4 h0.le
    _ = 5 / 8 := by field_simp
    _ < 1 := by norm_num

end Checks
end BayesFactor
end Bamdp

#print axioms Bamdp.BayesFactor.Checks.law_exact
#print axioms Bamdp.BayesFactor.Checks.law_best
#print axioms Bamdp.BayesFactor.Checks.once
#print axioms Bamdp.BayesFactor.Checks.anyone
#print axioms Bamdp.BayesFactor.Checks.silence
#print axioms Bamdp.BayesFactor.Checks.least_short
#print axioms Bamdp.BayesFactor.Checks.is_index
#print axioms Bamdp.BayesFactor.Checks.one_bit
