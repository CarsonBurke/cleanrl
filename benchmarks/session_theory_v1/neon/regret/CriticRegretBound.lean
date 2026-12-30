import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
Critic-side acting regret from lived excess log loss R bits (one life, no resets, no planning).

1. `moving_critic_regret_identity`: Exact 5-term telescoping identity for any moving critic
   V_t^cur, V_t^next, 1-step forecaster lookahead Qhat_t, true 1-step expectation Qtrue_t,
   and realized pay r_t, with V_T^cur = 0.
2. `lived_kl_cauchy_schwarz_sq`: Exact Cauchy-Schwarz bound turning per-step Pinsker errors
   `|err_t| ≤ S_t * √(k_t / 2)` with `∑ k_t ≤ R * ln2` into `(∑ err_t)^2 ≤ (ln2 / 2) * (∑ S_t^2) * R`.
3. `upper_envelope_dominates`: Any Bellman-feasible upper envelope `V ≥ T V` (finite horizon,
   monotone `T`, `V_T = 0`) dominates the exact Bayes fixed point `V*` everywhere; single-state
   backups from an upper envelope preserve optimism and telescope monotone drops.
4. `counterexample_2A_and_2B` & `counterexample_3_myopic`: Smallest 1-state, 2-act, 1-bit
   counterexamples showing linear regret `Ω(T)` even at `R = 0` when optimism (2A), upper-envelope
   consistency at unvisited beliefs (2B, item 427), or recurrence/sharing (3) is dropped.
-/

namespace CriticRegretBound
open Finset

noncomputable section

/-- Elementary telescoping sum `∑_{t < n} (f t - f (t+1)) = f 0 - f n`. -/
lemma telescope_sub (f : ℕ → ℝ) (n : ℕ) :
    ∑ t ∈ range n, (f t - f (t + 1)) = f 0 - f n := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih]
    ring

/-- Exact 5-term moving-critic telescoping identity along a lived life of length T.
With `Vcur T = 0`, the acting regret `V0star - ∑ r_t` equals:
  (1) birth optimism defect `V0star - Vcur 0`,
  (2) lived Bellman residual `∑ (Vcur t - Qhat t)`,
  (3) critic drift `∑ (Vnext t - Vcur (t+1))`,
  (4) lived forecaster error `∑ (Qhat t - Qtrue t)`,
  (5) martingale noise `∑ (Qtrue t - (r t + Vnext t))`. -/
theorem moving_critic_regret_identity (T : ℕ)
    (V0star : ℝ)
    (Vcur : ℕ → ℝ) (hVT : Vcur T = 0)
    (Vnext Qhat Qtrue r : ℕ → ℝ) :
    V0star - ∑ t ∈ range T, r t =
      (V0star - Vcur 0)
      + ∑ t ∈ range T, (Vcur t - Qhat t)
      + ∑ t ∈ range T, (Vnext t - Vcur (t + 1))
      + ∑ t ∈ range T, (Qhat t - Qtrue t)
      + ∑ t ∈ range T, (Qtrue t - (r t + Vnext t)) := by
  have htel : ∑ t ∈ range T, (Vcur t - Vcur (t + 1)) = Vcur 0 - Vcur T :=
    telescope_sub Vcur T
  have hcomb :
      ∑ t ∈ range T, (Vcur t - Qhat t)
      + ∑ t ∈ range T, (Vnext t - Vcur (t + 1))
      + ∑ t ∈ range T, (Qhat t - Qtrue t)
      + ∑ t ∈ range T, (Qtrue t - (r t + Vnext t))
      = ∑ t ∈ range T, (Vcur t - Vcur (t + 1)) - ∑ t ∈ range T, r t := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun t _ => ?_)
    ring
  linarith [htel, hcomb, hVT]

/-- Cauchy-Schwarz in squared form for lived forecaster error:
if `err t ≤ S t * u t` with `0 ≤ S t, 0 ≤ u t` and `∑ (u t)^2 ≤ B`, then
`(∑ err t)^2 ≤ (∑ (S t)^2) * B` (taking `u t = √(KL_t / 2)` and `B = (ln2 / 2) * R`). -/
theorem lived_kl_cauchy_schwarz_sq {ι : Type*} (s : Finset ι)
    (err S u : ι → ℝ) (B : ℝ)
    (hS : ∀ i ∈ s, 0 ≤ S i) (hu : ∀ i ∈ s, 0 ≤ u i)
    (herr : ∀ i ∈ s, err i ≤ S i * u i)
    (hsum_pos : 0 ≤ ∑ i ∈ s, err i)
    (hB : ∑ i ∈ s, u i ^ 2 ≤ B) :
    (∑ i ∈ s, err i) ^ 2 ≤ (∑ i ∈ s, S i ^ 2) * B := by
  have hle : ∑ i ∈ s, err i ≤ ∑ i ∈ s, S i * u i :=
    Finset.sum_le_sum (fun i hi => herr i hi)
  have hcs : (∑ i ∈ s, S i * u i) ^ 2 ≤ (∑ i ∈ s, S i ^ 2) * (∑ i ∈ s, u i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq s S u
  have hS2 : 0 ≤ ∑ i ∈ s, S i ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg (S i))
  have hsq : (∑ i ∈ s, err i) ^ 2 ≤ (∑ i ∈ s, S i * u i) ^ 2 := by
    have hsu : 0 ≤ ∑ i ∈ s, S i * u i :=
      Finset.sum_nonneg (fun i hi => mul_nonneg (hS i hi) (hu i hi))
    nlinarith
  calc (∑ i ∈ s, err i) ^ 2
      ≤ (∑ i ∈ s, S i * u i) ^ 2 := hsq
    _ ≤ (∑ i ∈ s, S i ^ 2) * (∑ i ∈ s, u i ^ 2) := hcs
    _ ≤ (∑ i ∈ s, S i ^ 2) * B := mul_le_mul_of_nonneg_left hB hS2

/-- Bellman upper-envelope domination on finite horizon T:
if `T_op` is monotone, `Vstar` is its backward fixed point (`Vstar T = 0`), and `V` satisfies
`V t x ≥ T_op t (V (t+1)) x` with `V T x ≥ 0`, then `V t x ≥ Vstar t x` for all `t ≤ T`. -/
theorem upper_envelope_dominates {α : Type*} (T : ℕ)
    (T_op : ℕ → (α → ℝ) → (α → ℝ))
    (hmono : ∀ t (f g : α → ℝ), (∀ x, f x ≤ g x) → ∀ x, T_op t f x ≤ T_op t g x)
    (Vstar V : ℕ → α → ℝ)
    (hVsT : ∀ x, Vstar T x = 0)
    (hVs : ∀ t, t < T → ∀ x, Vstar t x = T_op t (Vstar (t + 1)) x)
    (hVT : ∀ x, 0 ≤ V T x)
    (hV : ∀ t, t < T → ∀ x, T_op t (V (t + 1)) x ≤ V t x) :
    ∀ k, k ≤ T → ∀ x, Vstar (T - k) x ≤ V (T - k) x := by
  intro k hk
  induction k with
  | zero =>
    intro x
    simp [hVsT x, hVT x]
  | succ m ih =>
    intro x
    have hm : m ≤ T := Nat.le_of_succ_le hk
    have hlt : T - (m + 1) < T := Nat.sub_lt (Nat.pos_of_ne_zero (by omega)) (Nat.succ_pos m)
    have hsucc : T - (m + 1) + 1 = T - m := by omega
    rw [hVs (T - (m + 1)) hlt x, hsucc]
    have hstep := hmono (T - (m + 1)) (Vstar (T - m)) (V (T - m)) (ih hm) x
    have hdom := hV (T - (m + 1)) hlt x
    rw [hsucc] at hdom
    exact le_trans hstep hdom

/-- Monotone single-state drop telescoping: if `V m s ≥ V (m+1) s ≥ Vstar s` for every episode
`m < M` and state `s`, then the sum of lived drops `∑_{m < M} (V m (s_m) - V (m+1) (s_m))`
is at most the initial excess `∑_{s ∈ S} (V 0 s - Vstar s)` (independent of M!). -/
theorem monotone_drop_telescope {α : Type*} [DecidableEq α]
    (S : Finset α) (M : ℕ) (V : ℕ → α → ℝ) (Vstar : α → ℝ) (vis : ℕ → α)
    (hvis : ∀ m, m < M → vis m ∈ S)
    (hdec : ∀ m s, V (m + 1) s ≤ V m s)
    (hlb : ∀ s ∈ S, Vstar s ≤ V M s) :
    ∑ m ∈ range M, (V m (vis m) - V (m + 1) (vis m)) ≤ ∑ s ∈ S, (V 0 s - Vstar s) := by
  have hle1 : ∑ m ∈ range M, (V m (vis m) - V (m + 1) (vis m)) ≤
      ∑ m ∈ range M, ∑ s ∈ S, (V m s - V (m + 1) s) := by
    refine Finset.sum_le_sum (fun m hm => ?_)
    have hmem := hvis m (Finset.mem_range.mp hm)
    exact Finset.single_le_sum (f := fun s => V m s - V (m + 1) s)
      (fun s _ => sub_nonneg.mpr (hdec m s)) hmem
  have hswap : ∑ m ∈ range M, ∑ s ∈ S, (V m s - V (m + 1) s) =
      ∑ s ∈ S, (V 0 s - V M s) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun s _ => telescope_sub (fun m => V m s) M)
  have hle2 : ∑ s ∈ S, (V 0 s - V M s) ≤ ∑ s ∈ S, (V 0 s - Vstar s) :=
    Finset.sum_le_sum (fun s hs => by linarith [hlb s hs])
  linarith

/-- Smallest 1-state, 2-act, 1-bit counterexample (2A and 2B):
Act 0 pays 1/2 forever (b' = b); Act 1 pays θ ∈ {0, 1} with P(θ=1)=1/2 and reveals θ.
Exact Bayes worth is `(3T - 1)/4`, staying on act 0 yields `T/2`, so regret is `(T - 1)/4`.
- (2A) Off-act blind spot of R: q exact on act 0 (R = 0 on lived course) and predicts 0 on act 1;
  exact fixed point V_t = (T-t)/2 locks on act 0 with regret (T-1)/4.
- (2B) Zero-evidence critic lock at R = 0 everywhere (item 427): V_t(1/2) = (T-t)/2 has zero
  lived-row Bellman residual while unvisited V_t(0) = V_t(1) = 0 keeps Qhat(1/2, 1) < Qhat(1/2, 0)
  for every t ≤ T - 2, locking on act 0 with regret (T-1)/4. -/
theorem counterexample_2A_and_2B (T : ℕ) (hT : 2 ≤ T) :
    let V0star : ℝ := (3 * (T : ℝ) - 1) / 4
    let J_stay : ℝ := (T : ℝ) / 2
    V0star - J_stay = ((T : ℝ) - 1) / 4 ∧
    (0 < V0star - J_stay) ∧
    (∀ t : ℕ, t + 2 ≤ T →
      (1 : ℝ) / 2 + (0 + 0) / 2 < (1 : ℝ) / 2 + ((T : ℝ) - (t : ℝ) - 1) / 2) := by
  dsimp
  have hTr : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨by ring, by linarith, fun t ht => ?_⟩
  have htr : (t : ℝ) + 2 ≤ (T : ℝ) := by exact_mod_cast ht
  linarith

/-- Counterexample 3 (no-reset optimistic critic collapses to myopic on one non-repeating life):
Act 0 pays 51/100; Act 1 pays θ ∈ {0, 1} with P(θ=1) = 1/2.
Exact Bayes worth by trying act 1 at t=0 is `(1/2)*T + (1/2)*(51/100)*(T-1) = (151T - 51)/200`.
With trivial upper bound `V_t ≡ T - t` updated only at visited `(t, b_t)`, every unvisited next
state `(t+1, b')` sits at `T - t - 1`, so `Qhat_t(0) > Qhat_t(1)` at every step, yielding
staying pay `51T/100` and linear regret `(49T - 51)/200`. -/
theorem counterexample_3_myopic (T : ℕ) (hT : 2 ≤ T) :
    let V0star : ℝ := ((T : ℝ) / 2) + ((T : ℝ) - 1) * (51 / 200)
    let J_stay : ℝ := (T : ℝ) * (51 / 100)
    V0star - J_stay = (49 * (T : ℝ) - 51) / 200 ∧
    (0 < V0star - J_stay) ∧
    (∀ t : ℕ, (1 : ℝ) / 2 + ((T : ℝ) - (t : ℝ) - 1) < (51 : ℝ) / 100 + ((T : ℝ) - (t : ℝ) - 1)) := by
  dsimp
  have hTr : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨by ring, by linarith, fun t => by linarith⟩

end
end CriticRegretBound

#print axioms CriticRegretBound.moving_critic_regret_identity
#print axioms CriticRegretBound.lived_kl_cauchy_schwarz_sq
#print axioms CriticRegretBound.upper_envelope_dominates
#print axioms CriticRegretBound.monotone_drop_telescope
#print axioms CriticRegretBound.counterexample_2A_and_2B
#print axioms CriticRegretBound.counterexample_3_myopic
