import BamdpBeliefOnlyRate
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Follow one campaign for a whole block of episodes

Draw a length, follow the best plan for that many episodes to its end, then draw again. The chance of a length is its share divided by the least expected loss over that many episodes.

* `blocks_scale_free`: the shares are the scale-free law, density `1 / x`, up to twice a bound `L` on the life. For every prior and every life of `N ≤ L` episodes the rule loses at most `2 (1 + log₂ L)` times what any agent loses.
  There is no grid and no share to choose. `scale_free_best`: no other law gives a smaller bound here.
* `blocks_free`: no bound on the life. Then `1 / x` has no finite total and the law `P (length ≥ x) = 1 / (1 + log₂ x)` takes its place, with factor `2 (1 + log₂ N)(2 + log₂ N)`.
* `doubling_any`: no draw and no bound. Plan for as many episodes as have been lived, plus one: blocks of 1, 2, 4, ... episodes, each from the belief held by then. The factor is `⌊log₂ N⌋ + 1`.
* `blocks_ratio`: any shares `v`, and plans within a factor `C` of the best of a set of plans: `C (∑ v h)⁻¹` times the least loss of the set over `M` episodes, the sum being over the lengths from `N` to `M`. A grid `2 ^ k` is one
  choice of `v`. The proof does not need it.

Proof. The least loss over `M` episodes does not rise on average, whatever is played, since what is learned can be ignored (`least_fall`). A block of `N` episodes or more is the last one, so the lengths from `N` to `M` are paid for
once, and by the draw they are the fixed part `∑ v h` of all that is spent. The life ending in mid block does no harm: a block counts in full, which is only more.

What it does not say.
* The plans are best plans for `h` episodes, not campaigns at a discount, and they still have to be computed.
* The rule remembers what is left of its block, and doubling remembers the number of blocks, so neither depends on the belief alone.
* An agent that knows `N` needs none of this: the best plan for the episodes that are left is the optimum.
* A factor of this size says little when never learning is within it too.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target
section Blocks
variable {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J]

/-- Loss over `n` more episodes of a rule that plays blocks. `r` episodes of the present block are left, to be played by `f`, which reads what the block has shown. When `r = 0` a new block starts: length `h + 1` with chance
`d j ν h`, where `ν` is the belief and `j` the number of blocks begun, and plan `g ν h`. -/
noncomputable def run (G : World Θ J Y Pl) (d : ℕ → Measure Θ → ℕ → ℝ≥0∞) (g : Measure Θ → ℕ → Hist J Y → Pl) (μ : Measure Θ) : ℕ → ℕ → ℕ → (Hist J Y → Pl) → Hist J Y → Θ → ℝ≥0∞
  | 0, _, _, _, _, _ => 0
  | n + 1, j, 0, _, H, θ => ∑' h, d j (G.belief μ H) h * (G.cost (g (G.belief μ H) h []) θ +
      ∫⁻ u, run G d g μ n (j + 1) h (fun K => g (G.belief μ H) h ((G.tree (g (G.belief μ H) h [])).seen u :: K)) (H ++ [(G.tree (g (G.belief μ H) h [])).seen u]) θ ∂G.draw θ)
  | n + 1, j, r + 1, f, H, θ => G.cost (f []) θ + ∫⁻ u, run G d g μ n j r (fun K => f ((G.tree (f [])).seen u :: K)) (H ++ [(G.tree (f [])).seen u]) θ ∂G.draw θ

/-- Least expected loss over `n` episodes among the agents `𝒢`. -/
noncomputable def low (G : World Θ J Y Pl) (𝒢 : Set (Hist J Y → Pl)) (n : ℕ) (ν : Measure Θ) : ℝ≥0∞ := ⨅ g ∈ 𝒢, bill G ν g n

variable [Fintype Pl] {G : World Θ J Y Pl} {d : ℕ → Measure Θ → ℕ → ℝ≥0∞} {g : Measure Θ → ℕ → Hist J Y → Pl} {𝒢 : Set (Hist J Y → Pl)}

lemma meas_run (μ : Measure Θ) : ∀ n j r f H, Measurable (run G d g μ n j r f H)
  | 0, _, _, _, _ => measurable_const
  | n + 1, j, 0, _, H => Measurable.tsum fun h => ((G.cost_meas _).add (meas_draw fun _ => meas_run μ n _ _ _ _)).const_mul _
  | n + 1, j, r + 1, f, H => (G.cost_meas _).add (meas_draw fun _ => meas_run μ n _ _ _ _)

lemma run_restart (μ : Measure Θ) [IsProbabilityMeasure μ] {H₀ : Hist J Y} (h0 : mass G μ H₀ ≠ 0) (θ : Θ) : ∀ n j r f H, run G d g μ n j r f (H₀ ++ H) θ = run G d g (G.belief μ H₀) n j r f H θ
  | 0, _, _, _, _ => rfl
  | n + 1, j, 0, _, H => by
    simp only [run, belief_append μ h0, List.append_assoc]
    exact tsum_congr fun h => by congr 2; exact lintegral_congr fun u => run_restart μ h0 θ n _ _ _ _
  | n + 1, j, r + 1, f, H => by
    simp only [run, List.append_assoc]
    congr 1; exact lintegral_congr fun u => run_restart μ h0 θ n _ _ _ _

lemma plain_shift (h : Hist J Y → Pl) (o : J → Option Y) (θ : Θ) : ∀ n H, plain G h n (o :: H) θ = plain G (fun H => h (o :: H)) n H θ
  | 0, _ => rfl
  | n + 1, H => by
    rw [plain_succ, plain_succ]; congr 1
    exact lintegral_congr fun u => plain_shift h o θ n _

/-- What is learned for nothing does no harm. -/
lemma least_fall (n : ℕ) (ν : Measure Θ) [IsProbabilityMeasure ν] (σ : Pl) : after G (low G 𝒢 n) ν σ ≤ low G 𝒢 n ν := by
  refine le_iInf₂ fun g hg => ?_
  refine (tower (G := G) ν σ (f := fun o _ => low G 𝒢 n (G.belief ν [o])) (g := fun _ => plain G g n []) (fun _ => measurable_const) (fun _ => meas_plain g _ _) fun o h0 => ?_).trans (le_of_eq ?_)
  · have := belief_prob h0
    rw [lintegral_const, measure_univ, mul_one]; exact iInf₂_le g hg
  · exact lintegral_congr fun θ => by rw [lintegral_const, measure_univ, mul_one]

lemma after_mul (c : ℝ≥0∞) (F : Measure Θ → ℝ≥0∞) (ν : Measure Θ) (σ : Pl) : after G (fun ν => c * F ν) ν σ = c * after G F ν σ := by
  rw [after, after, ← lintegral_const_mul _ (meas_draw (G := G) (f := fun u _ => F (G.belief ν [(G.tree σ).seen u])) fun u => measurable_const)]
  exact lintegral_congr fun θ => lintegral_const_mul _ Measurable.of_discrete

/-- The rest of a block costs what its plan costs. If life goes on after it, a bound `Φ` for a fresh start that does not rise on average is added. -/
lemma run_block (Φ : Measure Θ → ℝ≥0∞) (hΦ : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] σ, after G Φ ν σ ≤ Φ ν) (j : ℕ) :
    ∀ (r n : ℕ) (_ : r < n → ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] f, ∫⁻ θ, run G d g ν (n - r) j 0 f [] θ ∂ν ≤ Φ ν) (f : Hist J Y → Pl) (μ : Measure Θ) [IsProbabilityMeasure μ],
      ∫⁻ θ, run G d g μ n j r f [] θ ∂μ ≤ bill G μ f r + Φ μ := by
  intro r
  induction r with
  | zero =>
    intro n h f μ _
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [run]
    · exact (h hn μ f).trans le_add_self
  | succ r ih =>
    intro n h f μ _
    obtain _ | n := n
    · simp [run]
    have h' : r < n → ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] f, ∫⁻ θ, run G d g ν (n - r) j 0 f [] θ ∂ν ≤ Φ ν := fun hn ν _ f => by
      have := h (by omega) ν f; rwa [Nat.add_sub_add_right] at this
    simp only [run, List.nil_append]
    rw [lintegral_add_left (G.cost_meas _)]
    have t := tower (G := G) μ (f []) (f := fun o => run G d g μ n j r (fun K => f (o :: K)) [o]) (g := fun o θ => plain G (fun K => f (o :: K)) r [] θ + Φ (G.belief μ [o]))
      (fun o => meas_run μ _ _ _ _ _) (fun o => (meas_plain _ _ _).add_const _) fun o h0 => ?_
    · refine (add_le_add le_rfl t).trans ?_
      have e : ∀ θ, ∫⁻ u, (plain G (fun K => f ((G.tree (f [])).seen u :: K)) r [] θ + Φ (G.belief μ [(G.tree (f [])).seen u])) ∂G.draw θ
          = ∫⁻ u, plain G (fun K => f ((G.tree (f [])).seen u :: K)) r [] θ ∂G.draw θ + ∫⁻ u, Φ (G.belief μ [(G.tree (f [])).seen u]) ∂G.draw θ := fun θ => lintegral_add_left Measurable.of_discrete _
      simp only [e]
      rw [lintegral_add_left (meas_draw fun u => meas_plain _ _ _), ← add_assoc, ← lintegral_add_left (G.cost_meas _)]
      refine add_le_add (le_of_eq (lintegral_congr fun θ => ?_)) (hΦ μ (f []))
      rw [plain_succ]; congr 1
      exact lintegral_congr fun u => by rw [List.nil_append, plain_shift]
    · have := belief_prob h0
      rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
      calc _ = ∫⁻ θ, run G d g (G.belief μ [o]) n j r (fun K => f (o :: K)) [] θ ∂G.belief μ [o] := lintegral_congr fun θ => by rw [← run_restart μ h0 θ n, List.append_nil]
        _ ≤ _ := ih n h' _ _

/-- A new block: the average over its length. -/
lemma run_fresh (n j : ℕ) (f : Hist J Y → Pl) (μ : Measure Θ) [IsProbabilityMeasure μ] :
    ∫⁻ θ, run G d g μ (n + 1) j 0 f [] θ ∂μ = ∑' h, d j μ h * ∫⁻ θ, run G d g μ (n + 1) (j + 1) (h + 1) (g μ h) [] θ ∂μ := by
  simp only [run, belief_nil]
  have m : ∀ h, Measurable fun θ => G.cost (g μ h []) θ + ∫⁻ u, run G d g μ n (j + 1) h (fun K => g μ h ((G.tree (g μ h [])).seen u :: K)) ([] ++ [(G.tree (g μ h [])).seen u]) θ ∂G.draw θ :=
    fun h => (G.cost_meas _).add (meas_draw fun _ => meas_run μ n _ _ _ _)
  rw [lintegral_tsum fun h => ((m h).const_mul _).aemeasurable]
  exact tsum_congr fun h => lintegral_const_mul _ (m h)

/-- The price of a block of `h + 1` episodes: what its plan is expected to lose in all of it. -/
noncomputable def blockPrice (G : World Θ J Y Pl) (g : Measure Θ → ℕ → Hist J Y → Pl) (ν : Measure Θ) (h : ℕ) : ℝ≥0∞ := bill G ν (g ν h) (h + 1)

/-- The chance of each length: share by price, or a length that loses nothing if there is one. -/
noncomputable def chance (G : World Θ J Y Pl) (g : Measure Θ → ℕ → Hist J Y → Pl) (v : ℕ → ℝ≥0∞) (ν : Measure Θ) (h : ℕ) : ℝ≥0∞ :=
  if z : ∃ i, blockPrice G g ν i = 0 then if h = Classical.choose z then 1 else 0 else v h * (blockPrice G g ν h)⁻¹ * (∑' i, v i * (blockPrice G g ν i)⁻¹)⁻¹

lemma low_mono {m n : ℕ} (h : m ≤ n) (ν : Measure Θ) : low G 𝒢 m ν ≤ low G 𝒢 n ν := iInf₂_mono fun g _ => bill_mono g h

lemma bill_le {B : ℝ≥0∞} (hc : ∀ σ θ, G.cost σ θ ≤ B) (ν : Measure Θ) [IsProbabilityMeasure ν] (h : Hist J Y → Pl) (n : ℕ) : bill G ν h n ≤ n * B := by
  have : ∀ n H θ, plain G h n H θ ≤ n * B := fun n => by
    induction n with
    | zero => intro H θ; simp [plain, World.loss, World.total]
    | succ n ih =>
      intro H θ; rw [plain_succ]
      refine (add_le_add (hc _ _) (lintegral_mono fun u => ih _ θ)).trans (le_of_eq ?_)
      rw [lintegral_const, measure_univ, mul_one]; push_cast; ring
  refine (lintegral_mono fun θ => this n [] θ).trans (le_of_eq ?_)
  rw [lintegral_const, measure_univ, mul_one]

/-- The total weight of the draw is a positive number, so the chances add up to 1. -/
lemma total_ok {B C : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {v : ℕ → ℝ≥0∞} (hv : ∑' h, v h = 1) (ν : Measure Θ) [IsProbabilityMeasure ν]
    (hg : ∀ h, g ν h ∈ 𝒢 ∧ blockPrice G g ν h ≤ C * low G 𝒢 (h + 1) ν) (z : ¬ ∃ i, blockPrice G g ν i = 0) :
    (∑' i, v i * (blockPrice G g ν i)⁻¹) ≠ 0 ∧ (∑' i, v i * (blockPrice G g ν i)⁻¹) ≠ ∞ ∧ low G 𝒢 1 ν ≠ 0 := by
  have pt : ∀ h, blockPrice G g ν h ≠ ∞ := fun h => ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hB) (bill_le hc ν _ _)
  have l0 : low G 𝒢 1 ν ≠ 0 := fun h => z ⟨0, le_antisymm ((hg 0).2.trans (by rw [zero_add, h, mul_zero])) zero_le⟩
  refine ⟨fun h => ?_, ?_, l0⟩
  · rw [ENNReal.tsum_eq_zero] at h
    have : ∀ i, v i = 0 := fun i => (mul_eq_zero.1 (h i)).resolve_right (ENNReal.inv_ne_zero.2 (pt i))
    simp [this] at hv
  · refine ne_top_of_le_ne_top (ENNReal.inv_ne_top.2 l0) ?_
    calc _ ≤ ∑' i, v i * (low G 𝒢 1 ν)⁻¹ := ENNReal.tsum_le_tsum fun i => mul_le_mul_right (ENNReal.inv_le_inv.2 ((low_mono (by omega) ν).trans (iInf₂_le _ (hg i).1))) _
      _ = _ := by rw [ENNReal.tsum_mul_right, hv, one_mul]

theorem chance_sum {B C : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {v : ℕ → ℝ≥0∞} (hv : ∑' h, v h = 1) (ν : Measure Θ) [IsProbabilityMeasure ν]
    (hg : ∀ h, g ν h ∈ 𝒢 ∧ blockPrice G g ν h ≤ C * low G 𝒢 (h + 1) ν) : ∑' h, chance G g v ν h = 1 := by
  by_cases z : ∃ i, blockPrice G g ν i = 0
  · simp only [chance, dif_pos z, tsum_ite_eq]
  · simp only [chance, dif_neg z]
    obtain ⟨h1, h2, -⟩ := total_ok hB hc hv ν hg z
    rw [ENNReal.tsum_mul_right, ENNReal.mul_inv_cancel h1 h2]

/-- **Blocks.** The factor is one over the share of the lengths from `N` to `M`. -/
theorem blocks_ratio {B C : ℝ≥0∞} (hB : B ≠ ∞) (hC : C ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {v : ℕ → ℝ≥0∞} (hv : ∑' h, v h = 1)
    (hg : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] h, g ν h ∈ 𝒢 ∧ blockPrice G g ν h ≤ C * low G 𝒢 (h + 1) ν) (N M : ℕ) (A : Finset ℕ) (hA : ∀ h ∈ A, N ≤ h + 1 ∧ h + 1 ≤ M) (hW : ∑ h ∈ A, v h ≠ 0)
    (μ : Measure Θ) [IsProbabilityMeasure μ] (f : Hist J Y → Pl) :
    ∫⁻ θ, run G (fun _ => chance G g v) g μ N 0 0 f [] θ ∂μ ≤ (∑ h ∈ A, v h)⁻¹ * (C * low G 𝒢 M μ) := by
  set W := ∑ h ∈ A, v h with hWdef
  have hWt : W ≠ ∞ := ne_top_of_le_ne_top ENNReal.one_ne_top (hv ▸ ENNReal.sum_le_tsum A)
  set Φ : Measure Θ → ℝ≥0∞ := fun ν => (W⁻¹ * C) * low G 𝒢 M ν with hΦ
  have fall : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] σ, after G Φ ν σ ≤ Φ ν := fun ν _ σ => by rw [hΦ, after_mul]; exact mul_le_mul_right (least_fall M ν σ) _
  suffices ∀ n ≤ N, ∀ (j : ℕ) (ν : Measure Θ) [IsProbabilityMeasure ν] f, ∫⁻ θ, run G (fun _ => chance G g v) g ν n j 0 f [] θ ∂ν ≤ Φ ν by
    exact (this N le_rfl 0 μ f).trans (le_of_eq (mul_assoc _ _ _))
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn j ν _ f
    obtain _ | n := n
    · simp [run]
    rw [run_fresh]
    -- a block costs its price, and what follows only if life goes on
    have one : ∀ h, ∫⁻ θ, run G (fun _ => chance G g v) g ν (n + 1) (j + 1) (h + 1) (g ν h) [] θ ∂ν ≤ blockPrice G g ν h + if h ∈ A then 0 else Φ ν := fun h => by
      split_ifs with hh
      · exact run_block (fun _ => 0) (fun _ _ _ => by simp [after]) (j + 1) (h + 1) (n + 1) (fun h' => absurd h' (by have := (hA h hh).1; omega)) _ ν
      · exact run_block Φ fall (j + 1) (h + 1) (n + 1) (fun h' ν _ f => ih _ (by omega) (by omega) _ ν f) _ ν
    refine (ENNReal.tsum_le_tsum fun h => mul_le_mul_right (one h) _).trans ?_
    by_cases z : ∃ i, blockPrice G g ν i = 0
    · simp only [chance, dif_pos z, ite_mul, one_mul, zero_mul, tsum_ite_eq]
      rw [Classical.choose_spec z, zero_add]; split_ifs
      · exact zero_le
      · exact le_rfl
    obtain ⟨z1, z2, l1⟩ := total_ok hB hc hv ν (hg ν) z
    have hsum := chance_sum hB hc hv ν (hg ν)
    set Z := ∑' i, v i * (blockPrice G g ν i)⁻¹ with hZ
    have p0 : ∀ h, blockPrice G g ν h ≠ 0 := fun h h' => z ⟨h, h'⟩
    have pt : ∀ h, blockPrice G g ν h ≠ ∞ := fun h => ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hB) (bill_le hc ν _ _)
    have o : ∀ h, chance G g v ν h = v h * (blockPrice G g ν h)⁻¹ * Z⁻¹ := fun h => by rw [chance, dif_neg z]
    -- all lengths together cost `Z⁻¹` per draw
    have e1 : ∑' h, chance G g v ν h * blockPrice G g ν h = Z⁻¹ := by
      calc _ = ∑' h, v h * Z⁻¹ := tsum_congr fun h => by rw [o, mul_right_comm, mul_assoc (v h), ENNReal.inv_mul_cancel (p0 h) (pt h), mul_one]
        _ = _ := by rw [ENNReal.tsum_mul_right, hv, one_mul]
    -- which the chance of a last block makes up for
    have e2 : Z⁻¹ ≤ (∑ h ∈ A, chance G g v ν h) * Φ ν := by
      have hA' : A.Nonempty := Finset.nonempty_of_ne_empty fun h => hW (by rw [hWdef, h, Finset.sum_empty])
      obtain ⟨a, ha⟩ := hA'
      set L := C * low G 𝒢 M ν with hL
      have hle : ∀ h ∈ A, blockPrice G g ν h ≤ L := fun h hh => (hg ν h).2.trans (mul_le_mul_right (low_mono (hA h hh).2 ν) _)
      have L0 : L ≠ 0 := fun h => p0 a (le_antisymm (h ▸ hle a ha) zero_le)
      have Lt : L ≠ ∞ := ENNReal.mul_ne_top hC (ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top M) hB) ((iInf₂_le _ (hg ν 0).1).trans (bill_le hc ν _ _)))
      calc Z⁻¹ = (∑ h ∈ A, v h * L⁻¹ * Z⁻¹) * (W⁻¹ * L) := by
            rw [← Finset.sum_mul, ← Finset.sum_mul, ← hWdef]
            calc Z⁻¹ = (W * W⁻¹) * (L⁻¹ * L) * Z⁻¹ := by rw [ENNReal.mul_inv_cancel hW hWt, ENNReal.inv_mul_cancel L0 Lt, one_mul, one_mul]
              _ = _ := by ring
        _ ≤ _ := by
            rw [show Φ ν = W⁻¹ * L from mul_assoc _ _ _]
            refine mul_le_mul_left (Finset.sum_le_sum fun h hh => ?_) _
            rw [o]; exact mul_le_mul_left (mul_le_mul_right (ENNReal.inv_le_inv.2 (hle h hh)) _) _
    calc ∑' h, chance G g v ν h * (blockPrice G g ν h + if h ∈ A then 0 else Φ ν)
        = Z⁻¹ + ∑' h, chance G g v ν h * (if h ∈ A then 0 else Φ ν) := by simp only [mul_add]; rw [ENNReal.tsum_add, e1]
      _ ≤ ∑' h, (if h ∈ A then chance G g v ν h * Φ ν else 0) + ∑' h, chance G g v ν h * (if h ∈ A then 0 else Φ ν) := by
          refine add_le_add (e2.trans (le_of_eq ?_)) le_rfl
          rw [tsum_eq_sum (s := A) fun h hh => if_neg hh, Finset.sum_mul]; exact Finset.sum_congr rfl fun h hh => (if_pos hh).symm
      _ = ∑' h, chance G g v ν h * Φ ν := by
          rw [← ENNReal.tsum_add]; exact tsum_congr fun h => by split_ifs <;> simp
      _ = Φ ν := by rw [ENNReal.tsum_mul_right, hsum, one_mul]

/-- **Doubling.** Blocks of 1, 2, 4, ... episodes, no draw. -/
theorem doubling_ratio {C : ℝ≥0∞} (hg : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] h, g ν h ∈ 𝒢 ∧ blockPrice G g ν h ≤ C * low G 𝒢 (h + 1) ν) (N : ℕ) (μ : Measure Θ) [IsProbabilityMeasure μ] (f : Hist J Y → Pl) :
    ∫⁻ θ, run G (fun j _ h => if h = 2 ^ j - 1 then 1 else 0) g μ N 0 0 f [] θ ∂μ ≤ (Nat.log 2 N + 1 : ℕ) * (C * low G 𝒢 N μ) := by
  suffices ∀ n j, n + 2 ^ j ≤ N + 1 → ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] f, ∫⁻ θ, run G (fun j _ h => if h = 2 ^ j - 1 then 1 else 0) g ν n j 0 f [] θ ∂ν ≤ (Nat.log 2 N + 1 - j : ℕ) * (C * low G 𝒢 N ν) from
    this N 0 (by simp) μ f
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro j hj ν _ f
    obtain _ | n := n
    · simp [run]
    have h1 : 1 ≤ 2 ^ j := Nat.one_le_two_pow
    have h2 : j ≤ Nat.log 2 N := Nat.le_log_of_pow_le (by norm_num) (by omega)
    have h3 : 2 ^ j - 1 + 1 ≤ N := by omega
    rw [run_fresh]
    simp only [ite_mul, one_mul, zero_mul, tsum_ite_eq]
    set c : ℝ≥0∞ := ((Nat.log 2 N + 1 - (j + 1) : ℕ) : ℝ≥0∞) with hcd
    have b := run_block (G := G) (d := fun j _ h => if h = 2 ^ j - 1 then 1 else 0) (g := g) (fun ν => (c * C) * low G 𝒢 N ν) (fun ν _ σ => by rw [after_mul]; exact mul_le_mul_right (least_fall N ν σ) _) (j + 1) (2 ^ j - 1 + 1) (n + 1)
      (fun h' ν _ f => (ih _ (by omega) (j + 1) (by rw [pow_succ]; omega) ν f).trans (le_of_eq (mul_assoc _ _ _).symm)) (g ν (2 ^ j - 1)) ν
    refine b.trans ((add_le_add ((hg ν _).2.trans (mul_le_mul_right (low_mono h3 ν) _)) le_rfl).trans (le_of_eq ?_))
    rw [show Nat.log 2 N + 1 - j = (Nat.log 2 N + 1 - (j + 1)) + 1 by omega, Nat.cast_add, Nat.cast_one, ← hcd]; ring

/-! ### Against any agent, with the best plan for each length -/

variable [Nonempty Pl]

/-- `h` may be chosen best for every belief and length. -/
lemma exists_best (G : World Θ J Y Pl) : ∃ g : Measure Θ → ℕ → Hist J Y → Pl, ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] h, g ν h ∈ (Set.univ : Set (Hist J Y → Pl)) ∧ blockPrice G g ν h ≤ 1 * low G Set.univ (h + 1) ν := by
  choose g hg using fun (ν : Measure Θ) (h : ℕ) => exists_opt (G := G) (μ := ν) (h + 1)
  exact ⟨g, fun ν _ h => ⟨Set.mem_univ _, by rw [one_mul]; exact le_iInf₂ fun f _ => hg ν h f⟩⟩

lemma low_twice (N : ℕ) (μ : Measure Θ) [IsProbabilityMeasure μ] {I : Type} [Fintype I] {w : Hist J Y → I → ℝ≥0∞} (hw : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) :
    low G Set.univ N μ ≤ ∫⁻ θ, G.loss w s N [] θ ∂μ ∧ low G Set.univ (N + N) μ ≤ 2 * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := s) hw N
  refine ⟨(iInf₂_le h (Set.mem_univ _)).trans hh, (iInf₂_le (switch N h h) (Set.mem_univ _)).trans ?_⟩
  rw [bill_add, two_mul]; exact add_le_add hh hh

/-- Against any agent, drawn lots included: one rule for all priors and all `N`. -/
theorem blocks_any (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {v : ℕ → ℝ≥0∞} (hv : ∑' h, v h = 1) :
    ∃ g : Measure Θ → ℕ → Hist J Y → Pl, (∀ (ν : Measure Θ) [IsProbabilityMeasure ν], ∑' h, chance G g v ν h = 1) ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (f : Hist J Y → Pl) (N : ℕ) (A : Finset ℕ)
      (_ : ∀ h ∈ A, N ≤ h + 1 ∧ h + 1 ≤ 2 * N) (_ : ∑ h ∈ A, v h ≠ 0),
      ∫⁻ θ, run G (fun _ => chance G g v) g μ N 0 0 f [] θ ∂μ ≤ 2 * (∑ h ∈ A, v h)⁻¹ * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨g, hg⟩ := exists_best G
  refine ⟨g, fun ν _ => chance_sum hB hc hv ν (hg ν), fun μ _ I _ w hw s f N A hA hW => ?_⟩
  refine (blocks_ratio hB ENNReal.one_ne_top hc hv hg N (N + N) A (fun h hh => ⟨(hA h hh).1, by have := (hA h hh).2; omega⟩) hW μ f).trans ?_
  rw [one_mul, mul_comm (2 : ℝ≥0∞), mul_assoc]
  exact mul_le_mul_right (low_twice N μ hw s).2 _

noncomputable def lg (h : ℕ) : ℝ := Real.log h / Real.log 2
lemma lg_nonneg {m : ℕ} (hm : 1 ≤ m) : 0 ≤ lg m := div_nonneg (Real.log_nonneg (by exact_mod_cast hm)) (Real.log_nonneg (by norm_num))

/-! ### The scale-free law

A length `x` drawn from the density `1 / x` between 1 and `2 L`, rounded down. `L` is a bound on the life. -/

/-- Chance, before the price, that `x` rounds down to `h + 1`. -/
noncomputable def evenShare (L h : ℕ) : ℝ≥0∞ := if h + 1 < 2 * L then ENNReal.ofReal ((∫ x in ((h + 1 : ℕ) : ℝ)..((h + 2 : ℕ) : ℝ), x⁻¹) / Real.log (2 * L)) else 0

lemma evenShare_sum {L : ℕ} (hL : 1 ≤ L) (a : ℕ) : ∀ b, a + b + 1 ≤ 2 * L → ∑ h ∈ Finset.Ico a (a + b), evenShare L h = ENNReal.ofReal ((Real.log (a + b + 1 : ℕ) - Real.log (a + 1 : ℕ)) / Real.log (2 * L))
  | 0, _ => by simp
  | b + 1, hb => by
    have l0 : 0 < Real.log (2 * L) := Real.log_pos (by have : (1 : ℝ) ≤ L := by exact_mod_cast hL
                                                       linarith)
    have m : ∀ {i j : ℕ}, 1 ≤ i → i ≤ j → Real.log i ≤ Real.log j := fun hi hj => Real.log_le_log (by exact_mod_cast hi) (by exact_mod_cast hj)
    rw [← add_assoc, Finset.sum_Ico_succ_top (by omega), evenShare_sum hL a b (by omega), evenShare, if_pos (by omega), integral_inv_of_pos (by positivity) (by positivity), Real.log_div (by positivity) (by positivity),
      ← ENNReal.ofReal_add (div_nonneg (sub_nonneg.2 (m (by omega) (by omega))) l0.le) (div_nonneg (sub_nonneg.2 (m (by omega) (by omega))) l0.le)]
    congr 1; rw [← add_div]; congr 1; ring

lemma evenShare_one {L : ℕ} (hL : 1 ≤ L) : ∑' h, evenShare L h = 1 := by
  have z : ∀ h ∉ Finset.Ico 0 (0 + (2 * L - 1)), evenShare L h = 0 := fun h hh => if_neg (by rw [Finset.mem_Ico] at hh; omega)
  rw [tsum_eq_sum z, evenShare_sum hL 0 _ (by omega)]
  have l0 : Real.log (2 * L) ≠ 0 := (Real.log_pos (by have : (1 : ℝ) ≤ L := by exact_mod_cast hL
                                                      linarith)).ne'
  rw [show 0 + (2 * L - 1) + 1 = 2 * L by omega]; push_cast
  rw [Real.log_one, sub_zero, div_self l0, ENNReal.ofReal_one]

/-- **The scale-free law.** Draw `x` from the density `1 / x`, weighed by one over the least loss over that many episodes. Follow the best plan for that long. Draw again. One rule for every prior and every life of up to `L`
episodes, within `2 (1 + log₂ L)` of any agent. -/
theorem blocks_scale_free (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {L : ℕ} (hL : 1 ≤ L) :
    ∃ g : Measure Θ → ℕ → Hist J Y → Pl, (∀ (ν : Measure Θ) [IsProbabilityMeasure ν], ∑' h, chance G g (evenShare L) ν h = 1) ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (f : Hist J Y → Pl) (N : ℕ) (_ : N ≤ L),
      ∫⁻ θ, run G (fun _ => chance G g (evenShare L)) g μ N 0 0 f [] θ ∂μ ≤ ENNReal.ofReal (2 * (1 + lg L)) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨g, h1, h2⟩ := blocks_any G hB hc (evenShare_one hL)
  refine ⟨g, h1, fun μ _ I _ w hw s f N hN => ?_⟩
  rcases Nat.eq_zero_or_pos N with rfl | hN'
  · simp [run]
  have l0 := lg_nonneg hL
  have t : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have c0 : 0 < 1 + lg L := by linarith
  have e : ∑ h ∈ Finset.Ico (N - 1) (N - 1 + N), evenShare L h = ENNReal.ofReal (1 + lg L)⁻¹ := by
    rw [evenShare_sum hL _ _ (by omega)]; congr 1
    rw [show N - 1 + N + 1 = 2 * N by omega, show N - 1 + 1 = N by omega]; push_cast
    rw [Real.log_mul (by norm_num) (by positivity), Real.log_mul (by norm_num) (by positivity), lg]; field_simp; ring
  have := h2 μ I w hw s f N (Finset.Ico (N - 1) (N - 1 + N)) (fun h hh => by have := Finset.mem_Ico.1 hh; omega) (by rw [e]; exact (ENNReal.ofReal_pos.2 (inv_pos.2 c0)).ne')
  rw [e, ENNReal.ofReal_inv_of_pos c0, inv_inv] at this
  rwa [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]

/-- No law of lengths does better in `blocks_any`: each has a life `N = 2 ^ k` of up to `2 ^ K` episodes with a share of at most `1 / (1 + K)` for the lengths from `N` up to `2 N`, and `1 / x` gives this share to every `N`. -/
theorem scale_free_best {v : ℕ → ℝ≥0∞} (hv : ∑' h, v h = 1) (K : ℕ) : ∃ k ≤ K, ∑ h ∈ Finset.Ico (2 ^ k - 1) (2 ^ (k + 1) - 1), v h ≤ ((K + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
  by_contra! h
  have s : ∀ n, ∑ k ∈ Finset.range n, ∑ h ∈ Finset.Ico (2 ^ k - 1) (2 ^ (k + 1) - 1), v h = ∑ h ∈ Finset.Ico 0 (2 ^ n - 1), v h := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih, Finset.sum_Ico_consecutive _ (Nat.zero_le _) (Nat.sub_le_sub_right (Nat.pow_le_pow_right (by norm_num) (by omega)) 1)]
  have l : ∑ k ∈ Finset.range (K + 1), ((K + 1 : ℕ) : ℝ≥0∞)⁻¹ < ∑ k ∈ Finset.range (K + 1), ∑ h ∈ Finset.Ico (2 ^ k - 1) (2 ^ (k + 1) - 1), v h :=
    ENNReal.sum_lt_sum_of_nonempty ⟨0, by simp⟩ fun k hk => h k (by have := Finset.mem_range.1 hk; omega)
  rw [s, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ENNReal.mul_inv_cancel (by simp) (ENNReal.natCast_ne_top _)] at l
  exact absurd (l.trans_le (hv ▸ ENNReal.sum_le_tsum _)) (lt_irrefl _)

/-! ### No bound on the life -/

/-- Without a bound on the life `1 / x` has no finite total. The nearest law here is `P (length ≥ x) = 1 / (1 + log₂ x)`, rounded down. -/
noncomputable def tailShare (h : ℕ) : ℝ := 1 / (1 + lg h)
noncomputable def freeShare (h : ℕ) : ℝ≥0∞ := ENNReal.ofReal (tailShare (h + 1) - tailShare (h + 2))

lemma tailShare_anti {m n : ℕ} (hm : 1 ≤ m) (h : m ≤ n) : tailShare n ≤ tailShare m := by
  have h0 := lg_nonneg hm
  have h1 : lg m ≤ lg n := div_le_div_of_nonneg_right (Real.log_le_log (by exact_mod_cast hm) (by exact_mod_cast h)) (Real.log_nonneg (by norm_num))
  exact one_div_le_one_div_of_le (by linarith) (by linarith)

lemma freeShare_sum (a : ℕ) : ∀ b, ∑ h ∈ Finset.Ico a (a + b), freeShare h = ENNReal.ofReal (tailShare (a + 1) - tailShare (a + b + 1))
  | 0 => by rw [add_zero, Finset.Ico_self, Finset.sum_empty, sub_self, ENNReal.ofReal_zero]
  | b + 1 => by
    rw [← add_assoc, Finset.sum_Ico_succ_top (by omega), freeShare_sum a b, freeShare, ← ENNReal.ofReal_add (sub_nonneg.2 (tailShare_anti (by omega) (by omega))) (sub_nonneg.2 (tailShare_anti (by omega) (by omega)))]
    congr 1; push_cast; ring_nf

lemma freeShare_one : ∑' h, freeShare h = 1 := by
  have h1 : Tendsto (fun n : ℕ => ∑ h ∈ Finset.range n, freeShare h) atTop (𝓝 (ENNReal.ofReal (tailShare 1 - 0))) := by
    have e : ∀ n : ℕ, ∑ h ∈ Finset.range n, freeShare h = ENNReal.ofReal (tailShare 1 - tailShare (n + 1)) := fun n => by
      rw [Finset.range_eq_Ico]; have := freeShare_sum 0 n; rwa [zero_add, zero_add] at this
    simp only [e]
    refine ENNReal.tendsto_ofReal (tendsto_const_nhds.sub ?_)
    have t : Tendsto (fun n : ℕ => 1 + lg (n + 1)) atTop atTop :=
      tendsto_atTop_add_const_left _ _ ((Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1))).atTop_div_const (Real.log_pos (by norm_num)))
    exact (tendsto_const_nhds (x := (1 : ℝ))).div_atTop t
  have := tendsto_nhds_unique ENNReal.summable.hasSum.tendsto_sum_nat h1
  rw [this]; simp [tailShare, lg]

theorem blocks_free (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) :
    ∃ g : Measure Θ → ℕ → Hist J Y → Pl, (∀ (ν : Measure Θ) [IsProbabilityMeasure ν], ∑' h, chance G g freeShare ν h = 1) ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (f : Hist J Y → Pl) (N : ℕ) (_ : 1 ≤ N),
      ∫⁻ θ, run G (fun _ => chance G g freeShare) g μ N 0 0 f [] θ ∂μ ≤ ENNReal.ofReal (2 * ((1 + lg N) * (2 + lg N))) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨g, h1, h2⟩ := blocks_any G hB hc freeShare_one
  refine ⟨g, h1, fun μ _ I _ w hw s f N hN => ?_⟩
  have l0 := lg_nonneg hN
  have l2 : lg (2 * N) = 1 + lg N := by
    have : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
    rw [lg, lg]; push_cast; rw [Real.log_mul (by norm_num) (by positivity)]; field_simp
  set c : ℝ := (1 + lg N) * (2 + lg N) with hcd
  have c0 : 0 < c := by positivity
  have e : ∑ h ∈ Finset.Ico (N - 1) (N - 1 + N), freeShare h = ENNReal.ofReal c⁻¹ := by
    rw [freeShare_sum]; congr 1
    rw [show N - 1 + 1 = N by omega, show N - 1 + N + 1 = 2 * N by omega, tailShare, tailShare]
    rw [l2, hcd]
    field_simp; ring
  have := h2 μ I w hw s f N (Finset.Ico (N - 1) (N - 1 + N)) (fun h hh => by have := Finset.mem_Ico.1 hh; omega) (by rw [e]; exact (ENNReal.ofReal_pos.2 (inv_pos.2 c0)).ne')
  rw [e, ENNReal.ofReal_inv_of_pos c0, inv_inv] at this
  rwa [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]

/-- Doubling against any agent. -/
theorem doubling_any (G : World Θ J Y Pl) : ∃ g : Measure Θ → ℕ → Hist J Y → Pl,
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (f : Hist J Y → Pl) (N : ℕ),
      ∫⁻ θ, run G (fun j _ h => if h = 2 ^ j - 1 then 1 else 0) g μ N 0 0 f [] θ ∂μ ≤ (Nat.log 2 N + 1 : ℕ) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨g, hg⟩ := exists_best G
  refine ⟨g, fun μ _ I _ w hw s f N => (doubling_ratio hg N μ f).trans ?_⟩
  rw [one_mul]; exact mul_le_mul_right (low_twice N μ hw s).1 _

end Blocks
end Bamdp.Target

#print axioms Bamdp.Target.blocks_ratio
#print axioms Bamdp.Target.blocks_any
#print axioms Bamdp.Target.blocks_scale_free
#print axioms Bamdp.Target.scale_free_best
#print axioms Bamdp.Target.blocks_free
#print axioms Bamdp.Target.doubling_ratio
#print axioms Bamdp.Target.doubling_any
