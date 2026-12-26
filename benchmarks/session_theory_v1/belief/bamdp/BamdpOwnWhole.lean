import BamdpOwnMemory
import BamdpOwnMoves
import BamdpCheapForecast

/-!
# A whole life on a table and some sums, end to end

The body is real: `H` acts an episode, each next place is `f w (place, act)` and Gaussian chance of variance `v`. The world `w` and so the moves are unknown. In each world `f w` is within `ζ` widths of a table `T w` of known features `φ` (`k` of them, `|φ| ≤ 1`, `d` outputs). `BamdpOwnMemory.by_equation` bounds a whole life on such a body if the memory's forecasts are wrong by no more than `E` in all, whatever the acts. That was a hypothesis. Here it is proved for one cheap memory.

**The memory** (`Mem`): the table `lam I + ∑ φ φᵀ` and the sums `∑ y φ`, as they are now, and both as they were when the fit in use was solved: `2 (k² + d k)` numbers. **The write** (`Real.write κ`): add the rows of the episode; take the new sums for the fit if the determinant of the table is `κ` times what it was. **The fit** (`solve`): the least squares among tables of entries at most `D`.

**In short.** Whoever goes by the one equation on these states, with four cheap writes to choose from, loses in `N` episodes no more than a log times `√(N · d k log N)`, up to factors of `H`, `k`, `D² d k / v`, all written out. No hypothesis on the life is left.

* **`strays`**: whatever ways are gone, by whatever rules of the state, the errors sum in the mean to at most `E = 2 c (lam S / v + ζ² N H + (2 c - 1) d k log (1 + N H / (lam k)))`, `c = κ (1 + H / lam)`, in widths of the chance.
* **`whole`**: so whoever goes by the one equation loses no more than `3 (1 + 2 (1 + log N)) (l E + N owes) + ∑ 2 z`, for every price `l > 0`. The price, the bound `b` and `D` aren't in the agent. The writes on offer may be any set with the cheap one, `keep`, and each of these as from a blank memory; all writes there are is one such set, `menu` is one of four. With all of them one real number can hold the whole record, and the count of numbers then says nothing; it means something for a small set such as `menu`.
* **`rate`**: no misfit, `lam = H`, `κ = 2`, the price at its best: `3 (1 + 2 (1 + log N)) · 2 M √(N (H S / v + 7 d k log (1 + N / k)) (1 + 4 k H (1 + 2 H D² d k / v))) + ∑ 2 z`. For long lives that is about `3 (1 + 2 (1 + log N)) · 15 M H D d k √k √(N log (1 + N / k) / v)`, as read off by hand.
* **`agent`**: the same with the four writes of `menu`, with the solution of the equation and the agent shown to exist.
* `rest`: the step behind it, from any state a life can be in.
* `best_exists`: with finitely many ways, the best way of each world is there and can be measured.

**How it goes.** `Pot`, a number that hangs on the world, the state, and what noise and errors were written since the fit was solved, falls in the mean by the squared errors over `2 c`, but for the misfit and for the noise times how new each feature is (`up_pot`, `step_mean`, `along`). To solve anew never raises it (`pot_ge`). What the noise was is in the proof only: `rest` holds for every such number, and is shown from the last episode back to the first, so no law of an endless life is needed.

**Two things had to be chosen, and why.**
* *The fit is not the ridge fit.* `Told` asks for one bound `b` on the errors at EVERY state, and a ridge fit can be any size. To cut the forecast off afterwards would break the other demand, that the error be linear in the features. So the fit is the least among tables with entries at most `D`, where the true one is. The account is the same to the last constant, for all it uses is that the fit beats the true table by the square of their distance (`grows`). The cost: no closed form, but a convex square program in `k` numbers for each output, and `D` must be known to who forecasts.
* *An episode shows the way that was gone, beside the path.* A write in `BamdpOneLineMemory` sees the state and what the episode showed. If that is the path alone, as in `BamdpOwnMoves`, one write can't know the features for all rules at once, for the acts are not in it. An agent knows what it did, so nothing real is given away.

**Limits.**
* The critic in the one equation reads the true law of world and state. This is what going by that equation is worth, and not an agent one can run. Neither the critic nor the prior `π` enters the bound.
* It is a root of `N` beside an agent that knows the world. It is not near-Bayes: nothing says that the Bayes optimum loses as much.
* It says something only once `N M` is more than the bound, and the constants are so large that no life one would run gets there: `rate` first beats `N M` at about `N = 10⁸` for `H = d = k = 1`, and `10¹⁸` for `H = 100`, `d = 6`, `k = 20` (`D² = v`). `d k` comes in twice, once as what is to be learnt and once in `b`, which is the crude bound of all tables in the box. `D²/v` is the price of that. None of this is claimed to be needed.
* `lam = H` and `κ = 2` are choices. `H`, `φ`, `lam` and `κ` are known to the memory; `S`, `v`, `M`, `N` aren't.
* The features are given and the same in all worlds. The start `x₀` is fixed. An episode has `H` acts, always.
* The best way of a world must be there and measurable (`best`, `top`); so it is with finitely many ways.
* Numbers are kept exactly. How often the fit is solved is counted in `BamdpCheapForecast.few_solved` for that rule and one unbroken life; it isn't counted here, where the agent may also wipe its memory.
* The mean is over the chance AND the prior `π` in `whole`, `rate` and `agent`; only `strays` holds in each world. A world of prior weight `p` has only the bound over `p`, and one the prior rules out may lose the same for ever (`each_world_fails` in the reading). No bound for nearly all lives.
* The fit must hold at EVERY place with `|φ| ≤ 1`, so the mean next place is within `√S + ζ √v` of nought everywhere. `next = place + speed` is not such a body, whatever the features (`no_steps` in the reading). To take off a known part of the moves first should mend that; not done.
* `whole`, `rate` and `agent` ask for countably many ways and a standard Borel space of worlds.

**Not new in kind.** Ridge forecasts and `d k log`: Vovk 2001, Azoury and Warmuth 2001. Solving when the determinant has grown: Abbasi-Yadkori, Pál and Szepesvári 2011. Root-`N` loss for linear moves known up to a table, in episodes: Kakade, Krishnamurthy, Lowrey, Ohnishi and Sun 2020, with a computable rule for the ways but an oracle for planning. Trading loss against what is learnt: Russo and Van Roy 2014, Foster, Kakade, Qian and Rakhlin 2021. What is ours is that it goes through for a life by the one equation on a state of this size.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnWhole
open PricedEpisodes (Under)
open CheapForecast (ih ih_add ih_anti ih_zero ih_nonneg gain part mul_inv_vec form_symm)

variable {d k : Type} [Fintype d] [Fintype k] [DecidableEq k]

/-! ## The fit: least squares among bounded tables -/

section Fit
variable {G J : Matrix k k ℝ} {q p g x : k → ℝ} {lam D : ℝ}

/-- The squares left by the readout `x`, but for what no readout changes. -/
def left (G : Matrix k k ℝ) (q x : k → ℝ) : ℝ := x ⬝ᵥ G *ᵥ x - 2 * (x ⬝ᵥ q)

/-- Readouts of entries at most `D`. -/
def Box (D : ℝ) : Set (k → ℝ) := Set.Icc (fun _ => -D) fun _ => D

/-- The table knows at least the prior `lam I`. -/
def Big (lam : ℝ) (G : Matrix k k ℝ) : Prop := ∀ x : k → ℝ, lam * (x ⬝ᵥ x) ≤ x ⬝ᵥ G *ᵥ x

open Classical in
/-- **The fit**: the least of the squares left, among readouts of entries at most `D`. For a table that knows less than the prior, which no life meets, nought. -/
noncomputable def solve (lam D : ℝ) (G : Matrix k k ℝ) (q : k → ℝ) : k → ℝ :=
  if Big lam G then Classical.epsilon fun g => g ∈ Box D ∧ ∀ x ∈ Box D, left G q g ≤ left G q x else 0

lemma left_cont (G : Matrix k k ℝ) (q : k → ℝ) : Continuous (left G q) := by unfold left; fun_prop

lemma solve_spec (hD : 0 ≤ D) (hG : Big lam G) (q : k → ℝ) : solve lam D G q ∈ Box D ∧ ∀ x ∈ Box D, left G q (solve lam D G q) ≤ left G q x := by
  have h : ∃ g ∈ Box (k := k) D, ∀ x ∈ Box D, left G q g ≤ left G q x := by
    obtain ⟨g, h1, h2⟩ := (isCompact_Icc : IsCompact (Box (k := k) D)).exists_isMinOn ⟨0, fun _ => neg_nonpos.2 hD, fun _ => hD⟩ (left_cont G q).continuousOn
    exact ⟨g, h1, fun x hx => h2 hx⟩
  rw [solve, ite_eq_left hG]; exact Classical.epsilon_spec h

lemma solve_box (hD : 0 ≤ D) (G : Matrix k k ℝ) (q : k → ℝ) : solve lam D G q ∈ Box D := by
  by_cases h : Big lam G
  · exact (solve_spec hD h q).1
  · rw [solve, ite_eq_right h]; exact ⟨fun _ => neg_nonpos.2 hD, fun _ => hD⟩

lemma left_add (G : Matrix k k ℝ) (q g y : k → ℝ) : left G q (g + y) = left G q g + (y ⬝ᵥ G *ᵥ g + g ⬝ᵥ G *ᵥ y - 2 * (y ⬝ᵥ q)) + y ⬝ᵥ G *ᵥ y := by
  simp only [left, mulVec_add, add_dotProduct, dotProduct_add]; ring

/-- The least of a square form among a box: any other readout is worse by its distance. -/
lemma grows (hG : ∀ y, 0 ≤ y ⬝ᵥ G *ᵥ y) (hg : g ∈ Box D) (h : ∀ x ∈ Box D, left G q g ≤ left G q x) (hx : x ∈ Box D) : left G q g + (x - g) ⬝ᵥ G *ᵥ (x - g) ≤ left G q x := by
  set y := x - g with hy
  set b := y ⬝ᵥ G *ᵥ g + g ⬝ᵥ G *ᵥ y - 2 * (y ⬝ᵥ q) with hb
  have e : x = g + y := by rw [hy]; abel
  have key : ∀ t : ℝ, 0 < t → t ≤ 1 → 0 ≤ b + t * (y ⬝ᵥ G *ᵥ y) := fun t t0 t1 => by
    have h1 : g + t • y ∈ Box D := by
      have := (convex_Icc (fun _ : k => -D) fun _ => D) hg hx (sub_nonneg.2 t1) t0.le (by ring)
      have e3 : g + t • y = (1 - t) • g + t • x := by rw [hy, smul_sub, sub_smul, one_smul]; abel
      rw [e3]; exact this
    have h2 := h _ h1
    rw [left_add] at h2
    simp only [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul] at h2
    refine le_of_mul_le_mul_left ?_ t0
    rw [hb]; nlinarith
  have b0 : 0 ≤ b := by
    by_contra hn
    push Not at hn
    have f := hG y
    have h1 := key (min 1 (-b / (2 * (y ⬝ᵥ G *ᵥ y + 1)))) (lt_min one_pos (div_pos (by linarith) (by linarith))) (min_le_left _ _)
    have h2 : min 1 (-b / (2 * (y ⬝ᵥ G *ᵥ y + 1))) * (y ⬝ᵥ G *ᵥ y) ≤ -b / 2 := by
      refine (mul_le_mul_of_nonneg_right (min_le_right _ _) f).trans ?_
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by linarith) two_pos]; nlinarith
    linarith
  rw [e, left_add]; linarith

lemma dot_bdd {x y : k → ℝ} (hx : x ∈ Box D) : |x ⬝ᵥ y| ≤ D * ∑ i, |y i| := by
  rw [mul_sum]; refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul]; exact mul_le_mul_of_nonneg_right (abs_le.2 ⟨hx.1 i, hx.2 i⟩) (abs_nonneg _)

lemma left_near (hx : x ∈ Box D) (hD : 0 ≤ D) (G G' : Matrix k k ℝ) (q q' : k → ℝ) : |left G q x - left G' q' x| ≤ D * (D * ∑ i, ∑ j, |G i j - G' i j|) + 2 * (D * ∑ i, |q i - q' i|) := by
  have e : left G q x - left G' q' x = x ⬝ᵥ (G - G') *ᵥ x - 2 * (x ⬝ᵥ (q - q')) := by simp only [left, sub_mulVec, dotProduct_sub]; ring
  have h1 : |x ⬝ᵥ (G - G') *ᵥ x| ≤ D * (D * ∑ i, ∑ j, |G i j - G' i j|) := by
    refine (dot_bdd hx).trans (mul_le_mul_of_nonneg_left ?_ hD)
    rw [mul_sum]; refine sum_le_sum fun i _ => ?_
    have := dot_bdd (y := (G - G') i) hx
    rw [dotProduct_comm] at this; exact this
  have h2 : |x ⬝ᵥ (q - q')| ≤ D * ∑ i, |q i - q' i| := dot_bdd hx
  rw [e]; refine (abs_sub _ _).trans (add_le_add h1 ?_)
  rw [abs_mul, abs_two]; linarith

lemma big_closed : IsClosed {p : (k → k → ℝ) × (k → ℝ) | Big lam (p.1 : Matrix k k ℝ)} := by
  simp only [Big, Set.ofPred_forall]
  refine isClosed_iInter fun x => isClosed_le continuous_const ?_
  unfold Matrix.mulVec dotProduct; fun_prop

/-- **The fit can be measured**: it goes over smoothly from sums to sums. -/
lemma solve_meas (hl : 0 < lam) (hD : 0 ≤ D) : Measurable fun p : (k → k → ℝ) × (k → ℝ) => solve lam D (p.1 : Matrix k k ℝ) p.2 := by
  classical
  let P : Set ((k → k → ℝ) × (k → ℝ)) := {p | Big lam (p.1 : Matrix k k ℝ)}
  have hc : ContinuousOn (fun p : (k → k → ℝ) × (k → ℝ) => solve lam D (p.1 : Matrix k k ℝ) p.2) P := by
    intro p hp
    let B : (k → k → ℝ) × (k → ℝ) → ℝ := fun r => (D * (D * ∑ i, ∑ j, |r.1 i j - p.1 i j|) + 2 * (D * ∑ i, |r.2 i - p.2 i|)) / lam
    have cB : Filter.Tendsto (fun r => √(B r)) (nhdsWithin p P) (nhds 0) := by
      have c : Continuous fun r => √(B r) := by simp only [B]; fun_prop
      have := c.tendsto p
      simp only [B, sub_self, abs_zero, sum_const_zero, mul_zero, add_zero, zero_div, Real.sqrt_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    refine tendsto_pi_nhds.2 fun i => ?_
    refine tendsto_iff_dist_tendsto_zero.2 (squeeze_zero' (.of_forall fun _ => dist_nonneg) ?_ cB)
    filter_upwards [self_mem_nhdsWithin] with r hr
    obtain ⟨a1, a2⟩ := solve_spec hD hp p.2
    obtain ⟨b1, b2⟩ := solve_spec hD hr r.2
    set a := solve lam D (p.1 : Matrix k k ℝ) p.2
    set b := solve lam D (r.1 : Matrix k k ℝ) r.2
    have nn : ∀ {G : Matrix k k ℝ}, Big lam G → ∀ y, 0 ≤ y ⬝ᵥ G *ᵥ y := fun h y => (mul_nonneg hl.le (sum_nonneg fun _ _ => mul_self_nonneg _)).trans (h y)
    have h1 := grows (nn hp) a1 a2 b1
    have h2 := grows (nn hr) b1 b2 a1
    have h3 := hp (b - a)
    have h4 := hr (a - b)
    have h5 := abs_le.1 (left_near a1 hD (r.1 : Matrix k k ℝ) p.1 r.2 p.2)
    have h6 := abs_le.1 (left_near b1 hD (r.1 : Matrix k k ℝ) p.1 r.2 p.2)
    have e : (a - b) ⬝ᵥ (a - b) = (b - a) ⬝ᵥ (b - a) := by rw [← neg_sub b a, neg_dotProduct_neg]
    have h7 : (b i - a i) ^ 2 ≤ (b - a) ⬝ᵥ (b - a) := by rw [sq]; exact single_le_sum (f := fun i => (b - a) i * (b - a) i) (fun _ _ => mul_self_nonneg _) (mem_univ i)
    rw [Real.dist_eq]
    refine Real.abs_le_sqrt ?_
    change _ ≤ _ / lam
    rw [le_div_iff₀ hl]; rw [e] at h4; nlinarith
  have h := hc.measurable_piecewise (g := fun _ => (0 : k → ℝ)) continuousOn_const (big_closed (lam := lam)).measurableSet
  convert h using 1
  ext p : 1
  by_cases hp : p ∈ P
  · rw [Set.piecewise_eq_of_mem _ _ _ hp]
  · rw [Set.piecewise_eq_of_notMem _ _ _ hp]; unfold solve; exact ite_eq_right hp
end Fit

/-! ## What a step costs -/

section Step
variable {G J : Matrix k k ℝ} {q p g x f N E : k → ℝ} {lam D c ε : ℝ}

lemma row_form (G : Matrix k k ℝ) (f x : k → ℝ) : x ⬝ᵥ (G + vecMulVec f f) *ᵥ x = x ⬝ᵥ G *ᵥ x + (f ⬝ᵥ x) ^ 2 := by
  rw [add_mulVec, vecMulVec_mulVec, dotProduct_add]
  simp [dotProduct_smul, dotProduct_comm x f, sq]

lemma row_pos (hG : G.PosDef) (f : k → ℝ) : (G + vecMulVec f f).PosDef := hG.add_posSemidef (by simpa using posSemidef_vecMulVec_self_star f)
lemma row_up (G : Matrix k k ℝ) (f : k → ℝ) : Under G (G + vecMulVec f f) := fun x => by rw [row_form]; nlinarith [sq_nonneg (f ⬝ᵥ x)]

/-- How new a feature is adds up in the logarithm of the determinant. -/
lemma row_log (hG : G.PosDef) (f : k → ℝ) : ih (G + vecMulVec f f) f ≤ Real.log (G + vecMulVec f f).det - Real.log G.det := by
  have G1 := row_pos hG f
  set G' := G + vecMulVec f f with hG'
  have h1 : G.det = G'.det * (1 - ih G' f) := by
    have e : G = G' + replicateCol Unit (-f) * replicateRow Unit f := by rw [← vecMulVec_eq, neg_vecMulVec, hG']; abel
    conv_lhs => rw [e]
    rw [det_add_replicateCol_mul_replicateRow G1.det_pos.ne'.isUnit]
    congr 1
    simp only [det_unique, Matrix.mul_assoc]
    rw [ih, sub_eq_add_neg, ← dotProduct_neg, ← mulVec_neg]; rfl
  have h2 : 0 < 1 - ih G' f := by have := hG.det_pos; rw [h1] at this; exact (pos_iff_pos_of_mul_pos this).1 G1.det_pos
  rw [h1, Real.log_mul G1.det_pos.ne' h2.ne']
  linarith [Real.log_le_sub_one_of_pos h2]

lemma left_row (G : Matrix k k ℝ) (q f x : k → ℝ) (y : ℝ) : left (G + vecMulVec f f) (q + y • f) x = left G q x + (y - x ⬝ᵥ f) ^ 2 - y ^ 2 := by
  rw [left, left, row_form, dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_comm f x]; ring

/-- The square of `E` grows with its rows (Cauchy). -/
lemma row_err (e0 : 0 ≤ ε) (up : Under J G) (h : ∀ x, (E ⬝ᵥ x) ^ 2 ≤ ε * (x ⬝ᵥ G *ᵥ x - x ⬝ᵥ J *ᵥ x)) (f : k → ℝ) (e : ℝ) (x : k → ℝ) :
    ((E + e • f) ⬝ᵥ x) ^ 2 ≤ (ε + e ^ 2) * (x ⬝ᵥ (G + vecMulVec f f) *ᵥ x - x ⬝ᵥ J *ᵥ x) := by
  rw [row_form, add_dotProduct, smul_dotProduct, smul_eq_mul]
  have h1 := h x
  set Q := x ⬝ᵥ G *ᵥ x - x ⬝ᵥ J *ᵥ x with hQ
  have Q0 : 0 ≤ Q := sub_nonneg.2 (up x)
  set r := f ⬝ᵥ x
  have h2 : 2 * ((E ⬝ᵥ x) * (e * r)) ≤ ε * r ^ 2 + e ^ 2 * Q := by
    have h3 : ((E ⬝ᵥ x) * (e * r)) ^ 2 ≤ (ε * r ^ 2) * (e ^ 2 * Q) := by nlinarith [mul_le_mul_of_nonneg_right h1 (sq_nonneg (e * r))]
    have a0 : 0 ≤ ε * r ^ 2 := by positivity
    have b0 : 0 ≤ e ^ 2 * Q := by positivity
    exact (abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg (ε * r ^ 2 - e ^ 2 * Q)]) (add_nonneg a0 b0)).2
  have : x ⬝ᵥ G *ᵥ x + r ^ 2 - x ⬝ᵥ J *ᵥ x = Q + r ^ 2 := by rw [hQ]; ring
  rw [this]; nlinarith

/-- **An old fit is not far behind any other readout**, but for its own errors since it was solved and the noise since. The fit may be one among bounded readouts only. -/
lemma behind (hG : G.PosDef) (hc : 1 < c) (fr : Under G (c • J)) (e0 : 0 ≤ ε) (h : ∀ x, (E ⬝ᵥ x) ^ 2 ≤ ε * (x ⬝ᵥ G *ᵥ x - x ⬝ᵥ J *ᵥ x))
    (eq : q - p - (G - J) *ᵥ g = N - E) (hJ : ∀ y, y ⬝ᵥ J *ᵥ g = g ⬝ᵥ J *ᵥ y) (hx : left J p g + (x - g) ⬝ᵥ J *ᵥ (x - g) ≤ left J p x) :
    left G q g ≤ left G q x + (1 - 1 / (2 * c)) * ε + (2 * c - 1) * ih G N := by
  have h1 := part hG hc fr e0 h (N := N)
  have h2 := gain hG (x - g) (N - E)
  set y := x - g with hy
  have ex : x = g + y := by rw [hy]; abel
  rw [ex, left_add] at hx
  rw [← eq] at h1 h2
  have e2 : y ⬝ᵥ (q - p - (G - J) *ᵥ g) = y ⬝ᵥ q - y ⬝ᵥ p - y ⬝ᵥ G *ᵥ g + y ⬝ᵥ J *ᵥ g := by simp only [sub_mulVec, dotProduct_sub]; ring
  rw [e2] at h2
  rw [ex, left_add, form_symm hG g y]
  have := hJ y
  linarith
end Step

/-! ## The account of one episode, step by step -/

section Ledger
variable {lam c D : ℝ} {J : Matrix k k ℝ} {p g T : d → k → ℝ}

/-- The two sums, and beside them what only the proof keeps: the noise and the errors written since the fit in use was solved. -/
structure Led (d k : Type) where
  G : Matrix k k ℝ
  q : d → k → ℝ
  N : d → k → ℝ
  E : d → k → ℝ
  ε : d → ℝ

/-- One step is written: the feature `f`, the drift `F`, what is seen `y`, the fit in use `g`. -/
def up (g : d → k → ℝ) (f : k → ℝ) (F y : d → ℝ) (R : Led d k) : Led d k :=
  ⟨R.G + vecMulVec f f, fun a => R.q a + y a • f, fun a => R.N a + (y a - F a) • f, fun a => R.E a + (g a ⬝ᵥ f - F a) • f, fun a => R.ε a + (g a ⬝ᵥ f - F a) ^ 2⟩

/-- What holds from solving to solving. -/
structure Ok (J : Matrix k k ℝ) (p g : d → k → ℝ) (R : Led d k) : Prop where
  pos : R.G.PosDef
  up : Under J R.G
  e0 : ∀ a, 0 ≤ R.ε a
  eC : ∀ a x, (R.E a ⬝ᵥ x) ^ 2 ≤ R.ε a * (x ⬝ᵥ R.G *ᵥ x - x ⬝ᵥ J *ᵥ x)
  eq : ∀ a, R.q a - p a - (R.G - J) *ᵥ g a = R.N a - R.E a

/-- **The potential**: how far the fit in use is ahead of the true table `T` in the squares left, with what its age may still cost. -/
noncomputable def Pot (c : ℝ) (g T : d → k → ℝ) (R : Led d k) : ℝ :=
  ∑ a, (left R.G (R.q a) (T a) - left R.G (R.q a) (g a) + (1 - 1 / (2 * c)) * R.ε a + (2 * c - 1) * ih R.G (R.N a))

/-- The fit in use is the best of the box for the sums it was solved from. -/
def Best (D : ℝ) (J : Matrix k k ℝ) (p g : d → k → ℝ) : Prop := ∀ a, ∀ x ∈ Box D, left J (p a) (g a) + (x - g a) ⬝ᵥ J *ᵥ (x - g a) ≤ left J (p a) x

lemma pot_ge {R : Led d k} (h : Ok J p g R) (hc : 1 < c) (fr : Under R.G (c • J)) (hJ : J.PosDef) (hb : Best D J p g) {x : d → k → ℝ} (hx : ∀ a, x a ∈ Box D) :
    ∑ a, (left R.G (R.q a) (T a) - left R.G (R.q a) (x a)) ≤ Pot c g T R :=
  sum_le_sum fun a _ => by
    have := behind h.pos hc fr (h.e0 a) (h.eC a) (h.eq a) (fun y => form_symm hJ y (g a)) (hb a (x a) (hx a)); linarith

lemma pot_nonneg {R : Led d k} (h : Ok J p g R) (hc : 1 < c) (fr : Under R.G (c • J)) (hJ : J.PosDef) (hb : Best D J p g) (hT : ∀ a, T a ∈ Box D) : 0 ≤ Pot c g T R := by
  simpa using pot_ge (T := T) h hc fr hJ hb hT

lemma up_ok {R : Led d k} (h : Ok J p g R) (f : k → ℝ) (F y : d → ℝ) : Ok J p g (up g f F y R) := by
  refine ⟨row_pos h.pos f, fun x => (h.up x).trans (row_up _ f x), fun a => add_nonneg (h.e0 a) (sq_nonneg _), fun a x => row_err (h.e0 a) h.up (h.eC a) f _ x, fun a => ?_⟩
  have h1 := h.eq a
  have e : (R.G + vecMulVec f f - J) *ᵥ g a = (R.G - J) *ᵥ g a + (g a ⬝ᵥ f) • f := by
    rw [add_sub_right_comm, add_mulVec, vecMulVec_mulVec, dotProduct_comm f]; simp
  simp only [up]
  rw [e]
  calc _ = (R.q a - p a - (R.G - J) *ᵥ g a) + (y a • f - (g a ⬝ᵥ f) • f) := by abel
    _ = _ := by rw [h1]; simp only [sub_smul]; abel

/-- The noise is multiplied by this at output `a`. -/
noncomputable def lev (c : ℝ) (g T : d → k → ℝ) (f : k → ℝ) (F : d → ℝ) (R : Led d k) (a : d) : ℝ :=
  2 * ((F a - T a ⬝ᵥ f) + (g a ⬝ᵥ f - F a) + (2 * c - 1) * (R.N a ⬝ᵥ (R.G + vecMulVec f f)⁻¹ *ᵥ f))

lemma up_pot {R : Led d k} (h : R.G.PosDef) (hc : 1 < c) (f : k → ℝ) (F y : d → ℝ) :
    Pot c g T (up g f F y R) ≤ Pot c g T R + ∑ a, ((F a - T a ⬝ᵥ f) ^ 2 - (g a ⬝ᵥ f - F a) ^ 2 / (2 * c) + lev c g T f F R a * (y a - F a) + (2 * c - 1) * (Real.log (R.G + vecMulVec f f).det - Real.log R.G.det) * (y a - F a) ^ 2) := by
  rw [Pot, Pot, ← sum_add_distrib]
  refine sum_le_sum fun a _ => ?_
  simp only [up, left_row, lev]
  have h1 := ih_add (row_pos h f) (R.N a) f (y a - F a)
  have h2 := ih_anti h (row_pos h f) (row_up _ f) (R.N a)
  have h3 := mul_le_mul_of_nonneg_left (row_log h f) (sq_nonneg (y a - F a))
  have h4 : ih (R.G + vecMulVec f f) (R.N a + (y a - F a) • f) ≤ ih R.G (R.N a) + 2 * (y a - F a) * (R.N a ⬝ᵥ (R.G + vecMulVec f f)⁻¹ *ᵥ f) + (y a - F a) ^ 2 * (Real.log (R.G + vecMulVec f f).det - Real.log R.G.det) := by linarith
  have h5 := mul_le_mul_of_nonneg_left h4 (show 0 ≤ 2 * c - 1 by linarith)
  have e : (g a ⬝ᵥ f - F a) ^ 2 / (2 * c) = 1 / (2 * c) * (g a ⬝ᵥ f - F a) ^ 2 := by ring
  rw [e]; nlinarith

lemma bell_int (v : ℝ≥0) (μ s t : ℝ) : Integrable (fun x : ℝ => s * (x - μ) + t * (x - μ) ^ 2) (gaussianReal μ v) ∧ ∫ x, (s * (x - μ) + t * (x - μ) ^ 2) ∂gaussianReal μ v = t * v := by
  have m1 : MemLp (fun x : ℝ => x) 2 (gaussianReal μ v) := memLp_id_gaussianReal 2
  have m2 : MemLp (fun x : ℝ => x - μ) 2 (gaussianReal μ v) := m1.sub (memLp_const μ)
  have i1 : Integrable (fun x : ℝ => x - μ) (gaussianReal μ v) := m2.integrable one_le_two
  have i2 : Integrable (fun x : ℝ => (x - μ) ^ 2) (gaussianReal μ v) := m2.integrable_sq
  refine ⟨(i1.const_mul s).add (i2.const_mul t), ?_⟩
  rw [integral_add (i1.const_mul s) (i2.const_mul t), integral_const_mul, integral_const_mul]
  have e1 : ∫ x, (x - μ) ∂gaussianReal μ v = 0 := by
    rw [integral_sub (m1.integrable one_le_two) (integrable_const _), integral_id_gaussianReal]; simp
  have e2 : ∫ x, (x - μ) ^ 2 ∂gaussianReal μ v = v := by
    have := variance_eq_integral (μ := gaussianReal μ v) (X := fun x => x) measurable_id.aemeasurable
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at this; exact this.symm
  rw [e1, e2]; ring

lemma ball_int (v : ℝ≥0) (F : d → ℝ) (a : d) (s t : ℝ) : Integrable (fun y : d → ℝ => s * (y a - F a) + t * (y a - F a) ^ 2) (OwnMoves.ball v F) ∧ ∫ y, (s * (y a - F a) + t * (y a - F a) ^ 2) ∂OwnMoves.ball v F = t * v := by
  have mp : (OwnMoves.ball v F).map (fun y : d → ℝ => y a) = gaussianReal (F a) v := (measurePreserving_eval (fun i => gaussianReal (F i) v) a).map_eq
  obtain ⟨h1, h2⟩ := bell_int v (F a) s t
  rw [← mp] at h1 h2
  refine ⟨h1.comp_measurable (measurable_pi_apply a), ?_⟩
  rw [integral_map (measurable_pi_apply a).aemeasurable (by fun_prop)] at h2
  exact h2

/-- **One step in the mean.** The potential, with what is still to learn beside it, pays for the squared error of the forecast; it is fed by the misfit alone. -/
lemma step_mean {R : Led d k} (h : Ok J p g R) (hc : 1 < c) (hJ : J.PosDef) (hb : Best D J p g) (hT : ∀ a, T a ∈ Box D) {f : k → ℝ} (F : d → ℝ) (fr : Under (R.G + vecMulVec f f) (c • J))
    {v : ℝ≥0} {U K m : ℝ} (hU : Real.log (R.G + vecMulVec f f).det ≤ U) (hK : 0 ≤ K) (hm : ∑ a, (F a - T a ⬝ᵥ f) ^ 2 ≤ m) :
    ∫⁻ y, ENNReal.ofReal (Pot c g T (up g f F y R) + (2 * c - 1) * v * Fintype.card d * (U - Real.log (up g f F y R).G.det) + (K + (∑ a, (g a ⬝ᵥ f - F a) ^ 2) / (2 * c))) ∂OwnMoves.ball v F
      ≤ ENNReal.ofReal (Pot c g T R + (2 * c - 1) * v * Fintype.card d * (U - Real.log R.G.det) + K + m) := by
  set L := Real.log (R.G + vecMulVec f f).det - Real.log R.G.det with hL
  let Z : (d → ℝ) → ℝ := fun y => (Pot c g T R + (2 * c - 1) * v * Fintype.card d * (U - Real.log (R.G + vecMulVec f f).det) + K + ∑ a, (F a - T a ⬝ᵥ f) ^ 2) + ∑ a, (lev c g T f F R a * (y a - F a) + (2 * c - 1) * L * (y a - F a) ^ 2)
  have iS := integrable_finsetSum univ fun a _ => (ball_int v F a (lev c g T f F R a) ((2 * c - 1) * L)).1
  have iZ : Integrable Z (OwnMoves.ball v F) := (integrable_const _).add iS
  have cc : 0 ≤ 2 * c - 1 := by linarith
  have le : ∀ y, Pot c g T (up g f F y R) + (2 * c - 1) * v * Fintype.card d * (U - Real.log (up g f F y R).G.det) + (K + (∑ a, (g a ⬝ᵥ f - F a) ^ 2) / (2 * c)) ≤ Z y := fun y => by
    have := up_pot (g := g) (T := T) h.pos hc f F y
    simp only [add_assoc, sub_eq_add_neg, sum_add_distrib, sum_neg_distrib, ← sum_div] at this
    simp only [Z, sum_add_distrib]
    change _ + _ * (U - Real.log (R.G + vecMulVec f f).det) + _ ≤ _
    rw [hL]; simp only [sub_eq_add_neg] at this ⊢; linarith
  have nn : ∀ y, 0 ≤ Z y := fun y => by
    refine le_trans ?_ (le y)
    have h1 := pot_nonneg (T := T) (c := c) (up_ok h f F y) hc fr hJ hb hT
    have h2 : 0 ≤ U - Real.log (up g f F y R).G.det := sub_nonneg.2 hU
    have h3 : 0 ≤ (∑ a, (g a ⬝ᵥ f - F a) ^ 2) / (2 * c) := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (by linarith)
    have h4 : 0 ≤ (2 * c - 1) * v * Fintype.card d * (U - Real.log (up g f F y R).G.det) := mul_nonneg (by positivity) h2
    linarith
  refine (lintegral_mono fun y => ENNReal.ofReal_le_ofReal (le y)).trans ?_
  rw [← ofReal_integral_eq_lintegral_ofReal iZ (.of_forall nn)]
  refine ENNReal.ofReal_le_ofReal ?_
  simp only [Z]
  rw [integral_add (integrable_const _) iS, integral_const, probReal_univ, one_smul, integral_finsetSum _ fun a _ => (ball_int v F a (lev c g T f F R a) ((2 * c - 1) * L)).1]
  simp only [fun a => (ball_int v F a (lev c g T f F R a) ((2 * c - 1) * L)).2]
  rw [sum_const, card_univ, nsmul_eq_mul, hL]; linarith
end Ledger

/-! ## The account along a path -/

section Along
variable {lam c D : ℝ} {J : Matrix k k ℝ} {p g T : d → k → ℝ} {Θ : Type*} [MeasurableSpace Θ]

/-- A mean along a path one place longer, the last one taken first. No more is asked of what is meant. -/
lemma path_le {X : Type*} [MeasurableSpace X] (K : ∀ m, Kernel (Θ × (Fin m → X)) X) [∀ m, IsMarkovKernel (K m)] (n : ℕ) (θ : Θ) (f : (Fin (n + 1) → X) → ℝ≥0∞) :
    ∫⁻ o, f o ∂OwnMoves.path K (n + 1) θ ≤ ∫⁻ x, ∫⁻ y, f (OwnMoves.more n (x, y)) ∂K n (θ, x) ∂OwnMoves.path K n θ := by
  obtain ⟨h, mh, hf, he⟩ := exists_measurable_le_lintegral_eq (OwnMoves.path K (n + 1) θ) f
  rw [he, OwnMoves.path_succ, lintegral_map mh (OwnMoves.more_meas n), Measure.lintegral_compProd (f := fun a => h (OwnMoves.more n a)) (mh.comp (OwnMoves.more_meas n))]
  exact lintegral_mono fun x => lintegral_mono fun y => hf _

/-- The account after `n` steps of the path `o`. `f`: the features, `F`: the drifts, by what was met before. -/
def run (g : d → k → ℝ) (f : ∀ m, (Fin m → d → ℝ) → k → ℝ) (F : ∀ m, (Fin m → d → ℝ) → d → ℝ) (R : Led d k) : ∀ n, (Fin n → d → ℝ) → Led d k
  | 0, _ => R
  | n + 1, o => up g (f n fun i => o i.castSucc) (F n fun i => o i.castSucc) (o (Fin.last n)) (run g f F R n fun i => o i.castSucc)

variable {f : ∀ m, (Fin m → d → ℝ) → k → ℝ} {F : ∀ m, (Fin m → d → ℝ) → d → ℝ} {R : Led d k}

lemma run_more (n : ℕ) (x : Fin n → d → ℝ) (y : d → ℝ) : run g f F R (n + 1) (OwnMoves.more n (x, y)) = up g (f n x) (F n x) y (run g f F R n x) := by
  have e1 : (fun i : Fin n => OwnMoves.more n (x, y) i.castSucc) = x := funext fun i => by simp [OwnMoves.more]
  have e2 : OwnMoves.more n (x, y) (Fin.last n) = y := by simp [OwnMoves.more]
  rw [run, e1, e2]

lemma run_ok (h : Ok J p g R) : ∀ n o, Ok J p g (run g f F R n o)
  | 0, _ => h
  | n + 1, _ => up_ok (run_ok h n _) _ _ _

lemma run_grow (hf : ∀ m x, f m x ⬝ᵥ f m x ≤ 1) : ∀ n o x, x ⬝ᵥ (run g f F R n o).G *ᵥ x ≤ x ⬝ᵥ R.G *ᵥ x + n * (x ⬝ᵥ x)
  | 0, _, x => by simp [run]
  | n + 1, o, x => by
    have h1 := run_grow hf n (fun i => o i.castSucc) x
    change x ⬝ᵥ (_ + vecMulVec _ _) *ᵥ x ≤ _
    rw [row_form]
    have h2 : (f n (fun i => o i.castSucc) ⬝ᵥ x) ^ 2 ≤ (f n (fun i => o i.castSucc) ⬝ᵥ f n fun i => o i.castSucc) * (x ⬝ᵥ x) := by
      simpa only [dotProduct, ← sq] using sum_mul_sq_le_sq_mul_sq univ (f n fun i => o i.castSucc) x
    have h3 : 0 ≤ x ⬝ᵥ x := sum_nonneg fun _ _ => mul_self_nonneg _
    push_cast; nlinarith [hf n fun i => o i.castSucc]

lemma run_trace (hf : ∀ m x, f m x ⬝ᵥ f m x ≤ 1) : ∀ n o, (run g f F R n o).G.trace ≤ R.G.trace + n
  | 0, _ => by simp [run]
  | n + 1, o => by
    have h1 := run_trace hf n fun i => o i.castSucc
    change Matrix.trace (_ + vecMulVec _ _) ≤ _
    rw [trace_add, trace_vecMulVec]; push_cast; linarith [hf n fun i => o i.castSucc]

lemma run_sums : ∀ n o, (run g f F R n o).G = R.G + ∑ i : Fin n, vecMulVec (f i (OwnMoves.past i o)) (f i (OwnMoves.past i o)) ∧ ∀ a, (run g f F R n o).q a = R.q a + ∑ i : Fin n, o i a • f i (OwnMoves.past i o)
  | 0, _ => by simp [run]
  | n + 1, o => by
    obtain ⟨h1, h2⟩ := run_sums n fun i => o i.castSucc
    constructor
    · rw [Fin.sum_univ_castSucc, ← add_assoc]; change _ + vecMulVec _ _ = _; rw [h1]; rfl
    · intro a; rw [Fin.sum_univ_castSucc, ← add_assoc]; change _ + _ • _ = _; rw [h2]; rfl

/-- The squared errors of the forecast in use along the path. -/
def wrong (g : d → k → ℝ) (f : ∀ m, (Fin m → d → ℝ) → k → ℝ) (F : ∀ m, (Fin m → d → ℝ) → d → ℝ) (n : ℕ) (o : Fin n → d → ℝ) : ℝ := ∑ i : Fin n, ∑ a, (g a ⬝ᵥ f i (OwnMoves.past i o) - F i (OwnMoves.past i o) a) ^ 2

lemma wrong_more (n : ℕ) (x : Fin n → d → ℝ) (y : d → ℝ) : wrong g f F (n + 1) (OwnMoves.more n (x, y)) = wrong g f F n x + ∑ a, (g a ⬝ᵥ f n x - F n x a) ^ 2 := by
  rw [wrong, Fin.sum_univ_castSucc]
  congr 1
  · exact sum_congr rfl fun i _ => by rw [OwnMoves.past_more]; rfl
  · rw [OwnMoves.past_last]; rfl

/-- **An episode in the mean**, `n` steps of it. -/
theorem along (K : ∀ m, Kernel (Θ × (Fin m → d → ℝ)) (d → ℝ)) [∀ m, IsMarkovKernel (K m)] (θ : Θ) {v : ℝ≥0} (hK : ∀ m x, K m (θ, x) = OwnMoves.ball v (F m x))
    (h : Ok J p g R) (hc : 1 < c) (hJ : J.PosDef) (hb : Best D J p g) (hT : ∀ a, T a ∈ Box D) {H : ℕ} (fr : ∀ n ≤ H, ∀ o, Under (run g f F R n o).G (c • J))
    {U m : ℝ} (hU : ∀ n ≤ H, ∀ o, Real.log (run g f F R n o).G.det ≤ U) (m0 : 0 ≤ m) (hm : ∀ n x, ∑ a, (F n x a - T a ⬝ᵥ f n x) ^ 2 ≤ m) {K₀ : ℝ} (k0 : 0 ≤ K₀) : ∀ n ≤ H,
    ∫⁻ o, ENNReal.ofReal (Pot c g T (run g f F R n o) + (2 * c - 1) * v * Fintype.card d * (U - Real.log (run g f F R n o).G.det) + K₀ + wrong g f F n o / (2 * c)) ∂OwnMoves.path K n θ
      ≤ ENNReal.ofReal (Pot c g T R + (2 * c - 1) * v * Fintype.card d * (U - Real.log R.G.det) + K₀ + n * m) := by
  intro n
  induction n generalizing K₀ with
  | zero => intro _; simp [OwnMoves.path, run, wrong]
  | succ n ih =>
    intro hn
    refine (path_le K n θ _).trans ((lintegral_mono fun x => ?_).trans ((ih (K₀ := K₀ + m) (by linarith) (by omega)).trans (ENNReal.ofReal_le_ofReal (by push_cast; linarith))))
    rw [hK]
    have w0 : 0 ≤ wrong g f F n x / (2 * c) := div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (by linarith)
    have key := step_mean (T := T) (run_ok (f := f) (F := F) h n x) hc hJ hb hT (f := f n x) (F n x) (v := v) (U := U) (K := K₀ + wrong g f F n x / (2 * c)) (m := m)
      (by have := fr (n + 1) hn (OwnMoves.more n (x, 0)); rwa [run_more] at this) (by have := hU (n + 1) hn (OwnMoves.more n (x, 0)); rwa [run_more] at this) (by linarith) (hm n x)
    refine (le_of_eq (lintegral_congr fun y => ?_)).trans (key.trans (ENNReal.ofReal_le_ofReal (by linarith)))
    rw [run_more, wrong_more, add_div]; congr 1; ring
end Along

/-! ## What is wrong over a life, looked at from its start -/

section Ahead
open OneLineMemory OwnMemory
universe u
variable {W U : Type*} {O S : Type u} {ι d' k' : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S] [Fintype ι] [Fintype d'] [Fintype k'] {B : Body W U O} {M b ζ : ℝ}

/-- What the forecasts will be wrong by in the next `n` episodes, from the world `w` and the state `s`. -/
noncomputable def ahead (T : Told B S ι d' k' M b ζ) (wr : Rule (S × O) S) : ℕ → (ℕ → Rule S U) → W × S → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, act, x => ENNReal.ofReal (OwnForecast.off B.see (T.e x.2) x.1 ((act 0).1 x.2)) + ∫⁻ o, ahead T wr n (fun m => act (m + 1)) (x.1, wr.1 (x.2, o)) ∂B.see (x.1, (act 0).1 x.2)

variable (T : Told B S ι d' k' M b ζ) (wr : Rule (S × O) S)

lemma ahead_meas : ∀ n act, Measurable (ahead T wr n act)
  | 0, _ => measurable_const
  | n + 1, act => by
    have m1 : Measurable fun x : W × S => ENNReal.ofReal (OwnForecast.off B.see (T.e x.2) x.1 ((act 0).1 x.2)) :=
      ((off_meas T).comp (f := fun x : W × S => ((x.2, x.1), (act 0).1 x.2)) (by have := (act 0).2; fun_prop)).ennreal_ofReal
    have m2 := ahead_meas n fun m => act (m + 1)
    have m3 : Measurable fun q : (W × S) × O => ahead T wr n (fun m => act (m + 1)) (q.1.1, wr.1 (q.1.2, q.2)) := m2.comp (by have := wr.2; fun_prop)
    exact m1.add (Measurable.lintegral_kernel_prod_right' (κ := B.see.comap _ (way_meas (act 0))) m3)

lemma lived_shift (μ : Measure (W × S)) (act : ℕ → Rule S U) (wrs : ℕ → Rule (S × O) S) : ∀ m, lived B μ act wrs (m + 1) = lived B (OneLineMemory.left (told B μ (act 0)) (wrs 0)) (fun m => act (m + 1)) (fun m => wrs (m + 1)) m
  | 0 => rfl
  | m + 1 => by rw [lived, lived_shift μ act wrs m]; rfl

lemma astray_ahead : ∀ (n : ℕ) (act : ℕ → Rule S U) (μ : Measure (W × S)) [IsProbabilityMeasure μ], astray T μ act (fun _ => wr) n = ∫⁻ x, ahead T wr n act x ∂μ
  | 0, _, _, _ => by simp [astray, ahead]
  | n + 1, act, μ, _ => by
    have ih := astray_ahead n (fun m => act (m + 1)) (OneLineMemory.left (told B μ (act 0)) wr)
    have m1 : Measurable fun x : W × S => ENNReal.ofReal (OwnForecast.off B.see (T.e x.2) x.1 ((act 0).1 x.2)) :=
      ((off_meas T).comp (f := fun x : W × S => ((x.2, x.1), (act 0).1 x.2)) (by have := (act 0).2; fun_prop)).ennreal_ofReal
    have m2 := ahead_meas T wr n fun m => act (m + 1)
    rw [astray, sum_range_succ', add_comm]
    have e : ∑ m ∈ range n, errs T (lived B μ act (fun _ => wr) (m + 1)) (act (m + 1)) = astray T (OneLineMemory.left (told B μ (act 0)) wr) (fun m => act (m + 1)) (fun _ => wr) n :=
      sum_congr rfl fun m _ => by rw [lived_shift]
    rw [e, ih, lint_left _ _ m2, lint_told μ (act 0) (F := fun x : W × (S × O) => ahead T wr n (fun m => act (m + 1)) (x.1, wr.1 x.2)) (m2.comp (left_meas wr))]
    simp only [ahead]
    rw [lintegral_add_left m1]; rfl
end Ahead

/-! ## The body and its memory -/

section Body
open OneLineMemory OwnMoves
variable {W Z : Type*} {U : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace Z]

/-- **A real body**: `H` acts an episode, each next place `f w (place, act)` and chance `N(0, v I)`. In each world the drift is within `ζ` widths of a table `T w` of known features `φ`. The table isn't known; its entries are at most `D`, its squares sum to at most `S`. The pay is any function of the way and the whole path in `[0, M]`, and `best w` is the way that is paid most in the world `w`. -/
structure Real (W U Z d k : Type*) [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace Z] [Fintype d] [Fintype k] (H : ℕ) (v : ℝ≥0) (M D S ζ : ℝ) where
  x₀ : d → ℝ
  act : ∀ m, U × (Fin m → d → ℝ) → Z
  mact : ∀ m, Measurable (act m)
  f : W → (d → ℝ) × Z → d → ℝ
  mf : Measurable fun q : W × ((d → ℝ) × Z) => f q.1 q.2
  φ : (d → ℝ) × Z → k → ℝ
  mφ : Measurable φ
  short : ∀ z, φ z ⬝ᵥ φ z ≤ 1
  T : W → Matrix d k ℝ
  mT : ∀ i a, Measurable fun w => T w i a
  bound : ∀ w i a, |T w i a| ≤ D
  size : ∀ w, ∑ i, T w i ⬝ᵥ T w i ≤ S
  fit : ∀ w z, OwnForecast.len (f w z - T w *ᵥ φ z) ≤ ζ * √(v : ℝ)
  R : U × (Fin H → d → ℝ) → ℝ
  mR : Measurable R
  R0 : ∀ x, 0 ≤ R x
  R1 : ∀ x, R x ≤ M
  best : W → U
  mbest : Measurable best
  top : ∀ w u, ∫ o, R (u, o) ∂OwnMoves.lived x₀ mact mf v H (w, u) ≤ ∫ o, R (best w, o) ∂OwnMoves.lived x₀ mact mf v H (w, best w)

/-- What an episode shows: the way that was gone, and the path. -/
noncomputable def shown {W' : Type*} [MeasurableSpace W'] (K : Kernel (W' × U) (Fin H → d → ℝ)) : Kernel (W' × U) (U × (Fin H → d → ℝ)) := Kernel.deterministic Prod.snd measurable_snd ×ₖ K

variable {W' : Type*} [MeasurableSpace W'] {H : ℕ}
instance (K : Kernel (W' × U) (Fin H → d → ℝ)) [IsMarkovKernel K] : IsMarkovKernel (shown K) := by unfold shown; infer_instance
lemma shown_apply (K : Kernel (W' × U) (Fin H → d → ℝ)) [IsMarkovKernel K] (w : W') (u : U) : shown K (w, u) = (K (w, u)).map (Prod.mk u) := by
  rw [shown, Kernel.prod_apply, Kernel.deterministic_apply, Measure.dirac_prod]

variable [MeasurableSingletonClass U]
lemma shown_int (K : Kernel (W' × U) (Fin H → d → ℝ)) [IsMarkovKernel K] (w : W') (u : U) (g : U × (Fin H → d → ℝ) → ℝ) : ∫ o, g o ∂shown K (w, u) = ∫ o, g (u, o) ∂K (w, u) := by
  rw [shown_apply, (measurableEmbedding_prodMk_left u).integral_map]
lemma shown_lint (K : Kernel (W' × U) (Fin H → d → ℝ)) [IsMarkovKernel K] (w : W') (u : U) (g : U × (Fin H → d → ℝ) → ℝ≥0∞) : ∫⁻ o, g o ∂shown K (w, u) = ∫⁻ o, g (u, o) ∂K (w, u) := by
  rw [shown_apply, (measurableEmbedding_prodMk_left u).lintegral_map]

lemma path_same {X Θ Θ' : Type*} [MeasurableSpace X] [MeasurableSpace Θ] [MeasurableSpace Θ'] (K : ∀ m, Kernel (Θ × (Fin m → X)) X) [∀ m, IsMarkovKernel (K m)] (K' : ∀ m, Kernel (Θ' × (Fin m → X)) X) [∀ m, IsMarkovKernel (K' m)] {θ : Θ} {θ' : Θ'}
    (h : ∀ m x, K m (θ, x) = K' m (θ', x)) : ∀ n, path K n θ = path K' n θ'
  | 0 => rfl
  | n + 1 => by
    have e : (K n).sectR θ = (K' n).sectR θ' := Kernel.ext fun x => h n x
    rw [path_succ, path_succ, path_same K K' h n, e]

variable {v : ℝ≥0} {M D S ζ : ℝ} (Q : Real W U Z d k H v M D S ζ)

/-- The path that is lived. -/
noncomputable def Real.live : Kernel (W × U) (Fin H → d → ℝ) := OwnMoves.lived Q.x₀ Q.mact Q.mf v H
instance : IsMarkovKernel Q.live := by unfold Real.live; infer_instance

/-- What the way `u` is paid in the world `w`, in the mean. -/
noncomputable def Real.paid (x : W × U) : ℝ := ∫ o, Q.R (x.2, o) ∂Q.live x

lemma Real.paid_meas : Measurable Q.paid :=
  (StronglyMeasurable.integral_kernel_prod_right' (κ := Q.live) (f := fun q : (W × U) × (Fin H → d → ℝ) => Q.R (q.1.2, q.2)) (Q.mR.comp (by fun_prop)).stronglyMeasurable).measurable

/-- It as a `Body`: an episode loses what the best way of the world is paid more, and shows the way that was gone and the path. -/
noncomputable def Real.body : Body W U (U × (Fin H → d → ℝ)) where
  lack x := ENNReal.ofReal (Q.paid (x.1, Q.best x.1) - Q.paid x)
  meas := ((Q.paid_meas.comp (by have := Q.mbest; fun_prop : Measurable fun x : W × U => (x.1, Q.best x.1))).sub Q.paid_meas).ennreal_ofReal
  see := shown Q.live
  one := inferInstance

/-- **The memory**: the table and the sums `∑ y φ`, one for each output, as they are now; and both as they were when the fit in use was solved. All of a life is written into these. -/
abbrev Mem (d k : Type) := ((k → k → ℝ) × (d → k → ℝ)) × ((k → k → ℝ) × (d → k → ℝ))

/-- The fit in use, by the sums it was solved from. -/
noncomputable def used (lam D : ℝ) (s : Mem d k) : d → k → ℝ := fun a => solve lam D (s.2.1 : Matrix k k ℝ) (s.2.2 a)

lemma used_meas {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) (a : d) (i : k) : Measurable fun s : Mem d k => used lam D s a i := by
  have h1 : Measurable fun s : Mem d k => (s.2.1, s.2.2 a) := (measurable_fst.comp measurable_snd).prodMk ((measurable_pi_apply a).comp (measurable_snd.comp measurable_snd))
  have h2 := (solve_meas (k := k) hl hD).comp h1
  exact (measurable_pi_apply i).comp h2

lemma used_le {lam : ℝ} (hD : 0 ≤ D) (s : Mem d k) (a : d) (i : k) : |used lam D s a i| ≤ D := by
  have := solve_box (lam := lam) hD (s.2.1 : Matrix k k ℝ) (s.2.2 a); exact abs_le.2 ⟨this.1 i, this.2 i⟩

/-- What the memory tells of the next place. -/
noncomputable def forecast (lam : ℝ) (φ : (d → ℝ) × Z → k → ℝ) (D : ℝ) (s : Mem d k) (z : (d → ℝ) × Z) : d → ℝ := guess (used lam D s) φ z

lemma forecast_meas {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) : Measurable fun q : Mem d k × ((d → ℝ) × Z) => forecast lam Q.φ D q.1 q.2 :=
  measurable_pi_iff.2 fun a => Finset.measurable_sum _ fun i _ => ((used_meas hl hD a i).comp measurable_fst).mul ((measurable_pi_apply i).comp (Q.mφ.comp measurable_snd))

/-- The bound on every forecast: tables, features and fits are bounded, so no forecast is off by more, in widths of the chance. -/
lemma short_far {G : Matrix d k ℝ} (hv : v ≠ 0) (hD : 0 ≤ D) (hG : ∀ i a, |G i a| ≤ D) (w : W) (z : (d → ℝ) × Z) :
    OwnForecast.len (Q.f w z - guess G Q.φ z) ≤ (ζ + 2 * D * √(Fintype.card d * Fintype.card k / v)) * √(v : ℝ) := by
  have v0 : (0 : ℝ) < v := by positivity
  have h1 : Q.f w z - guess G Q.φ z = (Q.f w z - Q.T w *ᵥ Q.φ z) + (Q.T w - G) *ᵥ Q.φ z := by rw [sub_mulVec, guess]; abel
  have h2 : ∀ i, (((Q.T w - G) *ᵥ Q.φ z) i) ^ 2 ≤ Fintype.card k * (2 * D) ^ 2 := fun i => by
    have c1 : (((Q.T w - G) *ᵥ Q.φ z) i) ^ 2 ≤ (∑ a, (Q.T w i a - G i a) ^ 2) * ∑ a, Q.φ z a ^ 2 := sum_mul_sq_le_sq_mul_sq univ (fun a => Q.T w i a - G i a) (Q.φ z)
    have c2 : ∑ a, Q.φ z a ^ 2 ≤ 1 := by have := Q.short z; simpa only [dotProduct, ← sq] using this
    have c3 : ∑ a, (Q.T w i a - G i a) ^ 2 ≤ Fintype.card k * (2 * D) ^ 2 := by
      refine (sum_le_sum fun a _ => show _ ≤ (2 * D) ^ 2 from sq_le_sq' ?_ ?_).trans (by simp)
      · linarith [(abs_le.1 (Q.bound w i a)).1, (abs_le.1 (hG i a)).2]
      · linarith [(abs_le.1 (Q.bound w i a)).2, (abs_le.1 (hG i a)).1]
    exact c1.trans ((mul_le_of_le_one_right (sum_nonneg fun _ _ => sq_nonneg _) c2).trans c3)
  have h3 : OwnForecast.len ((Q.T w - G) *ᵥ Q.φ z) ≤ 2 * D * √(Fintype.card d * Fintype.card k / v) * √(v : ℝ) := by
    rw [mul_assoc, ← Real.sqrt_mul (by positivity), div_mul_cancel₀ _ v0.ne']
    refine (abs_le_of_sq_le_sq' ?_ (by positivity)).2
    rw [OwnForecast.len_sq, mul_pow, Real.sq_sqrt (by positivity)]
    calc OwnForecast.sq ((Q.T w - G) *ᵥ Q.φ z) = ∑ i, (((Q.T w - G) *ᵥ Q.φ z) i) ^ 2 := sum_congr rfl fun i _ => (pow_two _).symm
      _ ≤ ∑ _ : d, Fintype.card k * (2 * D) ^ 2 := sum_le_sum fun i _ => h2 i
      _ = _ := by rw [sum_const, card_univ, nsmul_eq_mul]; ring
  rw [h1, add_mul]
  refine le_trans ?_ (add_le_add (Q.fit w z) h3)
  unfold OwnForecast.len; rw [WithLp.toLp_add]; exact norm_add_le _ _

/-- What the memory tells of the path. -/
noncomputable def Real.tale {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) : Kernel (Mem d k × U) (Fin H → d → ℝ) := OwnMoves.lived Q.x₀ Q.mact (forecast_meas Q hl hD) v H
instance {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) : IsMarkovKernel (Q.tale hl hD) := by unfold Real.tale; infer_instance

lemma tale_same {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) (s : Mem d k) (u : U) : Q.tale hl hD (s, u) = OwnMoves.told Q.x₀ Q.mact (guess_meas Q.mφ (used lam D s)) v H u := by
  unfold Real.tale OwnMoves.lived OwnMoves.told
  exact path_same _ _ (fun m x => by rw [chance_apply, chance_apply]; rfl) H

omit [DecidableEq k] [MeasurableSpace U] [MeasurableSingletonClass U] in
lemma len_le_one {f : k → ℝ} (h : f ⬝ᵥ f ≤ 1) (a : k) : |f a| ≤ 1 := by
  have h1 : f a * f a ≤ f ⬝ᵥ f := single_le_sum (f := fun a => f a * f a) (fun _ _ => mul_self_nonneg _) (mem_univ a)
  exact abs_le_one_iff_mul_self_le_one.2 (h1.trans h)

/-- **This memory is one of `BamdpOwnMemory`'s**: at every state, met or not, what it tells is linear in the features and off by at most `b`, for every fit is among bounded readouts. -/
noncomputable def Real.told (hv : v ≠ 0) (M0 : 0 ≤ M) {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) {b : ℝ} (hb : ζ + 2 * D * √(Fintype.card d * Fintype.card k / v) ≤ b) :
    OwnMemory.Told Q.body (Mem d k) (Fin H) d k M b ζ where
  pay x := Q.R x.2
  best := Q.best
  tale := shown (Q.tale hl hD)
  markov := inferInstance
  e s w i x := miss Q.x₀ v H Q.act Q.f (guess (used lam D s) Q.φ) w i x.2
  A s w := (√(v : ℝ))⁻¹ • (Q.T w - Matrix.of (used lam D s))
  φ _ i x := Q.φ (spot Q.x₀ Q.act i (x.2.1, past i x.2.2))
  C := 1
  D := (√(v : ℝ))⁻¹ * (D + D)
  mpay := Q.mR.comp measurable_snd
  pay0 _ := Q.R0 _
  pay1 _ := Q.R1 _
  mbest := Q.mbest
  lack w u := by
    unfold OwnForecast.earns
    change _ = ENNReal.ofReal (∫ o, Q.R o ∂shown Q.live (w, Q.best w) - ∫ o, Q.R o ∂shown Q.live (w, u))
    rw [shown_int, shown_int]; rfl
  top w u := by
    unfold OwnForecast.earns
    change ∫ o, Q.R o ∂shown Q.live (w, u) ≤ ∫ o, Q.R o ∂shown Q.live (w, Q.best w)
    rw [shown_int, shown_int]; exact Q.top w u
  tells s := by
    have r0 : 0 ≤ √(v : ℝ) := Real.sqrt_nonneg _
    have key := body_tells Q.x₀ Q.mact Q.mf (guess_meas Q.mφ (used lam D s)) (v := v) (H := H) hv (fun w z => (short_far Q hv hD (used_le hD s) w z).trans (mul_le_mul_of_nonneg_right hb r0)) Q.mR Q.R0 Q.R1 M0
    have e1 : ∀ u, (shown (Q.tale hl hD)).comap (fun u => (s, u)) (by fun_prop) u = (OwnMoves.told Q.x₀ Q.mact (guess_meas Q.mφ (used lam D s)) v H u).map (Prod.mk u) := fun u => by
      rw [Kernel.comap_apply, shown_apply, tale_same]
    constructor
    · intro w u
      have h := within_map (key.nats w u) (measurable_prodMk_left (x := u))
      rw [e1]
      have e2 : OwnForecast.off Q.body.see (fun w i (x : U × (U × (Fin H → d → ℝ))) => miss Q.x₀ v H Q.act Q.f (guess (used lam D s) Q.φ) w i x.2) w u = OwnForecast.off Q.live (miss Q.x₀ v H Q.act Q.f (guess (used lam D s) Q.φ)) w u := by
        unfold OwnForecast.off; exact shown_int Q.live w u _
      rw [e2]
      change OwnForecast.Within (shown Q.live (w, u)) _ _
      rw [shown_apply]; exact h
    · intro w u
      have h := key.first w u
      rw [e1, (measurableEmbedding_prodMk_left u).integral_map, (measurableEmbedding_prodMk_left u).integral_map]
      have e2 : OwnForecast.earns Q.body.see (fun x : U × (U × (Fin H → d → ℝ)) => Q.R x.2) w u = OwnForecast.earns Q.live Q.R w u := by
        unfold OwnForecast.earns; exact shown_int Q.live w u _
      rw [e2]; exact h
  me i r := by
    have h1 : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => spot Q.x₀ Q.act i (x.2.2.1, past i x.2.2.2) :=
      (spot_meas Q.x₀ Q.mact i).comp ((by fun_prop : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => x.2.2.1).prodMk ((past_meas i).comp (by fun_prop)))
    have h2 : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => Q.f x.1.2 (spot Q.x₀ Q.act i (x.2.2.1, past i x.2.2.2)) :=
      Q.mf.comp (f := fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => (x.1.2, spot Q.x₀ Q.act i (x.2.2.1, past i x.2.2.2))) ((by fun_prop : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => x.1.2).prodMk h1)
    have h3 : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => forecast lam Q.φ D x.1.1 (spot Q.x₀ Q.act i (x.2.2.1, past i x.2.2.2)) :=
      (forecast_meas Q hl hD).comp (f := fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => (x.1.1, spot Q.x₀ Q.act i (x.2.2.1, past i x.2.2.2))) ((by fun_prop : Measurable fun x : (Mem d k × W) × (U × (U × (Fin H → d → ℝ))) => x.1.1).prodMk h1)
    exact (((measurable_pi_apply r).comp h2).sub ((measurable_pi_apply r).comp h3)).const_mul _
  he s w i x := by
    have r0 : 0 < √(v : ℝ) := Real.sqrt_pos.2 (by positivity)
    rw [← OwnForecast.len_sq]
    refine pow_le_pow_left₀ (OwnForecast.len_nonneg _) ?_ 2
    rw [miss, len_smul (inv_nonneg.2 r0.le), inv_mul_le_iff₀ r0, mul_comm]
    exact (short_far Q hv hD (used_le hD s) w _).trans (mul_le_mul_of_nonneg_right hb r0.le)
  mφ _ i a := ((measurable_pi_apply a).comp Q.mφ).comp ((spot_meas Q.x₀ Q.mact i).comp ((by fun_prop : Measurable fun x : U × (U × (Fin H → d → ℝ)) => x.2.1).prodMk ((past_meas i).comp (by fun_prop))))
  hφ _ i x a := len_le_one (Q.short _) a
  mA s i a := ((Q.mT i a).sub_const _).const_mul _
  hA s w i a := by
    have r0 : 0 ≤ (√(v : ℝ))⁻¹ := inv_nonneg.2 (Real.sqrt_nonneg _)
    change |(√(v : ℝ))⁻¹ * (Q.T w i a - used lam D s i a)| ≤ _
    rw [abs_mul, abs_of_nonneg r0]
    exact mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add (Q.bound w i a) (used_le hD s i a))) r0
  fit s w i x := by
    have r0 : 0 < √(v : ℝ) := Real.sqrt_pos.2 (by positivity)
    have e : ∀ z, Q.f w z - guess (used lam D s) Q.φ z - (Q.T w - Matrix.of (used lam D s)) *ᵥ Q.φ z = Q.f w z - Q.T w *ᵥ Q.φ z := fun z => by
      rw [sub_mulVec]; exact sub_sub_sub_cancel_right _ _ _
    rw [miss, smul_mulVec, ← smul_sub, len_smul (inv_nonneg.2 r0.le), inv_mul_le_iff₀ r0, mul_comm, e]; exact Q.fit _ _

/-- The features met in an episode. -/
def Real.met (x : U × (Fin H → d → ℝ)) (t : Fin H) : k → ℝ := Q.φ (spot Q.x₀ Q.act t (x.1, past t x.2))

lemma met_meas (t : Fin H) (i : k) : Measurable fun x : U × (Fin H → d → ℝ) => Q.met x t i :=
  ((measurable_pi_apply i).comp Q.mφ).comp ((spot_meas Q.x₀ Q.mact t).comp (measurable_fst.prodMk ((past_meas t).comp measurable_snd)))

/-- The two sums with the rows of one more episode. -/
def Real.sums (x : Mem d k × (U × (Fin H → d → ℝ))) : (k → k → ℝ) × (d → k → ℝ) :=
  (fun i j => x.1.1.1 i j + ∑ t, Q.met x.2 t i * Q.met x.2 t j, fun a i => x.1.1.2 a i + ∑ t, x.2.2 t a * Q.met x.2 t i)

lemma sums_meas : Measurable Q.sums := by
  have h1 : ∀ i j, Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.1.1.1 i j + ∑ t, Q.met x.2 t i * Q.met x.2 t j := fun i j =>
    (by fun_prop : Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.1.1.1 i j).add (Finset.measurable_sum _ fun t _ => ((met_meas Q t i).comp measurable_snd).mul ((met_meas Q t j).comp measurable_snd))
  have h2 : ∀ a i, Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.1.1.2 a i + ∑ t, x.2.2 t a * Q.met x.2 t i := fun a i =>
    (by fun_prop : Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.1.1.2 a i).add (Finset.measurable_sum _ fun t _ => (by fun_prop : Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.2.2 t a).mul ((met_meas Q t i).comp measurable_snd))
  exact (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => h1 i j).prodMk (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun i => h2 a i)

lemma logdet_meas : Measurable fun G : k → k → ℝ => Real.log (Matrix.det (G : Matrix k k ℝ)) := by
  have h : Continuous fun G : Matrix k k ℝ => G.det := continuous_id.matrix_det
  have h' : Continuous fun G : k → k → ℝ => Matrix.det (G : Matrix k k ℝ) := h
  exact Real.measurable_log.comp h'.measurable

open Classical in
/-- **The write**: the rows of the episode go into the sums, and the fit is solved anew if the determinant of the table is by now `κ` times what it was at the last solving. -/
noncomputable def Real.write (κ : ℝ) : Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k) :=
  ⟨fun x => (Q.sums x, if Real.log κ + Real.log (Matrix.det (x.1.2.1 : Matrix k k ℝ)) ≤ Real.log (Matrix.det ((Q.sums x).1 : Matrix k k ℝ)) then Q.sums x else x.1.2),
    (sums_meas Q).prodMk (Measurable.ite (measurableSet_le ((logdet_meas.comp (by fun_prop : Measurable fun x : Mem d k × (U × (Fin H → d → ℝ)) => x.1.2.1)).const_add _) (logdet_meas.comp (measurable_fst.comp (sums_meas Q)))) (sums_meas Q) (by fun_prop))⟩

/-- The drift in the world `w` on the way `u`, and the features there, by what was met before. -/
def Real.drift (w : W) (u : U) (m : ℕ) (x : Fin m → d → ℝ) : d → ℝ := Q.f w (spot Q.x₀ Q.act m (u, x))
def Real.feat (u : U) (m : ℕ) (x : Fin m → d → ℝ) : k → ℝ := Q.φ (spot Q.x₀ Q.act m (u, x))

lemma sums_run {g : d → k → ℝ} {R : Led d k} {s : Mem d k} (h1 : R.G = Matrix.of s.1.1) (h2 : R.q = s.1.2) (w : W) (u : U) (o : Fin H → d → ℝ) :
    (run g (Q.feat u) (Q.drift w u) R H o).G = Matrix.of (Q.sums (s, (u, o))).1 ∧ (run g (Q.feat u) (Q.drift w u) R H o).q = (Q.sums (s, (u, o))).2 := by
  obtain ⟨a1, a2⟩ := run_sums (g := g) (f := Q.feat u) (F := Q.drift w u) (R := R) H o
  constructor
  · rw [a1, h1]; ext i j; simp only [Matrix.add_apply, Matrix.sum_apply, vecMulVec_apply]; rfl
  · funext a; rw [a2, h2]; funext i; simp only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]; rfl

/-- What the errors of one episode are, by the sum along the path. -/
lemma off_wrong (hv : v ≠ 0) (M0 : 0 ≤ M) {lam : ℝ} (hl : 0 < lam) (hD : 0 ≤ D) {b : ℝ} (hb : ζ + 2 * D * √(Fintype.card d * Fintype.card k / v) ≤ b) (s : Mem d k) (w : W) (u : U) :
    ENNReal.ofReal (OwnForecast.off Q.body.see ((Q.told hv M0 hl hD hb).e s) w u) ≤ ∫⁻ o, ENNReal.ofReal (wrong (used lam D s) (Q.feat u) (Q.drift w u) H o / v) ∂Q.live (w, u) := by
  have e1 : OwnForecast.off Q.body.see ((Q.told hv M0 hl hD hb).e s) w u = ∫ o, wrong (used lam D s) (Q.feat u) (Q.drift w u) H o / v ∂Q.live (w, u) := by
    have h0 : OwnForecast.off Q.body.see ((Q.told hv M0 hl hD hb).e s) w u = OwnForecast.off Q.live (miss Q.x₀ v H Q.act Q.f (guess (used lam D s) Q.φ)) w u := by
      unfold OwnForecast.off; exact shown_int Q.live w u _
    rw [h0]; unfold Real.live; rw [off_astray, OwnMoves.astray, ← integral_div]
    refine integral_congr_ae (.of_forall fun o => ?_)
    change _ / _ = wrong _ _ _ H o / _
    congr 1
    refine sum_congr rfl fun i _ => sum_congr rfl fun a _ => ?_
    change (Q.f w _ a - used lam D s a ⬝ᵥ Q.φ _) * (Q.f w _ a - used lam D s a ⬝ᵥ Q.φ _) = (used lam D s a ⬝ᵥ Q.φ _ - Q.f w _ a) ^ 2
    ring
  rw [e1]
  by_cases hi : Integrable (fun o => wrong (used lam D s) (Q.feat u) (Q.drift w u) H o / v) (Q.live (w, u))
  · exact (ofReal_integral_eq_lintegral_ofReal hi (.of_forall fun o => div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) v.2)).le
  · rw [integral_undef hi]; simp

/-- What is still to be paid: the potential, what is still to learn, and the misfit, in widths of the chance. -/
noncomputable def due (Q : Real W U Z d k H v M D S ζ) (c τ : ℝ) (g : d → k → ℝ) (w : W) (R : Led d k) (n : ℕ) : ℝ :=
  Pot c g (Q.T w) R + (2 * c - 1) * v * Fintype.card d * (Fintype.card k * Real.log (τ / Fintype.card k) - Real.log R.G.det) + n * (H * (ζ ^ 2 * v))

variable [Nonempty k]

/-- **The rest of a life**, from any state a life can be in, by any acts. -/
theorem rest (hv : v ≠ 0) (M0 : 0 ≤ M) {lam κ : ℝ} (hl : 0 < lam) (hκ : 1 < κ) (hD : 0 ≤ D) {b : ℝ} (hb : ζ + 2 * D * √(Fintype.card d * Fintype.card k / v) ≤ b) (w : W) {τ : ℝ} :
    ∀ (n : ℕ) (act : ℕ → Rule (Mem d k) U) (s : Mem d k) (R : Led d k), R.G = Matrix.of s.1.1 → R.q = s.1.2 → Ok (Matrix.of s.2.1) s.2.2 (used lam D s) R → (Matrix.of s.2.1).PosDef → Big lam (Matrix.of s.2.1) → Under R.G (κ • Matrix.of s.2.1) → R.G.trace + n * H ≤ τ →
      ahead (Q.told hv M0 hl hD hb) (Q.write κ) n act (w, s) ≤ ENNReal.ofReal (2 * (κ * (1 + H / lam)) / v) * ENNReal.ofReal (due Q (κ * (1 + H / lam)) τ (used lam D s) w R n) := by
  have v0 : (0 : ℝ) < v := by positivity
  have hH : (0 : ℝ) ≤ H := Nat.cast_nonneg _
  have hHl : 0 ≤ (H : ℝ) / lam := div_nonneg hH hl.le
  set c := κ * (1 + H / lam) with hcd
  have hc : 1 < c := by nlinarith
  have k0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have hT : ∀ a, Q.T w a ∈ Box D := fun a => ⟨fun i => (abs_le.1 (Q.bound w a i)).1, fun i => (abs_le.1 (Q.bound w a i)).2⟩
  intro n
  induction n with
  | zero => intro _ _ _ _ _ _ _ _ _ _; simp [ahead]
  | succ n ih =>
    intro act s R h1 h2 ok hJ hbig hu ht
    set u := (act 0).1 s with hud
    set J : Matrix k k ℝ := Matrix.of s.2.1 with hJd
    set g := used lam D s with hg
    have nn : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ x := fun x => sum_nonneg fun _ _ => mul_self_nonneg _
    have best : Best D J s.2.2 g := fun a x hx => by
      obtain ⟨b1, b2⟩ := solve_spec hD hbig (s.2.2 a)
      exact grows (fun y => (mul_nonneg hl.le (nn y)).trans (hbig y)) b1 b2 hx
    have short : ∀ m x, Q.feat u m x ⬝ᵥ Q.feat u m x ≤ 1 := fun m x => Q.short _
    have okr := run_ok (f := Q.feat u) (F := Q.drift w u) ok
    have fr : ∀ m ≤ H, ∀ o, Under (run g (Q.feat u) (Q.drift w u) R m o).G (c • J) := fun m hm o x => by
      have a1 := run_grow (g := g) (F := Q.drift w u) (R := R) short m o x
      have a2 := hu x
      have a3 := hbig x
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul] at a2 ⊢
      have a4 : (m : ℝ) * (x ⬝ᵥ x) ≤ H * (x ⬝ᵥ x) := mul_le_mul_of_nonneg_right (by exact_mod_cast hm) (nn x)
      have a5 : (H : ℝ) * (x ⬝ᵥ x) ≤ H / lam * (x ⬝ᵥ J *ᵥ x) := by
        have := mul_le_mul_of_nonneg_left a3 hHl
        rwa [← mul_assoc, div_mul_cancel₀ _ hl.ne'] at this
      have a6 : 0 ≤ x ⬝ᵥ J *ᵥ x := (mul_nonneg hl.le (nn x)).trans a3
      have a7 : H / lam * (x ⬝ᵥ J *ᵥ x) ≤ κ * (H / lam * (x ⬝ᵥ J *ᵥ x)) := le_mul_of_one_le_left (mul_nonneg hHl a6) hκ.le
      rw [hcd]; linarith
    have tr : ∀ m ≤ H, ∀ o, (run g (Q.feat u) (Q.drift w u) R m o).G.trace + n * H ≤ τ := fun m hm o => by
      have a1 := run_trace (g := g) (F := Q.drift w u) (R := R) short m o
      have a2 : (m : ℝ) ≤ H := by exact_mod_cast hm
      push_cast at ht; linarith
    have hU : ∀ m ≤ H, ∀ o, Real.log (run g (Q.feat u) (Q.drift w u) R m o).G.det ≤ Fintype.card k * Real.log (τ / Fintype.card k) := fun m hm o => by
      have P := (okr m o).pos
      have tp : 0 < (run g (Q.feat u) (Q.drift w u) R m o).G.trace := P.trace_pos
      refine (Gaussian.logdet_le_trace P).trans (mul_le_mul_of_nonneg_left (Real.log_le_log (div_pos tp k0) (div_le_div_of_nonneg_right ?_ k0.le)) k0.le)
      linarith [tr m hm o, mul_nonneg (Nat.cast_nonneg (α := ℝ) n) hH]
    have mis : ∀ m x, ∑ a, (Q.drift w u m x a - Q.T w a ⬝ᵥ Q.feat u m x) ^ 2 ≤ ζ ^ 2 * v := fun m x => by
      have a1 := pow_le_pow_left₀ (OwnForecast.len_nonneg _) (Q.fit w (spot Q.x₀ Q.act m (u, x))) 2
      rw [OwnForecast.len_sq, mul_pow, Real.sq_sqrt v0.le] at a1
      refine le_trans (le_of_eq (sum_congr rfl fun a _ => ?_)) a1
      exact pow_two _
    have key := along (T := Q.T w) (fun m => chance v (fun q : (W × U) × (Fin m → d → ℝ) => Q.f q.1.1 (spot Q.x₀ Q.act m (q.1.2, q.2))) (lived_meas Q.x₀ Q.mact Q.mf m)) (w, u) (v := v) (f := Q.feat u) (F := Q.drift w u)
      (fun m x => chance_apply _ _ _ _) ok hc hJ best hT fr hU (by positivity) mis (K₀ := n * (H * (ζ ^ 2 * v))) (by positivity) H le_rfl
    -- what the state after the episode still has to pay
    have next : ∀ o, ahead (Q.told hv M0 hl hD hb) (Q.write κ) n (fun m => act (m + 1)) (w, (Q.write κ).1 (s, (u, o))) ≤ ENNReal.ofReal (2 * c / v) * ENNReal.ofReal (due Q c τ g w (run g (Q.feat u) (Q.drift w u) R H o) n) := fun o => by
      set R' := run g (Q.feat u) (Q.drift w u) R H o with hR'
      obtain ⟨e1, e2⟩ := sums_run Q (g := g) h1 h2 w u o
      rw [← hR'] at e1 e2
      have ok' : Ok J s.2.2 g R' := okr H o
      have big' : Big lam R'.G := fun x => (hbig x).trans (ok'.up x)
      by_cases hs : Real.log κ + Real.log (Matrix.det (s.2.1 : Matrix k k ℝ)) ≤ Real.log (Matrix.det ((Q.sums (s, (u, o))).1 : Matrix k k ℝ))
      · have ew : (Q.write κ).1 (s, (u, o)) = (Q.sums (s, (u, o)), Q.sums (s, (u, o))) := by
          simp only [Real.write]; rw [ite_eq_left hs]
        rw [ew]
        set t : Mem d k := (Q.sums (s, (u, o)), Q.sums (s, (u, o))) with htd
        have hx : ∀ a, used lam D t a ∈ Box D := fun a => solve_box hD _ _
        let R₁ : Led d k := ⟨R'.G, R'.q, 0, 0, 0⟩
        have ok₁ : Ok (Matrix.of t.2.1) t.2.2 (used lam D t) R₁ := by
          change Ok (Matrix.of (Q.sums (s, (u, o))).1) (Q.sums (s, (u, o))).2 _ _
          rw [← e1, ← e2]
          refine ⟨ok'.pos, fun x => le_rfl, fun a => le_rfl, fun a x => ?_, fun a => ?_⟩
          · simp [R₁]
          · simp [R₁]
        refine (ih (fun m => act (m + 1)) t R₁ e1 e2 ok₁ ?_ ?_ ?_ (tr H le_rfl o)).trans ?_
        · change (Matrix.of (Q.sums (s, (u, o))).1).PosDef; rw [← e1]; exact ok'.pos
        · change Big lam (Matrix.of (Q.sums (s, (u, o))).1); rw [← e1]; exact big'
        · change Under R'.G (κ • Matrix.of (Q.sums (s, (u, o))).1); rw [← e1]
          intro x
          rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
          exact le_mul_of_one_le_left ((mul_nonneg hl.le (nn x)).trans (big' x)) hκ.le
        · refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          have a1 := pot_ge (T := Q.T w) ok' hc (fr H le_rfl o) hJ best hx
          have a2 : Pot c (used lam D t) (Q.T w) R₁ = ∑ a, (left R'.G (R'.q a) (Q.T w a) - left R'.G (R'.q a) (used lam D t a)) := by
            refine sum_congr rfl fun a _ => ?_
            simp [R₁, ih_zero]
          unfold due
          rw [a2]
          change _ + _ * (_ - Real.log R'.G.det) + _ ≤ _
          linarith
      · have ew : (Q.write κ).1 (s, (u, o)) = (Q.sums (s, (u, o)), s.2) := by
          simp only [Real.write]; rw [ite_eq_right hs]
        rw [ew]
        refine ih (fun m => act (m + 1)) (Q.sums (s, (u, o)), s.2) R' e1 e2 ok' hJ hbig ?_ (tr H le_rfl o)
        by_contra hn
        have a1 := HeldPrice.det_grows hJ ok'.pos hκ ok'.up hn
        rw [e1] at a1
        exact hs a1
    rw [ahead]
    have e3 : ∫⁻ o, ahead (Q.told hv M0 hl hD hb) (Q.write κ) n (fun m => act (m + 1)) (w, (Q.write κ).1 (s, o)) ∂Q.body.see (w, u) = ∫⁻ o, ahead (Q.told hv M0 hl hD hb) (Q.write κ) n (fun m => act (m + 1)) (w, (Q.write κ).1 (s, (u, o))) ∂Q.live (w, u) :=
      shown_lint Q.live w u _
    change ENNReal.ofReal (OwnForecast.off Q.body.see ((Q.told hv M0 hl hD hb).e s) w u) + ∫⁻ o, ahead (Q.told hv M0 hl hD hb) (Q.write κ) n (fun m => act (m + 1)) (w, (Q.write κ).1 (s, o)) ∂Q.body.see (w, u) ≤ _
    rw [e3]
    refine (add_le_add (off_wrong Q hv M0 hl hD hb s w u) (lintegral_mono next)).trans ((le_lintegral_add _ _).trans ?_)
    have c0 : 0 ≤ 2 * c / v := by positivity
    have pt : ∀ o, ENNReal.ofReal (wrong g (Q.feat u) (Q.drift w u) H o / v) + ENNReal.ofReal (2 * c / v) * ENNReal.ofReal (due Q c τ g w (run g (Q.feat u) (Q.drift w u) R H o) n)
        ≤ ENNReal.ofReal (2 * c / v) * ENNReal.ofReal (Pot c g (Q.T w) (run g (Q.feat u) (Q.drift w u) R H o) + (2 * c - 1) * v * Fintype.card d * (Fintype.card k * Real.log (τ / Fintype.card k) - Real.log (run g (Q.feat u) (Q.drift w u) R H o).G.det) + n * (H * (ζ ^ 2 * v)) + wrong g (Q.feat u) (Q.drift w u) H o / (2 * c)) := fun o => by
      have w0 : 0 ≤ wrong g (Q.feat u) (Q.drift w u) H o := sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
      have d0 : 0 ≤ due Q c τ g w (run g (Q.feat u) (Q.drift w u) R H o) n := by
        have b1 := pot_nonneg (okr H o) hc (fr H le_rfl o) hJ best hT
        have b2 := mul_nonneg (show 0 ≤ (2 * c - 1) * v * Fintype.card d from mul_nonneg (mul_nonneg (by linarith) v0.le) (Nat.cast_nonneg _)) (sub_nonneg.2 (hU H le_rfl o))
        have b3 : 0 ≤ (n : ℝ) * (H * (ζ ^ 2 * v)) := by positivity
        unfold due; linarith
      have cp : (0 : ℝ) < c := by linarith
      have e4 : wrong g (Q.feat u) (Q.drift w u) H o / v = 2 * c / v * (wrong g (Q.feat u) (Q.drift w u) H o / (2 * c)) := by field_simp
      rw [e4, ENNReal.ofReal_mul c0, ← mul_add, ← ENNReal.ofReal_add (div_nonneg w0 (by linarith)) d0]
      refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
      unfold due; linarith
    refine (lintegral_mono pt).trans ?_
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine mul_le_mul_right (key.trans (ENNReal.ofReal_le_ofReal ?_)) _
    unfold due; push_cast; linarith

/-- Before the first episode: the prior `lam I`, and no sums. -/
def start (d k : Type) [DecidableEq k] (lam : ℝ) : Mem d k := (((lam • (1 : Matrix k k ℝ) : Matrix k k ℝ), 0), ((lam • (1 : Matrix k k ℝ) : Matrix k k ℝ), 0))

instance {S' : Type*} [MeasurableSpace S'] (π : Measure W) [IsProbabilityMeasure π] (s : S') : IsProbabilityMeasure (blank π s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

/-- **What the forecasts of a life are wrong by**, squared, in widths of the chance: the prior, the misfit, and the noise for each of the `d k log` numbers there are to learn. `c` is how old a fit may be, `lam` the prior. -/
noncomputable def E (d k : Type) [Fintype d] [Fintype k] (H N : ℕ) (v S ζ lam c : ℝ) : ℝ :=
  2 * c * (lam * S / v + ζ ^ 2 * (N * H) + (2 * c - 1) * Fintype.card d * CheapForecast.nats k lam (N * H))

/-- **The hypothesis that was open is met.** Whatever ways are gone, by whatever rules of the state, this memory's forecasts are wrong over the life of `N` episodes by no more than `E`. -/
theorem strays (hv : v ≠ 0) (M0 : 0 ≤ M) {lam κ : ℝ} (hl : 0 < lam) (hκ : 1 < κ) (hD : 0 ≤ D) {b : ℝ} (hb : ζ + 2 * D * √(Fintype.card d * Fintype.card k / v) ≤ b)
    {π : Measure W} [IsProbabilityMeasure π] (N : ℕ) (act : ℕ → Rule (Mem d k) U) :
    OwnMemory.astray (Q.told hv M0 hl hD hb) (blank π (start d k lam)) act (fun _ => Q.write κ) N ≤ ENNReal.ofReal (E d k H N v S ζ lam (κ * (1 + H / lam))) := by
  have v0 : (0 : ℝ) < v := by positivity
  have hH : (0 : ℝ) ≤ H := Nat.cast_nonneg _
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have k0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set s := start d k lam with hs
  set I : Matrix k k ℝ := lam • (1 : Matrix k k ℝ) with hI
  have form : ∀ x : k → ℝ, x ⬝ᵥ I *ᵥ x = lam * (x ⬝ᵥ x) := fun x => by rw [hI, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have nn : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ x := fun x => sum_nonneg fun _ _ => mul_self_nonneg _
  have P : I.PosDef := PosDef.one.smul hl
  let R : Led d k := ⟨I, 0, 0, 0, 0⟩
  have ok : Ok I 0 (used lam D s) R := by
    refine ⟨P, fun x => le_rfl, fun a => le_rfl, fun a x => ?_, fun a => ?_⟩ <;> simp [R]
  have each : ∀ w, ahead (Q.told hv M0 hl hD hb) (Q.write κ) N act (w, s) ≤ ENNReal.ofReal (E d k H N v S ζ lam (κ * (1 + H / lam))) := fun w => by
    have h := rest Q hv M0 hl hκ hD hb w (τ := lam * Fintype.card k + N * H) N act s R rfl rfl ok P (fun x => (form x).ge)
      (fun x => by
        change x ⬝ᵥ I *ᵥ x ≤ x ⬝ᵥ (κ • I) *ᵥ x
        have e : ∀ A : Matrix k k ℝ, x ⬝ᵥ (κ • A) *ᵥ x = κ * (x ⬝ᵥ A *ᵥ x) := fun A => by rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
        rw [e, form]
        exact le_mul_of_one_le_left (mul_nonneg hl.le (nn x)) hκ.le)
      (by change I.trace + _ ≤ _; rw [hI, trace_smul, trace_one, smul_eq_mul])
    refine h.trans ?_
    set c := κ * (1 + H / lam) with hcd
    have hc : 1 < c := by have : 0 ≤ (H : ℝ) / lam := div_nonneg hH hl.le; nlinarith
    have c0 : 0 ≤ 2 * c / v := by positivity
    rw [← ENNReal.ofReal_mul c0]
    refine ENNReal.ofReal_le_ofReal ?_
    have p1 : Pot c (used lam D s) (Q.T w) R ≤ lam * S := by
      refine (sum_le_sum (g := fun a => lam * (Q.T w a ⬝ᵥ Q.T w a)) fun a _ => ?_).trans ?_
      · simp only [R, left, form, Pi.zero_apply, ih_zero, dotProduct_zero]
        have := mul_nonneg hl.le (nn (used lam D s a)); linarith
      · rw [← mul_sum]; exact mul_le_mul_of_nonneg_left (Q.size w) hl.le
    have p2 : Fintype.card k * Real.log ((lam * Fintype.card k + N * H) / Fintype.card k) - Real.log R.G.det = CheapForecast.nats k lam (N * H) := by
      change _ - Real.log I.det = _
      have q0 : 0 < 1 + (N * H : ℝ) / (lam * Fintype.card k) := by positivity
      have e : (lam * Fintype.card k + N * H) / Fintype.card k = lam * (1 + (N * H : ℝ) / (lam * Fintype.card k)) := by field_simp
      rw [hI, det_smul, det_one, mul_one, Real.log_pow, e, Real.log_mul hl.ne' q0.ne', CheapForecast.nats]; push_cast; ring
    unfold due E
    rw [p2]
    calc _ ≤ 2 * c / v * (lam * S + (2 * c - 1) * v * Fintype.card d * CheapForecast.nats k lam (N * H) + N * (H * (ζ ^ 2 * v))) := by gcongr
      _ = _ := by field_simp; ring
  rw [astray_ahead]
  refine (lintegral_mono_ae (g := fun _ => ENNReal.ofReal (E d k H N v S ζ lam (κ * (1 + H / lam)))) ?_).trans (by simp)
  have m1 : Measurable fun w : W => (w, s) := by fun_prop
  have hset : MeasurableSet {x : W × Mem d k | ahead (Q.told hv M0 hl hD hb) (Q.write κ) N act x ≤ ENNReal.ofReal (E d k H N v S ζ lam (κ * (1 + H / lam)))} :=
    measurableSet_le (ahead_meas _ _ _ _) measurable_const
  exact (ae_map_iff m1.aemeasurable hset).2 (.of_forall each)

open OneEquation in
/-- **The writes on offer**: to write as said, to keep what is held, and either one as if nothing had been held before. -/
noncomputable def Real.menu (lam κ : ℝ) : Set (Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k)) := {Q.write κ, keep, asIf (start d k lam) (Q.write κ), asIf (start d k lam) keep}

open OneEquation in
/-- **A whole life by the one equation, on a memory that is a table and some sums.** `G` are the writes the agent may choose from: any set with the cheap one, `keep`, and with each write the same one from a blank memory, such as the four of `menu`. `C` is any solution of the one equation for them, and `act`, `wr` go by it. Nothing is left open: how wrong the forecasts are is `E`, in numbers. The price `l` and the bound `b` are the proof's to choose. -/
theorem whole [StandardBorelSpace W] [Nonempty W] [Countable U] [NeZero H] (hv : v ≠ 0) (M0 : 0 < M) (ζ0 : 0 ≤ ζ) {lam κ : ℝ} (hl : 0 < lam) (hκ : 1 < κ) (hD : 0 ≤ D) {b : ℝ} (b0 : 0 < b)
    (hb : ζ + 2 * D * √(Fintype.card d * Fintype.card k / v) ≤ b) {l : ℝ} (l0 : 0 < l) {π : Measure W} [IsProbabilityMeasure π]
    {G : Set (Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k))} (hw : Q.write κ ∈ G) (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf (start d k lam) g ∈ G)
    {C : Says W (Mem d k)} (hC : Solves Q.body G C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) {act : ℕ → Rule (Mem d k) U} {wr : ℕ → Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k)}
    (h : Goes Q.body G C z (blank π (start d k lam)) act wr) (N : ℕ) :
    loses Q.body (blank π (start d k lam)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal l * ENNReal.ofReal (E d k H N v S ζ lam (κ * (1 + H / lam))) + N * ENNReal.ofReal (OwnForecast.owes (Fintype.card k) H M b ζ l)) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨act', h'⟩ := OwnMemory.any_memory (Q.told hv M0.le hl hD hb) M0 b0 ζ0 l0 (blank π (start d k lam)) (fun _ => Q.write κ)
  have h1 := (h' N).trans (add_le_add (mul_le_mul_right (strays Q hv M0.le hl hκ hD hb N act') _) le_rfl)
  rw [Fintype.card_fin] at h1
  refine (near_states hk ha hC hz h (act' := act') (wr' := fun _ => Q.write κ) (fun _ => hw) N).trans ?_
  simp only [← two_mul]
  refine add_le_add ((mul_le_mul_right (mul_le_mul_right h1 _) _).trans (le_of_eq (by ring))) le_rfl

open OneEquation in
lemma menu_ok (lam κ : ℝ) : Q.write κ ∈ Q.menu lam κ ∧ keep ∈ Q.menu lam κ ∧ ∀ g ∈ Q.menu lam κ, asIf (start d k lam) g ∈ Q.menu lam κ := by
  refine ⟨by simp [Real.menu], by simp [Real.menu], fun g hg => ?_⟩
  simp only [Real.menu, Set.mem_insert_iff, Set.mem_singleton_iff] at hg ⊢
  rcases hg with rfl | rfl | rfl | rfl
  · exact .inr (.inr (.inl rfl))
  · exact .inr (.inr (.inr rfl))
  · exact .inr (.inr (.inl rfl))
  · exact .inr (.inr (.inr rfl))

/-- `E` with the prior of one episode and `κ = 2`, no misfit: `8 (H S / v + 7 d k log (1 + N / k))`. -/
lemma E_plain [NeZero H] (N : ℕ) : E d k H N v S 0 H (2 * (1 + (H : ℝ) / H)) = 8 * (H * S / v + 7 * (Fintype.card d * (Fintype.card k * Real.log (1 + N / Fintype.card k)))) := by
  have h0 : (H : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (NeZero.ne H)
  have k0 : (Fintype.card k : ℝ) ≠ 0 := Nat.cast_ne_zero.2 Fintype.card_ne_zero
  have e : ((N * H : ℕ) : ℝ) / (H * Fintype.card k) = N / Fintype.card k := by push_cast; field_simp
  rw [E, CheapForecast.nats, e, div_self h0]; ring

open OneEquation in
/-- **As a rate.** The features say all, the prior is one episode's worth. Nothing in the bound is left to choose. -/
theorem rate [Nonempty d] [StandardBorelSpace W] [Nonempty W] [Countable U] [NeZero H] (Q : Real W U Z d k H v M D S 0) (hv : v ≠ 0) (M0 : 0 < M) (hD : 0 < D)
    {π : Measure W} [IsProbabilityMeasure π]
    {G : Set (Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k))} (hw : Q.write 2 ∈ G) (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf (start d k (H : ℝ)) g ∈ G)
    {C : Says W (Mem d k)} (hC : Solves Q.body G C) {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) {act : ℕ → Rule (Mem d k) U} {wr : ℕ → Rule (Mem d k × (U × (Fin H → d → ℝ))) (Mem d k)}
    (h : Goes Q.body G C z (blank π (start d k (H : ℝ))) act wr) (N : ℕ) :
    loses Q.body (blank π (start d k (H : ℝ))) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * ENNReal.ofReal (2 * M * √(N * (H * S / v + 7 * (Fintype.card d * (Fintype.card k * Real.log (1 + N / Fintype.card k)))) * (1 + 4 * Fintype.card k * H * (1 + 2 * H * D ^ 2 * (Fintype.card d * Fintype.card k) / v))))
      + ∑ m ∈ range N, 2 * z m := by
  rcases N.eq_zero_or_pos with rfl | hN
  · simp [loses]
  have v0 : (0 : ℝ) < v := by positivity
  have n0 : (0 : ℝ) < N := by exact_mod_cast hN
  have h0 : (0 : ℝ) < H := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne H)
  have k0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have d0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have S0 : 0 ≤ S := (sum_nonneg fun _ _ => sum_nonneg fun _ _ => mul_self_nonneg _).trans (Q.size (Classical.arbitrary W))
  have L0 : 0 < Real.log (1 + N / Fintype.card k) := Real.log_pos (by linarith [div_pos n0 k0])
  set b := 2 * D * √(Fintype.card d * Fintype.card k / v) with hb
  have b0 : 0 < b := by positivity
  have b2 : b ^ 2 = 4 * D ^ 2 * (Fintype.card d * Fintype.card k / v) := by rw [hb, mul_pow, Real.sq_sqrt (by positivity)]; ring
  set A := H * S / v + 7 * (Fintype.card d * (Fintype.card k * Real.log (1 + N / Fintype.card k))) with hA
  have A0 : 0 < A := by positivity
  obtain ⟨l, l0, hr⟩ := OwnMemory.root (K := Fintype.card k) (H := H) (b := b) (E := 8 * A) M0 k0.le h0.le (by positivity) hN
  have key := whole Q hv M0 le_rfl h0 one_lt_two hD.le b0 (by rw [zero_add]) l0 hw hk ha hC hz h N
  rw [E_plain, ← hA] at key
  have w0 : 0 ≤ OwnForecast.owes (Fintype.card k) H M b 0 l := by unfold OwnForecast.owes; positivity
  rw [← ENNReal.ofReal_mul l0.le, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul n0.le, ← ENNReal.ofReal_add (by positivity) (by positivity), hr] at key
  have e : M * √(N * (8 * A) * (1 + 2 * Fintype.card k * H * (2 + H * b ^ 2)) / 2) = 2 * M * √(N * A * (1 + 4 * Fintype.card k * H * (1 + 2 * H * D ^ 2 * (Fintype.card d * Fintype.card k) / v))) := by
    have e1 : N * (8 * A) * (1 + 2 * Fintype.card k * H * (2 + H * b ^ 2)) / 2 = 2 ^ 2 * (N * A * (1 + 4 * Fintype.card k * H * (1 + 2 * H * D ^ 2 * (Fintype.card d * Fintype.card k) / v))) := by rw [b2]; field_simp; ring
    rw [e1, Real.sqrt_mul (by positivity), Real.sqrt_sq two_pos.le]; ring
  rwa [e] at key

omit [DecidableEq k] [Nonempty k] [Fintype d] [Fintype k] [MeasurableSpace Z] in
/-- With finitely many ways there is a best one in each world, and it can be measured: `best` in `Real` asks nothing then. -/
lemma best_exists [Finite U] [Nonempty U] {P : W × U → ℝ} (mP : Measurable P) : ∃ best : W → U, Measurable best ∧ ∀ w u, P (w, u) ≤ P (w, best w) := by
  obtain ⟨g, hg⟩ := exists_surjective_nat U
  obtain ⟨c, mc, hc⟩ := OwnMemory.first (S := W) (f := fun _ w => ⨆ u, ENNReal.ofReal (Real.exp (P (w, u)))) (g := fun n w => ENNReal.ofReal (Real.exp (P (w, g n))))
    (fun _ => Measurable.iSup fun u => (Real.measurable_exp.comp (mP.comp (by fun_prop))).ennreal_ofReal) (fun n => (Real.measurable_exp.comp (mP.comp (by fun_prop))).ennreal_ofReal)
    fun w => by
      obtain ⟨u, hu⟩ := Finite.exists_max fun u => P (w, u)
      obtain ⟨n, rfl⟩ := hg u
      exact ⟨n, iSup_le fun u => ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (hu u))⟩
  refine ⟨fun w => g (c w), (measurable_of_countable g).comp mc, fun w u => ?_⟩
  have := (le_iSup (fun u => ENNReal.ofReal (Real.exp (P (w, u)))) u).trans (hc w)
  exact Real.exp_le_exp.1 ((ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le).1 this)

open OneEquation in
/-- **End to end, with four writes.** There is a solution of the one equation for the four cheap writes, and an agent that goes by it as nearly as one likes; and every such agent loses no more than this. It holds two tables and two lots of sums, and never anything else. -/
theorem agent [Nonempty d] [StandardBorelSpace W] [Nonempty W] [Countable U] [Nonempty U] [NeZero H] (Q : Real W U Z d k H v M D S 0) (hv : v ≠ 0) (M0 : 0 < M) (hD : 0 < D)
    (π : Measure W) [IsProbabilityMeasure π] {z : ℕ → ℝ≥0∞} (hz : ∀ m, 0 < z m) :
    ∃ C : Says W (Mem d k), Solves Q.body (Q.menu H 2) C ∧ (∃ act wr, Goes Q.body (Q.menu H 2) C z (blank π (start d k (H : ℝ))) act wr) ∧
      ∀ act wr, Goes Q.body (Q.menu H 2) C z (blank π (start d k (H : ℝ))) act wr → ∀ N,
        loses Q.body (blank π (start d k (H : ℝ))) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * ENNReal.ofReal (2 * M * √(N * (H * S / v + 7 * (Fintype.card d * (Fintype.card k * Real.log (1 + N / Fintype.card k)))) * (1 + 4 * Fintype.card k * H * (1 + 2 * H * D ^ 2 * (Fintype.card d * Fintype.card k) / v))))
          + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨h1, h2, h3⟩ := menu_ok Q (H : ℝ) 2
  obtain ⟨C, hC⟩ := solution Q.body ⟨_, h2⟩
  have : Nonempty (Rule (Mem d k) U) := ⟨⟨fun _ => Classical.arbitrary U, measurable_const⟩⟩
  exact ⟨C, hC, agent_exists Q.body _ C ⟨_, h2⟩ hz _, fun act wr h N => rate Q hv M0 hD h1 h2 h3 hC hz h N⟩

end Body
end OwnWhole
end Bamdp

#print axioms Bamdp.OwnWhole.solve_meas
#print axioms Bamdp.OwnWhole.along
#print axioms Bamdp.OwnWhole.Real.told
#print axioms Bamdp.OwnWhole.rest
#print axioms Bamdp.OwnWhole.strays
#print axioms Bamdp.OwnWhole.whole
#print axioms Bamdp.OwnWhole.rate
#print axioms Bamdp.OwnWhole.best_exists
#print axioms Bamdp.OwnWhole.agent
