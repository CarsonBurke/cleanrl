import BamdpTarget

/-!
# How much of the factor in `BamdpTarget` is needed

`BamdpTarget` draws a target and plays its best plan, and loses at most `(1 + T S A)²` times what any other agent loses. Here `D` is any rule of that kind (`Draw`): any choice among best plans, and
draws that need not be `Tidy`. The memory of the plans is any finite type.

`targets_needed`: the first factor is needed. For all `T`, `S` and at least 4 actions the ratio comes as close to `1 + T S A` as wanted.
`square_needed`: `1 + T S A` times a logarithm is not enough. With at least `log₂ S + 3` steps the ratio reaches `(1 + T S A) S / 9`.
`square_needed_sizes`: for `S = 2 ^ n`, 4 actions and `n + 3` steps that is `(1 + T S A)² / (9 (4 n + 13))`, so the square is right up to a logarithm there. The plans of both agents
can do without memory (`M` with one value), so this holds for `markov_ratio` too.
`anytime`, `anytime_draws`, `mdp_anytime`: ignoring the number of episodes `N` does not cost a power of the sizes. Some rule that reads the prior and the history, but not `N`, loses at most 4 times what the
best agent for that `N` loses, for every `N`.

The worlds. A hidden bit, two bets on it, and idling, which loses little.
* `targets_needed`: one entry action in one state costs a little more than idling and shows the bit. The best plan for every other target idles, so the entry gets one share in `1 + T S A`.
* `square_needed`: the entry leads to a random state, which then stays. In each state but one, `T - 1` steps show one bit each of a row, and the sum of any complete row is the hidden bit. The other agent
  enters and digs at every step: in every state but one it gets a complete row in one episode. The rule plays, for a target "bit `i` of row `x`", the plan that digs for nothing else, since other digs only cost. It has to collect
  a row bit by bit, each with chance `1 / S` once drawn, and rows share nothing. Until about `(1 + T S A) S / 2` entries are paid for, every row most likely has a gap, and a row with a gap says nothing (`shut_half`).

Proof of the lower bounds. Each target gets the same share of what the rule spends (`forced`). `known` bounds the chance that the bit is known by the time `B` more is spent, by `(B α) ^ gaps` for each row. One
more episode does not raise it (`known_avg`, `pow_step`), and `budget` turns that into a loss.

Proof of `anytime`. Follow the best agent for `n₁` episodes, start again with the best one for `n₂`, and so on, with the least loss at least doubling each time. The rule for all `N` is a limit of rules for finite `N`. This is the usual
doubling of online bidding and ski rental (arXiv cs/0504103, 2612.13287). No claim that it is new.

What it does not say.
* `square_needed` has `S`, not `T S` or `T S A`, as its second factor. For many steps or many actions the gap to the upper bounds stays.
* The rule of `anytime` plans as well as a Bayes optimal agent and in effect counts episodes. Whether a rule that reads only the current belief can do as well is not settled here.
* `targets_needed` and `square_needed` are about the rule of `BamdpTarget`, not about every rule that reads only the belief.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target

/-! ### A rule that does not know the number of episodes -/

section Anytime
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
variable {G : World Θ J Y Pl} {μ : Measure Θ}

lemma plain_succ (h : Hist J Y → Pl) (n : ℕ) (H : Hist J Y) (θ : Θ) :
    plain G h (n + 1) H θ = G.cost (h H) θ + ∫⁻ u, plain G h n (H ++ [(G.tree (h H)).seen u]) θ ∂G.draw θ := by
  simp only [plain, World.loss, World.total, Fintype.sum_unique, one_mul]
  rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one]

lemma plain_mono_succ (h : Hist J Y → Pl) (θ : Θ) : ∀ n H, plain G h n H θ ≤ plain G h (n + 1) H θ
  | 0, _ => by simp [plain, World.loss, World.total]
  | n + 1, H => by
    rw [plain_succ, plain_succ]
    exact add_le_add le_rfl (lintegral_mono fun u => plain_mono_succ h θ n _)

/-- `h` for `m` episodes, then `g` as if nothing had been seen. -/
noncomputable def switch (m : ℕ) (h g : Hist J Y → Pl) : Hist J Y → Pl := fun H => if H.length < m then h H else g (H.drop m)

lemma switch_before (m : ℕ) (h g : Hist J Y → Pl) (θ : Θ) : ∀ n H, H.length + n ≤ m → plain G (switch m h g) n H θ = plain G h n H θ
  | 0, _, _ => rfl
  | n + 1, H, hH => by
    have e : switch m h g H = h H := if_pos (by omega)
    rw [plain_succ, plain_succ, e]
    congr 1
    exact lintegral_congr fun u => switch_before m h g θ n _ (by simp; omega)

lemma switch_after (m : ℕ) (h g : Hist J Y → Pl) (θ : Θ) : ∀ n H, m ≤ H.length → plain G (switch m h g) n H θ = plain G g n (H.drop m) θ
  | 0, _, _ => rfl
  | n + 1, H, hH => by
    have e : switch m h g H = g (H.drop m) := if_neg (by omega)
    rw [plain_succ, plain_succ, e]
    congr 1
    refine lintegral_congr fun u => ?_
    rw [switch_after m h g θ n _ (by simp; omega), List.drop_append_of_le_length hH]

lemma switch_add (m : ℕ) (h g : Hist J Y → Pl) (θ : Θ) (k : ℕ) : ∀ j H, H.length + j = m →
    plain G (switch m h g) (j + k) H θ = plain G h j H θ + plain G g k [] θ
  | 0, H, hH => by
    rw [zero_add, switch_after m h g θ k H (by omega), List.drop_eq_nil_of_le (by omega)]
    simp [plain, World.loss, World.total]
  | j + 1, H, hH => by
    have e : switch m h g H = h H := if_pos (by omega)
    rw [show j + 1 + k = j + k + 1 by omega, plain_succ, plain_succ, e, add_assoc]
    congr 1
    rw [lintegral_congr fun u => switch_add m h g θ k j _ (by simp; omega), lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]

variable (G μ) in
/-- Expected loss over `n` episodes from the prior. -/
noncomputable def bill (h : Hist J Y → Pl) (n : ℕ) : ℝ≥0∞ := ∫⁻ θ, plain G h n [] θ ∂μ

lemma meas_plain (h : Hist J Y → Pl) (n H) : Measurable (plain G h n H) := meas_loss n H

lemma bill_mono (h : Hist J Y → Pl) : Monotone (bill G μ h) := monotone_nat_of_le_succ fun n => lintegral_mono fun θ => plain_mono_succ h θ n []

lemma bill_zero (h : Hist J Y → Pl) : bill G μ h 0 = 0 := by simp [bill, plain, World.loss, World.total]

lemma bill_before (m : ℕ) (h g : Hist J Y → Pl) {n : ℕ} (hn : n ≤ m) : bill G μ (switch m h g) n = bill G μ h n :=
  lintegral_congr fun θ => switch_before m h g θ n [] (by simpa using hn)

lemma bill_add (m : ℕ) (h g : Hist J Y → Pl) (k : ℕ) : bill G μ (switch m h g) (m + k) = bill G μ h m + bill G μ g k := by
  rw [bill, lintegral_congr fun θ => switch_add m h g θ k m [] (by simp), lintegral_add_left (meas_plain _ _ _)]; rfl

/-- If agents settle on what to do after each history, the loss of the limit is at most the limit of the losses. -/
lemma bill_liminf {h : ℕ → Hist J Y → Pl} {g : Hist J Y → Pl} (hg : ∀ H, ∀ᶠ k in atTop, h k H = g H) (n : ℕ) :
    bill G μ g n ≤ liminf (fun k => bill G μ (h k) n) atTop := by
  have h1 : ∀ θ n H, plain G g n H θ ≤ liminf (fun k => plain G (h k) n H θ) atTop := by
    intro θ n
    induction n with
    | zero => intro H; simp [plain, World.loss, World.total]
    | succ n ih =>
      intro H
      have e : (fun k => plain G (h k) (n + 1) H θ) =ᶠ[atTop] (fun _ => G.cost (g H) θ) + fun k => ∫⁻ u, plain G (h k) n (H ++ [(G.tree (g H)).seen u]) θ ∂G.draw θ := by
        filter_upwards [hg H] with k hk
        rw [plain_succ, hk]; rfl
      rw [liminf_congr e, plain_succ]
      refine le_trans (add_le_add (le_of_eq ?_) ((lintegral_mono fun u => ih _).trans (lintegral_liminf_le fun k => Measurable.of_discrete))) (ENNReal.le_liminf_add _ _)
      exact (liminf_const _).symm
  exact (lintegral_mono fun θ => h1 θ n []).trans (lintegral_liminf_le fun k => meas_plain _ _ _)

/-- Among finitely many plans every sequence of agents has a subsequence that settles. -/
lemma exists_settle [Finite Pl] (h : ℕ → Hist J Y → Pl) : ∃ (g : Hist J Y → Pl) (φ : ℕ → ℕ), StrictMono φ ∧ ∀ H, ∀ᶠ k in atTop, h (φ k) H = g H := by
  let _ : TopologicalSpace Pl := ⊥
  have : DiscreteTopology Pl := ⟨rfl⟩
  obtain ⟨g, -, φ, hφ, hg⟩ := isCompact_univ.tendsto_subseq (x := h) fun _ => Set.mem_univ _
  exact ⟨g, φ, hφ, fun H => by
    have := tendsto_pi_nhds.1 hg H
    rw [nhds_discrete] at this; exact tendsto_pure.1 this⟩

variable [Finite Pl] [Nonempty Pl]

/-- For each number of episodes some agent is best. -/
lemma exists_opt (n : ℕ) : ∃ g : Hist J Y → Pl, ∀ h, bill G μ g n ≤ bill G μ h n := by
  obtain ⟨x, -, hx, hx'⟩ := exists_seq_tendsto_sInf (Set.range_nonempty fun h : Hist J Y → Pl => bill G μ h n) (OrderBot.bddBelow _)
  choose h hh using hx'
  obtain ⟨g, φ, hφ, hg⟩ := exists_settle h
  refine ⟨g, fun h' => (bill_liminf hg n).trans ?_⟩
  have : Tendsto (fun k => bill G μ (h (φ k)) n) atTop (𝓝 (sInf (Set.range fun h : Hist J Y → Pl => bill G μ h n))) := by
    simp only [hh]; exact hx.comp hφ.tendsto_atTop
  rw [this.liminf_eq]; exact sInf_le ⟨h', rfl⟩

/-- Some agent that does not know the number of episodes never loses more than 4 times what the best agent for that number loses. -/
theorem anytime (G : World Θ J Y Pl) (μ : Measure Θ) : ∃ h : Hist J Y → Pl, ∀ (N : ℕ) (g : Hist J Y → Pl), bill G μ h N ≤ 4 * bill G μ g N := by
  choose o ho using exists_opt (G := G) (μ := μ)
  set V : ℕ → ℝ≥0∞ := fun n => bill G μ (o n) n with hV
  have V0 : V 0 = 0 := bill_zero _
  have step : ∀ M, ∃ h : Hist J Y → Pl, (∀ n ≤ M, bill G μ h n ≤ 4 * V n) ∧ bill G μ h M ≤ 2 * V M := by
    intro M
    induction M using Nat.strong_induction_on with
    | _ M ih =>
      by_cases h0 : V M = 0
      · refine ⟨o M, fun n hn => ?_, ?_⟩
        · exact ((bill_mono _ hn).trans h0.le).trans zero_le
        · exact h0.le.trans zero_le
      have hM : 0 < M := Nat.pos_of_ne_zero fun e => h0 (e ▸ V0)
      set m := Nat.findGreatest (fun m => 2 * V m ≤ V M) (M - 1) with hm
      have h1 : 2 * V m ≤ V M := Nat.findGreatest_spec (P := fun m => 2 * V m ≤ V M) (Nat.zero_le _) (by simp [V0])
      have h2 : m ≤ M - 1 := Nat.findGreatest_le _
      obtain ⟨h, h3, h4⟩ := ih m (by omega)
      have h5 : ∀ n, m ≤ n → n ≤ M → bill G μ (switch m h (o M)) n ≤ 2 * V M := fun n hn hn' => by
        obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hn
        rw [bill_add, two_mul]
        exact add_le_add (h4.trans h1) (bill_mono _ (by omega))
      refine ⟨switch m h (o M), fun n hn => ?_, h5 M (by omega) le_rfl⟩
      rcases le_or_gt n m with hnm | hnm
      · rw [bill_before m h _ hnm]; exact h3 n hnm
      refine (h5 n hnm.le hn).trans ?_
      have h6 : V M ≤ 2 * V n := by
        rcases hn.eq_or_lt with rfl | hn
        · rw [two_mul]; exact le_self_add
        · exact (not_le.1 (Nat.findGreatest_is_greatest (P := fun m => 2 * V m ≤ V M) hnm (by omega))).le
      calc 2 * V M ≤ 2 * (2 * V n) := by gcongr
        _ = 4 * V n := by rw [← mul_assoc]; norm_num
  choose h h1 _ using step
  obtain ⟨g, φ, hφ, hg⟩ := exists_settle h
  refine ⟨g, fun N g' => ((bill_liminf hg N).trans ?_).trans (mul_le_mul_right (ho N g') 4)⟩
  refine liminf_le_of_frequently_le' (Eventually.frequently ?_)
  filter_upwards [eventually_ge_atTop N] with k hk
  exact h1 _ N (hk.trans (hφ.id_le k))

/-- The same against agents that draw lots. -/
theorem anytime_draws (G : World Θ J Y Pl) (μ : Measure Θ) [IsProbabilityMeasure μ] : ∃ h : Hist J Y → Pl, ∀ (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (N : ℕ),
    ∫⁻ θ, plain G h N [] θ ∂μ ≤ 4 * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨h, hh⟩ := anytime G μ
  refine ⟨h, fun I _ w hw s N => ?_⟩
  obtain ⟨g, hg⟩ := exists_plain (G := G) (μ := μ) (s := s) hw N
  exact (hh N g).trans (mul_le_mul_right hg 4)

/-- `mdp_ratio` with the factor 4 for a rule that reads the prior and the history. Sizes do not enter, and pay need not be bounded. -/
theorem mdp_anytime {S A M : Type*} [Fintype S] [Fintype A] [Fintype M] [DecidableEq S] [DecidableEq A] [Nonempty A] {T : ℕ} (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (nxt : Y → S)
    (upd : M → S → A → Y → M) (m0 : Y → M) (pay : Y → ℝ≥0∞) : ∃ h : Measure Θ → Hist (Option (Fin T × S × A)) Y → Fin T → M → S → A,
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → M → S → A) (N : ℕ),
      ∫⁻ θ, plain (mdp lik nxt upd m0 pay) (h μ) N [] θ ∂μ ≤ 4 * ∫⁻ θ, (mdp lik nxt upd m0 pay).loss w s N [] θ ∂μ := by
  have H := fun (μ : Measure Θ) (hμ : IsProbabilityMeasure μ) => anytime_draws (mdp lik nxt upd m0 pay) μ
  choose h hh using H
  exact ⟨fun μ => if hμ : IsProbabilityMeasure μ then h μ hμ else fun _ _ _ _ => Classical.arbitrary A, fun μ hμ I _ w hw s N => by
    simp only [dif_pos hμ]; exact hh μ hμ I w hw s N⟩

end Anytime

/-! ### Uniform draws -/

section Uniform
variable (S : Type*) [Fintype S] [MeasurableSpace S]

/-- The uniform law on a finite set. -/
noncomputable def unif : Measure S := (Fintype.card S : ℝ≥0∞)⁻¹ • Measure.count

variable [MeasurableSingletonClass S] [Nonempty S]

lemma card_ne : (Fintype.card S : ℝ≥0∞) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero

lemma lintegral_unif (f : S → ℝ≥0∞) : ∫⁻ x, f x ∂unif S = (Fintype.card S : ℝ≥0∞)⁻¹ * ∑ x, f x := by
  rw [unif, lintegral_smul_measure, lintegral_count, tsum_fintype, smul_eq_mul]

lemma unif_singleton (x : S) : unif S {x} = (Fintype.card S : ℝ≥0∞)⁻¹ := by
  rw [unif, Measure.smul_apply, Measure.count_singleton, smul_eq_mul, mul_one]

instance : IsProbabilityMeasure (unif S) := ⟨by
  rw [unif, Measure.smul_apply, Measure.count_univ, smul_eq_mul]
  simp only [ENat.card_eq_coe_fintype_card, ENat.toENNReal_coe]
  exact ENNReal.inv_mul_cancel (card_ne S) (ENNReal.natCast_ne_top _)⟩

variable {S} {J : Type*} [Fintype J] [DecidableEq J]

lemma noise_two (i j : J) (hij : i ≠ j) (x y : S) : (Measure.pi fun _ : J => unif S) {v | v i = x ∧ v j = y} = (Fintype.card S : ℝ≥0∞)⁻¹ * (Fintype.card S : ℝ≥0∞)⁻¹ := by
  have e : {v : J → S | v i = x ∧ v j = y} = Set.univ.pi fun k => if k = i then {x} else if k = j then {y} else Set.univ := by
    ext v; simp only [Set.mem_ofPred_eq, Set.mem_pi, Set.mem_univ, true_imp_iff]
    constructor
    · rintro ⟨h1, h2⟩ k; split_ifs with h h'
      · rw [h]; exact h1
      · rw [h']; exact h2
      · trivial
    · intro h; have h1 := h i; have h2 := h j
      rw [if_pos rfl] at h1; rw [if_neg hij.symm, if_pos rfl] at h2; exact ⟨h1, h2⟩
  rw [e, Measure.pi_pi, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i), ← Finset.mul_prod_erase _ _ (Finset.mem_erase.2 ⟨hij.symm, Finset.mem_univ j⟩),
    Finset.prod_eq_one, if_pos rfl, if_neg hij.symm, if_pos rfl, unif_singleton, unif_singleton, mul_one]
  intro k hk
  rw [if_neg (Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hk)), if_neg (Finset.ne_of_mem_erase hk), measure_univ]

lemma noise_one (i : J) (x : S) : (Measure.pi fun _ : J => unif S) {v | v i = x} = (Fintype.card S : ℝ≥0∞)⁻¹ := by
  have e := (measurePreserving_eval (fun _ : J => unif S) i).measure_preimage (measurableSet_singleton x).nullMeasurableSet
  rw [unif_singleton] at e; exact e

end Uniform

/-! ### A first state drawn at random, one step that matters, and then the state stays -/

section Stay
variable {Θ S A M R : Type*} {m : ℕ}

/-- Targets with `m + 1` steps. -/
abbrev Tgt (m : ℕ) (S A : Type*) := Option (Fin (m + 1) × S × A)

variable [MeasurableSpace Θ] [Countable Θ] [MeasurableSingletonClass Θ] [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S]
  [Inhabited R] [MeasurableSpace R] [MeasurableSingletonClass R] [Countable R]

/-- The visit to `j` leads to state `nx j s` with `s` uniform, and shows `lb j θ`. -/
noncomputable def lk (nx : Tgt m S A → S → S) (lb : Tgt m S A → Θ → R) (j : Tgt m S A) : Kernel Θ (S × R) :=
  ⟨fun θ => (unif S).map fun s => (nx j s, lb j θ), measurable_of_countable _⟩

variable (nx : Tgt m S A → S → S) (lb : Tgt m S A → Θ → R)

instance (j : Tgt m S A) : IsMarkovKernel (lk nx lb j) := ⟨fun θ => (Measure.isProbabilityMeasure_map_iff (μ := unif S) (measurable_of_countable _).aemeasurable).2 inferInstance⟩

/-- What the noise `v` shows. -/
def shown (θ : Θ) (v : Tgt m S A → S) : Tgt m S A → S × R := fun j => (nx j (v j), lb j θ)

lemma lk_pi (θ : Θ) : (Measure.pi fun j => lk nx lb j θ) = (Measure.pi fun _ : Tgt m S A => unif S).map (shown nx lb θ) :=
  (Measure.pi_map_pi (μ := fun _ : Tgt m S A => unif S) (f := fun j s => (nx j s, lb j θ)) fun j => (measurable_of_countable _).aemeasurable).symm

variable [Fintype M] (upd : M → S → A → S × R → M) (m0 : S × R → M) (pay : R → ℝ≥0∞)

/-- The decision problem. -/
noncomputable abbrev stay : World Θ (Tgt m S A) (S × R) (Fin (m + 1) → M → S → A) := mdp (lk nx lb) Prod.fst upd m0 fun y => pay y.2

variable {nx lb upd m0 pay}

/-- Two worlds in which everything seen has the same labels make the history equally likely. -/
lemma like_congr {H : Hist (Tgt m S A) (S × R)} {θ θ' : Θ} (h : ∀ o ∈ H, ∀ j, o j ≠ none → lb j θ = lb j θ') :
    (stay nx lb upd m0 pay).like H θ = (stay nx lb upd m0 pay).like H θ' := by
  unfold World.like
  congr 1
  refine List.map_congr_left fun o ho => Finset.prod_congr rfl fun j _ => ?_
  cases hj : o j with
  | none => rfl
  | some y =>
    change lk nx lb j θ {y} = lk nx lb j θ' {y}
    simp only [lk, Kernel.coe_mk, h o ho j (by simp [hj])]

lemma stay_lintegral (θ : Θ) (f : (Tgt m S A → S × R) → ℝ≥0∞) :
    ∫⁻ u, f u ∂(stay nx lb upd m0 pay).draw θ = ∫⁻ v, f (shown nx lb θ v) ∂Measure.pi fun _ : Tgt m S A => unif S := by
  change ∫⁻ u, f u ∂(Measure.pi fun j => lk nx lb j θ) = _
  rw [lk_pi, lintegral_map Measurable.of_discrete (measurable_of_countable _)]

lemma stay_reach (σ : Fin (m + 1) → M → S → A) (j) (θ : Θ) : (stay nx lb upd m0 pay).reach σ j θ =
    (Measure.pi fun _ : Tgt m S A => unif S) {v | j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v)} := by
  change (Measure.pi fun j => lk nx lb j θ) _ = _
  rw [lk_pi, Measure.map_apply (measurable_of_countable _) (Set.to_countable _).measurableSet]; rfl

/-- Step of a target. -/
lemma steps_mem {T : ℕ} (σ : Fin T → M → S → A) (u : Option (Fin T × S × A) → S × R) : ∀ l m x, ∀ j ∈ (steps Prod.fst upd σ l m x).visit u, ∃ t ∈ l, ∃ x a, j = some (t, x, a)
  | [], _, _ => by simp [steps, Tree.visit]
  | t :: l, m, x => by
    intro j hj
    rcases Finset.mem_insert.1 hj with rfl | hj
    · exact ⟨t, by simp, x, _, rfl⟩
    · obtain ⟨t', h, h'⟩ := steps_mem σ u l _ _ j hj
      exact ⟨t', List.mem_cons_of_mem _ h, h'⟩

/-- An episode visits one target per step. -/
lemma steps_sum {T : ℕ} (σ : Fin T → M → S → A) (u : Option (Fin T × S × A) → S × R) (f : Option (Fin T × S × A) → ℝ≥0∞) (w : Fin T → ℝ≥0∞) (hf : ∀ t x a, f (some (t, x, a)) = w t) :
    ∀ l, l.Nodup → ∀ m x, ∑ j ∈ (steps Prod.fst upd σ l m x).visit u, f j = (l.map w).sum
  | [], _, _, _ => by simp [steps, Tree.visit]
  | t :: l, hl, m, x => by
    rw [steps, Tree.visit, Finset.sum_insert, steps_sum σ u f w hf l hl.of_cons, hf, List.map_cons, List.sum_cons]
    intro hj
    obtain ⟨t', h, x', a, h'⟩ := steps_mem σ u l _ _ _ hj
    simp only [Option.some.injEq, Prod.mk.injEq] at h'
    exact (List.nodup_cons.1 hl).1 (h'.1 ▸ h)

/-- When the state stays, the later visits are in that state. -/
lemma steps_stay (σ : Fin (m + 1) → M → S → A) {u : Tgt m S A → S × R} (hu : ∀ i x a, (u (some (Fin.succ i, x, a))).1 = x) :
    ∀ l : List (Fin m), ∀ μ x, ∀ j ∈ (steps Prod.fst upd σ (l.map Fin.succ) μ x).visit u, ∃ i ∈ l, ∃ a, j = some (i.succ, x, a)
  | [], _, _ => by simp [steps, Tree.visit]
  | t :: l, μ, x => by
    intro j hj
    rcases Finset.mem_insert.1 hj with rfl | hj
    · exact ⟨t, by simp, _, rfl⟩
    · obtain ⟨t', h, h'⟩ := steps_stay σ hu l _ _ j hj
      refine ⟨t', List.mem_cons_of_mem _ h, ?_⟩
      rwa [hu] at h'

/-- The same for a plan that takes action `b i x` at step `i + 1` in state `x`. -/
lemma steps_plain (σ : Fin (m + 1) → M → S → A) {u : Tgt m S A → S × R} (hu : ∀ i x a, (u (some (Fin.succ i, x, a))).1 = x) {b : Fin m → S → A} (hb : ∀ i μ x, σ i.succ μ x = b i x) :
    ∀ l : List (Fin m), ∀ μ x j, j ∈ (steps Prod.fst upd σ (l.map Fin.succ) μ x).visit u ↔ ∃ i ∈ l, j = some (i.succ, x, b i x)
  | [], _, _, _ => by simp [steps, Tree.visit]
  | t :: l, μ, x, j => by
    rw [List.map_cons, steps, Tree.visit, Finset.mem_insert, hu, steps_plain σ hu hb l]; simp [hb]

/-- An episode: the first state, the action there, and the rest. -/
lemma visit_first (σ : Fin (m + 1) → M → S → A) (u : Tgt m S A → S × R) : (mdpTree Prod.fst upd m0 σ).visit u =
    insert none (insert (some (0, (u none).1, σ 0 (m0 (u none)) (u none).1)) ((steps Prod.fst upd σ ((List.finRange m).map Fin.succ)
      (upd (m0 (u none)) (u none).1 (σ 0 (m0 (u none)) (u none).1) (u (some (0, (u none).1, σ 0 (m0 (u none)) (u none).1))))
      (u (some (0, (u none).1, σ 0 (m0 (u none)) (u none).1))).1).visit u)) := by
  rw [mdpTree, Tree.visit, List.finRange_succ, steps, Tree.visit]

/-- Loss of a plan: `q j θ` for each visited target, if the pay there is short of the pay `w` of its step by that much and some plan loses nothing. -/
lemma stay_cost {q : Tgt m S A → Θ → ℝ≥0∞} {w : Fin (m + 1) → ℝ≥0∞} (hw : ∀ t, w t ≠ ∞) (hq0 : ∀ θ, q none θ = 0) (hp0 : ∀ θ, pay (lb none θ) = 0)
    (hq : ∀ t x a θ, pay (lb (some (t, x, a)) θ) + q (some (t, x, a)) θ = w t) {θ : Θ}
    (hbest : ∃ σ : Fin (m + 1) → M → S → A, ∑ j, q j θ * (stay nx lb upd m0 pay).reach σ j θ = 0) (σ : Fin (m + 1) → M → S → A) :
    (stay nx lb upd m0 pay).cost σ θ = ∑ j, q j θ * (stay nx lb upd m0 pay).reach σ j θ := by
  have e : ∀ σ : Fin (m + 1) → M → S → A, ∑ j, q j θ * (stay nx lb upd m0 pay).reach σ j θ =
      ∫⁻ v, ∑ j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v), q j θ ∂Measure.pi fun _ : Tgt m S A => unif S := fun σ => by
    have e1 : ∀ v, ∑ j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v), q j θ =
        ∑ j, {v | j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v)}.indicator (fun _ => q j θ) v := fun v => by
      simp only [Set.indicator, Set.mem_ofPred_eq]; rw [← Finset.sum_filter]; simp
    rw [lintegral_congr e1, lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [lintegral_indicator_const (Set.to_countable _).measurableSet, stay_reach]
  have tot : ∀ σ : Fin (m + 1) → M → S → A, ret (lk nx lb) Prod.fst upd m0 (fun y => pay y.2) σ θ + ∑ j, q j θ * (stay nx lb upd m0 pay).reach σ j θ = ((List.finRange (m + 1)).map w).sum := fun σ => by
    rw [e, ret, lk_pi, lintegral_map Measurable.of_discrete (measurable_of_countable _), ← lintegral_add_left Measurable.of_discrete]
    have e2 : ∀ v, (∑ j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v), pay (shown nx lb θ v j).2) + ∑ j ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v), q j θ =
        ((List.finRange (m + 1)).map w).sum := fun v => by
      rw [← Finset.sum_add_distrib, mdpTree, Tree.visit, Finset.sum_insert, steps_sum σ _ (fun j => pay (shown nx lb θ v j).2 + q j θ) w (fun t x a => hq t x a θ) _ (List.nodup_finRange _)]
      · simp [shown, hp0, hq0]
      · intro h; obtain ⟨_, _, _, _, h⟩ := steps_mem σ _ _ _ _ _ h; exact absurd h (by simp)
    rw [lintegral_congr e2, lintegral_const, measure_univ, mul_one]
  have fin : ((List.finRange (m + 1)).map w).sum ≠ ∞ := by
    rw [← Fin.sum_univ_def]; exact ENNReal.sum_ne_top.2 fun t _ => hw t
  have sup : (⨆ σ' : Fin (m + 1) → M → S → A, ret (lk nx lb) Prod.fst upd m0 (fun y => pay y.2) σ' θ) = ((List.finRange (m + 1)).map w).sum := by
    refine le_antisymm (iSup_le fun σ' => ?_) ?_
    · rw [← tot σ']; exact le_self_add
    · obtain ⟨σ', h⟩ := hbest
      rw [← tot σ', h, add_zero]; exact le_iSup (fun σ' : Fin (m + 1) → M → S → A => ret (lk nx lb) Prod.fst upd m0 (fun y => pay y.2) σ' θ) σ'
  change (⨆ σ' : Fin (m + 1) → M → S → A, ret (lk nx lb) Prod.fst upd m0 (fun y => pay y.2) σ' θ) - ret (lk nx lb) Prod.fst upd m0 (fun y => pay y.2) σ θ = _
  have h1 := tot σ
  rw [sup, ← h1, ENNReal.add_sub_cancel_left]
  exact fun h => fin (by rw [← h1, h, top_add])

/-- The action at the first state `x`. -/
def act (m0 : S × R → M) (r0 : R) (σ : Fin (m + 1) → M → S → A) (x : S) : A := σ 0 (m0 (x, r0)) x

variable {r0 : R} (hn : ∀ s, nx none s = s) (hr : ∀ θ, lb none θ = r0)
include hn hr

/-- Without the later visits: the first state is `v none`, and the first action goes with it. -/
lemma visit_noise (σ : Fin (m + 1) → M → S → A) (θ : Θ) (v : Tgt m S A → S) : ∃ μ, (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v) =
    insert none (insert (some (0, v none, act m0 r0 σ (v none))) ((steps Prod.fst upd σ ((List.finRange m).map Fin.succ) μ
      (nx (some (0, v none, act m0 r0 σ (v none))) (v (some (0, v none, act m0 r0 σ (v none)))))).visit (shown nx lb θ v))) := by
  have h0 : shown nx lb θ v none = (v none, r0) := by rw [shown, hn, hr]
  have h1 : ∀ j, (shown nx lb θ v j).1 = nx j (v j) := fun j => rfl
  have h := visit_first (upd := upd) (m0 := m0) σ (shown nx lb θ v)
  rw [h0] at h; simp only [h1] at h
  exact ⟨_, h⟩

lemma mem_first (σ : Fin (m + 1) → M → S → A) (θ : Θ) (v : Tgt m S A → S) (x : S) (a : A) :
    some (0, x, a) ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v) ↔ v none = x ∧ act m0 r0 σ x = a := by
  obtain ⟨μ, h⟩ := visit_noise (upd := upd) (m0 := m0) hn hr σ θ v
  rw [h]; simp only [Finset.mem_insert, reduceCtorEq, false_or, Option.some.injEq, Prod.mk.injEq, true_and]
  constructor
  · rintro (⟨h1, h2⟩ | h1)
    · exact ⟨h1.symm, by rw [h2, h1]⟩
    · obtain ⟨t, h2, _, _, h3⟩ := steps_mem σ _ _ _ _ _ h1
      obtain ⟨i, -, rfl⟩ := List.mem_map.1 h2
      simp only [Option.some.injEq, Prod.mk.injEq] at h3; exact absurd h3.1.symm (Fin.succ_ne_zero i)
  · rintro ⟨h1, h2⟩; exact Or.inl ⟨h1.symm, by rw [h1, h2]⟩

lemma reach_none (σ : Fin (m + 1) → M → S → A) (θ : Θ) : (stay nx lb upd m0 pay).reach σ none θ = 1 := by
  rw [stay_reach, show {v | none ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v)} = Set.univ from Set.eq_univ_of_forall fun v => Finset.mem_insert_self _ _, measure_univ]

lemma reach_first (σ : Fin (m + 1) → M → S → A) (θ : Θ) (x : S) (a : A) : (stay nx lb upd m0 pay).reach σ (some (0, x, a)) θ =
    if act m0 r0 σ x = a then (Fintype.card S : ℝ≥0∞)⁻¹ else 0 := by
  rw [stay_reach]; simp only [mem_first hn hr]
  split_ifs with h
  · simp only [h, and_true]; exact noise_one _ _
  · simp [h]

lemma mem_later (hs : ∀ i x a s, nx (some (Fin.succ i, x, a)) s = x) {σ : Fin (m + 1) → M → S → A} {θ : Θ} {v : Tgt m S A → S} {i : Fin m} {x : S} {a : A}
    (h : some (i.succ, x, a) ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v)) : nx (some (0, v none, act m0 r0 σ (v none))) (v (some (0, v none, act m0 r0 σ (v none)))) = x := by
  obtain ⟨μ, h1⟩ := visit_noise (upd := upd) (m0 := m0) hn hr σ θ v
  rw [h1] at h
  simp only [Finset.mem_insert, reduceCtorEq, false_or, Option.some.injEq, Prod.mk.injEq] at h
  rcases h with h | h
  · exact absurd h.1 (Fin.succ_ne_zero i)
  · obtain ⟨i', -, a', h2⟩ := steps_stay σ (fun i x a => hs i x a _) _ _ _ _ h
    simp only [Option.some.injEq, Prod.mk.injEq] at h2; exact h2.2.1.symm

/-- For a plan that ignores what it saw in the episode the later visits are known. -/
lemma mem_later_plain (hs : ∀ i x a s, nx (some (Fin.succ i, x, a)) s = x) {σ : Fin (m + 1) → M → S → A} {b : Fin m → S → A} (hb : ∀ i μ x, σ i.succ μ x = b i x) {θ : Θ} {v : Tgt m S A → S} {i : Fin m} {x : S} {a : A} :
    some (i.succ, x, a) ∈ (mdpTree Prod.fst upd m0 σ).visit (shown nx lb θ v) ↔
      nx (some (0, v none, act m0 r0 σ (v none))) (v (some (0, v none, act m0 r0 σ (v none)))) = x ∧ b i x = a := by
  obtain ⟨μ, h1⟩ := visit_noise (upd := upd) (m0 := m0) hn hr σ θ v
  rw [h1]
  simp only [Finset.mem_insert, reduceCtorEq, false_or, Option.some.injEq, Prod.mk.injEq]
  rw [steps_plain σ (fun i x a => hs i x a _) hb]
  constructor
  · rintro (h | ⟨i', -, h⟩)
    · exact absurd h.1 (Fin.succ_ne_zero i)
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨h2, h3, h4⟩ := h
      rw [← Fin.succ_injective _ h2, ← h3] at h4; exact ⟨h3.symm, h4.symm⟩
  · rintro ⟨h2, h3⟩; exact Or.inr ⟨i, List.mem_finRange i, by rw [h2, h3]⟩

end Stay

/-! ### Lower bounds for rules that share what they spend -/

section Engine
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
variable {G : World Θ J Y Pl} {μ : Measure Θ}
variable [IsProbabilityMeasure μ]

variable (G μ) in
/-- Chance of a history, before the world is known. -/
noncomputable def mass (H : Hist J Y) : ℝ≥0∞ := ∫⁻ θ, G.like H θ ∂μ

lemma mass_ne_top (H : Hist J Y) : mass G μ H ≠ ∞ := ((lintegral_mono fun θ => like_le (G := G) H θ).trans_lt (by simp)).ne
lemma mass_nil : mass G μ [] = 1 := by simp [mass, World.like]

lemma belief_prob {H : Hist J Y} (h : mass G μ H ≠ 0) : IsProbabilityMeasure (G.belief μ H) := ⟨by
  have := belief_lintegral (G := G) (μ := μ) H (f := fun _ => 1) measurable_const
  simp only [lintegral_const, one_mul, mul_one] at this
  rw [this]; exact ENNReal.inv_mul_cancel h (mass_ne_top H)⟩

lemma like_lintegral {H : Hist J Y} (h : mass G μ H ≠ 0) {f : Θ → ℝ≥0∞} (hf : Measurable f) : ∫⁻ θ, G.like H θ * f θ ∂μ = mass G μ H * ∫⁻ θ, f θ ∂G.belief μ H := by
  rw [belief_lintegral H hf, ← mul_assoc, ← mass, ENNReal.mul_inv_cancel h (mass_ne_top H), one_mul]

lemma like_zero {H : Hist J Y} (h : mass G μ H = 0) (f : Θ → ℝ≥0∞) : ∫⁻ θ, G.like H θ * f θ ∂μ = 0 := by
  have h1 := (lintegral_eq_zero_iff (meas_like H)).1 h
  refine (lintegral_congr_ae ?_).trans lintegral_zero
  filter_upwards [h1] with θ hθ; simp [hθ]

variable {ρ : ℝ≥0∞}

/-- If every target has a finite least price, each gets the same share of what the rule spends. -/
lemma forced (D : Draw G ρ) (hρ : ρ = Fintype.card J) (ν : Measure Θ) [IsProbabilityMeasure ν] (hf : ∀ j, ∫⁻ θ, price G (D.s ν j) j θ ∂ν ≠ ∞)
    (hc : ∀ j, ∫⁻ θ, G.cost (D.s ν j) θ ∂ν ≠ ∞) (j : J) :
    ρ * (D.p ν j * ∫⁻ θ, G.cost (D.s ν j) θ ∂ν) = ∑ i, D.p ν i * ∫⁻ θ, G.cost (D.s ν i) θ ∂ν := by
  subst hρ
  set L := ∑ i, D.p ν i * ∫⁻ θ, G.cost (D.s ν i) θ ∂ν with hL
  have hp : ∀ i, D.p ν i ≠ ∞ := fun i => ((Finset.single_le_sum (f := D.p ν) (fun _ _ => zero_le) (Finset.mem_univ i)).trans_lt (by rw [D.sum]; exact ENNReal.one_lt_top)).ne
  have hLt : L ≠ ∞ := ENNReal.sum_ne_top.2 fun i _ => ENNReal.mul_ne_top (hp i) (hc i)
  have h1 : ∀ i, L ≤ Fintype.card J * (D.p ν i * ∫⁻ θ, G.cost (D.s ν i) θ ∂ν) := fun i => D.share ν i (hf i)
  refine le_antisymm ?_ (h1 j)
  have h2 : ∑ i, (Fintype.card J : ℝ≥0∞) * (D.p ν i * ∫⁻ θ, G.cost (D.s ν i) θ ∂ν) = ∑ _i : J, L := by
    rw [← Finset.mul_sum, ← hL]; simp
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), ← Finset.add_sum_erase _ (fun _ => L) (Finset.mem_univ j)] at h2
  have h3 : ∑ _i ∈ Finset.univ.erase j, L ≠ ∞ := ENNReal.sum_ne_top.2 fun _ _ => hLt
  refine (ENNReal.add_le_add_iff_right h3).1 (le_trans (add_le_add le_rfl (Finset.sum_le_sum fun i _ => h1 i)) h2.le)

variable {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl}

lemma look_split (n : ℕ) (H : Hist J Y) (σ : Pl) : look G μ w s n H σ =
    ∫⁻ θ, G.like H θ * G.cost σ θ ∂μ + ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss w s n (H ++ [(G.tree σ).seen u]) θ ∂G.draw θ ∂μ := by
  simp only [look, mul_add]; exact lintegral_add_left (like_mul H (G.cost_meas _)) _

/-- One episode of a lower bound on the loss: what is certain now, `V`, holds later up to `W`. -/
lemma lower_step {n : ℕ} {H : Hist J Y} (h0 : mass G μ H ≠ 0) (V W : Hist J Y → ℝ≥0∞) (hs : ∀ i u, let K := H ++ [(G.tree (s H i)).seen u]
      mass G μ K * V K ≤ ∫⁻ θ, G.like K θ * G.loss w s n K θ ∂μ + mass G μ K * W K) :
    mass G μ H * (∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H + ∑ i, w H i * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H) ≤
      ∫⁻ θ, G.like H θ * G.loss w s (n + 1) H θ ∂μ + mass G μ H * ∑ i, w H i * ∫⁻ θ, ∫⁻ u, W (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H := by
  have mV : ∀ (V : Hist J Y → ℝ≥0∞) i, Measurable fun θ => ∫⁻ u, V (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ := fun V i => meas_draw fun u => measurable_const
  have h1 : ∀ i, mass G μ H * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H ≤
      ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss w s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ + mass G μ H * ∫⁻ θ, ∫⁻ u, W (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H := fun i => by
    rw [← like_lintegral h0 (mV V i), ← like_lintegral h0 (mV W i), ← lintegral_add_left (like_mul H (meas_draw fun u => meas_loss n _))]
    simp only [← mul_add]
    have := split_le (G := G) (μ := μ) H (G.tree (s H i)) (g := fun u _ => V (H ++ [(G.tree (s H i)).seen u]))
      (g' := fun u θ => G.loss w s n (H ++ [(G.tree (s H i)).seen u]) θ + W (H ++ [(G.tree (s H i)).seen u])) (fun u u' hu => by rw [hu]) (fun u u' hu => by rw [hu])
      (fun u => measurable_const) (fun u => (meas_loss n _).add measurable_const) fun u => by
        have := hs i u
        simp only [mul_add]
        rw [lintegral_add_left (like_mul _ (meas_loss n _)), lintegral_mul_const _ (meas_like _), lintegral_mul_const _ (meas_like _)]; exact this
    refine this.trans (le_of_eq (lintegral_congr fun θ => ?_))
    rw [lintegral_add_left Measurable.of_discrete]
  rw [loss_look]
  simp only [look_split, like_lintegral h0 (G.cost_meas _)]
  rw [mul_add, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [mul_left_comm, mul_left_comm (mass G μ H), mul_left_comm (mass G μ H), ← mul_add, ← mul_add, ← mul_add, mul_add (mass G μ H), add_assoc]
  exact mul_le_mul_right (add_le_add le_rfl (h1 i)) _

/-- `U B H` bounds the chance to be done by the time `B` more is spent. Then the loss is at least `B` times the chance not to be done. -/
lemma budget {d : ℝ≥0∞} {U : ℝ≥0∞ → Hist J Y → ℝ≥0∞} (step : ∀ H B, mass G μ H ≠ 0 → B ≠ ∞ → U B H < 1 →
      d ≤ ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H ∧ ∀ B', B' + ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H = B →
        ∑ i, w H i * ∫⁻ θ, ∫⁻ u, U B' (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ U B H) (hw : ∀ H, ∑ i, w H i = 1) :
    ∀ (n : ℕ) H B, B ≠ ∞ → mass G μ H * min B (n * d) ≤ ∫⁻ θ, G.like H θ * G.loss w s n H θ ∂μ + mass G μ H * (min B (n * d) * U B H) := by
  intro n
  induction n with
  | zero => intro H B _; simp
  | succ n ih =>
    intro H B hB
    by_cases h0 : mass G μ H = 0
    · simp [h0]
    by_cases hU : U B H < 1
    swap
    · refine le_add_left (mul_le_mul_right ?_ _)
      exact le_mul_of_one_le_right zero_le (not_lt.1 hU)
    obtain ⟨h1, h2⟩ := step H B h0 hB hU
    set L := ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H with hL
    have hP := belief_prob h0
    rcases le_or_gt B L with hBL | hBL
    · refine le_add_right ?_
      have := lower_step (G := G) (μ := μ) (w := w) (s := s) (n := n) h0 (fun _ => 0) (fun _ => 0) (by simp)
      simp only [lintegral_zero, mul_zero, Finset.sum_const_zero, add_zero] at this
      exact (mul_le_mul_right ((min_le_left _ _).trans hBL) _).trans this
    obtain ⟨B', hB'⟩ := exists_add_of_le hBL.le
    rw [add_comm] at hB'
    have hB'' : B' ≠ ∞ := fun h => hB (by rw [hB', h, top_add])
    have h3 := lower_step (G := G) (μ := μ) (w := w) (s := s) (n := n) h0 (fun _ => min B' (n * d)) (fun K => min B' (n * d) * U B' K) fun i u => ih _ _ hB''
    have h4 : ∑ i, w H i * ∫⁻ θ, ∫⁻ u, min B' (n * d) ∂G.draw θ ∂G.belief μ H = min B' (n * d) := by
      simp only [lintegral_const, measure_univ, mul_one]; rw [← Finset.sum_mul, hw, one_mul]
    have h5 : ∑ i, w H i * ∫⁻ θ, ∫⁻ u, min B' (n * d) * U B' (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ min B ((n + 1 : ℕ) * d) * U B H := by
      calc _ = min B' (n * d) * ∑ i, w H i * ∫⁻ θ, ∫⁻ u, U B' (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_
            rw [mul_left_comm (min B' (n * d)), ← lintegral_const_mul (min B' (n * d)) (meas_draw fun u => measurable_const)]
            congr 1; exact lintegral_congr fun θ => lintegral_const_mul (μ := G.draw θ) _ Measurable.of_discrete
        _ ≤ _ := by
            refine mul_le_mul' (min_le_min ?_ ?_) (h2 B' hB'.symm)
            · rw [hB']; exact le_self_add
            · gcongr; simp
    rw [h4] at h3
    refine le_trans (mul_le_mul_right ?_ _) (h3.trans (add_le_add le_rfl (mul_le_mul_right h5 _)))
    rcases le_total B' (n * d) with h | h
    · rw [min_eq_left h, add_comm L, ← hB']; exact min_le_left _ _
    · rw [min_eq_right h]; refine (min_le_right _ _).trans ?_
      push_cast; rw [add_mul, one_mul, add_comm]; exact add_le_add h1 le_rfl

/-- While `Un` holds nothing has been learned. If the chance to learn per unit spent is at most `1 / K` the loss tends to at least `K`. -/
lemma decay {K q : ℝ≥0∞} {Un : Hist J Y → Prop} (step : ∀ H, mass G μ H ≠ 0 → Un H → K ≤ ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H + q * K ∧
      K ≤ ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H + (∑ i, w H i * ∫⁻ θ, ∫⁻ u, (if Un (H ++ [(G.tree (s H i)).seen u]) then 1 else 0) ∂G.draw θ ∂G.belief μ H) * K) (hw : ∀ H, ∑ i, w H i = 1) :
    ∀ n H, Un H → mass G μ H * K ≤ ∫⁻ θ, G.like H θ * G.loss w s n H θ ∂μ + mass G μ H * (K * q ^ n) := by
  intro n
  induction n with
  | zero => intro H _; simp
  | succ n ih =>
    intro H hH
    by_cases h0 : mass G μ H = 0
    · simp [h0]
    obtain ⟨h1, h2⟩ := step H h0 hH
    set L := ∑ i, w H i * ∫⁻ θ, G.cost (s H i) θ ∂G.belief μ H with hL
    set P := ∑ i, w H i * ∫⁻ θ, ∫⁻ u, (if Un (H ++ [(G.tree (s H i)).seen u]) then 1 else 0) ∂G.draw θ ∂G.belief μ H with hP
    have h3 := lower_step (G := G) (μ := μ) (w := w) (s := s) (n := n) h0 (fun H => (if Un H then 1 else 0) * K) (fun H => (if Un H then 1 else 0) * (K * q ^ n)) fun i u => by
      dsimp only
      split_ifs with h
      · simpa using ih _ h
      · simp
    have e : ∀ c, ∑ i, w H i * ∫⁻ θ, ∫⁻ u, (if Un (H ++ [(G.tree (s H i)).seen u]) then 1 else 0) * c ∂G.draw θ ∂G.belief μ H = P * c := fun c => by
      rw [hP, Finset.sum_mul]; refine Finset.sum_congr rfl fun i _ => ?_
      rw [mul_assoc, ← lintegral_mul_const _ (meas_draw fun u => measurable_const)]
      congr 1; exact lintegral_congr fun θ => lintegral_mul_const (μ := G.draw θ) _ Measurable.of_discrete
    rw [e, e] at h3
    set X := ∫⁻ θ, G.like H θ * G.loss w s (n + 1) H θ ∂μ with hX
    set a := mass G μ H with ha
    rcases le_or_gt P q with hPq | hPq
    · refine (mul_le_mul_right h2 a).trans (h3.trans (add_le_add le_rfl (mul_le_mul_right ?_ a)))
      calc P * (K * q ^ n) ≤ q * (K * q ^ n) := by gcongr
        _ = _ := by rw [pow_succ]; ring
    · have hP0 : P ≠ 0 := (zero_le.trans_lt hPq).ne'
      have hPt : P ≠ ∞ := by
        have hB := belief_prob h0
        refine ((Finset.sum_le_sum fun i _ => mul_le_mul_right (lintegral_mono fun θ => lintegral_mono fun u => ?_) _).trans_lt
          (show ∑ i, w H i * ∫⁻ θ, ∫⁻ _u, 1 ∂G.draw θ ∂G.belief μ H < ∞ by simp [hw])).ne
        split_ifs <;> simp
      have hL' : a * L ≤ X := by
        have := lower_step (G := G) (μ := μ) (w := w) (s := s) (n := n) h0 (fun _ => 0) (fun _ => 0) (by simp)
        simpa only [lintegral_zero, mul_zero, Finset.sum_const_zero, add_zero] using this
      have hr : q / P ≤ 1 := ENNReal.div_le_of_le_mul (by rw [one_mul]; exact hPq.le)
      have hq : q / P * P = q := ENNReal.div_mul_cancel hP0 hPt
      have hs : 1 - q / P + q / P = 1 := tsub_add_cancel_of_le hr
      calc a * K ≤ a * (L + q * K) := mul_le_mul_right h1 a
        _ = (1 - q / P) * (a * L) + q / P * (a * (L + P * K)) := by
            conv_lhs => rw [← hq, ← one_mul L, ← hs]
            ring
        _ ≤ (1 - q / P) * X + q / P * (X + a * (P * (K * q ^ n))) := by gcongr
        _ = X + a * (K * q ^ (n + 1)) := by
            have e1 : q / P * (a * (P * (K * q ^ n))) = a * (K * q ^ (n + 1)) := by
              calc _ = (q / P * P) * (a * (K * q ^ n)) := by ring
                _ = _ := by rw [hq, pow_succ]; ring
            rw [mul_add, e1, ← add_assoc, ← add_mul, hs, one_mul]

end Engine

/-! ### Entries, bets and idling -/

section Gate
variable {S A M : Type*}

/-- One action that costs `c`, two bets on a bit, and actions that cost `d`. -/
structure Acts (A : Type*) where
  go : A
  bt : ZMod 2 → A
  idle : A
  inj : Function.Injective bt
  bt_go : ∀ b, bt b ≠ go
  idle_go : idle ≠ go
  idle_bt : ∀ b, idle ≠ bt b

lemma exists_acts [Fintype A] (h : 4 ≤ Fintype.card A) : Nonempty (Acts A) := by
  obtain ⟨f⟩ : Nonempty (Fin 4 ↪ A) := Function.Embedding.nonempty_of_card_le (by simpa using h)
  refine ⟨⟨f 0, fun b => if b = 0 then f 1 else f 2, f 3, ?_, ?_, by simp, ?_⟩⟩
  · intro a b; dsimp only; split_ifs with h1 h2 h2
    · intro _; rw [h1, h2]
    · intro h; simp at h
    · intro h; simp at h
    · intro _; revert h1 h2; revert a b; decide
  · intro b; split_ifs <;> simp
  · intro b; split_ifs <;> simp

variable (e : Acts A)

/-- What an action loses when the bit is `b`. -/
noncomputable def toll (c d : ℝ≥0∞) (a : A) (b : ZMod 2) : ℝ≥0∞ := if a = e.go then c else if a = e.bt b then 0 else if a = e.bt (b + 1) then 1 else d

/-- The label of an action, for the pay table. -/
noncomputable def tag (a : A) (b : ZMod 2) : Fin 5 := if a = e.go then 3 else if a = e.bt b then 1 else if a = e.bt (b + 1) then 0 else 2

/-- The pay table. -/
noncomputable def val (c d ε : ℝ≥0∞) : Fin 5 → ℝ≥0∞ := ![0, 1, 1 - d, 1 - c, ε]

variable {e} {c d ε : ℝ≥0∞}

lemma val_le (hε : ε ≤ 1) (i : Fin 5) : val c d ε i ≤ 1 := by fin_cases i <;> simp [val, hε]

lemma val_tag (hc : c ≤ 1) (hd : d ≤ 1) (a : A) (b : ZMod 2) : val c d ε (tag e a b) + toll e c d a b = 1 := by
  unfold tag toll; split_ifs <;> simp [val, tsub_add_cancel_of_le, hc, hd]

/-- What an action is expected to lose when the bit is even odds. -/
noncomputable def mean (e : Acts A) (c d : ℝ≥0∞) (a : A) : ℝ≥0∞ := if a = e.go then c else if ∃ b, a = e.bt b then 2⁻¹ else d

lemma mean_go : mean e c d e.go = c := if_pos rfl
lemma mean_bt (b) : mean e c d (e.bt b) = 2⁻¹ := by rw [mean, if_neg (e.bt_go b), if_pos ⟨b, rfl⟩]
lemma mean_idle : mean e c d e.idle = d := by rw [mean, if_neg e.idle_go, if_neg fun ⟨b, h⟩ => e.idle_bt b h]
lemma le_mean (hc : d ≤ c) (hd : d ≤ 2⁻¹) (a : A) : d ≤ mean e c d a := by unfold mean; split_ifs <;> first | assumption | exact le_rfl
lemma mean_ne_top (hc : c ≠ ∞) (hd : d ≠ ∞) (a : A) : mean e c d a ≠ ∞ := by unfold mean; split_ifs <;> simp_all

/-- An action with the least mean is neither the entry nor a bet. -/
lemma mean_idle_of_lt {t : ℝ≥0∞} {a : A} (h : mean e c d a < t) (hc : t ≤ c) (hd : t ≤ 2⁻¹) : a ≠ e.go ∧ ∀ b, a ≠ e.bt b := by
  constructor
  · rintro rfl; rw [mean_go] at h; exact absurd hc (not_le.2 h)
  · rintro b rfl; rw [mean_bt] at h; exact absurd hd (not_le.2 h)

lemma two_cases (b b' : ZMod 2) : b' = b ∨ b' = b + 1 := by revert b b'; decide

variable {Θ : Type*} [MeasurableSpace Θ] {ν : Measure Θ} [IsProbabilityMeasure ν]

lemma toll_mean {sec : Θ → ZMod 2} (hm : ∀ b, MeasurableSet {θ | sec θ = b}) (hs : ∀ b, ν {θ | sec θ = b} = 2⁻¹) (a : A) : ∫⁻ θ, toll e c d a (sec θ) ∂ν = mean e c d a := by
  unfold mean; split_ifs with h h'
  · simp [toll, h]
  · obtain ⟨b, rfl⟩ := h'
    have h1 : ∀ θ, toll e c d (e.bt b) (sec θ) = {θ | sec θ = b + 1}.indicator (fun _ => 1) θ := fun θ => by
      simp only [toll, if_neg h, e.inj.eq_iff, Set.indicator, Set.mem_ofPred_eq]
      generalize sec θ = x
      have h2 : (1 : ZMod 2) ≠ 0 := by decide
      rcases two_cases b x with rfl | rfl
      · simp [h2]
      · have h3 : ∀ b : ZMod 2, b = b + 1 + 1 := by decide
        simp [h2, ← h3 b]
    rw [lintegral_congr h1, lintegral_indicator_const (hm _), hs, one_mul]
  · push Not at h'; simp [toll, h, h']

end Gate

/-! ### The first factor -/

section ProbeFamily
local instance : MeasurableSpace (ZMod 2) := ⊤
local instance : DiscreteMeasurableSpace (ZMod 2) := ⟨fun _ => trivial⟩
local instance : MeasurableSpace (Option (ZMod 2)) := ⊤
local instance : DiscreteMeasurableSpace (Option (ZMod 2)) := ⟨fun _ => trivial⟩
variable {S A M : Type*} {m : ℕ} [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S] [Fintype M]

/-- What is shown besides the next state: a bit or nothing, and the label of the pay. -/
abbrev Lab := Option (ZMod 2) × Fin 5

/-- Labels. Only the first action in the first state `default` matters: the entry shows the bit, a bet pays if it is right. -/
noncomputable def lbP (e : Acts A) : Tgt m S A → ZMod 2 → Lab
  | none, _ => (none, 0)
  | some (t, x, a), b => if t = 0 then if x = default then (if a = e.go then some b else none, tag e a b) else (none, 1) else (none, 0)

/-- States. The state never changes. -/
def nxP : Tgt m S A → S → S
  | none, s => s
  | some (_, x, _), _ => x

variable (e : Acts A) (c d : ℝ≥0∞) (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M)

noncomputable abbrev GP : World (ZMod 2) (Tgt m S A) (S × Lab) (Fin (m + 1) → M → S → A) := stay nxP (lbP e) upd m0 fun l => val c d 0 l.2

/-- What a visit loses. -/
noncomputable def lossP : Tgt m S A → ZMod 2 → ℝ≥0∞
  | none, _ => 0
  | some (t, x, a), b => if t = 0 ∧ x = default then toll e c d a b else 0

variable {e c d upd m0}

local notation "ac" => act m0 ((none, 0) : Lab)
local notation "iS" => (Fintype.card S : ℝ≥0∞)⁻¹

lemma iS_ne_zero : iS ≠ 0 := ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)
lemma iS_ne_top : iS ≠ ∞ := ENNReal.inv_ne_top.2 (card_ne S)

lemma reachP (σ : Fin (m + 1) → M → S → A) (θ x a) : (GP e c d upd m0).reach σ (some (0, x, a)) θ = if ac σ x = a then iS else 0 :=
  reach_first (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl) σ θ x a

lemma costP (hc : c ≤ 1) (hd : d ≤ 1) (σ : Fin (m + 1) → M → S → A) (θ : ZMod 2) : (GP e c d upd m0).cost σ θ = toll e c d (ac σ default) θ * iS := by
  have h1 : ∀ σ : Fin (m + 1) → M → S → A, ∑ j, lossP e c d j θ * (GP e c d upd m0).reach σ j θ = toll e c d (ac σ default) θ * iS := fun σ => by
    rw [Finset.sum_eq_single (some (0, default, ac σ default))]
    · rw [reachP, if_pos rfl]; simp [lossP]
    · rintro (_ | ⟨t, x, a⟩) - hj
      · simp [lossP]
      · by_cases h : t = 0 ∧ x = default
        · obtain ⟨rfl, rfl⟩ := h
          rw [reachP, if_neg fun h => hj (by rw [h]), mul_zero]
        · simp [lossP, h]
    · simp
  rw [← h1]
  refine stay_cost (w := fun t => if t = 0 then 1 else 0) (fun t => by split_ifs <;> simp) (fun _ => rfl) (fun _ => rfl) (fun t x a θ => ?_) ⟨fun _ _ _ => e.bt θ, ?_⟩ σ
  · by_cases ht : t = 0
    · by_cases hx : x = default
      · simp [lbP, lossP, ht, hx, val_tag hc hd]
      · simp [lbP, lossP, ht, hx, val]
    · simp [lbP, lossP, ht, val]
  · rw [h1]; simp [act, toll, e.bt_go]

/-- Histories that say nothing about the bit. -/
def Dark (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) : Prop := ∀ o ∈ H, o (some (0, default, e.go)) = none ∧ ∀ b, o (some (0, default, e.bt b)) = none

lemma lbP_eq {j : Tgt m S A} (h1 : j ≠ some (0, default, e.go)) (h2 : ∀ b, j ≠ some (0, default, e.bt b)) (b b' : ZMod 2) : lbP e j b = lbP e j b' := by
  rcases j with _ | ⟨t, x, a⟩
  · rfl
  · by_cases ht : t = 0
    · by_cases hx : x = default
      · subst ht hx
        have h3 : a ≠ e.go := fun h => h1 (by rw [h])
        have h4 : ∀ b, a ≠ e.bt b := fun b h => h2 b (by rw [h])
        simp [lbP, h3, h4, tag]
      · simp [lbP, hx]
    · simp [lbP, ht]

lemma like_dark {H : Hist (Tgt m S A) (S × Lab)} (hH : Dark e H) (b b' : ZMod 2) : (GP e c d upd m0).like H b = (GP e c d upd m0).like H b' := by
  refine like_congr fun o ho j hj => lbP_eq ?_ ?_ b b'
  · rintro rfl; exact hj (hH o ho).1
  · rintro b rfl; exact hj ((hH o ho).2 b)

instance instNe : Nonempty (ZMod 2) := ⟨0⟩

lemma dark_half {H : Hist (Tgt m S A) (S × Lab)} (hH : Dark e H) (h0 : mass (GP e c d upd m0) (unif (ZMod 2)) H ≠ 0) (b : ZMod 2) :
    (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = b} = 2⁻¹ := by
  have hP := belief_prob h0
  have h1 : ∀ b, (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = b} = (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = 0} := fun b => by
    have : ∀ b, (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = b} = (mass (GP e c d upd m0) (unif (ZMod 2)) H)⁻¹ * ((Fintype.card (ZMod 2) : ℝ≥0∞)⁻¹ * (GP e c d upd m0).like H 0) := fun b => by
      have h2 := belief_lintegral (G := GP e c d upd m0) (μ := unif (ZMod 2)) H (f := {θ | id θ = b}.indicator 1) (measurable_one.indicator (Set.to_countable _).measurableSet)
      rw [lintegral_indicator_one (Set.to_countable _).measurableSet] at h2
      have h3 : ∑ θ, (GP e c d upd m0).like H θ * {θ : ZMod 2 | id θ = b}.indicator 1 θ = (GP e c d upd m0).like H 0 := by
        rw [Finset.sum_eq_single b]
        · rw [Set.indicator_of_mem (by exact rfl), Pi.one_apply, mul_one, like_dark hH b 0]
        · intro b' _ hb'; rw [Set.indicator_of_notMem hb', mul_zero]
        · simp
      rw [h2, ← mass, lintegral_unif (ZMod 2) (fun θ => (GP e c d upd m0).like H θ * {θ : ZMod 2 | id θ = b}.indicator 1 θ), h3]
    rw [this, this]
  have h2 : (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = 0} + (GP e c d upd m0).belief (unif (ZMod 2)) H {θ | id θ = 1} = 1 := by
    rw [← measure_union (by rw [Set.disjoint_left]; rintro x (hx : x = 0) (hx' : x = 1); rw [hx] at hx'; exact absurd hx' (by decide)) (Set.to_countable _).measurableSet, ← hP.measure_univ]
    congr 1; ext x; simp only [id, Set.mem_union, Set.mem_ofPred_eq, Set.mem_univ, iff_true]; revert x; decide
  rw [h1 1, ← two_mul] at h2
  rw [h1 b]; exact ENNReal.eq_inv_of_mul_eq_one_left (by rw [mul_comm]; exact h2)

/-- `a` in state `x` at first, idle in the other states, `b` later. -/
def planP (e : Acts A) (x : S) (a b : A) : Fin (m + 1) → M → S → A := fun t _ y => if t = 0 then if y = x then a else e.idle else b

lemma act_planP (x : S) (a b : A) (y : S) : ac (planP (m := m) e x a b) y = if y = x then a else e.idle := rfl

lemma reachP_later (i : Fin m) (σ : Fin (m + 1) → M → S → A) (θ x a) : (GP e c d upd m0).reach σ (some (i.succ, x, a)) θ ≤ iS := by
  rw [stay_reach, ← noise_one (none : Tgt m S A) x]
  exact measure_mono fun v hv => mem_later (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl) (fun _ _ _ _ => rfl) hv

lemma reachP_plan (i : Fin m) (x' : S) (a' : A) (θ x a) : (GP e c d upd m0).reach (planP e x' a' a) (some (i.succ, x, a)) θ = iS := by
  rw [stay_reach, ← noise_one (none : Tgt m S A) x]
  congr 1; ext v
  simp only [Set.mem_ofPred_eq]
  rw [mem_later_plain (r0 := (none, 0)) (b := fun _ _ => a) (fun _ => rfl) (fun _ => rfl) (fun _ _ _ _ => rfl) (fun i μ x => by simp [planP, Fin.succ_ne_zero])]
  simp [nxP]

section Pick
variable {ν : Measure (ZMod 2)} [IsProbabilityMeasure ν]

lemma mcostP (hc : c ≤ 1) (hd : d ≤ 1) (hν : ∀ b, ν {θ | id θ = b} = 2⁻¹) (σ : Fin (m + 1) → M → S → A) :
    ∫⁻ θ, (GP e c d upd m0).cost σ θ ∂ν = mean e c d (ac σ default) * iS := by
  simp only [costP hc hd]
  rw [lintegral_mul_const _ Measurable.of_discrete]
  congr 1
  exact toll_mean (sec := id) (fun _ => (Set.to_countable _).measurableSet) hν _

lemma pickP (hc : c ≤ 1) (hdc : d < c) (hd : d < 2⁻¹) (hd0 : d ≠ 0) (hν : ∀ b, ν {θ | id θ = b} = 2⁻¹) (j : Tgt m S A) (σ : Fin (m + 1) → M → S → A)
    (hb : ∀ σ', ∫⁻ θ, price (GP e c d upd m0) σ j θ ∂ν ≤ ∫⁻ θ, price (GP e c d upd m0) σ' j θ ∂ν) :
    ∫⁻ θ, price (GP e c d upd m0) σ j θ ∂ν ≠ ∞ ∧ ((∃ a, j = some (0, default, a) ∧ ac σ default = a) ∨
      ((∀ a, j ≠ some (0, default, a)) ∧ ac σ default ≠ e.go ∧ ∀ b, ac σ default ≠ e.bt b)) := by
  have hd1 : d ≤ 1 := hd.le.trans (by simp)
  have hdt : d ≠ ∞ := (hd1.trans_lt ENNReal.one_lt_top).ne
  have hct : c ≠ ∞ := (hc.trans_lt ENNReal.one_lt_top).ne
  have cancel : ∀ x, x * iS / iS = x := fun x => ENNReal.mul_div_cancel_right iS_ne_zero iS_ne_top
  have hdiv : ∀ (σ' : Fin (m + 1) → M → S → A) (r : ℝ≥0∞), ∫⁻ θ, (GP e c d upd m0).cost σ' θ / r ∂ν = mean e c d (ac σ' default) * iS / r := fun σ' r => by
    simp only [div_eq_mul_inv]; rw [lintegral_mul_const _ ((GP e c d upd m0).cost_meas σ'), mcostP hc hd1 hν]
  have hm0 : ∀ a, mean e c d a * iS ≠ 0 := fun a => mul_ne_zero (fun h => hd0 (le_zero_iff.1 (h ▸ le_mean hdc.le hd.le a))) iS_ne_zero
  have idle : ∀ {t : ℝ≥0∞}, mean e c d (ac σ default) ≤ d → ac σ default ≠ e.go ∧ ∀ b, ac σ default ≠ e.bt b := fun h =>
    mean_idle_of_lt (t := min c 2⁻¹) (h.trans_lt (lt_min hdc hd)) (min_le_left _ _) (min_le_right _ _)
  rcases j with _ | ⟨t, x, a⟩
  · have h1 : ∀ σ', ∫⁻ θ, price (GP e c d upd m0) σ' none θ ∂ν = mean e c d (ac σ' default) * iS / 1 := fun σ' => by
      rw [← hdiv]; refine lintegral_congr fun θ => ?_
      rw [price, reach_none (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl)]
    have h2 := hb (planP e default e.idle e.idle)
    rw [h1, h1, act_planP, if_pos rfl, mean_idle, div_one, div_one] at h2
    refine ⟨?_, Or.inr ⟨by simp, idle (t := 0) ((ENNReal.mul_le_mul_iff_left iS_ne_zero iS_ne_top).1 h2)⟩⟩
    rw [h1, div_one]; exact ENNReal.mul_ne_top (mean_ne_top hct hdt _) iS_ne_top
  · rcases Fin.eq_zero_or_eq_succ t with rfl | ⟨i, rfl⟩
    · have h1 : ∀ σ', ∫⁻ θ, price (GP e c d upd m0) σ' (some (0, x, a)) θ ∂ν = if ac σ' x = a then mean e c d (ac σ' default) else ∞ := fun σ' => by
        have : ∀ θ, price (GP e c d upd m0) σ' (some (0, x, a)) θ = (GP e c d upd m0).cost σ' θ / (if ac σ' x = a then iS else 0) := fun θ => by rw [price, reachP (m := m)]
        rw [lintegral_congr this, hdiv]
        split_ifs with h
        · exact cancel _
        · exact ENNReal.div_zero (hm0 _)
      have h2 := hb (planP e x a a)
      rw [h1 (planP e x a a), if_pos (by rw [act_planP, if_pos rfl]), act_planP, h1 σ] at h2
      have h3 : ac σ x = a := by
        by_contra h; rw [if_neg h] at h2
        exact mean_ne_top hct hdt _ (top_unique h2)
      rw [if_pos h3] at h2
      refine ⟨by rw [h1, if_pos h3]; exact mean_ne_top hct hdt _, ?_⟩
      by_cases hx : x = default
      · subst hx; exact Or.inl ⟨a, rfl, h3⟩
      · rw [if_neg (Ne.symm hx), mean_idle] at h2
        exact Or.inr ⟨fun a' h => hx (by simp at h; exact h.1), idle (t := 0) h2⟩
    · have h2 := hb (planP e default e.idle a)
      have h3 : ∫⁻ θ, price (GP e c d upd m0) (planP e default e.idle a) (some (i.succ, x, a)) θ ∂ν = d := by
        have : ∀ θ, price (GP e c d upd m0) (planP e default e.idle a) (some (i.succ, x, a)) θ = (GP e c d upd m0).cost (planP e default e.idle a) θ / iS := fun θ => by
          rw [price, reachP_plan]
        rw [lintegral_congr this, hdiv, cancel, act_planP, if_pos rfl, mean_idle]
      rw [h3] at h2
      refine ⟨ne_top_of_le_ne_top hdt h2, Or.inr ⟨fun a' h => ?_, idle (t := 0) (le_trans ?_ h2)⟩⟩
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact Fin.succ_ne_zero i h.1
      · rw [← cancel (mean e c d (ac σ default)), ← hdiv]
        exact lintegral_mono fun θ => ENNReal.div_le_div_left (reachP_later i σ θ x a) _

end Pick

/-- The three informative actions. -/
def alt (e : Acts A) : Option (ZMod 2) → A
  | none => e.go
  | some b => e.bt b

lemma alt_inj : Function.Injective (alt e) := by
  rintro (_ | a) (_ | b) h
  · rfl
  · exact absurd h.symm (e.bt_go b)
  · exact absurd h (e.bt_go a)
  · exact congrArg _ (e.inj h)

/-- The targets that show the bit. -/
abbrev tg (e : Acts A) (i : Option (ZMod 2)) : Tgt m S A := some (0, default, alt e i)

lemma dark_iff {H : Hist (Tgt m S A) (S × Lab)} : Dark e H ↔ ∀ o ∈ H, ∀ i, o (tg e i) = none :=
  forall₂_congr fun _ _ => ⟨fun h i => by cases i; exacts [h.1, h.2 _], fun h => ⟨h none, fun b => h (some b)⟩⟩

lemma dark_append {H : Hist (Tgt m S A) (S × Lab)} (hH : Dark e H) {t : Tree (Tgt m S A) (S × Lab)} {u} (h : ∀ i, tg e i ∉ t.visit u) : Dark e (H ++ [t.seen u]) := by
  rw [dark_iff] at *
  intro o ho i
  rcases List.mem_append.1 ho with ho | ho
  · exact hH o ho i
  · rw [List.mem_singleton.1 ho]; exact Tree.seen_not (h i)

lemma dark_stay {H : Hist (Tgt m S A) (S × Lab)} (hH : Dark e H) (σ : Fin (m + 1) → M → S → A) (θ : ZMod 2) :
    1 ≤ ∫⁻ u, (if Dark e (H ++ [((GP e c d upd m0).tree σ).seen u]) then 1 else 0) ∂(GP e c d upd m0).draw θ + ∑ i, (GP e c d upd m0).reach σ (tg e i) θ := by
  have h1 : ∀ j, (GP e c d upd m0).reach σ j θ = ∫⁻ u, (if j ∈ ((GP e c d upd m0).tree σ).visit u then 1 else 0) ∂(GP e c d upd m0).draw θ := fun j => by
    rw [World.reach, ← lintegral_indicator_one (Set.to_countable _).measurableSet]; exact lintegral_congr fun u => by simp [Set.indicator]
  simp only [h1]
  rw [← lintegral_finsetSum _ fun _ _ => Measurable.of_discrete, ← lintegral_add_left Measurable.of_discrete]
  calc (1 : ℝ≥0∞) = ∫⁻ _u, 1 ∂(GP e c d upd m0).draw θ := by simp
    _ ≤ _ := lintegral_mono fun u => ?_
  by_cases h : ∀ i, tg e i ∉ ((GP e c d upd m0).tree σ).visit u
  · rw [if_pos (dark_append hH h)]; exact le_self_add
  · push Not at h; obtain ⟨i, hi⟩ := h
    refine le_add_left (le_trans ?_ (Finset.single_le_sum (fun _ _ => zero_le) (Finset.mem_univ i)))
    rw [if_pos hi]

/-- Sum of `1 / loss` over the informative actions. -/
lemma sum_mean : ∑ i, (mean e c d (alt e i))⁻¹ = c⁻¹ + 4 := by
  rw [Fintype.sum_option]
  simp only [alt, mean_go, mean_bt, inv_inv, Finset.sum_const, Finset.card_univ, ZMod.card]
  norm_num

/-- A lower bound on the loss of every such rule. -/
lemma lossP_lower (hc : c ≤ 1) (hdc : d < c) (hd : d < 2⁻¹) (hd0 : d ≠ 0) {ρ : ℝ≥0∞} (hρ : ρ = Fintype.card (Tgt m S A)) (D : Draw (GP (m := m) e c d upd m0) ρ) (n : ℕ) :
    ρ / (c⁻¹ + 4) ≤ ∫⁻ θ, D.loss (unif (ZMod 2)) n [] θ ∂unif (ZMod 2) + ρ / (c⁻¹ + 4) * (1 - d * iS / (ρ / (c⁻¹ + 4))) ^ n := by
  have hd1 : d ≤ 1 := hd.le.trans (by simp)
  have hdt : d ≠ ∞ := (hd1.trans_lt ENNReal.one_lt_top).ne
  have hct : c ≠ ∞ := (hc.trans_lt ENNReal.one_lt_top).ne
  have hc0 : c ≠ 0 := (zero_le.trans_lt hdc).ne'
  set Z : ℝ≥0∞ := c⁻¹ + 4 with hZ
  have hZ0 : Z ≠ 0 := by rw [hZ]; simp
  have hZt : Z ≠ ∞ := ENNReal.add_ne_top.2 ⟨ENNReal.inv_ne_top.2 hc0, by norm_num⟩
  have hρ0 : ρ ≠ 0 := D.pos
  have hρt : ρ ≠ ∞ := by rw [hρ]; exact ENNReal.natCast_ne_top _
  set K := ρ / Z with hK
  have hK0 : K ≠ 0 := ENNReal.div_ne_zero.2 ⟨hρ0, hZt⟩
  have hKt : K ≠ ∞ := ENNReal.div_ne_top hρt hZ0
  have key := decay (G := GP (m := m) e c d upd m0) (μ := unif (ZMod 2)) (K := K) (q := 1 - d * iS / K) (Un := Dark e)
    (w := fun H => D.p ((GP (m := m) e c d upd m0).belief (unif (ZMod 2)) H)) (s := fun H => D.s ((GP (m := m) e c d upd m0).belief (unif (ZMod 2)) H)) (fun H h0 hH => ?_) (fun H => D.sum _) n [] (by simp [Dark])
  · simpa [mass_nil, World.like, Draw.loss] using key
  have hP := belief_prob h0
  set ν := (GP (m := m) e c d upd m0).belief (unif (ZMod 2)) H with hν
  have half : ∀ b, ν {θ | id θ = b} = 2⁻¹ := dark_half hH h0
  have pk := fun j => pickP (e := e) (upd := upd) (m0 := m0) hc hdc hd hd0 half j (D.s ν j) fun σ' => D.best ν σ' j
  have mc := fun σ : Fin (m + 1) → M → S → A => mcostP (e := e) (upd := upd) (m0 := m0) hc hd1 half σ
  have fc := forced D hρ ν (fun j => (pk j).1) fun j => by rw [mc]; exact ENNReal.mul_ne_top (mean_ne_top hct hdt _) iS_ne_top
  set L := ∑ i, D.p ν i * ∫⁻ θ, (GP (m := m) e c d upd m0).cost (D.s ν i) θ ∂ν with hL
  have hact : ∀ i j, ac (D.s ν j) default = alt e i ↔ j = tg e i := fun i j => by
    constructor
    · intro h
      rcases (pk j).2 with ⟨a, rfl, h1⟩ | ⟨-, h1, h2⟩
      · rw [tg, ← h, h1]
      · cases i with
        | none => exact absurd h h1
        | some b => exact absurd h (h2 b)
    · rintro rfl
      rcases (pk (tg e i)).2 with ⟨a, h, h1⟩ | ⟨h1, -, -⟩
      · rw [h1]; simp only [tg, Option.some.injEq, Prod.mk.injEq, true_and] at h; exact h.symm
      · exact absurd rfl (h1 _)
  constructor
  · have h1 : d * iS ≤ L := by
      calc d * iS = ∑ i, D.p ν i * (d * iS) := by rw [← Finset.sum_mul, D.sum, one_mul]
        _ ≤ L := Finset.sum_le_sum fun i _ => by rw [mc]; gcongr; exact le_mean hdc.le hd.le _
    calc K = 1 * K := (one_mul K).symm
      _ ≤ (d * iS / K + (1 - d * iS / K)) * K := by gcongr; exact le_add_tsub
      _ = d * iS + (1 - d * iS / K) * K := by rw [add_mul, ENNReal.div_mul_cancel hK0 hKt]
      _ ≤ _ := by gcongr
  · set P := ∑ i, D.p ν i * ∫⁻ θ, ∫⁻ u, (if Dark e (H ++ [((GP (m := m) e c d upd m0).tree (D.s ν i)).seen u]) then 1 else 0) ∂(GP (m := m) e c d upd m0).draw θ ∂ν with hPdef
    have h1 : 1 ≤ P + ∑ i, D.p ν (tg e i) * iS := by
      have h2 : ∀ j, 1 ≤ ∫⁻ θ, ∫⁻ u, (if Dark e (H ++ [((GP (m := m) e c d upd m0).tree (D.s ν j)).seen u]) then 1 else 0) ∂(GP (m := m) e c d upd m0).draw θ ∂ν + ∑ i, if j = tg e i then iS else 0 := fun j => by
        have h3 : ∀ θ, ∑ i, (GP (m := m) e c d upd m0).reach (D.s ν j) (tg e i) θ = ∑ i, if j = tg e i then iS else 0 := fun θ => by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [reachP]; simp only [hact i j]
        calc (1 : ℝ≥0∞) = ∫⁻ _θ, 1 ∂ν := by simp
          _ ≤ ∫⁻ θ, (∫⁻ u, (if Dark e (H ++ [((GP (m := m) e c d upd m0).tree (D.s ν j)).seen u]) then 1 else 0) ∂(GP (m := m) e c d upd m0).draw θ + ∑ i, if j = tg e i then iS else 0) ∂ν :=
              lintegral_mono fun θ => by rw [← h3 θ]; exact dark_stay hH _ θ
          _ = _ := by rw [lintegral_add_right _ measurable_const]; simp
      calc (1 : ℝ≥0∞) = ∑ j, D.p ν j * 1 := by simp [D.sum]
        _ ≤ ∑ j, D.p ν j * (_ + ∑ i, if j = tg e i then iS else 0) := Finset.sum_le_sum fun j _ => mul_le_mul_right (h2 j) _
        _ = _ := by
            simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
            congr 1
            rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun i _ => ?_
            simp
    have h2 : (∑ i, D.p ν (tg e i) * iS) * K = L := by
      have h3 : ∀ i, ρ * (D.p ν (tg e i) * iS) = L * (mean e c d (alt e i))⁻¹ := fun i => by
        have h4 := fc (tg e i)
        rw [mc, (hact i _).2 rfl] at h4
        have h5 : mean e c d (alt e i) ≠ 0 := fun h => hd0 (nonpos_iff_eq_zero.1 (h ▸ le_mean hdc.le hd.le _))
        rw [← h4]
        calc ρ * (D.p ν (tg e i) * iS) = ρ * (D.p ν (tg e i) * iS) * (mean e c d (alt e i) * (mean e c d (alt e i))⁻¹) := by
              rw [ENNReal.mul_inv_cancel h5 (mean_ne_top hct hdt _), mul_one]
          _ = _ := by ring
      calc _ = (∑ i, ρ * (D.p ν (tg e i) * iS)) / Z := by rw [← Finset.mul_sum, hK, mul_comm, ENNReal.mul_div_right_comm]
        _ = L * Z / Z := by simp only [h3]; rw [← Finset.mul_sum, sum_mean]
        _ = L := ENNReal.mul_div_cancel_right hZ0 hZt
    calc K = 1 * K := (one_mul K).symm
      _ ≤ (P + ∑ i, D.p ν (tg e i) * iS) * K := by gcongr
      _ = _ := by rw [add_mul, h2, add_comm]

/-- Some entry has been seen. -/
def Lit (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) : Prop := ∃ o ∈ H, ∃ y, o (tg e none) = some y

/-- Enter until the bit is seen, then bet on it. -/
noncomputable def solveP (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) : Fin (m + 1) → M → S → A :=
  if h : Lit e H then fun _ _ _ => e.bt (h.choose_spec.2.choose.2.1.getD 0) else fun _ _ _ => e.go

/-- What was seen of the entry is true. -/
def Fair (e : Acts A) (θ : ZMod 2) (H : Hist (Tgt m S A) (S × Lab)) : Prop := ∀ o ∈ H, ∀ y, o (tg e none) = some y → y.2.1 = some θ

lemma solveP_le (hc : c ≤ 1) (hd : d ≤ 1) (θ : ZMod 2) : ∀ n (H : Hist (Tgt m S A) (S × Lab)), Fair e θ H →
    plain (GP (m := m) e c d upd m0) (solveP e) n H θ ≤ if Lit e H then 0 else c := by
  intro n
  induction n with
  | zero => intro H _; simp [plain, World.loss, World.total]
  | succ n ih =>
    intro H hH
    set t := (GP (m := m) e c d upd m0).tree (solveP e H) with ht
    have hF : ∀ v, Fair e θ (H ++ [t.seen (shown nxP (lbP e) θ v)]) := fun v o ho y hy => by
      rcases List.mem_append.1 ho with ho | ho
      · exact hH o ho y hy
      · rw [List.mem_singleton.1 ho] at hy
        by_cases h : tg e none ∈ t.visit (shown nxP (lbP e) θ v)
        · rw [Tree.seen_mem h] at hy; rw [← Option.some.inj hy]; simp [shown, lbP, alt]
        · rw [Tree.seen_not h] at hy; exact absurd hy (by simp)
    rw [plain_succ, costP hc hd]
    by_cases hL : Lit e H
    · have h1 : solveP (M := M) e H = fun _ _ _ => e.bt θ := by
        have h2 := hH _ hL.choose_spec.1 _ hL.choose_spec.2.choose_spec
        rw [solveP, dif_pos hL, h2]; rfl
      rw [if_pos hL, h1]
      have h2 : toll e c d (ac (fun (_ : Fin (m + 1)) (_ : M) (_ : S) => e.bt θ) default) θ = 0 := by simp [act, toll, e.bt_go]
      rw [h2, zero_mul, zero_add, ← h1, stay_lintegral]
      refine (lintegral_mono fun v => (ih _ (hF v)).trans (le_of_eq (if_pos ?_))).trans (by simp)
      obtain ⟨o, ho, h⟩ := hL; exact ⟨o, List.mem_append_left _ ho, h⟩
    · have h1 : solveP (M := M) e H = fun _ _ _ => e.go := dif_neg hL
      have h2 : toll e c d (ac (solveP (M := M) e H) default) θ = c := by rw [h1]; simp [act, toll]
      have h3 : (GP (m := m) e c d upd m0).reach (solveP e H) (tg e none) θ = iS := by rw [reachP, h1]; exact if_pos rfl
      rw [if_neg hL, h2]
      calc _ ≤ c * iS + ∫⁻ u, (if tg e none ∈ ((GP (m := m) e c d upd m0).tree (solveP e H)).visit u then 0 else c) ∂(GP (m := m) e c d upd m0).draw θ := by
            refine add_le_add le_rfl ?_
            rw [stay_lintegral, stay_lintegral]
            refine lintegral_mono fun v => (ih _ (hF v)).trans ?_
            by_cases h : tg e none ∈ t.visit (shown nxP (lbP e) θ v)
            · rw [if_pos ⟨_, List.mem_append_right _ (List.mem_singleton_self _), _, Tree.seen_mem h⟩]; exact zero_le
            · rw [if_neg h]; split_ifs <;> simp
        _ = c * iS + (1 - iS) * c := by rw [skip, h3]
        _ = c := by
            rw [mul_comm c, ← add_mul, add_tsub_cancel_of_le, one_mul]
            exact ENNReal.inv_le_one.2 (by exact_mod_cast Fintype.card_pos)

end ProbeFamily

section
local instance : MeasurableSpace (ZMod 2) := ⊤
local instance : DiscreteMeasurableSpace (ZMod 2) := ⟨fun _ => trivial⟩
local instance : MeasurableSpace (Option (ZMod 2)) := ⊤
local instance : DiscreteMeasurableSpace (Option (ZMod 2)) := ⟨fun _ => trivial⟩

lemma probe_numbers {η ρ q : ℝ≥0∞} (hη : η ≠ 0) (h1 : η ≤ 1) (hρ0 : ρ ≠ 0) (hρt : ρ ≠ ∞) (hq : q < 1) {X : ℕ → ℝ≥0∞}
    (low : ∀ n, ρ / ((η / 8)⁻¹ + 4) ≤ X n + ρ / ((η / 8)⁻¹ + 4) * q ^ n) : ∃ N, 0 < X N ∧ ρ * (η / 8) ≤ (1 + η) * X N := by
  have ht : η ≠ ∞ := (h1.trans_lt ENNReal.one_lt_top).ne
  set c := η / 8 with hc
  have hc0 : c ≠ 0 := ENNReal.div_ne_zero.2 ⟨hη, by norm_num⟩
  have hct : c ≠ ∞ := ENNReal.div_ne_top ht (by norm_num)
  have h4c : 4 * c = η / 2 := by
    rw [hc, div_eq_mul_inv, div_eq_mul_inv, show (8 : ℝ≥0∞) = 4 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp)]
    calc 4 * (η * (4⁻¹ * 2⁻¹)) = (4 * 4⁻¹) * (η * 2⁻¹) := by ring
      _ = _ := by rw [ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
  have hZ0 : c⁻¹ + 4 ≠ 0 := by simp
  have hZt : c⁻¹ + 4 ≠ ∞ := ENNReal.add_ne_top.2 ⟨ENNReal.inv_ne_top.2 hc0, by norm_num⟩
  set K := ρ / (c⁻¹ + 4) with hK
  have hK0 : K ≠ 0 := ENNReal.div_ne_zero.2 ⟨hρ0, hZt⟩
  have hKt : K ≠ ∞ := ENNReal.div_ne_top hρt hZ0
  have hKc : ρ * c = K + 4 * c * K := by
    calc ρ * c = K * (c⁻¹ + 4) * c := by rw [hK, ENNReal.div_mul_cancel hZ0 hZt]
      _ = (c⁻¹ * c) * K + 4 * c * K := by ring
      _ = _ := by rw [ENNReal.inv_mul_cancel hc0 hct, one_mul]
  obtain ⟨N, hN⟩ := ((ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one hq).eventually_lt_const (show (0 : ℝ≥0∞) < η / 4 from ENNReal.div_pos hη (by norm_num))).exists
  have low := low N
  have h2 : K + η / 2 * K ≤ (1 + η) * X N := by
    have h3 : K ≤ X N + η / 4 * K := low.trans (by rw [mul_comm K]; gcongr)
    have h4 : (1 + η) * K ≤ (1 + η) * X N + η / 2 * K := by
      calc (1 + η) * K ≤ (1 + η) * (X N + η / 4 * K) := by gcongr
        _ = (1 + η) * X N + (1 + η) * (η / 4) * K := by ring
        _ ≤ (1 + η) * X N + 2 * (η / 4) * K := by gcongr; rw [← one_add_one_eq_two]; gcongr
        _ = _ := by
            congr 2
            rw [div_eq_mul_inv, div_eq_mul_inv, show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp)]
            calc 2 * (η * (2⁻¹ * 2⁻¹)) = (2 * 2⁻¹) * (η * 2⁻¹) := by ring
              _ = _ := by rw [ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
    have h5 : (1 + η) * K = K + η / 2 * K + η / 2 * K := by
      rw [add_assoc, ← add_mul, ENNReal.add_halves]; ring
    rw [h5] at h4
    exact (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top (ENNReal.div_ne_top ht (by norm_num)) hKt)).1 h4
  refine ⟨N, pos_iff_ne_zero.2 fun h => ?_, by rw [hKc, h4c]; exact h2⟩
  rw [h, mul_zero] at h2
  exact hK0 (by simpa using (add_eq_zero.1 (nonpos_iff_eq_zero.1 h2)).1)

/-- **The first factor `1 + T S A` is needed.** For all sizes with at least 4 actions, two equally likely worlds and pay at most 1 on which every rule of `BamdpTarget`, whatever its choice among
best plans and whatever the memory of its plans, loses at least `(1 + T S A) / (1 + η)` times what some other agent loses. -/
theorem targets_needed {T : ℕ} (hT : 0 < T) (S A : Type) [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S]
    (hA : 4 ≤ Fintype.card A) {η : ℝ≥0∞} (hη : η ≠ 0) :
    ∃ (lik : Option (Fin T × S × A) → Kernel (ZMod 2) (S × Lab)) (_ : ∀ j, IsMarkovKernel (lik j)) (pay : S × Lab → ℝ≥0∞), (∀ y, pay y ≤ 1) ∧
      ∀ (M : Type) [Fintype M] (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M) (D : Draw (mdp lik Prod.fst upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ)),
        ∃ (N : ℕ) (h : Hist (Option (Fin T × S × A)) (S × Lab) → Fin T → M → S → A), 0 < ∫⁻ θ, D.loss (unif (ZMod 2)) N [] θ ∂unif (ZMod 2) ∧
          (1 + T * Fintype.card S * Fintype.card A : ℕ) * ∫⁻ θ, plain (mdp lik Prod.fst upd m0 pay) h N [] θ ∂unif (ZMod 2) ≤
            (1 + η) * ∫⁻ θ, D.loss (unif (ZMod 2)) N [] θ ∂unif (ZMod 2) := by
  obtain ⟨m, rfl⟩ : ∃ m, T = m + 1 := ⟨T - 1, by omega⟩
  obtain ⟨e⟩ := exists_acts hA
  wlog h1 : η ≤ 1 generalizing η
  · obtain ⟨lik, i, pay, hp, h⟩ := this one_ne_zero le_rfl
    refine ⟨lik, i, pay, hp, fun M _ upd m0 D => ?_⟩
    obtain ⟨N, h, h2, h3⟩ := h M upd m0 D
    exact ⟨N, h, h2, h3.trans (by gcongr; exact (not_le.1 h1).le)⟩
  have ht : η ≠ ∞ := (h1.trans_lt ENNReal.one_lt_top).ne
  set c := η / 8 with hc
  have hc0 : c ≠ 0 := ENNReal.div_ne_zero.2 ⟨hη, by norm_num⟩
  have hct : c ≠ ∞ := ENNReal.div_ne_top ht (by norm_num)
  have hc1 : c ≤ 2⁻¹ := by
    rw [hc, ENNReal.div_le_iff (by norm_num) (by norm_num)]
    refine h1.trans ?_
    rw [show (8 : ℝ≥0∞) = 2 * 4 by norm_num, ← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num)]; norm_num
  have hc2 : c ≤ 1 := hc1.trans (by simp)
  set d := c / 2 with hd
  have hdc : d < c := ENNReal.half_lt_self hc0 hct
  have hd0 : d ≠ 0 := ENNReal.div_ne_zero.2 ⟨hc0, by norm_num⟩
  refine ⟨lk nxP (lbP e), inferInstance, fun y => val c d 0 y.2.2, fun y => val_le zero_le _, fun M _ upd m0 D => ?_⟩
  have hcard : ((1 + (m + 1) * Fintype.card S * Fintype.card A : ℕ) : ℝ≥0∞) = Fintype.card (Tgt m S A) := by
    congr 1; simp; ring
  have low := lossP_lower (e := e) (upd := upd) (m0 := m0) hc2 hdc (hdc.trans_le hc1) hd0 hcard D
  have hρt : ((1 + (m + 1) * Fintype.card S * Fintype.card A : ℕ) : ℝ≥0∞) ≠ ∞ := ENNReal.natCast_ne_top _
  have hKt := ENNReal.div_ne_top hρt (show c⁻¹ + 4 ≠ 0 by simp)
  obtain ⟨N, h2, h3⟩ := probe_numbers hη h1 D.pos hρt (ENNReal.sub_lt_self (by simp) one_ne_zero (ENNReal.div_ne_zero.2 ⟨mul_ne_zero hd0 iS_ne_zero, hKt⟩)) low
  refine ⟨N, solveP e, h2, le_trans (mul_le_mul_right ?_ _) h3⟩
  exact (lintegral_mono fun θ => (solveP_le hc2 (hdc.le.trans hc2) θ N [] (by simp [Fair])).trans (le_of_eq (if_neg (by simp [Lit])))).trans (le_of_eq (by rw [lintegral_const, measure_univ, mul_one]))

end

/-! ### The second factor -/

section ShareFamily
local instance : MeasurableSpace (ZMod 2) := ⊤
local instance : DiscreteMeasurableSpace (ZMod 2) := ⟨fun _ => trivial⟩
local instance : MeasurableSpace (Option (ZMod 2)) := ⊤
local instance : DiscreteMeasurableSpace (Option (ZMod 2)) := ⟨fun _ => trivial⟩
variable {S A M : Type*} {m : ℕ} [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S] [Fintype M]

/-- A world is a table of bits, one row per state. All rows have the same sum. -/
abbrev Table (S : Type*) [Inhabited S] (m : ℕ) := {z : S → Fin m → ZMod 2 // ∀ x, ∑ i, z x i = ∑ i, z default i}

instance : Nonempty (Table S m) := ⟨⟨fun _ _ => 0, fun _ => rfl⟩⟩

/-- The hidden bit is the common sum. -/
def bit (θ : Table S m) : ZMod 2 := ∑ i, θ.1 default i

/-- The entry leads to a state drawn at random, other first actions to the state `default`. Then the state stays. -/
def nxS (e : Acts A) : Tgt m S A → S → S
  | none, s => s
  | some (t, x, a), s => if t = 0 then if a = e.go then s else default else x

/-- After the first step the entry action shows a bit of the row, but not in `default`. -/
noncomputable def lbS (e : Acts A) : Tgt m S A → Table S m → Lab
  | none, _ => (none, 0)
  | some (t, x, a), θ => Fin.cases (none, tag e a (bit θ)) (fun i => if a = e.go then (if x = default then none else some (θ.1 x i), 0) else (none, 4)) t

variable (e : Acts A) (c d ε : ℝ≥0∞) (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M)

noncomputable abbrev GS : World (Table S m) (Tgt m S A) (S × Lab) (Fin (m + 1) → M → S → A) := stay (nxS e) (lbS e) upd m0 fun l => val c d ε l.2

/-- What a visit loses. -/
noncomputable def lossS : Tgt m S A → Table S m → ℝ≥0∞
  | none, _ => 0
  | some (t, _, a), θ => if t = 0 then toll e c d a (bit θ) else if a = e.go then ε else 0

variable {e c d ε upd m0}

local notation "ac" => act m0 ((none, 0) : Lab)
local notation "iS" => (Fintype.card S : ℝ≥0∞)⁻¹

/-- A share: bit `i` of row `x`. -/
abbrev dig (e : Acts A) (i : Fin m) (x : S) : Tgt m S A := some (i.succ, x, e.go)
/-- A bet at the first state `x`. -/
abbrev bet (e : Acts A) (x : S) (b : ZMod 2) : Tgt m S A := some (0, x, e.bt b)

lemma reachS (σ : Fin (m + 1) → M → S → A) (θ x a) : (GS e c d ε upd m0).reach σ (some (0, x, a)) θ = if ac σ x = a then iS else 0 :=
  reach_first (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl) σ θ x a

lemma nxS_stay (i : Fin m) (x : S) (a : A) (s : S) : nxS e (some (i.succ, x, a)) s = x := by simp [nxS, Fin.succ_ne_zero]

/-- The state after the first step. -/
def land (e : Acts A) (a : S → A) (v : Tgt m S A → S) : S := nxS (m := m) e (some (0, v none, a (v none))) (v (some (0, v none, a (v none))))

/-- Share of first states with an entry. -/
noncomputable def ent (e : Acts A) (a : S → A) : ℝ≥0∞ := (Finset.univ.filter fun x => a x = e.go).card * iS

lemma ent_le (a : S → A) : ent e a ≤ 1 := by
  calc ent e a ≤ Fintype.card S * iS := by unfold ent; gcongr; exact Finset.card_le_univ _
    _ = 1 := ENNReal.mul_inv_cancel (card_ne S) (ENNReal.natCast_ne_top _)

lemma ent_all {a : S → A} (h : ∀ x, a x = e.go) : ent e a = 1 := by
  rw [ent, Finset.filter_true_of_mem fun x _ => h x]; exact ENNReal.mul_inv_cancel (card_ne S) (ENNReal.natCast_ne_top _)

lemma land_prob (a : S → A) (x : S) : (Measure.pi fun _ : Tgt m S A => unif S) {v | a (v none) = e.go ∧ v (some (0, v none, e.go)) = x} = ent e a * iS := by
  have h1 : {v : Tgt m S A → S | a (v none) = e.go ∧ v (some (0, v none, e.go)) = x} = ⋃ y ∈ Finset.univ.filter fun y => a y = e.go, {v | v none = y ∧ v (some (0, y, e.go)) = x} := by
    ext v; simp only [Set.mem_ofPred_eq, Finset.mem_filter, Finset.mem_univ, true_and, Set.mem_iUnion, exists_prop]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨_, h1, rfl, h2⟩
    · rintro ⟨y, h1, rfl, h2⟩; exact ⟨h1, h2⟩
  have h2 : (↑(Finset.univ.filter fun y => a y = e.go) : Set S).PairwiseDisjoint fun y => {v : Tgt m S A → S | v none = y ∧ v (some (0, y, e.go)) = x} := by
    intro y _ y' _ hy
    exact Set.disjoint_left.2 fun v (h : _ ∧ _) (h' : _ ∧ _) => hy (h.1.symm.trans h'.1)
  rw [h1, measure_biUnion_finset h2 fun _ _ => (Set.to_countable _).measurableSet,
    Finset.sum_congr rfl fun y _ => noise_two none (some (0, y, e.go)) (by simp) y x]
  rw [Finset.sum_const, nsmul_eq_mul, ent, mul_assoc]

lemma land_eq {a : S → A} {v : Tgt m S A → S} {x : S} (hx : x ≠ default) : land e a v = x ↔ a (v none) = e.go ∧ v (some (0, v none, e.go)) = x := by
  unfold land nxS
  by_cases h : a (v none) = e.go
  · simp [h]
  · simp [h, hx.symm]

lemma land_go (x : S) : (Measure.pi fun _ : Tgt m S A => unif S) {v | land e (fun _ => e.go) v = x} = iS := by
  have h := land_prob (m := m) (e := e) (fun _ : S => e.go) x
  rw [ent_all fun _ => rfl, one_mul] at h
  rw [← h]; congr 1; ext v; simp [land, nxS]

lemma reachS_later (i : Fin m) (σ : Fin (m + 1) → M → S → A) (θ) {x} (hx : x ≠ default) (a) : (GS e c d ε upd m0).reach σ (some (i.succ, x, a)) θ ≤ ent e (ac σ) * iS := by
  rw [stay_reach, ← land_prob (m := m) (ac σ) x]
  refine measure_mono fun v hv => (land_eq hx).1 ?_
  exact mem_later (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl) nxS_stay hv

/-- For a plan that ignores what it saw in the episode. -/
lemma reachS_plain (i : Fin m) {σ : Fin (m + 1) → M → S → A} {b : Fin m → S → A} (hb : ∀ i μ x, σ i.succ μ x = b i x) (θ x a) : (GS e c d ε upd m0).reach σ (some (i.succ, x, a)) θ =
    if b i x = a then (Measure.pi fun _ : Tgt m S A => unif S) {v | land e (ac σ) v = x} else 0 := by
  rw [stay_reach]
  have h1 : ∀ v, some (i.succ, x, a) ∈ (mdpTree Prod.fst upd m0 σ).visit (shown (nxS e) (lbS e) θ v) ↔ land e (ac σ) v = x ∧ b i x = a := fun v =>
    mem_later_plain (nx := nxS e) (lb := lbS e) (r0 := ((none, 0) : Lab)) (fun _ => rfl) (fun _ => rfl) nxS_stay hb
  simp only [h1]
  split_ifs with h
  · simp only [h, and_true]
  · simp [h]

/-- Expected number of shares asked for, the ones in `default` included. -/
noncomputable def digs (σ : Fin (m + 1) → M → S → A) (θ : Table S m) : ℝ≥0∞ := ∑ p : Fin m × S, (GS e c d ε upd m0).reach σ (dig e p.1 p.2) θ

lemma costS (hc : c ≤ 1) (hd : d ≤ 1) (hε : ε ≠ ∞) (σ : Fin (m + 1) → M → S → A) (θ : Table S m) : (GS e c d ε upd m0).cost σ θ =
    (∑ x, toll e c d (ac σ x) (bit θ)) * iS + ε * digs (e := e) (c := c) (d := d) (ε := ε) (upd := upd) (m0 := m0) σ θ := by
  have h1 : ∀ σ : Fin (m + 1) → M → S → A, ∑ j, lossS e c d ε j θ * (GS e c d ε upd m0).reach σ j θ =
      (∑ x, toll e c d (ac σ x) (bit θ)) * iS + ε * digs (e := e) (c := c) (d := d) (ε := ε) (upd := upd) (m0 := m0) σ θ := fun σ => by
    rw [Fintype.sum_option, Fintype.sum_prod_type, Fin.sum_univ_succ, digs, Fintype.sum_prod_type, Finset.sum_mul, Finset.mul_sum]
    simp only [lossS, zero_mul, zero_add, Fintype.sum_prod_type, reachS, if_true, Fin.succ_ne_zero, if_false]
    congr 1
    · refine Finset.sum_congr rfl fun x _ => ?_
      simp
    · refine Finset.sum_congr rfl fun i _ => ?_
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.sum_eq_single e.go]
      · simp
      · intro a _ ha; simp [ha]
      · simp
  rw [← h1]
  refine stay_cost (w := fun t => if t = 0 then 1 else ε) (fun t => by split_ifs <;> simp [hε]) (fun _ => rfl) (fun _ => rfl) (fun t x a θ => ?_) ⟨fun _ _ _ => e.bt (bit θ), ?_⟩ σ
  · refine Fin.cases ?_ (fun i => ?_) t
    · simp [lbS, lossS, val_tag hc hd]
    · by_cases ha : a = e.go <;> simp [lbS, lossS, val, ha, Fin.succ_ne_zero]
  · rw [h1]
    have h2 : digs (e := e) (c := c) (d := d) (ε := ε) (upd := upd) (m0 := m0) (fun (_ : Fin (m + 1)) (_ : M) (_ : S) => e.bt (bit θ)) θ = 0 :=
      Finset.sum_eq_zero fun p _ => by rw [reachS_plain p.1 (b := fun _ _ => e.bt (bit θ)) (fun _ _ _ => rfl), if_neg (e.bt_go _)]
    rw [h2]; simp [act, toll, e.bt_go]

local notation "𝔾" => GS (m := m) e c d ε upd m0
local notation "dg" => digs (m := m) (e := e) (c := c) (d := d) (ε := ε) (upd := upd) (m0 := m0)

/-- `a` first, `b` later. -/
def planG (a : S → A) (b : Fin m → S → A) : Fin (m + 1) → M → S → A := fun t _ y => Fin.cases (a y) (fun i => b i y) t

lemma act_planG (a : S → A) (b : Fin m → S → A) : ac (planG a b) = a := rfl

lemma digs_planG (a : S → A) (b : Fin m → S → A) (θ : Table S m) :
    dg (planG a b) θ = ∑ p : Fin m × S, if b p.1 p.2 = e.go then (Measure.pi fun _ : Tgt m S A => unif S) {v | land e a v = p.2} else 0 :=
  Finset.sum_congr rfl fun p _ => reachS_plain p.1 (fun _ _ _ => rfl) θ p.2 e.go

/-- Bit `g x` of each row `x` turned over. -/
def turn (g : S → Fin m) (θ : Table S m) : Table S m := ⟨fun x i => θ.1 x i + if i = g x then 1 else 0, fun x => by
  simp only [Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true, θ.2 x]⟩

lemma bit_turn (g : S → Fin m) (θ : Table S m) : bit (turn g θ) = bit θ + 1 := by
  simp [bit, turn, Finset.sum_add_distrib]

lemma turn_turn (g : S → Fin m) : Function.Involutive (turn (S := S) g) := fun θ => by
  apply Subtype.ext; funext x i
  have h : (1 : ZMod 2) + 1 = 0 := by decide
  simp only [turn]; split_ifs <;> simp [add_assoc, h]

section Pick
variable {ν : Measure (Table S m)} [IsProbabilityMeasure ν]

/-- If the sum of the losses is near its least value, no entry and no bet is in it. -/
lemma idle_of_sum {δ : ℝ≥0∞} (hc : c ≤ 2⁻¹) (hd : d + δ < c) (F : Finset S) (a : S → A) (h : ∑ x ∈ F, mean e c d (a x) ≤ ∑ _x ∈ F, d + δ) {x : S} (hx : x ∈ F) :
    a x ≠ e.go ∧ ∀ b, a x ≠ e.bt b := by
  have hdc : d < c := le_self_add.trans_lt hd
  refine mean_idle_of_lt (c := c) (d := d) (t := c) ?_ le_rfl hc
  by_contra h1; rw [not_lt] at h1
  rw [← Finset.add_sum_erase _ _ hx, ← Finset.add_sum_erase _ _ hx] at h
  have h2 : ∑ _x ∈ F.erase x, d ≠ ∞ := ENNReal.sum_ne_top.2 fun _ _ => (hdc.trans_le le_top).ne
  have h3 : c + ∑ _x ∈ F.erase x, d ≤ d + δ + ∑ _x ∈ F.erase x, d := by
    calc _ ≤ mean e c d (a x) + ∑ y ∈ F.erase x, mean e c d (a y) := add_le_add h1 (Finset.sum_le_sum fun y _ => le_mean hdc.le (hdc.le.trans hc) _)
      _ ≤ _ := h.trans (le_of_eq (by ring))
  exact absurd ((ENNReal.add_le_add_iff_right h2).1 h3) (not_le.2 hd)

lemma meas_digs (σ : Fin (m + 1) → M → S → A) : Measurable (dg σ) := measurable_of_countable _

lemma mcostS (hc : c ≤ 1) (hd : d ≤ 1) (hε : ε ≠ ∞) (hν : ∀ b, ν {θ | bit θ = b} = 2⁻¹) (σ : Fin (m + 1) → M → S → A) :
    ∫⁻ θ, (𝔾).cost σ θ ∂ν = (∑ x, mean e c d (ac σ x)) * iS + ε * ∫⁻ θ, dg σ θ ∂ν := by
  simp only [costS hc hd hε]
  rw [lintegral_add_left (measurable_of_countable _), lintegral_mul_const _ (measurable_of_countable _), lintegral_const_mul _ (meas_digs σ),
    lintegral_finsetSum _ fun _ _ => measurable_of_countable _]
  congr 3
  exact funext fun x => toll_mean (sec := bit) (fun _ => (Set.to_countable _).measurableSet) hν _

/-- Without entries no share is reached. -/
lemma dig_zero {σ : Fin (m + 1) → M → S → A} (h : ∀ x, ac σ x ≠ e.go) (i : Fin m) {x : S} (hx : x ≠ default) (θ) : (𝔾).reach σ (dig e i x) θ = 0 := by
  have h1 := reachS_later (e := e) (c := c) (d := d) (ε := ε) (upd := upd) (m0 := m0) i σ θ hx e.go
  have h2 : ent e (ac σ) = 0 := by rw [ent, Finset.filter_eq_empty_iff.2 fun x _ => h x]; simp
  rwa [h2, zero_mul, nonpos_iff_eq_zero] at h1

lemma reach_le_digs (σ : Fin (m + 1) → M → S → A) (i : Fin m) (x : S) (θ) : (𝔾).reach σ (dig e i x) θ ≤ dg σ θ := by
  have h := Finset.single_le_sum (s := Finset.univ) (f := fun p : Fin m × S => (𝔾).reach σ (dig e p.1 p.2) θ) (fun _ _ => zero_le) (Finset.mem_univ (i, x))
  rw [digs]; exact h

/-- What a best plan for a target can teach: only what the target teaches. -/
def Focus (e : Acts A) (c d ε : ℝ≥0∞) (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M) (ν : Measure (Table S m)) (σ : Fin (m + 1) → M → S → A) (j : Tgt m S A) : Prop :=
  ∫⁻ θ, price (GS e c d ε upd m0) σ j θ ∂ν ≠ ∞ ∧
  (∀ (i : Fin m) (x : S), x ≠ default → dig e i x ≠ j → ∀ᵐ θ ∂ν, (GS e c d ε upd m0).reach σ (dig e i x) θ = 0) ∧
  (∀ x b, bet e x b ≠ j → act m0 (none, 0) σ x ≠ e.bt b) ∧
  (∀ (i : Fin m) (x : S), x ≠ default → j = dig e i x → c ≤ ∫⁻ θ, (GS e c d ε upd m0).cost σ θ ∂ν) ∧
  ∀ x b, j = bet e x b → 2⁻¹ * (Fintype.card S : ℝ≥0∞)⁻¹ ≤ ∫⁻ θ, (GS e c d ε upd m0).cost σ θ ∂ν

lemma pickS (hc : c ≤ 2⁻¹) (hd : d + Fintype.card S * ε < c) (hεd : ε < d) (hε : ε ≠ 0) (hν : ∀ b, ν {θ | bit θ = b} = 2⁻¹) (j : Tgt m S A) (σ : Fin (m + 1) → M → S → A)
    (hb : ∀ σ', ∫⁻ θ, price 𝔾 σ j θ ∂ν ≤ ∫⁻ θ, price 𝔾 σ' j θ ∂ν) : Focus e c d ε upd m0 ν σ j := by
  unfold Focus
  have hdc : d < c := le_self_add.trans_lt hd
  have hc1 : c ≤ 1 := hc.trans (by simp)
  have hd1 : d ≤ 1 := hdc.le.trans hc1
  have hdt : d ≠ ∞ := (hd1.trans_lt ENNReal.one_lt_top).ne
  have hct : c ≠ ∞ := (hc1.trans_lt ENNReal.one_lt_top).ne
  have hεt : ε ≠ ∞ := (hεd.trans_le le_top).ne
  have hd0 : d ≠ 0 := (zero_le.trans_lt hεd).ne'
  have hSt : (Fintype.card S : ℝ≥0∞) ≠ ∞ := ENNReal.natCast_ne_top _
  have mc := fun σ : Fin (m + 1) → M → S → A => mcostS (e := e) (upd := upd) (m0 := m0) hc1 hd1 hεt hν σ
  have lm : ∀ a, d ≤ mean e c d a := le_mean hdc.le (hdc.le.trans hc)
  have hdiv : ∀ (σ' : Fin (m + 1) → M → S → A) (r : ℝ≥0∞), ∫⁻ θ, (𝔾).cost σ' θ / r ∂ν = (∫⁻ θ, (𝔾).cost σ' θ ∂ν) / r := fun σ' r => by
    simp only [div_eq_mul_inv]; exact lintegral_mul_const _ ((𝔾).cost_meas σ')
  have sumd : ∑ _x : S, d = Fintype.card S * d := by simp
  have hc0 : ∀ σ' : Fin (m + 1) → M → S → A, ∫⁻ θ, (𝔾).cost σ' θ ∂ν ≠ 0 := fun σ' h => by
    rw [mc] at h
    have h1 := (mul_eq_zero.1 (add_eq_zero.1 h).1).resolve_right iS_ne_zero
    exact hd0 (nonpos_iff_eq_zero.1 ((lm _).trans (le_of_eq (Finset.sum_eq_zero_iff.1 h1 default (Finset.mem_univ _)))))
  -- a plan close to doing nothing
  have quiet : ∫⁻ θ, (𝔾).cost σ θ ∂ν ≤ d + ε → ∀ x, ac σ x ≠ e.go ∧ ∀ b, ac σ x ≠ e.bt b := fun h x => by
    refine idle_of_sum (δ := Fintype.card S * ε) hc hd Finset.univ (ac σ) ?_ (Finset.mem_univ x)
    rw [sumd, ← mul_add]
    calc ∑ x, mean e c d (ac σ x) = Fintype.card S * ((∑ x, mean e c d (ac σ x)) * iS) := by
          rw [mul_left_comm, ENNReal.mul_inv_cancel (card_ne S) hSt, mul_one]
      _ ≤ _ := by gcongr; rw [mc] at h; exact le_self_add.trans h
  have still : ∀ b : Fin m → S → A, (∀ i x, b i x ≠ e.go) → ∀ a : S → A, ∫⁻ θ, (𝔾).cost (planG a b) θ ∂ν = (∑ x, mean e c d (a x)) * iS := fun b hb a => by
    rw [mc, act_planG]; simp only [digs_planG, hb, if_false, Finset.sum_const_zero, lintegral_zero, mul_zero, add_zero]
  have hig := e.idle_go
  have hSd : Fintype.card S * d * iS = d := by rw [mul_right_comm, ENNReal.mul_inv_cancel (card_ne S) hSt, one_mul]
  rcases j with _ | ⟨t, x0, a⟩
  · have h1 : ∀ σ', ∫⁻ θ, price 𝔾 σ' none θ ∂ν = ∫⁻ θ, (𝔾).cost σ' θ ∂ν := fun σ' => by
      refine lintegral_congr fun θ => ?_
      rw [price, reach_none (r0 := (none, 0)) (fun _ => rfl) (fun _ => rfl), div_one]
    have h2 := hb (planG (fun _ => e.idle) fun _ _ => e.idle)
    rw [h1, h1, still _ (fun _ _ => hig)] at h2
    simp only [mean_idle, sumd, hSd] at h2
    have h3 := quiet (h2.trans le_self_add)
    refine ⟨?_, fun i x hx _ => ae_of_all _ fun θ => dig_zero (fun x => (h3 x).1) i hx θ, fun x b _ => (h3 x).2 b, by simp, by simp⟩
    rw [h1]; exact ne_top_of_le_ne_top hdt h2
  revert hb; refine Fin.cases ?_ (fun i => ?_) t <;> intro hb
  · have h1 : ∀ σ', ∫⁻ θ, price 𝔾 σ' (some (0, x0, a)) θ ∂ν = if ac σ' x0 = a then (∫⁻ θ, (𝔾).cost σ' θ ∂ν) / iS else ∞ := fun σ' => by
      have : ∀ θ, price 𝔾 σ' (some (0, x0, a)) θ = (𝔾).cost σ' θ / (if ac σ' x0 = a then iS else 0) := fun θ => by rw [price, reachS (m := m)]
      rw [lintegral_congr this, hdiv]
      split_ifs with h
      · rfl
      · exact ENNReal.div_zero (hc0 _)
    have h2 := hb (planG (fun y => if y = x0 then a else e.idle) fun _ _ => e.idle)
    have h4 : ∑ x, mean e c d (if x = x0 then a else e.idle) = mean e c d a + ∑ _x ∈ Finset.univ.erase x0, d := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x0), if_pos rfl]
      congr 1; exact Finset.sum_congr rfl fun x hx => by rw [if_neg (Finset.ne_of_mem_erase hx), mean_idle]
    have h4t : mean e c d a + ∑ _x ∈ Finset.univ.erase x0, d ≠ ∞ := ENNReal.add_ne_top.2 ⟨mean_ne_top hct hdt _, ENNReal.sum_ne_top.2 fun _ _ => hdt⟩
    rw [h1 (planG _ _), if_pos (by rw [act_planG, if_pos rfl]), still _ (fun _ _ => hig), h4, ENNReal.mul_div_cancel_right iS_ne_zero iS_ne_top, h1 σ] at h2
    have h3 : ac σ x0 = a := by by_contra h; rw [if_neg h] at h2; exact h4t (top_unique h2)
    rw [if_pos h3, ENNReal.div_le_iff iS_ne_zero iS_ne_top, mc, ← Finset.add_sum_erase _ _ (Finset.mem_univ x0), h3] at h2
    have h5 : ∑ x ∈ Finset.univ.erase x0, mean e c d (ac σ x) ≤ ∑ _x ∈ Finset.univ.erase x0, d + 0 := by
      rw [add_zero]
      exact (ENNReal.add_le_add_iff_left (mean_ne_top hct hdt a)).1 ((ENNReal.mul_le_mul_iff_left iS_ne_zero iS_ne_top).1 (le_self_add.trans h2))
    have h6 : ∀ x, x ≠ x0 → ac σ x ≠ e.go ∧ ∀ b, ac σ x ≠ e.bt b := fun x hx =>
      idle_of_sum hc (by rwa [add_zero]) _ _ h5 (Finset.mem_erase.2 ⟨hx, Finset.mem_univ x⟩)
    have h7 : ∫⁻ θ, dg σ θ ∂ν = 0 := by
      have h8 : (mean e c d a + ∑ _x ∈ Finset.univ.erase x0, d) * iS + ε * ∫⁻ θ, dg σ θ ∂ν ≤ (mean e c d a + ∑ _x ∈ Finset.univ.erase x0, d) * iS + 0 := by
        rw [add_zero]; refine le_trans ?_ h2; gcongr; exact lm _
      exact (mul_eq_zero.1 (nonpos_iff_eq_zero.1 ((ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top h4t iS_ne_top)).1 h8))).resolve_left hε
    refine ⟨?_, fun i x _ _ => ?_, fun x b hx => ?_, fun i x _ h => ?_, fun x b h => ?_⟩
    · rw [h1, if_pos h3, mc, ← Finset.add_sum_erase _ _ (Finset.mem_univ x0), h3]
      exact ENNReal.div_ne_top (ne_top_of_le_ne_top (ENNReal.mul_ne_top h4t iS_ne_top) h2) iS_ne_zero
    · filter_upwards [(lintegral_eq_zero_iff (meas_digs σ)).1 h7] with θ hθ
      exact nonpos_iff_eq_zero.1 ((reach_le_digs σ i x θ).trans hθ.le)
    · by_cases h : x = x0
      · subst h; rw [h3]; rintro rfl; exact hx rfl
      · exact (h6 x h).2 b
    · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.1.symm (Fin.succ_ne_zero i)
    · simp only [Option.some.injEq, Prod.mk.injEq, true_and] at h
      rw [mc]; refine le_add_right ?_
      gcongr
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x0), h3, h.2, mean_bt]; exact le_self_add
  · by_cases hx0 : x0 = default
    · -- a target in the state without shares
      subst hx0
      have h1 : ∀ σ' : Fin (m + 1) → M → S → A, ∫⁻ θ, (𝔾).cost σ' θ ∂ν ≤ ∫⁻ θ, price 𝔾 σ' (some (i.succ, default, a)) θ ∂ν := fun σ' =>
        lintegral_mono fun θ => by
          rw [price]
          calc (𝔾).cost σ' θ = (𝔾).cost σ' θ / 1 := (div_one _).symm
            _ ≤ _ := ENNReal.div_le_div_left prob_le_one _
      have hl : ∀ x, (Measure.pi fun _ : Tgt m S A => unif S) {v | land e (fun _ => e.idle) v = x} = if x = default then 1 else 0 := fun x => by
        have : ∀ v : Tgt m S A → S, land e (fun _ => e.idle) v = default := fun v => by simp [land, nxS, hig]
        simp only [this]; split_ifs with h
        · simp [h]
        · simp [Ne.symm h]
      have h2 := hb (planG (fun _ => e.idle) fun i' _ => if i' = i then a else e.idle)
      have h3 : ∫⁻ θ, price 𝔾 (planG (fun _ => e.idle) fun i' _ => if i' = i then a else e.idle) (some (i.succ, default, a)) θ ∂ν ≤ d + ε := by
        have h4 : ∀ θ, (𝔾).reach (planG (fun _ => e.idle) fun i' _ => if i' = i then a else e.idle) (some (i.succ, default, a)) θ = 1 := fun θ => by
          rw [reachS_plain i (b := fun i' _ => if i' = i then a else e.idle) (fun _ _ _ => rfl), if_pos (if_pos rfl), act_planG, hl, if_pos rfl]
        have h5 : ∀ θ, dg (planG (fun _ => e.idle) fun i' _ => if i' = i then a else e.idle) θ ≤ 1 := fun θ => by
          rw [digs_planG, Finset.sum_eq_single (i, default)]
          · split_ifs <;> simp [hl]
          · rintro ⟨i', x⟩ - h
            by_cases hi : i' = i
            · have : x ≠ default := fun hx => h (by rw [hi, hx])
              simp [hl, this]
            · simp [hi, hig]
          · simp
        simp only [price, h4, div_one]
        rw [mc, act_planG]; simp only [mean_idle, sumd, hSd]
        gcongr
        calc _ ≤ ε * ∫⁻ _θ, 1 ∂ν := by gcongr with θ; exact h5 θ
          _ = ε := by simp
      have h4 := quiet ((h1 σ).trans (h2.trans h3))
      refine ⟨ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨hdt, hεt⟩) (h2.trans h3), fun i x hx _ => ae_of_all _ fun θ => dig_zero (fun x => (h4 x).1) i hx θ, fun x b _ => (h4 x).2 b, fun i' x hx h => ?_, fun x b h => ?_⟩
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.2.1.symm hx
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.1 (Fin.succ_ne_zero i)
    · -- a target in a state with shares
      set j : Tgt m S A := some (i.succ, x0, a) with hj
      set g : ℝ≥0∞ := if a = e.go then 1 else 0 with hg
      have hg1 : g ≤ 1 := by rw [hg]; split_ifs <;> simp
      have hl : ∀ x, x ≠ default → (Measure.pi fun _ : Tgt m S A => unif S) {v | land e (fun _ => e.go) v = x} = iS := fun x _ => land_go x
      have hSc : Fintype.card S * c * iS = c := by rw [mul_right_comm, ENNReal.mul_inv_cancel (card_ne S) hSt, one_mul]
      have hPt : Fintype.card S * c + ε * g ≠ ∞ := ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top hSt hct, ENNReal.mul_ne_top hεt (hg1.trans_lt ENNReal.one_lt_top).ne⟩
      have h2 := hb (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle)
      have h3 : ∫⁻ θ, price 𝔾 (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle) j θ ∂ν = Fintype.card S * c + ε * g := by
        have h4 : ∀ θ, (𝔾).reach (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle) j θ = iS := fun θ => by
          rw [reachS_plain i (b := fun i' y => if i' = i ∧ y = x0 then a else e.idle) (fun _ _ _ => rfl), if_pos (if_pos ⟨rfl, rfl⟩), act_planG, hl _ hx0]
        have h5 : ∀ θ, dg (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle) θ = g * iS := fun θ => by
          rw [digs_planG, Finset.sum_eq_single (i, x0)]
          · simp [hl _ hx0, hg]
          · rintro ⟨i', x⟩ - h
            have : ¬ (i' = i ∧ x = x0) := fun ⟨h1, h2⟩ => h (by rw [h1, h2])
            simp [this, hig]
          · simp
        have h6 : ∀ θ, price 𝔾 (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle) j θ =
            (𝔾).cost (planG (fun _ => e.go) fun i' y => if i' = i ∧ y = x0 then a else e.idle) θ / iS := fun θ => by rw [price, h4]
        rw [lintegral_congr h6, hdiv, mc, act_planG]
        simp only [h5, mean_go, lintegral_const, measure_univ, mul_one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        rw [← mul_assoc, ← add_mul, ENNReal.mul_div_cancel_right iS_ne_zero iS_ne_top]
      rw [h3] at h2
      -- every first state must enter
      have h4 : ∀ x, ac σ x = e.go := by
        have h5 : (∫⁻ θ, (𝔾).cost σ θ ∂ν) / (ent e (ac σ) * iS) ≤ Fintype.card S * c + ε * g := by
          rw [← hdiv]
          exact (lintegral_mono fun θ => ENNReal.div_le_div_left (reachS_later i σ θ hx0 a) _).trans h2
        rw [ENNReal.div_le_iff_le_mul (Or.inr hPt) (Or.inl (ENNReal.mul_ne_top ((ent_le _).trans_lt ENNReal.one_lt_top).ne iS_ne_top)), mc] at h5
        set F := Finset.univ.filter fun x => ac σ x = e.go with hF
        have h6 : ∑ x, mean e c d (ac σ x) ≤ F.card * c + ε := by
          have h7 := le_self_add.trans h5
          rw [← mul_assoc] at h7
          refine ((ENNReal.mul_le_mul_iff_left iS_ne_zero iS_ne_top).1 h7).trans ?_
          rw [add_mul]
          refine add_le_add (le_of_eq ?_) ?_
          · rw [ent]
            calc _ = F.card * (Fintype.card S * c * iS) := by ring
              _ = _ := by rw [hSc]
          · calc ε * g * ent e (ac σ) ≤ ε * 1 * 1 := by gcongr; exact ent_le _
              _ = ε := by ring
        rw [← Finset.sum_filter_add_sum_filter_not Finset.univ fun x => ac σ x = e.go] at h6
        rw [Finset.sum_congr rfl fun x hx => by rw [(Finset.mem_filter.1 hx).2, mean_go], Finset.sum_const, nsmul_eq_mul] at h6
        have h7 := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hct)).1 h6
        intro x
        by_contra hx
        exact absurd (((lm _).trans (Finset.single_le_sum (f := fun x => mean e c d (ac σ x)) (fun _ _ => zero_le) (Finset.mem_filter.2 ⟨Finset.mem_univ x, hx⟩))).trans h7) (not_le.2 hεd)
      have h5 : ∀ θ, (𝔾).cost σ θ = c + ε * dg σ θ := fun θ => by
        rw [costS hc1 hd1 hεt]; congr 1
        simp only [h4, toll, if_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; exact hSc
      set R : Table S m → ℝ≥0∞ := fun θ => ∑ p ∈ Finset.univ.filter fun p : Fin m × S => dig e p.1 p.2 ≠ j, (𝔾).reach σ (dig e p.1 p.2) θ with hR
      have h6 : ∀ θ, dg σ θ = g * (𝔾).reach σ j θ + R θ := fun θ => by
        rw [digs, ← Finset.sum_filter_add_sum_filter_not Finset.univ (fun p : Fin m × S => dig e p.1 p.2 = j)]
        congr 1
        by_cases ha : a = e.go
        · have : (Finset.univ.filter fun p : Fin m × S => dig e p.1 p.2 = j) = {(i, x0)} := by
            ext ⟨i', x⟩; simp [hj, ha]
          rw [this, Finset.sum_singleton, hg, if_pos ha, one_mul, hj, ha]
        · have : (Finset.univ.filter fun p : Fin m × S => dig e p.1 p.2 = j) = ∅ := by
            ext ⟨i', x⟩; simp [hj, Ne.symm ha]
          rw [this, Finset.sum_empty, hg, if_neg ha, zero_mul]
      have h7 : ∀ θ, Fintype.card S * c + ε * g + ε * R θ ≤ price 𝔾 σ j θ := fun θ => by
        have hr : (𝔾).reach σ j θ ≤ iS := (reachS_later i σ θ hx0 a).trans (by rw [ent_all h4, one_mul])
        rw [price, h5, h6]
        by_cases h0 : (𝔾).reach σ j θ = 0
        · rw [h0, ENNReal.div_zero (by simp [(zero_le.trans_lt hdc).ne'])]; exact le_top
        · have hrt : (𝔾).reach σ j θ ≠ ∞ := ne_top_of_le_ne_top iS_ne_top hr
          rw [ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl hrt), add_mul, add_mul, mul_add, ← add_assoc]
          refine add_le_add (add_le_add ?_ (le_of_eq (mul_assoc _ _ _))) (mul_le_of_le_one_right zero_le prob_le_one)
          calc _ ≤ Fintype.card S * c * iS := by gcongr
            _ = c := hSc
      have h8 : ∫⁻ θ, R θ ∂ν = 0 := by
        have h9 : Fintype.card S * c + ε * g + ε * ∫⁻ θ, R θ ∂ν ≤ Fintype.card S * c + ε * g + 0 := by
          rw [add_zero]; refine le_trans (le_of_eq ?_) ((lintegral_mono h7).trans h2)
          rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, lintegral_const_mul _ (measurable_of_countable _)]
        exact (mul_eq_zero.1 (nonpos_iff_eq_zero.1 ((ENNReal.add_le_add_iff_left hPt).1 h9))).resolve_left hε
      refine ⟨ne_top_of_le_ne_top hPt h2, fun i' x _ h => ?_, fun x b _ => by rw [h4]; exact (e.bt_go b).symm, fun i' x hx h => ?_, fun x b h => ?_⟩
      · filter_upwards [(lintegral_eq_zero_iff (measurable_of_countable R)).1 h8] with θ hθ
        exact Finset.sum_eq_zero_iff.1 hθ (i', x) (Finset.mem_filter.2 ⟨Finset.mem_univ _, h⟩)
      · calc c = ∫⁻ _θ, c ∂ν := by simp
          _ ≤ _ := lintegral_mono fun θ => by rw [h5]; exact le_self_add
      · simp only [hj, Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.1 (Fin.succ_ne_zero i)

end Pick

/-- Nothing in the history tells the hidden bit: no bet was seen, and in each row the bit `g x` is missing. -/
def Shut (e : Acts A) (g : S → Fin m) (H : Hist (Tgt m S A) (S × Lab)) : Prop :=
  ∀ o ∈ H, (∀ x b, o (bet e x b) = none) ∧ ∀ x, x ≠ default → o (dig e (g x) x) = none

lemma like_turn {g : S → Fin m} {H : Hist (Tgt m S A) (S × Lab)} (hH : Shut e g H) (θ : Table S m) : (𝔾).like H (turn g θ) = (𝔾).like H θ := by
  refine like_congr fun o ho j hj => ?_
  rcases j with _ | ⟨t, x, a⟩
  · rfl
  · revert hj; refine Fin.cases ?_ (fun i => ?_) t <;> intro hj
    · have h1 : ∀ b, a ≠ e.bt b := by rintro b rfl; exact hj ((hH o ho).1 x b)
      simp [lbS, tag, h1]
    · by_cases ha : a = e.go
      · by_cases hx : x = default
        · simp [lbS, ha, hx]
        · have h1 : i ≠ g x := by rintro rfl; rw [ha] at hj; exact hj ((hH o ho).2 x hx)
          simp [lbS, ha, hx, turn, h1]
      · simp [lbS, ha]

lemma shut_half {g : S → Fin m} {H : Hist (Tgt m S A) (S × Lab)} (hH : Shut e g H) (h0 : mass 𝔾 (unif (Table S m)) H ≠ 0) (b : ZMod 2) :
    (𝔾).belief (unif (Table S m)) H {θ | bit θ = b} = 2⁻¹ := by
  have hP := belief_prob h0
  set ν := (𝔾).belief (unif (Table S m)) H with hν
  have h3 : ∀ b, ν {θ | bit θ = b} = (mass 𝔾 (unif (Table S m)) H)⁻¹ * ((Fintype.card (Table S m) : ℝ≥0∞)⁻¹ * ∑ θ, if bit θ = b then (𝔾).like H θ else 0) := fun b => by
    have h2 := belief_lintegral (G := 𝔾) (μ := unif (Table S m)) H (f := {θ | bit θ = b}.indicator 1) (measurable_one.indicator (Set.to_countable _).measurableSet)
    rw [lintegral_indicator_one (Set.to_countable _).measurableSet, ← hν] at h2
    rw [h2, ← mass, lintegral_unif (Table S m) (fun θ => (𝔾).like H θ * {θ : Table S m | bit θ = b}.indicator 1 θ)]
    congr 2; exact Finset.sum_congr rfl fun θ _ => by simp [Set.indicator]
  have h1 : ∀ b, ν {θ | bit θ = b + 1} = ν {θ | bit θ = b} := fun b => by
    rw [h3, h3]; congr 2
    rw [← Equiv.sum_comp ((turn_turn g).toPerm)]
    refine Finset.sum_congr rfl fun θ _ => ?_
    simp only [Function.Involutive.coe_toPerm, bit_turn, like_turn hH, add_left_inj]
  have h2 : ν {θ | bit θ = b} + ν {θ | bit θ = b + 1} = 1 := by
    rw [← measure_union (by
      rw [Set.disjoint_left]; intro θ (hx : bit θ = b) (hx' : bit θ = b + 1); rw [hx] at hx'; revert hx'; clear * -; revert b; decide) (Set.to_countable _).measurableSet, ← hP.measure_univ]
    congr 1; ext θ; simp only [Set.mem_union, Set.mem_ofPred_eq, Set.mem_univ, iff_true]; exact two_cases b (bit θ)
  rw [h1 b, ← two_mul] at h2
  exact ENNReal.eq_inv_of_mul_eq_one_left (by rw [mul_comm]; exact h2)

/-- Bits of row `x` not seen yet. -/
noncomputable def gaps (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) (x : S) : Finset (Fin m) := Finset.univ.filter fun i => ∀ o ∈ H, o (dig e i x) = none

/-- Bound on the chance that the hidden bit is known by the time `B` more is spent: a bet was seen, or a row is complete, or a bet is seen by then. -/
noncomputable def known (e : Acts A) (α β B : ℝ≥0∞) (H : Hist (Tgt m S A) (S × Lab)) : ℝ≥0∞ :=
  (if ∃ o ∈ H, ∃ x b, o (bet e x b) ≠ none then 1 else 0) + ∑ x ∈ Finset.univ.erase default, (B * α) ^ (gaps e H x).card + B * β

/-- What a visit to `j` adds to `known`. -/
noncomputable def gain (e : Acts A) (α B : ℝ≥0∞) (H : Hist (Tgt m S A) (S × Lab)) (j : Tgt m S A) : ℝ≥0∞ :=
  ∑ x, ∑ b, (if j = bet e x b then 1 else 0) + ∑ x ∈ Finset.univ.erase default, ∑ i ∈ gaps e H x, if j = dig e i x then (B * α) ^ ((gaps e H x).card - 1) else 0

/-- The targets that teach something. -/
noncomputable def keys (e : Acts A) : Finset (Tgt m S A) := Finset.univ.filter fun k => (∃ i x, x ≠ default ∧ k = dig e i x) ∨ ∃ x b, k = bet e x b

lemma known_step {α β B : ℝ≥0∞} {H : Hist (Tgt m S A) (S × Lab)} (hH : ¬ ∃ o ∈ H, ∃ x b, o (bet e x b) ≠ none) (t : Tree (Tgt m S A) (S × Lab)) (u) (j : Tgt m S A) :
    known e α β B (H ++ [t.seen u]) ≤ ∑ x ∈ Finset.univ.erase default, (B * α) ^ (gaps e H x).card + B * β + gain e α B H j * (if j ∈ t.visit u then 1 else 0) +
      ∞ * ∑ k ∈ (keys e).erase j, if k ∈ t.visit u then 1 else 0 := by
  by_cases hbad : ∃ k ∈ (keys e).erase j, k ∈ t.visit u
  · obtain ⟨k, hk, hk'⟩ := hbad
    have h1 : (∑ k ∈ (keys e).erase j, if k ∈ t.visit u then (1 : ℝ≥0∞) else 0) ≠ 0 := fun h => by
      have := Finset.sum_eq_zero_iff.1 h k hk; rw [if_pos hk'] at this; exact one_ne_zero this
    rw [ENNReal.top_mul h1, add_top]; exact le_top
  push Not at hbad
  have good : ∀ k ∈ keys e, k ∈ t.visit u → k = j := fun k hk h => by_contra fun hkj => hbad k (Finset.mem_erase.2 ⟨hkj, hk⟩) h
  refine le_add_right ?_
  have h1 : (if ∃ o ∈ H ++ [t.seen u], ∃ x b, o (bet e x b) ≠ none then (1 : ℝ≥0∞) else 0) ≤ (∑ x, ∑ b, (if j = bet e x b then 1 else 0)) * (if j ∈ t.visit u then 1 else 0) := by
    split_ifs with h h' h'
    · obtain ⟨o, ho, x, b, hb⟩ := h
      rcases List.mem_append.1 ho with ho | ho
      · exact absurd ⟨o, ho, x, b, hb⟩ hH
      rw [List.mem_singleton.1 ho] at hb
      have h3 : bet e x b ∈ t.visit u := by by_contra h3; exact hb (Tree.seen_not h3)
      have h4 := good _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, Or.inr ⟨x, b, rfl⟩⟩) h3
      rw [mul_one]
      refine le_trans ?_ (Finset.single_le_sum (f := fun x => ∑ b, if j = bet e x b then (1 : ℝ≥0∞) else 0) (fun _ _ => zero_le) (Finset.mem_univ x))
      refine le_trans ?_ (Finset.single_le_sum (f := fun b => if j = bet e x b then (1 : ℝ≥0∞) else 0) (fun _ _ => zero_le) (Finset.mem_univ b))
      rw [if_pos h4.symm]
    · obtain ⟨o, ho, x, b, hb⟩ := h
      rcases List.mem_append.1 ho with ho | ho
      · exact absurd ⟨o, ho, x, b, hb⟩ hH
      rw [List.mem_singleton.1 ho] at hb
      have h3 : bet e x b ∈ t.visit u := by by_contra h3; exact hb (Tree.seen_not h3)
      have h4 := good _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, Or.inr ⟨x, b, rfl⟩⟩) h3
      exact absurd (h4 ▸ h3) h'
    · exact zero_le
    · exact zero_le
  have h2 : ∀ x ∈ Finset.univ.erase (default : S), (B * α) ^ (gaps e (H ++ [t.seen u]) x).card ≤ (B * α) ^ (gaps e H x).card +
      (∑ i ∈ gaps e H x, if j = dig e i x then (B * α) ^ ((gaps e H x).card - 1) else 0) * (if j ∈ t.visit u then 1 else 0) := fun x hx => by
    have hx := Finset.ne_of_mem_erase hx
    have hsub : gaps e (H ++ [t.seen u]) x = (gaps e H x).filter fun i => dig e i x ∉ t.visit u := by
      ext i; simp only [gaps, Finset.mem_filter, Finset.mem_univ, true_and, List.mem_append, List.mem_singleton]
      constructor
      · refine fun h => ⟨fun o ho => h o (Or.inl ho), fun h3 => ?_⟩
        have := h _ (Or.inr rfl); rw [Tree.seen_mem h3] at this; exact absurd this (by simp)
      · rintro ⟨h, h3⟩ o (ho | rfl)
        · exact h o ho
        · exact Tree.seen_not h3
    by_cases h : ∃ i ∈ gaps e H x, dig e i x ∈ t.visit u
    · obtain ⟨i, hi, h3⟩ := h
      have h4 := good _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, Or.inl ⟨i, x, hx, rfl⟩⟩) h3
      have h5 : gaps e (H ++ [t.seen u]) x = (gaps e H x).erase i := by
        rw [hsub]; ext i'; simp only [Finset.mem_filter, Finset.mem_erase]
        constructor
        · rintro ⟨h5, h6⟩; exact ⟨fun h7 => h6 (h7 ▸ h3), h5⟩
        · rintro ⟨h5, h6⟩
          refine ⟨h6, fun h7 => h5 ?_⟩
          have h8 := (good _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, Or.inl ⟨i', x, hx, rfl⟩⟩) h7).trans h4.symm
          simp only [Option.some.injEq, Prod.mk.injEq, and_true] at h8; exact Fin.succ_injective _ h8
      rw [h5, Finset.card_erase_of_mem hi]
      refine le_add_left ?_
      rw [if_pos (h4 ▸ h3), mul_one]
      refine le_trans ?_ (Finset.single_le_sum (f := fun i => if j = dig e i x then (B * α) ^ ((gaps e H x).card - 1) else 0) (fun _ _ => zero_le) hi)
      rw [if_pos h4.symm]
    · push Not at h
      rw [hsub, Finset.filter_true_of_mem h]; exact le_self_add
  calc known e α β B (H ++ [t.seen u]) ≤ (∑ x, ∑ b, (if j = bet e x b then 1 else 0)) * (if j ∈ t.visit u then 1 else 0) +
        ∑ x ∈ Finset.univ.erase default, ((B * α) ^ (gaps e H x).card + (∑ i ∈ gaps e H x, if j = dig e i x then (B * α) ^ ((gaps e H x).card - 1) else 0) * (if j ∈ t.visit u then 1 else 0)) + B * β :=
        add_le_add (add_le_add h1 (Finset.sum_le_sum h2)) le_rfl
    _ = _ := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, gain]; ring

lemma pow_step (a t : ℝ≥0∞) : ∀ k : ℕ, a ^ k + k * (t * a ^ (k - 1)) ≤ (a + t) ^ k
  | 0 => by simp
  | 1 => by simp
  | k + 2 => by
    have h := pow_step a t (k + 1)
    simp only [Nat.add_sub_cancel] at h
    rw [pow_succ (a + t), show k + 2 - 1 = k + 1 by omega]
    refine le_trans ?_ (mul_le_mul_left h _)
    push_cast
    calc a ^ (k + 2) + (k + 2) * (t * a ^ (k + 1)) ≤ a ^ (k + 2) + (k + 2) * (t * a ^ (k + 1)) + (k + 1) * (t * a ^ k) * t := le_self_add
      _ = _ := by ring

lemma reach_lintegral {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] (G : World Θ J Y Pl)
    (σ : Pl) (j : J) (θ : Θ) : ∫⁻ u, (if j ∈ (G.tree σ).visit u then 1 else 0) ∂G.draw θ = G.reach σ j θ := by
  rw [World.reach, ← lintegral_indicator_one (Set.to_countable _).measurableSet]; exact lintegral_congr fun u => by simp [Set.indicator]

lemma gain_zero {α B : ℝ≥0∞} {H : Hist (Tgt m S A) (S × Lab)} {j : Tgt m S A} (hj : j ∉ keys e) : gain e α B H j = 0 := by
  simp only [keys, Finset.mem_filter, Finset.mem_univ, true_and, not_or, not_exists, not_and] at hj
  rw [gain, Finset.sum_eq_zero fun x _ => Finset.sum_eq_zero fun b _ => if_neg (hj.2 x b), zero_add]
  exact Finset.sum_eq_zero fun x hx => Finset.sum_eq_zero fun i _ => if_neg (hj.1 i x (Finset.ne_of_mem_erase hx))

lemma reach_key {σ : Fin (m + 1) → M → S → A} {j : Tgt m S A} (hj : j ∈ keys e) (θ) : (𝔾).reach σ j θ ≤ iS := by
  rcases (Finset.mem_filter.1 hj).2 with ⟨i, x, hx, rfl⟩ | ⟨x, b, rfl⟩
  · exact (reachS_later i σ θ hx _).trans (mul_le_of_le_one_left zero_le (ent_le _))
  · rw [reachS]; split_ifs <;> simp

/-- What one more episode of a best plan for `j` adds to `known`. -/
lemma known_avg {α β B : ℝ≥0∞} {H : Hist (Tgt m S A) (S × Lab)} (hH : ¬ ∃ o ∈ H, ∃ x b, o (bet e x b) ≠ none) {ν : Measure (Table S m)} [IsProbabilityMeasure ν]
    {σ : Fin (m + 1) → M → S → A} {j : Tgt m S A} (hσ : Focus e c d ε upd m0 ν σ j) :
    ∫⁻ θ, ∫⁻ u, known e α β B (H ++ [((𝔾).tree σ).seen u]) ∂(𝔾).draw θ ∂ν ≤ ∑ x ∈ Finset.univ.erase default, (B * α) ^ (gaps e H x).card + B * β + gain e α B H j * iS := by
  obtain ⟨-, h1, h2, -⟩ := hσ
  have h3 : ∀ᵐ θ ∂ν, ∀ k ∈ (keys e).erase j, (𝔾).reach σ k θ = 0 := by
    refine (Filter.eventually_all_finset _).2 fun k hk => ?_
    obtain ⟨hkj, hk⟩ := Finset.mem_erase.1 hk
    rcases (Finset.mem_filter.1 hk).2 with ⟨i, x, hx, rfl⟩ | ⟨x, b, rfl⟩
    · exact h1 i x hx hkj
    · exact ae_of_all _ fun θ => by rw [reachS, if_neg (h2 x b hkj)]
  set C := ∑ x ∈ Finset.univ.erase default, (B * α) ^ (gaps e H x).card + B * β with hC
  calc _ ≤ ∫⁻ _θ, (C + gain e α B H j * iS) ∂ν := lintegral_mono_ae ?_
    _ = _ := by simp
  filter_upwards [h3] with θ hθ
  calc _ ≤ ∫⁻ u, (C + gain e α B H j * (if j ∈ ((𝔾).tree σ).visit u then 1 else 0) + ∞ * ∑ k ∈ (keys e).erase j, if k ∈ ((𝔾).tree σ).visit u then 1 else 0) ∂(𝔾).draw θ :=
        lintegral_mono fun u => known_step hH _ u j
    _ = C + gain e α B H j * (𝔾).reach σ j θ + ∞ * ∑ k ∈ (keys e).erase j, (𝔾).reach σ k θ := by
        rw [lintegral_add_left Measurable.of_discrete, lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one,
          lintegral_const_mul _ Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, lintegral_finsetSum _ fun _ _ => Measurable.of_discrete, reach_lintegral]
        congr 2; exact Finset.sum_congr rfl fun k _ => reach_lintegral _ σ k θ
    _ ≤ _ := by
        rw [Finset.sum_eq_zero hθ, mul_zero, add_zero]
        refine add_le_add le_rfl ?_
        by_cases hj : j ∈ keys e
        · exact mul_le_mul_right (reach_key hj θ) _
        · rw [gain_zero hj]; simp

/-- A lower bound on the loss of every such rule. -/
lemma lossS_lower (hm : 0 < m) (hc : c ≤ 2⁻¹) (hd : d + Fintype.card S * ε < c) (hεd : ε < d) (hε : ε ≠ 0) {ρ : ℝ≥0∞} (hρ : ρ = Fintype.card (Tgt m S A)) (D : Draw 𝔾 ρ)
    {B : ℝ≥0∞} (hB : B ≠ ∞) (n : ℕ) (hn : B ≤ n * d) :
    B ≤ ∫⁻ θ, D.loss (unif (Table S m)) n [] θ ∂unif (Table S m) + B * known e ((ρ * c)⁻¹ * iS) (Fintype.card S * (4 * ρ⁻¹)) B ([] : Hist (Tgt m S A) (S × Lab)) := by
  have hdc : d < c := le_self_add.trans_lt hd
  have hc1 : c ≤ 1 := hc.trans (by simp)
  have hd1 : d ≤ 1 := hdc.le.trans hc1
  have hdt : d ≠ ∞ := (hd1.trans_lt ENNReal.one_lt_top).ne
  have hct : c ≠ ∞ := (hc1.trans_lt ENNReal.one_lt_top).ne
  have hc0 : c ≠ 0 := (zero_le.trans_lt hdc).ne'
  have hεt : ε ≠ ∞ := (hεd.trans_le le_top).ne
  have hSt : (Fintype.card S : ℝ≥0∞) ≠ ∞ := ENNReal.natCast_ne_top _
  have hρ0 : ρ ≠ 0 := D.pos
  have hρt : ρ ≠ ∞ := by rw [hρ]; exact ENNReal.natCast_ne_top _
  set α := (ρ * c)⁻¹ * iS with hα
  set β := (Fintype.card S : ℝ≥0∞) * (4 * ρ⁻¹) with hβ
  have key := budget (G := 𝔾) (μ := unif (Table S m)) (d := d) (U := known e α β)
    (w := fun H => D.p ((𝔾).belief (unif (Table S m)) H)) (s := fun H => D.s ((𝔾).belief (unif (Table S m)) H)) (fun H B h0 hB hU => ?_) (fun H => D.sum _) n [] B hB
  · rw [min_eq_left hn] at key; simpa [mass_nil, World.like, Draw.loss] using key
  have hP := belief_prob h0
  set ν := (𝔾).belief (unif (Table S m)) H with hν
  have hbet : ¬ ∃ o ∈ H, ∃ x b, o (bet e x b) ≠ none := fun h => by
    refine absurd hU (not_lt.2 ?_); rw [known, if_pos h, add_assoc]; exact le_self_add
  have hgap : ∀ x, ∃ i : Fin m, x ≠ default → i ∈ gaps e H x := fun x => by
    by_cases hx : x = default
    · exact ⟨⟨0, hm⟩, fun h => absurd hx h⟩
    by_contra h; push Not at h
    have h1 : gaps e H x = ∅ := Finset.eq_empty_of_forall_notMem fun i => (h i).2
    refine absurd hU (not_lt.2 ?_)
    rw [known]; refine le_add_right (le_add_left ?_)
    refine le_trans ?_ (Finset.single_le_sum (f := fun x => (B * α) ^ (gaps e H x).card) (fun _ _ => zero_le) (Finset.mem_erase.2 ⟨hx, Finset.mem_univ x⟩))
    simp [h1]
  choose g hg using hgap
  have hS : Shut e g H := fun o ho => ⟨fun x b => by by_contra h; exact hbet ⟨o, ho, x, b, h⟩, fun x hx => (Finset.mem_filter.1 (hg x hx)).2 o ho⟩
  have half : ∀ b, ν {θ | bit θ = b} = 2⁻¹ := shut_half hS h0
  have fo := fun j => pickS (e := e) (upd := upd) (m0 := m0) hc hd hεd hε half j (D.s ν j) fun σ' => D.best ν σ' j
  have mc := fun σ : Fin (m + 1) → M → S → A => mcostS (e := e) (upd := upd) (m0 := m0) hc1 hd1 hεt half σ
  have mcd : ∀ σ : Fin (m + 1) → M → S → A, d ≤ ∫⁻ θ, (𝔾).cost σ θ ∂ν := fun σ => by
    rw [mc]; refine le_add_right ?_
    calc d = (∑ _x : S, d) * iS := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_right_comm, ENNReal.mul_inv_cancel (card_ne S) hSt, one_mul]
      _ ≤ _ := by gcongr; exact le_mean hdc.le (hdc.le.trans hc) _
  have mct : ∀ σ : Fin (m + 1) → M → S → A, ∫⁻ θ, (𝔾).cost σ θ ∂ν ≠ ∞ := fun σ => by
    rw [mc]
    refine ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top (ENNReal.sum_ne_top.2 fun x _ => mean_ne_top hct hdt _) iS_ne_top, ENNReal.mul_ne_top hεt ?_⟩
    refine ((lintegral_mono fun θ => Finset.sum_le_sum fun p _ => (prob_le_one : (𝔾).reach σ (dig e p.1 p.2) θ ≤ 1)).trans_lt ?_).ne
    simp [ENNReal.mul_lt_top]
  have fc := forced D hρ ν (fun j => (fo j).1) fun j => mct _
  set L := ∑ i, D.p ν i * ∫⁻ θ, (𝔾).cost (D.s ν i) θ ∂ν with hL
  refine ⟨?_, fun B' hB' => ?_⟩
  · calc d = ∑ i, D.p ν i * d := by rw [← Finset.sum_mul, D.sum, one_mul]
      _ ≤ L := Finset.sum_le_sum fun i _ => mul_le_mul_right (mcd _) _
  have pd : ∀ i x, x ≠ default → D.p ν (dig e i x) * iS ≤ L * α := fun i x hx => by
    have h1 := (fo (dig e i x)).2.2.2.1 i x hx rfl
    have h2 : D.p ν (dig e i x) * (ρ * c) ≤ L := by
      rw [← fc (dig e i x)]
      calc _ = ρ * (D.p ν (dig e i x) * c) := by ring
        _ ≤ _ := by gcongr
    calc _ = D.p ν (dig e i x) * ((ρ * c) * (ρ * c)⁻¹) * iS := by rw [ENNReal.mul_inv_cancel (mul_ne_zero hρ0 hc0) (ENNReal.mul_ne_top hρt hct), mul_one]
      _ = D.p ν (dig e i x) * (ρ * c) * ((ρ * c)⁻¹ * iS) := by ring
      _ ≤ _ := by gcongr
  have pb : ∀ x b, D.p ν (bet e x b) * iS ≤ L * (2 * ρ⁻¹) := fun x b => by
    have h1 := (fo (bet e x b)).2.2.2.2 x b rfl
    calc _ = D.p ν (bet e x b) * iS * ((ρ * ρ⁻¹) * (2⁻¹ * 2)) := by rw [ENNReal.mul_inv_cancel hρ0 hρt, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), mul_one, mul_one]
      _ = ρ * (D.p ν (bet e x b) * (2⁻¹ * iS)) * (2 * ρ⁻¹) := by ring
      _ ≤ ρ * (D.p ν (bet e x b) * ∫⁻ θ, (𝔾).cost (D.s ν (bet e x b)) θ ∂ν) * (2 * ρ⁻¹) := by gcongr
      _ = _ := by rw [fc]
  set C := ∑ x ∈ Finset.univ.erase default, (B' * α) ^ (gaps e H x).card + B' * β with hC
  calc _ ≤ ∑ j, D.p ν j * (C + gain e α B' H j * iS) := Finset.sum_le_sum fun j _ => mul_le_mul_right (known_avg hbet (fo j)) _
    _ = C + (∑ x, ∑ b, D.p ν (bet e x b) * iS + ∑ x ∈ Finset.univ.erase default, ∑ i ∈ gaps e H x, D.p ν (dig e i x) * iS * (B' * α) ^ ((gaps e H x).card - 1)) := by
        simp only [mul_add, Finset.sum_add_distrib]
        rw [← Finset.sum_mul, D.sum, one_mul]
        congr 1
        simp only [gain, add_mul, mul_add, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
        congr 1
        · rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun x _ => ?_
          rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun b _ => ?_
          rw [Finset.sum_eq_single (bet e x b)]
          · simp
          · intro j _ hj; simp [hj]
          · simp
        · rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun x _ => ?_
          rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_eq_single (dig e i x)]
          · rw [if_pos rfl]; ring
          · intro j _ hj; simp [hj]
          · simp
    _ ≤ C + (L * β + ∑ x ∈ Finset.univ.erase default, (gaps e H x).card * (L * α * (B' * α) ^ ((gaps e H x).card - 1))) := by
        refine add_le_add le_rfl (add_le_add ?_ (Finset.sum_le_sum fun x hx => ?_))
        · calc _ ≤ ∑ _x : S, ∑ _b : ZMod 2, L * (2 * ρ⁻¹) := Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun b _ => pb x b
            _ = _ := by
                simp only [Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul, hβ]; push_cast
                rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num]; ring
        · calc _ ≤ ∑ _i ∈ gaps e H x, L * α * (B' * α) ^ ((gaps e H x).card - 1) := Finset.sum_le_sum fun i _ => mul_le_mul_left (pd i x (Finset.ne_of_mem_erase hx)) _
            _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
    _ = ∑ x ∈ Finset.univ.erase default, ((B' * α) ^ (gaps e H x).card + (gaps e H x).card * (L * α * (B' * α) ^ ((gaps e H x).card - 1))) + (B' + L) * β := by
        rw [Finset.sum_add_distrib, hC]; ring
    _ ≤ ∑ x ∈ Finset.univ.erase default, (B * α) ^ (gaps e H x).card + B * β := by
        rw [hB']; gcongr with x hx
        refine (pow_step _ _ _).trans (le_of_eq ?_); rw [← add_mul, hB']
    _ ≤ _ := by rw [known, add_assoc]; exact le_add_self

/-! The competitor: enter and dig until one row is complete, then bet its sum. -/

/-- An episode with a complete row. -/
def Solved (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) : Prop := ∃ o ∈ H, ∃ x : S, x ≠ default ∧ ∀ i : Fin m, o (dig e i x) ≠ none

noncomputable def solveS (e : Acts A) (H : Hist (Tgt m S A) (S × Lab)) : Fin (m + 1) → M → S → A :=
  if h : Solved e H then fun _ _ _ => e.bt (∑ i, ((h.choose (dig e i h.choose_spec.2.choose)).bind fun y => y.2.1).getD 0) else fun _ _ _ => e.go

/-- The shares seen are true. -/
def Honest (e : Acts A) (θ : Table S m) (H : Hist (Tgt m S A) (S × Lab)) : Prop :=
  ∀ o ∈ H, ∀ i x, x ≠ default → ∀ y, o (dig e i x) = some y → y.2.1 = some (θ.1 x i)

lemma solveS_solved {θ : Table S m} {H : Hist (Tgt m S A) (S × Lab)} (hH : Honest e θ H) (h : Solved e H) : solveS (M := M) e H = fun _ _ _ => e.bt (bit θ) := by
  rw [solveS, dif_pos h]
  have h1 := h.choose_spec.2.choose_spec
  have h2 : ∀ i, ((h.choose (dig e i h.choose_spec.2.choose)).bind fun y => y.2.1).getD 0 = θ.1 h.choose_spec.2.choose i := fun i => by
    obtain ⟨y, hy⟩ := Option.ne_none_iff_exists'.1 (h1.2 i)
    rw [hy, Option.bind_some, hH _ h.choose_spec.1 i _ h1.1 y hy, Option.getD_some]
  simp only [h2, θ.2, bit]

lemma digs_go (θ : Table S m) : dg (fun _ _ _ => e.go) θ = m := by
  calc _ = ∑ _p : Fin m × S, iS := Finset.sum_congr rfl fun p _ => by
        rw [reachS_plain p.1 (b := fun _ _ => e.go) (fun _ _ _ => rfl), if_pos rfl]; exact land_go p.2
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul, Nat.cast_mul, mul_assoc, ENNReal.mul_inv_cancel (card_ne S) (ENNReal.natCast_ne_top _), mul_one]

lemma solveS_le (hc : c ≤ 1) (hd : d ≤ 1) (hε : ε ≠ ∞) (hS : 2 ≤ Fintype.card S) (θ : Table S m) : ∀ n (H : Hist (Tgt m S A) (S × Lab)), Honest e θ H →
    plain 𝔾 (solveS e) n H θ ≤ if Solved e H then 0 else 2 * (c + ε * m) := by
  intro n
  induction n with
  | zero => intro H _; simp [plain, World.loss, World.total]
  | succ n ih =>
    intro H hH
    set t := (𝔾).tree (solveS e H) with ht
    have hF : ∀ v, Honest e θ (H ++ [t.seen (shown (nxS e) (lbS e) θ v)]) := fun v o ho i x hx y hy => by
      rcases List.mem_append.1 ho with ho | ho
      · exact hH o ho i x hx y hy
      · rw [List.mem_singleton.1 ho] at hy
        by_cases h : dig e i x ∈ t.visit (shown (nxS e) (lbS e) θ v)
        · rw [Tree.seen_mem h] at hy; rw [← Option.some.inj hy]; simp [shown, lbS, hx]
        · rw [Tree.seen_not h] at hy; exact absurd hy (by simp)
    rw [plain_succ, costS hc hd hε]
    by_cases hL : Solved e H
    · have h1 : solveS (M := M) e H = fun _ _ _ => e.bt (bit θ) := solveS_solved hH hL
      have h2 : dg (fun _ _ _ => e.bt (bit θ)) θ = 0 :=
        Finset.sum_eq_zero fun p _ => by rw [reachS_plain p.1 (b := fun _ _ => e.bt (bit θ)) (fun _ _ _ => rfl), if_neg (e.bt_go _)]
      have h3 : ∑ x, toll e c d (ac (solveS (M := M) (m := m) e H) x) (bit θ) = 0 := Finset.sum_eq_zero fun x _ => by rw [h1]; simp [act, toll, e.bt_go]
      rw [if_pos hL, h3, h1, h2, zero_mul, mul_zero, zero_add, zero_add, ← h1, stay_lintegral]
      refine (lintegral_mono fun v => (ih _ (hF v)).trans (le_of_eq (if_pos ?_))).trans (by simp)
      obtain ⟨o, ho, h⟩ := hL; exact ⟨o, List.mem_append_left _ ho, h⟩
    · have h1 : solveS (M := M) (m := m) e H = fun _ _ _ => e.go := dif_neg hL
      have h3 : (∑ x, toll e c d (ac (solveS (M := M) (m := m) e H) x) (bit θ)) * iS = c := by
        rw [Finset.sum_congr rfl fun x _ => show toll e c d (ac (solveS (M := M) (m := m) e H) x) (bit θ) = c by rw [h1]; simp [act, toll]]
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_right_comm, ENNReal.mul_inv_cancel (card_ne S) (ENNReal.natCast_ne_top _), one_mul]
      set K := 2 * (c + ε * m) with hK
      have h4 : ∀ v, t.seen (shown (nxS e) (lbS e) θ v) = t.seen (shown (nxS e) (lbS e) θ v) := fun _ => rfl
      rw [if_neg hL, h3]
      calc _ ≤ c + ε * m + ∫⁻ v, {v : Tgt m S A → S | land e (fun _ => e.go) v = default}.indicator (fun _ => K) v ∂Measure.pi fun _ : Tgt m S A => unif S := by
            refine add_le_add (le_of_eq (by rw [h1, digs_go])) ?_
            rw [stay_lintegral]
            refine lintegral_mono fun v => (ih _ (hF v)).trans ?_
            by_cases h : land e (fun _ => e.go) v = default
            · rw [Set.indicator_of_mem (show v ∈ {v : Tgt m S A → S | land e (fun _ => e.go) v = default} from h)]; split_ifs <;> simp
            · refine (le_of_eq (if_pos ⟨_, List.mem_append_right _ (List.mem_singleton_self _), _, h, fun i => ?_⟩)).trans zero_le
              have h5 : dig e i (land e (fun _ => e.go) v) ∈ t.visit (shown (nxS e) (lbS e) θ v) := by
                rw [ht, h1]
                exact (mem_later_plain (nx := nxS e) (lb := lbS e) (r0 := ((none, 0) : Lab)) (b := fun _ _ => e.go) (fun _ => rfl) (fun _ => rfl) nxS_stay (fun _ _ _ => rfl)).2 ⟨rfl, rfl⟩
              rw [Tree.seen_mem h5]; simp
        _ = c + ε * m + K * iS := by rw [lintegral_indicator_const (Set.to_countable _).measurableSet, land_go]
        _ ≤ c + ε * m + K * 2⁻¹ := by gcongr; exact_mod_cast hS
        _ = K := by
            rw [hK, mul_right_comm, ENNReal.mul_inv_cancel (by norm_num) (by norm_num)]; ring

end ShareFamily

section
local instance : MeasurableSpace (ZMod 2) := ⊤
local instance : DiscreteMeasurableSpace (ZMod 2) := ⟨fun _ => trivial⟩
local instance : MeasurableSpace (Option (ZMod 2)) := ⊤
local instance : DiscreteMeasurableSpace (Option (ZMod 2)) := ⟨fun _ => trivial⟩

/-- **No logarithm times `1 + T S A` is enough.** With at least `log₂ S + 3` steps, a finite set of equally likely worlds on which every rule of `BamdpTarget` loses at least `(1 + T S A) S / 9`
times what some other agent loses, whatever its choice among best plans and whatever the memory of its plans. -/
theorem square_needed {T : ℕ} (S A : Type) [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S]
    (hS : 2 ≤ Fintype.card S) (hA : 4 ≤ Fintype.card A) (hT : 4 * Fintype.card S ≤ 2 ^ (T - 1)) :
    ∃ (Θ : Type) (_ : Fintype Θ) (_ : Nonempty Θ) (_ : MeasurableSpace Θ) (_ : MeasurableSingletonClass Θ) (lik : Option (Fin T × S × A) → Kernel Θ (S × Lab)) (_ : ∀ j, IsMarkovKernel (lik j)) (pay : S × Lab → ℝ≥0∞),
      (∀ y, pay y ≤ 1) ∧
      ∀ (M : Type) [Fintype M] (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M) (D : Draw (mdp lik Prod.fst upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ)),
        ∃ (N : ℕ) (h : Hist (Option (Fin T × S × A)) (S × Lab) → Fin T → M → S → A), 0 < ∫⁻ θ, D.loss (unif Θ) N [] θ ∂unif Θ ∧
          (1 + T * Fintype.card S * Fintype.card A : ℕ) * Fintype.card S * ∫⁻ θ, plain (mdp lik Prod.fst upd m0 pay) h N [] θ ∂unif Θ ≤
            9 * ∫⁻ θ, D.loss (unif Θ) N [] θ ∂unif Θ := by
  obtain ⟨m, rfl⟩ : ∃ m, T = m + 1 := ⟨T - 1, by
    rcases T with _ | T
    · simp at hT; omega
    · rfl⟩
  rw [Nat.add_sub_cancel] at hT
  have hm : 0 < m := by
    rcases m with _ | m
    · simp at hT; omega
    · omega
  obtain ⟨e⟩ := exists_acts hA
  -- the numbers
  set s : ℝ≥0∞ := (Fintype.card S : ℝ≥0∞) with hs
  have hs0 : s ≠ 0 := card_ne S
  have hst : s ≠ ∞ := ENNReal.natCast_ne_top _
  have hs2 : 2 ≤ s := by rw [hs]; exact_mod_cast hS
  set c : ℝ≥0∞ := (8 * s * s)⁻¹ with hc
  have hc8 : c * (8 * s * s) = 1 := ENNReal.inv_mul_cancel (by simp [hs0]) (by simp [ENNReal.mul_eq_top, hst])
  have hc0 : c ≠ 0 := by simp [hc, ENNReal.mul_eq_top, hst]
  have hct : c ≠ ∞ := by simp [hc, hs0]
  have hc1 : c ≤ 2⁻¹ := ENNReal.inv_le_inv.2 (by
    calc (2 : ℝ≥0∞) ≤ 8 * 1 * 1 := by norm_num
      _ ≤ 8 * s * s := by gcongr <;> exact one_le_two.trans hs2)
  have hc2 : c ≤ 1 := hc1.trans (by simp)
  set d := c / 2 with hd
  have hdc : d < c := ENNReal.half_lt_self hc0 hct
  have hd0 : d ≠ 0 := ENNReal.div_ne_zero.2 ⟨hc0, by norm_num⟩
  have hdt : d ≠ ∞ := (hdc.trans_le le_top).ne
  set k : ℝ≥0∞ := 8 * s * (m + 1) with hk
  have hk0 : k ≠ 0 := by simp [hk, hs0]
  have hkt : k ≠ ∞ := by simp [hk, ENNReal.mul_eq_top, hst]
  set ε := c / k with hε
  have hε0 : ε ≠ 0 := ENNReal.div_ne_zero.2 ⟨hc0, hkt⟩
  have hεk : ε * k = c := ENNReal.div_mul_cancel hk0 hkt
  have hsε : 8 * (s * ε) ≤ c := by
    calc 8 * (s * ε) = ε * (8 * s * 1) := by ring
      _ ≤ ε * k := by rw [hk]; gcongr; exact le_add_self
      _ = c := hεk
  have hmε : 8 * (ε * m) ≤ c := by
    calc 8 * (ε * m) = ε * (8 * 1 * m) := by ring
      _ ≤ ε * k := by rw [hk]; gcongr; exacts [one_le_two.trans hs2, le_self_add]
      _ = c := hεk
  have h4 : ∀ x : ℝ≥0∞, 8 * x ≤ c → 4 * x ≤ d := fun x hx => by
    rw [hd, ENNReal.le_div_iff_mul_le (Or.inl (by norm_num)) (Or.inl (by norm_num))]; refine le_trans (le_of_eq (by ring)) hx
  have hlt : ∀ x : ℝ≥0∞, 4 * x ≤ d → x < d := fun x hx => by
    by_contra h
    have h1 : 4 * d ≤ 1 * d := by rw [one_mul]; exact (mul_le_mul_right (not_lt.1 h) 4).trans hx
    exact absurd ((ENNReal.mul_le_mul_iff_left hd0 hdt).1 h1) (by norm_num)
  have hdS : d + Fintype.card S * ε < c := by
    calc d + s * ε < d + d := ENNReal.add_lt_add_left hdt (hlt _ (h4 _ hsε))
      _ = c := ENNReal.add_halves c
  have hεd : ε < d := lt_of_le_of_lt (le_mul_of_one_le_left zero_le (one_le_two.trans hs2)) (hlt _ (h4 _ hsε))
  have hε1 : ε ≤ 1 := (hεd.le.trans hdc.le).trans hc2
  refine ⟨Table S m, inferInstance, inferInstance, inferInstance, inferInstance, lk (nxS e) (lbS e), inferInstance, fun y => val c d ε y.2.2, fun y => val_le hε1 _, fun M _ upd m0 D => ?_⟩
  have hcard : ((1 + (m + 1) * Fintype.card S * Fintype.card A : ℕ) : ℝ≥0∞) = Fintype.card (Tgt m S A) := by
    congr 1; simp; ring
  suffices core : ∀ (ρ : ℝ≥0∞) (_ : ρ = Fintype.card (Tgt m S A)) (D : Draw (GS (m := m) e c d ε upd m0) ρ), ∃ (N : ℕ) (h : Hist (Tgt m S A) (S × Lab) → Fin (m + 1) → M → S → A),
      0 < ∫⁻ θ, D.loss (unif (Table S m)) N [] θ ∂unif (Table S m) ∧
      ρ * s * ∫⁻ θ, plain (GS (m := m) e c d ε upd m0) h N [] θ ∂unif (Table S m) ≤ 9 * ∫⁻ θ, D.loss (unif (Table S m)) N [] θ ∂unif (Table S m) from core _ hcard D
  clear hcard D
  intro ρ hcard D
  have hρ0 : ρ ≠ 0 := D.pos
  have hρt : ρ ≠ ∞ := by rw [hcard]; exact ENNReal.natCast_ne_top _
  have q4 : (2⁻¹ : ℝ≥0∞) * 2⁻¹ = 4⁻¹ := by rw [← ENNReal.mul_inv (by simp) (by simp)]; norm_num
  set B := ρ * c * s / 2 with hB
  have hBt : B ≠ ∞ := ENNReal.div_ne_top (ENNReal.mul_ne_top (ENNReal.mul_ne_top hρt hct) hst) (by norm_num)
  have hB0 : B ≠ 0 := ENNReal.div_ne_zero.2 ⟨mul_ne_zero (mul_ne_zero hρ0 hc0) hs0, by norm_num⟩
  obtain ⟨N, hN⟩ := ENNReal.exists_nat_mul_gt hd0 hBt
  have low := lossS_lower (e := e) (upd := upd) (m0 := m0) hm hc1 hdS hεd hε0 hcard D hBt N hN.le
  have hk1 : known e ((ρ * c)⁻¹ * s⁻¹) (s * (4 * ρ⁻¹)) B ([] : Hist (Tgt m S A) (S × Lab)) ≤ 2⁻¹ := by
    have h1 : B * ((ρ * c)⁻¹ * s⁻¹) = 2⁻¹ := by
      calc _ = (ρ * c * (ρ * c)⁻¹) * (s * s⁻¹) * 2⁻¹ := by rw [hB, div_eq_mul_inv]; ring
        _ = _ := by rw [ENNReal.mul_inv_cancel (mul_ne_zero hρ0 hc0) (ENNReal.mul_ne_top hρt hct), ENNReal.mul_inv_cancel hs0 hst, one_mul, one_mul]
    have q : (4⁻¹ : ℝ≥0∞) + 4⁻¹ = 2⁻¹ := by
      rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), ← two_mul, ← mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
    have h2 : B * (s * (4 * ρ⁻¹)) = 4⁻¹ := by
      have h4 : (4 : ℝ≥0∞) = 8 * 2⁻¹ := by rw [show (8 : ℝ≥0∞) = 4 * 2 by norm_num, mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), mul_one]
      calc _ = (ρ * ρ⁻¹) * (c * (8 * s * s)) * (2⁻¹ * 2⁻¹) := by rw [hB, div_eq_mul_inv, h4]; ring
        _ = _ := by rw [ENNReal.mul_inv_cancel hρ0 hρt, hc8, one_mul, one_mul, q4]
    have h3 : s * (2⁻¹ : ℝ≥0∞) ^ m ≤ 4⁻¹ := by
      rw [← ENNReal.inv_pow, ← div_eq_mul_inv, ENNReal.div_le_iff (by simp) (by simp), mul_comm, ← div_eq_mul_inv, ENNReal.le_div_iff_mul_le (Or.inl (by norm_num)) (Or.inl (by norm_num)), mul_comm, hs]
      exact_mod_cast hT
    rw [known, h1, h2, if_neg (by simp), zero_add]
    have h5 : ∀ x : S, gaps e ([] : Hist (Tgt m S A) (S × Lab)) x = Finset.univ := fun x => by simp [gaps]
    simp only [h5, Finset.card_univ, Fintype.card_fin, Finset.sum_const, nsmul_eq_mul]
    calc _ ≤ s * 2⁻¹ ^ m + 4⁻¹ := add_le_add (mul_le_mul_left (Nat.cast_le.2 (Finset.card_le_univ _)) _) le_rfl
      _ ≤ _ := (add_le_add h3 le_rfl).trans (le_of_eq q)
  set X := ∫⁻ θ, D.loss (unif (Table S m)) N [] θ ∂unif (Table S m) with hX
  have hXB : B / 2 ≤ X := by
    have h1 : B / 2 + B / 2 ≤ X + B / 2 := by
      rw [ENNReal.add_halves]; exact low.trans (add_le_add le_rfl ((mul_le_mul_right hk1 B).trans (le_of_eq (div_eq_mul_inv _ _).symm)))
    have h2 : B / 2 ≠ ∞ := ENNReal.div_ne_top hBt (by norm_num)
    exact (ENNReal.add_le_add_iff_right h2).1 h1
  refine ⟨N, solveS e, (show (0 : ℝ≥0∞) < B / 2 from ENNReal.div_pos hB0 (by norm_num)).trans_le hXB, ?_⟩
  have hK : ∫⁻ θ, plain (GS (m := m) e c d ε upd m0) (solveS e) N [] θ ∂unif (Table S m) ≤ 2 * (c + ε * m) := by
    refine (lintegral_mono fun θ => (solveS_le hc2 (hdc.le.trans hc2) (hε1.trans_lt ENNReal.one_lt_top).ne hS θ N [] (by simp [Honest])).trans (le_of_eq (if_neg (by simp [Solved])))).trans (le_of_eq ?_)
    rw [lintegral_const, measure_univ, mul_one]
  calc _ ≤ ρ * s * (2 * (c + ε * m)) := mul_le_mul_right hK _
    _ = ρ * s * (2 * c + 4⁻¹ * (8 * (ε * m))) := by
        congr 1; rw [mul_add]; congr 1
        rw [← mul_assoc 4⁻¹, show (8 : ℝ≥0∞) = 4 * 2 by norm_num, ← mul_assoc 4⁻¹, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul]
    _ ≤ ρ * s * (2 * c + 4⁻¹ * c) := by gcongr
    _ = 9 * (B / 2) := by
        rw [hB, div_eq_mul_inv, div_eq_mul_inv, mul_assoc _ (2⁻¹ : ℝ≥0∞) 2⁻¹, q4]
        have : (2 : ℝ≥0∞) = 8 * 4⁻¹ := by rw [show (8 : ℝ≥0∞) = 2 * 4 by norm_num, mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), mul_one]
        rw [this]; ring
    _ ≤ _ := by gcongr

/-- **The square is right up to a logarithm.** For `S = 2 ^ n` states, 4 actions and `n + 3` steps every rule of `BamdpTarget` loses at least `(1 + T S A)² / (9 (4 n + 13))` times what some other agent loses. -/
theorem square_needed_sizes {n : ℕ} (hn : 0 < n) (S A : Type) [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S]
    (hS : Fintype.card S = 2 ^ n) (hA : Fintype.card A = 4) :
    ∃ (Θ : Type) (_ : Fintype Θ) (_ : Nonempty Θ) (_ : MeasurableSpace Θ) (_ : MeasurableSingletonClass Θ) (lik : Option (Fin (n + 3) × S × A) → Kernel Θ (S × Lab)) (_ : ∀ j, IsMarkovKernel (lik j)) (pay : S × Lab → ℝ≥0∞),
      (∀ y, pay y ≤ 1) ∧
      ∀ (M : Type) [Fintype M] (upd : M → S → A → S × Lab → M) (m0 : S × Lab → M) (D : Draw (mdp lik Prod.fst upd m0 pay) (1 + (n + 3) * Fintype.card S * Fintype.card A : ℕ)),
        ∃ (N : ℕ) (h : Hist (Option (Fin (n + 3) × S × A)) (S × Lab) → Fin (n + 3) → M → S → A), 0 < ∫⁻ θ, D.loss (unif Θ) N [] θ ∂unif Θ ∧
          ((1 + (n + 3) * Fintype.card S * Fintype.card A) ^ 2 : ℕ) * ∫⁻ θ, plain (mdp lik Prod.fst upd m0 pay) h N [] θ ∂unif Θ ≤
            (9 * (4 * n + 13) : ℕ) * ∫⁻ θ, D.loss (unif Θ) N [] θ ∂unif Θ := by
  have h2 : 2 ≤ Fintype.card S := by rw [hS]; calc 2 = 2 ^ 1 := rfl
    _ ≤ 2 ^ n := Nat.pow_le_pow_right (by norm_num) hn
  obtain ⟨Θ, i1, i2, i3, i4, lik, i5, pay, hp, H⟩ := square_needed (T := n + 3) S A h2 hA.ge (by rw [hS, show n + 3 - 1 = n + 2 by omega, pow_add]; omega)
  refine ⟨Θ, i1, i2, i3, i4, lik, i5, pay, hp, fun M _ upd m0 D => ?_⟩
  obtain ⟨N, h, h0, h1⟩ := H M upd m0 D
  refine ⟨N, h, h0, ?_⟩
  have e : (1 + (n + 3) * Fintype.card S * Fintype.card A) ^ 2 ≤ (4 * n + 13) * ((1 + (n + 3) * Fintype.card S * Fintype.card A) * Fintype.card S) := by
    rw [sq, mul_left_comm]
    refine Nat.mul_le_mul_left _ ?_
    rw [hA]; nlinarith
  calc _ ≤ (((4 * n + 13) * ((1 + (n + 3) * Fintype.card S * Fintype.card A) * Fintype.card S) : ℕ) : ℝ≥0∞) * ∫⁻ θ, plain (mdp lik Prod.fst upd m0 pay) h N [] θ ∂unif Θ := mul_le_mul_left (Nat.cast_le.2 e) _
    _ = ((4 * n + 13 : ℕ) : ℝ≥0∞) * (((1 + (n + 3) * Fintype.card S * Fintype.card A : ℕ) : ℝ≥0∞) * Fintype.card S * ∫⁻ θ, plain (mdp lik Prod.fst upd m0 pay) h N [] θ ∂unif Θ) := by
        rw [Nat.cast_mul (4 * n + 13), Nat.cast_mul (1 + _), mul_assoc]
    _ ≤ ((4 * n + 13 : ℕ) : ℝ≥0∞) * (9 * ∫⁻ θ, D.loss (unif Θ) N [] θ ∂unif Θ) := mul_le_mul_right h1 _
    _ = _ := by rw [Nat.cast_mul 9, ← mul_assoc, mul_comm ((4 * n + 13 : ℕ) : ℝ≥0∞) 9]; norm_num
end

end Bamdp.Target
#print axioms Bamdp.Target.anytime
#print axioms Bamdp.Target.mdp_anytime
#print axioms Bamdp.Target.targets_needed
#print axioms Bamdp.Target.square_needed
#print axioms Bamdp.Target.square_needed_sizes
