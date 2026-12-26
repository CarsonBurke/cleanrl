import BamdpLossyMemory
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
`BamdpLossyMemory`, read against its prose.

* `mixes_closed`: mixes are a closed set, always, since an own life of `N` acts can meet finitely many records only. "Nor a limit of such" can go (`not_vouched'`).
* `sized`: how large the pay of `not_vouched` is. With errors `w` of size `R` the loss that no own act shows is `R |δ|` to the letter, `δ` from the keys of `σ`'s life to the nearest mix. So `vouched` is tight, and "as much as one likes" is `R` as large as one likes.
* `right_is_right`: where the keys of `σ` are in the span of the own ones, a critic that is *right* on the own life is right about `σ`. `Turned.not_shown`: so `not_vouched` can apply with no pay that makes the critic right on the own life and `σ` earn anything. The pay it builds makes the critic too high there, which the agent sees.
* `no_world`: a Bayes problem with its pay changed (`repaid`) is no Bayes problem: the record holds the pay.
* `Clue`: `memory_enough` met with `0 < ε`, a clue truly forgotten, places that change. What is lost is `q`, the bound about `4 q`, for a life of any length. `merged'`: half of that is asked for without need.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace LossyMemory
namespace Checks
open Ladder

/-! ### Finitely many keys make a closed cone -/

section Cone
variable {ι E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

def cone (u : ι → E) (s : Finset ι) : Set E := {v | ∃ c : ι → ℝ, (∀ i, 0 ≤ c i) ∧ v = ∑ i ∈ s, c i • u i}

lemma cone_closed [DecidableEq ι] (u : ι → E) (s : Finset ι) : IsClosed (cone u s) := by
  induction s using Finset.strongInduction with
  | H s ih =>
    by_cases hl : LinearIndependent ℝ fun i : s => u i
    · let T : (s → ℝ) →ₗ[ℝ] E := Fintype.linearCombination ℝ fun i : s => u i
      have hT : Function.Injective T := linearIndependent_iff_injective_fintypeLinearCombination.1 hl
      have h1 := (LinearMap.isClosedEmbedding_of_injective (LinearMap.ker_eq_bot.2 hT)).isClosedMap {c : s → ℝ | ∀ i, 0 ≤ c i} (by
        simp only [Set.ofPred_forall]; exact isClosed_iInter fun i => isClosed_le continuous_const (continuous_apply i))
      convert h1 using 1
      ext v; constructor
      · rintro ⟨c, hc, rfl⟩
        exact ⟨fun i => c i, fun i => hc i, by simp only [T, Fintype.linearCombination_apply]; exact sum_coe_sort s fun i => c i • u i⟩
      · rintro ⟨c, hc, rfl⟩
        refine ⟨fun i => if h : i ∈ s then c ⟨i, h⟩ else 0, fun i => by dsimp only; split_ifs; exacts [hc _, le_rfl], ?_⟩
        simp only [T, Fintype.linearCombination_apply]
        rw [← sum_coe_sort s]; exact sum_congr rfl fun i _ => by simp
    · obtain ⟨g, hg, j, hj⟩ : ∃ g : ι → ℝ, ∑ i ∈ s, g i • u i = 0 ∧ ∃ j ∈ s, 0 < g j := by
        obtain ⟨g, hg, j, hj⟩ := Fintype.not_linearIndependent_iff.1 hl
        let g' : ι → ℝ := fun i => if h : i ∈ s then g ⟨i, h⟩ else 0
        have e : ∑ i ∈ s, g' i • u i = 0 := by rw [← hg, ← sum_coe_sort s]; exact sum_congr rfl fun i _ => by simp [g']
        have ej : g' j = g j := by simp [g']
        rcases lt_or_gt_of_ne hj with h | h
        · exact ⟨fun i => -g' i, by simp only [neg_smul, sum_neg_distrib, e, neg_zero], j, j.2, by linarith⟩
        · exact ⟨g', e, j, j.2, by linarith⟩
      have h1 : cone u s = ⋃ i ∈ s, cone u (s.erase i) := by
        ext v; simp only [Set.mem_iUnion]; constructor
        · rintro ⟨c, hc, rfl⟩
          obtain ⟨i, hi, hm⟩ := (s.filter fun i => 0 < g i).exists_min_image (fun i => c i / g i) ⟨j, mem_filter.2 ⟨hj.1, hj.2⟩⟩
          obtain ⟨his, hgi⟩ := mem_filter.1 hi
          have ht : 0 ≤ c i / g i := div_nonneg (hc i) hgi.le
          refine ⟨i, his, fun l => if l ∈ s then c l - c i / g i * g l else 0, fun l => ?_, ?_⟩
          · dsimp only; split_ifs with hls
            · rcases lt_or_ge 0 (g l) with h | h
              · have := hm l (mem_filter.2 ⟨hls, h⟩); rw [le_div_iff₀ h] at this; linarith
              · nlinarith [hc l, mul_nonneg ht (neg_nonneg.2 h)]
            · exact le_rfl
          · have h2 : ∑ l ∈ s, (if l ∈ s then c l - c i / g i * g l else 0) • u l = ∑ l ∈ s, c l • u l := by
              rw [sum_congr rfl fun l hl => by rw [ite_eq_left hl, sub_smul, mul_smul], sum_sub_distrib, ← smul_sum, hg, smul_zero, sub_zero]
            rw [← h2, ← add_sum_erase _ _ his, ite_eq_left his, div_mul_cancel₀ _ hgi.ne', sub_self, zero_smul, zero_add]
        · rintro ⟨i, hi, c, hc, rfl⟩
          refine ⟨fun l => if l = i then 0 else c l, fun l => by dsimp only; split_ifs; exacts [le_rfl, hc l], ?_⟩
          rw [← add_sum_erase _ _ hi]; dsimp only; rw [ite_eq_left rfl, zero_smul, zero_add]
          exact sum_congr rfl fun l hl => by rw [ite_eq_right (ne_of_mem_erase hl)]
      rw [h1]; exact s.finite_toSet.isClosed_biUnion fun i hi => ih _ (erase_ssubset hi)
end Cone

section Ways
variable {H A O : Type*} [Fintype O] {L : Life H A O} {π σ : ℕ → H → A} {N : ℕ} {h₀ : H}

/-- A life of `n` acts meets finitely many records. -/
lemma finite_way (L : Life H A O) (π : ℕ → H → A) : ∀ n h, ∃ P : (ℕ × H) →₀ ℝ, (∀ z, 0 ≤ P z) ∧ ∀ e : ℕ → H → ℝ, toll L π e n h = Finsupp.linearCombination ℝ (fun z : ℕ × H => e z.1 z.2) P
  | 0, _ => ⟨0, fun _ => le_rfl, fun e => by simp [toll]⟩
  | n + 1, h => by
    classical
    choose P hP hs using fun o => finite_way L π n (L.next h (π n h) o)
    refine ⟨Finsupp.single (n, h) 1 + ∑ o, L.p h (π n h) o • P o, fun z => ?_, fun e => ?_⟩
    · rw [_root_.add_apply, _root_.sum_apply]
      refine add_nonneg ?_ (sum_nonneg fun o _ => mul_nonneg (L.nn _ _ _) (hP o z))
      rw [Finsupp.single_apply]; split_ifs <;> norm_num
    · rw [map_add, map_sum, toll]; simp only [hs, map_smul, smul_eq_mul, Finsupp.linearCombination_single, one_mul]

section Keys
variable {k : Type*} [Fintype k] {φ : H → A → k → ℝ}

/-- **No limits are needed.** -/
theorem mixes_closed : IsClosed (Mixes L π N h₀ φ) := by
  classical
  obtain ⟨P, hP, hs⟩ := finite_way L π N h₀
  convert cone_closed (fun z : ℕ × H => φ z.2 (π z.1 z.2)) P.support using 1
  ext v; constructor
  · rintro ⟨c, hc, hv⟩
    refine ⟨fun z => P z * c z.1 z.2, fun z => mul_nonneg (hP z) (hc _ _), funext fun i => ?_⟩
    rw [hv, hs, Finsupp.linearCombination_apply, Finsupp.sum, Finset.sum_apply]
    exact sum_congr rfl fun z _ => by simp only [smul_eq_mul, Pi.smul_apply]; ring
  · rintro ⟨c, hc, rfl⟩
    refine ⟨fun n h => c (n, h) / P (n, h), fun n h => div_nonneg (hc _) (hP _), fun i => ?_⟩
    rw [hs, Finsupp.linearCombination_apply, Finsupp.sum, Finset.sum_apply]
    refine sum_congr rfl fun z hz => ?_
    have := Finsupp.mem_support_iff.1 hz
    simp only [smul_eq_mul, Pi.smul_apply, Prod.mk.eta]; field_simp

theorem not_vouched' (h : (fun i => toll L σ (fun n h => φ h (σ n h) i) N h₀) ∉ Mixes L π N h₀ φ) (B : ℝ) (hB : 0 ≤ B) :
    ∃ w : k → ℝ, let L' := repaid L fun h a => ∑ i, φ h a i * w i
      (∀ n h, Way L' π N h₀ (n + 1) h → 0 ≤ price L' (fun _ _ => 0) n h (π n h)) ∧ earn L' σ N h₀ = B := not_vouched (by rwa [mixes_closed.closure_eq]) B hB

/-- What is at most nought on all mixes is so on each own key. -/
lemma own_key {v : k → ℝ} (h : ∀ u ∈ Mixes L π N h₀ φ, ∑ i, u i * v i ≤ 0) {n x} (hx : Way L π N h₀ (n + 1) x) : ∑ i, φ x (π n x) i * v i ≤ 0 := by
  classical
  have h5 : max (∑ i, φ x (π n x) i * v i) 0 = 0 := toll_zero (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => max (∑ i, φ h (π n h) i * v i) 0) (fun _ _ => le_max_right _ _) (by
    let c : ℕ → H → ℝ := fun n h => if 0 ≤ ∑ i, φ h (π n h) i * v i then 1 else 0
    have h6 := h (fun i => toll L π (fun n h => c n h * φ h (π n h) i) N h₀) ⟨c, fun n h => by simp only [c]; split_ifs <;> norm_num, fun _ => rfl⟩
    rw [← toll_dot (fun i n h => c n h * φ h (π n h) i)] at h6
    refine le_trans (le_of_eq ?_) h6
    congr 1; funext n h
    simp only [mul_assoc, ← mul_sum, c]
    split_ifs with h7
    · rw [max_eq_left h7, one_mul]
    · rw [max_eq_right (not_le.1 h7).le, zero_mul]) hx
  exact h5 ▸ le_max_left _ _

/-- **How much, by the size of the errors.** `δ` is what the nearest mix leaves. Errors `w` with `|w| ≤ R`, none seen at an own act, and `σ` earns `R |δ|`, where `vouched` allows no more. -/
theorem sized (L : Life H A O) (π σ : ℕ → H → A) (N : ℕ) (h₀ : H) (φ : H → A → k → ℝ) : ∃ (c : ℕ → H → ℝ) (δ : k → ℝ), (∀ n h, 0 ≤ c n h) ∧
    (∀ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ = toll L π (fun n h => c n h * φ h (π n h) i) N h₀ + δ i) ∧
    ∀ R, 0 ≤ R → ∃ w : k → ℝ, ∑ i, w i ^ 2 ≤ R ^ 2 ∧ let L' := repaid L fun h a => ∑ i, φ h a i * w i
      (∀ n h, Way L' π N h₀ (n + 1) h → 0 ≤ price L' (fun _ _ => 0) n h (π n h)) ∧ earn L' σ N h₀ = R * √(∑ i, δ i ^ 2) := by
  classical
  set ψ : k → ℝ := fun i => toll L σ (fun n h => φ h (σ n h) i) N h₀ with hψ
  let K : Set (EuclideanSpace ℝ k) := {v | WithLp.ofLp v ∈ Mixes L π N h₀ φ}
  have hK : IsClosed K := mixes_closed.preimage (PiLp.continuous_ofLp 2 _)
  have conv : Convex ℝ K := fun u hu v hv a b ha hb _ => mixes_add (mixes_smul ha hu) (mixes_smul hb hv)
  have ne : K.Nonempty := ⟨0, mixes_zero⟩
  obtain ⟨v, hv, hmin⟩ := exists_norm_eq_iInf_of_complete_convex ne hK.isComplete conv (WithLp.toLp 2 ψ)
  have key := (norm_eq_iInf_iff_real_inner_le_zero conv hv).1 hmin
  obtain ⟨c, hc, hcv⟩ := hv
  let δ : k → ℝ := fun i => ψ i - v i
  have inn : ∀ u ∈ Mixes L π N h₀ φ, ∑ i, δ i * (u i - v i) ≤ 0 := fun u hu => by
    have := key (WithLp.toLp 2 u) hu
    rw [PiLp.inner_apply] at this
    simpa [δ, mul_comm] using this
  have hvm : (fun i => v i) ∈ Mixes L π N h₀ φ := ⟨c, hc, hcv⟩
  have z0 : ∑ i, δ i * v i = 0 := by
    have a1 := inn _ mixes_zero
    have a2 := inn _ (mixes_smul (t := 2) (by norm_num) hvm)
    simp only [Pi.zero_apply, Pi.smul_apply, smul_eq_mul, mul_sub, sum_sub_distrib, mul_zero, sum_const_zero] at a1 a2
    have a3 : ∑ i, δ i * (2 * v i) = 2 * ∑ i, δ i * v i := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    linarith
  have neg : ∀ u ∈ Mixes L π N h₀ φ, ∑ i, u i * δ i ≤ 0 := fun u hu => by
    have := inn u hu
    simp only [mul_sub, sum_sub_distrib, z0, sub_zero] at this
    simpa only [mul_comm] using this
  have hψδ : ∑ i, ψ i * δ i = ∑ i, δ i ^ 2 := by
    have : ∑ i, ψ i * δ i = ∑ i, δ i ^ 2 + ∑ i, δ i * v i := by rw [← sum_add_distrib]; exact sum_congr rfl fun i _ => by simp only [δ]; ring
    rw [this, z0, add_zero]
  refine ⟨c, δ, hc, fun i => by simp only [δ]; rw [hcv]; ring, fun R hR => ?_⟩
  set S := ∑ i, δ i ^ 2 with hS
  have S0 : 0 ≤ S := sum_nonneg fun i _ => sq_nonneg _
  have g : ∀ h a, ∑ i, φ h a i * (R / √S * δ i) = R / √S * ∑ i, φ h a i * δ i := fun h a => by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
  refine ⟨fun i => R / √S * δ i, ?_, fun n x hx => ?_, ?_⟩
  · simp only [mul_pow, ← mul_sum, div_pow, Real.sq_sqrt S0, ← hS]
    rcases S0.eq_or_lt with h | h
    · rw [← h]; simp; positivity
    · rw [div_mul_cancel₀ _ h.ne']
  · have h8 := mul_nonpos_of_nonneg_of_nonpos (div_nonneg hR (Real.sqrt_nonneg S)) (own_key neg (repaid_way hx))
    simp only [price, repaid, g, add_zero, ← sum_mul, L.one, one_mul]; linarith
  · rw [repaid_earn, toll_dot (fun i n h => φ h (σ n h) i)]
    have : ∑ i, ψ i * (R / √S * δ i) = R / √S * S := by rw [← hψδ, mul_sum]; exact sum_congr rfl fun i _ => by ring
    refine this.trans ?_
    rcases S0.eq_or_lt with h | h
    · rw [← h]; simp
    · have := Real.mul_self_sqrt S0
      have h2 := (Real.sqrt_pos.2 h).ne'
      rw [div_mul_eq_mul_div, div_eq_iff h2, mul_assoc, this]

/-- In the span, weights of any sign: a critic right at every own act is right about `σ`. -/
theorem right_is_right {Ψ : ℕ → H → ℝ} {w : k → ℝ} {c : ℕ → H → ℝ} (h0 : ∀ h, Ψ 0 h = 0) (hπ : ∀ n h, Way L π N h₀ (n + 1) h → price L Ψ n h (π n h) = ∑ i, φ h (π n h) i * w i)
    (hσ : ∀ n h, Way L σ N h₀ (n + 1) h → price L Ψ n h (σ n h) = ∑ i, φ h (σ n h) i * w i) (mix : ∀ i, toll L σ (fun n h => φ h (σ n h) i) N h₀ = toll L π (fun n h => c n h * φ h (π n h) i) N h₀)
    (right : ∀ n h, Way L π N h₀ (n + 1) h → price L Ψ n h (π n h) = 0) : earn L σ N h₀ = Ψ N h₀ := by
  have h1 := told (δ := fun _ => 0) h0 hπ hσ fun i => by rw [mix i, add_zero]
  have z : toll L π (fun _ _ => 0) N h₀ = 0 := by simpa using toll_mul (L := L) (π := π) (e := fun _ _ => 0) 0 N h₀
  have h2 : toll L π (fun n h => c n h * price L Ψ n h (π n h)) N h₀ = 0 := by
    rw [← z]
    exact le_antisymm (toll_le (fun n h hh => by rw [right n h hh, mul_zero]) N h₀ .start) (toll_le (fun n h hh => by rw [right n h hh, mul_zero]) N h₀ .start)
  rw [h2] at h1; simp at h1; linarith
end Keys

end Ways

/-! ### Too high is not right -/

namespace Turned
/-- One place, two acts, no pay yet. The key of `true` is 1, that of `false` -1. -/
def L : Life Unit Bool Unit := ⟨fun _ _ _ => 1, fun _ _ _ => (), fun _ _ _ => 0, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
def φ (_ : Unit) (a : Bool) (_ : Unit) : ℝ := if a then 1 else -1

lemma sum (b : Bool) (e : ℝ) : ∀ n h, toll L (fun _ _ => b) (fun _ _ => e) n h = n * e
  | 0, _ => by simp [toll]
  | n + 1, h => by simp only [toll, sum b e n]; simp [L]; ring

/-- `not_vouched` applies, but whatever pay reads the keys: if the critic is right on the own life, the other agent earns nothing. -/
theorem not_shown (N : ℕ) : (fun i => toll L (fun _ _ => false) (fun _ h => φ h false i) (N + 1) ()) ∉ closure (Mixes L (fun _ _ => true) (N + 1) () φ) ∧
    ∀ w : Unit → ℝ, let L' := repaid L fun h a => ∑ i, φ h a i * w i
      (∀ n h, Way L' (fun _ _ => true) (N + 1) () (n + 1) h → price L' (fun _ _ => 0) n h true = 0) → earn L' (fun _ _ => false) (N + 1) () = 0 := by
  constructor
  · rw [mixes_closed.closure_eq]
    rintro ⟨c, hc, h⟩
    have h1 := h ()
    have h2 : 0 ≤ toll L (fun _ _ => true) (fun n h => c n h * φ h true ()) (N + 1) () := by
      have := toll_le (L := L) (π := fun _ _ => true) (N := N + 1) (h₀ := ()) (e := fun _ _ => 0) (e' := fun n h => c n h * φ h true ()) (fun n h _ => by simpa [φ] using hc n h) _ _ .start
      rwa [sum, mul_zero] at this
    simp only [φ, Bool.false_eq_true, ite_false] at h1
    rw [sum] at h1
    simp only [φ, ite_true] at h1 h2
    rw [← h1] at h2
    push_cast at h2; linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
  · intro w L' h
    have h1 := h N () .start
    have hw : w () = 0 := by simpa [L', price, repaid, L, φ] using h1
    rw [repaid_earn]
    simp only [φ, Fintype.sum_unique, show w default = 0 from hw, mul_zero]
    rw [sum, mul_zero]
end Turned

/-! ### A Bayes problem can't be repaid -/

section Bayes
open UntilWrong (Step World)
variable {X A O Θ : Type*} [Fintype O] [Fintype Θ]

/-- The record holds what was paid. So a changed pay, records and their chances kept, is no Bayes problem over the same outcomes, whatever the worlds and the prior. -/
theorem no_world {w w' : Θ → World X A O} {ρ ρ' : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (hρ' : ∀ θ, 0 ≤ ρ' θ) (hρ1' : ∑ θ, ρ' θ = 1) {r : List (Step X A) × X → A → ℝ}
    (h : repaid (bayes w ρ hρ hρ1) r = bayes w' ρ' hρ' hρ1') (z a q) : r z a = (bayes w ρ hρ hρ1).pay z a q := by
  have h1 : (bayes w ρ hρ hρ1).next z a q = (bayes w' ρ' hρ' hρ1').next z a q := congrArg (fun L => L.next z a q) h
  have h2 : r z a = (bayes w' ρ' hρ' hρ1').pay z a q := congrArg (fun L => L.pay z a q) h
  have h3 := congrArg Step.r (List.cons.inj (congrArg Prod.fst h1)).1
  rw [h2]; exact h3.symm
end Bayes

/-! ### Less is asked for than `merged` asks -/

/-- What `merged` uses of the other record is only that the act is within a part `ε` of its own price of the best here. Asking for how acts differ there and here counts what is given away twice. -/
theorem merged' {H A O : Type*} [Fintype O] [Fintype A] [Nonempty A] {L : Life H A O} {Φ : ℕ → H → ℝ} {π : ℕ → H → A} {e : ℕ → H → ℝ} {N : ℕ} {h₀ : H} {ε : ℝ} (h0 : ∀ h, Φ 0 h = 0)
    (hm : ∀ n h, Way L π N h₀ (n + 1) h → ∀ b, worth L n h b - worth L n h (π n h) ≤ ε * price L Φ n h (π n h) + e n h) :
    (1 - ε) * (best L N h₀ - earn L π N h₀) ≤ ε * (Φ N h₀ - best L N h₀) + toll L π e N h₀ := by
  have h1 := toll_le (L := L) (π := π) (N := N) (h₀ := h₀) (e := fun n h => price L (best L) n h (π n h)) (e' := fun n h => ε * price L Φ n h (π n h) + e n h) (fun n h hh => by
    obtain ⟨b, hb, -⟩ := worth_best (L := L) n h
    have : price L (best L) n h (π n h) = worth L n h b - worth L n h (π n h) := by rw [price, hb]; rfl
    linarith [hm n h hh b]) N h₀ .start
  rw [toll_price (fun _ => rfl), toll_add, toll_mul ε (e := fun n h => price L Φ n h (π n h)), toll_price h0] at h1
  linarith

/-! ### A memory that forgets, `0 < ε` -/

namespace Clue
inductive Spot | start | saw (b : Bool) | fed

/-- From the start to a fork, where one sees a clue. The way the clue names is right with chance `1/2 + q`; right pays 1, wrong nothing, and either leads on to where each act pays 1. -/
noncomputable def L (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1 / 2) : Life Spot Bool Bool where
  p h a o := match h with
    | .saw b => if a = b then (if o then 1 / 2 + q else 1 / 2 - q) else (if o then 1 / 2 - q else 1 / 2 + q)
    | _ => 1 / 2
  next h _ o := match h with
    | .start => .saw o
    | _ => .fed
  pay h _ o := match h with
    | .saw _ => if o then 1 else 0
    | _ => 1
  nn h a o := by cases h <;> simp only <;> (try split_ifs) <;> linarith
  one h a := by
    cases h with
    | saw b => by_cases hb : a = b <;> simp [hb] <;> norm_num
    | _ => simp only [Fintype.sum_bool]; norm_num

/-- The memory keeps the place and forgets the clue. -/
def m : Spot → Fin 3
  | .start => 0
  | .saw _ => 1
  | .fed => 2

variable {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 2)

lemma best_fed : ∀ n : ℕ, best (L q h0 h1) n .fed = n
  | 0 => rfl
  | n + 1 => by
    have : ∀ a : Bool, ∑ o, (L q h0 h1).p .fed a o * ((L q h0 h1).pay .fed a o + best (L q h0 h1) n ((L q h0 h1).next .fed a o)) = n + 1 := fun a => by
      simp only [L, Fintype.sum_bool] at *
      have := best_fed n; simp only [L] at this; rw [this]; ring
    rw [best]; simp only [this, sup'_const]; push_cast; ring

lemma worth_saw (n : ℕ) (b a : Bool) : worth (L q h0 h1) n (.saw b) a = n + if a = b then 1 / 2 + q else 1 / 2 - q := by
  have h := best_fed h0 h1 n
  simp only [worth, L, Fintype.sum_bool] at h ⊢
  rw [h]; by_cases hb : a = b <;> simp [hb] <;> ring

lemma worth_free (n : ℕ) {h : Spot} (hh : h = .start ∨ h = .fed) (a b : Bool) : worth (L q h0 h1) n h a = worth (L q h0 h1) n h b := by
  rcases hh with rfl | rfl <;> rfl

lemma best_saw (n : ℕ) (b : Bool) : best (L q h0 h1) (n + 1) (.saw b) = n + 1 / 2 + q := by
  obtain ⟨a, ha, hm⟩ := worth_best (L := L q h0 h1) n (.saw b)
  have := hm b
  rw [ha]; rw [worth_saw, worth_saw, ite_eq_left rfl] at this; rw [worth_saw]
  split_ifs at this ⊢ <;> linarith

lemma best_start (n : ℕ) : best (L q h0 h1) (n + 2) .start = n + 3 / 2 + q := by
  obtain ⟨a, ha, -⟩ := worth_best (L := L q h0 h1) (n + 1) .start
  have e : ∀ b, best (L q h0 h1) (n + 1) ((L q h0 h1).next .start a b) = n + 1 / 2 + q := fun b => best_saw h0 h1 n b
  rw [ha, worth]; simp only [e, Fintype.sum_bool]; simp only [L]; ring

lemma price_saw (n : ℕ) (b a : Bool) : price (L q h0 h1) (fun n _ => n) n (.saw b) a = if a = b then 1 / 2 - q else 1 / 2 + q := by
  simp only [price, L, Fintype.sum_bool]; push_cast; by_cases hb : a = b <;> simp [hb] <;> ring

/-- An agent that acts by the memory and the acts left. -/
lemma earn_blind (act : ℕ → Fin 3 → Bool) (n : ℕ) : earn (L q h0 h1) (fun n h => act n (m h)) (n + 2) .start = n + 3 / 2 := by
  have fed : ∀ n : ℕ, earn (L q h0 h1) (fun n h => act n (m h)) n .fed = n := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => simp only [earn, L, Fintype.sum_bool] at ih ⊢; rw [ih]; push_cast; ring
  have f := fed n
  simp only [earn, L, Fintype.sum_bool, m] at f ⊢
  rw [f]; cases act n 1 <;> simp <;> ring

/-- **Forgotten, `ε = 8 q / (1 + 2 q) > 0`, and all that `memory_enough` asks is so**, with the critic `Φ = n` of one who knows the way. Two clues are merged at which different acts are best.
Every agent that reads this memory loses `q`; the bound comes to `4 q (1 - 2 q) / (1 - 6 q)`; both whatever the length of the life. -/
theorem forgets (hq : 0 < q) (hq2 : q < 1 / 6) (N : ℕ) : let ε := 8 * q / (1 + 2 * q)
    0 < ε ∧ ε < 1 ∧ m (.saw true) = m (.saw false) ∧ (∀ n a, worth (L q h0 h1) n (.saw a) (!a) < worth (L q h0 h1) n (.saw a) a) ∧
    (∀ n h h' a, m h = m h' → (∀ b, worth (L q h0 h1) n h' b ≤ worth (L q h0 h1) n h' a) →
      ∀ b, worth (L q h0 h1) n h b - worth (L q h0 h1) n h a ≤ worth (L q h0 h1) n h' b - worth (L q h0 h1) n h' a + (ε * price (L q h0 h1) (fun n _ => n) n h a + 0)) ∧
    ε / (1 - ε) * (((N + 2 : ℕ) : ℝ) - best (L q h0 h1) (N + 2) .start) = 4 * q * (1 - 2 * q) / (1 - 6 * q) ∧
    ∀ act : ℕ → Fin 3 → Bool, best (L q h0 h1) (N + 2) .start - earn (L q h0 h1) (fun n h => act n (m h)) (N + 2) .start = q := by
  have p : 0 < 1 + 2 * q := by linarith
  have e1 : 8 * q / (1 + 2 * q) * (1 / 2 + q) = 4 * q := by field_simp; ring
  have e0 : 0 < 8 * q / (1 + 2 * q) := by positivity
  have p2 : 0 < 1 - 6 * q := by linarith
  refine ⟨e0, by rw [div_lt_one p]; linarith, rfl, fun n a => by rw [worth_saw, worth_saw]; cases a <;> simp <;> linarith, fun n h h' a hm ha b => ?_, ?_, fun act => by rw [best_start, earn_blind]; ring⟩
  · have free : ∀ h : Spot, h = .start ∨ h = .fed → 0 ≤ price (L q h0 h1) (fun n _ => n) n h a := fun h hh => by
      rcases hh with rfl | rfl <;> simp only [price, L, Fintype.sum_bool] <;> push_cast <;> linarith
    rcases h with _ | c | _ <;> rcases h' with _ | c' | _ <;> simp only [m] at hm <;> try (exact absurd hm (by decide))
    · have := mul_nonneg e0.le (free .start (.inl rfl)); linarith
    · have h2 := ha c'
      have h3 : a = c' := by
        by_contra hne; rw [worth_saw, worth_saw, ite_eq_left rfl, ite_eq_right hne] at h2; linarith
      subst h3
      rw [worth_saw, worth_saw, worth_saw, worth_saw, price_saw]
      have pos : 0 ≤ 8 * q / (1 + 2 * q) * (1 / 2 - q) := mul_nonneg e0.le (by linarith)
      cases a <;> cases b <;> cases c <;> simp only [reduceCtorEq, Bool.false_eq_true, ite_true, ite_false, add_zero] <;> linarith
    · have := mul_nonneg e0.le (free .fed (.inr rfl)); rw [worth_free h0 h1 n (.inr rfl) b a]; linarith
  · rw [best_start]
    have : 1 - 8 * q / (1 + 2 * q) = (1 - 6 * q) / (1 + 2 * q) := by field_simp; ring
    rw [this]; push_cast; field_simp; ring
end Clue
end Checks
end LossyMemory
end Bamdp

#print axioms Bamdp.LossyMemory.Checks.mixes_closed
#print axioms Bamdp.LossyMemory.Checks.not_vouched'
#print axioms Bamdp.LossyMemory.Checks.sized
#print axioms Bamdp.LossyMemory.Checks.right_is_right
#print axioms Bamdp.LossyMemory.Checks.Turned.not_shown
#print axioms Bamdp.LossyMemory.Checks.no_world
#print axioms Bamdp.LossyMemory.Checks.merged'
#print axioms Bamdp.LossyMemory.Checks.Clue.forgets
