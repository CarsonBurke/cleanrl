import BamdpKeyedLead

/-!
# A critic of one size for ever: `|χ|` slots

As in `BamdpKeyedLead`: moves known, pay unknown and linear, episodes of `H + 1` acts, `Linear` asked of the critic's keys `χ`, the mean over the next place by the body's law, never from draws. By hand: `S B ζ Y N lo R Θ ε`, and `C η`; `C` must fall as `ε` grows.

**What is kept** (`Mem`): the pay's filter, and one slot for each NUMBER of a key, holding an own act or nothing. The list of `keyed_loss`, `J' / log (1 + κ)` long, isn't needed.
* **The write** (`takes`). An own act's key is put as a sum of the slots' keys. If no part is larger than `C`, nothing is written. If one is, the act takes the slot it has the largest part of; the others are left alone, and the act let go stays spanned (`kept_spanned`, `review/untilwrong/UntilWrongOnePass.lean`). An empty slot has a key of its own, of length `η`, and reads nought.
* **The critic** (`after`). When an episode begins the slots are read anew, with 0, 1, 2, … acts left in turn, by what is told TODAY of the places after them. A spanned key is told by its parts, one that isn't is told the most there is. That is all the doubt: spanned or not. No matrix of doubts, no `v'`.
* **The loss** (`slots_loss`). For the pay as in `keyed_loss`. For the critic `2 R H`, two episodes, each time a slot is taken, and that is at most `|χ| log (√B' / η) / log C` times in any life (`takes_size`, `size_le`): each time the slots span `C` times as much. No place is counted, and no number of acts left.
* **`ε` is paid at every act**, `2 (|χ| C + 1) ε`; `η Θ ≤ ε` is asked, so where keys read exactly `ε` is still the agent's to choose, and may be tiny.

**Can a memory of KEYS AND TARGETS do it, with nothing read again?** Not settled.
* The size isn't what stands in the way: `|χ|` keys are one matrix.
* **One that keeps a target as a NUMBER must meet acts again** (`must_meet_again`). Two bodies, read exactly by the same keys, the same to it until news comes at one act. The news lowers another act's worth in one body and not in the other. It must do that other act again: a quarter, once, in the one; if it doesn't, a quarter an episode in the other. This is about a choice made blind to the moves; one who knows them loses nothing in either (`knows`). Slots pay nothing there, as they hold WHERE an act leads.
* **It doesn't touch a write that keeps the next key**, as KTD's does, along the key less the next one: that one has the two apart from the first time each act is done (`next_tells`). What such a state can't follow is a change of the best act at the next place, as the mean it keeps is of the old one (by hand).
* Where targets are numbers, doubt must be given back at news, and that is paid each time. I found no body where this costs more than about `R H` for each key in all, the order of `slots_loss`: a target falls by `R H` at most. I also have no bound for such a memory: news makes targets fall, doubt given back makes them rise again one act earlier, and the only proof I see multiplies by `|χ|` at each act of depth. NO world is shown where every such memory fails.

**Work an act.** `|A| |χ|²` for the parts of all acts on offer, `|χ|²` to mend the inverse of the slots' keys, which is one erase-and-write along a key. Reading anew: `|χ|` backups an act, spread over an episode, with `|A|` keys read at each next place. Kept: `d² + d`, `|χ|` acts, `|χ|²` for the inverse, `|χ| (H + 1)` weights if they are stored.
* By hand, NOT proved: it can run with the same work at each act, one number of acts left for all slots at once, so that a critic is made in the course of one episode and used in the next. A slot taken should then cost three episodes for two.
* Fewer slots won't do in general (by hand): with one key for each place and act, an act no slot holds is told only what it was worth once.

**Sizes**, over `R N`, `R = 2`, `S = B = B' = 1`, `ζ = 0`, exact keys, `H = 1000`, `|χ| = d`, `Θ = R H √d`, best `v θ ε η`, `C = 1000`. Computed, not proved.

  | | `Y` | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `d = 64`: `10⁶` | `10⁷` | `10⁸` |
  |---|---|---|---|---|---|---|---|
  | `slots_loss` | 0.1 | 0.16 | 0.026 | 0.005 | 0.86 | 0.14 | 0.03 |
  | | 1 | 0.30 | 0.08 | 0.03 | 1.2 | 0.33 | 0.11 |
  | of it the critic's | | 0.07 | 0.008 | 0.001 | 0.48 | 0.05 | 0.006 |
  | `keyed_loss` | 0.1 | 0.30 | 0.05 | 0.011 | 1.7 | 0.28 | 0.06 |
  | | 1 | 0.75 | 0.19 | 0.06 | 3.6 | 0.90 | 0.27 |

  Slots: 10 and 64. The list of `keyed_loss`: up to 700 and 4300. `C = 1000` is for exact keys. At `ε = 1e-4`, `Y = 0.1`, 10 keys, the best `C` is 31, 8, 3 and the bound 0.22, 0.044, 0.011, while `C = 1000` gives nothing. `ε` is an error in one act's pay on a function of size `R H`, so only keys that are all but exact are covered.

What it does not say.
* The slots are read again. It isn't one write an act with nothing else.
* The law of moves is read only at the slots' acts (`only_slots`). What they lead to must be known, as all moves are here, and its next places finitely many or their mean closed.
* `Linear` is much to ask; `ε` is paid at every act.
* Upper bounds, in the mean, in episodes. One life isn't covered. Nothing shows the factor 2 is needed.

Not new in kind. Spanning acts exchanged when a part is too large: Awerbuch, Kleinberg 2004. A small set of acts that all else is read from, with known or asked moves: Lattimore, Szepesvari, Weisz 2020; Yin, Hao, Abbasi-Yadkori, Lazic, Szepesvari 2022. All from memory.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OnePass
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)
open KeyedLead (Linear round_sum Follow nats')

/-! ### A critic held for an episode, whose word may break -/

section Any
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

/-- `KeyedLead.Ends`, but that `near` is asked only while the episode isn't broken: once the nats since it began make up `log (1 + R H / a)`, the whole of it is given up, and nothing more is asked. -/
structure Ends (W : World Q O) (left : G → ℕ) (H N : ℕ) (write : M → G → A → ℝ → M) (tell : M → G → A → ℝ) (g₀ : G) (μ₀ : M) (F : M → Prop) (gone : M → M → ℝ) (up y : G × M × M → ℝ) (room : ℕ → M → ℝ) (bad : ℕ → G × M × M → ℝ) (lo R t a : ℝ) : Prop where
  start : F μ₀
  range : ∀ μ g, (left g + 1) * lo ≤ top (tell μ) g ∧ top (tell μ) g ≤ (left g + 1) * (lo + R)
  begins : ∀ μ g, left g + 1 = H → F μ → plan Q W.r H g ≤ top (tell μ) g
  near : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → F h.2.2 → a * (Real.exp (up h) - 1) < R * H → excess Q left W.r (tell h.2.2) h.1 (act tell n h) ≤ t + a * y h
  self : ∀ μ, gone μ μ = 0
  gone_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ gone h.2.2 h.2.1
  ups : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → gone h.2.2 (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) = up h
  grows : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → Real.exp (gone h.2.2 h.2.1) + y h ≤ Real.exp (up h)
  y_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ y h
  spends : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → up h + room n (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) ≤ gone h.2.2 h.2.1 + room (n + 1) h.2.1
  room_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ room n h.2.1
  bad_nn : ∀ n h, 0 ≤ bad n h
  fails : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → ¬F h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (act tell n h) o * bad n ((life W write (begun left)).next h (act tell n h) o) ≤ bad (n + 1) h

/-- **Any such agent**, behind any other: `t` an act, and two episodes for each `log (1 + R H / a)` nats. The steps are those of `KeyedLead.Breaks.loss`. -/
theorem Ends.loss {write : M → G → A → ℝ → M} {tell : M → G → A → ℝ} {g₀ : G} {μ₀ : M} {F : M → Prop} {gone : M → M → ℝ} {up y : G × M × M → ℝ} {room : ℕ → M → ℝ} {bad : ℕ → G × M × M → ℝ} {lo R t a' : ℝ} {N m : ℕ}
    (T : Ends W left H N write tell g₀ μ₀ F gone up y room bad lo R t a') (K : Clock Q H left) (hR : 0 < R) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (ht : 0 ≤ t) (ha' : 0 < a') (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W write (begun left)) (act tell) N (g₀, μ₀, μ₀) ≤ N * t + 2 * (R * H / Real.log (1 + R * H / a')) * room N μ₀ + 2 * (R * H) * (m * bad N (g₀, μ₀, μ₀)) := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have H1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  set π : ℕ → G × M × M → A := act tell with hπ
  set l := life W write (begun left) with hl
  set x₁ : G × M × M := (g₀, μ₀, μ₀) with hx₁
  set Kk := R * H with hKk
  have K0 : 0 < Kk := by positivity
  set miss : M → G → ℝ := fun μ _ => if F μ then 0 else Kk with hmiss
  -- a plan is within what acts can pay
  have pl : ∀ n g, plan Q W.r n g ≤ n * (lo + R) := fun n => by
    induction n with
    | zero => intro g; simp [plan]
    | succ n ih =>
      intro g
      refine sup'_le univ_nonempty _ fun a _ => ?_
      have h1 : ∑ x, Q.c g a x * plan Q W.r n (Q.go g a x) ≤ ∑ x, Q.c g a x * (n * (lo + R)) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _) (Q.nn _ _ _)
      rw [← sum_mul, Q.one, one_mul] at h1
      push_cast; linarith [hhi g a]
  have hm : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ top (tell ν) g + miss ν g := fun ν g hg => by
    by_cases hf : F ν
    · simp only [hmiss, ite_eq_left hf]; linarith [T.begins ν g hg hf]
    · simp only [hmiss, ite_eq_right hf]
      have h1 := (T.range ν g).1
      have h2 : (left g : ℝ) + 1 = H := by exact_mod_cast hg
      rw [h2] at h1; linarith [pl H g]
  have main := owed K (W := W) (write := write) (hold := begun left) (tell := tell) (miss := miss) hm (m := m) (μ₀ := μ₀) h0 C σ hx
  rw [← hN] at main
  refine main.trans ?_
  rw [show miss μ₀ g₀ = 0 from ite_eq_left T.start, zero_add]
  set cost : ℕ → G × M × M → ℝ := fun n h => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write (begun left) left tell miss n h (act tell n h) with hcost
  set U := Kk / Real.log (1 + Kk / a') with hU
  have lg0 : 0 < Real.log (1 + Kk / a') := Real.log_pos (lt_add_of_pos_right _ (by positivity))
  have U0 : 0 ≤ U := div_nonneg K0.le lg0.le
  have cx : ∀ L, 0 ≤ L → min Kk (a' * (Real.exp L - 1)) ≤ U * L := fun L hL => cut_exp hL ha' K0
  set e : ℕ → G × M × M → ℝ := fun n h => 2 * Kk * bad n h with he
  have e0 : ∀ n h, 0 ≤ e n h := fun n h => mul_nonneg (by positivity) (T.bad_nn n h)
  set sl : G × M × M → ℝ := fun h => top (tell h.2.2) h.1 - (left h.1 + 1) * lo with hsl
  have slK : ∀ h, sl h ≤ Kk := fun h => by
    have h1 := (T.range h.2.2 h.1).2
    have h2 : (left h.1 : ℝ) + 1 ≤ H := by exact_mod_cast K.lt h.1
    have h3 := mul_le_mul_of_nonneg_right h2 hR.le
    simp only [hsl, hKk]; linarith
  have key : ∀ n (m : ℕ) h, Some l N x₁ n h → n = m * H + left h.1 + 1 →
      toll l π cost n h ≤ sl h + n * t + 2 * U * room n h.2.1 + m * e n h ∧
      (F h.2.2 → a' * (Real.exp (gone h.2.2 h.2.1) - 1) < Kk → toll l π cost n h + a' * (Real.exp (gone h.2.2 h.2.1) - 1) ≤ n * t + 2 * U * (gone h.2.2 h.2.1 + room n h.2.1) + m * e n h) := by
    intro n
    induction n with
    | zero => intro m h _ h1; omega
    | succ n ih =>
      intro m h hh h1
      set a := π n h with ha
      set next := fun o => l.next h a o with hnext
      set μ' := fun o => write h.2.1 h.1 a (W.pay h.1 a o) with hμ'
      set x := excess Q left W.r (tell h.2.2) h.1 a with hxd
      set g := gone h.2.2 h.2.1 with hg
      set g' := up h with hg'
      have g0 : 0 ≤ g := T.gone_nn _ _ hh
      have eg0 : 0 ≤ Real.exp g - 1 := by linarith [Real.one_le_exp g0]
      have gr : Real.exp g + y h ≤ Real.exp g' := T.grows n h hh
      have y0 := T.y_nn n h hh
      have gg : g ≤ g' := Real.exp_le_exp.1 (by linarith)
      have et : toll l π cost (n + 1) h = x + turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) := rfl
      have em : ∑ o, W.p h.1 a o * e n (next o) ≤ e (n + 1) h := by
        have e1 : ∑ o, W.p h.1 a o * e n (next o) = 2 * Kk * ∑ o, W.p h.1 a o * bad n (next o) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [he]; ring
        rw [e1]; exact mul_le_mul_of_nonneg_left (T.fair n h hh) (by positivity)
      have n1 : ∀ o, (next o).2.1 = μ' o := fun _ => rfl
      have n2 : ∀ o, (next o).1 = W.come h.1 a o := fun _ => rfl
      have some : ∀ o, 0 < W.p h.1 a o → Some l N x₁ n (next o) := fun o ho => hh.next trivial ho
      have m0 : (0 : ℝ) ≤ m := m.cast_nonneg
      have rg : ∀ o, 2 * U * (g' + room n (μ' o)) ≤ 2 * U * (g + room (n + 1) h.2.1) := fun o => mul_le_mul_of_nonneg_left (T.spends n h o hh) (by positivity)
      have rm : ∀ o, 2 * U * room n (μ' o) ≤ 2 * U * room (n + 1) h.2.1 := fun o => mul_le_mul_of_nonneg_left (by linarith [T.spends n h o hh]) (by positivity)
      have nt := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) ht
      have avg : ∀ {f : O → ℝ} {c : ℝ}, (∀ o, 0 < W.p h.1 a o → f o ≤ c + m * e n (next o)) → ∑ o, W.p h.1 a o * f o ≤ c + m * e (n + 1) h := fun {f c} hg => by
        have h2 : ∑ o, W.p h.1 a o * f o ≤ ∑ o, W.p h.1 a o * (c + m * e n (next o)) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (hg o e) e.le
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul, mul_left_comm _ (m : ℝ), ← mul_sum] at h2
        linarith [mul_le_mul_of_nonneg_left em m0]
      -- the act that breaks
      have brk : Kk ≤ a' * (Real.exp g' - 1) → 2 * Kk ≤ 2 * U * g' := fun hc => by
        have := cx g' (g0.trans gg); rw [min_eq_left hc] at this; linarith
      have nr : F h.2.2 → a' * (Real.exp g' - 1) < Kk → x + a' * (Real.exp g - 1) ≤ t + a' * (Real.exp g' - 1) := fun hf hc => by
        have h2 : x ≤ t + a' * y h := T.near n h hh hf hc
        linarith [mul_le_mul_of_nonneg_left gr ha'.le]
      rcases Nat.eq_zero_or_pos (left h.1) with hl' | hl'
      · set after : O → ℝ := fun o => (if n = 0 then 0 else miss (μ' o) (W.come h.1 a o)) + toll l π cost n (next o) with hafter
        have ea : turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) = ∑ o, W.p h.1 a o * after o := by
          have eb : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = μ' o := fun o => ite_eq_left hl'
          rw [turn, ite_eq_left hl']
          simp only [eb, hafter, mul_add, sum_add_distrib]
          split_ifs <;> simp
        have tail : ∀ o, 0 < W.p h.1 a o → after o ≤ n * t + 2 * U * room n (μ' o) + m * e n (next o) := fun o ho => by
          simp only [hafter]
          have rm0 := mul_nonneg (by positivity : 0 ≤ 2 * U) (T.room_nn n _ (some o ho))
          rcases m with _ | m
          · have : n = 0 := by omega
            subst this
            simp only [ite_true, toll, Nat.cast_zero, zero_mul, zero_add, add_zero]
            exact rm0
          · have hmH : (m + 1) * H = m * H + H := Nat.succ_mul m H
            rw [ite_eq_right (by omega : n ≠ 0)]
            have k' := (come_left K ho).2 hl'
            have e4 : (next o).2.2 = μ' o := ite_eq_left hl'
            have h2 := ih m (next o) (some o ho) (by rw [n2]; omega)
            rw [n1, e4, T.self] at h2
            push_cast
            by_cases hf : F (μ' o)
            · have h3 := h2.2 hf (by simpa using K0)
              simp only [hmiss, ite_eq_left hf]
              rw [Real.exp_zero, sub_self, mul_zero, add_zero, zero_add] at h3
              linarith only [h3, e0 n (next o)]
            · have h3 := h2.1
              have h4 : 2 * Kk ≤ e n (next o) := le_mul_of_one_le_right (by linarith) (T.fails n _ (some o ho) hf)
              simp only [hmiss, ite_eq_right hf]
              linarith [slK (next o)]
        have xs : x ≤ sl h := by
          rw [hxd, excess, ite_eq_left hl', add_zero]
          simp only [hsl, hl', Nat.cast_zero, zero_add, one_mul]
          linarith [le_top (tell h.2.2) h.1 a, hlo h.1 a]
        rw [et, add_assoc, ea]
        push_cast
        constructor
        · have h2 := avg (f := after) (c := n * t + 2 * U * room (n + 1) h.2.1) fun o ho => by linarith [tail o ho, rm o]
          linarith
        · intro hFν hle
          have h2 := avg (f := after) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - 2 * U * g') fun o ho => by linarith [tail o ho, rg o]
          rcases lt_or_ge (a' * (Real.exp g' - 1)) Kk with hc | hc
          · have h3 := nr hFν hc
            have h4 := cx g' (g0.trans gg)
            rw [min_eq_right hc.le] at h4
            have h6 := mul_nonneg U0 (g0.trans gg)
            linarith
          · linarith [brk hc, slK h]
      · have hold : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = h.2.2 := fun o => ite_eq_right hl'.ne'
        have e4 : ∀ o, (next o).2.2 = h.2.2 := hold
        have t0 : turn W write (begun left) left tell miss n h a = 0 := by
          rw [turn, ite_eq_right hl'.ne']; simp only [hold, sub_self, mul_zero, sum_const_zero]
        have kk : ∀ o, 0 < W.p h.1 a o → (left (next o).1 : ℝ) + 1 = left h.1 := fun o ho => by rw [n2]; exact_mod_cast (come_left K ho).1 hl'
        have hn : ∀ o, 0 < W.p h.1 a o → n = m * H + left (next o).1 + 1 := fun o ho => by have := (come_left K ho).1 hl'; rw [n2]; omega
        have xs : x + ∑ o, W.p h.1 a o * sl (next o) ≤ sl h := by
          have h2 : ∑ o, W.p h.1 a o * sl (next o) = ∑ o, W.p h.1 a o * top (tell h.2.2) (W.come h.1 a o) - left h.1 * lo := by
            have h3 : ∀ o, W.p h.1 a o * sl (next o) = W.p h.1 a o * top (tell h.2.2) (W.come h.1 a o) - W.p h.1 a o * (left h.1 * lo) := fun o => by
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e]; ring
              · simp only [hsl]; rw [kk o e, e4, n2]; ring
            rw [sum_congr rfl fun o _ => h3 o, sum_sub_distrib, ← sum_mul, W.one, one_mul]
          rw [h2, W.moves]
          simp only [hsl, hxd, excess, ite_eq_right hl'.ne']
          linarith [le_top (tell h.2.2) h.1 a, hlo h.1 a]
        rw [et, t0, add_zero]
        push_cast
        constructor
        · have h2 := avg (f := fun o => toll l π cost n (next o) - sl (next o)) (c := n * t + 2 * U * room (n + 1) h.2.1) fun o ho => by
            have h3 := (ih m (next o) (some o ho) (hn o ho)).1
            rw [n1] at h3; linarith [rm o]
          simp only [mul_sub, sum_sub_distrib] at h2
          linarith
        · intro hFν hle
          rcases lt_or_ge (a' * (Real.exp g' - 1)) Kk with hc | hc
          · have h2 := avg (f := fun o => toll l π cost n (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - a' * (Real.exp g' - 1)) fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).2
              have e5 : gone h.2.2 (μ' o) = g' := T.ups n h o hh
              rw [e4, n1, e5] at h3
              linarith [h3 hFν hc, rg o]
            linarith [nr hFν hc]
          · have h2 := avg (f := fun o => toll l π cost n (next o) - sl (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - 2 * U * g') fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).1
              rw [n1] at h3; linarith [rg o]
            simp only [mul_sub, sum_sub_distrib] at h2
            linarith [brk hc, slK h]
  have h2 := (key N m x₁ .start (by rw [hN]; exact (Nat.succ_mul m H).trans (by rw [add_assoc]; exact congrArg _ h0.symm))).2 T.start (by simp only [hx₁]; rw [T.self]; simpa using K0)
  simp only [hx₁, T.self, Real.exp_zero, sub_self, mul_zero, add_zero, zero_add, he] at h2
  linarith
end Any

/-! ### `|χ|` slots -/

section Slots
variable {P A X Y : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A] {j : Type*} [Fintype j] [DecidableEq j]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {χ : P → A → j → ℝ} {C η ε lo R Θ B' : ℝ}

/-- The keys of the slots, one for each number of a key. A slot that holds no act yet has a short key of its own. -/
noncomputable def slots (η : ℝ) (χ : P → A → j → ℝ) (Z : j → Option (P × A)) : Matrix j j ℝ := Matrix.of fun i => match Z i with | none => Pi.single i η | some e => χ e.1 e.2

/-- A key by the slots' keys. -/
noncomputable def parts (η : ℝ) (χ : P → A → j → ℝ) (Z : j → Option (P × A)) (f : j → ℝ) : j → ℝ := f ᵥ* (slots η χ Z)⁻¹

/-- It is spanned: no part of it is larger than `C`. -/
def Spanned (C η : ℝ) (χ : P → A → j → ℝ) (Z : j → Option (P × A)) (f : j → ℝ) : Prop := ∀ i, |parts η χ Z f i| ≤ C

open Classical in
/-- **The write**: an own act that isn't spanned takes the slot it has the largest part of. All else is left alone. -/
noncomputable def takes (C η : ℝ) (χ : P → A → j → ℝ) (Z : j → Option (P × A)) (x : P) (a : A) : j → Option (P × A) :=
  if h : ∃ i, C < |parts η χ Z (χ x a) i| ∧ ∀ k, |parts η χ Z (χ x a) k| ≤ |parts η χ Z (χ x a) i| then Function.update Z h.choose (some (x, a)) else Z

/-- What the slots read, by what follows their acts; an empty one reads nought. -/
noncomputable def held (t : P → A → ℝ) (Z : j → Option (P × A)) (i : j) : ℝ := match Z i with | none => 0 | some e => t e.1 e.2

open Classical in
/-- **The critic**: with `l + 1` acts left after this one, what follows the slots' acts TODAY, by the parts of the key, and `ε` for each. A key that isn't spanned is told the most there is. -/
noncomputable def after (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (C η ε lo R : ℝ) (Z : j → Option (P × A)) (u : P × Fin (H + 1) → A → ℝ) : ℕ → P → A → ℝ
  | 0, _, _ => 0
  | l + 1, x, a => if Spanned C η χ Z (χ x a) then
      cut ((l + 1) * lo) ((l + 1) * R) (parts η χ Z (χ x a) ⬝ᵥ held (ahead Q₀ (top fun x a => u (x, Fin.ofNat (H + 1) l) a + after Q₀ H χ C η ε lo R Z u l x a)) Z + (Fintype.card j * C + 1) * ε)
    else (l + 1) * (lo + R)

noncomputable def told (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (C η ε lo R : ℝ) (Z : j → Option (P × A)) (u : P × Fin (H + 1) → A → ℝ) (l : ℕ) (x : P) (a : A) : ℝ := u (x, Fin.ofNat (H + 1) l) a + after Q₀ H χ C η ε lo R Z u l x a

/-- What is told of an act where the agent is. -/
noncomputable def tells (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (C η ε lo R : ℝ) (Z : j → Option (P × A)) (u : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) (a : A) : ℝ := u g a + after Q₀ H χ C η ε lo R Z u g.2.val g.1 a

/-- How much the slots span. -/
noncomputable def size (η : ℝ) (χ : P → A → j → ℝ) (Z : j → Option (P × A)) : ℝ := Real.log |(slots η χ Z).det|

variable {Z : j → Option (P × A)} {u : P × Fin (H + 1) → A → ℝ}

lemma parts_eq (hZ : (slots η χ Z).det ≠ 0) (f : j → ℝ) : parts η χ Z f ᵥ* slots η χ Z = f := by
  rw [parts, Matrix.vecMul_vecMul, Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hZ), Matrix.vecMul_one]

/-- An act that takes a slot makes the slots span `C` times as much. -/
lemma takes_size (hC : 1 < C) (hZ : (slots η χ Z).det ≠ 0) (x : P) (a : A) : (slots η χ (takes C η χ Z x a)).det ≠ 0 ∧ (Spanned C η χ Z (χ x a) ∧ takes C η χ Z x a = Z ∨ size η χ Z + Real.log C ≤ size η χ (takes C η χ Z x a)) := by
  by_cases h : ∃ i, C < |parts η χ Z (χ x a) i| ∧ ∀ k, |parts η χ Z (χ x a) k| ≤ |parts η χ Z (χ x a) i|
  · have e : takes C η χ Z x a = Function.update Z h.choose (some (x, a)) := dite_eq_left h
    set i := h.choose
    have hi : C < |parts η χ Z (χ x a) i| := h.choose_spec.1
    have e2 : slots η χ (takes C η χ Z x a) = (slots η χ Z).updateRow i (∑ k, parts η χ Z (χ x a) k • slots η χ Z k) := by
      have e3 : ∑ k, parts η χ Z (χ x a) k • slots η χ Z k = χ x a := by
        rw [← Matrix.vecMul_eq_sum]; exact parts_eq hZ _
      rw [e, e3]; ext i' k'
      by_cases hk : i' = i
      · subst hk; simp [slots, Matrix.updateRow_self]
      · simp [slots, Matrix.updateRow_ne hk, Function.update_of_ne hk]
    have e4 : (slots η χ (takes C η χ Z x a)).det = parts η χ Z (χ x a) i * (slots η χ Z).det := by rw [e2, Matrix.det_updateRow_sum, smul_eq_mul]
    have c0 : 0 < |parts η χ Z (χ x a) i| := by linarith
    refine ⟨by rw [e4]; exact mul_ne_zero (abs_pos.1 c0) hZ, .inr ?_⟩
    rw [size, size, e4, abs_mul, Real.log_mul c0.ne' (abs_pos.2 hZ).ne']
    linarith [Real.log_le_log (by linarith) hi.le]
  · have e : takes C η χ Z x a = Z := dite_eq_right h
    rw [e]; refine ⟨hZ, .inl ⟨fun i => not_lt.1 fun hi => ?_, rfl⟩⟩
    have : Nonempty j := ⟨i⟩
    obtain ⟨m, hm⟩ := Finite.exists_max fun k => |parts η χ Z (χ x a) k|
    exact h ⟨m, hi.trans_le (hm i), hm⟩

/-- There is an end to it. -/
lemma size_le [Nonempty j] (hB : ∀ x a, χ x a ⬝ᵥ χ x a ≤ B') (hη : η ^ 2 ≤ B') (hZ : (slots η χ Z).det ≠ 0) : size η χ Z ≤ Fintype.card j * Real.log √B' := by
  set M := slots η χ Z with hM
  have hd : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  have hP : (M * Mᵀ).PosDef := by
    have := Matrix.PosDef.mul_conjTranspose_self M (Matrix.vecMul_injective_iff_isUnit.2 ((Matrix.isUnit_iff_isUnit_det M).2 (isUnit_iff_ne_zero.2 hZ)))
    simpa using this
  have h1 := Gaussian.logdet_le_trace hP
  have h2 : (M * Mᵀ).trace ≤ Fintype.card j * B' := by
    rw [Matrix.trace]
    calc _ ≤ ∑ _i : j, B' := sum_le_sum fun i _ => by
          have : (M * Mᵀ).diag i = M i ⬝ᵥ M i := rfl
          rw [this]
          have : M i = match Z i with | none => Pi.single i η | some e => χ e.1 e.2 := rfl
          rw [this]
          rcases Z i with _ | e
          · simp only [single_dotProduct, Pi.single_eq_same]; linarith [sq η]
          · exact hB _ _
      _ = _ := by simp
  have h3 : 0 < (M * Mᵀ).trace := hP.trace_pos
  have hB0 : 0 ≤ B' := (sq_nonneg η).trans hη
  have h4 : Real.log ((M * Mᵀ).trace / Fintype.card j) ≤ Real.log B' := Real.log_le_log (by positivity) (by rw [div_le_iff₀ hd]; linarith)
  rw [Matrix.det_mul, Matrix.det_transpose, ← abs_mul_abs_self, Real.log_mul (abs_pos.2 hZ).ne' (abs_pos.2 hZ).ne'] at h1
  rw [Real.log_sqrt hB0, size]
  have := mul_le_mul_of_nonneg_left h4 hd.le
  linarith

/-- With all slots empty. -/
lemma size_start (hη : 0 < η) : (slots η χ (fun _ => none)).det ≠ 0 ∧ size η χ (fun _ => none) = Fintype.card j * Real.log η := by
  have e : slots η χ (fun _ => none) = Matrix.diagonal fun _ => η := by
    ext i k; simp only [slots, Matrix.of_apply, Matrix.diagonal_apply, Pi.single_apply]; simp only [eq_comm]
  have e2 : (slots η χ (fun _ => none)).det = η ^ Fintype.card j := by rw [e, Matrix.det_diagonal]; simp
  exact ⟨by rw [e2]; positivity, by rw [size, e2, abs_of_pos (by positivity), Real.log_pow]⟩

lemma told_range (hR : 0 ≤ R) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (l : ℕ) (x : P) : ((l : ℝ) + 1) * lo ≤ top (told Q₀ H χ C η ε lo R Z u l) x ∧ top (told Q₀ H χ C η ε lo R Z u l) x ≤ (l + 1) * (lo + R) := by
  have h : ∀ a, (l : ℝ) * lo ≤ after Q₀ H χ C η ε lo R Z u l x a ∧ after Q₀ H χ C η ε lo R Z u l x a ≤ l * (lo + R) := fun a => by
    rcases l with _ | l
    · simp [after]
    · rw [after]; push_cast
      split_ifs
      · exact ⟨cut_low _ _ _, (cut_top (by positivity) _).trans (by linarith)⟩
      · exact ⟨mul_le_mul_of_nonneg_left (by linarith) (by positivity), le_rfl⟩
  constructor
  · refine le_trans ?_ (le_top _ x (Classical.arbitrary A))
    unfold told; linarith [(h (Classical.arbitrary A)).1, (hu (x, Fin.ofNat (H + 1) l) (Classical.arbitrary A)).1]
  · refine sup'_le univ_nonempty _ fun a _ => ?_
    unfold told; linarith [(h a).2, (hu (x, Fin.ofNat (H + 1) l) a).2]

/-- **Over one act**: never too little is told of what follows; of a spanned key too much by `ε` for each part. -/
lemma after_near (hR : 0 ≤ R) (hC : 0 ≤ C) (hη : 0 ≤ η) (hη' : η * Θ ≤ ε) (hΘ : 0 ≤ Θ) (hL : Linear Q₀ χ H lo R Θ ε) (hZ : (slots η χ Z).det ≠ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {l : ℕ} (hl : l + 1 ≤ H) (x : P) (a : A) :
    ahead Q₀ (top (told Q₀ H χ C η ε lo R Z u l)) x a ≤ after Q₀ H χ C η ε lo R Z u (l + 1) x a ∧
    (Spanned C η χ Z (χ x a) → after Q₀ H χ C η ε lo R Z u (l + 1) x a - ahead Q₀ (top (told Q₀ H χ C η ε lo R Z u l)) x a ≤ 2 * ((Fintype.card j * C + 1) * ε)) := by
  set V := top (told Q₀ H χ C η ε lo R Z u l) with hV
  have r := told_range (Q₀ := Q₀) (χ := χ) (C := C) (η := η) (ε := ε) (Z := Z) hR hu l
  obtain ⟨θ, t1, t2⟩ := hL (l + 1) hl V (by push_cast; exact r)
  have hε : 0 ≤ ε := (abs_nonneg _).trans (t2 x a)
  have b1 := ahead_mono (Q := Q₀) (fun x => (r x).1) x a
  have b2 := ahead_mono (Q := Q₀) (fun x => (r x).2) x a
  rw [ahead_const] at b1 b2
  classical
  have e : after Q₀ H χ C η ε lo R Z u (l + 1) x a = if Spanned C η χ Z (χ x a) then cut ((l + 1) * lo) ((l + 1) * R) (parts η χ Z (χ x a) ⬝ᵥ held (ahead Q₀ V) Z + (Fintype.card j * C + 1) * ε) else (l + 1) * (lo + R) := by rw [after]; congr 1
  by_cases hs : Spanned C η χ Z (χ x a)
  · rw [e, ite_eq_left hs]
    -- a slot is off by `ε`
    have off : ∀ i, |held (ahead Q₀ V) Z i - slots η χ Z i ⬝ᵥ θ| ≤ ε := fun i => by
      have : slots η χ Z i = match Z i with | none => Pi.single i η | some e => χ e.1 e.2 := rfl
      rw [this, held]
      rcases Z i with _ | e
      · simp only [single_dotProduct, zero_sub, abs_neg]
        have h5 : θ i ^ 2 ≤ Θ ^ 2 := le_trans (by rw [sq]; exact single_le_sum (f := fun i => θ i * θ i) (fun i _ => mul_self_nonneg _) (mem_univ i)) t1
        rw [abs_mul, abs_of_nonneg hη]
        exact (mul_le_mul_of_nonneg_left (abs_le_of_sq_le_sq h5 hΘ) hη).trans hη'
      · exact t2 _ _
    have h3 : |parts η χ Z (χ x a) ⬝ᵥ held (ahead Q₀ V) Z - χ x a ⬝ᵥ θ| ≤ Fintype.card j * C * ε := by
      have h4 : χ x a ⬝ᵥ θ = parts η χ Z (χ x a) ⬝ᵥ (slots η χ Z *ᵥ θ) := by rw [Matrix.dotProduct_mulVec, parts_eq hZ]
      rw [h4, ← dotProduct_sub, dotProduct]
      refine (abs_sum_le_sum_abs _ _).trans ?_
      calc _ ≤ ∑ _i : j, C * ε := sum_le_sum fun i _ => by rw [abs_mul]; exact mul_le_mul (hs i) (off i) (abs_nonneg _) hC
        _ = _ := by simp; ring
    have h4 := abs_le.1 h3
    have h5 := abs_le.1 (t2 x a)
    exact ⟨le_cut (by linarith) (by linarith), fun _ => cut_sub b1 (by linarith) (by positivity)⟩
  · rw [e, ite_eq_right hs]
    exact ⟨by linarith, fun h => absurd h hs⟩

lemma tells_top (g : P × Fin (H + 1)) : top (tells Q₀ H χ C η ε lo R Z u) g = top (told Q₀ H χ C η ε lo R Z u g.2.val) g.1 := by
  have : tells Q₀ H χ C η ε lo R Z u g = told Q₀ H χ C η ε lo R Z u g.2.val g.1 := by
    funext a; unfold tells told; congr 2; exact Prod.ext rfl (Fin.ext (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt g.2.isLt]))
  unfold top; rw [this]

/-- **Never below the best plan**, while the hope of the pay isn't. -/
lemma over_plan (hR : 0 ≤ R) (hC : 0 ≤ C) (hη : 0 ≤ η) (hη' : η * Θ ≤ ε) (hΘ : 0 ≤ Θ) (hL : Linear Q₀ χ H lo R Θ ε) (hZ : (slots η χ Z).det ≠ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {r : P × Fin (H + 1) → A → ℝ} (hr : ∀ g a, r g a ≤ u g a) :
    ∀ l (i : Fin (H + 1)) (x : P), i.val = l → plan (rounds Q₀ H s b h0 h1) r (l + 1) (x, i) ≤ top (tells Q₀ H χ C η ε lo R Z u) (x, i)
  | 0, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    simp only [plan, mul_zero, sum_const_zero, add_zero, tells, hi, after]; exact hr _ _
  | l + 1, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    rw [round_sum (plan (rounds Q₀ H s b h0 h1) r (l + 1)) hi]
    have hl : l + 1 ≤ H := by omega
    have h2 := ahead_mono (Q := Q₀) (f := fun y => plan (rounds Q₀ H s b h0 h1) r (l + 1) (y, Fin.ofNat (H + 1) l)) (f' := top (told Q₀ H χ C η ε lo R Z u l)) (fun y => by
      have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
      have := over_plan hR hC hη hη' hΘ hL hZ hu hr l (Fin.ofNat (H + 1) l) y e
      rwa [tells_top, e] at this) x a
    simp only [tells, hi]
    linarith [hr (x, i) a, (after_near hR hC hη hη' hΘ hL hZ hu hl x a).1]

/-- What is told too much of a spanned act, over one act. -/
lemma tells_excess (hR : 0 ≤ R) (hC : 0 ≤ C) (hη : 0 ≤ η) (hη' : η * Θ ≤ ε) (hΘ : 0 ≤ Θ) (hε : 0 ≤ ε) (hL : Linear Q₀ χ H lo R Θ ε) (hZ : (slots η χ Z).det ≠ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (r : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) (a : A) (hs : Spanned C η χ Z (χ g.1 a)) :
    excess (rounds Q₀ H s b h0 h1) (fun g => g.2.val) r (tells Q₀ H χ C η ε lo R Z u) g a ≤ (u g a - r g a) + 2 * ((Fintype.card j * C + 1) * ε) := by
  obtain ⟨x, i⟩ := g
  have p0 : 0 ≤ 2 * ((Fintype.card j * C + 1) * ε) := by positivity
  rcases hi : i.val with _ | l
  · simp only [excess, hi, ite_true, tells, after]; linarith
  · have hl : l + 1 ≤ H := by omega
    have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
    rw [excess, ite_eq_right (by simp only [hi]; omega), round_sum (top (tells Q₀ H χ C η ε lo R Z u)) hi]
    simp only [tells_top, e, tells, hi]
    linarith [(after_near hR hC hη hη' hΘ hL hZ hu hl x a).2 hs]
end Slots

/-! ### The agent -/

section Agent
variable {P A X Y O : Type*} [Fintype X] [Fintype Y] [Fintype O] [Fintype A] [Nonempty A] {j k : Type*} [Fintype j] [DecidableEq j] [Fintype k] [DecidableEq k]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {W : World (rounds Q₀ H s b h0 h1) O}
variable {χ : P → A → j → ℝ} {φ : P × Fin (H + 1) → A → k → ℝ} {w : k → ℝ} {v ζ Y' S E C η ε B B' Θ lo R θ : ℝ} {N m : ℕ} {g₀ : P × Fin (H + 1)}

/-- What is kept, of one size for ever: the filter of the pay, and `|χ|` slots, each with an own act or empty. -/
abbrev Mem (P A j k : Type*) := (Matrix k k ℝ × (k → ℝ)) × (j → Option (P × A))

/-- An act's write: the pay to the filter, the act to a slot if its key isn't spanned. -/
noncomputable def writes (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v C η : ℝ) (μ : Mem P A j k) (g : P × Fin (H + 1)) (a : A) (y : ℝ) : Mem P A j k := ((filter φ v 0 0 0 0).write μ.1 g a y, takes C η χ μ.2 g.1 a)

/-- What it is told: the filter's hope, and the critic of that hope, by the slots read anew. -/
noncomputable def hears (Q₀ : Map P A X) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (ζ E C η ε lo R : ℝ) (μ : Mem P A j k) : P × Fin (H + 1) → A → ℝ := tells Q₀ H χ C η ε lo R μ.2 ((filter φ 0 ζ E lo R).hope μ.1)

/-- **The agent's life.** The critic is read anew when an episode begins. -/
noncomputable abbrev slotted (W : World (rounds Q₀ H s b h0 h1) O) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v C η : ℝ) := life W (writes φ χ v C η) (begun fun g => g.2.val)

/-- What holds all along: the slots span more and more, by `C` at a time. -/
lemma slotted_inv (hv : 0 < v) (hC : 1 < C) (hη : 0 < η) {n h} (hh : Some (slotted W φ χ v C η) N (g₀, ((1, 0), fun _ => none), ((1, 0), fun _ => none)) n h) :
    Follow h.2.2.1.1 h.2.1.1.1 ∧ (slots η χ h.2.2.2).det ≠ 0 ∧ (slots η χ h.2.1.2).det ≠ 0 ∧ (h.2.1.2 = h.2.2.2 ∨ size η χ h.2.2.2 + Real.log C ≤ size η χ h.2.1.2) := by
  have lC := Real.log_pos hC
  induction hh with
  | start => exact ⟨.self .one, (size_start hη).1, (size_start hη).1, .inl rfl⟩
  | @next n h a o hh _ _ ih =>
    obtain ⟨i1, i2, i3, i4⟩ := ih
    obtain ⟨t1, t2⟩ := takes_size hC i3 h.1.1 a
    have f1 := i1.step hv (φ h.1 a)
    by_cases e : h.1.2.val = 0
    · have e1 : (slotted W φ χ v C η).next h a o = (W.come h.1 a o, writes φ χ v C η h.2.1 h.1 a (W.pay h.1 a o), writes φ χ v C η h.2.1 h.1 a (W.pay h.1 a o)) := by
        simp only [slotted, life, begun, ite_eq_left e]
      rw [e1]; exact ⟨.self f1.pos', t1, t1, .inl rfl⟩
    · have e1 : (slotted W φ χ v C η).next h a o = (W.come h.1 a o, writes φ χ v C η h.2.1 h.1 a (W.pay h.1 a o), h.2.2) := by
        simp only [slotted, life, begun, ite_eq_right e]
      rw [e1]
      refine ⟨f1, i2, t1, ?_⟩
      change takes C η χ h.2.1.2 h.1.1 a = h.2.2.2 ∨ _ ≤ size η χ (takes C η χ h.2.1.2 h.1.1 a)
      rcases t2 with ⟨-, t2⟩ | t2
      · rw [t2]; exact i4
      · rcases i4 with i4 | i4
        · rw [i4] at t2 ⊢; exact .inr t2
        · exact .inr (by linarith)

/-- **`|χ|` own acts are enough.** For the pay, two episodes for each `log (1 + R H θ / (v E))` nats, as with the long list. For the critic two episodes, `2 R H`, each time an act takes a slot, and that is at most `|χ| log (√B' / η) / log C` times in any life, whatever the number of places. -/
theorem slots_loss [Nonempty j] [Nonempty k] (hv : 0 < v) (hY : 0 < Y') (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hCC : 1 < C) (hη : 0 < η)
    (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y') (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hE : E = reach k ζ Y' S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hL : Linear Q₀ χ H lo R Θ ε) (hε : 0 ≤ ε) (hΘ : 0 ≤ Θ) (hη' : η * Θ ≤ ε) (hB' : ∀ x a, χ x a ⬝ᵥ χ x a ≤ B') (hηB : η ^ 2 ≤ B')
    (hN : N = (m + 1) * (H + 1)) (h0' : g₀.2.val + 1 = H + 1) {H' : Type*} {L : Life H' A O} {b' : H' → P × Fin (H + 1)} (Ov : Over W L b') (σ : ℕ → H' → A) {x₀ : H'} (hx : b' x₀ = g₀) :
    earn L σ N x₀ - earn (slotted W φ χ v C η) (act (hears Q₀ φ χ ζ E C η ε lo R)) N (g₀, ((1, 0), fun _ => none), ((1, 0), fun _ => none)) ≤
      N * (θ + 2 * ζ + 2 * ((Fintype.card j * C + 1) * ε)) + 2 * (R * (H + 1 : ℕ) / Real.log (1 + R * (H + 1 : ℕ) / (v * E / θ))) * nats k B v N
        + 2 * (R * (H + 1 : ℕ)) * (Fintype.card j * Real.log (√B' / η) / Real.log C) + 2 * R := by
  classical
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB00 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB00 N
  have lC := Real.log_pos hCC
  have hC0 : 0 ≤ C := by linarith
  have hSE : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hSE
  set tell : Mem P A j k → P × Fin (H + 1) → A → ℝ := hears Q₀ φ χ ζ E C η ε lo R with htell
  set π : ℕ → (P × Fin (H + 1)) × Mem P A j k × Mem P A j k → A := act tell with hπ
  set l := slotted W φ χ v C η with hl
  set μ₀ : Mem P A j k := ((1, 0), fun _ => none) with hμ₀
  set x₁ : (P × Fin (H + 1)) × Mem P A j k × Mem P A j k := (g₀, μ₀, μ₀) with hx₁
  have K : Clock (rounds Q₀ H s b h0 h1) (H + 1) (fun g => g.2.val) := rounds_clock Q₀ H s b h0 h1
  set hope := fun μ : Mem P A j k => (filter φ 0 ζ E lo R).hope μ.1 with hhope
  have rng : ∀ μ g a, lo ≤ hope μ g a ∧ hope μ g a ≤ lo + R := fun μ g a => ⟨cut_low _ _ _, cut_top hR.le _⟩
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1.1) (fun _ h => h.2.1.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.1.2) • _ = h.2.1.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y' S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : (P × Fin (H + 1)) × Mem P A j k × Mem P A j k) => h.2.1.1.1) (fun _ h => h.2.1.1.2) w ζ Y' S v N with hst
  have inv : ∀ {n h}, Some l N x₁ n h → _ := fun hh => slotted_inv hv hCC hη hh
  set F : Mem P A j k → Prop := fun μ => (μ.1.1.PosDef ∧ Belief.energy μ.1.1 μ.1.2 w ≤ E) ∧ (slots η χ μ.2).det ≠ 0 with hF
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.1.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.1.2) (Real.sqrt_nonneg _))
  have high : ∀ μ, F μ → ∀ g a, W.r g a ≤ hope μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  -- twice a root, by a rate
  have amgm : ∀ {c e z : ℝ}, 0 < c → 0 ≤ e → 0 ≤ z → 2 * (√e * √z) ≤ e / c + c * z := fun {c e z} hc he hz => by
    have h1 := sq_nonneg (√e - c * √z)
    have h2 := Real.sq_sqrt he
    have h3 := Real.sq_sqrt hz
    rw [show e / c + c * z = (e + c ^ 2 * z) / c by field_simp, le_div_iff₀ hc]
    have h4 : (√e - c * √z) ^ 2 = √e ^ 2 - 2 * c * (√e * √z) + c ^ 2 * √z ^ 2 := by ring
    rw [h4, h2, h3] at h1; linarith
  have a0 : 0 < v * E / θ := by positivity
  -- an act that takes a slot is worth a whole episode's nats
  have q0 : 0 < R * (H + 1 : ℕ) / (v * E / θ) := by positivity
  set ω := Real.log (1 + R * (H + 1 : ℕ) / (v * E / θ)) with hω
  have ω0 : 0 < ω := Real.log_pos (by linarith)
  have eω : v * E / θ * (Real.exp ω - 1) = R * (H + 1 : ℕ) := by rw [hω, Real.exp_log (by linarith)]; field_simp; ring
  set gone : Mem P A j k → Mem P A j k → ℝ := fun ν μ => nats' ν.1.1 μ.1.1 + ω / Real.log C * (size η χ μ.2 - size η χ ν.2) with hgone
  have worth_ω : ∀ {x y : ℝ}, x + Real.log C ≤ y → ω ≤ ω / Real.log C * (y - x) := fun {x y} h => by
    rw [div_mul_eq_mul_div, le_div_iff₀ lC]; exact mul_le_mul_of_nonneg_left (by linarith) ω0.le
  have grown : ∀ {n h}, Some l N x₁ n h → 0 ≤ ω / Real.log C * (size η χ h.2.1.2 - size η χ h.2.2.2) := fun hh => by
    rcases (inv hh).2.2.2 with e | e
    · rw [e, sub_self, mul_zero]
    · exact ω0.le.trans (worth_ω e)
  set y : (P × Fin (H + 1)) × Mem P A j k × Mem P A j k → ℝ := fun h => φ h.1 (π 0 h) ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 (π 0 h) / v with hy
  set room : ℕ → Mem P A j k → ℝ := fun n μ => Gaussian.room v B n μ.1.1 + ω / Real.log C * (Fintype.card j * Real.log √B' - size η χ μ.2) with hroom
  set bad : ℕ → (P × Fin (H + 1)) × Mem P A j k × Mem P A j k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have T : Ends W (fun g => g.2.val) (H + 1) N (writes φ χ v C η) tell g₀ μ₀ F gone (fun h => gone h.2.2 (writes φ χ v C η h.2.1 h.1 (π 0 h) 0)) y room bad lo R (θ + 2 * ζ + 2 * ((Fintype.card j * C + 1) * ε)) (v * E / θ) :=
    { start := ⟨⟨.one, by simp only [hμ₀, Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩, (size_start hη).1⟩
      range := fun μ g => by rw [htell]; unfold hears; rw [tells_top]; exact told_range hR.le (rng μ) _ _
      begins := fun μ g hg hμ => by
        obtain ⟨x, i⟩ := g
        exact over_plan (s := s) (b := b) (h0 := h0) (h1 := h1) hR.le hC0 hη.le hη' hΘ hL hμ.2 (rng μ) (high μ hμ) H i x (by simpa using hg)
      near := fun n h hh hμ hlt => by
        obtain ⟨i1, i2, i3, i4⟩ := inv hh
        set a := π 0 h with ha
        -- no slot was taken since the episode began, nor by this act
        have up : gone h.2.2 (writes φ χ v C η h.2.1 h.1 a 0) < ω := by
          rw [← eω] at hlt
          exact Real.exp_lt_exp.1 (by linarith [lt_of_mul_lt_mul_left hlt a0.le])
        have n1 := (i1.step hv (φ h.1 a)).nn
        have up' : ω / Real.log C * (size η χ (takes C η χ h.2.1.2 h.1.1 a) - size η χ h.2.2.2) < ω := by
          have e : gone h.2.2 (writes φ χ v C η h.2.1 h.1 a 0) = nats' h.2.2.1.1 (Belief.stepP v (φ h.1 a) h.2.1.1.1) + ω / Real.log C * (size η χ (takes C η χ h.2.1.2 h.1.1 a) - size η χ h.2.2.2) := rfl
          rw [e] at up; linarith
        have sp : Spanned C η χ h.2.2.2 (χ h.1.1 a) := by
          rcases (takes_size hCC i3 h.1.1 a).2 with ⟨t1, t2⟩ | t2
          · rcases i4 with e | e
            · rw [← e]; exact t1
            · rw [t2] at up'; exact absurd up' (not_lt.2 (worth_ω e))
          · refine absurd up' (not_lt.2 (worth_ω ?_))
            rcases i4 with e | e
            · rw [← e]; exact t2
            · linarith
        have e1 := tells_excess (s := s) (b := b) (h0 := h0) (h1 := h1) hR.le hC0 hη.le hη' hΘ hε hL hμ.2 (rng h.2.2) W.r h.1 a sp
        refine le_trans e1 ?_
        set z := φ h.1 a ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 a with hz
        have z0 : 0 ≤ z := Gaussian.form_nonneg hμ.1.1 _
        have h1 := (abs_le.1 (two _ hμ h.1 a)).2
        have h2 := (abs_le.1 (hr' h.1 a)).1
        have h3 := amgm (c := E / θ) (by positivity) hE0.le z0
        rw [show E / (E / θ) = θ by field_simp] at h3
        have h4 : v * E / θ * y h = E / θ * z := by change v * E / θ * (z / v) = _; field_simp
        rw [h4]
        rw [dotProduct_sub] at h1
        have h5 : hope h.2.2 h.1 a - W.r h.1 a ≤ θ + 2 * ζ + E / θ * z := cut_sub (hlo _ _) (by linarith) (by positivity)
        change hope h.2.2 h.1 a - W.r h.1 a + _ ≤ _
        linarith
      self := fun μ => by simp [hgone, nats']
      gone_nn := fun n h hh => add_nonneg (inv hh).1.nn (grown hh)
      ups := fun n h o _ => rfl
      grows := fun n h hh => by
        obtain ⟨i1, i2, i3, i4⟩ := inv hh
        have g1 := i1.grows hv (φ h.1 (π 0 h))
        have g2 : ω / Real.log C * (size η χ h.2.1.2 - size η χ h.2.2.2) ≤ ω / Real.log C * (size η χ (takes C η χ h.2.1.2 h.1.1 (π 0 h)) - size η χ h.2.2.2) := by
          refine mul_le_mul_of_nonneg_left ?_ (div_pos ω0 lC).le
          rcases (takes_size hCC i3 h.1.1 (π 0 h)).2 with ⟨-, t2⟩ | t2
          · rw [t2]
          · linarith
        have g3 := grown hh
        have p1 : 0 ≤ y h := div_nonneg (Gaussian.form_nonneg i1.pos _) hv.le
        change Real.exp (_ + _) + y h ≤ Real.exp (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + ω / Real.log C * (size η χ (takes C η χ h.2.1.2 h.1.1 (π 0 h)) - size η χ h.2.2.2))
        rw [Real.exp_add, Real.exp_add]
        have x1 := Real.one_le_exp g3
        refine le_trans ?_ (mul_le_mul g1 (Real.exp_le_exp.2 g2) (by positivity) (by positivity))
        have := mul_nonneg p1 (sub_nonneg.2 x1)
        linarith
      y_nn := fun n h hh => div_nonneg (Gaussian.form_nonneg (inv hh).1.pos _) hv.le
      spends := fun n h o hh => by
        obtain ⟨i1, -, -, -⟩ := inv hh
        have r1 := Gaussian.room_step hv (hB h.1 (π 0 h)) i1.pos' n
        have d1 := Gaussian.logdet_step (φ := φ h.1 (π 0 h)) hv i1.pos'
        change (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + ω / Real.log C * (size η χ (takes C η χ h.2.1.2 h.1.1 (π 0 h)) - size η χ h.2.2.2)) + (Gaussian.room v B n (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + ω / Real.log C * (Fintype.card j * Real.log √B' - size η χ (takes C η χ h.2.1.2 h.1.1 (π 0 h)))) ≤ (nats' h.2.2.1.1 h.2.1.1.1 + ω / Real.log C * (size η χ h.2.1.2 - size η χ h.2.2.2)) + (Gaussian.room v B (n + 1) h.2.1.1.1 + ω / Real.log C * (Fintype.card j * Real.log √B' - size η χ h.2.1.2))
        unfold nats'; linarith
      room_nn := fun n h hh => add_nonneg (Gaussian.room_nonneg hv hB00 (inv hh).1.pos' n) (mul_nonneg (div_pos ω0 lC).le (sub_nonneg.2 (size_le hB' hηB (inv hh).2.2.1)))
      bad_nn := fun n h => by simp only [hbad]; positivity
      fails := fun n h hh hn => by
        have hP := (inv hh).1.pos'
        have h1 : E < Belief.energy h.2.1.1.1 h.2.1.1.2 w := not_le.1 fun hle => hn ⟨⟨hP, hle⟩, (inv hh).2.2.1⟩
        have h2 := Mm.nats_le hv hB00 Rd.key hh
        have h3 : 4 * Y' ^ 2 / v * st n h = Belief.energy h.2.1.1.1 h.2.1.1.2 w - S ^ 2 + (Y' + ζ) ^ 2 / v * Real.log h.2.1.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
          rw [hst, stake, ← mul_assoc, show 4 * Y' ^ 2 / v * (v / (4 * Y' ^ 2)) = 1 by field_simp, one_mul]
        have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y' + ζ) ^ 2 / v)
        have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
        have h6 : E = S ^ 2 + (Y' + ζ) ^ 2 / v * nats k B v N + 4 * Y' ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
        have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y' ^ 2 / v * Real.log N ≤ 4 * Y' ^ 2 / v * st n h) (by positivity)
        have h8 := Real.exp_le_exp.2 h7
        rw [Real.exp_log hN'] at h8
        simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
      fair := fun n h hh => by
        have h1 := stake_step Mm hv hY hζ Rd hh (act tell n h)
        have e1 : ∑ o, W.p h.1 (act tell n h) o * bad n (l.next h (act tell n h) o) = 1 / N * ∑ o, W.p h.1 (act tell n h) o * Real.exp (st n (l.next h (act tell n h) o)) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hbad]; ring
        exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity)) }
  have main := T.loss K hR hlo hhi (by positivity) a0 hN h0' Ov σ hx
  refine main.trans ?_
  have r1 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at r1
  have r2 : room N μ₀ ≤ nats k B v N + ω * (Fintype.card j * Real.log (√B' / η) / Real.log C) := by
    have hBp : 0 < √B' := Real.sqrt_pos.2 (lt_of_lt_of_le (by positivity) hηB)
    have e : room N μ₀ = Gaussian.room v B N (1 : Matrix k k ℝ) + ω / Real.log C * (Fintype.card j * Real.log √B' - Fintype.card j * Real.log η) := by
      simp only [hroom, hμ₀]; rw [(size_start hη).2]
    rw [e, Real.log_div hBp.ne' hη.ne']
    refine add_le_add r1 (le_of_eq (by ring))
  have U0 : 0 ≤ 2 * (R * (H + 1 : ℕ) / ω) := by positivity
  have r3 := mul_le_mul_of_nonneg_left r2 U0
  have r4 : 2 * (R * (H + 1 : ℕ) / ω) * (nats k B v N + ω * (Fintype.card j * Real.log (√B' / η) / Real.log C)) = 2 * (R * (H + 1 : ℕ) / ω) * nats k B v N + 2 * (R * (H + 1 : ℕ)) * (Fintype.card j * Real.log (√B' / η) / Real.log C) := by
    rw [mul_add]; congr 1; field_simp
  have h4 : 2 * (R * (H + 1 : ℕ)) * (m * bad N x₁) ≤ 2 * R := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, hμ₀, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    have h6 : (m : ℝ) * (H + 1 : ℕ) ≤ N := by rw [hN]; push_cast; nlinarith
    calc 2 * (R * (H + 1 : ℕ)) * (m * bad N x₁) ≤ 2 * (R * (H + 1 : ℕ)) * (m * (1 / N * 1)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (by positivity)) m.cast_nonneg) (by positivity)
      _ = 2 * R * (m * (H + 1 : ℕ) / N) := by ring
      _ ≤ 2 * R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) (by positivity)
      _ = _ := mul_one _
  rw [r4] at r3
  exact (add_le_add (add_le_add le_rfl r3) h4).trans (le_of_eq (by rw [add_assoc (_ * _) (_ * _) (_ * _)]))
end Agent

/-! ### What a memory of keys and targets can't know -/

section Twins

/-- The door, or a room; from a room any act leads to the door. At the door the first act leads to the first room, the third to the third; the second leads to the second room, or in the TWIN by even chances to the first or the third. -/
noncomputable def twin (t : Bool) : Map (Option (Fin 3)) (Fin 3) Bool where
  c _ _ _ := 1 / 2
  go g a x := if g = none then some (if a = 1 ∧ t then (if x then 0 else 2) else a) else none
  nn _ _ _ := by norm_num
  one _ _ := by simp

/-- One set of keys for both: the second act shares its key with the first. -/
def keys (g : Option (Fin 3)) (a : Fin 3) : Fin 4 → ℝ := if g = none then ![![1, 0, 0, 0], ![1, 1, 0, 0], ![0, 0, 1, 0]] a else ![0, 0, 0, 1]

/-- What the rooms are told to be worth, when the first is hoped to pay `y`. The second pays a half. -/
noncomputable def rooms (y : ℝ) : Option (Fin 3) → ℝ | none => 0 | some i => ![y, 1 / 2, 0] i

/-- What an act at the door is worth, once the first room is known to pay nothing. The third act pays a quarter at the door. -/
noncomputable def worth' (t : Bool) (a : Fin 3) : ℝ := (if a = 2 then 1 / 4 else 0) + ahead (twin t) (rooms 0) none a

/-- An agent that keeps ALL it did and was told at the door, act and target, and does by it what it likes. What it lacks of the best act, over `n` more episodes. -/
noncomputable def lacks (t : Bool) (σ : List (Fin 3 × ℝ) → Fin 3) : ℕ → List (Fin 3 × ℝ) → ℝ
  | 0, _ => 0
  | n + 1, h => (top (fun _ : Unit => worth' t) () - worth' t (σ h)) + lacks t σ n ((σ h, ahead (twin t) (rooms 0) none (σ h)) :: h)

lemma worths (t : Bool) (a : Fin 3) : worth' t a = if a = 2 then 1 / 4 else if a = 1 ∧ t = false then 1 / 2 else 0 := by
  cases t <;> fin_cases a <;> simp [worth', ahead, twin, rooms]

lemma tops (t : Bool) : top (fun _ : Unit => worth' t) () = if t then 1 / 4 else 1 / 2 := by
  refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans (le_of_eq ?_) (le_top _ () (if t then 2 else 1)))
  · simp only [worths]; cases t <;> fin_cases a <;> norm_num
  · rw [worths]; cases t <;> simp

/-- **Keys and targets don't say what a change of one means for another.** Two bodies, both read exactly by the SAME keys. While the first room is hoped to pay 1, every act's target is the same in both (first two lines). Then the room is known to pay nothing, and the targets differ at the second act alone. So any memory of keys and targets, of ANY size, is the same in both until it does that act again: if it does, it loses a quarter in the twin; if it never does, a quarter at every episode in the other. Read anew, by where the act leads, it is known at once and nothing is lost. -/
theorem must_meet_again {H : ℕ} {R : ℝ} (hR : 0 ≤ R) (σ : List (Fin 3 × ℝ) → Fin 3) (n : ℕ) (h : List (Fin 3 × ℝ)) :
    (∀ t, Linear (twin t) keys H 0 R (2 * (H * R)) 0) ∧ (∀ a, ahead (twin true) (rooms 1) none a = ahead (twin false) (rooms 1) none a) ∧
      (1 / 4 ≤ lacks true σ n h ∨ (n : ℝ) / 4 ≤ lacks false σ n h) := by
  refine ⟨fun t l hl f hf => ?_, fun a => by fin_cases a <;> simp [ahead, twin, rooms], ?_⟩
  · have hf' : ∀ x, |f x| ≤ H * R := fun x => by
      have h1 := hf x
      rw [mul_zero, zero_add] at h1
      rw [abs_of_nonneg h1.1]; exact h1.2.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hl) hR)
    have hd : ∀ x, 0 ≤ f x ∧ f x ≤ H * R := fun x => ⟨by simpa using (hf x).1, (le_abs_self _).trans (hf' x)⟩
    set c := if t then (f (some 0) + f (some 2)) / 2 else f (some 1) with hc
    have c0 : 0 ≤ c ∧ c ≤ H * R := by
      rw [hc]; split_ifs
      · constructor <;> linarith [hd (some 0), hd (some 2)]
      · exact hd _
    refine ⟨![f (some 0), c - f (some 0), f (some 2), f none], ?_, fun x a => ?_⟩
    · have q : ∀ x : ℝ, -(H * R) ≤ x → x ≤ H * R → x * x ≤ (H * R) ^ 2 := fun x h1 h2 => by rw [← sq]; exact sq_le_sq' h1 h2
      have p : 0 ≤ (H : ℝ) * R := by positivity
      have q1 := q (f (some 0)) (by linarith [hd (some 0)]) (hd _).2
      have q2 := q (c - f (some 0)) (by linarith [hd (some 0)]) (by linarith [hd (some 0)])
      have q3 := q (f (some 2)) (by linarith [hd (some 2)]) (hd _).2
      have q4 := q (f none) (by linarith [hd none]) (hd _).2
      simp only [dotProduct, Fin.sum_univ_four, Matrix.cons_val]
      nlinarith
    · refine le_of_eq (abs_eq_zero.2 (sub_eq_zero.2 ?_))
      rcases x with _ | i
      · cases t <;> fin_cases a <;> simp [ahead, twin, keys, hc, dotProduct, Fin.sum_univ_four]; ring
      · simp [ahead, twin, keys, dotProduct, Fin.sum_univ_four]
  · have nn : ∀ t n h, 0 ≤ lacks t σ n h := fun t n => by
      induction n with
      | zero => intro h; exact le_rfl
      | succ n ih => intro h; exact add_nonneg (sub_nonneg.2 (le_top (fun _ : Unit => worth' t) () _)) (ih _)
    have same : ∀ a : Fin 3, a ≠ 1 → ahead (twin true) (rooms 0) none a = ahead (twin false) (rooms 0) none a := fun a ha => by
      fin_cases a <;> simp_all [ahead, twin, rooms]
    induction n generalizing h with
    | zero => right; simp [lacks]
    | succ n ih =>
      by_cases ha : σ h = 1
      · left
        have h1 : top (fun _ : Unit => worth' true) () - worth' true (σ h) = 1 / 4 := by rw [tops, worths, ha]; norm_num
        rw [lacks, h1]; linarith [nn true n ((σ h, ahead (twin true) (rooms 0) none (σ h)) :: h)]
      · have h1 : 1 / 4 ≤ top (fun _ : Unit => worth' false) () - worth' false (σ h) := by
          rw [tops, worths]
          by_cases h2 : σ h = 2
          · simp [h2]; norm_num
          · simp [ha, h2]; norm_num
        rcases ih ((σ h, ahead (twin true) (rooms 0) none (σ h)) :: h) with h2 | h2
        · left; rw [lacks]; linarith [sub_nonneg.2 (le_top (fun _ : Unit => worth' true) () (σ h))]
        · right; rw [lacks, ← same _ ha]; push_cast; linarith
end Twins

end OnePass
end Bamdp

#print axioms Bamdp.OnePass.Ends.loss
#print axioms Bamdp.OnePass.takes_size
#print axioms Bamdp.OnePass.size_le
#print axioms Bamdp.OnePass.after_near
#print axioms Bamdp.OnePass.slots_loss
#print axioms Bamdp.OnePass.must_meet_again
