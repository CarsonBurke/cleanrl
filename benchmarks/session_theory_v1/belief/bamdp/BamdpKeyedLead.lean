import BamdpKeptLead

/-!
# A critic in shared keys, with its own doubt

Moves known, pay unknown and linear, episodes of `H` acts (`H + 1` for `keyed`). The mean over the next place is by the body's law, never from draws. All by hand: `S B ζ Y N lo R Θ ε H v v' κ`, and `B'` with `ε > 0`.

**Shared keys** (`keyed`, `keyed_loss`). What follows an act is read by a key `χ` of the body's place and the act, with the critic's own doubt on top. No `min` with the critic's own old value. A key nothing listed touches has all its doubt (`unmet`); that is the high start, set through `Θ`, and `after` cuts what is told at the most acts can pay.
* **The write.** An own act whose key is new is put on a list. When an episode begins the critic is made anew from the list, with 0, 1, 2, … acts left in turn: each listed place is read with what is told TODAY of the places after it. So nothing it holds is old, and what it has wrong is `Θ` and `ε` alone (`est_near`).
* **The loss.** With `J` the nats of the pay's keys and `J'` of the critic's: two episodes, `2 R H`, for each `log (1 + R H θ / (v E))` nats of `J + J'`, and a little an act. So `R H` times about `|χ| log`, NOT once more for each number of acts left, and no `√N` from the critic. Places aren't counted, but with `ε = 0` there are at most `|χ| |X|` next places (`few_next`, `review/untilwrong/UntilWrongKeyed.lean`). There too: with `ε = 0` two episodes a key, once, and at most `|χ|` acts listed (`spanned_loss`).
* **Why not `H` times worse**: the keys don't read how many acts are left, so one list and one matrix serve all of them. With keys for each number of acts left it would be `R H² |χ| log` (by hand).
* **The list is short** (`few_listed`): `J' / log (1 + κ)` own places at most, in any life.
* **`ε` is paid at EVERY act.** `2 ε` itself, and more through the doubt that must cover it, `2 √(E' κ v')` with `E' = Θ² + (J' / log (1 + κ)) ε² / v'`: together at least `2 ε (1 + √(κ J' / log (1 + κ)))`, about `50 ε` at the sizes below, and `H` times that an episode. I know no write that avoids an `H ε`.
* **The doubt sits on the act that leads there** (`on_the_act`): no act is told less than it pays and leads to, also where its pay is known and the next place was never come to. So `unread` (`review/untilwrong/UntilWrongKept2.lean`) can't befall it. The doubt goes when the act is listed; from then on it is the reading anew that brings the news, not the doubt.
* It holds what is asked of the keys: `Linear`, for whatever may be told of the next places. One key for each place and act has it, `ε = 0` (`own_keys`).

**Which write** (`Fails`: a door, three rooms, two keys, all known, no chance).
* **Told once and never again: too high for ever** (`told_once`). A room was hoped to pay 1 when its key was written, and pays 0. All is lost.
* **Too high isn't safe where keys are shared** (`low_by_mix`): one key too high by `e` makes another too LOW by `e`, with no doubt left to say so.
* **Set right at the own key only: too low elsewhere for ever** (`replaced`). The usual critic's step, along the own key to today's target. It takes the act that shares the key from `1 / 2`, which was right, to `-1 / 2`; that act isn't done again, so isn't mended. This is the plain write that goes below the truth and stays.
* **All listed keys read anew: right** (`anew`, and `keyed_loss` for all bodies).
* One write along the filter's gain is right in this room (`one_write`). In another, no write by the own act's error is, whatever its gain, where the mean is told (`own_error`). Both in `UntilWrongKeyed.lean`.
* Fading: NOT settled. In this small world it comes right, if the prior fades too (by hand). It gives doubt back also where nothing changed, and I have no bound.

**A number for each place, written back along the episode just lived** (`lives`, `back_along`, `one_sweep`). One backup for each act, as in `KeptLead.one_backup`, but all at the episode's end and from the last place to the first, with the hopes the places were met with. The critic begins at the most.
* The sum over places, once, is now `R ∑ (1 - ρ g) (left g + 1)`. `ρ g` is the least chance to come to `g` from the place before, whatever is done there. So 1 where no act matters and the way is sure: a corridor is paid once, at its mouth. 0 at a place that is chosen: nothing is gained in the bound, though with exits the agent gains (computed: 3760 to 340). `1 / n` where chance alone picks among `n`.
* So not less in general. Computed, all known: `m` corridors of `H` acts, own place against written back, `m = 8, H = 40`: 3120 and 156. `m` rooms at each number of acts left, every act free to go to any of the next: 3120 and 2750; and with `m = 4`, `H = 10, 20, 40`: 72, 294, 1190, so it goes as `H²`. There it is the places and not the order of writing.
* This is a sweep over the episode's own places only. With shared keys it isn't enough: the other listed keys would stay as told before, `low_by_mix`.

**Work.** `keyed`: when an episode begins, for each listed place and each number of acts left one backup: `|A|` keys read at each next place. So about as many backups an act as the list is long, where `one_backup` has one. Kept: the pay's `d² + d`, and the list. The matrix of the critic is made from the list. Where places that span the keys are known beforehand, a sweep over `|χ|` of them does it with no `J'` at all.

**Sizes**, over `R N`, `R = 2`, `S = B = 1`, `ζ = ε = 0`, 1000 acts an episode, `|χ| = d`, `Θ = R H √d`, best `v v' θ`, `κ = 1`. Computed, not proved.

  | | `Y` | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `d = 64`: `10⁶` | `10⁷` | `10⁸` |
  |---|---|---|---|---|---|---|---|
  | `keyed_loss` | 0.1 | 0.30 | 0.05 | 0.011 | 1.7 | 0.28 | 0.06 |
  | | 1 | 0.75 | 0.19 | 0.06 | 3.6 | 0.90 | 0.27 |
  | its list, at most | 0.1 | 600 | 660 | 730 | 3900 | 4100 | 4300 |
  | `one_backup`, WITHOUT its sum over places | 0.1 | 0.02 | 0.007 | 0.003 | 0.08 | 0.03 | 0.012 |
  | | 1 | 0.14 | 0.06 | 0.02 | 0.46 | 0.21 | 0.08 |
  | that sum, for EACH place a number of acts left has | | 0.5 | 0.05 | 0.005 | 0.5 | 0.05 | 0.005 |
  | `episodes`, planned once an episode over all places | 0.1 | 0.05 | 0.011 | 0.003 | 0.22 | 0.05 | 0.014 |
  | | 1 | 0.15 | 0.05 | 0.018 | 0.53 | 0.20 | 0.07 |

  The best `v'` is about `1e-13`, near what a float can hold beside 1. `J'` has `log (1 / v')` in it: most of the loss at `10⁶`.

What it does not say.
* NOT written at the own place only: all listed own places are read again, once an episode.
* `Linear` is very much to ask. With sure moves to more places than keys, `ε ≥ H R / 2` (`apart`); bodies that have it draw each next place from a few fixed laws (`draws_linear`). Fixed keys that aren't a body's own have an `ε`, and it is paid at every act.
* The next places of an act must be finitely many, or their mean closed.
* Upper bounds, in the mean, in episodes. One life isn't covered. That the factor 2 is needed, or `log (1 / v')`, isn't shown.
* Critics or doubts for moves that aren't known are out.

Not new in kind. Least squares over all that was met, read anew each episode with today's critic and a doubt on top: Jin, Yang, Wang, Jordan 2020, there from draws. Doubt charged only where it is new, news carried back along the lived way: known too. All from memory.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace KeyedLead
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)

/-! ### A critic held for an episode, whose word may break -/

section Any
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

/-- **What is asked of a critic and its memory**, as in `Episodes.Fits`, but that the WHOLE of what an episode is told to be worth is within `R` an act (`range`), and one act may be told too much of by any of that. `near` allows a little that grows with what was learned since the episode began, `b`. `up`: the nats since then, after this act. -/
structure Breaks (W : World Q O) (left : G → ℕ) (H N : ℕ) (write : M → G → A → ℝ → M) (tell : M → G → A → ℝ) (g₀ : G) (μ₀ : M) (F : M → Prop) (gone : M → M → ℝ) (up y : G × M × M → ℝ) (room : ℕ → M → ℝ) (bad : ℕ → G × M × M → ℝ) (lo R t a b : ℝ) : Prop where
  start : F μ₀
  range : ∀ μ g, (left g + 1) * lo ≤ top (tell μ) g ∧ top (tell μ) g ≤ (left g + 1) * (lo + R)
  begins : ∀ μ g, left g + 1 = H → F μ → plan Q W.r H g ≤ top (tell μ) g
  near : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → F h.2.2 → excess Q left W.r (tell h.2.2) h.1 (act tell n h) ≤ t + a * y h + b / H * (Real.exp (gone h.2.2 h.2.1) - 1)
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

/-- **Any such agent**, behind any other: `t` an act, and two episodes for each `log (1 + R H / (a + b))` nats. -/
theorem Breaks.loss {write : M → G → A → ℝ → M} {tell : M → G → A → ℝ} {g₀ : G} {μ₀ : M} {F : M → Prop} {gone : M → M → ℝ} {up y : G × M × M → ℝ} {room : ℕ → M → ℝ} {bad : ℕ → G × M × M → ℝ} {lo R t a' b' : ℝ} {N m : ℕ}
    (T : Breaks W left H N write tell g₀ μ₀ F gone up y room bad lo R t a' b') (K : Clock Q H left) (hR : 0 < R) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (ht : 0 ≤ t) (ha' : 0 < a') (hb' : 0 ≤ b') (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W write (begun left)) (act tell) N (g₀, μ₀, μ₀) ≤ N * t + 2 * (R * H / Real.log (1 + R * H / (a' + b'))) * room N μ₀ + 2 * (R * H) * (m * bad N (g₀, μ₀, μ₀)) := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have H1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  set π : ℕ → G × M × M → A := act tell with hπ
  set l := life W write (begun left) with hl
  set x₁ : G × M × M := (g₀, μ₀, μ₀) with hx₁
  set Kk := R * H with hKk
  have K0 : 0 < Kk := by positivity
  set aa := a' + b' with haa
  have aa0 : 0 < aa := by positivity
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
  set U := Kk / Real.log (1 + Kk / aa) with hU
  have lg0 : 0 < Real.log (1 + Kk / aa) := Real.log_pos (lt_add_of_pos_right _ (by positivity))
  have U0 : 0 ≤ U := div_nonneg K0.le lg0.le
  have cx : ∀ L, 0 ≤ L → min Kk (aa * (Real.exp L - 1)) ≤ U * L := fun L hL => cut_exp hL aa0 K0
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
      (F h.2.2 → aa * (Real.exp (gone h.2.2 h.2.1) - 1) ≤ Kk → toll l π cost n h + (a' + b' * ((H - (left h.1 + 1)) / H)) * (Real.exp (gone h.2.2 h.2.1) - 1) ≤ n * t + 2 * U * (gone h.2.2 h.2.1 + room n h.2.1) + m * e n h) := by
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
      have brk : Kk < aa * (Real.exp g' - 1) → 2 * Kk ≤ 2 * U * g' := fun hc => by
        have := cx g' (g0.trans gg); rw [min_eq_left hc.le] at this; linarith
      have coef : ∀ q : ℝ, 0 ≤ q → q ≤ 1 → (a' + b' * q) * (Real.exp g - 1) ≤ aa * (Real.exp g - 1) := fun q q0 q1 => mul_le_mul_of_nonneg_right (by have := mul_le_mul_of_nonneg_left q1 hb'; simp only [haa]; linarith) eg0
      have q01 : 0 ≤ ((H : ℝ) - (left h.1 + 1)) / H ∧ ((H : ℝ) - (left h.1 + 1)) / H ≤ 1 := by
        have h2 : (left h.1 : ℝ) + 1 ≤ H := by exact_mod_cast K.lt h.1
        exact ⟨div_nonneg (by linarith) hH'.le, (div_le_one hH').2 (by linarith [(left h.1).cast_nonneg (α := ℝ)])⟩
      have nr : F h.2.2 → x + (a' + b' * ((H - (left h.1 + 1)) / H)) * (Real.exp g - 1) ≤ t + (a' + b' * ((H - left h.1) / H)) * (Real.exp g' - 1) := fun hf => by
        have h2 : x ≤ t + a' * y h + b' / H * (Real.exp g - 1) := T.near n h hh hf
        have h3 := mul_le_mul_of_nonneg_left gr ha'.le
        have h4 : ((H : ℝ) - left h.1) / H = (H - (left h.1 + 1)) / H + 1 / H := by ring
        have h5 : 0 ≤ b' * (((H : ℝ) - left h.1) / H) := by rw [h4]; exact mul_nonneg hb' (add_nonneg q01.1 (by positivity))
        have h6 := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 gg) h5
        have h7 : b' / H * (Real.exp g - 1) + b' * ((H - (left h.1 + 1)) / H) * (Real.exp g - 1) = b' * (((H : ℝ) - left h.1) / H) * (Real.exp g - 1) := by rw [h4]; ring
        linarith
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
            · have h3 := h2.2 hf (by simpa using K0.le)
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
          rcases le_or_gt (aa * (Real.exp g' - 1)) Kk with hc | hc
          · have h3 := nr hFν
            have h4 := cx g' (g0.trans gg)
            rw [min_eq_right hc] at h4
            have h5 : ((H : ℝ) - left h.1) / H = 1 := by rw [hl', Nat.cast_zero, sub_zero, div_self hH'.ne']
            rw [h5, mul_one, ← haa] at h3
            have h6 := mul_nonneg U0 (g0.trans gg)
            linarith
          · linarith [brk hc, slK h, coef _ q01.1 q01.2]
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
          rcases le_or_gt (aa * (Real.exp g' - 1)) Kk with hc | hc
          · have h2 := avg (f := fun o => toll l π cost n (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - (a' + b' * ((H - left h.1) / H)) * (Real.exp g' - 1)) fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).2
              have e5 : gone h.2.2 (μ' o) = g' := T.ups n h o hh
              rw [e4, kk o ho, n1, e5] at h3
              linarith [h3 hFν hc, rg o]
            linarith [nr hFν]
          · have h2 := avg (f := fun o => toll l π cost n (next o) - sl (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - 2 * U * g') fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).1
              rw [n1] at h3; linarith [rg o]
            simp only [mul_sub, sum_sub_distrib] at h2
            linarith [brk hc, slK h, coef _ q01.1 q01.2]
  have h2 := (key N m x₁ .start (by rw [hN]; exact (Nat.succ_mul m H).trans (by rw [add_assoc]; exact congrArg _ h0.symm))).2 T.start (by simp only [hx₁]; rw [T.self]; simpa using K0.le)
  simp only [hx₁, T.self, Real.exp_zero, sub_self, mul_zero, add_zero, zero_add, he] at h2
  linarith
end Any

/-! ### One memory against a later one -/

section Follow
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P R : Matrix k k ℝ}

/-- `R` is `P` after some writes: no reading is less doubted than by the ratio of the determinants. -/
structure Follow (P R : Matrix k k ℝ) : Prop where
  pos : P.PosDef
  pos' : R.PosDef
  form : ∀ x, x ⬝ᵥ P *ᵥ x * R.det ≤ x ⬝ᵥ R *ᵥ x * P.det
  det : R.det ≤ P.det

lemma Follow.self (hP : P.PosDef) : Follow P P := ⟨hP, hP, fun _ => le_rfl, le_rfl⟩

/-- From `Episodes.kept`. -/
lemma Follow.step (F : Follow P R) (hv : 0 < v) (f : k → ℝ) : Follow P (Belief.stepP v f R) := by
  have i2 := F.pos'
  have hP' : (Belief.stepP v f R).PosDef := Belief.stepP_posDef hv i2
  have hz := Gaussian.form_nonneg i2 f
  set z := f ⬝ᵥ R *ᵥ f with hzd
  have hs : 0 < v + z := by linarith
  have hdet : (Belief.stepP v f R).det * (v + z) = R.det * v := by
    have h1 := Gaussian.logdet_step (φ := f) hv i2
    rw [← Real.log_mul hP'.det_pos.ne' (by positivity)] at h1
    have h2 := Real.log_injOn_pos (Set.mem_Ioi.2 (mul_pos hP'.det_pos (by positivity))) (Set.mem_Ioi.2 i2.det_pos) h1
    rw [← h2, hzd]; have : v + f ⬝ᵥ R *ᵥ f ≠ 0 := hs.ne'
    field_simp
  have hstep : ∀ x, x ⬝ᵥ R *ᵥ x * v ≤ x ⬝ᵥ Belief.stepP v f R *ᵥ x * (v + z) := fun x => by
    have h1 := Gaussian.form_sq_le i2 f x
    rw [step_form i2, sub_mul, show (v + f ⬝ᵥ R *ᵥ f)⁻¹ * (f ⬝ᵥ R *ᵥ x) ^ 2 * (v + z) = (f ⬝ᵥ R *ᵥ x) ^ 2 by
      rw [hzd]; have : v + f ⬝ᵥ R *ᵥ f ≠ 0 := hs.ne'
      field_simp]
    rw [← hzd] at h1; linarith
  refine ⟨F.pos, hP', fun x => ?_, ?_⟩
  · refine le_of_mul_le_mul_right ?_ hs
    calc x ⬝ᵥ P *ᵥ x * (Belief.stepP v f R).det * (v + z) = x ⬝ᵥ P *ᵥ x * R.det * v := by rw [mul_assoc, hdet]; ring
      _ ≤ x ⬝ᵥ R *ᵥ x * P.det * v := mul_le_mul_of_nonneg_right (F.form x) hv.le
      _ = x ⬝ᵥ R *ᵥ x * v * P.det := by ring
      _ ≤ x ⬝ᵥ Belief.stepP v f R *ᵥ x * (v + z) * P.det := mul_le_mul_of_nonneg_right (hstep x) F.pos.det_pos.le
      _ = _ := by ring
  · have h1 : (Belief.stepP v f R).det * v ≤ R.det * v := by rw [← hdet]; exact mul_le_mul_of_nonneg_left (by linarith) hP'.det_pos.le
    exact (le_of_mul_le_mul_right h1 hv).trans F.det

/-- The nats between them. -/
noncomputable def nats' (P R : Matrix k k ℝ) : ℝ := Real.log P.det - Real.log R.det

lemma Follow.nn (F : Follow P R) : 0 ≤ nats' P R := sub_nonneg.2 (Real.log_le_log F.pos'.det_pos F.det)

lemma Follow.le (F : Follow P R) (x : k → ℝ) : x ⬝ᵥ P *ᵥ x ≤ Real.exp (nats' P R) * (x ⬝ᵥ R *ᵥ x) := by
  rw [nats', Real.exp_sub, Real.exp_log F.pos.det_pos, Real.exp_log F.pos'.det_pos, div_mul_eq_mul_div, le_div_iff₀ F.pos'.det_pos]
  linarith [F.form x]

/-- What a write tells, on top of what was told since `P`. -/
lemma Follow.grows (F : Follow P R) (hv : 0 < v) (f : k → ℝ) : Real.exp (nats' P R) + f ⬝ᵥ P *ᵥ f / v ≤ Real.exp (nats' P (Belief.stepP v f R)) := by
  have z0 : 0 ≤ f ⬝ᵥ R *ᵥ f := Gaussian.form_nonneg F.pos' f
  have ld : Real.log (Belief.stepP v f R).det + Real.log (1 + f ⬝ᵥ R *ᵥ f / v) = Real.log R.det := Gaussian.logdet_step (φ := f) hv F.pos'
  rw [show nats' P (Belief.stepP v f R) = nats' P R + Real.log (1 + f ⬝ᵥ R *ᵥ f / v) by unfold nats'; linarith, Real.exp_add, Real.exp_log (by positivity)]
  have h3 := div_le_div_of_nonneg_right (F.le f) hv.le
  rw [mul_add, mul_one, ← mul_div_assoc]; linarith
end Follow

/-! ### A critic in shared keys, with its own doubt -/

section Critic
variable {P A X Y : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A] {j : Type*} [Fintype j] [DecidableEq j]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {χ : P → A → j → ℝ} {v E ε lo R Θ : ℝ}

/-- What is left unknown for the keys, after the listed ones are read. -/
noncomputable def cov (v : ℝ) (χ : P → A → j → ℝ) : List (P × A) → Matrix j j ℝ
  | [] => 1
  | e :: S => Belief.stepP v (χ e.1 e.2) (cov v χ S)

/-- The listed keys, each read ANEW with what follows it by `t`: a filter's writes, with no chance in what is read. -/
noncomputable def est (v : ℝ) (χ : P → A → j → ℝ) (t : P → A → ℝ) : List (P × A) → j → ℝ
  | [] => 0
  | e :: S => est v χ t S + (t e.1 e.2 - χ e.1 e.2 ⬝ᵥ est v χ t S) • Belief.gain v (cov v χ S) (χ e.1 e.2)

/-- **The critic.** With `l + 1` acts left after this one: what follows an act is read by its key, with the doubt on top, cut to what acts can pay. The listed places are read with `l` acts left, whenever they were met. -/
noncomputable def after (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (v E ε lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) : ℕ → P → A → ℝ
  | 0, _, _ => 0
  | l + 1, x, a => cut ((l + 1) * lo) ((l + 1) * R) (χ x a ⬝ᵥ est v χ (ahead Q₀ (top fun x a => u (x, Fin.ofNat (H + 1) l) a + after Q₀ H χ v E ε lo R S u l x a)) S + √E * √(χ x a ⬝ᵥ cov v χ S *ᵥ χ x a) + ε)

/-- What the critic tells of a place with `l` acts left. -/
noncomputable def told (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (v E ε lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) (l : ℕ) (x : P) (a : A) : ℝ := u (x, Fin.ofNat (H + 1) l) a + after Q₀ H χ v E ε lo R S u l x a

/-- And of an act where the agent is. -/
noncomputable def tells (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (v E ε lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) (a : A) : ℝ := u g a + after Q₀ H χ v E ε lo R S u g.2.val g.1 a

/-- **What is asked of the keys** `χ`: they read what follows an act, whatever is told of the places after it, up to `ε`, by weights of size `Θ` at most. They say nothing of how many acts are left. -/
def Linear (Q₀ : Map P A X) (χ : P → A → j → ℝ) (H : ℕ) (lo R Θ ε : ℝ) : Prop :=
  ∀ l ≤ H, ∀ f : P → ℝ, (∀ x, l * lo ≤ f x ∧ f x ≤ l * (lo + R)) → ∃ θ : j → ℝ, θ ⬝ᵥ θ ≤ Θ ^ 2 ∧ ∀ x a, |ahead Q₀ f x a - χ x a ⬝ᵥ θ| ≤ ε

lemma cov_pos (hv : 0 < v) : ∀ S : List (P × A), (cov v χ S).PosDef
  | [] => .one
  | _ :: S => Belief.stepP_posDef hv (cov_pos hv S)

/-- Read anew, the listed keys are all right at once: the weights are off by `Θ` and `ε`, and by nothing that is old. -/
lemma est_near (hv : 0 < v) {t : P → A → ℝ} {θ : j → ℝ} (hθ : θ ⬝ᵥ θ ≤ Θ ^ 2) (ht : ∀ x a, |t x a - χ x a ⬝ᵥ θ| ≤ ε) : ∀ S : List (P × A), Belief.energy (cov v χ S) (est v χ t S) θ ≤ Θ ^ 2 + S.length * (ε ^ 2 / v)
  | [] => by simpa [Belief.energy, cov, est] using hθ
  | e :: S => by
    have h := OneWorld.energy_step (φ := χ e.1 e.2) hv (cov_pos (χ := χ) hv S) (est v χ t S) θ (t e.1 e.2) 0
    rw [add_zero] at h
    have h2 : v⁻¹ * (t e.1 e.2 - χ e.1 e.2 ⬝ᵥ θ) ^ 2 ≤ ε ^ 2 / v := by
      rw [div_eq_inv_mul]; exact mul_le_mul_of_nonneg_left (sq_le_sq' (abs_le.1 (ht _ _)).1 (abs_le.1 (ht _ _)).2) (inv_nonneg.2 hv.le)
    have h3 : 0 ≤ (Belief.spread v (cov v χ S) (χ e.1 e.2))⁻¹ * (t e.1 e.2 - χ e.1 e.2 ⬝ᵥ est v χ t S) ^ 2 := mul_nonneg (inv_nonneg.2 (Belief.spread_pos hv (cov_pos hv S)).le) (sq_nonneg _)
    have h4 := est_near hv hθ ht S
    rw [cov, est, h, List.length_cons]; push_cast; linarith

variable {S : List (P × A)} {u : P × Fin (H + 1) → A → ℝ}

lemma told_range (hR : 0 ≤ R) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (l : ℕ) (x : P) : ((l : ℝ) + 1) * lo ≤ top (told Q₀ H χ v E ε lo R S u l) x ∧ top (told Q₀ H χ v E ε lo R S u l) x ≤ (l + 1) * (lo + R) := by
  have h : ∀ a, (l : ℝ) * lo ≤ after Q₀ H χ v E ε lo R S u l x a ∧ after Q₀ H χ v E ε lo R S u l x a ≤ l * (lo + R) := fun a => by
    rcases l with _ | l
    · simp [after]
    · rw [after]; push_cast
      exact ⟨cut_low _ _ _, (cut_top (by positivity) _).trans (by linarith)⟩
  constructor
  · refine le_trans ?_ (le_top _ x (Classical.arbitrary A))
    unfold told; linarith [(h (Classical.arbitrary A)).1, (hu (x, Fin.ofNat (H + 1) l) (Classical.arbitrary A)).1]
  · refine sup'_le univ_nonempty _ fun a _ => ?_
    unfold told; linarith [(h a).2, (hu (x, Fin.ofNat (H + 1) l) a).2]

/-- **Over one act**: never too little is told of what follows, and too much by twice the critic's doubt. -/
lemma after_near (hv : 0 < v) (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ ε) (hE : Θ ^ 2 + S.length * (ε ^ 2 / v) ≤ E) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {l : ℕ} (hl : l + 1 ≤ H) (x : P) (a : A) :
    ahead Q₀ (top (told Q₀ H χ v E ε lo R S u l)) x a ≤ after Q₀ H χ v E ε lo R S u (l + 1) x a ∧
    after Q₀ H χ v E ε lo R S u (l + 1) x a - ahead Q₀ (top (told Q₀ H χ v E ε lo R S u l)) x a ≤ 2 * (√E * √(χ x a ⬝ᵥ cov v χ S *ᵥ χ x a)) + 2 * ε := by
  set V := top (told Q₀ H χ v E ε lo R S u l) with hV
  have r := told_range (Q₀ := Q₀) (χ := χ) (v := v) (E := E) (ε := ε) (S := S) hR hu l
  obtain ⟨θ, h1, h2⟩ := hC (l + 1) hl V (by push_cast; exact r)
  have hε : 0 ≤ ε := (abs_nonneg _).trans (h2 x a)
  have h3 : |χ x a ⬝ᵥ (est v χ (ahead Q₀ V) S - θ)| ≤ √E * √(χ x a ⬝ᵥ cov v χ S *ᵥ χ x a) :=
    (LifeList.off_le (cov_pos hv S) _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ((est_near hv h1 h2 S).trans hE)) (Real.sqrt_nonneg _))
  rw [dotProduct_sub] at h3
  have h4 := abs_le.1 h3
  have h5 := abs_le.1 (h2 x a)
  have b1 := ahead_mono (Q := Q₀) (fun x => (r x).1) x a
  have b2 := ahead_mono (Q := Q₀) (fun x => (r x).2) x a
  rw [ahead_const] at b1 b2
  have e : after Q₀ H χ v E ε lo R S u (l + 1) x a = cut ((l + 1) * lo) ((l + 1) * R) (χ x a ⬝ᵥ est v χ (ahead Q₀ V) S + √E * √(χ x a ⬝ᵥ cov v χ S *ᵥ χ x a) + ε) := rfl
  rw [e]
  exact ⟨le_cut (by linarith) (by linarith), cut_sub b1 (by linarith) (by positivity)⟩

/-- Within an episode the mean over the next place is by the body's own moves, one act less left. -/
lemma round_sum (f : P × Fin (H + 1) → ℝ) {x : P} {i : Fin (H + 1)} {l : ℕ} (hi : i.val = l + 1) (a : A) : ∑ z, (rounds Q₀ H s b h0 h1).c (x, i) a z * f ((rounds Q₀ H s b h0 h1).go (x, i) a z) = ahead Q₀ (fun y => f (y, Fin.ofNat (H + 1) l)) x a := by
  rw [Fintype.sum_prod_type]
  have e : (⟨i.val - 1, by omega⟩ : Fin (H + 1)) = Fin.ofNat (H + 1) l := by
    apply Fin.ext; rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]; change i.val - 1 = l; omega
  simp only [rounds, ite_eq_right (show ¬ i.val = 0 by omega), e]
  refine sum_congr rfl fun y _ => ?_
  calc _ = ∑ z, s z * (Q₀.c x a y * f (Q₀.go x a y, Fin.ofNat (H + 1) l)) := sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [← sum_mul, h1, one_mul]

lemma tells_top (g : P × Fin (H + 1)) : top (tells Q₀ H χ v E ε lo R S u) g = top (told Q₀ H χ v E ε lo R S u g.2.val) g.1 := by
  have : tells Q₀ H χ v E ε lo R S u g = told Q₀ H χ v E ε lo R S u g.2.val g.1 := by
    funext a; unfold tells told; congr 2; exact Prod.ext rfl (Fin.ext (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt g.2.isLt]))
  unfold top; rw [this]

/-- **Never below the best plan**, while the hope of the pay isn't: an unmet key has full doubt, and that is the high start. -/
lemma over_plan (hv : 0 < v) (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ ε) (hE : Θ ^ 2 + S.length * (ε ^ 2 / v) ≤ E) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {r : P × Fin (H + 1) → A → ℝ} (hr : ∀ g a, r g a ≤ u g a) :
    ∀ l (i : Fin (H + 1)) (x : P), i.val = l → plan (rounds Q₀ H s b h0 h1) r (l + 1) (x, i) ≤ top (tells Q₀ H χ v E ε lo R S u) (x, i)
  | 0, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    simp only [plan, mul_zero, sum_const_zero, add_zero, tells, hi, after]; exact hr _ _
  | l + 1, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    rw [round_sum (plan (rounds Q₀ H s b h0 h1) r (l + 1)) hi]
    have hl : l + 1 ≤ H := by omega
    have h2 := ahead_mono (Q := Q₀) (f := fun y => plan (rounds Q₀ H s b h0 h1) r (l + 1) (y, Fin.ofNat (H + 1) l)) (f' := top (told Q₀ H χ v E ε lo R S u l)) (fun y => by
      have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
      have := over_plan hv hR hC hE hu hr l (Fin.ofNat (H + 1) l) y e
      rwa [tells_top, e] at this) x a
    simp only [tells, hi]
    linarith [hr (x, i) a, (after_near hv hR hC hE hu hl x a).1]

/-- What is told too much of an act, over one act: the hope's doubt, and twice the critic's. -/
lemma tells_excess (hv : 0 < v) (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ ε) (hE : Θ ^ 2 + S.length * (ε ^ 2 / v) ≤ E) (hε : 0 ≤ ε) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (r : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) (a : A) :
    excess (rounds Q₀ H s b h0 h1) (fun g => g.2.val) r (tells Q₀ H χ v E ε lo R S u) g a ≤ (u g a - r g a) + (2 * (√E * √(χ g.1 a ⬝ᵥ cov v χ S *ᵥ χ g.1 a)) + 2 * ε) := by
  obtain ⟨x, i⟩ := g
  have p0 : 0 ≤ 2 * (√E * √(χ x a ⬝ᵥ cov v χ S *ᵥ χ x a)) + 2 * ε := by positivity
  rcases hi : i.val with _ | l
  · simp only [excess, hi, ite_true, tells, after]; linarith
  · have hl : l + 1 ≤ H := by omega
    have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
    rw [excess, ite_eq_right (by simp only [hi]; omega), round_sum (top (tells Q₀ H χ v E ε lo R S u)) hi]
    simp only [tells_top, e, tells, hi]
    linarith [(after_near hv hR hC hE hu hl x a).2]
end Critic

/-! ### The agent -/

section Agent
variable {P A X Y O : Type*} [Fintype X] [Fintype Y] [Fintype O] [Fintype A] [Nonempty A] {j k : Type*} [Fintype j] [DecidableEq j] [Fintype k] [DecidableEq k]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {W : World (rounds Q₀ H s b h0 h1) O}
variable {χ : P → A → j → ℝ} {φ : P × Fin (H + 1) → A → k → ℝ} {w : k → ℝ} {v ζ Y' S E v' E' ε κ B B' Θ lo R θ : ℝ} {N m : ℕ} {g₀ : P × Fin (H + 1)}

/-- What is kept: the filter of the pay, and the own places and acts at which a key was new. -/
abbrev Mem (P A k : Type*) := (Matrix k k ℝ × (k → ℝ)) × List (P × A)

open Classical in
/-- An own act is listed if its key is doubted by more than `κ` of the critic's own grain. -/
noncomputable def list (v' κ : ℝ) (χ : P → A → j → ℝ) (L : List (P × A)) (x : P) (a : A) : List (P × A) := if κ * v' < χ x a ⬝ᵥ cov v' χ L *ᵥ χ x a then (x, a) :: L else L

/-- An act's write: the pay to the filter, the own place to the list if it is new there. -/
noncomputable def writes (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v v' κ : ℝ) (μ : Mem P A k) (g : P × Fin (H + 1)) (a : A) (y : ℝ) : Mem P A k := ((filter φ v 0 0 0 0).write μ.1 g a y, list v' κ χ μ.2 g.1 a)

/-- What it is told: the filter's hope, and the critic of that hope, made anew from the list. -/
noncomputable def hears (Q₀ : Map P A X) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (ζ E v' E' ε lo R : ℝ) (μ : Mem P A k) : P × Fin (H + 1) → A → ℝ := tells Q₀ H χ v' E' ε lo R μ.2 ((filter φ 0 ζ E lo R).hope μ.1)

/-- **The agent's life.** The critic is made anew when an episode begins. -/
noncomputable abbrev keyed (W : World (rounds Q₀ H s b h0 h1) O) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v v' κ : ℝ) := life W (writes φ χ v v' κ) (begun fun g => g.2.val)

/-- What holds of the list all along: it is short, and its keys took their nats of the room there is. -/
lemma keyed_inv [Nonempty j] (hv : 0 < v) (hv' : 0 < v') (hκ : 0 < κ) (hB' : ∀ x a, χ x a ⬝ᵥ χ x a ≤ B') (hB0 : 0 ≤ B') {n h} (hh : Some (keyed W φ χ v v' κ) N (g₀, ((1, 0), []), ((1, 0), [])) n h) :
    Follow h.2.2.1.1 h.2.1.1.1 ∧ Follow (cov v' χ h.2.2.2) (cov v' χ h.2.1.2) ∧ h.2.1.2.length * Real.log (1 + κ) ≤ -Real.log (cov v' χ h.2.1.2).det ∧
      -Real.log (cov v' χ h.2.1.2).det + Gaussian.room v' B' n (cov v' χ h.2.1.2) ≤ nats j B' v' N := by
  induction hh with
  | start =>
    refine ⟨.self .one, .self .one, by simp [cov], ?_⟩
    have hd : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
    simp only [cov]
    rw [Gaussian.room, Matrix.det_one, Real.log_one, inv_one, Matrix.trace_one, neg_zero, zero_add, zero_add, nats]
    refine le_of_eq ?_
    congr 2; field_simp
  | @next n h a o hh _ _ ih =>
    obtain ⟨i1, i2, i3, i4⟩ := ih
    set l := keyed W φ χ v v' κ
    have s1 := i1.step hv (φ h.1 a)
    have s2 : Follow (cov v' χ h.2.2.2) (cov v' χ (list v' κ χ h.2.1.2 h.1.1 a)) := by
      unfold list; split_ifs
      · exact i2.step hv' _
      · exact i2
    have s3 : ((list v' κ χ h.2.1.2 h.1.1 a).length : ℝ) * Real.log (1 + κ) ≤ -Real.log (cov v' χ (list v' κ χ h.2.1.2 h.1.1 a)).det ∧
        -Real.log (cov v' χ (list v' κ χ h.2.1.2 h.1.1 a)).det + Gaussian.room v' B' n (cov v' χ (list v' κ χ h.2.1.2 h.1.1 a)) ≤ nats j B' v' N := by
      unfold list; split_ifs with hc
      · have h2 := Gaussian.logdet_step (φ := χ h.1.1 a) hv' i2.pos'
        have h3 := Gaussian.room_step hv' (hB' h.1.1 a) i2.pos' n
        have h4 : Real.log (1 + κ) ≤ Real.log (1 + χ h.1.1 a ⬝ᵥ cov v' χ h.2.1.2 *ᵥ χ h.1.1 a / v') := Real.log_le_log (by linarith) (add_le_add le_rfl ((le_div_iff₀ hv').2 hc.le))
        rw [List.length_cons, cov]; push_cast
        constructor <;> linarith
      · have h3 := Gaussian.room_step hv' (φ := (0 : j → ℝ)) (L := B') (by simpa using hB0) i2.pos' n
        have e : Belief.stepP v' (0 : j → ℝ) (cov v' χ h.2.1.2) = cov v' χ h.2.1.2 := by
          simp [Belief.stepP, Belief.kda, Belief.gain]
        rw [e] at h3
        simp only [zero_dotProduct, zero_div, add_zero, Real.log_one] at h3
        exact ⟨i3, by linarith⟩
    by_cases ho : h.1.2.val = 0
    · have e2 : (l.next h a o).2.2 = (l.next h a o).2.1 := ite_eq_left ho
      rw [e2]
      exact ⟨.self s1.pos', .self s2.pos', s3⟩
    · have e2 : (l.next h a o).2.2 = h.2.2 := ite_eq_right ho
      rw [e2]
      exact ⟨s1, s2, s3⟩

/-- **The list is short**: `|j| log (1 + N B' / (|j| v')) / log (1 + κ)` own places at most, in any life, whatever the number of places. -/
theorem few_listed [Nonempty j] (hv : 0 < v) (hv' : 0 < v') (hκ : 0 < κ) (hB' : ∀ x a, χ x a ⬝ᵥ χ x a ≤ B') (hB0 : 0 ≤ B') {n h} (hh : Some (keyed W φ χ v v' κ) N (g₀, ((1, 0), []), ((1, 0), [])) n h) : (h.2.1.2.length : ℝ) ≤ nats j B' v' N / Real.log (1 + κ) := by
  obtain ⟨-, i2, i3, i4⟩ := keyed_inv hv hv' hκ hB' hB0 hh
  rw [le_div_iff₀ (Real.log_pos (by linarith))]
  linarith [Gaussian.room_nonneg hv' hB0 i2.pos' n]

/-- **A critic in shared keys, written at own places only where a key is new, with its own doubt.** `J` the nats of the pay's keys, `J'` of the critic's. Both are paid alike: two episodes for each `log (1 + R H θ / (v E))` nats. `v'` is the agent's to choose, and small, for nothing it reads has chance in it. -/
theorem keyed_loss [Nonempty j] [Nonempty k] (hv : 0 < v) (hY : 0 < Y') (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hv' : 0 < v') (hκ : 0 < κ)
    (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y') (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hE : E = reach k ζ Y' S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hC : Linear Q₀ χ H lo R Θ ε) (hε : 0 ≤ ε) (hB' : ∀ x a, χ x a ⬝ᵥ χ x a ≤ B') (hB0 : 0 ≤ B') (hE' : E' = Θ ^ 2 + nats j B' v' N / Real.log (1 + κ) * (ε ^ 2 / v'))
    (hN : N = (m + 1) * (H + 1)) (h0' : g₀.2.val + 1 = H + 1) {H' : Type*} {L : Life H' A O} {b' : H' → P × Fin (H + 1)} (C : Over W L b') (σ : ℕ → H' → A) {x₀ : H'} (hx : b' x₀ = g₀) :
    earn L σ N x₀ - earn (keyed W φ χ v v' κ) (act (hears Q₀ φ χ ζ E v' E' ε lo R)) N (g₀, ((1, 0), []), ((1, 0), [])) ≤
      N * (θ + 2 * ζ + 2 * ε + 2 * √(E' * (κ * v')) + E' * v' / (v * E / θ))
        + 2 * (R * (H + 1 : ℕ) / Real.log (1 + R * (H + 1 : ℕ) / (v * E / θ + 2 * √(E' * (κ * v')) * (H + 1 : ℕ)))) * (nats k B v N + nats j B' v' N) + 2 * R := by
  classical
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB00 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB00 N
  have hJ' := nats_nonneg (k := j) hv' hB0 N
  have hlκ : 0 < Real.log (1 + κ) := Real.log_pos (by linarith)
  have hSE : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hSE
  have hE'0 : 0 ≤ E' := by rw [hE']; positivity
  set tell : Mem P A k → P × Fin (H + 1) → A → ℝ := hears Q₀ φ χ ζ E v' E' ε lo R with htell
  set π : ℕ → (P × Fin (H + 1)) × Mem P A k × Mem P A k → A := act tell with hπ
  set l := keyed W φ χ v v' κ with hl
  set x₁ : (P × Fin (H + 1)) × Mem P A k × Mem P A k := (g₀, ((1, 0), []), ((1, 0), [])) with hx₁
  have K : Clock (rounds Q₀ H s b h0 h1) (H + 1) (fun g => g.2.val) := rounds_clock Q₀ H s b h0 h1
  set hope := fun μ : Mem P A k => (filter φ 0 ζ E lo R).hope μ.1 with hhope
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
  set st := stake (fun (_ : ℕ) (h : (P × Fin (H + 1)) × Mem P A k × Mem P A k) => h.2.1.1.1) (fun _ h => h.2.1.1.2) w ζ Y' S v N with hst
  set F : Mem P A k → Prop := fun μ => (μ.1.1.PosDef ∧ Belief.energy μ.1.1 μ.1.2 w ≤ E) ∧ (μ.2.length : ℝ) ≤ nats j B' v' N / Real.log (1 + κ) with hF
  have inv : ∀ {n h}, Some l N x₁ n h → _ := fun hh => keyed_inv hv hv' hκ hB' hB0 hh
  have lenE : ∀ μ, F μ → Θ ^ 2 + μ.2.length * (ε ^ 2 / v') ≤ E' := fun μ hμ => by
    rw [hE']; exact add_le_add le_rfl (mul_le_mul_of_nonneg_right hμ.2 (by positivity))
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
  set τ := 2 * √(E' * (κ * v')) with hτ
  set gone : Mem P A k → Mem P A k → ℝ := fun ν μ => nats' ν.1.1 μ.1.1 + nats' (cov v' χ ν.2) (cov v' χ μ.2) with hgone
  set new : (P × Fin (H + 1)) × Mem P A k × Mem P A k → Prop := fun h => κ * v' < χ h.1.1 (π 0 h) ⬝ᵥ cov v' χ h.2.1.2 *ᵥ χ h.1.1 (π 0 h) with hnew
  set zz : (P × Fin (H + 1)) × Mem P A k × Mem P A k → ℝ := fun h => χ h.1.1 (π 0 h) ⬝ᵥ cov v' χ h.2.2.2 *ᵥ χ h.1.1 (π 0 h) with hzz
  set y : (P × Fin (H + 1)) × Mem P A k × Mem P A k → ℝ := fun h => φ h.1 (π 0 h) ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 (π 0 h) / v + (if new h then zz h / v' else 0) with hy
  have zz0 : ∀ h, 0 ≤ zz h := fun h => Gaussian.form_nonneg (cov_pos hv' _) _
  set room : ℕ → Mem P A k → ℝ := fun n μ => Gaussian.room v B n μ.1.1 + Gaussian.room v' B' n (cov v' χ μ.2) with hroom
  set bad : ℕ → (P × Fin (H + 1)) × Mem P A k × Mem P A k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have T : Breaks W (fun g => g.2.val) (H + 1) N (writes φ χ v v' κ) tell g₀ ((1, 0), []) F gone (fun h => gone h.2.2 (writes φ χ v v' κ h.2.1 h.1 (π 0 h) 0)) y room bad lo R (θ + 2 * ζ + 2 * ε + τ + E' * v' / (v * E / θ)) (v * E / θ) (τ * (H + 1 : ℕ)) :=
    { start := ⟨⟨.one, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩, by simp only [List.length_nil, Nat.cast_zero]; positivity⟩
      range := fun μ g => by rw [htell]; unfold hears; rw [tells_top]; exact told_range hR.le (rng μ) _ _
      begins := fun μ g hg hμ => by
        obtain ⟨x, i⟩ := g
        have := over_plan (s := s) (b := b) (h0 := h0) (h1 := h1) hv' hR.le hC (lenE μ hμ) (rng μ) (high μ hμ) H i x (by simpa using hg)
        exact this
      near := fun n h hh hμ => by
        obtain ⟨i1, i2, -, -⟩ := inv hh
        set a := π 0 h with ha
        have e1 := tells_excess (s := s) (b := b) (h0 := h0) (h1 := h1) (S := h.2.2.2) hv' hR.le hC (lenE _ hμ) hε (rng h.2.2) W.r h.1 a
        refine le_trans e1 ?_
        have e2 : hope h.2.2 h.1 a - W.r h.1 a ≤ (θ + 2 * ζ) + v * E / θ * (φ h.1 a ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 a / v) := by
          set z := φ h.1 a ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 a with hz
          have z0 : 0 ≤ z := Gaussian.form_nonneg hμ.1.1 _
          have h1 := (abs_le.1 (two _ hμ h.1 a)).2
          have h2 := (abs_le.1 (hr' h.1 a)).1
          have h3 := amgm (c := E / θ) (by positivity) hE0.le z0
          rw [show E / (E / θ) = θ by field_simp] at h3
          rw [show v * E / θ * (z / v) = E / θ * z by field_simp]
          rw [dotProduct_sub] at h1
          exact cut_sub (hlo _ _) (by linarith) (by positivity)
        have g1 : 0 ≤ nats' h.2.2.1.1 h.2.1.1.1 := i1.nn
        have g2 : 0 ≤ nats' (cov v' χ h.2.2.2) (cov v' χ h.2.1.2) := i2.nn
        have eb : τ * (H + 1 : ℕ) / (H + 1 : ℕ) * (Real.exp (gone h.2.2 h.2.1) - 1) = τ * Real.exp (gone h.2.2 h.2.1) - τ := by
          rw [mul_div_cancel_right₀ _ (by positivity)]; ring
        rw [eb]
        have τ0 : 0 ≤ τ := by positivity
        have x1 : 1 ≤ Real.exp (gone h.2.2 h.2.1) := Real.one_le_exp (add_nonneg g1 g2)
        have q0 : 0 ≤ E' * v' / (v * E / θ) := by positivity
        have e3 : 2 * (√E' * √(zz h)) ≤ E' * v' / (v * E / θ) + v * E / θ * (if new h then zz h / v' else 0) + τ * Real.exp (gone h.2.2 h.2.1) := by
          by_cases hn : new h
          · rw [ite_eq_left hn]
            have h3 := amgm (c := v * E / θ / v') (by positivity) hE'0 (zz0 h)
            rw [show E' / (v * E / θ / v') = E' * v' / (v * E / θ) by field_simp, show v * E / θ / v' * zz h = v * E / θ * (zz h / v') by ring] at h3
            linarith [mul_nonneg τ0 (Real.exp_pos (gone h.2.2 h.2.1)).le]
          · rw [ite_eq_right hn, mul_zero, add_zero]
            have h3 : zz h ≤ Real.exp (gone h.2.2 h.2.1) ^ 2 * (κ * v') := by
              refine (i2.le _).trans (mul_le_mul ?_ (not_lt.1 hn) (Gaussian.form_nonneg (cov_pos hv' _) _) (by positivity))
              calc _ ≤ Real.exp (gone h.2.2 h.2.1) := Real.exp_le_exp.2 (le_add_of_nonneg_left g1)
                _ ≤ _ := le_self_pow₀ x1 two_ne_zero
            have h4 : √E' * √(zz h) ≤ √(E' * (κ * v')) * Real.exp (gone h.2.2 h.2.1) := by
              rw [← Real.sqrt_mul hE'0]
              refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
              rw [mul_pow, Real.sq_sqrt (by positivity)]
              linarith [mul_le_mul_of_nonneg_left h3 hE'0]
            rw [hτ]; linarith
        change hope h.2.2 h.1 a - W.r h.1 a + (2 * (√E' * √(zz h)) + 2 * ε) ≤ _
        simp only [hy]
        linarith
      self := fun μ => by simp [hgone, nats']
      gone_nn := fun n h hh => add_nonneg (inv hh).1.nn (inv hh).2.1.nn
      ups := fun n h o _ => rfl
      grows := fun n h hh => by
        obtain ⟨i1, i2, -, -⟩ := inv hh
        have g1 := i1.grows hv (φ h.1 (π 0 h))
        have g2 : Real.exp (nats' (cov v' χ h.2.2.2) (cov v' χ h.2.1.2)) + (if new h then zz h / v' else 0) ≤ Real.exp (nats' (cov v' χ h.2.2.2) (cov v' χ (list v' κ χ h.2.1.2 h.1.1 (π 0 h)))) := by
          by_cases hn : new h
          · rw [ite_eq_left hn, show list v' κ χ h.2.1.2 h.1.1 (π 0 h) = (h.1.1, π 0 h) :: h.2.1.2 from ite_eq_left hn]
            exact i2.grows hv' _
          · rw [ite_eq_right hn, show list v' κ χ h.2.1.2 h.1.1 (π 0 h) = h.2.1.2 from ite_eq_right hn, add_zero]
        have x1 := Real.one_le_exp i1.nn
        have x2 := Real.one_le_exp i2.nn
        have p1 : 0 ≤ φ h.1 (π 0 h) ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 (π 0 h) / v := div_nonneg (Gaussian.form_nonneg i1.pos _) hv.le
        have p2 : 0 ≤ (if new h then zz h / v' else 0) := by split_ifs; exacts [div_nonneg (zz0 h) hv'.le, le_rfl]
        change Real.exp (_ + _) + (_ + _) ≤ Real.exp (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + _)
        rw [Real.exp_add, Real.exp_add]
        refine le_trans ?_ (mul_le_mul g1 g2 (by positivity) (by positivity))
        have q1 := mul_nonneg p1 (sub_nonneg.2 x2)
        have q2 := mul_nonneg p2 (sub_nonneg.2 x1)
        have q3 := mul_nonneg p1 p2
        linarith
      y_nn := fun n h hh => add_nonneg (div_nonneg (Gaussian.form_nonneg (inv hh).1.pos _) hv.le) (by split_ifs; exacts [div_nonneg (zz0 h) hv'.le, le_rfl])
      spends := fun n h o hh => by
        obtain ⟨i1, i2, -, -⟩ := inv hh
        have r1 := Gaussian.room_step hv (hB h.1 (π 0 h)) i1.pos' n
        have d1 := Gaussian.logdet_step (φ := φ h.1 (π 0 h)) hv i1.pos'
        have r2 : Gaussian.room v' B' n (cov v' χ (list v' κ χ h.2.1.2 h.1.1 (π 0 h))) + (Real.log (cov v' χ h.2.1.2).det - Real.log (cov v' χ (list v' κ χ h.2.1.2 h.1.1 (π 0 h))).det) ≤ Gaussian.room v' B' (n + 1) (cov v' χ h.2.1.2) := by
          by_cases hn : new h
          · rw [show list v' κ χ h.2.1.2 h.1.1 (π 0 h) = (h.1.1, π 0 h) :: h.2.1.2 from ite_eq_left hn, cov]
            have h2 := Gaussian.logdet_step (φ := χ h.1.1 (π 0 h)) hv' i2.pos'
            have h3 := Gaussian.room_step hv' (hB' h.1.1 (π 0 h)) i2.pos' n
            simp only at h2 h3 ⊢; linarith
          · rw [show list v' κ χ h.2.1.2 h.1.1 (π 0 h) = h.2.1.2 from ite_eq_right hn, sub_self, add_zero]
            have h3 := Gaussian.room_step hv' (φ := (0 : j → ℝ)) (L := B') (by simpa using hB0) i2.pos' n
            have e : Belief.stepP v' (0 : j → ℝ) (cov v' χ h.2.1.2) = cov v' χ h.2.1.2 := by simp [Belief.stepP, Belief.kda, Belief.gain]
            rw [e] at h3
            simpa using h3
        change (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + nats' (cov v' χ h.2.2.2) (cov v' χ (list v' κ χ h.2.1.2 h.1.1 (π 0 h)))) + (Gaussian.room v B n (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + Gaussian.room v' B' n (cov v' χ (list v' κ χ h.2.1.2 h.1.1 (π 0 h)))) ≤ (nats' h.2.2.1.1 h.2.1.1.1 + nats' (cov v' χ h.2.2.2) (cov v' χ h.2.1.2)) + (Gaussian.room v B (n + 1) h.2.1.1.1 + Gaussian.room v' B' (n + 1) (cov v' χ h.2.1.2))
        unfold nats'; linarith
      room_nn := fun n h hh => add_nonneg (Gaussian.room_nonneg hv hB00 (inv hh).1.pos' n) (Gaussian.room_nonneg hv' hB0 (inv hh).2.1.pos' n)
      bad_nn := fun n h => by simp only [hbad]; positivity
      fails := fun n h hh hn => by
        have hP := (inv hh).1.pos'
        have h1 : E < Belief.energy h.2.1.1.1 h.2.1.1.2 w := not_le.1 fun hle => hn ⟨⟨hP, hle⟩, few_listed hv hv' hκ hB' hB0 hh⟩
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
  have main := T.loss K hR hlo hhi (by positivity) a0 (by positivity) hN h0' C σ hx
  refine main.trans ?_
  have r1 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at r1
  have r2 := (inv (.start (N := N))).2.2.2
  have r2 : Gaussian.room v' B' N (cov v' χ ([] : List (P × A))) ≤ nats j B' v' N := by
    simpa [cov, hx₁] using r2
  have U0 : 0 ≤ 2 * (R * (H + 1 : ℕ) / Real.log (1 + R * (H + 1 : ℕ) / (v * E / θ + τ * (H + 1 : ℕ)))) := mul_nonneg zero_le_two (div_nonneg (by positivity) (Real.log_nonneg (le_add_of_nonneg_right (by positivity))))
  have r3 := mul_le_mul_of_nonneg_left (add_le_add r1 r2) U0
  have h4 : 2 * (R * (H + 1 : ℕ)) * (m * bad N x₁) ≤ 2 * R := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    have h6 : (m : ℝ) * (H + 1 : ℕ) ≤ N := by rw [hN]; push_cast; nlinarith
    calc 2 * (R * (H + 1 : ℕ)) * (m * bad N x₁) ≤ 2 * (R * (H + 1 : ℕ)) * (m * (1 / N * 1)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (by positivity)) m.cast_nonneg) (by positivity)
      _ = 2 * R * (m * (H + 1 : ℕ) / N) := by ring
      _ ≤ 2 * R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) (by positivity)
      _ = _ := mul_one _
  exact add_le_add (add_le_add le_rfl r3) h4
end Agent

/-! ### A number for each place, written back along the episode just lived -/

section Back
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] [DecidableEq G] {Q : Map G A X} {W : World Q O} {I : Mind G A M} {H N m : ℕ} {left : G → ℕ} {lo R : ℝ} {g₀ : G} {μ₀ : M} {ρ : G → ℝ} {S : Finset G}

/-- What is told of a place: the hopes `u` it was met with, and the kept critic after it. -/
noncomputable def said (Q : Map G A X) (left : G → ℕ) (F : G → ℝ) (u : A → ℝ) : G → A → ℝ := fun g a => u a + if left g = 0 then 0 else ahead Q F g a

/-- **The write**: from the last place of the episode to its first, each by what is told of the one after it NOW. -/
noncomputable def back (Q : Map G A X) (left : G → ℕ) : List (G × (A → ℝ)) → (G → ℝ) → G → ℝ
  | [], F => F
  | d :: l, F => back Q left l (Function.update F d.1 (min (F d.1) (top (said Q left F d.2) d.1)))

/-- A record: the place, the memory, the critic, and the places of this episode with the hopes they were met with. -/
abbrev BRec (G A M : Type*) := G × M × (G → ℝ) × List (G × (A → ℝ))

/-- **The agent**: one backup for each act, all of them at the episode's end. -/
noncomputable def lives (W : World Q O) (left : G → ℕ) (I : Mind G A M) : Life (BRec G A M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o),
    if left h.1 = 0 then (back Q left ((h.1, I.hope h.2.1 h.1) :: h.2.2.2) h.2.2.1, []) else (h.2.2.1, (h.1, I.hope h.2.1 h.1) :: h.2.2.2))
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _
noncomputable def picks (Q : Map G A X) (left : G → ℕ) (I : Mind G A M) (_ : ℕ) (h : BRec G A M) : A := best (said Q left h.2.2.1 (I.hope h.2.1 h.1)) h.1

/-- The chance to come to `g'`. -/
noncomputable def odds (Q : Map G A X) (g : G) (a : A) (g' : G) : ℝ := ∑ x, Q.c g a x * if Q.go g a x = g' then 1 else 0

/-- By how much a place was told more than what it was left for. -/
noncomputable def gap (Q : Map G A X) (left : G → ℕ) (F : G → ℝ) (d : G × (A → ℝ)) : ℝ := F d.1 - top (said Q left F d.2) d.1

/-- An episode's places, the last first: `ρ` of a place is no more than the chance to come to it from the one before, WHATEVER is done there. -/
def Way' (Q : Map G A X) (left : G → ℕ) (ρ : G → ℝ) : List (G × (A → ℝ)) → Prop
  | [] => True
  | [d] => ρ d.1 = 0
  | d :: e :: l => (left e.1 ≠ 0 ∧ ∀ a, ρ d.1 ≤ odds Q e.1 a d.1) ∧ (∀ f ∈ e :: l, left d.1 < left f.1) ∧ Way' Q left ρ (e :: l)

lemma back_le : ∀ (l : List (G × (A → ℝ))) (F : G → ℝ) g, back Q left l F g ≤ F g
  | [], _, _ => le_rfl
  | d :: l, F, g => (back_le l _ g).trans (by
      by_cases h : g = d.1
      · subst h; rw [Function.update_self]; exact min_le_left _ _
      · rw [Function.update_of_ne h])

lemma top_mono {q q' : G → A → ℝ} {g : G} {c : ℝ} (h : ∀ a, q g a ≤ q' g a - c) : top q g ≤ top q' g - c := sup'_le _ _ fun a _ => (h a).trans (sub_le_sub_right (le_top q' g a) c)

/-- What holds of a backup from any place, whatever holds the next ones up, holds after the whole write. -/
lemma back_ge {f : G → ℝ} : ∀ (l : List (G × (A → ℝ))) (F : G → ℝ), (∀ d ∈ l, ∀ F' : G → ℝ, (∀ g, f g ≤ F' g) → f d.1 ≤ top (said Q left F' d.2) d.1) → (∀ g, f g ≤ F g) → ∀ g, f g ≤ back Q left l F g
  | [], _, _, h, g => h g
  | d :: l, F, hd, h, g => back_ge l _ (fun e he => hd e (List.mem_cons_of_mem _ he)) (fun g => by
      by_cases hg : g = d.1
      · subst hg; rw [Function.update_self]; exact le_min (h _) (hd d List.mem_cons_self F h)
      · rw [Function.update_of_ne hg]; exact h g) g

/-- **What the critic falls by pays for the whole episode**, and what an act can't avoid is paid for but once: `ρ` of a fall is felt at the place before. -/
lemma falls (hρ0 : ∀ g, 0 ≤ ρ g) (hρ1 : ∀ g, ρ g ≤ 1) {F₀ : G → ℝ} : ∀ (l : List (G × (A → ℝ))) (d : G × (A → ℝ)) (F : G → ℝ) (K : ℝ), (∀ e ∈ d :: l, e.1 ∈ S) → Way' Q left ρ (d :: l) → (∀ g, F g ≤ F₀ g) → (∀ e ∈ d :: l, F e.1 = F₀ e.1) → 0 ≤ K → top (said Q left F d.2) d.1 ≤ top (said Q left F₀ d.2) d.1 - K →
    ((d :: l).map (gap Q left F₀)).sum + K ≤ ∑ g ∈ S, (1 - ρ g) * (F g - back Q left (d :: l) F g) := by
  intro l
  induction l with
  | nil =>
    intro d F K hS hw hF he hK ht
    set F' := Function.update F d.1 (min (F d.1) (top (said Q left F d.2) d.1)) with hF'
    have h1 : (1 - ρ d.1) * (F d.1 - F' d.1) ≤ ∑ g ∈ S, (1 - ρ g) * (F g - F' g) :=
      single_le_sum (f := fun g => (1 - ρ g) * (F g - F' g)) (fun g _ => mul_nonneg (sub_nonneg.2 (hρ1 g)) (sub_nonneg.2 (back_le [d] F g))) (hS d List.mem_cons_self)
    have h2 : F' d.1 ≤ top (said Q left F d.2) d.1 := by rw [hF', Function.update_self]; exact min_le_right _ _
    have h3 : ρ d.1 = 0 := hw
    rw [h3, sub_zero, one_mul, he d List.mem_cons_self] at h1
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, gap]
    change _ ≤ ∑ g ∈ S, (1 - ρ g) * (F g - F' g)
    linarith
  | cons e l ih =>
    intro d F K hS hw hF he hK ht
    obtain ⟨⟨w1, w2⟩, w3, w4⟩ := hw
    set F' := Function.update F d.1 (min (F d.1) (top (said Q left F d.2) d.1)) with hF'
    have lF : ∀ g, F' g ≤ F g := back_le [d] F
    have h2 : F' d.1 ≤ top (said Q left F d.2) d.1 := by rw [hF', Function.update_self]; exact min_le_right _ _
    have hd := he d List.mem_cons_self
    have f0 : 0 ≤ F₀ d.1 - F' d.1 := by rw [← hd]; exact sub_nonneg.2 (lF _)
    have h1 : (1 - ρ d.1) * (F d.1 - F' d.1) ≤ ∑ g ∈ S, (1 - ρ g) * (F g - F' g) :=
      single_le_sum (f := fun g => (1 - ρ g) * (F g - F' g)) (fun g _ => mul_nonneg (sub_nonneg.2 (hρ1 g)) (sub_nonneg.2 (lF g))) (hS d List.mem_cons_self)
    have h3 := ih e F' (ρ d.1 * (F₀ d.1 - F' d.1)) (fun f hf => hS f (List.mem_cons_of_mem _ hf)) w4 (fun g => (lF g).trans (hF g))
      (fun f hf => by
        have : f.1 ≠ d.1 := fun h => by have := w3 f hf; rw [h] at this; exact lt_irrefl _ this
        rw [hF', Function.update_of_ne this]; exact he f (List.mem_cons_of_mem _ hf))
      (mul_nonneg (hρ0 _) f0) (top_mono fun a => by
        have h4 : ahead Q F' e.1 a ≤ ahead Q F₀ e.1 a - odds Q e.1 a d.1 * (F₀ d.1 - F' d.1) := by
          rw [ahead, ahead, odds, sum_mul, ← sum_sub_distrib]
          refine sum_le_sum fun x _ => ?_
          split_ifs with hx
          · rw [hx]; exact le_of_eq (by ring)
          · rw [mul_zero, zero_mul, sub_zero]; exact mul_le_mul_of_nonneg_left ((lF _).trans (hF _)) (Q.nn _ _ _)
        have h5 := mul_le_mul_of_nonneg_right (w2 a) f0
        simp only [said, ite_eq_right w1]; linarith)
    have h6 : ∑ g ∈ S, (1 - ρ g) * (F g - back Q left (d :: e :: l) F g) = ∑ g ∈ S, (1 - ρ g) * (F g - F' g) + ∑ g ∈ S, (1 - ρ g) * (F' g - back Q left (e :: l) F' g) := by
      rw [← sum_add_distrib]; exact sum_congr rfl fun g _ => by rw [show back Q left (d :: e :: l) F g = back Q left (e :: l) F' g from rfl]; ring
    rw [h6, List.map_cons, List.sum_cons]
    rw [hd] at h1
    simp only [gap] at h3 ⊢
    linarith

/-- What is asked of the hope, as in `KeptLead.Hopes`. -/
structure Hopeful (W : World Q O) (left : G → ℕ) (I : Mind G A M) (lo R : ℝ) (x₁ : BRec G A M) (N : ℕ) (Good : M → Prop) (ex bad : ℕ → BRec G A M → ℝ) : Prop where
  lo_le : ∀ μ g a, lo ≤ I.hope μ g a
  above : ∀ μ, Good μ → ∀ g a, W.r g a ≤ I.hope μ g a
  doubt : ∀ n h, Some (lives W left I) N x₁ (n + 1) h → Good h.2.1 → I.hope h.2.1 h.1 (picks Q left I n h) - W.r h.1 (picks Q left I n h) ≤ ex n h
  ex_nn : ∀ n h, Some (lives W left I) N x₁ (n + 1) h → 0 ≤ ex n h
  bad_nn : ∀ n h, 0 ≤ bad n h
  fails : ∀ n h, Some (lives W left I) N x₁ n h → ¬Good h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (lives W left I) N x₁ (n + 1) h → ∑ o, W.p h.1 (picks Q left I n h) o * bad n ((lives W left I).next h (picks Q left I n h) o) ≤ bad (n + 1) h

/-- The critic it begins with. -/
def most (left : G → ℕ) (u : ℝ) (g : G) : ℝ := (left g + 1) * u

variable {Good : M → Prop} {ex bad : ℕ → BRec G A M → ℝ}

/-- **Written back along the episode, news isn't carried one place a visit.** The doubt at own acts, and once for each place `R` times the acts left, but only for the share `1 - ρ` of it that an act at the place before could have avoided: `ρ` is 0 at a place that is chosen, 1 where whatever is done leads there, and `1 / n` where chance alone picks among `n`. With `ρ = 0` it is the sum of `KeptLead.own_place`. -/
theorem back_along (K : Clock Q H left) (T : Hopeful W left I lo R (g₀, μ₀, most left (lo + R), []) N Good ex bad) (hr : ∀ g a, lo ≤ W.r g a) (hr' : ∀ g a, W.r g a ≤ lo + R)
    (hρ0 : ∀ g, 0 ≤ ρ g) (hρ1 : ∀ g, ρ g ≤ 1) (hρs : ∀ g, left g + 1 = H → ρ g = 0) (hρ : ∀ g a x, left g ≠ 0 → 0 < Q.c g a x → ∀ a', ρ (Q.go g a x) ≤ odds Q g a' (Q.go g a x))
    (hS0 : g₀ ∈ S) (hS : ∀ g ∈ S, ∀ a x, 0 < Q.c g a x → Q.go g a x ∈ S)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (lives W left I) (picks Q left I) N (g₀, μ₀, most left (lo + R), []) ≤
      toll (lives W left I) (picks Q left I) ex N (g₀, μ₀, most left (lo + R), []) + R * ∑ g ∈ S, (1 - ρ g) * ((left g : ℝ) + 1) + N * R * bad N (g₀, μ₀, most left (lo + R), []) := by
  set l := lives W left I with hl
  set x₁ : BRec G A M := (g₀, μ₀, most left (lo + R), []) with hx₁
  set π := picks Q left I with hπ
  have hR : 0 ≤ R := by linarith [hr g₀ (Classical.arbitrary A), hr' g₀ (Classical.arbitrary A)]
  obtain ⟨F, hF⟩ := law_ex K (plan Q W.r H)
  have pl : ∀ n g, plan Q W.r n g ≤ n * (lo + R) := fun n => by
    induction n with
    | zero => intro g; simp [plan]
    | succ n ih =>
      intro g
      refine sup'_le univ_nonempty _ fun a _ => ?_
      have h1 := ahead_mono (Q := Q) ih g a
      rw [ahead_const] at h1
      have h2 : ∑ x, Q.c g a x * plan Q W.r n (Q.go g a x) = ahead Q (plan Q W.r n) g a := rfl
      rw [h2]; push_cast; linarith [hr' g a]
  have hF' : ∀ g, left g = 0 → F ≤ H * (lo + R) := fun g hg => by
    rw [← hF g (Classical.arbitrary A) hg]
    have h1 := ahead_mono (Q := Q) (pl H) g (Classical.arbitrary A)
    rwa [ahead_const] at h1
  have earn_lo : ∀ n h, n * lo ≤ earn l π n h := fun n => by
    induction n with
    | zero => intro h; simp [earn]
    | succ n ih =>
      intro h
      have e : earn l π (n + 1) h = W.r h.1 (π n h) + ∑ o, W.p h.1 (π n h) o * earn l π n (l.next h (π n h) o) := by simp only [earn, mul_add, sum_add_distrib, World.r]; rfl
      have h1 : ∑ o, W.p h.1 (π n h) o * (n * lo) ≤ ∑ o, W.p h.1 (π n h) o * earn l π n (l.next h (π n h) o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _) (W.nn _ _ _)
      rw [← sum_mul, W.one, one_mul] at h1
      rw [e]; push_cast; linarith [hr h.1 (π n h)]
  -- a backup keeps what lies under every plan, and under every pay
  have lowS : ∀ (u : A → ℝ) (_ : ∀ a, lo ≤ u a) g (F' : G → ℝ), (∀ g, most left lo g ≤ F' g) → most left lo g ≤ top (said Q left F' u) g := fun u hu g F' hF' => by
    refine le_trans ?_ (le_top _ g (Classical.arbitrary A))
    have := hu (Classical.arbitrary A)
    unfold said most
    split_ifs with e
    · rw [e]; push_cast; linarith
    · have h2 : ahead Q (fun _ => left g * lo) g (Classical.arbitrary A) ≤ ahead Q F' g (Classical.arbitrary A) := KeptLead.ahead_clock K (Nat.pos_of_ne_zero e) fun g' hg' => by
        have := hF' g'
        have e2 : (left g' : ℝ) + 1 = left g := by exact_mod_cast hg'
        rwa [most, e2] at this
      rw [ahead_const] at h2; linarith
  have planS : ∀ (u : A → ℝ) g (_ : ∀ a, W.r g a ≤ u a) (F' : G → ℝ), (∀ g, plan Q W.r (left g + 1) g ≤ F' g) → plan Q W.r (left g + 1) g ≤ top (said Q left F' u) g := fun u g hu F' hF' => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ g a)
    refine add_le_add (hu a) ?_
    split_ifs with e
    · rw [e]; simp [plan]
    · refine sum_le_sum fun x _ => ?_
      rcases (Q.nn g a x).eq_or_lt with e' | e'
      · rw [← e', zero_mul, zero_mul]
      · have := hF' (Q.go g a x)
        rw [K.tick g a x e' (by omega)] at this
        exact mul_le_mul_of_nonneg_left this e'.le
  -- what holds all along
  have inv : ∀ {n h}, Some l N x₁ n h → (∀ u, Way' Q left ρ ((h.1, u) :: h.2.2.2)) ∧ h.1 ∈ S ∧ (∀ d ∈ h.2.2.2, d.1 ∈ S ∧ ∀ a, lo ≤ d.2 a) ∧ (∀ g, most left lo g ≤ h.2.2.1 g) ∧ (∀ d ∈ h.2.2.2, left h.1 < left d.1) ∧ ∀ g, h.2.2.1 g ≤ most left (lo + R) g := fun hh => by
    induction hh with
    | start => exact ⟨fun u => hρs _ h0, hS0, fun d hd => absurd hd List.not_mem_nil, fun g => mul_le_mul_of_nonneg_left (by linarith) (by positivity), fun d hd => absurd hd List.not_mem_nil, fun g => le_rfl⟩
    | @next n h a o hh _ hp ih =>
      obtain ⟨i1, i2, i3, i4, i5, i6⟩ := ih
      have j3 : ∀ d ∈ (h.1, I.hope h.2.1 h.1) :: h.2.2.2, d.1 ∈ S ∧ ∀ a, lo ≤ d.2 a := fun d hd => by
        rcases List.mem_cons.1 hd with e | e
        · subst e; exact ⟨i2, fun a => T.lo_le _ _ _⟩
        · exact i3 d e
      have i2' : W.come h.1 a o ∈ S := KeptLead.come_in hp fun x hx => hS _ i2 _ x hx
      by_cases e : left h.1 = 0
      · have e1 : l.next h a o = (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), back Q left ((h.1, I.hope h.2.1 h.1) :: h.2.2.2) h.2.2.1, []) := by simp only [hl, lives, ite_eq_left e]
        rw [e1]
        exact ⟨fun u => hρs _ ((come_left K hp).2 e), i2', fun d hd => absurd hd List.not_mem_nil, back_ge _ _ (fun d hd F' hF' => lowS d.2 (j3 d hd).2 d.1 F' hF') i4, fun d hd => absurd hd List.not_mem_nil, fun g => (back_le _ _ g).trans (i6 g)⟩
      · have e1 : l.next h a o = (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), h.2.2.1, (h.1, I.hope h.2.1 h.1) :: h.2.2.2) := by simp only [hl, lives, ite_eq_right e]
        have e2 := (come_left K hp).1 (Nat.pos_of_ne_zero e)
        have j5 : ∀ d ∈ (h.1, I.hope h.2.1 h.1) :: h.2.2.2, left (W.come h.1 a o) < left d.1 := fun d hd => by
          rcases List.mem_cons.1 hd with e | e
          · subst e; simp only; omega
          · have := i5 d e; omega
        rw [e1]
        exact ⟨fun u => ⟨⟨e, KeptLead.come_in (S := fun g' => ∀ a', ρ g' ≤ odds Q h.1 a' g') hp fun x hx => hρ _ _ x e hx⟩, j5, i1 _⟩, i2', j3, i4, j5, i6⟩
  set Φ : (G → ℝ) → ℝ := fun F => ∑ g ∈ S, (1 - ρ g) * (F g - most left lo g) with hΦ
  -- the falls pay
  have pays : ∀ {n h}, Some l N x₁ n h → ((((h.1, I.hope h.2.1 h.1) :: h.2.2.2).map (gap Q left h.2.2.1)).sum ≤ Φ h.2.2.1 - Φ (back Q left ((h.1, I.hope h.2.1 h.1) :: h.2.2.2) h.2.2.1)) ∧ 0 ≤ Φ (back Q left ((h.1, I.hope h.2.1 h.1) :: h.2.2.2) h.2.2.1) ∧ (h.2.2.2.map (gap Q left h.2.2.1)).sum ≤ Φ h.2.2.1 := fun {n h} hh => by
    obtain ⟨i1, i2, i3, i4, i5, -⟩ := inv hh
    have hmem : ∀ d ∈ (h.1, I.hope h.2.1 h.1) :: h.2.2.2, d.1 ∈ S ∧ ∀ a, lo ≤ d.2 a := fun d hd => by
      rcases List.mem_cons.1 hd with e | e
      · subst e; exact ⟨i2, fun a => T.lo_le _ _ _⟩
      · exact i3 d e
    have diff : ∀ F₁ F₂, Φ F₁ - Φ F₂ = ∑ g ∈ S, (1 - ρ g) * (F₁ g - F₂ g) := fun F₁ F₂ => by simp only [hΦ]; rw [← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
    have pos : ∀ l' : List (G × (A → ℝ)), (∀ d ∈ l', ∀ a, lo ≤ d.2 a) → 0 ≤ Φ (back Q left l' h.2.2.1) := fun l' hl' => sum_nonneg fun g _ => mul_nonneg (sub_nonneg.2 (hρ1 g)) (sub_nonneg.2 (back_ge l' _ (fun d hd F' hF' => lowS d.2 (hl' d hd) d.1 F' hF') i4 g))
    refine ⟨?_, pos _ fun d hd => (hmem d hd).2, ?_⟩
    · have := falls hρ0 hρ1 (F₀ := h.2.2.1) h.2.2.2 (h.1, I.hope h.2.1 h.1) h.2.2.1 0 (fun d hd => (hmem d hd).1) (i1 _) (fun _ => le_rfl) (fun _ _ => rfl) le_rfl (by rw [sub_zero])
      rw [add_zero] at this; rw [diff]; exact this
    · rcases hlist : h.2.2.2 with _ | ⟨d, l'⟩
      · simpa [back] using pos [] (by simp)
      · have w := i1 (I.hope h.2.1 h.1)
        rw [hlist] at w i3
        have := falls hρ0 hρ1 (F₀ := h.2.2.1) l' d h.2.2.1 0 (fun d hd => (i3 d hd).1) w.2.2 (fun _ => le_rfl) (fun _ _ => rfl) le_rfl (by rw [sub_zero])
        rw [add_zero, ← diff] at this
        linarith [pos (d :: l') fun d hd => (i3 d hd).2]
  have cost0 : ∀ n h, Some l N x₁ n h → 0 ≤ toll l π ex n h := toll_nonneg fun n h hh => T.ex_nn n h hh
  have key : ∀ n (m : ℕ) h, n = m * H + left h.1 + 1 → Some l N x₁ n h → (∀ g, plan Q W.r (left g + 1) g ≤ h.2.2.1 g) → (∀ d ∈ h.2.2.2, ∀ a, W.r d.1 a ≤ d.2 a) →
      m * F + h.2.2.1 h.1 - earn l π n h ≤ toll l π ex n h + Φ h.2.2.1 - (h.2.2.2.map (gap Q left h.2.2.1)).sum + n * R * bad n h := by
    intro n
    induction n with
    | zero => intro m h h1; omega
    | succ n ih =>
      intro m h h1 hh hP hU
      by_cases hG : Good h.2.1
      swap
      · -- a memory that fails: count the rest as lost
        have b1 := T.fails _ _ hh hG
        have b2 := earn_lo (n + 1) h
        have b3 : h.2.2.1 h.1 ≤ (left h.1 + 1) * (lo + R) := (inv hh).2.2.2.2.2 h.1
        have b4 : (m : ℝ) * F ≤ m * (H * (lo + R)) := by
          rcases Nat.eq_zero_or_pos m with e' | e'
          · rw [e']; simp
          · refine mul_le_mul_of_nonneg_left ?_ m.cast_nonneg
            by_contra hc
            have h5 : ∀ g, left g ≠ 0 := fun g hg => hc (hF' g hg)
            have : ∀ k g, k ≤ left g := fun k => by
              induction k with
              | zero => intro g; exact Nat.zero_le _
              | succ k ihk =>
                intro g
                obtain ⟨x, hx⟩ : ∃ x, 0 < Q.c g (Classical.arbitrary A) x := by
                  by_contra hc'; push Not at hc'
                  have := sum_nonpos fun x (_ : x ∈ univ) => hc' x
                  rw [Q.one] at this; linarith
                have := K.tick g _ x hx (Nat.pos_of_ne_zero (h5 g))
                have := ihk (Q.go g (Classical.arbitrary A) x); omega
            exact absurd (K.lt h.1) (not_lt.2 (this H h.1))
        have b5 : ((n + 1 : ℕ) : ℝ) = m * H + left h.1 + 1 := by exact_mod_cast h1
        have b6 : ((n + 1 : ℕ) : ℝ) * R * 1 ≤ ((n + 1 : ℕ) : ℝ) * R * bad (n + 1) h := mul_le_mul_of_nonneg_left b1 (by positivity)
        have b7 := cost0 _ _ hh
        have b8 := (pays hh).2.2
        have b9 : (m : ℝ) * (H * (lo + R)) + (left h.1 + 1) * (lo + R) = ((n + 1 : ℕ) : ℝ) * lo + ((n + 1 : ℕ) : ℝ) * R := by rw [b5]; ring
        linarith
      · set a := π n h with ha
        have hU' : ∀ d ∈ (h.1, I.hope h.2.1 h.1) :: h.2.2.2, ∀ a, W.r d.1 a ≤ d.2 a := fun d hd => by
          rcases List.mem_cons.1 hd with e | e
          · subst e; exact T.above _ hG _
          · exact hU d e
        have e1 : earn l π (n + 1) h = W.r h.1 a + ∑ o, W.p h.1 a o * earn l π n (l.next h a o) := by simp only [earn, mul_add, sum_add_distrib, World.r]; rfl
        have e2 : toll l π ex (n + 1) h = ex n h + ∑ o, W.p h.1 a o * toll l π ex n (l.next h a o) := rfl
        have o1 : top (said Q left h.2.2.1 (I.hope h.2.1 h.1)) h.1 = I.hope h.2.1 h.1 a + if left h.1 = 0 then 0 else ahead Q h.2.2.1 h.1 a := (Episodes.best_top _ _).symm
        have o2 := T.doubt n h hh hG
        rw [← hπ, ← ha] at o2
        have bf : n * R * ∑ o, W.p h.1 a o * bad n (l.next h a o) ≤ (n + 1) * R * bad (n + 1) h := by
          have := mul_le_mul_of_nonneg_left (T.fair n h hh) (by positivity : 0 ≤ (n : ℝ) * R)
          have := mul_nonneg hR (T.bad_nn (n + 1) h)
          linarith
        have step : ∀ (m' : ℕ) (F' : G → ℝ) (c : ℝ), (∀ o, 0 < W.p h.1 a o → m' * F + F' (W.come h.1 a o) - earn l π n (l.next h a o) ≤ toll l π ex n (l.next h a o) + c + n * R * bad n (l.next h a o)) →
            m' * F + ∑ o, W.p h.1 a o * F' (W.come h.1 a o) - ∑ o, W.p h.1 a o * earn l π n (l.next h a o) ≤ ∑ o, W.p h.1 a o * toll l π ex n (l.next h a o) + c + n * R * ∑ o, W.p h.1 a o * bad n (l.next h a o) := fun m' F' c hm => by
          have : ∑ o, W.p h.1 a o * (m' * F + F' (W.come h.1 a o) - earn l π n (l.next h a o)) ≤ ∑ o, W.p h.1 a o * (toll l π ex n (l.next h a o) + c + n * R * bad n (l.next h a o)) := sum_le_sum fun o _ => by
            rcases (W.nn h.1 a o).eq_or_lt with e | e
            · rw [← e, zero_mul, zero_mul]
            · exact mul_le_mul_of_nonneg_left (hm o e) e.le
          simpa only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, W.one, one_mul, mul_left_comm _ ((n : ℝ) * R), ← mul_sum] using this
        obtain ⟨p1, p2, -⟩ := pays hh
        rw [List.map_cons, List.sum_cons, gap, o1] at p1
        rw [e1, e2]
        rcases Nat.eq_zero_or_pos (left h.1) with hl0 | hl0
        · set F' := back Q left ((h.1, I.hope h.2.1 h.1) :: h.2.2.2) h.2.2.1 with hF'd
          have en : ∀ o, l.next h a o = (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), F', []) := fun o => by simp only [hl, lives, ite_eq_left hl0]; rfl
          rw [ite_eq_left hl0, add_zero] at p1
          have hP' : ∀ g, plan Q W.r (left g + 1) g ≤ F' g := back_ge _ _ (fun d hd F'' hF'' => planS d.2 d.1 (hU' d hd) F'' hF'') hP
          rcases m with _ | m
          · have : n = 0 := by omega
            subst this
            have := mul_nonneg hR (T.bad_nn 1 h)
            simp only [earn, toll, mul_zero, sum_const_zero]; push_cast; linarith
          · have h3 := step m F' (Φ F') fun o ho => by
              have h2 := (come_left K ho).2 hl0
              have h4 := ih m (l.next h a o) (by rw [en o]; simp only; rw [add_assoc, h2]; rw [hl0] at h1; linarith [Nat.succ_mul m H]) (hh.next trivial ho) (by rw [en o]; exact hP') (by rw [en o]; intro d hd; exact absurd hd List.not_mem_nil)
              have e3 : (l.next h a o).2.2.1 = F' := by rw [en o]
              have e4 : (l.next h a o).2.2.2 = [] := by rw [en o]
              have e5 : (l.next h a o).1 = W.come h.1 a o := rfl
              rw [e3, e4, e5, List.map_nil, List.sum_nil, sub_zero] at h4
              exact h4
            have h4 : F ≤ ∑ o, W.p h.1 a o * F' (W.come h.1 a o) := by
              rw [← hF h.1 a hl0, ← W.moves]
              refine sum_le_sum fun o _ => ?_
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · have := hP' (W.come h.1 a o)
                rw [(come_left K e).2 hl0] at this
                exact mul_le_mul_of_nonneg_left this e.le
            push_cast; linarith
        · have en : ∀ o, l.next h a o = (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), h.2.2.1, (h.1, I.hope h.2.1 h.1) :: h.2.2.2) := fun o => by simp only [hl, lives, ite_eq_right hl0.ne']
          have h3 := step m h.2.2.1 (Φ h.2.2.1 - ((h.2.2.1 h.1 - (I.hope h.2.1 h.1 a + ahead Q h.2.2.1 h.1 a)) + (h.2.2.2.map (gap Q left h.2.2.1)).sum)) fun o ho => by
            have h2 := (come_left K ho).1 hl0
            have h4 := ih m (l.next h a o) (by rw [en o]; simp only; omega) (hh.next trivial ho) (by rw [en o]; exact hP) (by rw [en o]; exact hU')
            have e3 : (l.next h a o).2.2.1 = h.2.2.1 := by rw [en o]
            have e4 : (l.next h a o).2.2.2 = (h.1, I.hope h.2.1 h.1) :: h.2.2.2 := by rw [en o]
            have e5 : (l.next h a o).1 = W.come h.1 a o := rfl
            rw [e3, e4, e5, List.map_cons, List.sum_cons, gap, o1, ite_eq_right hl0.ne'] at h4
            linarith
          have h4 : ∑ o, W.p h.1 a o * h.2.2.1 (W.come h.1 a o) = ahead Q h.2.2.1 h.1 a := W.moves _ _ _
          push_cast; linarith
  have hN' : N = m * H + left g₀ + 1 := by rw [hN, Nat.succ_mul, add_assoc, h0]
  have top0 : ∀ g, plan Q W.r (left g + 1) g ≤ most left (lo + R) g := fun g => by have := pl (left g + 1) g; unfold most; push_cast at this; exact this
  have h1 := key N m x₁ hN' .start top0 (fun d hd => absurd hd List.not_mem_nil)
  have h2 := other_top K hF C σ N m x₀ (by rw [hx]; exact hN')
  have h3 := top0 g₀
  have h4 : Φ (most left (lo + R)) = R * ∑ g ∈ S, (1 - ρ g) * ((left g : ℝ) + 1) := by simp only [hΦ, most]; rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  rw [hx] at h2
  simp only [hx₁, List.map_nil, List.sum_nil, sub_zero] at h1
  rw [h4] at h1
  linarith
end Back

section BackFilter
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] [DecidableEq G] {k : Type*} [Fintype k] [DecidableEq k] {Q : Map G A X} {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E : ℝ} {N H m : ℕ} {left : G → ℕ} {g₀ : G} {ρ : G → ℝ}

/-- What the own act tells, in nats. -/
noncomputable def learnt (Q : Map G A X) (left : G → ℕ) (φ : G → A → k → ℝ) (I : Mind G A (Matrix k k ℝ × (k → ℝ))) (v : ℝ) (n : ℕ) (h : BRec G A (Matrix k k ℝ × (k → ℝ))) : ℝ :=
  Real.log (1 + φ h.1 (picks Q left I n h) ⬝ᵥ h.2.1.1 *ᵥ φ h.1 (picks Q left I n h) / v)

/-- The filter meets `Hopeful`; the steps are those of `KeptLead.filter_hopes`. -/
theorem filter_hopeful [Nonempty k] (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (F₀ : G → ℝ) :
    ∃ bad : ℕ → BRec G A (Matrix k k ℝ × (k → ℝ)) → ℝ,
      Hopeful W left (filter φ v ζ E lo R) lo R (g₀, (1, 0), F₀, []) N (fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E)
        (fun n h => R / Real.log 2 * learnt Q left φ (filter φ v ζ E lo R) v n h + 2 * √(v * E / Real.log 2) * √(learnt Q left φ (filter φ v ζ E lo R) v n h) + 2 * ζ) bad ∧
      N * bad N (g₀, (1, 0), F₀, []) ≤ 1 ∧
      (∀ n h, Some (lives W left (filter φ v ζ E lo R)) N (g₀, (1, 0), F₀, []) (n + 1) h → 0 ≤ learnt Q left φ (filter φ v ζ E lo R) v n h) ∧
      toll (lives W left (filter φ v ζ E lo R)) (picks Q left (filter φ v ζ E lo R)) (learnt Q left φ (filter φ v ζ E lo R) v) N (g₀, (1, 0), F₀, []) ≤ nats k B v N := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  set I := filter φ v ζ E lo R with hI
  set l := lives W left I with hl
  set π := picks (M := Matrix k k ℝ × (k → ℝ)) Q left I with hπ
  set x₁ : BRec G A (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), F₀, []) with hx₁
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : BRec G A (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  set bad : ℕ → BRec G A (Matrix k k ℝ × (k → ℝ)) → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have cutlo : ∀ μ g a, lo ≤ I.hope μ g a := fun _ _ _ => cut_low _ _ _
  have cuthi : ∀ μ g a, I.hope μ g a ≤ lo + R := fun _ _ _ => cut_top hR0 _
  have les0 : ∀ n h, Some l N x₁ (n + 1) h → 0 ≤ learnt Q left φ I v n h := fun n h hh => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (Mm.pos hv hh) _) hv.le))
  have fails : ∀ n h, Some l N x₁ n h → ¬F h.2.1 → 1 ≤ bad n h := fun n h hh hn => by
    have h1 : E < Belief.energy h.2.1.1 h.2.1.2 w := not_le.1 fun hle => hn ⟨Mm.pos hv hh, hle⟩
    have h2 := Mm.nats_le hv hB0 Rd.key hh
    have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  refine ⟨bad, ⟨cutlo, fun μ hμ g a => ?_, fun n h hh hG => ?_, fun n h hh => ?_, fun n h => by simp only [hbad]; positivity, fails, fun n h hh => ?_⟩, ?_, les0, ?_⟩
  · have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  · -- the doubt at the own act
    set a := π n h
    have n0 : 0 ≤ learnt Q left φ I v n h := les0 n h hh
    have c1 : 0 ≤ R / Real.log 2 * learnt Q left φ I v n h := by positivity
    have c2 : 0 ≤ 2 * √(v * E / Real.log 2) * √(learnt Q left φ I v n h) := by positivity
    set z := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hz
    have hz0 : 0 ≤ z := Gaussian.form_nonneg hG.1 _
    have hlz : learnt Q left φ I v n h = Real.log (1 + z / v) := rfl
    rcases le_or_gt z v with hzv | hzv
    · have hch : z ≤ v * learnt Q left φ I v n h / Real.log 2 := by
        have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 two_pos) (sub_nonneg.2 ((div_le_one hv).2 hzv)) (div_nonneg hz0 hv.le) (by ring)
        simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h1
        rw [show (1 - z / v) * 1 + z / v * 2 = 1 + z / v by ring, ← hlz] at h1
        rw [le_div_iff₀ hl2]
        calc z * Real.log 2 = v * (z / v * Real.log 2) := by field_simp
          _ ≤ _ := mul_le_mul_of_nonneg_left h1 hv.le
      have h1 := (abs_le.1 (two _ hG h.1 a)).2
      have h2 := (abs_le.1 (hr' h.1 a)).1
      have h3 : √E * √z ≤ √(v * E / Real.log 2) * √(learnt Q left φ I v n h) := by
        rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by positivity)]
        refine Real.sqrt_le_sqrt ((mul_le_mul_of_nonneg_left hch hE0).trans (le_of_eq (by ring)))
      rw [dotProduct_sub] at h1
      have h4 : I.hope h.2.1 h.1 a - W.r h.1 a ≤ 2 * √(v * E / Real.log 2) * √(learnt Q left φ I v n h) + 2 * ζ := cut_sub (hlo _ _) (by linarith) (by positivity)
      linarith
    · have h1 : Real.log 2 ≤ learnt Q left φ I v n h := Real.log_le_log two_pos (by have := (one_lt_div hv).2 hzv; linarith)
      have h2 : R ≤ R / Real.log 2 * learnt Q left φ I v n h := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hl2]; exact mul_le_mul_of_nonneg_left h1 hR0
      linarith [cuthi h.2.1 h.1 a, hlo h.1 a]
  · have := les0 n h hh; positivity
  · have h1 := stake_step Mm hv hY hζ Rd hh (π n h)
    have e1 : ∑ o, W.p h.1 (π n h) o * bad n (l.next h (π n h) o) = 1 / N * ∑ o, W.p h.1 (π n h) o * Real.exp (st n (l.next h (π n h) o)) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hbad]; ring
    exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity))
  · simp only [hbad]
    rw [← mul_assoc, mul_one_div_cancel hN'.ne', one_mul]
    refine Real.exp_le_one_iff.2 ?_
    simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)
  · have h1 := Mm.taught (π := π) hv hB0 Rd.key N _ .start
    have h2 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h2
    simp only [neg_dotProduct, mulVec_neg, dotProduct_neg, neg_neg] at h1
    exact h1.trans h2

/-- **One backup for each act, written from the episode's end, by the filter's hope.** `KeptLead.one_backup` with `1 - ρ` in its sum over places; the work is the same. -/
theorem one_sweep [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hρ0 : ∀ g, 0 ≤ ρ g) (hρ1 : ∀ g, ρ g ≤ 1) (hρs : ∀ g, left g + 1 = H → ρ g = 0) (hρ : ∀ g a x, left g ≠ 0 → 0 < Q.c g a x → ∀ a', ρ (Q.go g a x) ≤ odds Q g a' (Q.go g a x))
    {P : Finset G} (hP0 : g₀ ∈ P) (hP : ∀ g ∈ P, ∀ a x, 0 < Q.c g a x → Q.go g a x ∈ P)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (lives W left (filter φ v ζ E lo R)) (picks Q left (filter φ v ζ E lo R)) N (g₀, (1, 0), most left (lo + R), []) ≤
      2 * √(v * E / Real.log 2) * √(N * nats k B v N) + 2 * N * ζ + R / Real.log 2 * nats k B v N + R * ∑ g ∈ P, (1 - ρ g) * ((left g : ℝ) + 1) + R := by
  have hN0 : 0 < N := by rw [hN]; exact Nat.mul_pos m.succ_pos (by omega)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  obtain ⟨bad, T, t1, t2, t3⟩ := filter_hopeful (left := left) (g₀ := g₀) hN0 hv hY hr' hc hS hB hE hlo hhi (most left (lo + R))
  refine (back_along K T hlo hhi hρ0 hρ1 hρs hρ hP0 hP hN h0 C σ hx).trans ?_
  have t4 := toll_root (L := lives W left (filter φ v ζ E lo R)) (π := picks Q left (filter φ v ζ E lo R)) (N := N) (fun n h hh => t2 n h (some_way hh)) t3 (nats_nonneg hv hB0 N)
  rw [toll_add, toll_add, toll_mul, toll_mul, toll_const]
  have h1 := mul_le_mul_of_nonneg_left t4 (by positivity : 0 ≤ 2 * √(v * E / Real.log 2))
  have h2 := mul_le_mul_of_nonneg_left t3 (div_nonneg hR0 (Real.log_nonneg one_le_two))
  have h3 := mul_le_mul_of_nonneg_left t1 hR0
  linarith
end BackFilter

/-! ### The doubt is on the act that leads there -/

section Unread
variable {P A X Y : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A] {j : Type*} [Fintype j] [DecidableEq j]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {χ : P → A → j → ℝ} {v E ε lo R Θ : ℝ} {S : List (P × A)} {u r : P × Fin (H + 1) → A → ℝ}

/-- **No act is told less than it pays and leads to**, whatever has been done and listed: also where the act's own pay is known and the place it leads to was never come to. So what `unread` does (`review/untilwrong/UntilWrongKept2.lean`) can't befall this agent. -/
theorem on_the_act (hv : 0 < v) (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ ε) (hE : Θ ^ 2 + S.length * (ε ^ 2 / v) ≤ E) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (hr : ∀ g a, r g a ≤ u g a) {l : ℕ} {i : Fin (H + 1)} (hi : i.val = l + 1) (x : P) (a : A) :
    r (x, i) a + ahead Q₀ (fun y => plan (rounds Q₀ H s b h0 h1) r (l + 1) (y, Fin.ofNat (H + 1) l)) x a ≤ tells Q₀ H χ v E ε lo R S u (x, i) a := by
  have hl : l + 1 ≤ H := by omega
  have h2 := ahead_mono (Q := Q₀) (f := fun y => plan (rounds Q₀ H s b h0 h1) r (l + 1) (y, Fin.ofNat (H + 1) l)) (f' := top (told Q₀ H χ v E ε lo R S u l)) (fun y => by
    have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
    have := over_plan (s := s) (b := b) (h0 := h0) (h1 := h1) hv hR hC hE hu hr l (Fin.ofNat (H + 1) l) y e
    rwa [tells_top, e] at this) x a
  simp only [tells, hi]
  linarith [hr (x, i) a, (after_near hv hR hC hE hu hl x a).1]

/-- A key that nothing listed touches has all its doubt still. -/
theorem unmet {f : j → ℝ} : ∀ S : List (P × A), (∀ e ∈ S, f ⬝ᵥ χ e.1 e.2 = 0) → cov v χ S *ᵥ f = f
  | [], _ => by simp [cov]
  | e :: S, h => by
    have h1 := unmet S fun d hd => h d (List.mem_cons_of_mem _ hd)
    have h2 : χ e.1 e.2 ⬝ᵥ f = 0 := by rw [dotProduct_comm]; exact h e List.mem_cons_self
    simp [cov, Belief.stepP, Belief.kda, Belief.gain, Matrix.sub_mulVec, Matrix.vecMulVec_mulVec, ← Matrix.mulVec_mulVec, h1, h2, Matrix.smul_mulVec]
end Unread

/-! ### Keys that do -/

/-- **One key for each place and act reads what follows exactly**, for any body with finitely many places. So the places aren't left out: `keyed_loss` counts `|P| |A|` there, and not once more for each number of acts left. -/
theorem own_keys {P A X : Type*} [Fintype X] [Fintype P] [Fintype A] [DecidableEq P] [DecidableEq A] (Q₀ : Map P A X) (H : ℕ) {lo R : ℝ} (hlo : 0 ≤ lo) (hR : 0 ≤ R) :
    Linear Q₀ (fun x a => Pi.single (x, a) (1 : ℝ) : P → A → P × A → ℝ) H lo R (√(Fintype.card P * Fintype.card A) * (H * (lo + R))) 0 := fun l hl f hf => by
  refine ⟨fun e => ahead Q₀ f e.1 e.2, ?_, fun x a => by simp⟩
  have h : ∀ e : P × A, ahead Q₀ f e.1 e.2 * ahead Q₀ f e.1 e.2 ≤ (H * (lo + R)) ^ 2 := fun e => by
    have h1 := ahead_mono (Q := Q₀) (fun x => (hf x).1) e.1 e.2
    have h2 := ahead_mono (Q := Q₀) (fun x => (hf x).2) e.1 e.2
    rw [ahead_const] at h1 h2
    have h3 : (l : ℝ) * (lo + R) ≤ H * (lo + R) := mul_le_mul_of_nonneg_right (by exact_mod_cast hl) (by positivity)
    have h4 : 0 ≤ (l : ℝ) * lo := by positivity
    rw [← sq]; exact pow_le_pow_left₀ (h4.trans h1) (h2.trans h3) 2
  calc _ ≤ ∑ _e : P × A, (H * (lo + R)) ^ 2 := sum_le_sum fun e _ => h e
    _ = _ := by rw [mul_pow (√_), Real.sq_sqrt (by positivity), sum_const, nsmul_eq_mul, card_univ, Fintype.card_prod]; push_cast; ring

/-! ### Which write -/

namespace Fails

/-- The door, or a room. Any act at the door leads to its room, any act in a room to the door. -/
def hall : Map (Option (Fin 3)) (Fin 3) Unit where
  c _ _ _ := 1
  go g a _ := if g = none then some a else none
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- What an act at the door comes to: nothing, a half, a quarter. All of it is known. -/
noncomputable def worth' : Fin 3 → ℝ := ![0, 1 / 2, 1 / 4]
/-- The first two pay it in the room; the third at the door. -/
noncomputable def fees (g : Option (Fin 3)) (a : Fin 3) : ℝ := match g with | none => if a = 2 then 1 / 4 else 0 | some i => if i = 1 then 1 / 2 else 0

noncomputable def inn : World hall Unit where
  p := hall.c
  pay g a _ := fees g a
  come := hall.go
  nn := hall.nn
  one := hall.one
  moves _ _ _ := rfl

/-- The keys of what follows an act at the door: the first two share one. `(0, 1 / 2)` reads all three right. -/
def keys : Fin 3 → Fin 2 → ℝ := ![![1, 0], ![1, 1], ![0, 0]]
lemma keys_right (a : Fin 3) : fees none a + keys a ⬝ᵥ ![0, 1 / 2] = worth' a := by fin_cases a <;> simp [fees, keys, worth']

/-- What the critic tells. No doubt is left: both keys were met. -/
noncomputable def reads (m : Fin 2 → ℝ) (g : Option (Fin 3)) (a : Fin 3) : ℝ := fees g a + if g = none then keys a ⬝ᵥ m else 0

/-- The life of an agent whose critic is moved at the door by `wr`. -/
noncomputable def stay (wr : (Fin 2 → ℝ) → Fin 3 → Fin 2 → ℝ) : Life (Option (Fin 3) × (Fin 2 → ℝ)) (Fin 3) Unit where
  p h := inn.p h.1
  pay h := inn.pay h.1
  next h a o := (inn.come h.1 a o, if h.1 = none then wr h.2 a else h.2)
  nn _ _ _ := inn.nn _ _ _
  one _ _ := inn.one _ _
noncomputable def does : ℕ → Option (Fin 3) × (Fin 2 → ℝ) → Fin 3 := fun _ h => best (reads h.2) h.1

/-- An act told more than the others, and a critic it doesn't move: it is done for ever. -/
lemma for_ever {wr : (Fin 2 → ℝ) → Fin 3 → Fin 2 → ℝ} {m : Fin 2 → ℝ} {a : Fin 3} (hm : wr m a = m) (ha : ∀ a' ≠ a, reads m none a' < reads m none a) (n : ℕ) : earn (stay wr) does (2 * n) (none, m) = n * worth' a := by
  induction n with
  | zero => simp [earn]
  | succ n ih =>
    have pick : ∀ k, does k (none, m) = a := fun k => by
      by_contra e
      have h3 := le_top (reads m) none a
      rw [← Episodes.best_top] at h3
      exact absurd (ha _ e) (not_lt.2 h3)
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
    simp only [pick, univ_unique, sum_singleton]
    have e1 : (stay wr).next (none, m) a default = (some a, m) := by simp [stay, inn, hall, hm]
    have e2 : ∀ a', (stay wr).next (some a, m) a' default = (none, m) := fun a' => by simp [stay, inn, hall]
    rw [e1, earn]
    simp only [univ_unique, sum_singleton]
    rw [e2, ih]
    push_cast
    fin_cases a <;> simp [stay, inn, hall, fees, worth'] <;> ring

/-- A write of `t` at the key `f`, moving the weights along `d` until `f` reads `t`. -/
noncomputable def along (d f : Fin 2 → ℝ) (t : ℝ) (m : Fin 2 → ℝ) : Fin 2 → ℝ := m + ((t - f ⬝ᵥ m) / (f ⬝ᵥ d)) • d

/-- What a filter writes there: the first act when its room is still hoped to pay 1, the second when its room is known. The second is written along what is still unknown of its key, `(0, 1)`. -/
theorem two_writes : along ![0, 1] (keys 1) (1 / 2) (along (keys 0) (keys 0) 1 0) = ![1, -1 / 2] := by
  ext i; fin_cases i <;> simp [along, keys]; norm_num

/-- What follows an act at the door, as known today. -/
noncomputable def follows : Fin 3 → ℝ := ![0, 1 / 2, 0]

/-- The best is the second act, a half an episode. -/
lemma always (wr : (Fin 2 → ℝ) → Fin 3 → Fin 2 → ℝ) (n : ℕ) : ∀ m, earn (stay wr) (fun _ _ => 1) (2 * n) (none, m) = n * (1 / 2) := by
  induction n with
  | zero => intro m; simp [earn]
  | succ n ih =>
    intro m
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
    simp only [univ_unique, sum_singleton]
    rw [show (stay wr).next (none, m) 1 default = (some 1, wr m 1) by simp [stay, inn, hall], earn]
    simp only [univ_unique, sum_singleton]
    rw [show (stay wr).next (some 1, wr m 1) 1 default = (none, wr m 1) by simp [stay, inn, hall], ih]
    push_cast; simp [stay, inn, hall, fees]; ring

/-- **Told once and not again, a critic is too high for ever.** What the first act leads to was hoped to pay 1 when it was written; it pays nothing. No doubt is left, so nothing is written: all is lost. -/
theorem told_once (n : ℕ) : earn (stay fun m _ => m) does (2 * n) (none, ![1, -1 / 2]) = 0 := by
  rw [for_ever (a := 0) rfl fun a ha => by fin_cases a <;> simp_all [reads, fees, keys] <;> norm_num]; simp [worth']

/-- **Set right at the own key only, it is too low elsewhere for ever.** The first act is written again, along its own key, to what its room is now known to pay. That key now reads right, 0; the second, which shares it, reads `-1 / 2` for its half, though it was written right and nothing of it has changed. It is never done again, so never mended: half of all is lost. The third act's writes move nothing. -/
theorem replaced (n : ℕ) : along (keys 0) (keys 0) (follows 0) ![1, -1 / 2] = ![0, -1 / 2] ∧
    earn (stay fun m a => along (keys a) (keys a) (follows a) m) does (2 * n) (none, ![0, -1 / 2]) = n * (1 / 4) := by
  constructor
  · ext i; fin_cases i <;> simp [along, keys, follows]
  · rw [for_ever (a := 2) (by ext i; fin_cases i <;> simp [along, keys]) fun a ha => by fin_cases a <;> simp_all [reads, fees, keys]; norm_num]; simp [worth']

/-- **Both read anew, with what is known today, it is right**, and stays so. -/
theorem anew (n : ℕ) : along ![0, 1] (keys 1) (follows 1) (along (keys 0) (keys 0) (follows 0) 0) = ![0, 1 / 2] ∧
    earn (stay fun m a => along (keys a) (keys a) (follows a) m) does (2 * n) (none, ![0, 1 / 2]) = n * (1 / 2) := by
  constructor
  · ext i; fin_cases i <;> simp [along, keys, follows]
  · rw [for_ever (a := 1) (by ext i; fin_cases i <;> simp [along, keys, follows]) fun a ha => by fin_cases a <;> simp_all [reads, fees, keys]; norm_num]; simp [worth']

/-- **Too high isn't safe where keys are shared**: with one key told `e` too much and another right, what lies along their difference is told `e` too little. -/
theorem low_by_mix {j : Type*} [Fintype j] {f f' m : j → ℝ} {t t' e : ℝ} (h : f ⬝ᵥ m = t + e) (h' : f' ⬝ᵥ m = t') : (f' - f) ⬝ᵥ m = (t' - t) - e := by
  rw [sub_dotProduct, h, h']; ring
end Fails

end KeyedLead
end Bamdp

#print axioms Bamdp.KeyedLead.Breaks.loss
#print axioms Bamdp.KeyedLead.keyed_loss
#print axioms Bamdp.KeyedLead.few_listed
#print axioms Bamdp.KeyedLead.on_the_act
#print axioms Bamdp.KeyedLead.unmet
#print axioms Bamdp.KeyedLead.own_keys
#print axioms Bamdp.KeyedLead.back_along
#print axioms Bamdp.KeyedLead.filter_hopeful
#print axioms Bamdp.KeyedLead.one_sweep
#print axioms Bamdp.KeyedLead.Fails.two_writes
#print axioms Bamdp.KeyedLead.Fails.told_once
#print axioms Bamdp.KeyedLead.Fails.replaced
#print axioms Bamdp.KeyedLead.Fails.anew
#print axioms Bamdp.KeyedLead.Fails.always
#print axioms Bamdp.KeyedLead.Fails.low_by_mix
