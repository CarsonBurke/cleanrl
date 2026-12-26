import BamdpOneVector

/-!
# A life of ordinary episodes

Episodes of `H` acts. After the last the body is put back by a draw from one law, and the memory is carried on. The moves are known, the pay isn't. The place holds how many acts are left, so any body will do (`rounds_clock`): sure moves, rests, traps, gaits.

* **A law to begin by is as good as one place** (`gated_comes`). Put one more place at the end of each episode, a gate where nothing is done. Every way over the acts comes to it, in one act more than an episode at most: `OneVector.Comes`, and what `one_state_swift` asks, hold of themselves. The theorems below need no gate: `Clock` takes the law.
* **What any critic owes** (`owed`). The critic, its memory and the rule for when it is changed may be anything. Three things count, each once, with no factor for time: what it tells too much of its OWN act, over one act; what its word FALLS by at the place come to, when it is changed within an episode; what it tells too little of the place an episode begins at. The last is only what it tells too little of the BEST way's own acts, where that way goes, over one act each (`too_little`). Elsewhere it may say anything.
* **Acts bettered at every act** (`every_act`): for an exact critic the hope's falls count over the acts LEFT of the episode, where `one_state_swift` has `1 + 2 T` and `R (4 + 10 T)`. `falls` has it along the old plan's way and not by the worst.
* **A plan held for the episode, a write at every act** (`episodes`, `episodes_plain`): nothing is owed for changing, so the factor on the hope's moving is 0. With `J = d log (1 + N B / (d v))` the loss is at most
  `2 √(N v E J) + 2 N ζ + R H J / 2 + 2 R`,
  or, for any `θ > 0`, which the agent isn't told, `N (θ + 2 ζ) + R H J / log (1 + R H θ / (v E)) + 2 R`. First the doubt at own acts, by what is known NOW and not when the episode began, with no price for that. Then the episodes in which much is learned, counted as lost whole.
* **For any memory and any critic, wrong ones too** (`Fits`, `Fits.loss`): the count, with no word on filters, tables, vectors or exact plans. A critic may tell `t` too much of its own act, which costs `N t`, and `β` too little of an episode's beginning, which costs `β` an episode. `episodes` is the case of the filter with a cut hope.

What it does not say.
* The plan of an episode is by all places and acts left, solved once an episode and not counted. How to learn such a critic isn't looked at; `Fits` only says what its mistakes cost.
* That planning once an episode is better than at every act isn't shown: these are upper bounds. Where a mistake can be mended within the episode, by a body that comes home in `τ` acts much fewer than `H`, `HeldPlan` and `one_state_swift` with the body's own `τ` may be the smaller ones. With traps they say nothing without the clock.
* The factor `acts left` for acts bettered at every act isn't shown to be needed. What is in the way: a plan is changed before the doubt it hoped to meet later is met, and no nats pay for that. Taken along the old plan's way it is what `falls` says, and I have no count of it that is smaller.
* Some whole episodes are lost by any agent (by hand): `d` doors at the start, one of which pays all the episode, tried one an episode, cost `(d - 1) / 2` episodes in the mean. Whether the `log` can be had for less isn't known here.
* `N` is whole episodes. `S B ζ Y N` are told, for `E`. The pay linear in the keys up to `ζ`. Losses in the mean.
* `OneVector`'s agent isn't covered by `Fits.loss` as it stands: it draws its acts by weights, and here the act told most is taken. Its uncut hope would fit, but its range, of the order `√N`, would stand where `R H` stands. That the exact plans are held by one vector would still need `Carries`.

**Sizes**, over `R N`, `H = 1000`, `R = 2`, `S = B = 1`, `ζ = 0`, best `v` and `θ`. `Y` is the noise of the pay given place and act: 0 is the case of a body all sure (as the limit, `Y > 0` being asked; `v = 10⁻⁸`, the least tried). Computed, not proved. In every one of the `episodes` rows half or more is the episodes counted as lost whole, and at `Y = 0` nearly all: 15 to 22 of them for `d = 10` at `Y = 0`, 39 to 167 at `0.1`, 87 to 986 at `1`.

  | | `Y` | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `d = 64`: `10⁶` | `10⁷` | `10⁸` |
  |---|---|---|---|---|---|---|---|
  | `episodes` | 0 | 0.016 | 0.002 | 0.0002 | 0.09 | 0.011 | 0.001 |
  | `episodes` | 0.01 | 0.030 | 0.005 | 0.0009 | 0.15 | 0.025 | 0.004 |
  | `episodes` | 0.1 | 0.05 | 0.011 | 0.003 | 0.22 | 0.05 | 0.014 |
  | `episodes` | 1 | 0.15 | 0.05 | 0.018 | 0.53 | 0.20 | 0.07 |
  | `one_state_swift`, gate, 10 acts | 0.1 | 0.29 | 0.08 | 0.026 | 0.81 | 0.22 | 0.07 |
  | `one_state_swift`, gate, 10 acts | 1 | 0.55 | 0.20 | 0.07 | 1.1 | 0.47 | 0.18 |
  | `HeldPlan.chancy_near`, `τ = H` | 0.1 | 0.32 | 0.05 | 0.009 | 1.2 | 0.23 | 0.04 |
  | `HeldPlan.chancy_near`, `τ = H` | 1 | 0.41 | 0.11 | 0.033 | 1.3 | 0.41 | 0.14 |

Not new in kind: a hope above the truth, planned backwards once an episode, is what UCRL (Jaksch, Ortner, Auer 2010) and optimistic LSVI (Jin, Yang, Wang, Jordan 2020) do, here for the easier case of known moves; the count of the doubt is that of linear bandits (Abbasi-Yadkori, Pál, Szepesvári 2011), with writes that reach the plan late. All from memory. What one life adds is only that the memory goes on from episode to episode. That bettering acts at every act helps isn't shown.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Episodes
open Ladder LossyMemory Account HeldPlan

/-! ### Ordinary episodes -/

section Clock
variable {G A X : Type*} [Fintype X]

/-- **A body in episodes of `H` acts.** The place holds how many acts are left after this one. The last act of an episode puts the body back by one law, whatever the place and the act. Nothing is asked of the moves in between. -/
structure Clock (Q : Map G A X) (H : ℕ) (left : G → ℕ) : Prop where
  lt : ∀ g, left g < H
  tick : ∀ g a x, 0 < Q.c g a x → 0 < left g → left (Q.go g a x) + 1 = left g
  fresh : ∀ g a x, 0 < Q.c g a x → left g = 0 → left (Q.go g a x) + 1 = H
  law : ∀ g g' a a', left g = 0 → left g' = 0 → ∀ f : G → ℝ, ∑ x, Q.c g a x * f (Q.go g a x) = ∑ x, Q.c g' a' x * f (Q.go g' a' x)

/-- Any body, any `H`, any law to begin by. -/
def rounds {X₀ : Type*} [Fintype X₀] (Q : Map G A X) (H : ℕ) (s : X₀ → ℝ) (b : X₀ → G) (h0 : ∀ y, 0 ≤ s y) (h1 : ∑ y, s y = 1) : Map (G × Fin (H + 1)) A (X × X₀) where
  c g a x := Q.c g.1 a x.1 * s x.2
  go g a x := if g.2.val = 0 then (b x.2, Fin.last H) else (Q.go g.1 a x.1, ⟨g.2.val - 1, by omega⟩)
  nn _ _ _ := mul_nonneg (Q.nn _ _ _) (h0 _)
  one g a := by rw [Fintype.sum_prod_type]; simp only [← mul_sum, h1, mul_one, Q.one]

/-- **Every body is let in**: sure moves, rests, traps, gaits. -/
theorem rounds_clock {X₀ : Type*} [Fintype X₀] (Q : Map G A X) (H : ℕ) (s : X₀ → ℝ) (b : X₀ → G) (h0 : ∀ y, 0 ≤ s y) (h1 : ∑ y, s y = 1) : Clock (rounds Q H s b h0 h1) (H + 1) (fun g => g.2.val) where
  lt g := g.2.isLt
  tick g a x _ hg := by simp only [rounds, ite_eq_right hg.ne']; omega
  fresh g a x _ hg := by simp only [rounds, ite_eq_left hg, Fin.val_last]
  law g g' a a' hg hg' f := by
    have e : ∀ (g : G × Fin (H + 1)) a, g.2.val = 0 → ∑ x, (rounds Q H s b h0 h1).c g a x * f ((rounds Q H s b h0 h1).go g a x) = ∑ y, s y * f (b y, Fin.last H) := fun g a hg => by
      rw [Fintype.sum_prod_type]
      simp only [rounds, ite_eq_left hg, mul_assoc, ← mul_sum]
      rw [← sum_mul, Q.one, one_mul]
    rw [e g a hg, e g' a' hg']
/-- The same body with one more place, a gate at which nothing is done and the body is put back: `H + 1` acts, then the gate. -/
def gated {X₀ : Type*} [Fintype X₀] (Q : Map G A X) (H : ℕ) (s : X₀ → ℝ) (b : X₀ → G) (h0 : ∀ y, 0 ≤ s y) (h1 : ∑ y, s y = 1) : Map (Option (G × Fin (H + 1))) A (X × X₀) where
  c g a x := (g.elim (Q.c (b x.2) a x.1) fun g => Q.c g.1 a x.1) * s x.2
  go g _a x := g.elim (some (b x.2, Fin.last H)) fun g => if g.2.val = 0 then none else some (Q.go g.1 _a x.1, ⟨g.2.val - 1, by omega⟩)
  nn g _ _ := mul_nonneg (by cases g <;> exact Q.nn _ _ _) (h0 _)
  one g a := by
    rw [Fintype.sum_prod_type_right]
    cases g <;> simp only [Option.elim_none, Option.elim_some, ← sum_mul, Q.one, one_mul, h1]

/-- **A law to begin by is as good as one place.** Every way over the acts comes to the gate, in `H + 2` acts at most: what `OneVector` and the reader's `one_state_swift` ask of the ways holds of itself. -/
theorem gated_comes [Fintype A] {X₀ : Type*} [Fintype X₀] (Q : Map G A X) (H : ℕ) (s : X₀ → ℝ) (b : X₀ → G) (h0 : ∀ y, 0 ≤ s y) (h1 : ∑ y, s y = 1) {π : Option (G × Fin (H + 1)) → A → ℝ} (hπ : SlowActs.IsWay π) :
    OneVector.Comes (gated Q H s b h0 h1) π none (H + 2) := by
  have le : ∀ (f : Option (G × Fin (H + 1)) → ℝ) (c : ℝ) g, (∀ a x, f ((gated Q H s b h0 h1).go g a x) ≤ c) → SlowActs.push (gated Q H s b h0 h1) π f g ≤ c := fun f c g h => by
    calc SlowActs.push (gated Q H s b h0 h1) π f g ≤ ∑ a, π g a * c := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (by
          calc _ ≤ ∑ x, (gated Q H s b h0 h1).c g a x * c := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (h a x) ((gated Q H s b h0 h1).nn g a x)
            _ = c := by rw [← sum_mul, (gated Q H s b h0 h1).one, one_mul]) (hπ.nn g a)
      _ = c := by rw [← sum_mul, hπ.one, one_mul]
  refine ⟨fun g => g.elim (H + 2) fun g => g.2.val + 1, fun g => ?_, fun g => ?_⟩
  · rcases g with _ | g
    · simp only [Option.elim_none]; exact ⟨by positivity, le_rfl⟩
    · have : (g.2.val : ℝ) ≤ H := by exact_mod_cast Nat.lt_succ_iff.1 g.2.isLt
      simp only [Option.elim_some]; exact ⟨by positivity, by linarith⟩
  · rcases g with _ | g
    · have := le (SlowActs.off none fun g => g.elim ((H : ℝ) + 2) fun g => g.2.val + 1) (H + 1) none fun a x => by simp [gated, SlowActs.off]
      simp only [Option.elim_none]; linarith
    · have := le (SlowActs.off none fun g => g.elim ((H : ℝ) + 2) fun g => g.2.val + 1) g.2.val (some g) fun a x => by
        by_cases e : g.2.val = 0
        · simp [gated, SlowActs.off, show g.2 = 0 from Fin.ext e]
        · have e' : g.2 ≠ 0 := fun h => e (by rw [h]; rfl)
          have : ((g.2.val - 1 : ℕ) : ℝ) + 1 = g.2.val := by exact_mod_cast Nat.sub_add_cancel (Nat.pos_of_ne_zero e)
          simp [gated, SlowActs.off, e', this]
      simp only [Option.elim_some]; linarith
end Clock

/-! ### What any critic owes -/

section Critic
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

/-- The life of one who acts by a held memory. `hold` says what is held next, from the place it was at, what it held and what is written now. -/
noncomputable def life (W : World Q O) (write : M → G → A → ℝ → M) (hold : G → M → M → M) : Life (G × M × M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, write h.2.1 h.1 a (W.pay h.1 a o), hold h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)))
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

/-- The most that is told of any act at a place. -/
noncomputable def top (q : G → A → ℝ) (g : G) : ℝ := univ.sup' univ_nonempty (q g)
lemma best_ex (q : G → A → ℝ) (g : G) : ∃ a, top q g = q g a := by
  obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (q g); exact ⟨a, ha⟩
/-- An act it is told of. -/
noncomputable def best (q : G → A → ℝ) (g : G) : A := (best_ex q g).choose
lemma best_top (q : G → A → ℝ) (g : G) : q g (best q g) = top q g := (best_ex q g).choose_spec.symm
lemma le_top (q : G → A → ℝ) (g : G) (a : A) : q g a ≤ top q g := le_sup' (q g) (mem_univ a)

/-- **By how much more is told of an act than it pays and leads to**, by the critic's own word on the next place; past the end of the episode there is nothing. One act, no more. -/
noncomputable def excess (Q : Map G A X) (left : G → ℕ) (r q : G → A → ℝ) (g : G) (a : A) : ℝ := q g a - (r g a + if left g = 0 then 0 else ∑ x, Q.c g a x * top q (Q.go g a x))

/-- The act of an agent whose critic is `tell`. -/
noncomputable def act (tell : M → G → A → ℝ) : ℕ → G × M × M → A := fun _ h => best (tell h.2.2) h.1

/-- What is owed at a write. Within an episode: by how much the critic's word FALLS at the place come to. At its end: by how much too little it tells of the place the next one begins at. -/
noncomputable def turn (W : World Q O) (write : M → G → A → ℝ → M) (hold : G → M → M → M) (left : G → ℕ) (tell : M → G → A → ℝ) (miss : M → G → ℝ) (n : ℕ) (h : G × M × M) (a : A) : ℝ :=
  if left h.1 = 0 then (if n = 0 then 0 else ∑ o, W.p h.1 a o * miss (hold h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o))) (W.come h.1 a o))
  else ∑ o, W.p h.1 a o * (top (tell h.2.2) (W.come h.1 a o) - top (tell (hold h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)))) (W.come h.1 a o))

lemma come_left (K : Clock Q H left) {g : G} {a : A} {o : O} (ho : 0 < W.p g a o) : (0 < left g → left (W.come g a o) + 1 = left g) ∧ (left g = 0 → left (W.come g a o) + 1 = H) := by
  have h : ∀ P : G → Prop, (∀ x, 0 < Q.c g a x → P (Q.go g a x)) → P (W.come g a o) := fun P hP => by
    classical
    by_contra hc
    have h1 := W.moves g a fun g => if P g then 0 else 1
    have h2 : ∑ x, Q.c g a x * (if P (Q.go g a x) then (0 : ℝ) else 1) = 0 := sum_eq_zero fun x _ => by
      rcases (Q.nn g a x).eq_or_lt with e | e
      · rw [← e, zero_mul]
      · rw [ite_eq_left (hP x e), mul_zero]
    have h3 := single_le_sum (f := fun o => W.p g a o * (if P (W.come g a o) then (0 : ℝ) else 1)) (fun o _ => mul_nonneg (W.nn _ _ _) (by split_ifs <;> norm_num)) (mem_univ o)
    rw [h1, h2, ite_eq_right hc, mul_one] at h3
    linarith
  exact ⟨fun hg => h (fun z => left z + 1 = left g) fun x hx => K.tick g a x hx hg, fun hg => h (fun z => left z + 1 = H) fun x hx => K.fresh g a x hx hg⟩

/-- What the best plan of an episode earns, in the mean over the law it begins by. -/
lemma law_ex (K : Clock Q H left) (f : G → ℝ) : ∃ F : ℝ, ∀ g a, left g = 0 → ∑ x, Q.c g a x * f (Q.go g a x) = F := by
  by_cases h : ∃ g, left g = 0
  · obtain ⟨g, hg⟩ := h
    exact ⟨_, fun g' a' hg' => K.law g' g a' (Classical.arbitrary A) hg' hg f⟩
  · exact ⟨0, fun g _ hg => (h ⟨g, hg⟩).elim⟩

/-- No agent earns more than the best plan of each episode. -/
lemma other_top (K : Clock Q H left) {F : ℝ} (hF : ∀ g a, left g = 0 → ∑ x, Q.c g a x * plan Q W.r H (Q.go g a x) = F) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) :
    ∀ n (m : ℕ) x, n = m * H + left (b x) + 1 → earn L σ n x ≤ m * F + plan Q W.r (left (b x) + 1) (b x)
  | 0, _, _, h => by omega
  | n + 1, m, x, h => by
    refine le_trans ?_ (add_le_add_right (plan_ge W.r (left (b x)) (b x) (σ n x)) _)
    have e : earn L σ (n + 1) x = W.r (b x) (σ n x) + ∑ o, W.p (b x) (σ n x) o * earn L σ n (L.next x (σ n x) o) := by
      simp only [earn, C.p, C.pay, mul_add, sum_add_distrib, World.r]
    rw [e]
    rcases Nat.eq_zero_or_pos (left (b x)) with hl | hl
    · have e0 : ∑ y, Q.c (b x) (σ n x) y * plan Q W.r (left (b x)) (Q.go (b x) (σ n x) y) = 0 := by rw [hl]; simp [plan]
      rw [e0]
      rcases m with _ | m
      · have : n = 0 := by omega
        subst this; simp [earn]
      · have h2 : ∑ o, W.p (b x) (σ n x) o * earn L σ n (L.next x (σ n x) o) ≤ ∑ o, W.p (b x) (σ n x) o * (m * F + plan Q W.r H (W.come (b x) (σ n x) o)) := sum_le_sum fun o _ => by
          rcases (W.nn (b x) (σ n x) o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · refine mul_le_mul_of_nonneg_left ?_ e.le
            have k := (come_left K e).2 hl
            have := other_top K hF C σ n m (L.next x (σ n x) o) (by rw [C.come, add_assoc, k]; rw [hl] at h; linarith [Nat.succ_mul m H])
            rwa [C.come, k] at this
        have h3 : ∑ o, W.p (b x) (σ n x) o * (m * F + plan Q W.r H (W.come (b x) (σ n x) o)) = m * F + F := by
          simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul]; rw [W.moves, hF _ _ hl]
        push_cast; linarith
    · have h2 : ∑ o, W.p (b x) (σ n x) o * earn L σ n (L.next x (σ n x) o) ≤ ∑ o, W.p (b x) (σ n x) o * (m * F + plan Q W.r (left (b x)) (W.come (b x) (σ n x) o)) := sum_le_sum fun o _ => by
        rcases (W.nn (b x) (σ n x) o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have k := (come_left K e).1 hl
          have := other_top K hF C σ n m (L.next x (σ n x) o) (by rw [C.come]; omega)
          rwa [C.come, k] at this
      simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul] at h2
      rw [W.moves] at h2
      linarith

/-- **What any critic owes, in episodes.** The critic may tell anything. Behind any agent, told the world or not, by three things, each counted once and with no factor for time: what it tells too much of its OWN acts, over one act; what its word falls by, at the place it has come to, when it is changed within an episode; and what it tells too little of the place an episode begins at. -/
theorem owed (K : Clock Q H left) {write : M → G → A → ℝ → M} {hold : G → M → M → M} {tell : M → G → A → ℝ} {miss : M → G → ℝ} (hm : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ top (tell ν) g + miss ν g)
    {m : ℕ} {g₀ : G} {μ₀ : M} (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ ((m + 1) * H) x₀ - earn (life W write hold) (act tell) ((m + 1) * H) (g₀, μ₀, μ₀) ≤
      miss μ₀ g₀ + toll (life W write hold) (act tell) (fun n h => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write hold left tell miss n h (act tell n h)) ((m + 1) * H) (g₀, μ₀, μ₀) := by
  obtain ⟨F, hF⟩ := law_ex K (plan Q W.r H)
  have own : ∀ n (m : ℕ) (h : G × M × M), n = m * H + left h.1 + 1 → m * F + top (tell h.2.2) h.1 - earn (life W write hold) (act tell) n h ≤
      toll (life W write hold) (act tell) (fun n h => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write hold left tell miss n h (act tell n h)) n h := by
    intro n
    induction n with
    | zero => intro m h h1; omega
    | succ n ih =>
      intro m h h1
      set a := act tell n h with ha
      set next := fun o => (life W write hold).next h a o with hnext
      have e : earn (life W write hold) (act tell) (n + 1) h = W.r h.1 a + ∑ o, W.p h.1 a o * earn (life W write hold) (act tell) n (next o) := by
        simp only [earn, mul_add, sum_add_distrib, World.r]; rfl
      have et : ∀ e : ℕ → G × M × M → ℝ, toll (life W write hold) (act tell) e (n + 1) h = e n h + ∑ o, W.p h.1 a o * toll (life W write hold) (act tell) e n (next o) := fun _ => rfl
      have eb : top (tell h.2.2) h.1 = tell h.2.2 h.1 a := (best_top _ _).symm
      rw [e, et, eb]
      set cost := fun n (h : G × M × M) => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write hold left tell miss n h (act tell n h)
      have ec : cost n h = excess Q left W.r (tell h.2.2) h.1 a + turn W write hold left tell miss n h a := rfl
      rw [← ha, excess, turn]
      rcases Nat.eq_zero_or_pos (left h.1) with hl | hl
      · rw [ite_eq_left hl, ite_eq_left hl]
        rcases m with _ | m
        · have : n = 0 := by omega
          subst this; simp [earn, toll]
        · have hH : 0 < H := by omega
          have hn : n ≠ 0 := by rw [hl] at h1; have : (m + 1) * H = m * H + H := Nat.succ_mul m H; omega
          rw [ite_eq_right hn]
          have h2 : ∑ o, W.p h.1 a o * (m * F + plan Q W.r H (W.come h.1 a o)) ≤ ∑ o, W.p h.1 a o * (miss (next o).2.2 (W.come h.1 a o) + earn (life W write hold) (act tell) n (next o) + toll (life W write hold) (act tell) cost n (next o)) := sum_le_sum fun o _ => by
            rcases (W.nn h.1 a o).eq_or_lt with e | e
            · rw [← e, zero_mul, zero_mul]
            · refine mul_le_mul_of_nonneg_left ?_ e.le
              have k := (come_left K e).2 hl
              have h3 := ih m (next o) (by change n = m * H + left (W.come h.1 a o) + 1; rw [add_assoc, k]; rw [hl] at h1; linarith [Nat.succ_mul m H])
              have h4 := hm (next o).2.2 (W.come h.1 a o) k
              have e5 : (next o).1 = W.come h.1 a o := rfl
              rw [e5] at h3; linarith
          simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul] at h2
          rw [W.moves, hF _ _ hl] at h2
          have e6 : ∀ o, (next o).2.2 = hold h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) := fun _ => rfl
          simp only [e6] at h2
          push_cast; linarith
      · rw [ite_eq_right hl.ne', ite_eq_right hl.ne']
        have h2 : ∑ o, W.p h.1 a o * (m * F + top (tell (next o).2.2) (W.come h.1 a o)) ≤ ∑ o, W.p h.1 a o * (earn (life W write hold) (act tell) n (next o) + toll (life W write hold) (act tell) cost n (next o)) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · refine mul_le_mul_of_nonneg_left ?_ e.le
            have k := (come_left K e).1 hl
            have h3 := ih m (next o) (by change n = m * H + left (W.come h.1 a o) + 1; omega)
            have e5 : (next o).1 = W.come h.1 a o := rfl
            rw [e5] at h3; linarith
        have h3 := W.moves h.1 a (top (tell h.2.2))
        have e6 : ∀ o, (next o).2.2 = hold h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) := fun _ => rfl
        simp only [e6] at h2
        simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, W.one, one_mul] at h2 ⊢
        linarith
  have hN : (m + 1) * H = m * H + left g₀ + 1 := (Nat.succ_mul m H).trans (by rw [add_assoc, h0])
  have h1 := own _ m (g₀, μ₀, μ₀) hN
  have h2 := other_top K hF C σ ((m + 1) * H) m x₀ (by rw [hx]; exact hN)
  have h3 := hm μ₀ g₀ h0
  rw [hx, h0] at h2
  simp only at h1; linarith

/-- What a reading comes to over `n` acts of one way. -/
noncomputable def along (Q : Map G A X) (β : ℕ → G → A) (e : G → A → ℝ) : ℕ → G → ℝ
  | 0, _ => 0
  | n + 1, g => e g (β n g) + ∑ x, Q.c g (β n g) x * along Q β e n (Q.go g (β n g) x)

lemma along_le {β : ℕ → G → A} {e : G → A → ℝ} {s : ℝ} (h : ∀ g a, e g a ≤ s) : ∀ n g, along Q β e n g ≤ n * s
  | 0, _ => by simp [along]
  | n + 1, g => by
    have h1 : ∑ x, Q.c g (β n g) x * along Q β e n (Q.go g (β n g) x) ≤ ∑ x, Q.c g (β n g) x * (n * s) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (along_le h n _) (Q.nn _ _ _)
    rw [← sum_mul, Q.one, one_mul] at h1
    rw [along]; push_cast; linarith [h g (β n g)]

/-- **What a critic must not tell too little of**: the BEST way's own acts, at the places the best way comes to, over one act each. Nowhere else does too little cost anything. -/
theorem too_little (K : Clock Q H left) (r q : G → A → ℝ) : ∀ n g, left g + 1 = n → plan Q r n g ≤ top q g + along Q (pick Q r) (fun g a => max 0 (-excess Q left r q g a)) n g
  | 0, g, h => by omega
  | n + 1, g, h => by
    set a := pick Q r n g with ha
    have h1 := le_top q g a
    have h2 := le_max_right 0 (-excess Q left r q g a)
    rw [plan_pick, along, ← ha]
    have hn : left g = n := by omega
    rcases Nat.eq_zero_or_pos n with e | e
    · subst e
      rw [excess, ite_eq_left hn] at h2
      simp only [plan, along, mul_zero, sum_const_zero, add_zero] at h2 ⊢
      rw [excess, ite_eq_left hn, add_zero]; linarith
    · have h3 : ∑ x, Q.c g a x * plan Q r n (Q.go g a x) ≤ ∑ x, Q.c g a x * (top q (Q.go g a x) + along Q (pick Q r) (fun g a => max 0 (-excess Q left r q g a)) n (Q.go g a x)) := sum_le_sum fun x _ => by
        rcases (Q.nn g a x).eq_or_lt with e' | e'
        · rw [← e', zero_mul, zero_mul]
        · exact mul_le_mul_of_nonneg_left (too_little K r q n _ (by have := K.tick g a x e' (by omega); omega)) e'.le
      simp only [mul_add, sum_add_distrib] at h3
      have h4 : excess Q left r q g a = q g a - (r g a + ∑ x, Q.c g a x * top q (Q.go g a x)) := by rw [excess, ite_eq_right (by omega)]
      linarith

/-- What a plan's word falls by when the hope is changed: what the hope falls by along the OLD plan's way, over the acts left. -/
lemma falls (u u' : G → A → ℝ) : ∀ n g, plan Q u n g - plan Q u' n g ≤ along Q (pick Q u) (fun g a => u g a - u' g a) n g
  | 0, _ => by simp [plan, along]
  | n + 1, g => by
    set a := pick Q u n g with ha
    have h1 := plan_ge (Q := Q) u' n g a
    have h2 : ∑ x, Q.c g a x * (plan Q u n (Q.go g a x) - plan Q u' n (Q.go g a x)) ≤ ∑ x, Q.c g a x * along Q (pick Q u) (fun g a => u g a - u' g a) n (Q.go g a x) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (falls u u' n _) (Q.nn _ _ _)
    simp only [mul_sub, sum_sub_distrib] at h2
    rw [along, plan_pick, ← ha]; linarith

/-- The exact critic of a hope: the pay it hopes for, and the best plan of what is left of the episode. -/
noncomputable def exact (Q : Map G A X) (left : G → ℕ) (u : G → A → ℝ) (g : G) (a : A) : ℝ := u g a + ∑ x, Q.c g a x * plan Q u (left g) (Q.go g a x)

lemma exact_top (u : G → A → ℝ) (g : G) : top (exact Q left u) g = plan Q u (left g + 1) g := rfl

lemma exact_over (K : Clock Q H left) (r u : G → A → ℝ) (g a) : excess Q left r (exact Q left u) g a = u g a - r g a := by
  rw [excess]
  rcases Nat.eq_zero_or_pos (left g) with e | e
  · rw [ite_eq_left e, exact, e]; simp [plan]
  · have h : ∑ x, Q.c g a x * top (exact Q left u) (Q.go g a x) = ∑ x, Q.c g a x * plan Q u (left g) (Q.go g a x) := sum_congr rfl fun x _ => by
      rcases (Q.nn g a x).eq_or_lt with e' | e'
      · rw [← e', zero_mul, zero_mul]
      · rw [exact_top, K.tick g a x e' e]
    rw [ite_eq_right e.ne', h, exact]; ring

/-- **Acts bettered at every act, the critic exact**: what the hope moves by is owed over the acts LEFT of the episode, and only its falls. -/
theorem every_act (K : Clock Q H left) {I : Mind G A M} {miss : M → G → ℝ} (hm : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ plan Q (I.hope ν) H g + miss ν g) {s : G × M × M → A → ℝ}
    (hs : ∀ h a o, 0 < W.p h.1 a o → ∀ g a', I.hope h.2.2 g a' - I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' ≤ s h a)
    {m : ℕ} {g₀ : G} {μ₀ : M} (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ ((m + 1) * H) x₀ - earn (life W I.write fun _ _ μ => μ) (act fun ν => exact Q left (I.hope ν)) ((m + 1) * H) (g₀, μ₀, μ₀) ≤
      miss μ₀ g₀ + toll (life W I.write fun _ _ μ => μ) (act fun ν => exact Q left (I.hope ν)) (fun n h => (I.hope h.2.2 h.1 (act (fun ν => exact Q left (I.hope ν)) n h) - W.r h.1 (act (fun ν => exact Q left (I.hope ν)) n h))
        + if left h.1 = 0 then (if n = 0 then 0 else ∑ o, W.p h.1 (act (fun ν => exact Q left (I.hope ν)) n h) o * miss (I.write h.2.1 h.1 (act (fun ν => exact Q left (I.hope ν)) n h) (W.pay h.1 (act (fun ν => exact Q left (I.hope ν)) n h) o)) (W.come h.1 (act (fun ν => exact Q left (I.hope ν)) n h) o))
          else left h.1 * s h (act (fun ν => exact Q left (I.hope ν)) n h)) ((m + 1) * H) (g₀, μ₀, μ₀) := by
  refine (owed K (write := I.write) (hold := fun _ _ μ => μ) (tell := fun ν => exact Q left (I.hope ν)) (miss := miss) (fun ν g hg => by rw [exact_top, hg]; exact hm ν g hg) h0 C σ hx).trans ?_
  refine add_le_add_right (toll_le (fun n h _ => ?_) _ _ .start) _
  rw [exact_over K]
  refine add_le_add_right ?_ _
  set a := act (fun ν => exact Q left (I.hope ν)) n h
  rw [turn]
  split_ifs with e e'
  · exact le_rfl
  · exact le_rfl
  · calc _ ≤ ∑ o, W.p h.1 a o * (left h.1 * s h a) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e' | e'
          · rw [← e', zero_mul, zero_mul]
          · refine mul_le_mul_of_nonneg_left ?_ e'.le
            rw [exact_top, exact_top, (come_left K e').1 (by omega)]
            exact (falls _ _ _ _).trans (along_le (hs h a o e') _ _)
      _ = _ := by rw [← sum_mul, W.one, one_mul]
end Critic

/-! ### Any critic with any memory, held for an episode -/

section Any
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

open Classical in
/-- What is held through an episode: the memory as it was when the episode began. -/
noncomputable def begun (left : G → ℕ) (g : G) (ν μ : M) : M := if left g = 0 then μ else ν

/-- `e ^ L - 1`, cut at `K`, is no more than `L` times what it is at the cut. -/
lemma cut_exp {L a K : ℝ} (hL : 0 ≤ L) (ha : 0 < a) (hK : 0 < K) : min K (a * (Real.exp L - 1)) ≤ K / Real.log (1 + K / a) * L := by
  have h1 : 0 < K / a := by positivity
  set c := Real.log (1 + K / a) with hc
  have c0 : 0 < c := Real.log_pos (by linarith)
  have ec : Real.exp c = 1 + K / a := Real.exp_log (by linarith)
  rcases le_total c L with h | h
  · refine (min_le_left _ _).trans ?_
    rw [div_mul_eq_mul_div, le_div_iff₀ c0]; exact mul_le_mul_of_nonneg_left h hK.le
  · refine (min_le_right _ _).trans ?_
    have h2 := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ c) (sub_nonneg.2 ((div_le_one c0).2 h)) (div_nonneg hL c0.le) (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, Real.exp_zero, mul_one, div_mul_cancel₀ _ c0.ne', ec] at h2
    have h3 : a * (Real.exp L - 1) ≤ a * (L / c * (K / a)) := mul_le_mul_of_nonneg_left (by linarith) ha.le
    refine h3.trans (le_of_eq ?_)
    field_simp

/-- **What is asked of a critic and its memory.** `F`: what is true of a memory while it is right. The critic, held since the episode began, then tells enough of the place an episode begins at (`begins`; short by `β` at most, or by `D` once `F` fails), and tells too much of the agent's own act by `t` and `a` times `y` (`near`), never by more than `X` (`most`). `gone ν μ`: the nats written since `ν`; its exponential grows by `y` at each act (`grows`), and the nats there are run out (`spends`). `bad`, which no act raises in the mean, is above `1` where `F` fails. No word on what the memory is, nor on places, hope or moves. -/
structure Fits (W : World Q O) (left : G → ℕ) (H N : ℕ) (write : M → G → A → ℝ → M) (tell : M → G → A → ℝ) (g₀ : G) (μ₀ : M) (F : M → Prop) (gone : M → M → ℝ) (room : ℕ → M → ℝ) (bad : ℕ → G × M × M → ℝ) (y : G × M × M → ℝ) (X D t a β : ℝ) : Prop where
  start : F μ₀
  begins : ∀ μ g, left g + 1 = H → plan Q W.r H g ≤ top (tell μ) g + D ∧ (F μ → plan Q W.r H g ≤ top (tell μ) g + β)
  most : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → excess Q left W.r (tell h.2.2) h.1 (act tell n h) ≤ X
  near : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → F h.2.2 → excess Q left W.r (tell h.2.2) h.1 (act tell n h) ≤ t + a * y h
  self : ∀ μ, gone μ μ = 0
  gone_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ gone h.2.2 h.2.1
  grows : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → Real.exp (gone h.2.2 h.2.1) + y h ≤ Real.exp (gone h.2.2 (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)))
  y_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ y h
  spends : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → room n (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) ≤ room (n + 1) h.2.1 ∧
    gone h.2.2 (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) + room n (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) ≤ gone h.2.2 h.2.1 + room (n + 1) h.2.1
  room_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ room n h.2.1
  bad_nn : ∀ n h, 0 ≤ bad n h
  fails : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → ¬F h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (act tell n h) o * bad n ((life W write (begun left)).next h (act tell n h) o) ≤ bad (n + 1) h

/-- **Any such agent**, behind any other: `t` an act, one episode for each `log (1 + X H / a)` nats, `β` an episode, and what a failed memory costs. -/
theorem Fits.loss {write : M → G → A → ℝ → M} {tell : M → G → A → ℝ} {g₀ : G} {μ₀ : M} {F : M → Prop} {gone : M → M → ℝ} {room : ℕ → M → ℝ} {bad : ℕ → G × M × M → ℝ} {y : G × M × M → ℝ} {X' D t a' β : ℝ} {N m : ℕ}
    (T : Fits W left H N write tell g₀ μ₀ F gone room bad y X' D t a' β) (K : Clock Q H left) (hX : 0 < X') (hD : 0 ≤ D) (ht : 0 ≤ t) (ha' : 0 < a') (hβ : 0 ≤ β) (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W write (begun left)) (act tell) N (g₀, μ₀, μ₀) ≤ N * t + X' * H / Real.log (1 + X' * H / a') * room N μ₀ + (m + 1) * β + (X' * H + D) * (m * bad N (g₀, μ₀, μ₀)) := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  set π : ℕ → G × M × M → A := act tell with hπ
  set l := life W write (begun left) with hl
  set x₁ : G × M × M := (g₀, μ₀, μ₀) with hx₁
  set miss : M → G → ℝ := fun μ _ => if F μ then β else D with hmiss
  have hm : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ top (tell ν) g + miss ν g := fun ν g hg => by
    by_cases hf : F ν
    · simp only [hmiss, ite_eq_left hf]; linarith [(T.begins ν g hg).2 hf]
    · simp only [hmiss, ite_eq_right hf]; exact (T.begins ν g hg).1
  have main := owed K (W := W) (write := write) (hold := begun left) (tell := tell) (miss := miss) hm (m := m) (μ₀ := μ₀) h0 C σ hx
  rw [← hN] at main
  refine main.trans ?_
  rw [show miss μ₀ g₀ = β from ite_eq_left T.start]
  set cost : ℕ → G × M × M → ℝ := fun n h => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write (begun left) left tell miss n h (act tell n h) with hcost
  have K0 : 0 < X' * H := by positivity
  set U := X' * H / Real.log (1 + X' * H / a') with hU
  have U0 : 0 ≤ U := div_nonneg K0.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have cx : ∀ L, 0 ≤ L → min (X' * H) (a' * (Real.exp L - 1)) ≤ U * L := fun L hL => cut_exp hL ha' K0
  set e : ℕ → G × M × M → ℝ := fun n h => (X' * H + D) * bad n h + β with he
  have e0 : ∀ n h, β ≤ e n h := fun n h => le_add_of_nonneg_left (mul_nonneg (by linarith) (T.bad_nn n h))
  have key : ∀ n (m : ℕ) h, Some l N x₁ n h → n = m * H + left h.1 + 1 →
      toll l π cost n h ≤ X' * (left h.1 + 1) + n * t + U * room n h.2.1 + m * e n h ∧
      (F h.2.2 → ∀ c, c ≤ X' * (H - (left h.1 + 1)) → c ≤ (H - (left h.1 + 1)) * t + a' * (Real.exp (gone h.2.2 h.2.1) - 1) →
        c + toll l π cost n h ≤ (H - (left h.1 + 1) + n) * t + U * (gone h.2.2 h.2.1 + room n h.2.1) + m * e n h) := by
    intro n
    induction n with
    | zero => intro m h _ h1; omega
    | succ n ih =>
      intro m h hh h1
      set a := π n h with ha
      set next := fun o => l.next h a o with hnext
      set μ' := fun o => write h.2.1 h.1 a (W.pay h.1 a o) with hμ'
      set x := excess Q left W.r (tell h.2.2) h.1 a with hxd
      have xR : x ≤ X' := T.most n h hh
      have et : toll l π cost (n + 1) h = x + turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) := rfl
      have em : ∑ o, W.p h.1 a o * e n (next o) ≤ e (n + 1) h := by
        have e1 : ∑ o, W.p h.1 a o * e n (next o) = (X' * H + D) * ∑ o, W.p h.1 a o * bad n (next o) + β := by
          simp only [he, mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul, mul_sum]
          exact congrArg (· + β) (sum_congr rfl fun o _ => by ring)
        rw [e1]; exact add_le_add_left (mul_le_mul_of_nonneg_left (T.fair n h hh) (by linarith)) _
      have n1 : ∀ o, (next o).2.1 = μ' o := fun _ => rfl
      have n2 : ∀ o, (next o).1 = W.come h.1 a o := fun _ => rfl
      have some : ∀ o, 0 < W.p h.1 a o → Some l N x₁ n (next o) := fun o ho => hh.next trivial ho
      have m0 : (0 : ℝ) ≤ m := m.cast_nonneg
      have rm : ∀ o, U * room n (μ' o) ≤ U * room (n + 1) h.2.1 := fun o => mul_le_mul_of_nonneg_left (T.spends n h o hh).1 U0
      have rg : ∀ o, U * (gone h.2.2 (μ' o) + room n (μ' o)) ≤ U * (gone h.2.2 h.2.1 + room (n + 1) h.2.1) := fun o => mul_le_mul_of_nonneg_left (T.spends n h o hh).2 U0
      have nt := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) ht
      have avg : ∀ {g : O → ℝ} {c : ℝ}, (∀ o, 0 < W.p h.1 a o → g o ≤ c + m * e n (next o)) → ∑ o, W.p h.1 a o * g o ≤ c + m * e (n + 1) h := fun {g c} hg => by
        have h2 : ∑ o, W.p h.1 a o * g o ≤ ∑ o, W.p h.1 a o * (c + m * e n (next o)) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (hg o e) e.le
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul, mul_left_comm _ (m : ℝ), ← mul_sum] at h2
        linarith [mul_le_mul_of_nonneg_left em m0]
      have more : F h.2.2 → ∀ c, c ≤ X' * (H - (left h.1 + 1)) → c ≤ (H - (left h.1 + 1)) * t + a' * (Real.exp (gone h.2.2 h.2.1) - 1) → ∀ o,
          c + x ≤ X' * (H - left h.1) ∧ c + x ≤ (H - left h.1) * t + a' * (Real.exp (gone h.2.2 (μ' o)) - 1) := fun hFν c c1 c2 o => by
        have h2 : x ≤ t + a' * y h := T.near n h hh hFν
        have h3 := mul_le_mul_of_nonneg_left (T.grows n h o hh) ha'.le
        exact ⟨by linarith, by linarith⟩
      rcases Nat.eq_zero_or_pos (left h.1) with hl' | hl'
      · -- the last act of an episode: what is owed after it, for each thing it may show
        set after : O → ℝ := fun o => (if n = 0 then 0 else miss (μ' o) (W.come h.1 a o)) + toll l π cost n (next o) with hafter
        have ea : turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) = ∑ o, W.p h.1 a o * after o := by
          have eb : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = μ' o := fun o => ite_eq_left hl'
          rw [turn, ite_eq_left hl']
          simp only [eb, hafter, mul_add, sum_add_distrib]
          split_ifs <;> simp
        have tail : ∀ o, 0 < W.p h.1 a o → after o ≤ n * t + U * room n (μ' o) + m * e n (next o) := fun o ho => by
          simp only [hafter]
          have rm0 := mul_nonneg U0 (T.room_nn n _ (some o ho))
          rcases m with _ | m
          · have : n = 0 := by omega
            subst this
            simp only [ite_true, toll, Nat.cast_zero, zero_mul, zero_add, add_zero]
            exact rm0
          · have hmH : (m + 1) * H = m * H + H := Nat.succ_mul m H
            have hn : n ≠ 0 := by omega
            rw [ite_eq_right hn]
            have k' := (come_left K ho).2 hl'
            have e4 : (next o).2.2 = μ' o := ite_eq_left hl'
            have h2 := ih m (next o) (some o ho) (by rw [n2]; omega)
            have k2 : (left (next o).1 : ℝ) + 1 = H := by rw [n2]; exact_mod_cast k'
            rw [k2, n1, e4, T.self] at h2
            push_cast
            by_cases hf : F (μ' o)
            · have h3 := h2.2 hf 0 (by simp) (by simp)
              simp only [hmiss, ite_eq_left hf]
              linarith [e0 n (next o)]
            · have h3 := h2.1
              have h4 : X' * H + D ≤ e n (next o) := (le_mul_of_one_le_right (by linarith) (T.fails n _ (some o ho) hf)).trans (le_add_of_nonneg_right hβ)
              simp only [hmiss, ite_eq_right hf]
              linarith
        rw [et, add_assoc, ea, hl']
        push_cast
        constructor
        · have h2 := avg (g := after) (c := n * t + U * room (n + 1) h.2.1) fun o ho => by linarith [tail o ho, rm o]
          linarith
        · intro hFν c c1 c2
          have h2 := avg (g := after) (c := (H + n) * t + U * (gone h.2.2 h.2.1 + room (n + 1) h.2.1) - (c + x)) fun o ho => by
            obtain ⟨d1, d2⟩ := more hFν c (by rw [hl']; push_cast; exact c1) (by rw [hl']; push_cast; exact c2) o
            rw [hl', Nat.cast_zero, sub_zero] at d1 d2
            have g0 : 0 ≤ gone h.2.2 (μ' o) := by
              have := T.gone_nn (n + 1) h hh
              have h5 := (Real.add_one_le_exp _).trans ((le_add_of_nonneg_right (T.y_nn n h hh)).trans (T.grows n h o hh))
              have h6 : 1 ≤ Real.exp (gone h.2.2 (μ' o)) := by linarith
              exact Real.one_le_exp_iff.1 h6
            have d3 := cx _ g0
            have d4 : c + x ≤ H * t + U * gone h.2.2 (μ' o) := by
              rcases min_choice (X' * H) (a' * (Real.exp (gone h.2.2 (μ' o)) - 1)) with h5 | h5
              · rw [h5] at d3; linarith [mul_nonneg hH'.le ht]
              · rw [h5] at d3; linarith
            linarith [tail o ho, rg o]
          linarith
      · -- within an episode the critic is held
        have hold : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = h.2.2 := fun o => ite_eq_right hl'.ne'
        have e4 : ∀ o, (next o).2.2 = h.2.2 := hold
        have t0 : turn W write (begun left) left tell miss n h a = 0 := by
          rw [turn, ite_eq_right hl'.ne']; simp only [hold, sub_self, mul_zero, sum_const_zero]
        have kk : ∀ o, 0 < W.p h.1 a o → (left (next o).1 : ℝ) + 1 = left h.1 := fun o ho => by rw [n2]; exact_mod_cast (come_left K ho).1 hl'
        have hn : ∀ o, 0 < W.p h.1 a o → n = m * H + left (next o).1 + 1 := fun o ho => by have := (come_left K ho).1 hl'; rw [n2]; omega
        rw [et, t0, add_zero]
        push_cast
        constructor
        · have h2 := avg (g := fun o => toll l π cost n (next o)) (c := X' * left h.1 + n * t + U * room (n + 1) h.2.1) fun o ho => by
            have h3 := (ih m (next o) (some o ho) (hn o ho)).1
            rw [kk o ho, n1] at h3; linarith [rm o]
          linarith
        · intro hFν c c1 c2
          have h2 := avg (g := fun o => toll l π cost n (next o)) (c := (H - left h.1 + n) * t + U * (gone h.2.2 h.2.1 + room (n + 1) h.2.1) - (c + x)) fun o ho => by
            obtain ⟨d1, d2⟩ := more hFν c c1 c2 o
            have h3 := (ih m (next o) (some o ho) (hn o ho)).2
            rw [e4, kk o ho, n1] at h3
            linarith [h3 hFν (c + x) d1 d2, rg o]
          linarith
  have hk : ((left g₀ : ℝ)) + 1 = H := by exact_mod_cast h0
  have h2 := (key N m x₁ .start (by rw [hN]; exact (Nat.succ_mul m H).trans (by rw [add_assoc]; exact congrArg _ h0.symm))).2 T.start 0 (by simp only [hx₁]; rw [hk]; simp) (by simp only [hx₁]; rw [hk, T.self]; simp)
  simp only [hx₁, hk, sub_self, zero_add, T.self, he] at h2
  linarith
end Any

/-! ### The filter: a plan for each episode, a write at every act -/

section Filter
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}
variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E θ : ℝ} {N : ℕ} {g₀ : G}

/-- **The agent.** A filter, written at every act; the best plan of an episode by the hope the filter had when it began. Told: the moves, the keys, `N`, the sizes. -/
noncomputable abbrev lives (W : World Q O) (left : G → ℕ) (I : Mind G A (Matrix k k ℝ × (k → ℝ))) := life W I.write (begun left)

/-- The held memory against the one that is written: no width is more than the ratio of the determinants, squared. -/
lemma kept (hv : 0 < v) {n h} (hh : Some (lives W left (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h) :
    h.2.2.1.PosDef ∧ h.2.1.1.PosDef ∧ (∀ x, x ⬝ᵥ h.2.2.1 *ᵥ x * h.2.1.1.det ≤ x ⬝ᵥ h.2.1.1 *ᵥ x * h.2.2.1.det) ∧ h.2.1.1.det ≤ h.2.2.1.det := by
  classical
  induction hh with
  | start => exact ⟨.one, .one, fun x => le_rfl, le_rfl⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    obtain ⟨i1, i2, i3, i4⟩ := ih
    set f := φ h.1 a
    set P := h.2.1.1
    have hP' : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
    have e1 : ((lives W left (filter φ v ζ E lo R)).next h a o).2.1.1 = Belief.stepP v f P := rfl
    by_cases ho : left h.1 = 0
    · have e2 : ((lives W left (filter φ v ζ E lo R)).next h a o).2.2 = ((lives W left (filter φ v ζ E lo R)).next h a o).2.1 := ite_eq_left ho
      rw [e2, e1]
      exact ⟨hP', hP', fun x => le_rfl, le_rfl⟩
    · have e2 : ((lives W left (filter φ v ζ E lo R)).next h a o).2.2 = h.2.2 := ite_eq_right ho
      rw [e2, e1]
      have hz := Gaussian.form_nonneg i2 f
      set z := f ⬝ᵥ P *ᵥ f with hzd
      have hs : 0 < v + z := by linarith
      have hdet : (Belief.stepP v f P).det * (v + z) = P.det * v := by
        have h1 := Gaussian.logdet_step (φ := f) hv i2
        rw [← Real.log_mul hP'.det_pos.ne' (by positivity)] at h1
        have h2 := Real.log_injOn_pos (Set.mem_Ioi.2 (mul_pos hP'.det_pos (by positivity))) (Set.mem_Ioi.2 i2.det_pos) h1
        rw [← h2, hzd]; have : v + f ⬝ᵥ P *ᵥ f ≠ 0 := hs.ne'
        field_simp
      have hstep : ∀ x, x ⬝ᵥ P *ᵥ x * v ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) := fun x => by
        have h1 := Gaussian.form_sq_le i2 f x
        rw [step_form i2, sub_mul, show (v + f ⬝ᵥ P *ᵥ f)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 * (v + z) = (f ⬝ᵥ P *ᵥ x) ^ 2 by
          rw [hzd]; have : v + f ⬝ᵥ P *ᵥ f ≠ 0 := hs.ne'
          field_simp]
        rw [← hzd] at h1; linarith
      refine ⟨i1, hP', fun x => ?_, ?_⟩
      · refine le_of_mul_le_mul_right ?_ hs
        calc x ⬝ᵥ h.2.2.1 *ᵥ x * (Belief.stepP v f P).det * (v + z) = x ⬝ᵥ h.2.2.1 *ᵥ x * P.det * v := by rw [mul_assoc, hdet]; ring
          _ ≤ x ⬝ᵥ P *ᵥ x * h.2.2.1.det * v := mul_le_mul_of_nonneg_right (i3 x) hv.le
          _ = x ⬝ᵥ P *ᵥ x * v * h.2.2.1.det := by ring
          _ ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) * h.2.2.1.det := mul_le_mul_of_nonneg_right (hstep x) i1.det_pos.le
          _ = _ := by ring
      · have h1 : (Belief.stepP v f P).det * v ≤ P.det * v := by rw [← hdet]; exact mul_le_mul_of_nonneg_left (by linarith) hP'.det_pos.le
        exact (le_of_mul_le_mul_right h1 hv).trans i4

/-- **Ordinary episodes, by one agent for all worlds.** `θ` is in the count only: the agent isn't told it, and any will do. Behind any agent, on any record and told the world, by at most
the doubt at its own acts, `N (θ + 2 ζ)`, about `J / log (1 + R H θ / (v E))` episodes lost whole, and `2 R`. -/
theorem episodes [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (lives W left (filter φ v ζ E lo R)) (act fun ν => exact Q left ((filter φ v ζ E lo R).hope ν)) N (g₀, (1, 0), (1, 0)) ≤
      N * (θ + 2 * ζ) + R * H * (nats k B v N / Real.log (1 + R * H * θ / (v * E))) + 2 * R := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hSE : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hSE
  set I := filter φ v ζ E lo R with hI
  set tell := fun ν => exact Q left (I.hope ν) with htell
  set π : ℕ → G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) → A := act tell with hπ
  set l := lives W left I with hl
  set x₁ : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), (1, 0)) with hx₁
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
  set st := stake (fun (_ : ℕ) (h : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  -- where the doubt covers
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have high : ∀ μ, F μ → ∀ g a, W.r g a ≤ I.hope μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  have wide : ∀ μ g a, I.hope μ g a - W.r g a ≤ R := fun μ g a => by
    have : I.hope μ g a ≤ lo + R := cut_top hR.le _
    linarith [hlo g a]
  have near : ∀ μ, F μ → ∀ g a, I.hope μ g a - W.r g a ≤ (θ + 2 * ζ) + E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    set z := φ g a ⬝ᵥ μ.1 *ᵥ φ g a with hz
    have z0 : 0 ≤ z := Gaussian.form_nonneg hμ.1 _
    have h1 := (abs_le.1 (two μ hμ g a)).2
    have h2 := (abs_le.1 (hr' g a)).1
    have h3 : 2 * (√E * √z) ≤ θ + E / θ * z := by
      rw [← Real.sqrt_mul hE0.le]
      have h4 := sq_nonneg (θ - √(E * z))
      have h5 := Real.sq_sqrt (mul_nonneg hE0.le z0)
      rw [show θ + E / θ * z = (θ ^ 2 + E * z) / θ by field_simp, le_div_iff₀ hθ]
      linarith
    rw [dotProduct_sub] at h1
    exact cut_sub (hlo _ _) (by linarith) (by positivity)
  have K0 : 0 < R * H := by positivity
  have a0 : 0 < v * E / θ := by positivity
  set e : ℕ → G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) → ℝ := fun n h => 1 / N * Real.exp (st n h) with he
  have T : Fits W left H N I.write tell g₀ (1, 0) F (fun ν μ => Real.log ν.1.det - Real.log μ.1.det) (fun n μ => Gaussian.room v B n μ.1) e (fun h => φ h.1 (best (tell h.2.2) h.1) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (best (tell h.2.2) h.1) / v) R (R * H) (θ + 2 * ζ) (v * E / θ) 0 :=
    { start := ⟨.one, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩
      begins := fun ν g hg => by
        rw [htell, exact_top, hg]
        have h1 := falls (Q := Q) W.r (I.hope ν) H g
        constructor
        · have := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - I.hope ν g a) (s := R) (fun g a => by
            have : lo ≤ I.hope ν g a := cut_low _ _ _
            linarith [hhi g a]) H g
          linarith
        · intro hf
          have := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - I.hope ν g a) (s := 0) (fun g a => by linarith [high ν hf g a]) H g
          linarith
      most := fun n h _ => by rw [htell, exact_over K]; exact wide _ _ _
      near := fun n h _ hf => by
        rw [htell, exact_over K]
        refine (near _ hf _ _).trans (le_of_eq ?_)
        simp only [act]
        field_simp
      self := fun _ => sub_self _
      gone_nn := fun n h hh => sub_nonneg.2 (Real.log_le_log (kept hv hh).2.1.det_pos (kept hv hh).2.2.2)
      y_nn := fun n h hh => div_nonneg (Gaussian.form_nonneg (kept hv hh).1 _) hv.le
      room_nn := fun n h hh => Gaussian.room_nonneg hv hB0 (kept hv hh).2.1 n
      spends := fun n h o hh => by
        obtain ⟨i1, i2, i3, i4⟩ := kept hv hh
        set f := φ h.1 (act tell n h) with hf
        have q0 : 0 ≤ Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) := Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg i2 f) hv.le))
        have rm : Gaussian.room v B n (Belief.stepP v f h.2.1.1) + Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) ≤ Gaussian.room v B (n + 1) h.2.1.1 := Gaussian.room_step hv (hB h.1 _) i2 n
        have ld : Real.log (Belief.stepP v f h.2.1.1).det + Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) = Real.log h.2.1.1.det := Gaussian.logdet_step (φ := f) hv i2
        change Gaussian.room v B n (Belief.stepP v f h.2.1.1) ≤ _ ∧ Real.log h.2.2.1.det - Real.log (Belief.stepP v f h.2.1.1).det + Gaussian.room v B n (Belief.stepP v f h.2.1.1) ≤ _
        constructor <;> linarith
      grows := fun n h o hh => by
        obtain ⟨i1, i2, i3, i4⟩ := kept hv hh
        set f := φ h.1 (act tell n h) with hf
        set P := h.2.1.1 with hP
        have hP'0 : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
        set z := f ⬝ᵥ P *ᵥ f with hz
        have z0 : 0 ≤ z := Gaussian.form_nonneg i2 f
        have ld : Real.log (Belief.stepP v f P).det + Real.log (1 + z / v) = Real.log P.det := Gaussian.logdet_step (φ := f) hv i2
        change Real.exp (Real.log h.2.2.1.det - Real.log P.det) + f ⬝ᵥ h.2.2.1 *ᵥ f / v ≤ Real.exp (Real.log h.2.2.1.det - Real.log (Belief.stepP v f P).det)
        rw [show Real.log h.2.2.1.det - Real.log (Belief.stepP v f P).det = (Real.log h.2.2.1.det - Real.log P.det) + Real.log (1 + z / v) by linarith, Real.exp_add, Real.exp_log (by positivity : 0 < 1 + z / v), Real.exp_sub, Real.exp_log i1.det_pos, Real.exp_log i2.det_pos]
        have h2 : f ⬝ᵥ h.2.2.1 *ᵥ f ≤ h.2.2.1.det / P.det * z := by rw [div_mul_eq_mul_div, le_div_iff₀ i2.det_pos]; linarith [i3 f]
        have h3 := div_le_div_of_nonneg_right h2 hv.le
        rw [mul_add, mul_one, ← mul_div_assoc]; linarith
      bad_nn := fun n h => by simp only [he]; positivity
      fails := fun n h hh hn => by
        have hP := (kept hv hh).2.1
        have h1 : E < Belief.energy h.2.1.1 h.2.1.2 w := not_le.1 fun hle => hn ⟨hP, hle⟩
        have h2 := Mm.nats_le hv hB0 Rd.key hh
        have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
          rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
        have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
        have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
        have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
        have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
        have h8 := Real.exp_le_exp.2 h7
        rw [Real.exp_log hN'] at h8
        simp only [he]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
      fair := fun n h hh => by
        have h1 := stake_step Mm hv hY hζ Rd hh (act tell n h)
        have e1 : ∑ o, W.p h.1 (act tell n h) o * e n (l.next h (act tell n h) o) = 1 / N * ∑ o, W.p h.1 (act tell n h) o * Real.exp (st n (l.next h (act tell n h) o)) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [he]; ring
        exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity)) }
  have main := T.loss K hR K0.le (by positivity) a0 le_rfl hN h0 C σ hx
  rw [mul_zero, add_zero] at main
  refine main.trans ?_
  have h3 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h3
  have eU : R * H / (v * E / θ) = R * H * θ / (v * E) := by field_simp
  rw [eU]
  have U0 : 0 ≤ R * H / Real.log (1 + R * H * θ / (v * E)) := div_nonneg K0.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have h4 : (R * H + R * H) * (m * e N x₁) ≤ 2 * R := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    have h6 : (m : ℝ) * H ≤ N := by rw [hN]; push_cast; nlinarith
    calc (R * H + R * H) * (m * e N x₁) ≤ (R * H + R * H) * (m * (1 / N * 1)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (by positivity)) m.cast_nonneg) (by positivity)
      _ = 2 * R * (m * H / N) := by ring
      _ ≤ 2 * R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) (by positivity)
      _ = _ := mul_one _
  have h5 := mul_le_mul_of_nonneg_left h3 U0
  have e6 : R * H * (nats k B v N / Real.log (1 + R * H * θ / (v * E))) = R * H / Real.log (1 + R * H * θ / (v * E)) * nats k B v N := by ring
  rw [e6]
  linarith

/-- The same in one line: **the doubt at own acts, with no factor for holding the plan, and half an episode a nat.** -/
theorem episodes_plain [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hB0 : 0 < B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (lives W left (filter φ v ζ E lo R)) (act fun ν => exact Q left ((filter φ v ζ E lo R).hope ν)) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(N * (v * E * nats k B v N)) + 2 * N * ζ + R * H / 2 * nats k B v N + 2 * R := by
  have hH : 0 < H := by omega
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hJ : 0 < nats k B v N := mul_pos hd (Real.log_pos (lt_add_of_pos_right _ (by positivity)))
  have hE0 : 0 < E := by
    have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
    rw [hE, reach]; positivity
  set J := nats k B v N
  set θ := √(v * E * J / N) with hθ
  have θ0 : 0 < θ := by positivity
  have θ2 : θ ^ 2 = v * E * J / N := Real.sq_sqrt (by positivity)
  have h := episodes K hv hY hS0 hR θ0 hr' hc hS hB hE hlo hhi hN h0 C σ hx
  refine h.trans ?_
  set y := R * H * θ / (v * E) with hy
  have y0 : 0 < y := by positivity
  have h1 := Real.le_log_one_add_of_nonneg y0.le
  have h2 : R * H * (J / Real.log (1 + y)) ≤ v * E / θ * J + R * H / 2 * J := by
    have h3 : J / Real.log (1 + y) ≤ J / (2 * y / (y + 2)) := div_le_div_of_nonneg_left hJ.le (by positivity) h1
    refine (mul_le_mul_of_nonneg_left h3 (by positivity)).trans (le_of_eq ?_)
    rw [hy]; field_simp; ring
  have h4 : v * E / θ * J = N * θ := by
    rw [div_mul_eq_mul_div, div_eq_iff θ0.ne', mul_assoc (N : ℝ), ← sq, θ2]; field_simp
  have h5 : √(N * (v * E * J)) = N * θ := by
    rw [show (N : ℝ) * (v * E * J) = (N * θ) ^ 2 by rw [mul_pow, θ2]; field_simp]
    exact Real.sqrt_sq (by positivity)
  rw [h5]; linarith
end Filter
end Episodes
end Bamdp

#print axioms Bamdp.Episodes.rounds_clock
#print axioms Bamdp.Episodes.gated_comes
#print axioms Bamdp.Episodes.owed
#print axioms Bamdp.Episodes.too_little
#print axioms Bamdp.Episodes.falls
#print axioms Bamdp.Episodes.every_act
#print axioms Bamdp.Episodes.Fits.loss
#print axioms Bamdp.Episodes.episodes
#print axioms Bamdp.Episodes.episodes_plain
