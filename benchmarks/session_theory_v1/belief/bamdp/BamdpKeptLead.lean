import BamdpEpisodes

/-!
# A lead that is kept, and moved by one backup an act

Nothing is solved. The agent keeps a number `F` for places, its lead, and an act moves it by ONE backup: the hope, and the known mean of `F` over the next place. Moves known throughout; the mean over the next place is taken by their law, never from draws.

**In episodes** (`goes`; `H` acts, the place holds how many are left). It does the act told most, by its hope and the kept lead after it. The lead begins at the most acts can pay, and a write never raises it.
* **A backup at the own place alone is enough** (`own_place`, `one_backup`). What grows with `N` is the doubt at own acts, `2 √(v E N J / log 2) + 2 N ζ + R J / log 2`, with no `H` in it. Once, whatever `N`: `R` times the acts left, summed over the places that can be come to, for the lead to come down. The write is the number by which the act was chosen: no work is added to choosing.
* **At every place** (`every_place`, `all_backups`) that sum goes, `4 R H` stands for it, but how far the hope moves counts `2 H` times. So more work isn't better here: with few places the own place is the smaller bound, once `N` is large (two places for each number of acts left, `H = 1000`: from between `10⁷` and `10⁸`).
* **Judged by one-act errors only** (`owes`): the doubt at own acts, and what the lead FALLS by at the place it is at and the one come to. How near `F` is to any true value is asked nowhere. Too little told is ruled out by the start (`lower_ge`).
* **From 0 it fails** (`Fails.from_naught`): with the pay known and no chance anywhere, own-place writes lose half of all for ever. The better place is never come to, so its worth is never written.

**In one life** (`keeps`; acts drawn by weights `exp (η Θ)`, `Θ` the sum of all told). Every kept place is backed up at every act.
* **Any step is free, a large one too** (`kept`, `kept_squared`). `OneVector.squared` with `1 + 3 T` for its `2 T`, and `10 R T + 4 R` for its `9 R T + 2 R`. So the order is `√N` still, up to logs. The two sides are compared in the kept lead itself, which drops out along each life; what is left is by how much a backup moves it, and that is held by how far the hope falls. Through nearness to the exact lead (`OneVector.erring`) it would come out worse, and a small step would seem to be needed (by hand).
* **What is asked instead**: every act, from anywhere, lands at one home law by a chance `1 / T` (`Lands`). That is MORE than a common home within `T` acts, and that alone isn't enough for the lead to forget: `Fails.round`, two places swapped, an error that never shrinks. That it costs an agent there isn't shown.
* **The body backed up on may be a cut one** (`gap` in `kept`): `R T` times what it has wrong at the places met by either.
* **One vector still** (`one_store`).

**Keeping what an act changes** (lead less the mean over acts, or less a value all acts share) takes no `2 H δ` away (`Fails.less_mean`): a number shared by all acts changes no choice, so it was never what cost; an error of `δ` by the ACT costs up to `2 δ` at every act in this form too. What takes it away is that the critic keeps to its own next word. Both forms are compared at the same `δ`, which isn't quite fair to this one: its number is smaller, so its `δ` may be too.

**Work an act**, `d` keys of the pay, `|A|` acts, `n` next places of an act, `|j|` stops (counted by hand).
* Episodes, own place: `|A| (d² + n)` to choose, `d²` to write the memory, one number for the lead. Kept: `d² + d` and a number for each place met. Unmet ones are told by the clock.
* One life: `|j| |A| (d² + |j|)` for the leads, `d²` for the memory. Kept: `2 d² + 2 d + 2 |j|`.
* On a ride leads are read at the stops and along the drift from them: `K` acts of it for each stop, `K |j|` numbers and as many backups. A list cut there is a `gap`. In episodes `K ≤ H` and nothing is cut.
* **Endless places**: a backup sums `F` over the next place. That is an integral of a max or a soft max of what is told there. It is a finite sum when the law of the next place sits on finitely many places, and the whole is closed when finitely many are ever come to: stops, or a drift followed to the end of the episode. Outside that I know of no closed case for finitely many acts; quadratic pay, linear moves, Gaussian chance and unbounded acts is one for acts without number. Fixed keys don't close it: a max of linear functions isn't linear in them.

What it does not say.
* `own_place` counts places: with `P` for each number of acts left it is about `R P H² / 2`, once. For endless places it says nothing, and `every_place` needs them all backed up.
* Writes along a shared key are covered in neither: `F` must be a number for each place. With one key for each place the KTD write with a known mean and a sure key is `own_place`'s, but for the `min`. A shared write may take the lead below the truth at other places, and then nothing here holds. `OneVector.near_own` is about a critic's errors and wouldn't mend that.
* In one life, own-place writes are open: no theorem and no counterexample with weights.
* `Lands` doesn't hold in episodes, and whether one life needs it is open.
* The start at the most, the `min`, the cut, and `S B ζ Y N lo R` are put in by hand. The lead and the memory are two stores with two writes.
* Upper bounds, in the mean. The pay is linear in the keys up to `ζ`.

**Sizes**, over `R N`, `R = 2` the range of the pay, `S = B = 1`, `ζ = 0`, best `v` and `s`. Computed, not proved.

  | one life, `T = 10`, `d = 10`, `|A| = 10`, `η = 1` | `10⁴` | `10⁵` | `10⁶` | `10⁷` |
  |---|---|---|---|---|
  | `one_vector`, solved at every act, `Y = 1` | 0.76 | 0.35 | 0.14 | 0.05 |
  | `kept_squared`, `Y = 1` | 0.81 | 0.37 | 0.15 | 0.06 |
  | `one_vector`, `Y = 0.1` | 0.42 | 0.15 | 0.05 | 0.02 |
  | `kept_squared`, `Y = 0.1` | 0.50 | 0.17 | 0.06 | 0.02 |

  | episodes, `H = 1000` | `Y` | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `d = 64`: `10⁶` | `10⁷` | `10⁸` |
  |---|---|---|---|---|---|---|---|
  | `one_backup`, WITHOUT its sum over places | 0.1 | 0.02 | 0.007 | 0.003 | 0.08 | 0.03 | 0.012 |
  | | 1 | 0.14 | 0.06 | 0.02 | 0.46 | 0.21 | 0.08 |
  | that sum, for EACH place a number of acts left has | | 0.5 | 0.05 | 0.005 | 0.5 | 0.05 | 0.005 |
  | `all_backups` | 0.1 | 0.29 | 0.08 | 0.026 | 0.81 | 0.22 | 0.07 |
  | | 1 | 0.55 | 0.20 | 0.07 | 1.1 | 0.47 | 0.18 |
  | `episodes`, planned once an episode | 0.1 | 0.05 | 0.011 | 0.003 | 0.22 | 0.05 | 0.014 |
  | | 1 | 0.15 | 0.05 | 0.018 | 0.53 | 0.20 | 0.07 |

  `episodes` is itself one backup of each place an episode, run backwards. Where the places can be listed it asks no more work than `all_backups` and has the smaller bound.

Not new in kind. Backups at own places, from a start above the truth, by the act told most: real-time dynamic programming (Barto, Bradtke, Singh 1995), and for episodes with much to learn Efroni, Merlis, Ghavamzadeh, Mannor 2019. All from memory.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace KeptLead
open LossyMemory hiding worth told
open Ladder Account HeldPlan SlowActs OneVector

variable {G A X X' O M : Type*} [Fintype X] [Fintype X'] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-! ### In episodes: the lead begins high, and one place is backed up at an act -/

section Rounds
open Episodes hiding life act kept
variable {W : World Q O} {I : Mind G A M} {H : ℕ} {left : G → ℕ} {lo R : ℝ}

/-- What holds of every place an act may lead to holds of the place come to. -/
lemma come_in {g : G} {a : A} {o : O} (ho : 0 < W.p g a o) {S : G → Prop} (h : ∀ x, 0 < Q.c g a x → S (Q.go g a x)) : S (W.come g a o) := by
  classical
  by_contra hc
  have h1 := W.moves g a fun g => if S g then 0 else 1
  have h2 : ∑ x, Q.c g a x * (if S (Q.go g a x) then (0 : ℝ) else 1) = 0 := sum_eq_zero fun x _ => by
    rcases (Q.nn g a x).eq_or_lt with e | e
    · rw [← e, zero_mul]
    · rw [ite_eq_left (h x e), mul_zero]
  have h3 := single_le_sum (f := fun o => W.p g a o * (if S (W.come g a o) then (0 : ℝ) else 1)) (fun o _ => mul_nonneg (W.nn _ _ _) (by split_ifs <;> norm_num)) (mem_univ o)
  rw [h1, h2, ite_eq_right hc, mul_one] at h3
  linarith

/-- A record: the place, the memory, the kept lead. -/
abbrev ERec (G M : Type*) := G × M × (G → ℝ)

/-- What an act is told to be worth: its hope, and the kept lead after it; past the end there is nothing. -/
noncomputable def spoken (Q : Map G A X) (left : G → ℕ) (I : Mind G A M) (h : ERec G M) (g : G) (a : A) : ℝ := I.hope h.2.1 g a + if left g = 0 then 0 else ahead Q h.2.2 g a

open Classical in
/-- The lead after an act: at the places `wr` says, one backup, and it never rises. -/
noncomputable def lower (Q : Map G A X) (left : G → ℕ) (I : Mind G A M) (wr : G → Set G) (h : ERec G M) (g : G) : ℝ := if g ∈ wr h.1 then min (h.2.2 g) (top (spoken Q left I h) g) else h.2.2 g

/-- **The agent.** It does the act told most. Nothing is solved, held or drawn. -/
noncomputable def goes (W : World Q O) (left : G → ℕ) (I : Mind G A M) (wr : G → Set G) : Life (ERec G M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), lower Q left I wr h)
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _
noncomputable def does' (Q : Map G A X) (left : G → ℕ) (I : Mind G A M) (_ : ℕ) (h : ERec G M) : A := best (spoken Q left I h) h.1

/-- The lead it begins with: the most an act can pay, at every act that is left. -/
def high (left : G → ℕ) (u : ℝ) (g : G) : ℝ := (left g + 1) * u

variable {wr : G → Set G} {h : ERec G M}

lemma lower_le (g : G) : lower Q left I wr h g ≤ h.2.2 g := by unfold lower; split_ifs; exacts [min_le_left _ _, le_rfl]
lemma lower_own (hw : ∀ g, g ∈ wr g) : lower Q left I wr h h.1 ≤ spoken Q left I h h.1 (does' Q left I 0 h) := by
  unfold lower; rw [ite_eq_left (hw _)]; exact (min_le_right _ _).trans (Episodes.best_top _ _).ge

/-- The mean over the next place, by the clock: nothing is left at the end. -/
lemma ahead_clock (K : Clock Q H left) {f f' : G → ℝ} {g : G} {a : A} (hg : 0 < left g) (hf : ∀ g', left g' + 1 = left g → f g' ≤ f' g') : ahead Q f g a ≤ ahead Q f' g a := sum_le_sum fun x _ => by
  rcases (Q.nn g a x).eq_or_lt with e | e
  · rw [← e, zero_mul, zero_mul]
  · exact mul_le_mul_of_nonneg_left (hf _ (K.tick g a x e hg)) e.le

/-- While the hope is above the pay, the kept lead stays above the best plan. -/
lemma lower_ge (K : Clock Q H left) {r : G → A → ℝ} (hu : ∀ g a, r g a ≤ I.hope h.2.1 g a) (hF : ∀ g, plan Q r (left g + 1) g ≤ h.2.2 g) (g : G) : plan Q r (left g + 1) g ≤ lower Q left I wr h g := by
  have h1 : plan Q r (left g + 1) g ≤ top (spoken Q left I h) g := by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ g a)
    refine add_le_add (hu g a) ?_
    split_ifs with e
    · rw [e]; simp [plan]
    · refine sum_le_sum fun x _ => ?_
      rcases (Q.nn g a x).eq_or_lt with e' | e'
      · rw [← e', zero_mul, zero_mul]
      · have := hF (Q.go g a x)
        rw [K.tick g a x e' (by omega)] at this
        exact mul_le_mul_of_nonneg_left this e'.le
  unfold lower; split_ifs
  exacts [le_min (hF g) h1, hF g]

/-- And above the least an act can pay. -/
lemma lower_lo (K : Clock Q H left) (hlo : ∀ μ g a, lo ≤ I.hope μ g a) (hF : ∀ g, high left lo g ≤ h.2.2 g) (g : G) : high left lo g ≤ lower Q left I wr h g := by
  have h1 : high left lo g ≤ top (spoken Q left I h) g := by
    refine le_trans ?_ (le_top _ g (Classical.arbitrary A))
    have := hlo h.2.1 g (Classical.arbitrary A)
    unfold spoken high
    split_ifs with e
    · rw [e]; push_cast; linarith
    · have h2 := ahead_clock K (f := fun _ => left g * lo) (f' := h.2.2) (a := Classical.arbitrary A) (Nat.pos_of_ne_zero e) fun g' hg' => by
        have := hF g'
        have e2 : (left g' : ℝ) + 1 = left g := by exact_mod_cast hg'
        rwa [high, e2] at this
      rw [ahead_const] at h2; linarith
  unfold lower; split_ifs
  exacts [le_min (hF g) h1, hF g]

variable {N m : ℕ} {g₀ : G} {μ₀ : M} {Good : M → Prop} {ex : ℕ → ERec G M → ℝ} {bad : ℕ → ERec G M → ℝ}

/-- **What is asked of the hope**, whatever the memory: within `lo` and `lo + R` always; above the pay while the memory is `Good`, and by `ex` at the own act; and `bad`, which no act raises in the mean, is above `1` when it isn't. -/
structure Hopes (W : World Q O) (left : G → ℕ) (I : Mind G A M) (wr : G → Set G) (lo R : ℝ) (x₁ : ERec G M) (N : ℕ) (Good : M → Prop) (ex bad : ℕ → ERec G M → ℝ) : Prop where
  lo_le : ∀ μ g a, lo ≤ I.hope μ g a
  le_hi : ∀ μ g a, I.hope μ g a ≤ lo + R
  above : ∀ μ, Good μ → ∀ g a, W.r g a ≤ I.hope μ g a
  doubt : ∀ n h, Some (goes W left I wr) N x₁ (n + 1) h → Good h.2.1 → I.hope h.2.1 h.1 (does' Q left I n h) - W.r h.1 (does' Q left I n h) ≤ ex n h
  ex_nn : ∀ n h, Some (goes W left I wr) N x₁ (n + 1) h → 0 ≤ ex n h
  bad_nn : ∀ n h, 0 ≤ bad n h
  fails : ∀ n h, Some (goes W left I wr) N x₁ n h → ¬Good h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (goes W left I wr) N x₁ (n + 1) h → ∑ o, W.p h.1 (does' Q left I n h) o * bad n ((goes W left I wr).next h (does' Q left I n h) o) ≤ bad (n + 1) h

/-- **What such an agent owes**: the doubt at its own acts, and what its lead FALLS by at the place it is at and the one it comes to. `Φ` is any count of the falls, `st` what is put to it. -/
theorem owes (K : Clock Q H left) (hw : ∀ g, g ∈ wr g) (T : Hopes W left I wr lo R (g₀, μ₀, high left (lo + R)) N Good ex bad) (hr : ∀ g a, lo ≤ W.r g a) (hr' : ∀ g a, W.r g a ≤ lo + R)
    {Ph : Type*} {Va : ERec G M → Ph → Prop} {Φ : Ph → ℝ} {st : ℕ → ERec G M → ℝ} (st_nn : ∀ n h, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) (n + 1) h → 0 ≤ st n h)
    (hΦ0 : ∀ n h e, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) n h → Va h e → 0 ≤ Φ e)
    (hΦ : ∀ n h e, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) (n + 1) h → Va h e → ∃ e', (∀ o, 0 < W.p h.1 (does' Q left I n h) o → Va ((goes W left I wr).next h (does' Q left I n h) o) e') ∧
      ∀ o, 0 < W.p h.1 (does' Q left I n h) o → (h.2.2 h.1 - lower Q left I wr h h.1) + (if left h.1 = 0 then 0 else h.2.2 (W.come h.1 (does' Q left I n h) o) - lower Q left I wr h (W.come h.1 (does' Q left I n h) o)) ≤ Φ e - Φ e' + st n h)
    {e₀ : Ph} (he₀ : Va (g₀, μ₀, high left (lo + R)) e₀)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left I wr) (does' Q left I) N (g₀, μ₀, high left (lo + R)) ≤
      toll (goes W left I wr) (does' Q left I) (fun n h => ex n h + st n h) N (g₀, μ₀, high left (lo + R)) + Φ e₀ + N * R * bad N (g₀, μ₀, high left (lo + R)) := by
  set l := goes W left I wr with hl
  set x₁ : ERec G M := (g₀, μ₀, high left (lo + R)) with hx₁
  set π := does' (M := M) Q left I with hπ
  have hR : 0 ≤ R := by linarith [hr g₀ (Classical.arbitrary A), hr' g₀ (Classical.arbitrary A)]
  obtain ⟨F, hF⟩ := law_ex K (plan Q W.r H)
  -- a plan is within what acts can pay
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
  have hF' : (∃ g, left g = 0) → F ≤ H * (lo + R) := fun ⟨g, hg⟩ => by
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
  have hi : ∀ {n h}, Some l N x₁ n h → ∀ g, h.2.2 g ≤ (left g + 1) * (lo + R) := fun hh => by
    induction hh with
    | start => intro g; exact le_rfl
    | next _ _ _ ih => intro g; exact (lower_le g).trans (ih g)
  have cost0 : ∀ n h, Some l N x₁ n h → 0 ≤ toll l π (fun n h => ex n h + st n h) n h := toll_nonneg fun n h hh => add_nonneg (T.ex_nn n h hh) (st_nn n h hh)
  have key : ∀ n (m : ℕ) h e, n = m * H + left h.1 + 1 → Some l N x₁ n h → Va h e → (∀ g, plan Q W.r (left g + 1) g ≤ h.2.2 g) →
      m * F + h.2.2 h.1 - earn l π n h ≤ toll l π (fun n h => ex n h + st n h) n h + Φ e + n * R * bad n h := by
    intro n
    induction n with
    | zero => intro m h _ h1; omega
    | succ n ih =>
      intro m h e h1 hh hV hP
      by_cases hG : Good h.2.1
      swap
      · -- a memory that fails: count the rest as lost
        have b1 := T.fails _ _ hh hG
        have b2 := earn_lo (n + 1) h
        have b3 := hi hh h.1
        have b4 : (m : ℝ) * F ≤ m * (H * (lo + R)) := by
          rcases Nat.eq_zero_or_pos m with e' | e'
          · rw [e']; simp
          · refine mul_le_mul_of_nonneg_left (hF' ?_) m.cast_nonneg
            by_contra hc; push Not at hc
            have : ∀ k g, k ≤ left g := fun k => by
              induction k with
              | zero => intro g; exact Nat.zero_le _
              | succ k ihk =>
                intro g
                obtain ⟨x, hx⟩ : ∃ x, 0 < Q.c g (Classical.arbitrary A) x := by
                  by_contra hc'; push Not at hc'
                  have := sum_nonpos fun x (_ : x ∈ univ) => hc' x
                  rw [Q.one] at this; linarith
                have := K.tick g _ x hx (Nat.pos_of_ne_zero (hc g))
                have := ihk (Q.go g (Classical.arbitrary A) x); omega
            exact absurd (K.lt h.1) (not_lt.2 (this H h.1))
        have b5 : ((n + 1 : ℕ) : ℝ) = m * H + left h.1 + 1 := by exact_mod_cast h1
        have b6 : ((n + 1 : ℕ) : ℝ) * R * 1 ≤ ((n + 1 : ℕ) : ℝ) * R * bad (n + 1) h := mul_le_mul_of_nonneg_left b1 (by positivity)
        have b7 := cost0 _ _ hh
        have b8 := hΦ0 _ _ _ hh hV
        have b9 : (m : ℝ) * (H * (lo + R)) + (left h.1 + 1) * (lo + R) = ((n + 1 : ℕ) : ℝ) * lo + ((n + 1 : ℕ) : ℝ) * R := by rw [b5]; ring
        linarith
      · set a := π n h with ha
        obtain ⟨e', V', f'⟩ := hΦ n h e hh hV
        have hP' := lower_ge (wr := wr) K (T.above _ hG) hP
        set F' := lower Q left I wr h with hF'd
        have e1 : earn l π (n + 1) h = W.r h.1 a + ∑ o, W.p h.1 a o * earn l π n (l.next h a o) := by simp only [earn, mul_add, sum_add_distrib, World.r]; rfl
        have e2 : toll l π (fun n h => ex n h + st n h) (n + 1) h = (ex n h + st n h) + ∑ o, W.p h.1 a o * toll l π (fun n h => ex n h + st n h) n (l.next h a o) := rfl
        have o1 : F' h.1 ≤ I.hope h.2.1 h.1 a + if left h.1 = 0 then 0 else ahead Q h.2.2 h.1 a := lower_own hw
        have o2 := T.doubt n h hh hG
        rw [← hπ, ← ha] at o2
        have bf : n * R * ∑ o, W.p h.1 a o * bad n (l.next h a o) ≤ (n + 1) * R * bad (n + 1) h := by
          have := mul_le_mul_of_nonneg_left (T.fair n h hh) (by positivity : 0 ≤ (n : ℝ) * R)
          have := mul_nonneg hR (T.bad_nn (n + 1) h)
          linarith
        have step : ∀ (m' : ℕ) (_ : ∀ o, 0 < W.p h.1 a o → n = m' * H + left (W.come h.1 a o) + 1),
            ∑ o, W.p h.1 a o * (m' * F + F' (W.come h.1 a o)) ≤ ∑ o, W.p h.1 a o * (earn l π n (l.next h a o) + toll l π (fun n h => ex n h + st n h) n (l.next h a o) + Φ e' + n * R * bad n (l.next h a o)) := fun m' hm => sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · refine mul_le_mul_of_nonneg_left ?_ e.le
            have h3 := ih m' (l.next h a o) e' (hm o e) (hh.next trivial e) (V' o e) hP'
            have e5 : (l.next h a o).2.2 (l.next h a o).1 = F' (W.come h.1 a o) := rfl
            rw [e5] at h3; linarith
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul, mul_left_comm _ ((n : ℝ) * R), ← mul_sum] at step
        have f2 : ∑ o, W.p h.1 a o * ((h.2.2 h.1 - F' h.1) + (if left h.1 = 0 then 0 else h.2.2 (W.come h.1 a o) - F' (W.come h.1 a o))) ≤ ∑ o, W.p h.1 a o * (Φ e - Φ e' + st n h) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (f' o e) e.le
        rw [← sum_mul, W.one, one_mul] at f2
        rw [e1, e2]
        rcases Nat.eq_zero_or_pos (left h.1) with hl0 | hl0
        · rw [ite_eq_left hl0] at o1
          simp only [ite_eq_left hl0, add_zero] at f2
          rw [← sum_mul, W.one, one_mul] at f2
          rcases m with _ | m
          · have : n = 0 := by omega
            subst this
            have b8 : 0 ≤ Φ e' := by
              obtain ⟨o, ho⟩ : ∃ o, 0 < W.p h.1 a o := by
                by_contra hc'; push Not at hc'
                have := sum_nonpos fun x (_ : x ∈ univ) => hc' x
                rw [W.one] at this; linarith
              exact hΦ0 0 _ e' (hh.next trivial ho) (V' o ho)
            have := mul_nonneg hR (T.bad_nn 1 h)
            simp only [earn, toll, mul_zero, sum_const_zero]; push_cast; linarith
          · have h3 := step m fun o ho => by
              have := (come_left K ho).2 hl0
              rw [add_assoc, this]; rw [hl0] at h1; linarith [Nat.succ_mul m H]
            have h4 : F ≤ ∑ o, W.p h.1 a o * F' (W.come h.1 a o) := by
              rw [← hF h.1 a hl0, ← W.moves]
              refine sum_le_sum fun o _ => ?_
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · have := hP' (W.come h.1 a o)
                rw [(come_left K e).2 hl0] at this
                exact mul_le_mul_of_nonneg_left this e.le
            push_cast; linarith
        · rw [ite_eq_right hl0.ne'] at o1
          simp only [ite_eq_right hl0.ne'] at f2
          have h3 := step m fun o ho => by
            have := (come_left K ho).1 hl0
            omega
          have h4 : ∑ o, W.p h.1 a o * h.2.2 (W.come h.1 a o) = ahead Q h.2.2 h.1 a := W.moves _ _ _
          simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, W.one, one_mul] at f2
          push_cast; linarith
  have hN' : N = m * H + left g₀ + 1 := by rw [hN, Nat.succ_mul, add_assoc, h0]
  have top0 : ∀ g, plan Q W.r (left g + 1) g ≤ high left (lo + R) g := fun g => by have := pl (left g + 1) g; unfold high; push_cast at this; exact this
  have h1 := key N m x₁ e₀ hN' .start he₀ top0
  have h2 := other_top K hF C σ N m x₀ (by rw [hx]; exact hN')
  have h3 := top0 g₀
  rw [hx] at h2
  change m * F + high left (lo + R) g₀ - _ ≤ _ at h1
  linarith

/-- **A backup at the own place alone is enough**, if the lead begins high. Whatever else is written: `S` holds the places that can be come to. The price is what the lead can fall by at them all, ONCE; not `N`, not how far the hope moves. -/
theorem own_place (K : Clock Q H left) (hw : ∀ g, g ∈ wr g) (T : Hopes W left I wr lo R (g₀, μ₀, high left (lo + R)) N Good ex bad) (hr : ∀ g a, lo ≤ W.r g a) (hr' : ∀ g a, W.r g a ≤ lo + R)
    {S : Finset G} (hS0 : g₀ ∈ S) (hS : ∀ g ∈ S, ∀ a x, 0 < Q.c g a x → Q.go g a x ∈ S)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left I wr) (does' Q left I) N (g₀, μ₀, high left (lo + R)) ≤
      toll (goes W left I wr) (does' Q left I) ex N (g₀, μ₀, high left (lo + R)) + R * ∑ g ∈ S, ((left g : ℝ) + 1) + N * R * bad N (g₀, μ₀, high left (lo + R)) := by
  classical
  have inS : ∀ {n h}, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) n h → h.1 ∈ S ∧ ∀ g, high left lo g ≤ h.2.2 g := fun hh => by
    induction hh with
    | start => exact ⟨hS0, fun g => mul_le_mul_of_nonneg_left (by linarith [hr g (Classical.arbitrary A), hr' g (Classical.arbitrary A)]) (by positivity)⟩
    | next _ _ hp ih => exact ⟨come_in hp fun x hx => hS _ ih.1 _ x hx, lower_lo K T.lo_le ih.2⟩
  have h := owes K hw T hr hr' (Va := fun h (f : G → ℝ) => h.2.2 = f) (Φ := fun f => ∑ g ∈ S, (f g - high left lo g)) (st := fun _ _ => 0) (fun _ _ _ => le_rfl)
    (fun n h e hh he => by subst he; exact sum_nonneg fun g _ => sub_nonneg.2 ((inS hh).2 g))
    (fun n h e hh he => by
      subst he
      refine ⟨lower Q left I wr h, fun _ _ => rfl, fun o ho => ?_⟩
      set f' := lower Q left I wr h
      set g' := W.come h.1 (does' Q left I n h) o
      have nn : ∀ g, 0 ≤ h.2.2 g - f' g := fun g => sub_nonneg.2 (lower_le g)
      have e1 : ∑ g ∈ S, (h.2.2 g - high left lo g) - ∑ g ∈ S, (f' g - high left lo g) = ∑ g ∈ S, (h.2.2 g - f' g) := by rw [← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
      rw [add_zero, e1]
      have i1 := (inS hh).1
      split_ifs with e
      · rw [add_zero]; exact single_le_sum (fun g _ => nn g) i1
      · have i2 : g' ∈ S := (inS (hh.next trivial ho)).1
        have ne : h.1 ≠ g' := fun e' => by
          have := (come_left K ho).1 (Nat.pos_of_ne_zero e)
          change left g' + 1 = _ at this
          rw [← e'] at this; omega
        rw [← sum_pair (f := fun g => h.2.2 g - f' g) ne]
        exact sum_le_sum_of_subset_of_nonneg (by intro g hg; rcases mem_insert.1 hg with e | e; exacts [e ▸ i1, mem_singleton.1 e ▸ i2]) fun g _ _ => nn g)
    (e₀ := high left (lo + R)) rfl hN h0 C σ hx
  simp only [add_zero] at h
  refine h.trans (le_of_eq ?_)
  congr 2
  rw [mul_sum]; exact sum_congr rfl fun g _ => by unfold high; ring

/-- **A backup at every place, one step an act**: the falls of the hope count over two episodes' length, and not by the number of places. -/
theorem every_place (K : Clock Q H left) (hw : ∀ g, wr g = Set.univ) (T : Hopes W left I wr lo R (g₀, μ₀, high left (lo + R)) N Good ex bad) (hr : ∀ g a, lo ≤ W.r g a) (hr' : ∀ g a, W.r g a ≤ lo + R)
    {st : ℕ → ERec G M → ℝ} (st_nn : ∀ n h, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) (n + 1) h → 0 ≤ st n h)
    (hst : ∀ n h o, Some (goes W left I wr) N (g₀, μ₀, high left (lo + R)) (n + 1) h → 0 < W.p h.1 (does' Q left I n h) o → ∀ g a, I.hope h.2.1 g a - I.hope (I.write h.2.1 h.1 (does' Q left I n h) (W.pay h.1 (does' Q left I n h) o)) g a ≤ st n h)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left I wr) (does' Q left I) N (g₀, μ₀, high left (lo + R)) ≤
      toll (goes W left I wr) (does' Q left I) (fun n h => ex n h + 2 * H * st n h) N (g₀, μ₀, high left (lo + R)) + 2 * (H * R) + N * R * bad N (g₀, μ₀, high left (lo + R)) := by
  have hR : 0 ≤ R := by linarith [hr g₀ (Classical.arbitrary A), hr' g₀ (Classical.arbitrary A)]
  have hH : 0 < H := by omega
  have low : ∀ (h : ERec G M) g, lower Q left I wr h g = min (h.2.2 g) (top (spoken Q left I h) g) := fun h g => ite_eq_left (by rw [hw]; exact Set.mem_univ g)
  have h := owes K (fun g => by rw [hw]; exact Set.mem_univ g) T hr hr' (Ph := ℕ → ℝ) (Va := fun h e => (0 ≤ e 0 ∧ Monotone e) ∧ ∀ g, h.2.2 g - lower Q left I wr h g ≤ e (left g)) (Φ := fun e => 2 * ∑ k ∈ range H, e k) (st := fun n h => 2 * H * st n h)
    (fun n h hh => mul_nonneg (by positivity) (st_nn n h hh))
    (fun n h e _ he => mul_nonneg zero_le_two (sum_nonneg fun k _ => he.1.1.trans (he.1.2 (Nat.zero_le k))))
    (fun n h e hh he => by
      obtain ⟨⟨e0, mono⟩, v⟩ := he
      have s0 := st_nn n h hh
      have ek : ∀ k, 0 ≤ e k := fun k => e0.trans (mono (Nat.zero_le k))
      refine ⟨fun k => st n h + if k = 0 then 0 else e (k - 1), fun o ho => ⟨⟨by simpa using s0, monotone_nat_of_le_succ fun k => ?_⟩, fun g => ?_⟩, fun o ho => ?_⟩
      · simp only [Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
        split_ifs with hk
        · linarith [ek k]
        · linarith [mono (Nat.sub_le k 1)]
      · set h' := (goes W left I wr).next h (does' Q left I n h) o
        have e1 : h'.2.2 = lower Q left I wr h := rfl
        have q0 : 0 ≤ st n h + if left g = 0 then 0 else e (left g - 1) := by split_ifs <;> linarith [ek (left g - 1)]
        rw [low h', e1, sub_le_comm, le_min_iff]
        refine ⟨by linarith, ?_⟩
        have h1 : lower Q left I wr h g ≤ top (spoken Q left I h) g := by rw [low]; exact min_le_right _ _
        have h2 : top (spoken Q left I h) g ≤ top (spoken Q left I h') g + (st n h + if left g = 0 then 0 else e (left g - 1)) := by
          refine sup'_le univ_nonempty _ fun a _ => ?_
          have h3 := le_top (spoken Q left I h') g a
          have h4 := hst n h o hh ho g a
          have e2 : spoken Q left I h' g a = I.hope (I.write h.2.1 h.1 (does' Q left I n h) (W.pay h.1 (does' Q left I n h) o)) g a + if left g = 0 then 0 else ahead Q (lower Q left I wr h) g a := rfl
          rw [e2] at h3
          change I.hope h.2.1 g a + (if left g = 0 then 0 else ahead Q h.2.2 g a) ≤ _
          split_ifs at h3 ⊢ with hg
          · linarith
          · have h5 := ahead_clock K (f := h.2.2) (f' := fun g' => lower Q left I wr h g' + e (left g - 1)) (a := a) (Nat.pos_of_ne_zero hg) fun g' hg' => by
              have := v g'; rw [show left g' = left g - 1 by omega] at this; linarith
            rw [ahead_add, ahead_const] at h5; linarith
        linarith
      · obtain ⟨H', rfl⟩ : ∃ H', H = H' + 1 := ⟨H - 1, by omega⟩
        have e1 : ∑ k ∈ range (H' + 1), (st n h + if k = 0 then 0 else e (k - 1)) = (H' + 1) * st n h + ∑ k ∈ range H', e k := by
          rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, sum_range_succ']; simp
        rw [e1, sum_range_succ]
        have v1 := (v h.1).trans (mono (Nat.lt_succ_iff.1 (K.lt h.1)))
        have v2 := (v (W.come h.1 (does' Q left I n h) o)).trans (mono (Nat.lt_succ_iff.1 (K.lt _)))
        push_cast
        split_ifs <;> linarith [ek H'])
    (e₀ := fun _ => R) ⟨⟨hR, fun _ _ _ => le_rfl⟩, fun g => by
      rw [low, sub_le_comm, le_min_iff]
      change high left (lo + R) g - R ≤ high left (lo + R) g ∧ _
      refine ⟨by linarith, le_trans ?_ (le_top _ g (Classical.arbitrary A))⟩
      have := T.lo_le μ₀ g (Classical.arbitrary A)
      change high left (lo + R) g - R ≤ I.hope μ₀ g _ + if left g = 0 then 0 else ahead Q (high left (lo + R)) g _
      split_ifs with e
      · unfold high; rw [e]; push_cast; linarith
      · have h2 := ahead_clock K (f := fun _ => left g * (lo + R)) (f' := high left (lo + R)) (a := Classical.arbitrary A) (Nat.pos_of_ne_zero e) fun g' hg' => by
          have e2 : (left g' : ℝ) + 1 = left g := by exact_mod_cast hg'
          rw [high, e2]
        rw [ahead_const] at h2; unfold high at h2 ⊢; linarith⟩ hN h0 C σ hx
  refine h.trans (le_of_eq ?_)
  simp only [sum_const, card_range, nsmul_eq_mul]
end Rounds

/-! ### The filter's agent, in episodes -/

section Filter
open Episodes hiding life act kept
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E : ℝ} {N H m : ℕ} {left : G → ℕ} {g₀ : G} {wr : G → Set G}

/-- `Hopes.bad` adds up to no more than its first count. -/
lemma Hopes.sum {M : Type*} {I : Mind G A M} {x₁ : ERec G M} {Good : M → Prop} {ex bad : ℕ → ERec G M → ℝ} (T : Hopes W left I wr lo R x₁ N Good ex bad) :
    ∀ n h, Some (goes W left I wr) N x₁ n h → toll (goes W left I wr) (does' Q left I) (fun n h => bad (n + 1) h) n h ≤ n * bad n h
  | 0, _, _ => by simp [toll]
  | n + 1, h, hh => by
    have h1 : ∑ o, W.p h.1 (does' Q left I n h) o * toll (goes W left I wr) (does' Q left I) (fun n h => bad (n + 1) h) n ((goes W left I wr).next h (does' Q left I n h) o) ≤ n * bad (n + 1) h := by
      refine le_trans (sum_le_sum fun o _ => ?_) ((mul_sum _ _ _).symm.le.trans (mul_le_mul_of_nonneg_left (T.fair n h hh) n.cast_nonneg))
      rw [mul_left_comm]
      rcases (W.nn h.1 (does' Q left I n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · exact mul_le_mul_of_nonneg_left (Hopes.sum T n _ (hh.next trivial e)) e.le
    rw [toll]; push_cast
    change bad (n + 1) h + ∑ o, W.p h.1 (does' Q left I n h) o * _ ≤ _
    linarith

/-- What the own act tells, in nats. -/
noncomputable def lesson (Q : Map G A X) (left : G → ℕ) (φ : G → A → k → ℝ) (I : Mind G A (Matrix k k ℝ × (k → ℝ))) (v : ℝ) (n : ℕ) (h : ERec G (Matrix k k ℝ × (k → ℝ))) : ℝ :=
  Real.log (1 + φ h.1 (does' Q left I n h) ⬝ᵥ h.2.1.1 *ᵥ φ h.1 (does' Q left I n h) / v)

/-- **The filter meets `Hopes`**, whatever places are backed up; and what it is taught and how far its hope moves add up as they do in `episodes`. -/
theorem filter_hopes [Nonempty k] (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (F₀ : G → ℝ) :
    ∃ bad : ℕ → ERec G (Matrix k k ℝ × (k → ℝ)) → ℝ,
      Hopes W left (filter φ v ζ E lo R) wr lo R (g₀, (1, 0), F₀) N (fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E)
        (fun n h => R / Real.log 2 * lesson Q left φ (filter φ v ζ E lo R) v n h + 2 * √(v * E / Real.log 2) * √(lesson Q left φ (filter φ v ζ E lo R) v n h) + 2 * ζ) bad ∧
      N * bad N (g₀, (1, 0), F₀) ≤ 1 ∧
      (∀ n h, Some (goes W left (filter φ v ζ E lo R) wr) N (g₀, (1, 0), F₀) (n + 1) h → 0 ≤ lesson Q left φ (filter φ v ζ E lo R) v n h) ∧
      toll (goes W left (filter φ v ζ E lo R) wr) (does' Q left (filter φ v ζ E lo R)) (lesson Q left φ (filter φ v ζ E lo R) v) N (g₀, (1, 0), F₀) ≤ nats k B v N ∧
      ∀ n h o, Some (goes W left (filter φ v ζ E lo R) wr) N (g₀, (1, 0), F₀) (n + 1) h → 0 < W.p h.1 (does' Q left (filter φ v ζ E lo R) n h) o → ∀ g a,
        (filter φ v ζ E lo R).hope h.2.1 g a - (filter φ v ζ E lo R).hope ((filter φ v ζ E lo R).write h.2.1 h.1 (does' Q left (filter φ v ζ E lo R) n h) (W.pay h.1 (does' Q left (filter φ v ζ E lo R) n h) o)) g a ≤
          √B * (Y + ζ) * √(1 / v) * √(lesson Q left φ (filter φ v ζ E lo R) v n h) + 3 / 2 * (√E * √B) * lesson Q left φ (filter φ v ζ E lo R) v n h + R * bad (n + 1) h := by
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
  set l := goes W left I wr with hl
  set π := does' (M := Matrix k k ℝ × (k → ℝ)) Q left I with hπ
  set x₁ : ERec G (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), F₀) with hx₁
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
  set st := stake (fun (_ : ℕ) (h : ERec G (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  set bad : ℕ → ERec G (Matrix k k ℝ × (k → ℝ)) → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have cutlo : ∀ μ g a, lo ≤ I.hope μ g a := fun _ _ _ => cut_low _ _ _
  have cuthi : ∀ μ g a, I.hope μ g a ≤ lo + R := fun _ _ _ => cut_top hR0 _
  have les0 : ∀ n h, Some l N x₁ (n + 1) h → 0 ≤ lesson Q left φ I v n h := fun n h hh => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (Mm.pos hv hh) _) hv.le))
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
  refine ⟨bad, ⟨cutlo, cuthi, fun μ hμ g a => ?_, fun n h hh hG => ?_, fun n h hh => ?_, fun n h => by simp only [hbad]; positivity, fails, fun n h hh => ?_⟩, ?_, les0, ?_, fun n h o hh ho g a => ?_⟩
  · have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  · -- the doubt at the own act
    set a := π n h
    have n0 : 0 ≤ lesson Q left φ I v n h := les0 n h hh
    have c1 : 0 ≤ R / Real.log 2 * lesson Q left φ I v n h := by positivity
    have c2 : 0 ≤ 2 * √(v * E / Real.log 2) * √(lesson Q left φ I v n h) := by positivity
    set z := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hz
    have hz0 : 0 ≤ z := Gaussian.form_nonneg hG.1 _
    have hlz : lesson Q left φ I v n h = Real.log (1 + z / v) := rfl
    rcases le_or_gt z v with hzv | hzv
    · have hch : z ≤ v * lesson Q left φ I v n h / Real.log 2 := by
        have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 two_pos) (sub_nonneg.2 ((div_le_one hv).2 hzv)) (div_nonneg hz0 hv.le) (by ring)
        simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h1
        rw [show (1 - z / v) * 1 + z / v * 2 = 1 + z / v by ring, ← hlz] at h1
        rw [le_div_iff₀ hl2]
        calc z * Real.log 2 = v * (z / v * Real.log 2) := by field_simp
          _ ≤ _ := mul_le_mul_of_nonneg_left h1 hv.le
      have h1 := (abs_le.1 (two _ hG h.1 a)).2
      have h2 := (abs_le.1 (hr' h.1 a)).1
      have h3 : √E * √z ≤ √(v * E / Real.log 2) * √(lesson Q left φ I v n h) := by
        rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by positivity)]
        refine Real.sqrt_le_sqrt ((mul_le_mul_of_nonneg_left hch hE0).trans (le_of_eq (by ring)))
      rw [dotProduct_sub] at h1
      have h4 : I.hope h.2.1 h.1 a - W.r h.1 a ≤ 2 * √(v * E / Real.log 2) * √(lesson Q left φ I v n h) + 2 * ζ := cut_sub (hlo _ _) (by linarith) (by positivity)
      linarith
    · have h1 : Real.log 2 ≤ lesson Q left φ I v n h := Real.log_le_log two_pos (by have := (one_lt_div hv).2 hzv; linarith)
      have h2 : R ≤ R / Real.log 2 * lesson Q left φ I v n h := by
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
  · -- how far the hope falls
    set a' := π n h
    have n0 : 0 ≤ lesson Q left φ I v n h := les0 n h hh
    by_cases hG : F h.2.1
    · have hy : |W.pay h.1 a' o - φ h.1 a' ⬝ᵥ w| ≤ Y + ζ := by
        rw [show W.pay h.1 a' o - φ h.1 a' ⬝ᵥ w = (W.pay h.1 a' o - W.r h.1 a') + (W.r h.1 a' - φ h.1 a' ⬝ᵥ w) by ring]
        exact (abs_add_le _ _).trans (add_le_add (hc _ _ _ ho) (hr' _ _))
      have h1 := hope_moves hG.1 hv hG.2 hy ((Mm.form_le hv _ hh).trans (hB g a)) lo R ζ
      have e : √(lesson Q left φ I v n h / v) = √(1 / v) * √(lesson Q left φ I v n h) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
      have h2 : |I.hope (I.write h.2.1 h.1 a' (W.pay h.1 a' o)) g a - I.hope h.2.1 g a| ≤ √B * (Y + ζ) * √(lesson Q left φ I v n h / v) + 3 / 2 * (√E * √B) * lesson Q left φ I v n h := h1
      rw [e] at h2
      have : 0 ≤ R * bad (n + 1) h := mul_nonneg hR0 (by simp only [hbad]; positivity)
      linarith [(abs_le.1 h2).1]
    · have := mul_le_mul_of_nonneg_left (fails _ h hh hG) hR0
      have c1 : 0 ≤ √B * (Y + ζ) * √(1 / v) * √(lesson Q left φ I v n h) := by positivity
      have c2 : 0 ≤ 3 / 2 * (√E * √B) * lesson Q left φ I v n h := by positivity
      linarith [cuthi h.2.1 g a, cutlo (I.write h.2.1 h.1 a' (W.pay h.1 a' o)) g a]

/-- **One backup an act, at the own place, by the filter's hope.** No factor for `H` on anything that grows with `N`: once, for the lead to come down, `R` times the acts left summed over the places. -/
theorem one_backup [Nonempty k] (K : Clock Q H left) (hw : ∀ g, g ∈ wr g) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) {P : Finset G} (hP0 : g₀ ∈ P) (hP : ∀ g ∈ P, ∀ a x, 0 < Q.c g a x → Q.go g a x ∈ P)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left (filter φ v ζ E lo R) wr) (does' Q left (filter φ v ζ E lo R)) N (g₀, (1, 0), high left (lo + R)) ≤
      2 * √(v * E / Real.log 2) * √(N * nats k B v N) + 2 * N * ζ + R / Real.log 2 * nats k B v N + R * ∑ g ∈ P, ((left g : ℝ) + 1) + R := by
  have hN0 : 0 < N := by rw [hN]; exact Nat.mul_pos m.succ_pos (by omega)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  obtain ⟨bad, T, t1, t2, t3, -⟩ := filter_hopes (left := left) (wr := wr) (g₀ := g₀) hN0 hv hY hr' hc hS hB hE hlo hhi (high left (lo + R))
  refine (own_place K hw T hlo hhi hP0 hP hN h0 C σ hx).trans ?_
  have t4 := toll_root (L := goes W left (filter φ v ζ E lo R) wr) (π := does' Q left (filter φ v ζ E lo R)) (N := N) (fun n h hh => t2 n h (some_way hh)) t3 (nats_nonneg hv hB0 N)
  rw [toll_add, toll_add, toll_mul, toll_mul, toll_const]
  have h1 := mul_le_mul_of_nonneg_left t4 (by positivity : 0 ≤ 2 * √(v * E / Real.log 2))
  have h2 := mul_le_mul_of_nonneg_left t3 (div_nonneg hR0 (Real.log_nonneg one_le_two))
  have h3 := mul_le_mul_of_nonneg_left t1 hR0
  linarith

/-- **One backup an act at every place**: once only `3 R H`, but how far the hope moves counts over two episodes' length. -/
theorem all_backups [Nonempty k] (K : Clock Q H left) (hw : ∀ g, wr g = Set.univ) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left (filter φ v ζ E lo R) wr) (does' Q left (filter φ v ζ E lo R)) N (g₀, (1, 0), high left (lo + R)) ≤
      2 * √(v * E / Real.log 2) * √(N * nats k B v N) + 2 * N * ζ + R / Real.log 2 * nats k B v N
        + 2 * H * (√B * (Y + ζ) * √(1 / v) * √(N * nats k B v N) + 3 / 2 * (√E * √B) * nats k B v N) + (4 * (H * R) + R) := by
  have hN0 : 0 < N := by rw [hN]; exact Nat.mul_pos m.succ_pos (by omega)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  obtain ⟨bad, T, t1, t2, t3, t5⟩ := filter_hopes (left := left) (wr := wr) (g₀ := g₀) hN0 hv hY hr' hc hS hB hE hlo hhi (high left (lo + R))
  refine (every_place K hw T hlo hhi (st := fun n h => √B * (Y + ζ) * √(1 / v) * √(lesson Q left φ (filter φ v ζ E lo R) v n h) + 3 / 2 * (√E * √B) * lesson Q left φ (filter φ v ζ E lo R) v n h + R * bad (n + 1) h)
    (fun n h hh => by have := t2 n h hh; have := T.bad_nn (n + 1) h; positivity) t5 hN h0 C σ hx).trans ?_
  have t4 := toll_root (L := goes W left (filter φ v ζ E lo R) wr) (π := does' Q left (filter φ v ζ E lo R)) (N := N) (fun n h hh => t2 n h (some_way hh)) t3 (nats_nonneg hv hB0 N)
  have t6 := (T.sum N _ .start).trans t1
  rw [toll_add, toll_add, toll_add, toll_mul, toll_mul, toll_const, toll_mul, toll_add, toll_add, toll_mul, toll_mul, toll_mul]
  have h1 := mul_le_mul_of_nonneg_left t4 (by positivity : 0 ≤ 2 * √(v * E / Real.log 2))
  have h2 := mul_le_mul_of_nonneg_left t3 (div_nonneg hR0 (Real.log_nonneg one_le_two))
  have h3 := mul_le_mul_of_nonneg_left t1 hR0
  have h4 := mul_le_mul_of_nonneg_left t4 (by positivity : 0 ≤ √B * (Y + ζ) * √(1 / v))
  have h5 := mul_le_mul_of_nonneg_left t3 (by positivity : 0 ≤ 3 / 2 * (√E * √B))
  have h6 := mul_le_mul_of_nonneg_left t6 hR0
  have h7 := mul_le_mul_of_nonneg_left (add_le_add (add_le_add h4 h5) h6) (by positivity : (0 : ℝ) ≤ 2 * H)
  linarith
end Filter

/-! ### Home by a chance, at every act -/

section Lands
variable {ι : Type*} [Fintype ι] {c : ι → ℝ} {y : ι → G} {p : ℝ}

/-- What `f` is at home: `c` a law over the places `y`. -/
def home (c : ι → ℝ) (y : ι → G) (f : G → ℝ) : ℝ := ∑ i, c i * f (y i)

/-- **Whatever is done, wherever, the act lands at home by a chance `p`.** -/
structure Lands (Q : Map G A X) (c : ι → ℝ) (y : ι → G) (p : ℝ) : Prop where
  nn : ∀ i, 0 ≤ c i
  one : ∑ i, c i = 1
  pos : 0 < p
  least : ∀ (f : G → ℝ) (l : ℝ), (∀ g, l ≤ f g) → ∀ g a, p * home c y f + (1 - p) * l ≤ ahead Q f g a

lemma IsWay.le_of {π : G → A → ℝ} (w : IsWay π) {f : A → ℝ} {u : ℝ} {g : G} (h : ∀ a, f a ≤ u) : ∑ a, π g a * f a ≤ u := by
  rw [← one_mul u, ← w.one g, sum_mul]; exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (w.nn g a)

lemma IsWay.of_le {π : G → A → ℝ} (w : IsWay π) {f : A → ℝ} {l : ℝ} {g : G} (h : ∀ a, l ≤ f a) : l ≤ ∑ a, π g a * f a := by
  rw [← one_mul l, ← w.one g, sum_mul]; exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (w.nn g a)

lemma home_add (f f' : G → ℝ) : home c y (fun g => f g + f' g) = home c y f + home c y f' := by simp only [home, mul_add, sum_add_distrib]

lemma Lands.home_le (hQ : Lands Q c y p) {f : G → ℝ} {u : ℝ} (h : ∀ i, f (y i) ≤ u) : home c y f ≤ u := by
  rw [← one_mul u, ← hQ.one, sum_mul]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hQ.nn i)

lemma Lands.le_home (hQ : Lands Q c y p) {f : G → ℝ} {l : ℝ} (h : ∀ i, l ≤ f (y i)) : l ≤ home c y f := by
  rw [← one_mul l, ← hQ.one, sum_mul]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hQ.nn i)

lemma Lands.p_le (hQ : Lands Q c y p) (g : G) : p ≤ 1 := by
  have h := hQ.least (fun _ => 1) 0 (fun _ => zero_le_one) g (Classical.arbitrary A)
  rw [ahead_const] at h; simp only [home, mul_one, hQ.one, mul_zero, add_zero] at h; exact h

/-- After an act, whatever it is, `f` spreads by a part `p` less. -/
lemma Lands.closer (hQ : Lands Q c y p) {f : G → ℝ} {r : ℝ} (h : ∀ g g', f g - f g' ≤ r) (g a g' a') : ahead Q f g a - ahead Q f g' a' ≤ (1 - p) * r := by
  have : Nonempty G := ⟨g⟩
  have hp := hQ.p_le g
  have b1 : BddAbove (Set.range f) := ⟨f g + r, by rintro _ ⟨x, rfl⟩; linarith [h x g]⟩
  have b2 : BddBelow (Set.range f) := ⟨f g - r, by rintro _ ⟨x, rfl⟩; linarith [h g x]⟩
  have h1 := hQ.least (fun g => -1 * f g) (-1 * ⨆ x, f x) (fun x => by linarith [le_ciSup b1 x]) g a
  have h2 := hQ.least f (⨅ x, f x) (fun x => ciInf_le b2 x) g' a'
  have e : home c y (fun g => -1 * f g) = -1 * home c y f := by simp only [home, mul_sum]; exact sum_congr rfl fun _ _ => by ring
  rw [ahead_mul, e] at h1
  have h3 : (⨆ x, f x) - ⨅ x, f x ≤ r := by
    have : (⨆ x, f x) ≤ r + ⨅ x, f x := ciSup_le fun x => by
      have : f x - r ≤ ⨅ x, f x := le_ciInf fun x' => by linarith [h x x']
      linarith
    linarith
  have := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 - p)
  linarith

/-- What rises everywhere by `β` an act doesn't do so by more than the acts pay. -/
lemma floor_le {π : G → A → ℝ} (hπ : IsWay π) {f e : G → ℝ} {β u r : ℝ} (g₀ : G) (h : ∀ g g', f g - f g' ≤ r) (he : ∀ g, e g ≤ u) (hβ : ∀ g, β ≤ e g + push Q π f g - f g) : β ≤ u := by
  have : Nonempty G := ⟨g₀⟩
  have b1 : BddAbove (Set.range f) := ⟨f g₀ + r, by rintro _ ⟨x, rfl⟩; linarith [h x g₀]⟩
  refine le_of_forall_pos_le_add fun ε hε => ?_
  obtain ⟨g, hg⟩ := exists_lt_of_lt_ciSup (sub_lt_self (⨆ x, f x) hε)
  have h1 := push_mono (Q := Q) hπ (fun g => le_ciSup b1 g) g
  rw [push_const hπ] at h1
  linarith [hβ g, he g]
end Lands

/-! ### The agent -/

section Agent
variable {W : World Q O} {P : Map G A X'} {I : Mind G A M} {η : ℝ}

/-- A record: the place, the memory, the KEPT lead, and what was told of each act so far. -/
abbrev KRec (G A M : Type*) := G × M × (G → ℝ) × (G → A → ℝ)

/-- What an act is told to be worth: its hope, and the kept lead after it. Nothing is solved. -/
def tells (P : Map G A X') (I : Mind G A M) (h : KRec G A M) (g : G) (a : A) : ℝ := I.hope h.2.1 g a + ahead P h.2.2.1 g a

/-- **One backup**: the mean of what is told, by the way in force. -/
noncomputable def backup (P : Map G A X') (I : Mind G A M) (η : ℝ) (h : KRec G A M) (g : G) : ℝ := ∑ a, force η h.2.2.2 g a * tells P I h g a

/-- What an act does to the record. -/
noncomputable def does (W : World Q O) (P : Map G A X') (I : Mind G A M) (η : ℝ) : Life (KRec G A M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), backup P I η h, fun g a => h.2.2.2 g a + tells P I h g a)
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

/-- **The agent's life.** Its lead is moved by one backup an act. `P` is the body it backs up on; the true one, but for `gap` below. -/
noncomputable def keeps (W : World Q O) (P : Map G A X') (I : Mind G A M) (η : ℝ) : Life (KRec G A M) Unit (A × O) :=
  drawn (does W P I η) (fun h => force η h.2.2.2 h.1) (fun _ _ => (soft_pos _ _).le) (fun _ => soft_one _)

lemma backup_eq (h : KRec G A M) (g : G) : backup P I η h g = ∑ a, force η h.2.2.2 g a * I.hope h.2.1 g a + push P (force η h.2.2.2) h.2.2.1 g := by
  simp only [backup, tells, push, mul_add, sum_add_distrib]

variable {ι : Type*} [Fintype ι] {c : ι → ℝ} {y : ι → G} {p T lo R : ℝ} {N : ℕ} {g₀ : G} {μ₀ : M}

/-- The kept lead spreads by `R T` at most, all along. -/
lemma kept_even (hQ : Lands P c y p) (hT : T = 1 / p) (hR : 0 ≤ R) (hlo : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) n h → ∀ g a, lo ≤ I.hope h.2.1 g a) (hhi : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) n h → ∀ g a, I.hope h.2.1 g a ≤ lo + R)
    {n h} (hh : Some (keeps W P I η) N (g₀, μ₀, 0, 0) n h) : ∀ g g', h.2.2.1 g - h.2.2.1 g' ≤ R * T := by
  have hp := hQ.pos
  induction hh with
  | start => intro g g'; change (0 : ℝ) - 0 ≤ _; rw [hT]; have : 0 ≤ R * (1 / p) := by positivity
             linarith
  | @next n h _ y hh _ _ ih =>
    intro g g'
    change backup P I η h g - backup P I η h g' ≤ _
    have w := force_way η h.2.2.2
    have m1 := (mean_mem w (hlo _ _ hh) (hhi _ _ hh) g).2
    have m2 := (mean_mem w (hlo _ _ hh) (hhi _ _ hh) g').1
    have m3 : push P (force η h.2.2.2) h.2.2.1 g - push P (force η h.2.2.2) h.2.2.1 g' ≤ (1 - p) * (R * T) := by
      set f := h.2.2.1
      have k1 : ∀ a', push P (force η h.2.2.2) f g ≤ ahead P f g' a' + (1 - p) * (R * T) := fun a' => IsWay.le_of w fun a => by linarith [hQ.closer ih g a g' a']
      have k2 : push P (force η h.2.2.2) f g - (1 - p) * (R * T) ≤ push P (force η h.2.2.2) f g' := IsWay.of_le w fun a' => by linarith [k1 a']
      linarith
    have e : p * (R * T) = R := by rw [hT]; field_simp
    rw [backup_eq, backup_eq]; linarith

variable {ex low stir : ℕ → KRec G A M → ℝ} {gap : G → A → ℝ}

/-- **The loss of an agent that keeps its lead and never solves for it.** Any step `η`. `s` is how far the hope FALLS anywhere, by an act; `gap` where the body it backs up on isn't the true one. Nothing is asked of how near the kept lead is to the true one. -/
theorem kept (hη : 0 < η) (hN : 0 < N) (hQ : Lands P c y p) (hT : T = 1 / p)
    (hlo : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) n h → ∀ g a, lo ≤ I.hope h.2.1 g a) (hhi : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) n h → ∀ g a, I.hope h.2.1 g a ≤ lo + R)
    (hgap : ∀ (f : G → ℝ) (r : ℝ), (∀ g g', f g - f g' ≤ r) → ∀ g a, |ahead Q f g a - ahead P f g a| ≤ r * gap g a)
    (hlow : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) (n + 1) h → ∑ a, force η h.2.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → KRec G A M → A → ℝ} (hs : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', I.hope h.2.1 g a' - I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' ≤ s n h a)
    (hstir : ∀ n h, Some (keeps W P I η) N (g₀, μ₀, 0, 0) (n + 1) h → ∑ a, force η h.2.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (keeps W P I η) (fun _ _ => ()) N (g₀, μ₀, 0, 0) ≤
      toll (keeps W P I η) (fun _ _ => ()) (fun n h => ex n h + low n h + (1 + 3 * T) * stir n h + R * T * (sums L b σ N x₀ gap / N + ∑ a, force η h.2.2.2 h.1 a * gap h.1 a)) N (g₀, μ₀, 0, 0) + Real.log (Fintype.card A) / η + (7 * (R * T) + R) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hp := hQ.pos
  have hpT : p * T = 1 := by rw [hT]; field_simp
  have hT0 : 0 < T := by rw [hT]; positivity
  have hR : 0 ≤ R := by
    have a := Classical.arbitrary A
    linarith [hlo N _ .start g₀ a, hhi N _ .start g₀ a]
  have hRT : 0 ≤ R * T := by positivity
  set l := keeps W P I η with hl
  set cost := fun n (h : KRec G A M) => ex n h + low n h + (1 + 3 * T) * stir n h + R * T * (sums L b σ N x₀ gap / N + ∑ a, force η h.2.2.2 h.1 a * gap h.1 a) with hcost
  set K := earn L σ N x₀ / N with hK
  have even : ∀ {n h}, Some l N (g₀, μ₀, 0, 0) n h → ∀ g g', h.2.2.1 g - h.2.2.1 g' ≤ R * T := fun hh => kept_even hQ hT hR hlo hhi hh
  have near : ∀ {n h}, Some l N (g₀, μ₀, 0, 0) n h → ∀ g, h.2.2.1 g - home c y h.2.2.1 ≤ R * T := fun hh g => by
    have := hQ.le_home (f := (_ : KRec G A M).2.2.1) (l := _ - R * T) fun i => sub_le_comm.1 (even hh g (y i))
    linarith
  set Γ : KRec G A M → G → A → ℝ := fun h g a => (h.2.2.2 g a + -1 * crest η (h.2.2.2 g)) + ((backup P I η h g - home c y h.2.2.1) + (h.2.2.1 g - home c y h.2.2.1)) with hΓ
  set Ψ : KRec G A M → ℝ → ℝ := fun h β => sums L b σ N x₀ (Γ h) / N + (h.2.2.1 h.1 - home c y h.2.2.1) + 3 * T * β with hΨ
  have avg : ∀ F F' : G → A → ℝ, (∀ g a, F g a ≤ F' g a) → sums L b σ N x₀ F / N ≤ sums L b σ N x₀ F' / N := fun F F' h => div_le_div_of_nonneg_right (sums_mono h) hN'.le
  have cst : ∀ c : ℝ, sums L b σ N x₀ (fun _ _ => c) / N = c := fun c => by rw [sums_const, mul_div_cancel_left₀ _ hN'.ne']
  set Z := (lo + R) + 3 * (R * T) + 3 * T * (lo + R) with hZ
  have top : ∀ n h, Some l N (g₀, μ₀, 0, 0) n h → ∀ β, (∀ g, β ≤ backup P I η h g - h.2.2.1 g) → Ψ h β ≤ Z := fun n h hh β hβ => by
    have w := force_way η h.2.2.2
    have m := fun g => (mean_mem w (hlo _ _ hh) (hhi _ _ hh) g).2
    have h0 := near hh
    have h1 := avg (Γ h) (fun _ _ => (lo + R + R * T) + R * T) fun g a => by
      have c1 := le_crest hη (h.2.2.2 g) a
      have c2 := push_mono (Q := P) w (f := h.2.2.1) (f' := fun _ => home c y h.2.2.1 + R * T) (fun g => by linarith [h0 g]) g
      rw [push_const w] at c2
      simp only [hΓ]; rw [backup_eq]; linarith [m g, h0 g]
    rw [cst] at h1
    have h2 : β ≤ lo + R := floor_le (Q := P) w g₀ (even hh) m fun g => by rw [← backup_eq]; exact hβ g
    have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 3 * T)
    simp only [hΨ]; linarith [h0 h.1]
  have key : ∀ n h, Some l N (g₀, μ₀, 0, 0) n h → ∀ β, (∀ g, β ≤ backup P I η h g - h.2.2.1 g) → n * K - earn l (fun _ _ => ()) n h ≤ Z - Ψ h β + toll l (fun _ _ => ()) cost n h + n * (R * T / N) := by
    intro n
    induction n with
    | zero => intro h hh β hβ; simp only [earn, toll]; push_cast; linarith [top 0 h hh β hβ]
    | succ n ih =>
      intro h hh β hβ
      set π := force η h.2.2.2 with hπd
      have hπ : IsWay π := force_way η h.2.2.2
      set u := I.hope h.2.1 with hu
      set f := h.2.2.1 with hf
      set f' := backup P I η h with hf'
      set tl := tells P I h with htl
      set D : G → ℝ := fun g => f' g + -1 * f g with hD
      have fD : f' = fun g => f g + D g := by funext g; simp only [hD]; ring
      have hhome : home c y f' = home c y f + home c y D := by rw [fD, home_add]
      have hβD : ∀ g, β ≤ D g := fun g => by simp only [hD]; linarith [hβ g]
      -- the other's life under what is told
      have h2 : K ≤ low n h + sums L b σ N x₀ (fun g a => tl g a + -1 * f g) / N + R * T * (sums L b σ N x₀ gap / N) + R * T / N := by
        have h1 : ∀ g a, W.r g a ≤ low n h + ((tl g a + -1 * f g) + (R * T * gap g a + (f g + -1 * ahead Q f g a))) := fun g a => by
          have b1 := hlow n h hh g a
          have b2 := (abs_le.1 (hgap f _ (even hh) g a)).2
          have b3 : tl g a = u g a + ahead P f g a := rfl
          linarith
        have h3 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) h1
        rw [sums_pay C, sums_add (fun _ _ => low n h), sums_const, sums_add (fun g a => tl g a + -1 * f g), sums_add (fun g a => R * T * gap g a), sums_mul (R * T) gap] at h3
        have h4 := sums_lead C (f := f) (l := f (b x₀) - R * T) (σ := σ) (fun g => by linarith [even hh (b x₀) g]) N x₀
        have h5 : earn L σ N x₀ ≤ N * low n h + (sums L b σ N x₀ (fun g a => tl g a + -1 * f g) + (R * T * sums L b σ N x₀ gap + R * T)) := by linarith
        have h6 := div_le_div_of_nonneg_right h5 hN'.le
        rw [add_div, add_div, add_div, mul_div_cancel_left₀ _ hN'.ne', mul_div_assoc] at h6; linarith
      set E := sums L b σ N x₀ (fun g a => tl g a + -1 * f g) / N with hE
      -- the record after an act
      have h5 : ∀ a o, 0 < W.p h.1 a o → ∃ β', (∀ g, β' ≤ backup P I η (l.next h () (a, o)) g - (l.next h () (a, o)).2.2.1 g) ∧ sums L b σ N x₀ (Γ h) / N + E - 2 * home c y f + (f (W.come h.1 a o) - home c y f) - β + 3 * T * β + 2 * home c y f - (1 + 3 * T) * s n h a ≤ Ψ (l.next h () (a, o)) β' := fun a o ho => by
        have hs' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        set h' := l.next h () (a, o) with hh'
        have e1 : h'.2.2.2 = fun g a => h.2.2.2 g a + tl g a := rfl
        have e2 : h'.1 = W.come h.1 a o := rfl
        have e3 : h'.2.1 = I.write h.2.1 h.1 a (W.pay h.1 a o) := rfl
        have e4 : h'.2.2.1 = f' := rfl
        set π' := force η h'.2.2.2 with hπ'
        have wπ' : IsWay π' := force_way η h'.2.2.2
        have et : ∀ g a, π' g a = tilt (π g) (tl g) η a := fun g a => by rw [hπ', e1]; exact soft_tilt (h.2.2.2 g) (tl g) a
        have better : ∀ g, f' g ≤ ∑ a, π' g a * tl g a := fun g => by simp only [et]; exact turn_up (hπ.nn g) (hπ.one g) hη.le
        -- the next backup beside what was told
        have nxt : ∀ g, ∑ a, π' g a * tl g a + push P π' D g - s n h a ≤ backup P I η h' g := fun g => by
          rw [backup_eq, e4]
          have e5 : push P π' f' g = push P π' f g + push P π' D g := by rw [fD, push_add]
          have e6 : ∑ a, π' g a * tl g a = ∑ a, π' g a * u g a + push P π' f g := by simp only [htl, tells, push, mul_add, sum_add_distrib]; rfl
          have e7 : ∑ a', π' g a' * u g a' - s n h a ≤ ∑ a', π' g a' * I.hope h'.2.1 g a' := by
            rw [← one_mul (s n h a), ← wπ'.one g, sum_mul, ← sum_sub_distrib]
            exact sum_le_sum fun a' _ => by
              rw [← mul_sub]; refine mul_le_mul_of_nonneg_left ?_ (wπ'.nn g a')
              have := hs n h hh a o ho g a'; rw [e3]; linarith
          change _ ≤ ∑ a, π' g a * I.hope h'.2.1 g a + push P π' f' g
          linarith
        have land : ∀ g, p * home c y D + (1 - p) * β ≤ push P π' D g := fun g => IsWay.of_le wπ' fun a => hQ.least D β hβD g a
        have flr : β ≤ home c y D := hQ.le_home fun i => hβD _
        refine ⟨β - s n h a + p * (home c y D - β), fun g => by rw [e4]; linarith [nxt g, land g, better g], ?_⟩
        have g1 : ∀ g a', Γ h g a' + ((tl g a' + -1 * f g) + (β - s n h a - 2 * home c y D)) ≤ Γ h' g a' := fun g a' => by
          have c1 := crest_rise hη (h.2.2.2 g) (tl g)
          have c2 : ∑ a, soft η (fun a => h.2.2.2 g a + tl g a) a * tl g a = ∑ a, π' g a * tl g a := rfl
          rw [c2] at c1
          have c3 := nxt g
          have c4 := land g
          have c5 := mul_nonneg hp.le (sub_nonneg.2 flr)
          change _ ≤ (h.2.2.2 g a' + tl g a' + -1 * crest η (fun a => h.2.2.2 g a + tl g a)) + ((backup P I η h' g - home c y f') + (f' g - home c y f'))
          have c6 : Γ h g a' = (h.2.2.2 g a' + -1 * crest η (h.2.2.2 g)) + ((f' g - home c y f) + (f g - home c y f)) := rfl
          rw [c6, hhome]; linarith
        have g2 := avg _ _ g1
        rw [sums_add (Γ h), sums_add (fun g a => tl g a + -1 * f g), add_div, add_div, cst] at g2
        have g3 := hβD (W.come h.1 a o)
        have e8 : 3 * T * (β - s n h a + p * (home c y D - β)) = 3 * T * β - 3 * T * s n h a + 3 * (home c y D - β) := by
          have : 3 * T * (p * (home c y D - β)) = 3 * (p * T) * (home c y D - β) := by ring
          rw [mul_add, this, hpT]; ring
        change _ ≤ sums L b σ N x₀ (Γ h') / N + (f' (W.come h.1 a o) - home c y f') + 3 * T * (β - s n h a + p * (home c y D - β))
        rw [e8, hhome]
        have g4 : f' (W.come h.1 a o) = f (W.come h.1 a o) + D (W.come h.1 a o) := by rw [fD]
        rw [g4]; linarith
      have h6 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * f (W.come h.1 a o) = push Q π f h.1 := by
        simp only [W.moves]; rfl
      set B := Z + n * (R * T / N) - (sums L b σ N x₀ (Γ h) / N + E - home c y f - β + 3 * T * β) with hB
      have h7 : ∑ y, l.p h () y * ((n * K - earn l (fun _ _ => ()) n (l.next h () y)) - toll l (fun _ _ => ()) cost n (l.next h () y)) ≤
          ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((B + (1 + 3 * T) * s n h a) + -1 * f (W.come h.1 a o)) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        rw [mul_sum]
        refine sum_le_sum fun o _ => ?_
        change π h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (hπ.nn _ _)
        rcases (W.nn h.1 a o).eq_or_lt with ho | ho
        · rw [← ho, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ ho.le
          obtain ⟨β', v1, b2⟩ := h5 a o ho
          have b1 := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)) β' v1
          linarith
      have h8 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((B + (1 + 3 * T) * s n h a) + -1 * f (W.come h.1 a o)) = B + (1 + 3 * T) * ∑ a, π h.1 a * s n h a - push Q π f h.1 := by
        rw [← h6]
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, hπ.one, one_mul, mul_left_comm _ (-1 : ℝ), ← mul_sum]
        have : ∑ a, π h.1 a * ((1 + 3 * T) * s n h a) = (1 + 3 * T) * ∑ a, π h.1 a * s n h a := by rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
        rw [this]; ring
      have e1 : earn l (fun _ _ => ()) (n + 1) h = ∑ a, π h.1 a * W.r h.1 a + ∑ y, l.p h () y * earn l (fun _ _ => ()) n (l.next h () y) := by
        simp only [earn, mul_add, sum_add_distrib]; congr 1
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun a _ => ?_
        rw [World.r, mul_sum]; exact sum_congr rfl fun o _ => by change π h.1 a * W.p h.1 a o * W.pay h.1 a o = _; ring
      have e2 : toll l (fun _ _ => ()) cost (n + 1) h = cost n h + ∑ y, l.p h () y * toll l (fun _ _ => ()) cost n (l.next h () y) := rfl
      have e3 : ∑ y, l.p h () y * ((n * K - earn l (fun _ _ => ()) n (l.next h () y)) - toll l (fun _ _ => ()) cost n (l.next h () y)) = n * K - ∑ y, l.p h () y * earn l (fun _ _ => ()) n (l.next h () y) - ∑ y, l.p h () y * toll l (fun _ _ => ()) cost n (l.next h () y) := by
        simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, l.one, one_mul]
      rw [e3, h8] at h7
      have h9 := hex n h hh
      simp only [mul_sub, sum_sub_distrib] at h9
      have h10 := mul_le_mul_of_nonneg_left (hstir n h hh) (by positivity : 0 ≤ 1 + 3 * T)
      have h11 : push P π f h.1 - R * T * ∑ a, π h.1 a * gap h.1 a ≤ push Q π f h.1 := by
        simp only [push]; rw [mul_sum, ← sum_sub_distrib]
        exact sum_le_sum fun a _ => by
          have := mul_le_mul_of_nonneg_left (abs_le.1 (hgap f _ (even hh) h.1 a)).1 (hπ.nn h.1 a)
          linarith
      have h12 : f' h.1 = ∑ a, π h.1 a * u h.1 a + push P π f h.1 := backup_eq h h.1
      have h13 := hβD h.1
      have h14 : D h.1 = f' h.1 + -1 * f h.1 := rfl
      have e4 : cost n h = ex n h + low n h + (1 + 3 * T) * stir n h + R * T * (sums L b σ N x₀ gap / N + ∑ a, π h.1 a * gap h.1 a) := rfl
      have e5 : Ψ h β = sums L b σ N x₀ (Γ h) / N + (f h.1 - home c y f) + 3 * T * β := rfl
      rw [e1, e2, e4, e5]; push_cast
      linarith
  have h0 := key N _ .start lo fun g => by
    rw [backup_eq]
    have e : push P (force η (0 : G → A → ℝ)) (0 : G → ℝ) g = 0 := push_const (Q := P) (force_way η _) 0 g
    change lo ≤ _ + push P (force η (0 : G → A → ℝ)) (0 : G → ℝ) g - 0
    rw [e]; linarith [(mean_mem (force_way η (0 : G → A → ℝ)) (hlo N _ .start) (hhi N _ .start) g).1]
  have e0 : home c y (0 : G → ℝ) = 0 := by simp [home]
  have h1 := avg (fun _ _ => -(Real.log (Fintype.card A) / η) + lo) (Γ (g₀, μ₀, 0, 0)) fun g a => by
    have m := (mean_mem (force_way η (0 : G → A → ℝ)) (hlo N _ .start) (hhi N _ .start) g).1
    have e : push P (force η (0 : G → A → ℝ)) (0 : G → ℝ) g = 0 := push_const (Q := P) (force_way η _) 0 g
    have c0 : crest η ((0 : G → A → ℝ) g) = Real.log (Fintype.card A) / η := crest_zero
    change _ ≤ ((0 : ℝ) + -1 * crest η ((0 : G → A → ℝ) g)) + ((backup P I η (g₀, μ₀, 0, 0) g - home c y (0 : G → ℝ)) + ((0 : ℝ) - home c y (0 : G → ℝ)))
    rw [backup_eq, e0, c0]
    change _ ≤ _ + (_ + push P (force η (0 : G → A → ℝ)) (0 : G → ℝ) g - 0 + _)
    rw [e]; linarith
  rw [cst] at h1
  have e5 : Ψ (g₀, μ₀, 0, 0) lo = sums L b σ N x₀ (Γ (g₀, μ₀, 0, 0)) / N + ((0 : ℝ) - home c y (0 : G → ℝ)) + 3 * T * lo := rfl
  rw [e5, e0] at h0
  have e6 : (N : ℝ) * K = earn L σ N x₀ := by rw [hK]; field_simp
  have e7 : (N : ℝ) * (R * T / N) = R * T := by field_simp
  rw [e6, e7] at h0
  linarith
end Agent

/-! ### The filter's agent, in one life, by a hope that one vector holds -/

section One
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B E s D R η T p : ℝ} {N : ℕ} {g₀ : G}

/-- A record without its lead: what `SlowActs.told` reads. -/
abbrev sight (h : KRec G A (Matrix k k ℝ × (k → ℝ))) : FRec G A k := (h.1, h.2.1, h.2.2.2)

/-- `OneVector.own_life`, word for word, for the agent that keeps its lead. -/
lemma keeps_life [Nonempty k] {hope : Matrix k k ℝ × (k → ℝ) → G → A → ℝ} (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) :
    let l := keeps W Q (written φ v hope) η
    let x₁ : KRec G A (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), 0, 0)
    (∀ n h, Some l N x₁ n h → h.2.1.1.PosDef ∧ ∀ x, x ⬝ᵥ h.2.1.1 *ᵥ x ≤ x ⬝ᵥ x) ∧
    (∃ bad : ℕ → KRec G A (Matrix k k ℝ × (k → ℝ)) → ℝ, (∀ n h, 0 ≤ bad n h) ∧ (∀ n h, Some l N x₁ (n + 1) h → ¬Belief.energy h.2.1.1 h.2.1.2 w ≤ E → 1 ≤ bad n h) ∧ toll l (fun _ _ => ()) bad N x₁ ≤ 1) ∧
    toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) N x₁ ≤ nats k B v N ∧ toll l (fun _ _ => ()) (fun n h => √(told φ v η n (sight h))) N x₁ ≤ √(N * nats k B v N) := by
  intro l x₁
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  set J := nats k B v N with hJd
  set L' := does W Q (written φ v hope) η with hL'
  have toL : ∀ {n h}, Some l N x₁ n h → Some L' N x₁ n h := fun hh => drawn_some hh
  -- the filter's own account, whatever act is taken
  have Mm : Memory L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price L' (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : KRec G A (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : KRec G A (Matrix k k ℝ × (k → ℝ)) → Prop := fun h => Belief.energy h.2.1.1 h.2.1.2 w ≤ E with hF
  set bad : ℕ → KRec G A (Matrix k k ℝ × (k → ℝ)) → ℝ := fun n h => 1 / N * Real.exp (st (n + 1) h) with hbad
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have pos : ∀ {n h}, Some l N x₁ n h → h.2.1.1.PosDef := fun hh => Mm.pos hv (toL hh)
  have bad1 : ∀ n h, Some l N x₁ (n + 1) h → ¬F h → 1 ≤ bad n h := fun n h hh hn => by
    have h1 := not_le.1 hn
    have h2 := Mm.nats_le hv hB0 Rd.key (toL hh)
    have h3 : 4 * Y ^ 2 / v * st (n + 1) h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1 : ℕ)) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * (n + 1 : ℕ) := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * J + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st (n + 1) h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st (n + 1) h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have badsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) bad n h ≤ n * (1 / N * Real.exp (st n h)) := by
    intro n
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) ≤ n * (1 / N * Real.exp (st (n + 1) h)) := by
        calc _ ≤ ∑ a, force η h.2.2.2 h.1 a * ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) := by
              rw [Fintype.sum_prod_type]
              refine sum_le_sum fun a _ => ?_
              rw [mul_sum]
              refine sum_le_sum fun o _ => ?_
              change force η h.2.2.2 h.1 a * W.p h.1 a o * _ ≤ _
              rw [mul_assoc]
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · refine mul_le_mul_of_nonneg_left ?_ e.le
                have := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
                rw [mul_assoc]; exact this
          _ ≤ ∑ a, force η h.2.2.2 h.1 a * (n * (1 / N) * Real.exp (st (n + 1) h)) := sum_le_sum fun a _ => by
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              have h2 := stake_step Mm hv hY hζ Rd (toL hh) a
              have e : ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) = n * (1 / N) * ∑ o, W.p h.1 a o * Real.exp (st n (L'.next h a o)) := by
                rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
              rw [e]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
          _ = _ := by rw [← sum_mul, (force_way η h.2.2.2).one, one_mul]; ring
      have e : toll l (fun _ _ => ()) bad (n + 1) h = bad n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) := rfl
      rw [e]; simp only [hbad] at h1 ⊢; push_cast; linarith
  have badall : toll l (fun _ _ => ()) bad N x₁ ≤ 1 := by
    refine (badsum N _ .start).trans ?_
    rw [← mul_assoc, mul_one_div_cancel hN'.ne', one_mul]
    refine Real.exp_le_one_iff.2 ?_
    simp only [hst, x₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)
  -- the nats
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v (sight h) a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (pos hh) _) hv.le))
  have told0 : ∀ {n h}, Some l N x₁ n h → ∀ m, 0 ≤ told φ v η m (sight h) := fun hh m => sum_nonneg fun a _ => mul_nonneg (soft_pos _ _).le (nat0 hh a)
  have toldsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) n h ≤ Gaussian.room v B n h.2.1.1 := by
    intro n
    induction n with
    | zero => intro h hh; exact Gaussian.room_nonneg hv hB0 (pos hh) 0
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) n (l.next h () z) ≤ ∑ a, force η h.2.2.2 h.1 a * (Gaussian.room v B (n + 1) h.2.1.1 - nat φ v (sight h) a) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        have h2 := Gaussian.room_step hv (hB h.1 a) (pos hh) n
        rw [← one_mul (_ - _), ← W.one h.1 a, sum_mul, mul_sum]
        refine sum_le_sum fun o _ => ?_
        change force η h.2.2.2 h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have h3 : toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) n (l.next h () (a, o)) ≤ Gaussian.room v B n (Belief.stepP v (φ h.1 a) h.2.1.1) := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
          rw [nat]; linarith
      simp only [mul_sub, sum_sub_distrib] at h1
      rw [← sum_mul, (force_way η h.2.2.2).one, one_mul] at h1
      have e : toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) (n + 1) h = told φ v η n (sight h) + ∑ z, l.p h () z * toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) n (l.next h () z) := rfl
      rw [e, told]; linarith
  have toldall : toll l (fun _ _ => ()) (fun n h => told φ v η n (sight h)) N x₁ ≤ J := by
    have h1 := toldsum N _ .start
    have h2 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h2
    exact h1.trans h2
  have rootall := toll_root (L := l) (π := fun _ _ => ()) (N := N) (h₀ := x₁) (g := fun n h => told φ v η n (sight h)) (fun n h hh => told0 (some_way hh) n) toldall hJ
  exact ⟨fun n h hh => ⟨pos hh, fun x => Mm.form_le hv x (toL hh)⟩, ⟨bad, bad0, bad1, badall⟩, toldall, rootall⟩

/-- **One backup of the kept lead an act, and one vector.** `OneVector.squared` with `1 + 3 T` for its `2 T`, any step `η`, and no critic: there is nothing left to be told by one. -/
theorem kept_squared [Nonempty k] (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hs : 0 < s) (hS0 : 0 ≤ S) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hD : D = S + √(E + (Y + ζ) ^ 2 / v)) (hR : R = 2 * D * √B + E / (2 * s) * B)
    {ι : Type*} [Fintype ι] {c : ι → ℝ} {y : ι → G} (hQ : Lands Q c y p) (hTp : T = 1 / p)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (keeps W Q (written φ v (square φ E s D)) η) (fun _ _ => ()) N (g₀, (1, 0), 0, 0) ≤
      (E * (v + B) / s * nats k B v N + N * s + 2 * N * ζ) + (1 + 3 * T) * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + (√E * √B + E * B / (2 * s)) * nats k B v N)
      + Real.log (Fintype.card A) / η + (10 * (R * T) + 4 * R) := by
  have hT : 0 ≤ T := by rw [hTp]; exact (one_div_pos.2 hQ.pos).le
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hD0 : 0 ≤ D := by rw [hD]; positivity
  have c0 : 0 ≤ E / (2 * s) := by positivity
  have hSD : S ≤ D := by rw [hD]; linarith [Real.sqrt_nonneg (E + (Y + ζ) ^ 2 / v)]
  have hSB : S * √B ≤ D * √B := mul_le_mul_of_nonneg_right hSD (Real.sqrt_nonneg _)
  have hR0 : 0 ≤ R := by rw [hR]; positivity
  obtain ⟨pos, ⟨bad, bad0, bad1, badall⟩, toldall, rootall⟩ := keeps_life (Q := Q) (W := W) (g₀ := g₀) (η := η) (hope := square φ E s D) hN hv hY hr' hc hS hB hE
  set I := written φ v (square φ E s D) with hI
  set l := keeps W Q I η with hl
  set x₁ : KRec G A (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), 0, 0) with hx₁
  set J := nats k B v N with hJd
  have wide : ∀ {n h}, Some l N x₁ n h → ∀ g a, 0 ≤ φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ∧ φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ≤ B := fun hh g a => ⟨Gaussian.form_nonneg (pos _ _ hh).1 _, ((pos _ _ hh).2 _).trans (hB g a)⟩
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v (sight h) a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (wide hh _ a).1 hv.le))
  have low : ∀ n h, Some l N x₁ n h → ∀ g a, -(D * √B) ≤ I.hope h.2.1 g a := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).1
    have h2 := mul_nonneg c0 (wide hh g a).1
    change _ ≤ square φ E s D h.2.1 g a; unfold square; linarith
  have high : ∀ n h, Some l N x₁ n h → ∀ g a, I.hope h.2.1 g a ≤ -(D * √B) + R := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).2
    have h2 := mul_le_mul_of_nonneg_left (wide hh g a).2 c0
    change square φ E s D h.2.1 g a ≤ _; unfold square; rw [hR]; linarith
  have true_le : ∀ g a, |W.r g a| ≤ S * √B + ζ := fun g a => by
    have h1 := dot_le (hB g a) hS0 hS
    calc |W.r g a| = |(W.r g a - φ g a ⬝ᵥ w) + φ g a ⬝ᵥ w| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (by linarith [hr' g a])
  have two : ∀ {n h}, Some l N x₁ n h → Belief.energy h.2.1.1 h.2.1.2 w ≤ E → tame D h.2.1.2 = h.2.1.2 ∧ ∀ g a, |φ g a ⬝ᵥ (h.2.1.2 - w)| ≤ E / (2 * s) * (φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a) + s / 2 := fun {n h} hh hF => by
    constructor
    · refine ite_eq_left ((near_true (pos _ _ hh).1 (pos _ _ hh).2 hS0 hS hF).trans ?_)
      rw [hD]
      exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity)))) 2
    · intro g a
      refine ((LifeList.off_le (pos _ _ hh).1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _))).trans ?_
      set q := φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a with hq
      change √E * √q ≤ _
      have q0 : 0 ≤ q := (wide hh g a).1
      have e : (√E * √q) ^ 2 = E * q := by rw [mul_pow, Real.sq_sqrt hE0, Real.sq_sqrt q0]
      have h1 := sq_nonneg (√E * √q - s)
      have h2 : 2 * s * (√E * √q) ≤ E * q + s ^ 2 := by linarith [sub_sq (√E * √q) s]
      rw [show E / (2 * s) * q + s / 2 = (E * q + s ^ 2) / (2 * s) by field_simp, le_div_iff₀ (by positivity)]; linarith
  have hs0 := kept (Q := Q) (P := Q) (W := W) (I := I) (η := η) (T := T) (lo := -(D * √B)) (R := R) (N := N) (g₀ := g₀) (μ₀ := ((1 : Matrix k k ℝ), (0 : k → ℝ))) (gap := fun _ _ => 0)
    (ex := fun n h => (E * (v + B) / s * told φ v η n (sight h) + (s / 2 + ζ)) + R * bad n h) (low := fun n h => (s / 2 + ζ) + R * bad n h)
    (stir := fun n h => √B * (Y + ζ) * √(1 / v) * √(told φ v η n (sight h)) + (√E * √B + E * B / (2 * s)) * told φ v η n (sight h) + R * bad n h)
    (s := fun n h a => √B * (Y + ζ) * √(1 / v) * √(nat φ v (sight h) a) + (√E * √B + E * B / (2 * s)) * nat φ v (sight h) a + R * bad n h)
    hη hN hQ hTp low high (fun _ _ _ _ _ => by simp)
    (fun n h hh g a => by
      by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
      · obtain ⟨t1, t2⟩ := two hh hF
        have h1 := (abs_le.1 (t2 g a)).1
        have h2 := (abs_le.1 (hr' g a)).2
        rw [dotProduct_sub] at h1
        have := mul_nonneg hR0 (bad0 n h)
        change _ ≤ square φ E s D h.2.1 g a + _; unfold square; rw [t1]; linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have : 0 ≤ E / (2 * s) * B := by positivity
        linarith [(abs_le.1 (true_le g a)).2, low _ h hh g a])
    (fun n h hh => by
      have h1 : ∀ a, I.hope h.2.1 h.1 a - W.r h.1 a ≤ (E * (v + B) / s * nat φ v (sight h) a + (s / 2 + ζ)) + R * bad n h := fun a => by
        have n0 := nat0 hh a
        have c1 : 0 ≤ E * (v + B) / s * nat φ v (sight h) a := by positivity
        have c3 := mul_nonneg hR0 (bad0 n h)
        by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
        · obtain ⟨t1, t2⟩ := two hh hF
          have h1 := (abs_le.1 (t2 h.1 a)).2
          have h2 := (abs_le.1 (hr' h.1 a)).1
          rw [dotProduct_sub] at h1
          set q := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hq
          have q0 : 0 ≤ q := (wide hh h.1 a).1
          have h3 : q ≤ (v + B) * nat φ v (sight h) a := by
            have h4 := nat_part hv q0
            rw [div_le_iff₀ (by linarith)] at h4
            have h5 := mul_le_mul_of_nonneg_left (wide hh h.1 a).2 n0
            change q ≤ (v + B) * Real.log (1 + q / v)
            change Real.log (1 + q / v) * q ≤ Real.log (1 + q / v) * B at h5
            linarith
          have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ E / s)
          have e1 : E / (2 * s) * q = E / s * q / 2 := by field_simp
          have e2 : E / s * ((v + B) * nat φ v (sight h) a) = E * (v + B) / s * nat φ v (sight h) a := by ring
          rw [e1] at h1; rw [e2] at h4
          change square φ E s D h.2.1 h.1 a - _ ≤ _; unfold square; rw [t1, ← hq, e1]; linarith
        · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
          have h5 : R = 2 * D * √B + E / (2 * s) * B := hR
          have h6 : 0 ≤ E / (2 * s) * B := by positivity
          linarith [(abs_le.1 (true_le h.1 a)).1, high _ h hh h.1 a]
      have h2 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h1 a) ((force_way η h.2.2.2).nn h.1 a)
      refine h2.trans (le_of_eq ?_)
      generalize E * (v + B) / s = c₁
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2.2).one, one_mul, mul_left_comm _ c₁, ← mul_sum]
      rfl)
    (fun n h hh a o ho g a' => by
      by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
      · have P := (pos _ _ hh).1
        have hy : |W.pay h.1 a o - φ h.1 a ⬝ᵥ w| ≤ Y + ζ := by
          rw [show W.pay h.1 a o - φ h.1 a ⬝ᵥ w = (W.pay h.1 a o - W.r h.1 a) + (W.r h.1 a - φ h.1 a ⬝ᵥ w) by ring]
          exact (abs_add_le _ _).trans (add_le_add (hc _ _ _ ho) (hr' _ _))
        have hh' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have h1 := mean_moves P hv hF hy (wide hh g a').2
        have h2 := mul_le_mul_of_nonneg_left (form_moves P hv (f := φ h.1 a) (wide hh g a').2) c0
        have t' : tame D (h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) = h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a) := by
          have p' := pos _ _ hh'
          refine ite_eq_left ?_
          rw [hD]
          refine near_true (P := Belief.stepP v (φ h.1 a) h.2.1.1) p'.1 p'.2 hS0 hS ?_
          have h3 := OneWorld.energy_step (φ := φ h.1 a) hv P h.2.1.2 w (W.pay h.1 a o) 0
          rw [add_zero] at h3
          rw [h3]
          have h4 : 0 ≤ (Belief.spread v h.2.1.1 (φ h.1 a))⁻¹ * (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) ^ 2 := mul_nonneg (inv_nonneg.2 (add_nonneg hv.le (wide hh _ _).1)) (sq_nonneg _)
          have h5 : v⁻¹ * (W.pay h.1 a o - φ h.1 a ⬝ᵥ w) ^ 2 ≤ (Y + ζ) ^ 2 / v := by
            rw [div_eq_inv_mul]; exact mul_le_mul_of_nonneg_left (sq_le_sq' (abs_le.1 hy).1 (abs_le.1 hy).2) (inv_nonneg.2 hv.le)
          linarith
        have e : √(nat φ v (sight h) a / v) = √(1 / v) * √(nat φ v (sight h) a) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
        have e2 : I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a' = (φ g a' ⬝ᵥ (h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) - φ g a' ⬝ᵥ h.2.1.2) + E / (2 * s) * (φ g a' ⬝ᵥ Belief.stepP v (φ h.1 a) h.2.1.1 *ᵥ φ g a' - φ g a' ⬝ᵥ h.2.1.1 *ᵥ φ g a') := by
          change square φ E s D (Belief.stepP v (φ h.1 a) h.2.1.1, h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) g a' - square φ E s D h.2.1 g a' = _
          unfold square; rw [t', (two hh hF).1]; ring
        rw [← neg_sub, e2]
        refine (neg_le_abs _).trans ((abs_add_le _ _).trans ?_)
        rw [abs_mul (E / (2 * s)), abs_of_nonneg c0]
        change |_| ≤ _ * √(nat φ v (sight h) a / v) + _ * nat φ v (sight h) a at h1
        change _ ≤ E / (2 * s) * (B * nat φ v (sight h) a) at h2
        rw [e] at h1
        have e3 : E / (2 * s) * (B * nat φ v (sight h) a) = E * B / (2 * s) * nat φ v (sight h) a := by ring
        rw [e3] at h2
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have hh' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have n0 := nat0 hh a
        have c1 : 0 ≤ √B * (Y + ζ) * √(1 / v) * √(nat φ v (sight h) a) := by positivity
        have c2 : 0 ≤ (√E * √B + E * B / (2 * s)) * nat φ v (sight h) a := by positivity
        have b1 := low _ h hh g a'; have b2 := high _ h hh g a'
        have b3 := low _ _ hh' g a'; have b4 := high _ _ hh' g a'
        change _ ≤ I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' at b3
        change I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' ≤ _ at b4
        linarith)
    (fun n h hh => by
      have h3 := root_mean ((force_way η h.2.2.2).nn h.1) ((force_way η h.2.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ √B * (Y + ζ) * √(1 / v))
      generalize √B * (Y + ζ) * √(1 / v) = c₁ at h4 ⊢
      generalize (√E * √B + E * B / (2 * s)) = c₂
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2.2).one, one_mul, mul_left_comm _ c₁, mul_left_comm _ c₂, ← mul_sum]
      simp only [told]; linarith) C σ (x₀ := x₀)
  refine hs0.trans ?_
  have e0 : sums L b σ N x₀ (fun _ _ => (0 : ℝ)) = 0 := by rw [sums_const, mul_zero]
  have e : (fun (n : ℕ) (h : KRec G A (Matrix k k ℝ × (k → ℝ))) => (E * (v + B) / s * told φ v η n (sight h) + (s / 2 + ζ)) + R * bad n h + ((s / 2 + ζ) + R * bad n h) + (1 + 3 * T) * (√B * (Y + ζ) * √(1 / v) * √(told φ v η n (sight h)) + (√E * √B + E * B / (2 * s)) * told φ v η n (sight h) + R * bad n h) + R * T * (sums L b σ N x₀ (fun _ _ => (0 : ℝ)) / N + ∑ a, force η h.2.2.2 h.1 a * 0)) =
      fun n h => ((E * (v + B) / s + (1 + 3 * T) * (√E * √B + E * B / (2 * s))) * told φ v η n (sight h) + ((1 + 3 * T) * (√B * (Y + ζ) * √(1 / v))) * √(told φ v η n (sight h))) + ((3 * R + 3 * T * R) * bad n h + (s + 2 * ζ)) := by
    funext n h; simp only [e0, mul_zero, sum_const_zero, zero_div]; ring
  rw [e, toll_add, toll_add, toll_add, toll_mul (E * (v + B) / s + _), toll_mul ((1 + 3 * T) * _), toll_mul (3 * R + _), toll_const]
  have a1 := mul_le_mul_of_nonneg_left toldall (by positivity : 0 ≤ E * (v + B) / s + (1 + 3 * T) * (√E * √B + E * B / (2 * s)))
  have a2 := mul_le_mul_of_nonneg_left rootall (by positivity : 0 ≤ (1 + 3 * T) * (√B * (Y + ζ) * √(1 / v)))
  have a3 := mul_le_mul_of_nonneg_left badall (by positivity : 0 ≤ 3 * R + 3 * T * R)
  have e2 : √(1 / v) * √(N * J) = √(N * (J / v)) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  rw [← e2]
  linarith
end One

/-! ### What is kept, and where it is read -/

section Store
variable {k ι : Type*} [Fintype k] [DecidableEq k] [Fintype ι] {W : World Q O} {φ : G → A → k → ℝ} {v E s D η : ℝ} {N : ℕ} {g₀ : G}

/-- **All that was told of acts is one vector**, if what an act changes of where the body goes is at which of the stops `y` it is, by the law `χ`: a sum of means, a sum of the doubt's matrices, a sum of leads at the stops. `b` is a number at each place, the same for all acts, so no way reads it and it needn't be kept. -/
theorem one_store {χ : G → A → ι → ℝ} {y : ι → G} (hQ : ∀ f g, ∃ b, ∀ a, ahead Q f g a = ∑ i, χ g a i * f (y i) + b) {n h} (hh : Some (keeps W Q (written φ v (square φ E s D)) η) N (g₀, (1, 0), 0, 0) n h) :
    ∃ (m : k → ℝ) (P : Matrix k k ℝ) (Λ : ι → ℝ) (b : G → ℝ), ∀ g a, h.2.2.2 g a = φ g a ⬝ᵥ m + E / (2 * s) * (φ g a ⬝ᵥ P *ᵥ φ g a) + ∑ i, χ g a i * Λ i + b g := by
  induction hh with
  | start => exact ⟨0, 0, 0, 0, fun g a => by simp⟩
  | @next n h _ z _ _ _ ih =>
    obtain ⟨m, P, Λ, b, e⟩ := ih
    choose b' hb using hQ h.2.2.1
    refine ⟨m + tame D h.2.1.2, P + h.2.1.1, fun i => Λ i + h.2.2.1 (y i), fun g => b g + b' g, fun g a => ?_⟩
    change h.2.2.2 g a + (square φ E s D h.2.1 g a + ahead Q h.2.2.1 g a) = _
    rw [e, hb, square]
    simp only [dotProduct_add, add_mulVec, mul_add, sum_add_distrib]; ring
end Store

/-! ### Where it fails -/

namespace Fails
open Episodes hiding life act kept

/-- Two places, each left for the other at every act. -/
def swap : Map Bool Unit Unit where
  c _ _ _ := 1
  go g _ _ := !g
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- **A common home in `T` acts isn't enough for a backup, less its value at home, to forget**: home is met every second act, all pay is 0, so the true lead is 0, and an error of `c` stays `c` for ever. -/
theorem round (c : ℝ) (n : ℕ) : (fun (f : Bool → ℝ) g => ahead swap f g () - ahead swap f false ())^[n] (fun g => if g then c else 0) = fun g => (-1) ^ n * if g then c else 0 := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', ih]; funext g; cases g <;> simp [ahead, swap, pow_succ]

/-- Three places: at the start `true` leads to `rich` and pays nothing, `false` to `poor` and pays a half. `rich` pays 1. -/
inductive Spot | start | poor | rich
deriving DecidableEq

def fork : Map Spot Bool Unit where
  c _ _ _ := 1
  go g a _ := match g with | .start => if a then .rich else .poor | _ => .start
  nn _ _ _ := zero_le_one
  one _ _ := by simp
def Spot.left : Spot → ℕ | .start => 1 | _ => 0

/-- Episodes of two acts. -/
lemma fork_clock : Clock fork 2 Spot.left where
  lt g := by cases g <;> simp [Spot.left]
  tick g a x _ hg := by cases g <;> cases a <;> simp_all [Spot.left, fork]
  fresh g a x _ hg := by cases g <;> simp_all [Spot.left, fork]
  law g g' a a' hg hg' f := by cases g <;> cases g' <;> simp_all [Spot.left, fork]

noncomputable def purse : World fork Unit where
  p := fork.c
  pay g a _ := match g with | .start => if a then 0 else 1 / 2 | .poor => 0 | .rich => 1
  come := fork.go
  nn := fork.nn
  one := fork.one
  moves _ _ _ := rfl

/-- The pay is known: nothing is left to learn. -/
noncomputable def sure : Mind Spot Bool Unit := ⟨fun _ _ _ _ => (), fun _ => purse.r, fun _ _ => False⟩

/-- The same agent, but that its lead is set to the backup at the own place, up or down. -/
noncomputable def sets : Life (ERec Spot Unit) Bool Unit where
  p h := purse.p h.1
  pay h := purse.pay h.1
  next h a o := (purse.come h.1 a o, (), Function.update h.2.2 h.1 (top (spoken fork Spot.left sure h) h.1))
  nn _ _ _ := purse.nn _ _ _
  one _ _ := purse.one _ _

/-- **A lead that begins at 0 isn't mended at own places**: the better place is never come to, so what it is worth is never written. Pay and moves known, no chance anywhere; half of all is lost for ever. -/
theorem from_naught (n : ℕ) : earn sets (fun _ _ => true) (2 * n) (.start, (), 0) = n ∧ earn sets (does' fork Spot.left sure) (2 * n) (.start, (), 0) = n / 2 := by
  have r0 : ∀ g a, purse.r g a = match g with | .start => if a then 0 else 1 / 2 | .poor => 0 | .rich => 1 := fun g a => by simp [World.r, purse, fork]
  constructor
  · suffices H : ∀ n F, earn sets (fun _ _ => true) (2 * n) (.start, (), F) = n from H n 0
    intro n
    induction n with
    | zero => intro F; simp [earn]
    | succ n ih =>
      intro F
      rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
      simp only [univ_unique, sum_singleton]
      rw [show sets.next (.start, (), F) true default = (.rich, (), Function.update F .start (top (spoken fork Spot.left sure (.start, (), F)) .start)) from rfl, earn]
      simp only [univ_unique, sum_singleton]
      rw [show ∀ F', (sets.next (.rich, (), F') true default) = (.start, (), Function.update F' .rich (top (spoken fork Spot.left sure (.rich, (), F')) .rich)) from fun _ => rfl, ih]
      simp [sets, purse, fork]; ring
  · suffices H : ∀ n F, F .poor = 0 → F .rich = 0 → earn sets (does' fork Spot.left sure) (2 * n) (.start, (), F) = n / 2 from H n 0 rfl rfl
    intro n
    induction n with
    | zero => intro F _ _; simp [earn]
    | succ n ih =>
      intro F h1 h2
      have pick : ∀ m, does' fork Spot.left sure m (.start, (), F) = false := fun m => by
        by_contra e
        have e := Bool.eq_true_of_not_eq_false e
        have h3 := le_top (spoken fork Spot.left sure (.start, (), F)) .start false
        rw [← Episodes.best_top, show best (spoken fork Spot.left sure (.start, (), F)) .start = true from e] at h3
        simp only [spoken, sure, r0] at h3
        simp [Spot.left, ahead, fork, h1, h2] at h3
        norm_num at h3
      rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
      simp only [pick, univ_unique, sum_singleton]
      set F' := Function.update F .start (top (spoken fork Spot.left sure (.start, (), F)) .start) with hF'
      have e1 : sets.next (.start, (), F) false default = (.poor, (), F') := rfl
      rw [e1, earn]
      simp only [univ_unique, sum_singleton]
      set b := does' fork Spot.left sure (2 * n) (.poor, (), F')
      have e2 : sets.next (.poor, (), F') b default = (.start, (), Function.update F' .poor (top (spoken fork Spot.left sure (.poor, (), F')) .poor)) := rfl
      have t0 : top (spoken fork Spot.left sure (.poor, (), F')) .poor = 0 := by
        rw [← Episodes.best_top]; simp [spoken, sure, r0, Spot.left]
      rw [e2, ih _ (by simp [t0]) (by simp [hF', h2])]
      simp [sets, purse, fork]; ring

/-- **Keeping what an act changes, less the mean over acts, takes nothing away.** Two acts that lead alike; one pays `c` more. A critic of the TRUE lead less its mean, off by `δ`, has the worse act told most at every place, for any `c < 2 δ`: `c` an act, `H c` an episode. -/
theorem less_mean {G X O : Type*} [Fintype X] [Fintype O] {Q : Map G Bool X} (W : World Q O) (left : G → ℕ) {c δ : ℝ} (hδ : 0 ≤ δ) (hc : c < 2 * δ) (alike : ∀ f g, ahead Q f g true = ahead Q f g false) (hr : ∀ g, W.r g true = W.r g false + c) :
    let lead := fun g a => exact Q left W.r g a - (exact Q left W.r g true + exact Q left W.r g false) / 2
    let told := fun g a => lead g a + if a then -δ else δ
    ∀ g, (∀ a, |told g a - lead g a| ≤ δ) ∧ best told g = false ∧ exact Q left W.r g true - exact Q left W.r g false = c := by
  intro lead told g
  have e : exact Q left W.r g true - exact Q left W.r g false = c := by
    have := alike (plan Q W.r (left g)) g
    simp only [ahead] at this
    simp only [exact, this, hr]; ring
  refine ⟨fun a => ?_, ?_, e⟩
  · cases a <;> simp [told, abs_of_nonneg hδ]
  · by_contra h
    have h := Bool.eq_true_of_not_eq_false h
    have h1 := le_top told g false
    rw [← Episodes.best_top, h] at h1
    simp only [told, lead] at h1; norm_num at h1; linarith
end Fails
end KeptLead
end Bamdp

#print axioms Bamdp.KeptLead.owes
#print axioms Bamdp.KeptLead.own_place
#print axioms Bamdp.KeptLead.every_place
#print axioms Bamdp.KeptLead.filter_hopes
#print axioms Bamdp.KeptLead.one_backup
#print axioms Bamdp.KeptLead.all_backups
#print axioms Bamdp.KeptLead.kept
#print axioms Bamdp.KeptLead.kept_squared
#print axioms Bamdp.KeptLead.one_store
#print axioms Bamdp.KeptLead.Fails.round
#print axioms Bamdp.KeptLead.Fails.from_naught
#print axioms Bamdp.KeptLead.Fails.less_mean
