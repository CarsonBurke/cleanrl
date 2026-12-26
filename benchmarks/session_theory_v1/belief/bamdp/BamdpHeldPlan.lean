import BamdpAccount

/-!
# A plan made with the memory held still

`Account.Raised` is told `w`: its `D` looks ahead over the true next record, and that record holds what the world will have paid (`review/untilwrong/UntilWrongAccount.Trap`). Here is an agent on the record. It is made of the moves, which are known, and a `Mind`: how the memory is written from place, act and pay, what it hopes an act will pay, and when a plan is too old. `agent Q I` has no world in its type, so it is one agent for all of them. It plans over the moves by what the held memory hopes for, and keeps that memory until the one it writes has changed enough.

* `Over.top`: no agent, on any record, told the world or not, earns more than the plan made with the true pay. All losses below are against that.
* `held`: for any mind whose hope is never too low: behind by what the plan hoped for too much at the OWN acts, and `2 D` for each plan. `D` is the spread: by how much a plan's values differ between places that may be come to with as many acts left. Where hope may fail, a stake pays for it.
* `sure`: no chance, pay read by `d` keys, `|w| ≤ S`: `2 d S √B + 2 D (d + 1)`. The memory is the set of weights that still fit, a plan is held until one is ruled out, which is `d` times at most.
* `chancy`: the filter, a new plan when the determinant of its coverage has halved: `J / log 2` changes at most, `J = d log (1 + N B / (d v))`. `2 √(2E) (√B J₂ + √(N v J₂)) + 2 N ζ + 2 D (J₂ + 1) + R`, `J₂ = J / log 2`, `E = reach`. Holding the plan costs a factor `√2` on the doubt.
* `by_clock`: the plain write without chance, plan held for `l` acts by a count: `2 S (√(N (d + 1) / β) + l √(B N (d + 1))) + 2 D (N / l + 1)`. So **no matrix is needed to know when to change a plan**; but at best `l`, about `√(D √N / (S √d))`, that is `N^(3/4)` and not `√N`. The doubt it hopes by is still `|T φ|`, `T` a matrix. `by_rows`: the same for a doubt read off any rows told nought that never read too little. **That is no cheaper doubt**: the rows are the same for all worlds, and then their squares come to `d` at least (`review/untilwrong/UntilWrongHeld.rows_all`).
* `Near.wide`: the spread is a thing of the body. If any place can be come to from any other in `τ` acts in the mean, `D ≤ τ R`, `R` the range of what an act can pay, for ANY hope within that range. This is for bodies whose places come back exactly. `sure_near`, `chancy_near` are the two theorems with nothing asked of plans.
* `trap`: two doors for good. The spread is at least the acts left, so `sure` is empty there, as it must be.

What it does not say.
* Moves are known, and the plan is given, not found: `plan` asks for all places. Only pay is unknown.
* `S`, `B`, `ζ`, `Y`, `N` and the range of pay are told to the filter, `S` and `β` to the plain write.
* `Near` asks for all places, `Wide` only for those that may be come to. A body that can fall for good has neither. **`Near` can't hold where a place holds the past or a clock** (`UntilWrongHeld.no_past`): nothing is come to twice. There only `Wide` is left, and it is assumed.
* `by_clock` has no chance. That its `l √(B N d)` is met by keys that turn by `1 / √N` an act is by hand; that every plan costs `2 D` there I don't know.
* **Sizes** (`S = B = Y = 1`, `R = 2`, `τ = 10`, `ζ = 0`, best `v`): `chancy_near` over `R N` is for `d = 10`: more than 1 at `N = 10⁴`, 0.49 at `10⁵`, 0.20 at `10⁶`, 0.03 at `10⁸`; with `Y = 0.1`: 0.42, 0.11, 0.03. The plans are the small part of it from `10⁵` on, the doubt the large one. `sure_near`: 0.02 at `10⁴`. `by_clock`: 0.9 at `10⁵`, 0.5 at `10⁶`.

Beside the older files. `NoChance.one_life` has `(d + 2) D + d M + N ε`: `sure` is that, with doubt in place of claims, and a factor 2 on the spread since plans here count the acts left and not a rate. There the claims may differ in their moves too, and that there is a rate, a value and a way to pick is assumed; here it is proved, for known moves. Nothing else is new in `sure`. `InNats`, `LittleChance` have `chancy`'s form, for a list of claims with priors; here is no list, `J` is nats of the filter and needs no prior on claims, but the moves are given.
Not new in kind: a plan held until the determinant doubles (Abbasi-Yadkori, Pal, Szepesvari 2011), episodes and a diameter (Jaksch, Ortner, Auer 2010), spread in place of it (Bartlett, Tewari 2009).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace HeldPlan
open Ladder LossyMemory Account

/-! ### What the agent is told, and the agent -/

/-- The moves, which are known: `X` is what chance picks, `go` the place come to. -/
structure Map (G A X : Type*) [Fintype X] where
  c : G → A → X → ℝ
  go : G → A → X → G
  nn : ∀ g a x, 0 ≤ c g a x
  one : ∀ g a, ∑ x, c g a x = 1

variable {G A X O M : Type*} [Fintype X] [Fintype O]

section Agent
variable [Fintype A] [Nonempty A] (Q : Map G A X)

/-- The most `n` acts can earn if an act pays `u`. -/
noncomputable def plan (u : G → A → ℝ) : ℕ → G → ℝ
  | 0, _ => 0
  | n + 1, g => univ.sup' univ_nonempty fun a => u g a + ∑ x, Q.c g a x * plan u n (Q.go g a x)

lemma pick_ex (u : G → A → ℝ) (n : ℕ) (g : G) : ∃ a, plan Q u (n + 1) g = u g a + ∑ x, Q.c g a x * plan Q u n (Q.go g a x) := by
  obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => u g a + ∑ x, Q.c g a x * plan Q u n (Q.go g a x)
  exact ⟨a, ha⟩

/-- An act that earns it, with `n` left after it. -/
noncomputable def pick (u : G → A → ℝ) (n : ℕ) (g : G) : A := (pick_ex Q u n g).choose

/-- **A mind**: how the memory is written, from the place, the act and what it paid; what it hopes an act will pay; and when a plan made from an old memory is too old. Nothing here knows a world. -/
structure Mind (G A M : Type*) where
  write : M → G → A → ℝ → M
  hope : M → G → A → ℝ
  old : M → M → Prop

/-- **The agent.** A record is a place, the memory, and the memory as it was when the plan was made. It acts by the plan of the held memory: a function of the moves and the mind. -/
noncomputable def agent (I : Mind G A M) : ℕ → G × M × M → A := fun n h => pick Q (I.hope h.2.2) n h.1
end Agent

/-- A world on that map: chances of what an act shows, what it pays, and the place. -/
structure World (Q : Map G A X) (O : Type*) [Fintype O] where
  p : G → A → O → ℝ
  pay : G → A → O → ℝ
  come : G → A → O → G
  nn : ∀ g a o, 0 ≤ p g a o
  one : ∀ g a, ∑ o, p g a o = 1
  moves : ∀ g a (f : G → ℝ), ∑ o, p g a o * f (come g a o) = ∑ x, Q.c g a x * f (Q.go g a x)

variable {Q : Map G A X}

/-- Mean pay. -/
noncomputable def World.r (W : World Q O) (g : G) (a : A) : ℝ := ∑ o, W.p g a o * W.pay g a o

open Classical in
/-- The life a mind has in a world. The memory is written at each act, the held one only when it is too old. -/
noncomputable def World.life (W : World Q O) (I : Mind G A M) : Life (G × M × M) A O where
  p h := W.p h.1
  pay h := W.pay h.1
  next h a o := (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), if I.old h.2.2 (I.write h.2.1 h.1 a (W.pay h.1 a o)) then I.write h.2.1 h.1 a (W.pay h.1 a o) else h.2.2)
  nn _ _ _ := W.nn _ _ _
  one _ _ := W.one _ _

/-- Places that may be come to with `n` acts left, by any acts. -/
inductive Can (Q : Map G A X) (N : ℕ) (g₀ : G) : ℕ → G → Prop
  | start : Can Q N g₀ N g₀
  | next {n g} (a x) : Can Q N g₀ (n + 1) g → 0 < Q.c g a x → Can Q N g₀ n (Q.go g a x)

section Loss
variable [Fintype A] [Nonempty A] {W : World Q O} {I : Mind G A M} {u r : G → A → ℝ} {N : ℕ} {g₀ : G} {D : ℝ}

lemma plan_ge (u : G → A → ℝ) (n g a) : u g a + ∑ x, Q.c g a x * plan Q u n (Q.go g a x) ≤ plan Q u (n + 1) g :=
  le_sup' (fun a => u g a + ∑ x, Q.c g a x * plan Q u n (Q.go g a x)) (mem_univ a)

lemma plan_pick (u : G → A → ℝ) (n g) : plan Q u (n + 1) g = u g (pick Q u n g) + ∑ x, Q.c g (pick Q u n g) x * plan Q u n (Q.go g (pick Q u n g) x) := (pick_ex Q u n g).choose_spec

/-- Any life at all in the world, whatever its record holds. -/
structure Over {H : Type*} (W : World Q O) (L : Life H A O) (b : H → G) : Prop where
  p : ∀ h a o, L.p h a o = W.p (b h) a o
  pay : ∀ h a o, L.pay h a o = W.pay (b h) a o
  come : ∀ h a o, b (L.next h a o) = W.come (b h) a o

/-- **No agent, on any record and told the world or not, earns more than the plan made with the true pay.** -/
theorem Over.top {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) : ∀ n h, earn L σ n h ≤ plan Q W.r n (b h)
  | 0, _ => le_rfl
  | n + 1, h => by
    refine le_trans ?_ (plan_ge W.r n (b h) (σ n h))
    rw [← W.moves, World.r, ← sum_add_distrib, earn]
    refine sum_le_sum fun o _ => ?_
    rw [C.p, C.pay, ← mul_add]
    exact mul_le_mul_of_nonneg_left (by have := C.top σ n (L.next h (σ n h) o); rw [C.come] at this; linarith) (W.nn _ _ _)

lemma over_life (W : World Q O) (I : Mind G A M) : Over W (W.life I) Prod.fst := ⟨fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl⟩

lemma Can.come {n g} (hg : Can Q N g₀ (n + 1) g) (W : World Q O) {a o} (hp : 0 < W.p g a o) : Can Q N g₀ n (W.come g a o) := by
  classical
  by_contra hc
  have h1 := W.moves g a fun g => if Can Q N g₀ n g then 0 else 1
  have h2 : ∑ x, Q.c g a x * (if Can Q N g₀ n (Q.go g a x) then (0 : ℝ) else 1) = 0 := sum_eq_zero fun x _ => by
    rcases (Q.nn g a x).eq_or_lt with e | e
    · rw [← e, zero_mul]
    · rw [ite_eq_left (hg.next a x e), mul_zero]
  have h3 := single_le_sum (f := fun o => W.p g a o * (if Can Q N g₀ n (W.come g a o) then (0 : ℝ) else 1)) (fun o _ => mul_nonneg (W.nn _ _ _) (by split_ifs <;> norm_num)) (mem_univ o)
  rw [h1, h2, ite_eq_right hc, mul_one] at h3
  linarith

lemma some_can {n h} {μ₀ : M} (hh : Some (W.life I) N (g₀, μ₀, μ₀) n h) : Can Q N g₀ n h.1 := by
  induction hh with
  | start => exact .start
  | next _ _ hp ih => exact ih.come W hp

/-- **The spread of a plan**: by how much its values differ, at most, between places that may be come to with the same number of acts left. -/
def Wide (Q : Map G A X) (N : ℕ) (g₀ : G) (u : G → A → ℝ) (D : ℝ) : Prop := ∀ n g g', Can Q N g₀ n g → Can Q N g₀ n g' → plan Q u n g ≤ plan Q u n g' + D

/-- What a plan hopes for too much never grows while there is less to come, but for the spreads. -/
lemma too_much (hu : ∀ g a, r g a ≤ u g a) (h1 : Wide Q N g₀ u D) (h2 : Wide Q N g₀ r D) {n g'} (hg' : Can Q N g₀ n g') : ∀ j g, Can Q N g₀ (n + j) g → plan Q u n g' - plan Q r n g' ≤ plan Q u (n + j) g - plan Q r (n + j) g + 2 * D
  | 0, g, hg => by have := h1 n g' g hg' hg; have := h2 n g g' hg hg'; rw [add_zero]; linarith
  | j + 1, g, hg => by
    set a := pick Q r (n + j) g
    have e1 := plan_ge (Q := Q) u (n + j) g a
    have e2 := plan_pick (Q := Q) r (n + j) g
    have e3 : ∑ x, Q.c g a x * (plan Q u n g' - plan Q r n g' - 2 * D) ≤ ∑ x, Q.c g a x * (plan Q u (n + j) (Q.go g a x) - plan Q r (n + j) (Q.go g a x)) := sum_le_sum fun x _ => by
      rcases (Q.nn g a x).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · exact mul_le_mul_of_nonneg_left (by have := too_much hu h1 h2 hg' j _ (hg.next a x e); linarith) e.le
    rw [← sum_mul, Q.one, one_mul] at e3
    simp only [mul_sub, sum_sub_distrib] at e3
    rw [← add_assoc]; linarith [hu g a]

/-- `f g' g`: acts it takes in the mean, at most, to come from `g` to `g'` if one goes there. A thing of the moves alone. -/
structure Near (Q : Map G A X) (τ : ℝ) (f : G → G → ℝ) : Prop where
  pos : ∀ g' g, 0 ≤ f g' g
  most : ∀ g' g, f g' g ≤ τ
  step : ∀ g' g, g ≠ g' → ∃ a, 1 + ∑ x, Q.c g a x * f g' (Q.go g a x) ≤ f g' g

/-- **The spread is a thing of the body.** Where any place can be come to from any other in `τ` acts, no plan is wider than `τ` acts' pay, whatever it hopes for. -/
lemma Near.wide {τ lo R : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) : Wide Q N g₀ u (τ * R) := by
  classical
  have less : ∀ n g, plan Q u (n + 1) g ≤ plan Q u n g + (lo + R) := fun n => by
    induction n with
    | zero => intro g; rw [plan_pick]; simp only [plan, mul_zero, sum_const_zero]; linarith [h2 g (pick Q u 0 g)]
    | succ n ih =>
      intro g
      set a := pick Q u (n + 1) g
      have e1 := plan_ge (Q := Q) u n g a
      have e2 : ∑ x, Q.c g a x * plan Q u (n + 1) (Q.go g a x) ≤ ∑ x, Q.c g a x * (plan Q u n (Q.go g a x) + (lo + R)) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _) (Q.nn _ _ _)
      simp only [mul_add (Q.c g a _), sum_add_distrib, ← sum_mul, Q.one, one_mul] at e2
      rw [plan_pick]; linarith
  have hR0 : ∀ _ : G, 0 ≤ R := fun g => by have := h1 g (Classical.arbitrary A); have := h2 g (Classical.arbitrary A); linarith
  have main : ∀ g' n g, plan Q u n g' ≤ plan Q u n g + f g' g * R := fun g' n => by
    induction n with
    | zero => intro g; simpa [plan] using mul_nonneg (K.pos g' g) (hR0 g)
    | succ n ih =>
      intro g
      by_cases hg : g = g'
      · subst hg; linarith [mul_nonneg (K.pos g g) (hR0 g)]
      obtain ⟨a, ha⟩ := K.step g' g hg
      have e1 := plan_ge (Q := Q) u n g a
      have e2 : ∑ x, Q.c g a x * plan Q u n g' ≤ ∑ x, Q.c g a x * (plan Q u n (Q.go g a x) + f g' (Q.go g a x) * R) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _) (Q.nn _ _ _)
      simp only [mul_add (Q.c g a _), sum_add_distrib, ← sum_mul, Q.one, one_mul, ← mul_assoc] at e2
      have e3 := mul_le_mul_of_nonneg_right ha (hR0 g)
      linarith [less n g', h1 g a]
  exact fun n g g' _ _ => (main g n g').trans (by linarith [mul_le_mul_of_nonneg_right (K.most g g') (hR0 g)])

/-- What an agent is told beside its keys: an act pays from `lo` to `lo + R` in the mean. -/
noncomputable def cut (lo R x : ℝ) : ℝ := max lo (min (lo + R) x)

lemma cut_low (lo R x : ℝ) : lo ≤ cut lo R x := le_max_left _ _
lemma cut_top {lo R : ℝ} (hR : 0 ≤ R) (x : ℝ) : cut lo R x ≤ lo + R := max_le (by linarith) (min_le_left _ _)
lemma le_cut {lo R x y : ℝ} (h1 : y ≤ lo + R) (h2 : y ≤ x) : y ≤ cut lo R x := (le_min h1 h2).trans (le_max_right _ _)
lemma cut_sub {lo R x y b : ℝ} (h1 : lo ≤ y) (h2 : x - y ≤ b) (hb : 0 ≤ b) : cut lo R x - y ≤ b := sub_le_iff_le_add.2 (max_le (by linarith) ((min_le_right _ _).trans (by linarith)))

/-- The chance that the next act brings a new plan. -/
noncomputable def renew (W : World Q O) (I : Mind G A M) (n : ℕ) (h : G × M × M) : ℝ := by
  classical exact ∑ o, W.p h.1 (agent Q I n h) o * if I.old h.2.2 (I.write h.2.1 h.1 (agent Q I n h) (W.pay h.1 (agent Q I n h) o)) then 1 else 0

lemma renew_nonneg (n h) : 0 ≤ renew W I n h := by
  classical exact sum_nonneg fun o _ => mul_nonneg (W.nn _ _ _) (by split_ifs <;> norm_num)

lemma toll_nonneg {H : Type*} {L : Life H A O} {π : ℕ → H → A} {e : ℕ → H → ℝ} {h₀ : H} (he : ∀ n h, Some L N h₀ (n + 1) h → 0 ≤ e n h) : ∀ n h, Some L N h₀ n h → 0 ≤ toll L π e n h
  | 0, _, _ => le_rfl
  | n + 1, h, hh => add_nonneg (he n h hh) (sum_nonneg fun o _ => by
    rcases (L.nn h (π n h) o).eq_or_lt with e' | e'
    · rw [← e', zero_mul]
    · exact mul_nonneg e'.le (toll_nonneg he n _ (hh.next trivial e')))

variable {μ₀ : M} {own bad : ℕ → G × M × M → ℝ} {R : ℝ} {F : M → Prop}

/-- At worst. -/
lemma apart (hR : ∀ g a g' a', W.r g a ≤ W.r g' a' + R) (I : Mind G A M) (g₀ : G) (n : ℕ) (g : G) (h : G × M × M) : plan Q W.r n g - earn (W.life I) (agent Q I) n h ≤ n * R := by
  classical
  have hR0 : 0 ≤ R := by have := hR g₀ (Classical.arbitrary A) g₀ (Classical.arbitrary A); linarith
  have most : ∀ n g, ∀ s, (∀ g a, W.r g a ≤ s) → plan Q W.r n g ≤ n * s := fun n => by
    induction n with
    | zero => simp [plan]
    | succ n ih =>
      intro g s hs
      rw [plan_pick]
      have h1 : ∑ x, Q.c g (pick Q W.r n g) x * plan Q W.r n (Q.go g (pick Q W.r n g) x) ≤ ∑ x, Q.c g (pick Q W.r n g) x * (n * s) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _ s hs) (Q.nn _ _ _)
      rw [← sum_mul, Q.one, one_mul] at h1
      push_cast; linarith [hs g (pick Q W.r n g)]
  have succ : ∀ n h, earn (W.life I) (agent Q I) (n + 1) h = W.r h.1 (agent Q I n h) + ∑ o, W.p h.1 (agent Q I n h) o * earn (W.life I) (agent Q I) n ((W.life I).next h (agent Q I n h) o) := fun n h => by
    rw [earn, World.r, ← sum_add_distrib]; exact sum_congr rfl fun o _ => mul_add _ _ _
  have least : ∀ n h, ∀ s, (∀ g a, s ≤ W.r g a) → n * s ≤ earn (W.life I) (agent Q I) n h := fun n => by
    induction n with
    | zero => simp [earn]
    | succ n ih =>
      intro h s hs
      rw [succ]
      have h1 : ∑ o, W.p h.1 (agent Q I n h) o * (n * s) ≤ ∑ o, W.p h.1 (agent Q I n h) o * earn (W.life I) (agent Q I) n ((W.life I).next h (agent Q I n h) o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ s hs) (W.nn _ _ _)
      rw [← sum_mul, W.one, one_mul] at h1
      push_cast; linarith [hs h.1 (agent Q I n h)]
  obtain ⟨g₁, h₁⟩ : ∃ s, s = W.r g₀ (Classical.arbitrary A) := ⟨_, rfl⟩
  have e1 := most n g
  have hbd : BddBelow (Set.range fun z : G × A => W.r z.1 z.2) := ⟨W.r g₀ (Classical.arbitrary A) - R, by rintro _ ⟨z, rfl⟩; have := hR g₀ (Classical.arbitrary A) z.1 z.2; simp only; linarith⟩
  have : Nonempty (G × A) := ⟨(g₀, Classical.arbitrary A)⟩
  set s := ⨅ z : G × A, W.r z.1 z.2
  have e2 := least n h s fun g a => ciInf_le hbd (g, a)
  have e3 := e1 (s + R) fun g a => by
    have : W.r g a - R ≤ s := le_ciInf fun z => by linarith [hR g a z.1 z.2]
    linarith
  linarith

/-- **An agent on the record, against any agent at all.** What its plan hoped for too much at its OWN acts; twice the spread for each plan; and what is lost where the memory came to hope too little: `F` says it doesn't, `bad` is a stake that no act of the agent raises in the mean, and is 1 where that happens. -/
theorem held (hD : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → Wide Q N g₀ (I.hope h.2.2) D) (hr : Wide Q N g₀ W.r D) (hR : ∀ g a g' a', W.r g a ≤ W.r g' a' + R) (hF : ∀ μ, F μ → ∀ g a, W.r g a ≤ I.hope μ g a) (h0 : F μ₀)
    (hown : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ own n h ∧ (F h.2.2 → I.hope h.2.2 h.1 (agent Q I n h) - W.r h.1 (agent Q I n h) ≤ own n h))
    (b0 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ bad n h) (b1 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → ¬ F h.2.1 → 1 ≤ bad n h)
    (b2 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (agent Q I n h) o * bad n ((W.life I).next h (agent Q I n h) o) ≤ bad (n + 1) h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life I) (agent Q I) N (g₀, μ₀, μ₀) ≤ toll (W.life I) (agent Q I) own N (g₀, μ₀, μ₀) + 2 * D * (toll (W.life I) (agent Q I) (renew W I) N (g₀, μ₀, μ₀) + 1) + N * R * bad N (g₀, μ₀, μ₀) := by
  classical
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  have hR0 : 0 ≤ R := by have := hR g₀ (Classical.arbitrary A) g₀ (Classical.arbitrary A); linarith
  have apart := apart hR I g₀
  have succ : ∀ n h, earn (W.life I) (agent Q I) (n + 1) h = W.r h.1 (agent Q I n h) + ∑ o, W.p h.1 (agent Q I n h) o * earn (W.life I) (agent Q I) n ((W.life I).next h (agent Q I n h) o) := fun n h => by
    rw [earn, World.r, ← sum_add_distrib]; exact sum_congr rfl fun o _ => mul_add _ _ _
  have t0 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ toll (W.life I) (agent Q I) own n h := toll_nonneg fun n h hh => (hown n h hh).1
  have t1 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ toll (W.life I) (agent Q I) (renew W I) n h := toll_nonneg fun n h _ => renew_nonneg n h
  have main : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → n ≤ N → F h.2.2 → ∀ c, (∀ n' g', n' ≤ n → Can Q N g₀ n' g' → plan Q (I.hope h.2.2) n' g' - plan Q W.r n' g' ≤ c) →
      plan Q (I.hope h.2.2) n h.1 - earn (W.life I) (agent Q I) n h ≤ c + toll (W.life I) (agent Q I) own n h + 2 * D * toll (W.life I) (agent Q I) (renew W I) n h + N * R * bad n h := by
    intro n
    induction n with
    | zero =>
      intro h hh _ _ c hc
      have h1 := hc 0 h.1 le_rfl (some_can hh)
      have h2 := mul_nonneg (mul_nonneg (Nat.cast_nonneg N) hR0) (b0 0 h hh)
      simp only [plan, earn, toll] at h1 ⊢; linarith
    | succ n ih =>
      intro h hh hn hv c hc
      set a := agent Q I n h with ha
      set ν := h.2.2 with hν
      have step : ∀ o, W.p h.1 a o * (plan Q (I.hope ν) n (W.come h.1 a o) - earn (W.life I) (agent Q I) n ((W.life I).next h a o)) ≤
          W.p h.1 a o * (c + toll (W.life I) (agent Q I) own n ((W.life I).next h a o) + 2 * D * toll (W.life I) (agent Q I) (renew W I) n ((W.life I).next h a o) + N * R * bad n ((W.life I).next h a o)
            + 2 * D * if I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o)) then 1 else 0) := fun o => by
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        refine mul_le_mul_of_nonneg_left ?_ e.le
        have hs : Some (W.life I) N (g₀, μ₀, μ₀) n ((W.life I).next h a o) := hh.next trivial e
        have hcan : Can Q N g₀ n (W.come h.1 a o) := some_can hs
        have hc' := hc n _ (Nat.le_succ n) hcan
        by_cases ho : I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o))
        · rw [ite_eq_left ho, mul_one]
          set h' := (W.life I).next h a o with hh'
          have eν : h'.2.2 = h'.2.1 := by rw [hh']; exact ite_eq_left ho
          have eg : h'.1 = W.come h.1 a o := rfl
          by_cases hv' : F h'.2.2
          · have h1 := ih h' hs (by omega) hv' (plan Q (I.hope h'.2.2) n h'.1 - plan Q W.r n h'.1 + 2 * D) (fun n' g' hn' hg' => by
              obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le hn'
              exact too_much (hF _ hv') (hD _ _ hs) hr hg' j _ hcan)
            rw [eg] at h1; linarith
          · have h1 := apart n (W.come h.1 a o) h'
            have h2 := b1 n h' hs (by rwa [← eν])
            have h3 : (n : ℝ) * R ≤ N * R := mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : n ≤ N)) hR0
            have h4 := mul_le_mul_of_nonneg_left h2 (mul_nonneg (Nat.cast_nonneg (α := ℝ) N) hR0)
            have h5 := mul_nonneg (by linarith : 0 ≤ 2 * D) (t1 n h' hs)
            linarith [t0 n h' hs]
        · rw [ite_eq_right ho, mul_zero, add_zero]
          have eν : ((W.life I).next h a o).2.2 = ν := ite_eq_right ho
          have h1 := ih _ hs (by omega) (by rw [eν]; exact hv) c (fun n' g' hn' hg' => by rw [eν]; exact hc n' g' (by omega) hg')
          rw [eν] at h1; exact h1
      have s1 := sum_le_sum fun o (_ : o ∈ univ) => step o
      simp only [mul_sub, mul_add, sum_add_distrib, sum_sub_distrib, ← sum_mul, W.one, one_mul] at s1
      have e1 : plan Q (I.hope ν) (n + 1) h.1 = I.hope ν h.1 a + ∑ o, W.p h.1 a o * plan Q (I.hope ν) n (W.come h.1 a o) := by rw [plan_pick, W.moves]; rfl
      have e2 := (hown n h hh).2 hv
      have e3 := mul_le_mul_of_nonneg_left (b2 n h hh) (mul_nonneg (Nat.cast_nonneg (α := ℝ) N) hR0)
      have m1 : ∀ (y : ℝ) (F : O → ℝ), ∑ o, W.p h.1 a o * (y * F o) = y * ∑ o, W.p h.1 a o * F o := fun y F => by rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
      rw [m1 (2 * D), m1 (N * R), m1 (2 * D)] at s1
      rw [e1, succ, toll, toll]
      change _ ≤ c + (own n h + ∑ o, W.p h.1 a o * toll (W.life I) (agent Q I) own n ((W.life I).next h a o)) + 2 * D * (∑ o, W.p h.1 a o * (if I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o)) then 1 else 0) + ∑ o, W.p h.1 a o * toll (W.life I) (agent Q I) (renew W I) n ((W.life I).next h a o)) + _
      linarith
  have h1 := main N (g₀, μ₀, μ₀) .start le_rfl h0 (plan Q (I.hope μ₀) N g₀ - plan Q W.r N g₀ + 2 * D) (fun n' g' hn' hg' => by
    obtain ⟨j, hj⟩ := Nat.exists_eq_add_of_le hn'
    have := too_much (hF _ h0) (hD _ _ .start) hr hg' j g₀ (hj ▸ .start)
    rwa [← hj] at this)
  have h2 := C.top σ N x₀
  rw [hx] at h2
  simp only at h1; linarith
end Loss

/-! ### No chance: the weights that still fit -/

section Sure
variable [Fintype A] [Nonempty A] {k : Type*} [Fintype k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {S B D R : ℝ} {N : ℕ} {g₀ : G}

/-- The memory is the set of weights that fit all that was paid. It hopes for the best any of them allows, and plans anew when one is ruled out. -/
noncomputable def fits (φ : G → A → k → ℝ) : Mind G A (Set (k → ℝ)) where
  write μ g a y := {x ∈ μ | φ g a ⬝ᵥ x = y}
  hope μ g a := sSup ((fun x => φ g a ⬝ᵥ x) '' μ)
  old ν μ := μ ≠ ν

/-- The weights there may be. -/
def ball (k : Type*) [Fintype k] (S : ℝ) : Set (k → ℝ) := {x | x ⬝ᵥ x ≤ S ^ 2}

/-- The keys all weights in `μ` agree on. -/
def known (μ : Set (k → ℝ)) : Submodule ℝ (k → ℝ) where
  carrier := {x | ∀ u ∈ μ, ∀ u' ∈ μ, x ⬝ᵥ u = x ⬝ᵥ u'}
  add_mem' hx hy u hu u' hu' := by rw [add_dotProduct, add_dotProduct, hx u hu u' hu', hy u hu u' hu']
  zero_mem' u _ u' _ := by simp
  smul_mem' c x hx u hu u' hu' := by rw [smul_dotProduct, smul_dotProduct, hx u hu u' hu']

lemma fits_inv (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) {n h} (hh : Some (W.life (fits φ)) N (g₀, ball k S, ball k S) n h) : h.2.2 = h.2.1 ∧ w ∈ h.2.1 ∧ h.2.1 ⊆ ball k S := by
  classical
  induction hh with
  | start => exact ⟨rfl, hS, subset_rfl⟩
  | next _ _ hp ih =>
    refine ⟨?_, ⟨ih.2.1, (hw _ _ _ hp).symm⟩, (Set.sep_subset _ _).trans ih.2.2⟩
    simp only [World.life]
    split_ifs with e
    · rfl
    · exact (not_not.1 e).symm

lemma ball_dot (hS0 : 0 ≤ S) {f x : k → ℝ} (hf : f ⬝ᵥ f ≤ B) (hx : x ∈ ball k S) : |f ⬝ᵥ x| ≤ S * √B := by
  have a4 := sum_mul_sq_le_sq_mul_sq univ f x
  have a5 : (0 : ℝ) ≤ f ⬝ᵥ f := sum_nonneg fun _ _ => mul_self_nonneg _
  have hB0 := a5.trans hf
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, Real.sq_sqrt hB0]
  have a6 := mul_le_mul hf hx (sum_nonneg fun _ _ => mul_self_nonneg _) hB0
  simp only [dotProduct, ← sq] at a4 a6 ⊢; linarith

open Classical in
/-- An act whose key isn't known yet makes one more direction known. -/
lemma new_known (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (π : ℕ → G × Set (k → ℝ) × Set (k → ℝ) → A) : ∀ n h, Some (W.life (fits φ)) N (g₀, ball k S, ball k S) n h →
    toll (W.life (fits φ)) π (fun n h => if φ h.1 (π n h) ∈ known h.2.1 then 0 else 1) n h ≤ (Fintype.card k : ℝ) - Module.finrank ℝ (known h.2.1)
  | 0, h, _ => by
    have := Submodule.finrank_le (known h.2.1); rw [Module.finrank_fintype_fun_eq_card] at this
    rw [toll, sub_nonneg]; exact_mod_cast this
  | n + 1, h, hh => by
    set f := φ h.1 (π n h) with hf
    set μ' : Set (k → ℝ) := {x ∈ h.2.1 | f ⬝ᵥ x = f ⬝ᵥ w} with hμ'
    have sub : known h.2.1 ≤ known μ' := fun x hx u hu u' hu' => hx u hu.1 u' hu'.1
    have mem : f ∈ known μ' := fun u hu u' hu' => hu.2.trans hu'.2.symm
    have h2 : ∑ o, W.p h.1 (π n h) o * toll (W.life (fits φ)) π (fun n h => if φ h.1 (π n h) ∈ known h.2.1 then 0 else 1) n ((W.life (fits φ)).next h (π n h) o) ≤ (Fintype.card k : ℝ) - Module.finrank ℝ (known μ') := by
      rw [← one_mean (L := W.life (fits φ)) h (π n h) ((Fintype.card k : ℝ) - _)]
      refine sum_le_sum fun o _ => ?_
      rcases (W.nn h.1 (π n h) o).eq_or_lt with e | e
      · change _ ≤ W.p h.1 (π n h) o * _; rw [← e, zero_mul, zero_mul]
      · have h3 := new_known hw hS π n _ (hh.next (a := π n h) (o := o) trivial e)
        have e1 : ((W.life (fits φ)).next h (π n h) o).2.1 = μ' := by simp only [World.life, fits, hw _ _ _ e, hμ', hf]
        rw [e1] at h3
        exact mul_le_mul_of_nonneg_left h3 e.le
    rw [toll]
    split_ifs with hi
    · have h3 : (Module.finrank ℝ (known h.2.1) : ℝ) ≤ Module.finrank ℝ (known μ') := by exact_mod_cast Submodule.finrank_mono sub
      change 0 + ∑ o, W.p h.1 (π n h) o * _ ≤ _; linarith
    · have h3 : known h.2.1 < known μ' := lt_of_le_of_ne sub fun e => hi (e ▸ mem)
      have h4 : (Module.finrank ℝ (known h.2.1) : ℝ) + 1 ≤ Module.finrank ℝ (known μ') := by exact_mod_cast Submodule.finrank_lt_finrank_of_lt h3
      change 1 + ∑ o, W.p h.1 (π n h) o * _ ≤ _; linarith

/-- **One life without chance, by one agent for all worlds.** `agent Q (fits φ)` is told the moves, the keys and `S`. In any world where pay reads the keys, against any agent on any record: the whole doubt once for each direction of keys, and twice the spread for each plan, of which there are `d + 1` at most. -/
theorem sure (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hD : ∀ n h, Some (W.life (fits φ)) N (g₀, ball k S, ball k S) n h → Wide Q N g₀ ((fits φ).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (fits φ)) (agent Q (fits φ)) N (g₀, ball k S, ball k S) ≤ 2 * S * √B * Fintype.card k + 2 * D * (Fintype.card k + 1) := by
  classical
  have hrw : ∀ g a, W.r g a = φ g a ⬝ᵥ w := fun g a => by
    rw [World.r, show φ g a ⬝ᵥ w = ∑ o, W.p g a o * (φ g a ⬝ᵥ w) by rw [← sum_mul, W.one, one_mul]]
    refine sum_congr rfl fun o _ => ?_
    rcases (W.nn g a o).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · rw [hw g a o e]
  have hq : 0 ≤ S * √B := by positivity
  have bdd : ∀ {μ}, μ ⊆ ball k S → ∀ g a, BddAbove ((fun x => φ g a ⬝ᵥ x) '' μ) := fun hμ g a => ⟨S * √B, by rintro _ ⟨x, hx, rfl⟩; exact (abs_le.1 (ball_dot hS0 (hB g a) (hμ hx))).2⟩
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  set π := agent Q (fits φ) with hπ
  set ind : ℕ → G × Set (k → ℝ) × Set (k → ℝ) → ℝ := fun n h => if φ h.1 (π n h) ∈ known h.2.1 then 0 else 1 with hind
  have key := held (Q := Q) (W := W) (I := fits φ) (R := 2 * (S * √B)) (own := fun n h => 2 * (S * √B) * ind n h) (bad := fun _ _ => 0) (F := fun μ => w ∈ μ ∧ μ ⊆ ball k S) hD hr
    (fun g a g' a' => by rw [hrw, hrw]; linarith [(abs_le.1 (ball_dot hS0 (hB g a) hS)).2, (abs_le.1 (ball_dot hS0 (hB g' a') hS)).1])
    (fun μ hμ g a => by rw [hrw]; exact le_csSup (bdd hμ.2 g a) ⟨w, hμ.1, rfl⟩) ⟨hS, subset_rfl⟩
    (fun n h hh => by
      obtain ⟨e1, e2, e3⟩ := fits_inv hw hS hh
      refine ⟨mul_nonneg (by linarith) (by simp only [hind]; split_ifs <;> norm_num), fun _ => ?_⟩
      rw [hrw, e1, sub_le_iff_le_add]
      refine csSup_le ⟨_, w, e2, rfl⟩ ?_
      rintro _ ⟨x, hx, rfl⟩
      simp only [hind]
      split_ifs with hi
      · rw [mul_zero, zero_add]; exact (hi x hx w e2).le
      · linarith [(abs_le.1 (ball_dot hS0 (hB h.1 (π n h)) (e3 hx))).2, (abs_le.1 (ball_dot hS0 (hB h.1 (π n h)) (e3 e2))).1])
    (fun _ _ _ => le_rfl) (fun n h hh hn => absurd (fits_inv hw hS hh).2 hn) (fun _ _ _ => by simp) C σ hx
  have h1 := new_known hw hS π N (g₀, ball k S, ball k S) .start
  have h2 : toll (W.life (fits φ)) π (renew W (fits φ)) N (g₀, ball k S, ball k S) ≤ toll (W.life (fits φ)) π ind N (g₀, ball k S, ball k S) := toll_le (fun n h hh => by
    obtain ⟨e1, e2, e3⟩ := fits_inv hw hS (some_way hh)
    simp only [renew, hind]
    split_ifs with hi
    · refine le_of_eq (sum_eq_zero fun o _ => ?_)
      rcases (W.nn h.1 (agent Q (fits φ) n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul]
      · rw [ite_eq_right, mul_zero]
        rw [hw _ _ _ e, e1]
        exact not_not.2 (Set.sep_eq_self_iff_mem_true.2 fun x hx => hi x hx w e2)
    · refine le_trans ?_ (W.one h.1 (agent Q (fits φ) n h)).le
      exact sum_le_sum fun o _ => mul_le_of_le_one_right (W.nn _ _ _) (by split_ifs <;> norm_num)) N _ .start
  rw [toll_mul] at key
  have h0 : (0 : ℝ) ≤ Module.finrank ℝ (known (ball k S)) := Nat.cast_nonneg _
  have h3 : toll (W.life (fits φ)) π ind N (g₀, ball k S, ball k S) ≤ Fintype.card k := h1.trans (by simp only; linarith)
  have h4 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 2 * (S * √B))
  have h5 := mul_le_mul_of_nonneg_left (h2.trans h3) (by linarith : 0 ≤ 2 * D)
  linarith

/-- **The same with nothing asked of the plans, only of the body**: any place can be come to from any other in `τ` acts. -/
theorem sure_near {τ : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (fits φ)) (agent Q (fits φ)) N (g₀, ball k S, ball k S) ≤ 2 * S * √B * Fintype.card k + 2 * (τ * (2 * (S * √B))) * (Fintype.card k + 1) := by
  have hrw : ∀ g a, W.r g a = φ g a ⬝ᵥ w := fun g a => by
    rw [World.r, show φ g a ⬝ᵥ w = ∑ o, W.p g a o * (φ g a ⬝ᵥ w) by rw [← sum_mul, W.one, one_mul]]
    refine sum_congr rfl fun o _ => ?_
    rcases (W.nn g a o).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · rw [hw g a o e]
  refine sure hw hS hS0 hB (fun n h hh => ?_) (K.wide (lo := -(S * √B)) (fun g a => ?_) fun g a => ?_) C σ hx
  · obtain ⟨e1, e2, e3⟩ := fits_inv hw hS hh
    rw [e1]
    have top : ∀ g a, ∀ y ∈ (fun x => φ g a ⬝ᵥ x) '' h.2.1, y ≤ S * √B := by rintro g a _ ⟨x, hx, rfl⟩; exact (abs_le.1 (ball_dot hS0 (hB g a) (e3 hx))).2
    refine K.wide (lo := -(S * √B)) (fun g a => ?_) fun g a => ?_
    · exact (abs_le.1 (ball_dot hS0 (hB g a) (e3 e2))).1.trans (le_csSup ⟨S * √B, top g a⟩ (Set.mem_image_of_mem _ e2))
    · exact (csSup_le (Set.Nonempty.image _ ⟨w, e2⟩) (top g a)).trans (by linarith)
  · rw [hrw]; exact (abs_le.1 (ball_dot hS0 (hB g a) hS)).1
  · rw [hrw]; linarith [(abs_le.1 (ball_dot hS0 (hB g a) hS)).2]
end Sure

/-! ### Chance: the filter, and a plan for each doubling -/

section Filter
variable [Fintype A] [Nonempty A] {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B D lo R E : ℝ} {N : ℕ} {g₀ : G}

/-- The memory is a filter. It hopes for its forecast, `√E` widths and `ζ`, and plans anew when its coverage has shrunk to half. -/
noncomputable def filter (φ : G → A → k → ℝ) (v ζ E lo R : ℝ) : Mind G A (Matrix k k ℝ × (k → ℝ)) where
  write μ g a y := (Belief.stepP v (φ g a) μ.1, μ.2 + (y - φ g a ⬝ᵥ μ.2) • Belief.gain v μ.1 (φ g a))
  hope μ g a := cut lo R (φ g a ⬝ᵥ μ.2 + √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) + ζ)
  old ν μ := 2 * μ.1.det < ν.1.det

/-- What `one_life` asks a doubt to cover, for a chance of `1 / N` that it ever fails. -/
noncomputable def reach (k : Type*) [Fintype k] (ζ Y S B v : ℝ) (N : ℕ) : ℝ := S ^ 2 + ((Y + ζ) ^ 2 * nats k B v N + 4 * Y ^ 2 * Real.log N + 2 * N * ζ ^ 2) / v

lemma stepP_neg (v : ℝ) (f : k → ℝ) (P : Matrix k k ℝ) : Belief.stepP v (-f) P = Belief.stepP v f P := by
  have hg : Belief.gain v P (-f) = -Belief.gain v P f := by simp [Belief.gain, Belief.spread, mulVec_neg]
  rw [Belief.stepP, Belief.stepP, hg, Belief.kda, Belief.kda]
  have : vecMulVec (-Belief.gain v P f) (-f) = vecMulVec (Belief.gain v P f) f := by ext; simp [vecMulVec_apply]
  rw [this]; simp

lemma gain_neg (v : ℝ) (f : k → ℝ) (P : Matrix k k ℝ) : Belief.gain v P (-f) = -Belief.gain v P f := by simp [Belief.gain, Belief.spread, mulVec_neg]

/-- It is `Account.Memory`, with the keys' sign turned: that one reads prices, this one pay. -/
lemma filter_memory (W : World Q O) (φ : G → A → k → ℝ) (v ζ E lo R : ℝ) (N : ℕ) (g₀ : G) (M₀ : Matrix k k ℝ × (k → ℝ)) (h : M₀ = (1, 0)) :
    Memory (W.life (filter φ v ζ E lo R)) (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N (g₀, M₀, M₀) (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) where
  P0 := by rw [h]
  m0 := by rw [h]
  writeP n h a o _ _ := by rw [stepP_neg]; rfl
  writem n h a o _ _ := by
    rw [gain_neg]; simp only [shown, World.life, filter, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
    congr 2; ring

/-- Half the coverage gone at most: no width is more than doubled, squared. -/
lemma held_width (hv : 0 < v) {n h} (hh : Some (W.life (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h) :
    h.2.2.1.PosDef ∧ h.2.1.1.PosDef ∧ (∀ x, x ⬝ᵥ h.2.2.1 *ᵥ x * h.2.1.1.det ≤ x ⬝ᵥ h.2.1.1 *ᵥ x * h.2.2.1.det) ∧ h.2.1.1.det ≤ h.2.2.1.det ∧ h.2.2.1.det ≤ 2 * h.2.1.1.det := by
  classical
  induction hh with
  | start => exact ⟨.one, .one, fun x => le_rfl, le_rfl, by simp⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    obtain ⟨i1, i2, i3, i4, i5⟩ := ih
    set f := φ h.1 a
    set P := h.2.1.1
    have hP' : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
    have e1 : ((W.life (filter φ v ζ E lo R)).next h a o).2.1.1 = Belief.stepP v f P := rfl
    by_cases ho : 2 * (Belief.stepP v f P).det < h.2.2.1.det
    · have e2 : ((W.life (filter φ v ζ E lo R)).next h a o).2.2 = ((W.life (filter φ v ζ E lo R)).next h a o).2.1 := ite_eq_left ho
      rw [e2, e1]
      exact ⟨hP', hP', fun x => le_rfl, le_rfl, by linarith [hP'.det_pos]⟩
    · have e2 : ((W.life (filter φ v ζ E lo R)).next h a o).2.2 = h.2.2 := ite_eq_right ho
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
      refine ⟨i1, hP', fun x => ?_, ?_, not_lt.1 ho⟩
      · refine le_of_mul_le_mul_right ?_ hs
        calc x ⬝ᵥ h.2.2.1 *ᵥ x * (Belief.stepP v f P).det * (v + z) = x ⬝ᵥ h.2.2.1 *ᵥ x * P.det * v := by rw [mul_assoc, hdet]; ring
          _ ≤ x ⬝ᵥ P *ᵥ x * h.2.2.1.det * v := mul_le_mul_of_nonneg_right (i3 x) hv.le
          _ = x ⬝ᵥ P *ᵥ x * v * h.2.2.1.det := by ring
          _ ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) * h.2.2.1.det := mul_le_mul_of_nonneg_right (hstep x) i1.det_pos.le
          _ = _ := by ring
      · have h1 : (Belief.stepP v f P).det * v ≤ P.det * v := by rw [← hdet]; exact mul_le_mul_of_nonneg_left (by linarith) hP'.det_pos.le
        exact (le_of_mul_le_mul_right h1 hv).trans i4

/-- **One life with chance, by one agent for all worlds.** The filter, the plan made anew each time its coverage has halved. `J = d log (1 + N B / (d v))`, `R` what one act can pay more than another. The whole doubt once a nat, chance like `√N`, what isn't read, twice the spread for each of `J / log 2 + 1` plans, and `R` for the chance of `1 / N` that the doubt ever fails. -/
theorem chancy [Nonempty k] (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hD : ∀ n h, Some (W.life (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h → Wide Q N g₀ ((filter φ v ζ E lo R).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (agent Q (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + 2 * D * (nats k B v N / Real.log 2 + 1) + R := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  set I := filter φ v ζ E lo R with hI
  set π := agent Q I with hπ
  have Mm : Memory (W.life I) (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N (g₀, (1, 0), (1, 0)) (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) := filter_memory W φ v ζ E lo R N g₀ _ rfl
  have hpr : ∀ n h a, price (W.life I) (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads (W.life I) (fun _ _ => 0) (fun _ h a => -φ h.1 a) N (g₀, (1, 0), (1, 0)) w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have key := held (Q := Q) (W := W) (I := I) (R := R) (own := fun n h => 2 * √(2 * E) * √(-φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ -φ h.1 (π n h)) + 2 * ζ) (bad := fun n h => 1 / N * Real.exp (st n h)) (F := F) hD hr (fun g a g' a' => by linarith [hhi g a, hlo g' a'])
    (fun μ hμ g a => by
      have h1 := (abs_le.1 (two μ hμ g a)).1
      have h2 := (abs_le.1 (hr' g a)).2
      rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith))
    ⟨.one, by
      have h1 : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
      simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans h1⟩
    (fun n h hh => by
      refine ⟨by positivity, fun hFν => ?_⟩
      obtain ⟨i1, i2, i3, i4, i5⟩ := held_width hv hh
      have h1 := (abs_le.1 (two _ hFν h.1 (π n h))).2
      have h2 := (abs_le.1 (hr' h.1 (π n h))).1
      have h3 : √E * √(φ h.1 (π n h) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (π n h)) ≤ √(2 * E) * √(-φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ -φ h.1 (π n h)) := by
        rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by linarith), mulVec_neg, neg_dotProduct_neg]
        refine Real.sqrt_le_sqrt ?_
        have h4 := i3 (φ h.1 (π n h))
        have h5 := mul_le_mul_of_nonneg_left i5 (Gaussian.form_nonneg i2 (φ h.1 (π n h)))
        have h6 : φ h.1 (π n h) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (π n h) ≤ 2 * (φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ φ h.1 (π n h)) := le_of_mul_le_mul_right (by linarith) i2.det_pos
        have := mul_le_mul_of_nonneg_left h6 hE0; linarith
      rw [dotProduct_sub] at h1; exact cut_sub (hlo _ _) (by linarith) (by positivity))
    (fun n h _ => by positivity)
    (fun n h hh hn => by
      have hP := (held_width hv hh).2.1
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
      rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8)
    (fun n h hh => by
      have h1 := stake_step Mm hv hY hζ Rd hh (agent Q I n h)
      have e1 : ∑ o, W.p h.1 (agent Q I n h) o * (1 / N * Real.exp (st n ((W.life I).next h (agent Q I n h) o))) = 1 / N * ∑ o, W.p h.1 (agent Q I n h) o * Real.exp (st n ((W.life I).next h (agent Q I n h) o)) := by
        rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
      rw [e1]; exact mul_le_mul_of_nonneg_left h1 (by positivity)) C σ hx
  have h1 := Mm.widths (π := π) hv hB0 Rd.key
  have ch : ∀ n h, Some (W.life I) N (g₀, (1, 0), (1, 0)) n h → toll (W.life I) π (fun n h => Real.log 2 * renew W I n h) n h ≤ nats k B v N + Real.log h.2.2.1.det := by
    intro n
    induction n with
    | zero =>
      intro h hh
      have i := held_width hv hh
      have := Mm.nats_le hv hB0 Rd.key hh
      have := Real.log_le_log i.2.1.det_pos i.2.2.2.1
      rw [toll]; linarith
    | succ n ih =>
      intro h hh
      have i := held_width hv hh
      rw [toll, renew, mul_sum, ← sum_add_distrib, ← one_mean (L := W.life I) h (π n h) (nats k B v N + _)]
      refine sum_le_sum fun o _ => ?_
      rcases (W.nn h.1 (π n h) o).eq_or_lt with e | e
      · have e' : (W.life I).p h (π n h) o = 0 := e.symm
        rw [e']; change Real.log 2 * (W.p h.1 (π n h) o * _) + _ ≤ _; rw [← e]; simp
      · have hs := hh.next (a := π n h) (o := o) trivial e
        have h2 := ih _ hs
        have i' := held_width hv hs
        change Real.log 2 * (W.p h.1 (π n h) o * _) + W.p h.1 (π n h) o * _ ≤ W.p h.1 (π n h) o * _
        rw [mul_left_comm, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ e.le
        by_cases ho : I.old h.2.2 (I.write h.2.1 h.1 (π n h) (W.pay h.1 (π n h) o))
        · have e2 : ((W.life I).next h (π n h) o).2.2 = I.write h.2.1 h.1 (π n h) (W.pay h.1 (π n h) o) := ite_eq_left ho
          rw [e2] at h2 i'
          have h3 := Real.log_lt_log (mul_pos two_pos i'.1.det_pos) ho
          rw [Real.log_mul two_ne_zero i'.1.det_pos.ne'] at h3
          rw [ite_eq_left ho]; linarith
        · have e2 : ((W.life I).next h (π n h) o).2.2 = h.2.2 := ite_eq_right ho
          rw [e2] at h2
          rw [ite_eq_right ho]; linarith
  have h2 := ch N _ .start
  rw [toll_mul, Matrix.det_one, Real.log_one, add_zero, ← le_div_iff₀' hl2] at h2
  have h3 : 1 / (N : ℝ) * Real.exp (st N (g₀, (1, 0), (1, 0))) ≤ 1 / N := mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by
    simp only [hst, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)))
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg hN'.le hR0)
  rw [show (N : ℝ) * R * (1 / N) = R by field_simp] at h4
  rw [toll_add, toll_const, toll_mul] at key
  have h5 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * √(2 * E))
  have h6 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 2 * D)
  linarith

/-- **The same with nothing asked of the plans, only of the body**: any place can be come to from any other in `τ` acts. -/
theorem chancy_near [Nonempty k] {τ : ℝ} {f : G → G → ℝ} (K : Near Q τ f) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (agent Q (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + 2 * (τ * R) * (nats k B v N / Real.log 2 + 1) + R :=
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  chancy hv hY hζ hN hB0 hr' hc hS hB hE hlo hhi (fun _ _ _ => K.wide (fun _ _ => cut_low _ _ _) fun _ _ => cut_top hR0 _) (K.wide hlo hhi) C σ hx
end Filter

/-! ### No chance: the plain write, and a plan by the clock -/

section Clock
variable [Fintype A] [Nonempty A] {k j : Type*} [Fintype k] [Fintype j] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {S B D β lo R : ℝ} {N l : ℕ} {g₀ : G} {Z : Matrix j k ℝ}

/-- The plain write, and rows `E` that are written the same way and always told nought. What they still read at a key is the doubt. And a count of acts: a plan is held for `l` of them. -/
noncomputable def clock (φ : G → A → k → ℝ) (β S lo R : ℝ) (l : ℕ) : Mind G A (Matrix j k ℝ × (k → ℝ) × ℕ) where
  write μ g a y := (μ.1 - β • vecMulVec (μ.1 *ᵥ φ g a) (φ g a), μ.2.1 + (β * (y - φ g a ⬝ᵥ μ.2.1)) • φ g a, μ.2.2 + 1)
  hope μ g a := cut lo R (φ g a ⬝ᵥ μ.2.1 + S * √(μ.1 *ᵥ φ g a ⬝ᵥ μ.1 *ᵥ φ g a))
  old ν μ := ν.2.2 + l ≤ μ.2.2

section Rows
variable {i : Type*} [Fintype i]

lemma dot_nonneg (x : i → ℝ) : 0 ≤ x ⬝ᵥ x := sum_nonneg fun _ _ => mul_self_nonneg _

/-- All rows' squares. -/
noncomputable def size (Q : Matrix i k ℝ) : ℝ := ∑ i, Q i ⬝ᵥ Q i

lemma size_nonneg (T : Matrix i k ℝ) : 0 ≤ size T := sum_nonneg fun _ _ => dot_nonneg _

lemma less_row (Q : Matrix i k ℝ) (f x : k → ℝ) (β : ℝ) : (Q - β • vecMulVec (Q *ᵥ f) f) *ᵥ x = Q *ᵥ (x - (β * (f ⬝ᵥ x)) • f) := by
  rw [Matrix.sub_mulVec, mulVec_sub, mulVec_smul]
  congr 1
  ext i; simp only [mulVec, dotProduct, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, Pi.smul_apply, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring

lemma row_step (Q : Matrix i k ℝ) (f : k → ℝ) (β : ℝ) (j : i) : (Q - β • vecMulVec (Q *ᵥ f) f) j = Q j - (β * (Q *ᵥ f) j) • f := by ext; simp [vecMulVec_apply, mul_assoc]

lemma size_step (Q : Matrix i k ℝ) (f : k → ℝ) (hβ : 0 ≤ β) (hf : β * (f ⬝ᵥ f) ≤ 1) : size (Q - β • vecMulVec (Q *ᵥ f) f) + β * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) ≤ size Q := by
  have h1 : size (Q - β • vecMulVec (Q *ᵥ f) f) = size Q - 2 * β * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) + β * (β * (f ⬝ᵥ f)) * (Q *ᵥ f ⬝ᵥ Q *ᵥ f) := by
    simp only [size, row_step, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm f]
    rw [show (Q *ᵥ f ⬝ᵥ Q *ᵥ f) = ∑ i, (Q *ᵥ f) i * (Q *ᵥ f) i from rfl, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [show Q i ⬝ᵥ f = (Q *ᵥ f) i from rfl]; ring
  have h2 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hf hβ) (dot_nonneg (Q *ᵥ f))
  rw [h1]; linarith

lemma size_le (T : Matrix i k ℝ) (x : k → ℝ) : T *ᵥ x ⬝ᵥ T *ᵥ x ≤ size T * (x ⬝ᵥ x) := by
  rw [size, sum_mul]
  refine sum_le_sum fun i _ => ?_
  have := sum_mul_sq_le_sq_mul_sq univ (T i) x
  simpa only [dotProduct, mulVec, sq] using this

lemma root_add (x y : i → ℝ) : √((x + y) ⬝ᵥ (x + y)) ≤ √(x ⬝ᵥ x) + √(y ⬝ᵥ y) := by
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have h1 := sum_mul_sq_le_sq_mul_sq univ x y
  have h2 : x ⬝ᵥ y ≤ √(x ⬝ᵥ x) * √(y ⬝ᵥ y) := by
    rw [← Real.sqrt_mul (dot_nonneg x)]; exact Real.le_sqrt_of_sq_le (by simpa only [dotProduct, sq] using h1)
  rw [add_sq, Real.sq_sqrt (dot_nonneg x), Real.sq_sqrt (dot_nonneg y), add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm y x]; linarith

/-- `n` writes more move the rows by no more than `n` times what they cost. -/
lemma drift_step (V U : Matrix i k ℝ) (f : k → ℝ) (hβ : 0 ≤ β) (hf : β * (f ⬝ᵥ f) ≤ 1) (n : ℕ) (h4 : size U ≤ size V) (h5 : size (V - U) ≤ n * (size V - size U)) :
    size (V - (U - β • vecMulVec (U *ᵥ f) f)) ≤ (n + 1) * (size V - size (U - β • vecMulVec (U *ᵥ f) f)) := by
  set s := β * (U *ᵥ f ⬝ᵥ U *ᵥ f) with hsd
  have hs0 : 0 ≤ s := mul_nonneg hβ (dot_nonneg _)
  have h1 := size_step U f hβ hf
  rw [← hsd] at h1
  set X := β • vecMulVec (U *ᵥ f) f with hX
  have h2 : size X ≤ s := by
    have e : size X = s * (β * (f ⬝ᵥ f)) := by
      have : ∀ i, X i = (β * (U *ᵥ f) i) • f := fun i => by ext j; simp [hX, vecMulVec_apply, mul_assoc]
      simp only [size, this, smul_dotProduct, dotProduct_smul, smul_eq_mul]
      rw [hsd, show (U *ᵥ f ⬝ᵥ U *ᵥ f) = ∑ i, (U *ᵥ f) i * (U *ᵥ f) i from rfl, mul_sum, sum_mul]
      exact sum_congr rfl fun i _ => by ring
    rw [e]; exact mul_le_of_le_one_right hs0 hf
  refine le_trans (b := (n + 1) * (size V - size U + s)) ?_ (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  rw [show V - (U - X) = (V - U) + X by abel]
  set Y := V - U
  set a := size V - size U
  have ha : 0 ≤ a := by simp only [a]; linarith
  rcases Nat.eq_zero_or_pos n with rfl | hj
  · have hU : size Y ≤ 0 := by simpa using h5
    have hU0 : ∀ i, Y i = 0 := fun i => dotProduct_self_eq_zero.1 ((sum_eq_zero_iff_of_nonneg (fun i _ => dot_nonneg (Y i))).1 (le_antisymm hU (size_nonneg Y)) i (mem_univ i))
    have : size (Y + X) = size X := by simp only [size]; exact sum_congr rfl fun i _ => by rw [show (Y + X) i = Y i + X i from rfl, hU0 i, zero_add]
    rw [this]; push_cast; linarith
  · have hj' : (0 : ℝ) < n := by exact_mod_cast hj
    have h6 : size (Y + X) ≤ (1 + 1 / n) * size Y + (1 + n) * size X := by
      simp only [size, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      rw [show (Y + X) i = Y i + X i from rfl]
      simp only [dotProduct, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i' _ => ?_
      have h5 : 0 ≤ (Y i i' - n * X i i') ^ 2 / n := by positivity
      have h6 : (Y i i' - n * X i i') ^ 2 / n = 1 / n * (Y i i' * Y i i') - 2 * (Y i i' * X i i') + n * (X i i' * X i i') := by field_simp; ring
      simp only [Pi.add_apply]; linarith
    have h7 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ 1 + 1 / (n : ℝ))
    have h8 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 1 + (n : ℝ))
    have h9 : (1 + 1 / (n : ℝ)) * (n * a) = (n + 1) * a := by field_simp
    linarith
end Rows

/-- What the memory still has wrong is one row more: without chance it too is told nought. No agent reads it. -/
def rows (w : k → ℝ) (S : ℝ) (μ : Matrix j k ℝ × (k → ℝ) × ℕ) : Matrix (Option j) k ℝ
  | none => w - μ.2.1
  | some i => S • μ.1 i

lemma rows_read (μ : Matrix j k ℝ × (k → ℝ) × ℕ) (f : k → ℝ) : rows w S μ *ᵥ f ⬝ᵥ rows w S μ *ᵥ f = (f ⬝ᵥ (w - μ.2.1)) ^ 2 + S ^ 2 * (μ.1 *ᵥ f ⬝ᵥ μ.1 *ᵥ f) := by
  have e1 : (rows w S μ *ᵥ f) none = f ⬝ᵥ (w - μ.2.1) := dotProduct_comm _ _
  have e2 : ∀ i, (rows w S μ *ᵥ f) (some i) = S * (μ.1 *ᵥ f) i := fun i => smul_dotProduct S (μ.1 i) f
  change ∑ o, (rows w S μ *ᵥ f) o * (rows w S μ *ᵥ f) o = _
  rw [Fintype.sum_option, e1, ← sq, show μ.1 *ᵥ f ⬝ᵥ μ.1 *ᵥ f = ∑ i, (μ.1 *ᵥ f) i * (μ.1 *ᵥ f) i from rfl, mul_sum]; congr 1
  exact sum_congr rfl fun i _ => by rw [e2]; ring

lemma rows_step {μ : Matrix j k ℝ × (k → ℝ) × ℕ} {g a y} (hy : y = φ g a ⬝ᵥ w) : rows w S ((clock φ β S lo R l).write μ g a y) = rows w S μ - β • vecMulVec (rows w S μ *ᵥ φ g a) (φ g a) := by
  ext i x
  rw [row_step]
  cases i with
  | none =>
    have e1 : (rows w S μ *ᵥ φ g a) none = φ g a ⬝ᵥ (w - μ.2.1) := dotProduct_comm _ _
    rw [e1, dotProduct_sub, hy]; simp only [rows, clock, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  | some i =>
    have e2 : (rows w S μ *ᵥ φ g a) (some i) = S * (μ.1 *ᵥ φ g a) i := smul_dotProduct S (μ.1 i) _
    have e3 := congrFun (row_step μ.1 (φ g a) β i) x
    rw [e2]; simp only [rows, clock, Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at e3 ⊢; rw [e3]; ring

/-- The held memory and the one there is are as far apart as was written since. -/
lemma clock_inv (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hβ : 0 ≤ β) (hf : ∀ g a, β * (φ g a ⬝ᵥ φ g a) ≤ 1) (hl : 0 < l) {n h} (hh : Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h) :
    ∃ i : ℕ, h.2.1.2.2 = h.2.2.2.2 + i ∧ i < l ∧ size (rows w S h.2.1) ≤ size (rows w S h.2.2) ∧ size (rows w S h.2.2 - rows w S h.2.1) ≤ i * (size (rows w S h.2.2) - size (rows w S h.2.1)) := by
  classical
  induction hh with
  | start => exact ⟨0, rfl, hl, le_rfl, by simp [size, dotProduct]⟩
  | next hh _ hp ih =>
    rename_i n h a o _
    obtain ⟨i, i2, i3, i4, i5⟩ := ih
    have e1 : rows w S ((W.life (clock φ β S lo R l)).next h a o).2.1 = _ := rows_step (lo := lo) (R := R) (l := l) (hw _ _ _ hp)
    have e3 : ((W.life (clock φ β S lo R l)).next h a o).2.1.2.2 = h.2.1.2.2 + 1 := rfl
    by_cases ho : h.2.2.2.2 + l ≤ h.2.1.2.2 + 1
    · have e2 : ((W.life (clock φ β S lo R l)).next h a o).2.2 = ((W.life (clock φ β S lo R l)).next h a o).2.1 := ite_eq_left ho
      rw [e2]
      exact ⟨0, rfl, hl, le_rfl, by simp [size, dotProduct]⟩
    · have e2 : ((W.life (clock φ β S lo R l)).next h a o).2.2 = h.2.2 := ite_eq_right ho
      rw [e2, e1, e3]
      have h1 := size_step (rows w S h.2.1) (φ h.1 a) hβ (hf h.1 a)
      have hs0 : 0 ≤ β * (rows w S h.2.1 *ᵥ φ h.1 a ⬝ᵥ rows w S h.2.1 *ᵥ φ h.1 a) := mul_nonneg hβ (dot_nonneg _)
      refine ⟨i + 1, by omega, by omega, by linarith, ?_⟩
      push_cast; exact drift_step _ _ _ hβ (hf h.1 a) i i4 i5

lemma mean_pay (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (g a) : W.r g a = φ g a ⬝ᵥ w := by
  rw [World.r, show φ g a ⬝ᵥ w = ∑ o, W.p g a o * (φ g a ⬝ᵥ w) by rw [← sum_mul, W.one, one_mul]]
  refine sum_congr rfl fun o _ => ?_
  rcases (W.nn g a o).eq_or_lt with e | e
  · rw [← e, zero_mul, zero_mul]
  · rw [hw g a o e]

/-- A new plan every `l` acts at most. -/
lemma clock_renew (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hβ : 0 ≤ β) (hf : ∀ g a, β * (φ g a ⬝ᵥ φ g a) ≤ 1) (hl : 0 < l) : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h →
    toll (W.life (clock φ β S lo R l)) (agent Q (clock φ β S lo R l)) (fun n h => l * renew W (clock φ β S lo R l) n h) n h ≤ n + ((h.2.1.2.2 : ℝ) - h.2.2.2.2) := by
  classical
  have inv : ∀ {n h}, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → _ := fun hh => clock_inv (S := S) (lo := lo) (R := R) hw hβ hf hl hh
  set I : Mind G A (Matrix j k ℝ × (k → ℝ) × ℕ) := clock φ β S lo R l with hI
  set π := agent Q I with hπ
  intro n
  induction n with
  | zero =>
    intro h hh
    obtain ⟨i, i2, -⟩ := inv hh
    rw [toll, i2]; push_cast; have : (0 : ℝ) ≤ i := Nat.cast_nonneg _; linarith
  | succ n ih =>
    intro h hh
    obtain ⟨i, i2, i3, -⟩ := inv hh
    rw [toll, renew, mul_sum, ← sum_add_distrib, ← one_mean (L := W.life I) h (π n h) (_ + _)]
    refine sum_le_sum fun o _ => ?_
    rcases (W.nn h.1 (π n h) o).eq_or_lt with e | e
    · have e' : (W.life I).p h (π n h) o = 0 := e.symm
      rw [e']; change (l : ℝ) * (W.p h.1 (π n h) o * _) + _ ≤ _; rw [← e]; simp
    · have h2 := ih _ (hh.next (a := π n h) (o := o) trivial e)
      change (l : ℝ) * (W.p h.1 (π n h) o * _) + W.p h.1 (π n h) o * _ ≤ W.p h.1 (π n h) o * _
      rw [mul_left_comm, ← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ e.le
      have e3 : ((W.life I).next h (π n h) o).2.1.2.2 = h.2.1.2.2 + 1 := rfl
      by_cases ho : I.old h.2.2 (I.write h.2.1 h.1 (π n h) (W.pay h.1 (π n h) o))
      · have e2 : ((W.life I).next h (π n h) o).2.2 = ((W.life I).next h (π n h) o).2.1 := ite_eq_left ho
        have h5 : h.2.2.2.2 + l ≤ h.2.1.2.2 + 1 := ho
        have h4 : (h.2.2.2.2 : ℝ) + l ≤ h.2.1.2.2 + 1 := by exact_mod_cast h5
        rw [e2] at h2
        rw [ite_eq_left ho]; push_cast; linarith
      · have e2 : ((W.life I).next h (π n h) o).2.2 = h.2.2 := ite_eq_right ho
        rw [e2, e3] at h2; push_cast at h2
        rw [ite_eq_right ho]; push_cast; linarith

/-- What the rows read at the own acts, whoever chose them, adds up to what they began with at most. -/
lemma clock_spent (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hβ : 0 ≤ β) (hf : ∀ g a, β * (φ g a ⬝ᵥ φ g a) ≤ 1) : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h →
    toll (W.life (clock φ β S lo R l)) (agent Q (clock φ β S lo R l)) (fun n h => β * (rows w S h.2.1 *ᵥ φ h.1 (agent Q (clock φ β S lo R l) n h) ⬝ᵥ rows w S h.2.1 *ᵥ φ h.1 (agent Q (clock φ β S lo R l) n h))) n h ≤ size (rows w S h.2.1) := by
  classical
  set I : Mind G A (Matrix j k ℝ × (k → ℝ) × ℕ) := clock φ β S lo R l with hI
  set π := agent Q I with hπ
  set U : G × (Matrix j k ℝ × (k → ℝ) × ℕ) × (Matrix j k ℝ × (k → ℝ) × ℕ) → Matrix (Option j) k ℝ := fun h => rows w S h.2.1 with hU
  have stepU : ∀ h a o, 0 < W.p h.1 a o → U ((W.life I).next h a o) = U h - β • vecMulVec (U h *ᵥ φ h.1 a) (φ h.1 a) := fun h a o hp => rows_step (lo := lo) (R := R) (l := l) (hw _ _ _ hp)
  change ∀ n h, _ → toll (W.life I) π (fun n h => β * (U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h))) n h ≤ size (U h)
  intro n
  induction n with
  | zero => exact fun h _ => size_nonneg _
  | succ n ih =>
    intro h hh
    have h1 := size_step (U h) (φ h.1 (π n h)) hβ (hf _ _)
    have h2 : ∑ o, (W.life I).p h (π n h) o * toll (W.life I) π (fun n h => β * (U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h))) n ((W.life I).next h (π n h) o) ≤ size (U h - β • vecMulVec (U h *ᵥ φ h.1 (π n h)) (φ h.1 (π n h))) := by
      rw [← one_mean (L := W.life I) h (π n h) (size _)]
      refine sum_le_sum fun o _ => ?_
      rcases ((W.life I).nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · have := ih _ (hh.next trivial e)
        rw [stepU _ _ _ e] at this
        exact mul_le_mul_of_nonneg_left this e.le
    rw [toll]; linarith

/-- By how much a held doubt is out of date, along a life. -/
lemma clock_stale (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hβ : 0 ≤ β) (hf : ∀ g a, β * (φ g a ⬝ᵥ φ g a) ≤ 1) (hl : 0 < l) : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h →
    toll (W.life (clock φ β S lo R l)) (agent Q (clock φ β S lo R l)) (fun _ h => l * (size (rows w S h.2.2) - size (rows w S h.2.1))) n h ≤ l * (l * size (rows w S h.2.1) + (l - ((h.2.1.2.2 : ℝ) - h.2.2.2.2)) * (size (rows w S h.2.2) - size (rows w S h.2.1))) := by
  classical
  set I : Mind G A (Matrix j k ℝ × (k → ℝ) × ℕ) := clock φ β S lo R l with hI
  set π := agent Q I with hπ
  set U : G × (Matrix j k ℝ × (k → ℝ) × ℕ) × (Matrix j k ℝ × (k → ℝ) × ℕ) → Matrix (Option j) k ℝ := fun h => rows w S h.2.1 with hU
  set V : G × (Matrix j k ℝ × (k → ℝ) × ℕ) × (Matrix j k ℝ × (k → ℝ) × ℕ) → Matrix (Option j) k ℝ := fun h => rows w S h.2.2 with hV
  have inv : ∀ {n h}, Some (W.life I) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → _ := fun hh => clock_inv (S := S) (lo := lo) (R := R) hw hβ hf hl hh
  have hl' : (0 : ℝ) < l := by exact_mod_cast hl
  have stepU : ∀ h a o, 0 < W.p h.1 a o → U ((W.life I).next h a o) = U h - β • vecMulVec (U h *ᵥ φ h.1 a) (φ h.1 a) := fun h a o hp => rows_step (lo := lo) (R := R) (l := l) (hw _ _ _ hp)
  change ∀ n h, _ → toll (W.life I) π (fun _ h => l * (size (V h) - size (U h))) n h ≤ l * (l * size (U h) + (l - ((h.2.1.2.2 : ℝ) - h.2.2.2.2)) * (size (V h) - size (U h)))
  intro n
  induction n with
  | zero =>
    intro h hh
    obtain ⟨i, i2, i3, i4, -⟩ := inv hh
    have hj : (i : ℝ) ≤ l := by exact_mod_cast i3.le
    rw [toll, i2]; push_cast
    exact mul_nonneg hl'.le (add_nonneg (mul_nonneg hl'.le (size_nonneg _)) (mul_nonneg (by linarith) (by linarith)))
  | succ n ih =>
    intro h hh
    obtain ⟨i, i2, i3, i4, -⟩ := inv hh
    have hj : (i : ℝ) + 1 ≤ l := by exact_mod_cast i3
    set c := l * (l * size (U h) + (l - ((h.2.1.2.2 : ℝ) - h.2.2.2.2)) * (size (V h) - size (U h))) with hc
    rw [toll]
    have h1 : ∑ o, (W.life I).p h (π n h) o * toll (W.life I) π (fun _ h => l * (size (V h) - size (U h))) n ((W.life I).next h (π n h) o) ≤ ∑ o, (W.life I).p h (π n h) o * (c - l * (size (V h) - size (U h))) := sum_le_sum fun o _ => by
      rcases ((W.life I).nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      refine mul_le_mul_of_nonneg_left ((ih _ (hh.next trivial e)).trans ?_) e.le
      rw [hc, ← mul_sub]
      refine mul_le_mul_of_nonneg_left ?_ hl'.le
      have h1 := size_step (U h) (φ h.1 (π n h)) hβ (hf _ _)
      have hs0 : 0 ≤ β * (U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h)) := mul_nonneg hβ (dot_nonneg _)
      have e1 := stepU h (π n h) o e
      have e3 : ((W.life I).next h (π n h) o).2.1.2.2 = h.2.1.2.2 + 1 := rfl
      by_cases ho : h.2.2.2.2 + l ≤ h.2.1.2.2 + 1
      · have e2 : ((W.life I).next h (π n h) o).2.2 = ((W.life I).next h (π n h) o).2.1 := ite_eq_left ho
        have e4 : V ((W.life I).next h (π n h) o) = U ((W.life I).next h (π n h) o) := congrArg (rows w S) e2
        rw [e4, e1, sub_self, mul_zero, add_zero, i2]
        push_cast
        have h2 := mul_le_mul_of_nonneg_left (by linarith : size (U h - β • vecMulVec (U h *ᵥ φ h.1 (π n h)) (φ h.1 (π n h))) ≤ size (U h)) hl'.le
        have h3 := mul_nonneg (by linarith : (0 : ℝ) ≤ l - i - 1) (sub_nonneg.2 i4)
        linarith
      · have e2 : ((W.life I).next h (π n h) o).2.2 = h.2.2 := ite_eq_right ho
        have e4 : V ((W.life I).next h (π n h) o) = V h := congrArg (rows w S) e2
        rw [e4, e1, e2, e3, i2]
        push_cast
        set t := size (U h - β • vecMulVec (U h *ᵥ φ h.1 (π n h)) (φ h.1 (π n h)))
        have h3 := mul_nonneg (by positivity : (0 : ℝ) ≤ (i : ℝ) + 1) (by linarith : 0 ≤ size (U h) - t)
        linarith
    rw [one_mean] at h1
    linarith

/-- **The plain write without chance, with a doubt read off rows of any number**, a plan held for `l` acts whatever was learned. `hgood`: along the life the rows never read too little. That is all that is asked of them; what they cost at the own acts is bounded whoever chose the acts and by whatever. -/
theorem by_rows (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hl : 0 < l) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hgood : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → ∀ g a, φ g a ⬝ᵥ (w - h.2.1.2.1) ≤ S * √(h.2.1.1 *ᵥ φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a))
    (hD : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → Wide Q N g₀ ((clock φ β S lo R l).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (clock φ β S lo R l)) (agent Q (clock φ β S lo R l)) N (g₀, (Z, 0, 0), (Z, 0, 0)) ≤ 2 * S * (√(N * ((size Z + 1) / β)) + l * √(B * (N * (size Z + 1)))) + 2 * D * (N / l + 1) := by
  classical
  have hrw := mean_pay hw
  have hf : ∀ g a, β * (φ g a ⬝ᵥ φ g a) ≤ 1 := fun g a => (mul_le_mul_of_nonneg_left (hB g a) hβ.le).trans hβB
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  have hl' : (0 : ℝ) < l := by exact_mod_cast hl
  have hZ0 := size_nonneg Z
  set I : Mind G A (Matrix j k ℝ × (k → ℝ) × ℕ) := clock φ β S lo R l with hI
  set π := agent Q I with hπ
  set U : G × (Matrix j k ℝ × (k → ℝ) × ℕ) × (Matrix j k ℝ × (k → ℝ) × ℕ) → Matrix (Option j) k ℝ := fun h => rows w S h.2.1 with hU
  set V : G × (Matrix j k ℝ × (k → ℝ) × ℕ) × (Matrix j k ℝ × (k → ℝ) × ℕ) → Matrix (Option j) k ℝ := fun h => rows w S h.2.2 with hV
  have inv : ∀ {n h}, Some (W.life I) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → _ := fun hh => clock_inv (S := S) (lo := lo) (R := R) hw hβ.le hf hl hh
  have start0 : ∀ g a, φ g a ⬝ᵥ (w - 0) ≤ S * √(Z *ᵥ φ g a ⬝ᵥ Z *ᵥ φ g a) := fun g a => hgood N (g₀, (Z, 0, 0), (Z, 0, 0)) .start g a
  have key := held (Q := Q) (W := W) (I := I) (R := R) (own := fun n h => 2 * (√(U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h)) + √B * √(l * (size (V h) - size (U h))))) (bad := fun _ _ => 0)
    (F := fun ν => ∀ g a, φ g a ⬝ᵥ (w - ν.2.1) ≤ S * √(ν.1 *ᵥ φ g a ⬝ᵥ ν.1 *ᵥ φ g a)) hD hr
    (fun g a g' a' => by linarith [hhi g a, hlo g' a'])
    (fun ν hν g a => le_cut (hhi g a) (by have := hν g a; rw [dotProduct_sub] at this; rw [hrw]; linarith)) start0
    (fun n h hh => by
      refine ⟨by positivity, fun hν => ?_⟩
      obtain ⟨i, -, i3, i4, i5⟩ := inv hh
      set f := φ h.1 (π n h) with hfd
      have h2 : √(V h *ᵥ f ⬝ᵥ V h *ᵥ f) ≤ √(U h *ᵥ f ⬝ᵥ U h *ᵥ f) + √B * √(l * (size (V h) - size (U h))) := by
        have e : V h *ᵥ f = U h *ᵥ f + (V h - U h) *ᵥ f := by rw [Matrix.sub_mulVec]; abel
        rw [e, ← Real.sqrt_mul hB0]
        refine (root_add _ _).trans (add_le_add_right (Real.sqrt_le_sqrt ?_) _)
        refine (size_le _ _).trans ?_
        rw [mul_comm B]
        refine mul_le_mul (i5.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast i3.le) (by linarith))) (hB _ _) (dot_nonneg _) (mul_nonneg hl'.le (by linarith))
      have e3 : V h *ᵥ f ⬝ᵥ V h *ᵥ f = _ := rows_read (w := w) (S := S) h.2.2 f
      have h3 : -(f ⬝ᵥ (w - h.2.2.2.1)) ≤ √(V h *ᵥ f ⬝ᵥ V h *ᵥ f) := by
        refine Real.le_sqrt_of_sq_le ?_
        rw [e3, neg_sq]; linarith [mul_nonneg (sq_nonneg S) (dot_nonneg (h.2.2.1 *ᵥ f))]
      have h4 : S * √(h.2.2.1 *ᵥ f ⬝ᵥ h.2.2.1 *ᵥ f) ≤ √(V h *ᵥ f ⬝ᵥ V h *ᵥ f) := by
        rw [show S * √(h.2.2.1 *ᵥ f ⬝ᵥ h.2.2.1 *ᵥ f) = √(S ^ 2 * (h.2.2.1 *ᵥ f ⬝ᵥ h.2.2.1 *ᵥ f)) by rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hS0], e3]
        exact Real.sqrt_le_sqrt (by linarith [sq_nonneg (f ⬝ᵥ (w - h.2.2.2.1))])
      rw [dotProduct_sub] at h3
      refine cut_sub (hlo _ _) ?_ (by positivity)
      rw [hrw]; change f ⬝ᵥ h.2.2.2.1 + S * √(h.2.2.1 *ᵥ f ⬝ᵥ h.2.2.1 *ᵥ f) - f ⬝ᵥ w ≤ _; linarith)
    (fun _ _ _ => le_rfl) (fun n h hh hn => absurd (hgood n h hh) hn) (fun _ _ _ => by simp) C σ hx
  have start : size (U (g₀, (Z, 0, 0), (Z, 0, 0))) ≤ S ^ 2 * (size Z + 1) := by
    simp only [hU, size, Fintype.sum_option]
    simp only [rows, sub_zero, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum]
    linarith
  have t1 : toll (W.life I) π (fun n h => √(U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h))) N (g₀, (Z, 0, 0), (Z, 0, 0)) ≤ S * √(N * ((size Z + 1) / β)) := by
    have h2 : toll (W.life I) π (fun n h => β * (U h *ᵥ φ h.1 (π n h) ⬝ᵥ U h *ᵥ φ h.1 (π n h))) N (g₀, (Z, 0, 0), (Z, 0, 0)) ≤ S ^ 2 * (size Z + 1) := (clock_spent hw hβ.le hf N _ .start).trans start
    rw [toll_mul, ← le_div_iff₀' hβ] at h2
    have h3 := toll_root (fun n h _ => dot_nonneg (U h *ᵥ φ h.1 (π n h))) h2 (by positivity)
    rwa [show (N : ℝ) * (S ^ 2 * (size Z + 1) / β) = S ^ 2 * (N * ((size Z + 1) / β)) by ring, Real.sqrt_mul (sq_nonneg S), Real.sqrt_sq hS0] at h3
  have t3 : ∀ n h, Some (W.life I) N (g₀, (Z, 0, 0), (Z, 0, 0)) n h → toll (W.life I) π (fun n h => l * renew W I n h) n h ≤ n + ((h.2.1.2.2 : ℝ) - h.2.2.2.2) := clock_renew hw hβ.le hf hl
  have h2 : toll (W.life I) π (fun _ h => l * (size (V h) - size (U h))) N (g₀, (Z, 0, 0), (Z, 0, 0)) ≤ l * (l * size (U (g₀, (Z, 0, 0), (Z, 0, 0))) + (l - (((0 : ℕ) : ℝ) - (0 : ℕ))) * (size (V (g₀, (Z, 0, 0), (Z, 0, 0))) - size (U (g₀, (Z, 0, 0), (Z, 0, 0))))) :=
    clock_stale hw hβ.le hf hl N _ .start
  have h3 := t3 N _ .start
  have eV : V (g₀, (Z, 0, 0), (Z, 0, 0)) = U (g₀, (Z, 0, 0), (Z, 0, 0)) := rfl
  rw [eV, sub_self (size _), mul_zero, add_zero] at h2
  simp only [Nat.cast_zero, sub_self, add_zero] at h3
  rw [toll_mul, ← le_div_iff₀' hl'] at h3
  have h2' := h2.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left start hl'.le) hl'.le)
  have h4 := toll_root (L := W.life I) (π := π) (N := N) (h₀ := (g₀, (Z, 0, 0), (Z, 0, 0))) (fun n h hh => mul_nonneg hl'.le (by obtain ⟨i, -, -, i4, -⟩ := inv (some_way hh); exact sub_nonneg.2 i4)) h2' (by positivity)
  have e5 : √(N * (l * (l * (S ^ 2 * (size Z + 1))))) = S * (l * √(N * (size Z + 1))) := by
    rw [show (N : ℝ) * (l * (l * (S ^ 2 * (size Z + 1)))) = S ^ 2 * (l ^ 2 * (N * (size Z + 1))) by ring, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hS0, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hl'.le]
  rw [e5] at h4
  rw [toll_mul, toll_add, toll_mul] at key
  rw [Real.sqrt_mul hB0]
  have h5 := add_le_add t1 (mul_le_mul_of_nonneg_left h4 (Real.sqrt_nonneg B))
  have h6 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 2 * D)
  linarith

/-- **With `d` rows that begin as the unit matrix the doubt is a bound, always**: then they are what is left of each key. `N / l + 1` plans; the longer they are held, the more their doubt is out of date. -/
theorem by_clock [DecidableEq k] (hw : ∀ g a o, 0 < W.p g a o → W.pay g a o = φ g a ⬝ᵥ w) (hS : w ⬝ᵥ w ≤ S ^ 2) (hS0 : 0 ≤ S) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hB0 : 0 ≤ B) (hβ : 0 < β) (hβB : β * B ≤ 1) (hl : 0 < l) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hD : ∀ n h, Some (W.life (clock φ β S lo R l)) N (g₀, ((1 : Matrix k k ℝ), 0, 0), (1, 0, 0)) n h → Wide Q N g₀ ((clock φ β S lo R l).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (clock φ β S lo R l)) (agent Q (clock φ β S lo R l)) N (g₀, ((1 : Matrix k k ℝ), 0, 0), (1, 0, 0)) ≤ 2 * S * (√(N * ((Fintype.card k + 1) / β)) + l * √(B * (N * (Fintype.card k + 1)))) + 2 * D * (N / l + 1) := by
  classical
  have e : size (1 : Matrix k k ℝ) = Fintype.card k := by simp [size, dotProduct, Matrix.one_apply]
  have off : ∀ {n h}, Some (W.life (clock φ β S lo R l)) N (g₀, ((1 : Matrix k k ℝ), 0, 0), (1, 0, 0)) n h → ∀ x, x ⬝ᵥ (w - h.2.1.2.1) = h.2.1.1 *ᵥ x ⬝ᵥ w := fun hh => by
    induction hh with
    | start => intro x; simp
    | next _ _ hp ih =>
      rename_i n h a o _ _
      intro x
      have e1 : ((W.life (clock φ β S lo R l)).next h a o).2.1 = (h.2.1.1 - β • vecMulVec (h.2.1.1 *ᵥ φ h.1 a) (φ h.1 a), h.2.1.2.1 + (β * (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2.1)) • φ h.1 a, h.2.1.2.2 + 1) := rfl
      rw [e1, less_row, ← ih, hw _ _ _ hp]
      simp only [dotProduct_sub, dotProduct_add, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm x (φ h.1 a)]; ring
  have := by_rows (Z := (1 : Matrix k k ℝ)) hw hS hS0 hB hB0 hβ hβB hl hlo hhi (fun n h hh g a => by
    rw [off hh]
    refine (le_abs_self _).trans (abs_le_of_sq_le_sq ?_ (by positivity))
    rw [mul_pow, Real.sq_sqrt (dot_nonneg _), mul_comm]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hS (dot_nonneg _))
    have := sum_mul_sq_le_sq_mul_sq univ (h.2.1.1 *ᵥ φ g a) w
    simpa only [dotProduct, sq] using this) hD hr C σ hx
  rwa [e] at this
end Clock

/-! ### Two doors for good -/

section Trap

/-- The first act picks a door, and there one stays. -/
def doors : Map (Option Bool) Bool Unit where
  c _ _ _ := 1
  go g a _ := some (g.getD a)
  nn _ _ _ := zero_le_one
  one _ _ := by simp

lemma doors_plan (θ : Bool) (b : Bool) : ∀ n, plan doors (fun g a => if g.getD a = θ then (1 : ℝ) else 0) n (some b) = if b = θ then (n : ℝ) else 0
  | 0 => by simp [plan]
  | n + 1 => by
    rw [plan_pick]
    have e : ∀ a, ∑ x, doors.c (some b) a x * plan doors (fun g a => if g.getD a = θ then (1 : ℝ) else 0) n (doors.go (some b) a x) = plan doors (fun g a => if g.getD a = θ then (1 : ℝ) else 0) n (some b) := fun a => by
      change ∑ _x : Unit, 1 * plan doors _ n (some b) = _; simp
    rw [e, doors_plan θ b n, Option.getD_some]; split_ifs <;> push_cast <;> ring

/-- **There the spread is the life**, in both worlds: `sure` says nothing, and there is nothing to say (`UntilWrongAccount.Trap.every_agent`). -/
theorem trap (θ : Bool) {n : ℕ} {D : ℝ} (h : Wide doors (n + 1) none (fun g a => if g.getD a = θ then (1 : ℝ) else 0) D) : (n : ℝ) ≤ D := by
  have c := fun a : Bool => Can.next (Q := doors) a () (.start (N := n + 1) (g₀ := none)) (by simp [doors])
  have := h n _ _ (c θ) (c !θ)
  simp only [doors, Option.getD_none] at this
  change plan doors _ n (some θ) ≤ plan doors _ n (some !θ) + D at this
  rw [doors_plan, doors_plan] at this
  simpa using this
end Trap
end HeldPlan
end Bamdp

#print axioms Bamdp.HeldPlan.Over.top
#print axioms Bamdp.HeldPlan.held
#print axioms Bamdp.HeldPlan.Near.wide
#print axioms Bamdp.HeldPlan.sure
#print axioms Bamdp.HeldPlan.sure_near
#print axioms Bamdp.HeldPlan.chancy
#print axioms Bamdp.HeldPlan.chancy_near
#print axioms Bamdp.HeldPlan.by_rows
#print axioms Bamdp.HeldPlan.by_clock
#print axioms Bamdp.HeldPlan.trap
