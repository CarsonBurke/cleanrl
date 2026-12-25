import BamdpValue

/-!
# Freezing the memory again inside an episode

`BamdpFrozen` and `BamdpValue` are about an agent that plans, for a whole episode, with the memory the episode began with. What it learns meanwhile is
not used until the next episode. Here the rule also takes up the live memory, and plans anew to the end of the episode, whenever `log det P` has
fallen by `r` since it last did (`refreeze`). Critic, bonus and `κ` are as before.

`refreeze_rate`, `refreeze_rate_off`, `refreeze_rate_mean`: with `κ` tuned to some `ℓ ≤ r` the bound is the one of `value_rate`, `kda_rate` and
`value_rate_mean`, up to critic errors, with nothing added for the new plans. `sticks_rate` and its companions say more: the bound holds for
every agent that does what the critic says of the episode's first memory until `log det P` has fallen by `ℓ` in that episode, whatever it does in the
rest of it.

Why. The proof of `BamdpFrozen` follows the claim of the episode's first memory until `log det P` has fallen by `ℓ`, and there writes off what is left of
the claim, at most `C`, against the information. That happens at most `J / ℓ` times. From then to the end of the episode it uses only that pay is
not negative. So the choices there are free, and no new claim has to be optimistic.

What this does not say. The write-off `C J / ℓ` stays: the old claim may exceed the new one by up to `C`. That refreezing earns more than not is not
proved, only that it is not worse in the bound. And a rule that plans anew at every step from the start, `r = 0`, is not covered.

Borrowed: replanning when a determinant has doubled (Abbasi-Yadkori et al. 2011, for linear bandits), there and here to keep a stale bonus honest.

Assumed: as in `BamdpFrozen`. Critic errors are charged along the path of the agent at hand, and for the critic of each episode's first memory only:
all of them until the fall by `ℓ`, then only `under`, what that critic claimed too little (`fee`). The later critics may be wrong at no charge here.
`Cart.refreeze_cart` is a world where every hypothesis holds.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Refreeze

/-! ### 1. The life of an agent that need not stay with its first plan -/

open Bamdp.Frozen

section General

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

variable (τ M H) in
/-- Pay plus a fee `u` for the critic's errors, over `n` steps of an agent that acts by `f`. -/
noncomputable def run (u : Full S Z → ℝ) (f : Full S Z → A) (T : Kernel (S × A) Y) : ℕ → Full S Z → ℝ
  | 0, _ => 0
  | n + 1, x => ∫ y, (τ.pay x.1 (f x) y + u x + run u f T n (next τ M H x (f x) y)) ∂(T (x.1, f x))

/-- The agent that acts by `f` on state, live memory, the episode's first memory, and clock. -/
noncomputable def agent (f : Full S Z → A) (mf : Measurable f) (x0 : Full S Z) (τ : Task S A Y) (M : Memo S A Y Z) (H : ℕ) : Policy A (ℝ × Y) :=
  Policy.det (fun n h => f (after τ M H x0 n h)) fun n => mf.comp (after_meas x0 n)

section Run

variable {u : Full S Z → ℝ} (mu : Measurable u) (u1 : ∀ x, 0 ≤ u x ∧ u x ≤ 3 * C) {f : Full S Z → A} (mf : Measurable f) (T : Kernel (S × A) Y) [IsMarkovKernel T]

include mu u1 mf in
lemma run_mem (hC : 0 ≤ C) : ∀ n, Measurable (run τ M H u f T n) ∧ ∀ x, 0 ≤ run τ M H u f T n x ∧ run τ M H u f T n x ≤ n * (τ.top + 3 * C)
  | 0 => ⟨measurable_const, fun x => by simp [run]⟩
  | n + 1 => by
    obtain ⟨m, b⟩ := run_mem hC n
    have hp : Measurable fun q : Full S Z × Y => f q.1 := mf.comp measurable_fst
    have mm : Measurable fun q : Full S Z × Y => τ.pay q.1.1 (f q.1) q.2 + u q.1 + run τ M H u f T n (next τ M H q.1 (f q.1) q.2) :=
      ((τ.pay_meas.comp ((measurable_fst.fst.prodMk hp).prodMk measurable_snd)).add (mu.comp measurable_fst)).add
        (m.comp ((next_meas H).comp ((measurable_fst.prodMk hp).prodMk measurable_snd)))
    refine ⟨?_, fun x => ?_⟩
    · exact (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := T.comap (fun x : Full S Z => (x.1, f x))
        (measurable_fst.prodMk mf))).measurable
    · refine mean_mem' (mm.comp (f := fun y => (x, y)) (measurable_const.prodMk measurable_id))
        (fun y => add_nonneg (add_nonneg (τ.pay_nonneg _ _ _) (u1 x).1) (b _).1) fun y => ?_
      have := (b (next τ M H x (f x) y)).2
      have := (u1 x).2
      have := τ.pay_le x.1 (f x) y
      push_cast; simp only [Function.comp]; linarith

end Run

section Life

variable {κ k ℓ : ℝ} {T : Kernel (S × A) Y}

/-- A running bound on the errors `e` the memory has at the starts of the episodes to come. -/
structure Tally (c : Claims τ M E) (f : Full S Z → A) (L : Ledger M T κ k ℓ) where
  acc : ℕ → Full S Z → ℝ
  nonneg : ∀ n x, 0 ≤ acc n x
  int : ∀ n x, Integrable (fun y => acc n (next τ M H x (f x) y)) (T (x.1, f x))
  step : ∀ n x, (if x.2.2.2 = H then L.e x.2.1 else 0) + ∫ y, acc n (next τ M H x (f x) y) ∂(T (x.1, f x)) ≤ acc (n + 1) x

variable {c : Claims τ M E} {f : Full S Z → A} {L : Ledger M T κ k ℓ}

/-- `f` does what the frozen critic says until the memory has learned `ℓ` since the episode began. After that it may do anything. -/
def Loyal (c : Claims τ M E) (f : Full S Z → A) (L : Ledger M T κ k ℓ) : Prop := ∀ x, L.spent x.2.2.1 x.2.1 < ℓ → f x = c.play x

/-- What is charged for the errors of the critic `c` of the episode's first memory: at least `under` at every step, and at least all of `err` until
the memory has learned `ℓ` since the episode began. -/
structure Fee (c : Claims τ M E) (L : Ledger M T κ k ℓ) (u : Full S Z → ℝ) : Prop where
  meas : Measurable u
  under : ∀ x, c.under x.2.2.1 ≤ u x
  le : ∀ x, u x ≤ 3 * C
  err : ∀ x, L.spent x.2.2.1 x.2.1 < ℓ → c.err x ≤ u x

lemma Fee.mem {u : Full S Z → ℝ} (hu : Fee c L u) (x : Full S Z) : 0 ≤ u x ∧ u x ≤ 3 * C := ⟨(c.under_nonneg _).trans (hu.under x), hu.le x⟩

/-- Everything a life of `n` more steps can still draw on: its own pay, critic errors, memory errors, and information. -/
noncomputable def purse (u : Full S Z → ℝ) (B : Tally c f L) (n : ℕ) (x : Full S Z) : ℝ :=
  run τ M H u f T n x + C ^ 2 / (6 * κ) * B.acc n x + (18 * k + C / ℓ) * L.room n x.2.1

variable [IsMarkovKernel T] (B : Tally c f L) {u : Full S Z → ℝ} (hu : Fee c L u) (mf : Measurable f) (hf : Loyal c f L) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)

include hu mf hC in
lemma run_int (n : ℕ) (x : Full S Z) : Integrable (fun y => run τ M H u f T n (next τ M H x (f x) y)) (T (x.1, f x)) := by
  obtain ⟨m, b⟩ := run_mem (τ := τ) (M := M) (H := H) hu.meas hu.mem mf T hC.le n
  have h : Measurable fun y => run τ M H u f T n (next τ M H x (f x) y) := m.comp (next_meas' x (f x))
  exact bdd_int h fun y => by rw [abs_of_nonneg (b _).1]; exact (b _).2

include L in
lemma room_int (n : ℕ) (x : Full S Z) : Integrable (fun y => L.room n (next τ M H x (f x) y).2.1) (T (x.1, f x)) := by
  have h : Measurable fun y => L.room n (next τ M H x (f x) y).2.1 := (L.room_meas n).comp (next_meas' (τ := τ) (M := M) (H := H) x (f x)).snd.fst
  refine bdd_int h (B := L.room (n + 1) x.2.1) fun y => ?_
  rw [abs_of_nonneg (L.room_nonneg _ _), next_live]
  have := L.room_step n x.2.1 x.1 (f x) y; have := L.gain_nonneg x.2.1 x.1 (f x); linarith

include hu mf hC in
lemma purse_int (n : ℕ) (x : Full S Z) : Integrable (fun y => purse u B n (next τ M H x (f x) y)) (T (x.1, f x)) :=
  ((run_int hu mf hC n x).add ((B.int n x).const_mul _)).add ((room_int (L := L) n x).const_mul _)

include hu mf hC hκ hk hℓ in
/-- One step of life takes from the purse its pay, the critic's error, the memory's error if an episode starts, and what was learned. -/
lemma purse_step (n : ℕ) (x : Full S Z) :
    ∫ y, (τ.pay x.1 (f x) y + purse u B n (next τ M H x (f x) y)) ∂(T (x.1, f x)) + u x
      + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0) + (18 * k + C / ℓ) * L.gain x.2.1 x.1 (f x) ≤ purse u B (n + 1) x := by
  have lam0 : 0 ≤ 18 * k + C / ℓ := by positivity
  have ip := pay_int (τ := τ) (T := T) x.1 (f x)
  have i3 : Integrable (fun y => τ.pay x.1 (f x) y + u x + run τ M H u f T n (next τ M H x (f x) y)) (T (x.1, f x)) :=
    (ip.add (integrable_const _)).add (run_int hu mf hC n x)
  have i4 : Integrable (fun y => C ^ 2 / (6 * κ) * B.acc n (next τ M H x (f x) y)) (T (x.1, f x)) := (B.int n x).const_mul _
  have i34 : Integrable (fun y => (τ.pay x.1 (f x) y + u x + run τ M H u f T n (next τ M H x (f x) y))
      + C ^ 2 / (6 * κ) * B.acc n (next τ M H x (f x) y)) (T (x.1, f x)) := i3.add i4
  have key : ∫ y, (τ.pay x.1 (f x) y + purse u B n (next τ M H x (f x) y)) ∂(T (x.1, f x)) ≤
      ∫ y, ((τ.pay x.1 (f x) y + u x + run τ M H u f T n (next τ M H x (f x) y)) + C ^ 2 / (6 * κ) * B.acc n (next τ M H x (f x) y)
        + (-u x + (18 * k + C / ℓ) * (L.room (n + 1) x.2.1 - L.gain x.2.1 x.1 (f x)))) ∂(T (x.1, f x)) := by
    refine integral_mono (ip.add (purse_int B hu mf hC n x)) (i34.add (integrable_const _)) fun y => ?_
    have := mul_le_mul_of_nonneg_left (le_sub_iff_add_le.2 (L.room_step n x.2.1 x.1 (f x) y)) lam0
    dsimp only; unfold purse; rw [next_live]; linarith
  rw [integral_add i34 (integrable_const _), integral_add i3 i4, integral_const_mul] at key
  have h2 := mul_le_mul_of_nonneg_left (B.step n x) (show 0 ≤ C ^ 2 / (6 * κ) by positivity)
  have e2 : run τ M H u f T (n + 1) x = ∫ y, (τ.pay x.1 (f x) y + u x + run τ M H u f T n (next τ M H x (f x) y)) ∂(T (x.1, f x)) := rfl
  have e3 : purse u B (n + 1) x = run τ M H u f T (n + 1) x + C ^ 2 / (6 * κ) * B.acc (n + 1) x + (18 * k + C / ℓ) * L.room (n + 1) x.2.1 := rfl
  simp only [integral_const, probReal_univ, one_smul] at key
  rw [e3, e2]; linarith

variable {b : ℝ}

/-- With `q` whole episodes to come after this one, the purse holds at least `q` times `b`. -/
def Holds (u : Full S Z → ℝ) (B : Tally c f L) (b : ℝ) (q : ℕ) : Prop := ∀ x, Fresh H s0 x → q * b ≤ purse u B (q * H) x

include hu mf hC hκ hk hℓ in
/-- Whatever happens in the rest of an episode, the episodes after it are still paid for. -/
lemma purse_floor {q : ℕ} (hq : Holds (H := H) (s0 := s0) u B b q) : ∀ j x, x.2.2.2 = j + 1 → E.on (j + 1) x.1 →
    q * b + (j + 1 : ℕ) * c.under x.2.2.1 + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      + (18 * k + C / ℓ) * L.gain x.2.1 x.1 (f x) ≤ purse u B (q * H + (j + 1)) x := by
  intro j
  induction j with
  | zero =>
    intro x hx hs
    refine le_trans ?_ (purse_step B hu mf hC hκ hk hℓ (q * H) x)
    have h1 : q * b ≤ ∫ y, (τ.pay x.1 (f x) y + purse u B (q * H) (next τ M H x (f x) y)) ∂(T (x.1, f x)) := by
      have := integral_mono (integrable_const (q * b)) ((pay_int x.1 (f x)).add (purse_int B hu mf hC (q * H) x)) fun y =>
        (hq _ (next_last E hx hs (f x) y)).trans (le_add_of_nonneg_left (τ.pay_nonneg _ _ _))
      simpa using this
    have h2 := hu.under x
    push_cast; linarith
  | succ j ih =>
    intro x hx hs
    refine le_trans ?_ (purse_step B hu mf hC hκ hk hℓ (q * H + (j + 1)) x)
    have h1 : q * b + (j + 1 : ℕ) * c.under x.2.2.1 ≤
        ∫ y, (τ.pay x.1 (f x) y + purse u B (q * H + (j + 1)) (next τ M H x (f x) y)) ∂(T (x.1, f x)) := by
      have := integral_mono (integrable_const (q * b + (j + 1 : ℕ) * c.under x.2.2.1))
        ((pay_int x.1 (f x)).add (purse_int B hu mf hC (q * H + (j + 1)) x)) fun y => by
          have h := ih (next τ M H x (f x) y) (by rw [next_more hx]) (by rw [next_more hx]; exact E.step _ y hs)
          have a0 : 0 ≤ C ^ 2 / (6 * κ) * (if (next τ M H x (f x) y).2.2.2 = H then L.e (next τ M H x (f x) y).2.1 else 0) :=
            mul_nonneg (by positivity) (by split_ifs; exacts [(L.e_pos _).le, le_rfl])
          have a1 := mul_nonneg (show 0 ≤ 18 * k + C / ℓ by positivity)
            (L.gain_nonneg (next τ M H x (f x) y).2.1 (next τ M H x (f x) y).1 (f (next τ M H x (f x) y)))
          have a2 := τ.pay_nonneg x.1 (f x) y
          have a3 : (next τ M H x (f x) y).2.2.1 = x.2.2.1 := by rw [next_more hx]
          rw [a3] at h
          simp only [Pi.add_apply]; linarith
      simpa using this
    have h2 := hu.under x
    push_cast at h1 ⊢; linarith

include hu mf hf hC hκ hk hℓ in
/-- One step of `claim`: what is known of the next state, for every outcome, gives the claim here. -/
lemma claim_step {q : ℕ} (hq : Holds (H := H) (s0 := s0) u B b q) {z : Z} {η : ℝ} (hη : η = L.e z / (6 * κ)) (hηC : η * C ≤ 1) {j : ℕ} {x : Full S Z}
    {R : ℝ} (hx : x.2.2.2 = j + 1) (hs : E.on (j + 1) x.1) (hz : x.2.2.1 = z) (ho : L.Older z x.2.1) (hR : 0 ≤ R)
    (hRC : R + E.cap (j + 1) x.1 ≤ C)
    (hn : L.spent z x.2.1 + L.gain x.2.1 x.1 (f x) < ℓ → ∀ y,
      bent η C (R + (τ.pay x.1 (f x) y + c.V z j (τ.move x.1 (f x) y))) + j * c.under z + q * b
        ≤ R + τ.pay x.1 (f x) y + η * C ^ 2 / 4 + purse u B (q * H + j) (next τ M H x (f x) y)
          + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (f x))) :
    bent η C (R + c.V z (j + 1) x.1) + (j + 1 : ℕ) * c.under z + q * b
        + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + purse u B (q * H + (j + 1)) x + C / ℓ * L.spent z x.2.1 := by
  have ez := L.e_pos z
  have η0 : 0 < η := by rw [hη]; positivity
  have V0 := c.V_nonneg z (j + 1) x.1
  have V1 := c.V_cap z hs
  have k0 := L.gain_nonneg x.2.1 x.1 (f x)
  by_cases hg : L.spent z x.2.1 + L.gain x.2.1 x.1 (f x) < ℓ
  · have ha : f x = c.act z j x.1 := by rw [hf x (by rw [hz]; linarith)]; unfold Claims.play; rw [hz, hx]; rfl
    set a := f x with hadef
    set P := M.guess (z, (x.1, a))
    let F : Y → ℝ := fun y => R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))
    have mg : Measurable fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := (pay_meas' _ _).add ((V_meas' c z j).comp (move_meas' _ _))
    have mF : Measurable F := mg.const_add R
    have g0 : ∀ y, 0 ≤ τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg hR (g0 y)
    have F1 : ∀ y, F y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs
      change R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ≤ C; linarith
    have ig : Integrable (fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) P := bdd_int mg (B := C) fun y => by
      rw [abs_of_nonneg (g0 y)]; have := F1 y; change R + (_ + _) ≤ C at this; linarith
    have eF : ∫ y, F y ∂P = R + ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P := by
      simp only [F]; rw [integral_add (integrable_const _) ig]; simp
    have ov : c.V z (j + 1) x.1 ≤ ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P + M.bonus z x.1 a + c.over z j x.1 := by
      have : c.V z (j + 1) x.1 - target τ M c.V z j x.1 (c.act z j x.1) ≤ c.over z j x.1 := le_max_right _ _
      rw [← ha] at this; unfold target at this; linarith
    have o0 := (over_mem c hC.le z j x.1).1
    have b0 := M.bonus_nonneg z x.1 a
    have m1 := mean_mem' (μ := P) mF F0 F1
    have s1 := bent_mono η0.le hηC (add_nonneg hR V0) (by linarith) m1.1 m1.2 (d := M.bonus z x.1 a + c.over z j x.1) (add_nonneg b0 o0)
      (by rw [eF]; linarith)
    have s2 := bent_swap (L.stand z x.1 a) η0 hηC mF F0 F1
    have ip := pay_int (τ := τ) (T := T) x.1 a
    have iS : Integrable (fun y => τ.pay x.1 a y + purse u B (q * H + j) (next τ M H x a y)) (T (x.1, a)) := ip.add (purse_int B hu mf hC _ x)
    have mb : Measurable fun y => bent η C (F y) := mF.add (((mF.sub_const _).pow_const 2).const_mul η)
    have ib : Integrable (fun y => bent η C (F y)) (T (x.1, a)) := bdd_int mb (B := C + η * C ^ 2 / 4) fun y => by
      rw [abs_of_nonneg ((F0 y).trans (le_bent η0.le _))]
      exact (bent_le η0.le (F0 y) (F1 y)).trans (by linarith [F1 y])
    have s3 : ∫ y, bent η C (F y) ∂(T (x.1, a)) ≤ ∫ y, (τ.pay x.1 a y + purse u B (q * H + j) (next τ M H x a y)) ∂(T (x.1, a))
        + (R + η * C ^ 2 / 4 + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 a) - j * c.under z - q * b) := by
      have := integral_mono ib (iS.add (integrable_const (R + η * C ^ 2 / 4 + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 a)
        - j * c.under z - q * b))) fun y => by
          have := hn hg y
          change bent η C (R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))) ≤ _
          simp only [Pi.add_apply]; linarith
      refine this.trans (le_of_eq ?_)
      rw [integral_add' iS (integrable_const _)]; simp
    have s4 := purse_step B hu mf hC hκ hk hℓ (q * H + j) x
    have s5 := L.price x.1 a ho hg
    have s6 : 8 / (3 * η) * L.K z x.1 a ≤ 16 * M.bonus z x.1 a := by
      have h1 := L.cost z x.1 a
      have h2 : 8 / (3 * η) = 16 * κ / L.e z := by rw [hη]; field_simp; norm_num
      rw [h2, div_mul_eq_mul_div, div_le_iff₀ ez]; linarith
    have er : 2 * c.over z j x.1 + c.under z ≤ u x := by
      have h := hu.err x (by rw [hz]; linarith)
      unfold Claims.err at h; rw [hz, hx] at h; exact h
    rw [← hadef] at s4
    have e1 : (q * H + (j + 1)) = q * H + j + 1 := by ring
    rw [e1]
    have e2 : (18 * k + C / ℓ) * L.gain x.2.1 x.1 a = 18 * (k * L.gain x.2.1 x.1 a) + C / ℓ * L.gain x.2.1 x.1 a := by ring
    rw [e2] at s4
    push_cast; linarith
  · have h1 := bent_le (C := C) η0.le (add_nonneg hR V0) (by linarith)
    have h2 := purse_floor B hu mf hC hκ hk hℓ hq j x hx hs
    have h3 : C ≤ C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (f x)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
    have h4 := c.V_le z (j + 1) x.1
    have h5 := mul_nonneg hk k0
    rw [hz] at h2
    linarith

include hu mf hf hC hκ hk hℓ in
/-- **Inside an episode.** What the critic claims is paid out, or drawn from the purse, as long as the episode's first memory is not too old. When it
is, the claim is written off, at most `C`, `spent` pays for that, and what the agent does next is free. -/
lemma claim {q : ℕ} (hq : Holds (H := H) (s0 := s0) u B b q) {z : Z} {η : ℝ} (hη : η = L.e z / (6 * κ)) (hηC : η * C ≤ 1) : ∀ j x R,
    x.2.2.2 = j + 1 → E.on (j + 1) x.1 → x.2.2.1 = z → L.Older z x.2.1 → 0 ≤ L.spent z x.2.1 →
    0 ≤ R → R + E.cap (j + 1) x.1 ≤ C →
    bent η C (R + c.V z (j + 1) x.1) + (j + 1 : ℕ) * c.under z + q * b
        + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + purse u B (q * H + (j + 1)) x + C / ℓ * L.spent z x.2.1 := by
  have η0 : 0 < η := by rw [hη]; exact div_pos (L.e_pos z) (by positivity)
  intro j
  induction j with
  | zero =>
    intro x R hx hs hz ho hs0 hR hRC
    refine claim_step B hu mf hf hC hκ hk hℓ hq hη hηC hx hs hz ho hR hRC fun _ y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hx hs (f x) y)
    have h2 := E.cap_step (f x) y hs
    have h3 := E.cap_nonneg 0 (τ.move x.1 (f x) y)
    have h4 := τ.pay_nonneg x.1 (f x) y
    have h5 := bent_le (C := C) η0.le (add_nonneg hR h4) (by linarith)
    have h6 : 0 ≤ C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (f x)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    rw [c.V_zero, add_zero, Nat.cast_zero, zero_mul, add_zero, add_zero]; linarith
  | succ j ih =>
    intro x R hx hs hz ho hs0 hR hRC
    refine claim_step B hu mf hf hC hκ hk hℓ hq hη hηC hx hs hz ho hR hRC fun _ y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hx (f x) y
    have h1 := ih (next τ M H x (f x) y) (R + τ.pay x.1 (f x) y) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
      (add_nonneg hR (τ.pay_nonneg _ _ _)) (by rw [en]; have := E.cap_step (f x) y hs; dsimp only; linarith)
    have a0 : 0 ≤ C ^ 2 / (6 * κ) * (if (next τ M H x (f x) y).2.2.2 = H then L.e (next τ M H x (f x) y).2.1 else 0) :=
      mul_nonneg (by positivity) (by split_ifs; exacts [(L.e_pos _).le, le_rfl])
    have e1 : (next τ M H x (f x) y).1 = τ.move x.1 (f x) y := by rw [en]
    rw [next_live, L.spent_step, e1] at h1
    rw [← add_assoc R]
    rw [next_live] at a0
    linarith

include hu mf hf hC hκ hk hℓ in
/-- **Episode by episode.** Any `b` that the critic claims at every start, up to its charge and the memory's error, is earned.
Each episode costs `C² e / (6 κ)`, critic errors, and what it teaches. -/
theorem holds (hH : 0 < H) (hbC : b ≤ C) (hopt : ∀ z, b ≤ c.V z H s0 + H * c.under z + L.e z / κ * (C ^ 2 / 8)) (q : ℕ) : Holds (H := H) (s0 := s0) u B b q := by
  induction q with
  | zero =>
    intro x _
    rw [Nat.cast_zero, zero_mul, Nat.zero_mul]
    unfold purse
    exact add_nonneg (add_nonneg le_rfl (mul_nonneg (by positivity) (B.nonneg _ _))) (mul_nonneg (by positivity) (L.room_nonneg _ _))
  | succ q ih =>
    intro x hx
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hx
    have hV : ∀ z, c.V z (j + 1) x.1 = c.V z (j + 1) s0 := fun z => by rw [h1]
    have ez := L.e_pos x.2.1
    have on : E.on (j + 1) x.1 := h1 ▸ E.start
    set η := L.e x.2.1 / (6 * κ) with hη
    have ea : C ^ 2 / (6 * κ) * L.e x.2.1 = η * C ^ 2 := by rw [hη]; ring
    have en : (q + 1) * (j + 1) = q * (j + 1) + (j + 1) := by ring
    rw [en]
    rcases le_or_gt (η * C) 1 with hc | hc
    · have g := claim B hu mf hf hC hκ hk hℓ ih hη hc j x 0 h3 on h2 (L.older_refl _) (L.spent_self _).ge le_rfl
        (by rw [zero_add]; exact E.cap_le on)
      have o := hopt x.2.1
      have b := le_bent (η := η) (C := C) (by rw [hη]; positivity) (0 + c.V x.2.1 (j + 1) x.1)
      rw [ite_eq_left h3, L.spent_self, ea] at g
      have e2 : L.e x.2.1 / κ * (C ^ 2 / 8) = 3 / 4 * (η * C ^ 2) := by rw [hη]; field_simp; ring
      rw [e2, ← hV] at o
      push_cast at g o ⊢; linarith
    · have fl := purse_floor B hu mf hC hκ hk hℓ ih j x h3 on
      rw [ite_eq_left h3, ea] at fl
      have b2 : C ≤ η * C ^ 2 := by nlinarith
      have b3 := c.under_nonneg x.2.2.1
      have b4 := mul_nonneg (show 0 ≤ 18 * k + C / ℓ by positivity) (L.gain_nonneg x.2.1 x.1 (f x))
      have b5 : 0 ≤ ((j + 1 : ℕ) : ℝ) * c.under x.2.2.1 := mul_nonneg (Nat.cast_nonneg _) b3
      push_cast at fl b5 ⊢; linarith

end Life

section Real

variable {T : Kernel (S × A) Y} [IsMarkovKernel T]

/-- What the agent earns, plus the fee where the agent goes, is the total `run`. -/
lemma run_eq {u : Full S Z → ℝ} (mu : Measurable u) (u1 : ∀ x, 0 ≤ u x ∧ u x ≤ 3 * C) {f : Full S Z → A} (mf : Measurable f) (hC : 0 ≤ C) (x0 : Full S Z) (n : ℕ) :
    run τ M H u f T n x0 = (real τ T).ret x0.1 (agent f mf x0 τ M H) Prod.fst 1 n
      + ∑ j ∈ Finset.range n, ∫ h, u (after τ M H x0 j h) ∂((real τ T).law x0.1 (agent f mf x0 τ M H) j) := by
  have t0 : 0 ≤ τ.top := top_nonneg τ T (x0.1, f x0)
  have hW := flat_envelope (self τ M H T) (b := τ.top + 3 * C) (by linarith) fun x a => seen_top (T := T) (x.1, a) (by linarith)
  have sm := fun n => run_mem (τ := τ) (M := M) (H := H) mu u1 mf T hC n
  have hr : Measurable (Prod.fst : ℝ × Y → ℝ) := measurable_fst
  have h := Env.value_sub_ret (N := n) (x0 := x0) hW one_pos hr ENNReal.ofReal_ne_top (fun n => (sm n).1) (fun n x => by
    rw [Real.eNorm_of_nonneg ((sm n).2 x).1]; exact ENNReal.ofReal_le_ofReal ((sm n).2 x).2) (fun _ => rfl) (agent f mf x0 τ M H)
  rw [h]
  have er : (self τ M H T).ret x0 (agent f mf x0 τ M H) Prod.fst 1 n = (real τ T).ret x0.1 (agent f mf x0 τ M H) Prod.fst 1 n := by
    unfold Env.ret; rw [self_law]
  rw [er]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hπ : (agent f mf x0 τ M H).act j = Kernel.deterministic (fun h => f ((self τ M H T).state x0 j h))
      (mf.comp ((self τ M H T).measurable_state x0 j)) := by
    simp only [agent, Policy.det, self_state]
  have mB := Env.measurable_backup (E := self τ M H T) (γ := 1) hr (sm (n - 1 - j)).1
  rw [Env.integral_visit_det (E := self τ M H T) (x0 := x0) mf hπ (F := fun x a => run τ M H u f T (n - 1 - j + 1) x
    - (self τ M H T).backup Prod.fst 1 (run τ M H u f T (n - 1 - j)) x a) (((sm _).1.comp measurable_fst).sub mB), self_law]
  simp only [self_state, NNReal.coe_one, one_pow, one_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  set x := after τ M H x0 j h
  have e1 : (self τ M H T).backup Prod.fst 1 (run τ M H u f T (n - 1 - j)) x (f x) =
      ∫ y, (τ.pay x.1 (f x) y + run τ M H u f T (n - 1 - j) (next τ M H x (f x) y)) ∂(T (x.1, f x)) := by
    have := seen_integral τ T (x.1, f x) (F := fun o => o.1 + ((1 : ℝ≥0) : ℝ) * run τ M H u f T (n - 1 - j) (next τ M H x (f x) o.2))
      (measurable_fst.add (((sm _).1.comp ((next_meas' x (f x)).comp measurable_snd)).const_mul _))
    simp only [NNReal.coe_one, one_mul] at this
    rw [← this]
    unfold Env.backup; simp only [NNReal.coe_one, one_mul]; rfl
  have ip := pay_int (τ := τ) (T := T) x.1 (f x)
  have i1 : Integrable (fun y => run τ M H u f T (n - 1 - j) (next τ M H x (f x) y)) (T (x.1, f x)) := by
    have m1 : Measurable fun y => run τ M H u f T (n - 1 - j) (next τ M H x (f x) y) := (sm _).1.comp (next_meas' x (f x))
    exact bdd_int m1 fun y => by rw [abs_of_nonneg ((sm _).2 _).1]; exact ((sm _).2 _).2
  dsimp only
  rw [e1]
  change ∫ y, (τ.pay x.1 (f x) y + u x + run τ M H u f T (n - 1 - j) (next τ M H x (f x) y)) ∂(T (x.1, f x)) - _ = _
  have i2 : Integrable (fun y => τ.pay x.1 (f x) y + u x) (T (x.1, f x)) := ip.add (integrable_const _)
  rw [integral_add i2 i1, integral_add ip (integrable_const _), integral_add ip i1]
  simp only [integral_const, probReal_univ, one_smul]
  ring

variable [Finite A] [Nonempty A]

/-- **Loss in one world, for claims that may be wrong anywhere**, against any `b` per episode that the critic claims at every start up to its
charge and the memory's error. `acc` bounds the errors the memory has at the starts of the episodes, `room` what there is to learn. The last
term is the fee at the states the agent itself visits. -/
theorem loyal_loss {κ k ℓ : ℝ} {c : Claims τ M E} {f : Full S Z → A} (mf : Measurable f) {L : Ledger M T κ k ℓ}
    {u : Full S Z → ℝ} (hu : Fee c L u) (hf : Loyal c f L) (B : Tally c f L) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)
    (hH : 0 < H) {b : ℝ} (hbC : b ≤ C) (hopt : ∀ z, b ≤ c.V z H s0 + H * c.under z + L.e z / κ * (C ^ 2 / 8)) (z0 : Z) (N : ℕ) :
    N * b - (real τ T).ret s0 (agent f mf (s0, z0, z0, H) τ M H) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * B.acc (N * H) (s0, z0, z0, H) + (18 * k + C / ℓ) * L.room (N * H) z0
        + ∑ j ∈ Finset.range (N * H), ∫ h, u (after τ M H (s0, z0, z0, H) j h) ∂((real τ T).law s0 (agent f mf (s0, z0, z0, H) τ M H) j) := by
  have h1 := holds B hu mf hf hC hκ hk hℓ hH hbC hopt N (s0, z0, z0, H) ⟨rfl, rfl, rfl⟩
  unfold purse at h1
  rw [run_eq hu.meas hu.mem mf hC.le (s0, z0, z0, H)] at h1
  dsimp only at h1; linarith

end Real

end General

/-! ### 2. The KDA memory in one linear world -/

section KDA

open Bamdp.Gaussian Bamdp.Frozen Bamdp.Value

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

/-- `log det P` of the memory `z` less that of `z'`: twice what has been learned in between, per output, in nats. -/
noncomputable def drop (z z' : Bel k m Λ) : ℝ := Real.log z.1.1.1.det - Real.log z'.1.1.1.det

lemma drop_meas : Measurable fun p : Bel k m Λ × Bel k m Λ => drop p.1 p.2 := by
  have hP : Measurable fun z : Bel k m Λ => z.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
  exact ((meas_det hP).log.comp measurable_fst).sub ((meas_det hP).log.comp measurable_snd)

/-- The fee for critic errors: `Claims.err` of the critic of the episode's first memory until `log det P` has fallen by `ℓ` in the episode, and only
its `under`, what it claimed too little, after that. -/
noncomputable def fee {hκ : 0 ≤ κ} (ℓ : ℝ) (c : Claims τ (kdaMemo G κ hκ Q) E) (x : Full S (Bel k m Λ)) : ℝ :=
  if drop x.2.2.1 x.2.1 < ℓ then c.err x else c.under x.2.2.1

/-- The fee at the states where the agent `f` goes, over `n` steps in the world `W`. -/
noncomputable def lost (W : m → k → ℝ) {hκ : 0 ≤ κ} (ℓ : ℝ) (c : Claims τ (kdaMemo G κ hκ Q) E) (f : Full S (Bel k m Λ) → A) (mf : Measurable f)
    (x0 : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, fee ℓ c (after τ (kdaMemo G κ hκ Q) H x0 j h)
    ∂((real τ (world G W)).law x0.1 (agent f mf x0 τ (kdaMemo G κ hκ Q) H) j)

/-- `f` does what the critic says of the memory the episode began with, until `log det P` has fallen by `ℓ` since. After that it may do anything, and
its choice may use everything it has written down. -/
def Sticks {hκ : 0 ≤ κ} (ℓ : ℝ) (c : Claims τ (kdaMemo G κ hκ Q) E) (f : Full S (Bel k m Λ) → A) : Prop :=
  ∀ x, drop x.2.2.1 x.2.1 < ℓ → f x = c.play x

lemma fee_ok (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 ≤ C) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) {e : Bel k m Λ → ℝ}
    (he : Pays G W e) {ω : ℝ} (hω : 0 < ω) (c : Claims τ (kdaMemo G κ hκ.le Q) E) : Fee c (ledger hκ hℓ hL hL0 Q W he hω) (fee ℓ c) where
  meas := Measurable.ite (measurableSet_lt (drop_meas.comp (measurable_snd.snd.fst.prodMk measurable_snd.fst)) measurable_const) (err_meas c)
    (c.under_meas.comp measurable_snd.snd.fst)
  under x := by
    unfold fee; split_ifs
    · exact le_add_of_nonneg_left (mul_nonneg zero_le_two (over_mem c hC _ _ _).1)
    · exact le_rfl
  le x := by
    unfold fee; split_ifs
    · exact (err_mem c hC x).2
    · have := c.under_le x.2.2.1; linarith
  err x hx := by
    have : drop x.2.2.1 x.2.1 < ℓ := hx
    unfold fee; rw [ite_eq_left this]

noncomputable def tally (hκ : 0 < κ) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) {e : Bel k m Λ → ℝ}
    (he : Pays G W e) {g : ℝ} (hg : 0 ≤ g) (hw : Grows G κ hκ.le Q W e g) {ω : ℝ} (hω : 0 < ω)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) (f : Full S (Bel k m Λ) → A) : Tally c f (ledger hκ hℓ hL hL0 Q W he hω) where
  acc n x := starts H n x.2.2.2 * (e x.2.1 + ω + g * room G.v L n x.2.1.1.1.1)
  nonneg n x := by
    have h1 := he.1 x.2.1
    have h2 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 n
    positivity
  int n x := by
    simp only [next_live, next_clock]
    have h1 := (hw x.2.1 x.1 (f x)).1
    exact (((h1.add (integrable_const _)).add
      (integrable_const (g * room G.v L n (Belief.stepP G.v (G.φ x.1 (f x)) x.2.1.1.1.1)))).const_mul _)
  step n x := by
    simp only [next_live, next_clock]
    have h1 := hw x.2.1 x.1 (f x)
    have h2 := room_step (φ := G.φ x.1 (f x)) G.v_pos (hL x.1 (f x)) x.2.1.1.1.2 n
    set c' := if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1
    have e1 : ∀ y, e ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (f x) y) + ω
        + g * room G.v L n ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (f x) y).1.1.1 =
        e ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (f x) y)
          + (ω + g * room G.v L n (Belief.stepP G.v (G.φ x.1 (f x)) x.2.1.1.1.1)) := fun y => add_assoc _ _ _
    simp only [e1]
    rw [integral_const_mul, integral_add h1.1 (integrable_const _)]
    simp only [integral_const, probReal_univ, one_smul]
    have s1 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n c' := by rw [starts]; push_cast; rfl
    rw [s1, add_mul]
    have r1 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 (n + 1)
    refine add_le_add ?_ (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
    · change (if x.2.2.2 = H then e x.2.1 + ω else 0) ≤ _
      split_ifs
      · rw [one_mul]; exact le_add_of_nonneg_right (mul_nonneg hg r1)
      · rw [zero_mul]
    · have h3 := mul_le_mul_of_nonneg_left h2 hg
      have h4 := h1.2
      change _ ≤ e x.2.1 + _ * Real.log (1 + G.φ x.1 (f x) ⬝ᵥ x.2.1.1.1.1 *ᵥ G.φ x.1 (f x) / G.v) at h4
      linarith

variable [Finite A] [Nonempty A]

/-- `loyal_loss` for the KDA memory and any score. -/
theorem score_sticks (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c f) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {e : Bel k m Λ → ℝ} (he : Pays G W e) {g : ℝ} (hg : 0 ≤ g)
    (hw : Grows G κ hκ.le Q W e g) {b : ℝ} (hbC : b ≤ C) (hopt : ∀ ω > 0, ∀ z, b ≤ c.V z H s0 + H * c.under z + (e z + ω) / κ * (C ^ 2 / 8)) :
    N * b - (real τ (world G W)).ret s0 (agent f mf (s0, z0, z0, H) τ (kdaMemo G κ hκ.le Q) H) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (e z0 + g * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + lost W ℓ c f mf (s0, z0, z0, H) (N * H) := by
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  have h := loyal_loss mf (L := ledger hκ hℓ hL hL0 Q W he hω)
    (fee_ok hκ hℓ hC.le hL hL0 W he hω c) hf (tally hκ hℓ hL hL0 W he hg hw hω c f) hC hκ
    (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH hbC (hopt _ hω) z0 N
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * (starts H (N * H) H * (e z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + g * room G.v L (N * H) z0.1.1.1))
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + lost W ℓ c f mf (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e1 : C ^ 2 / (6 * κ) * (N * (e z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + g * room G.v L (N * H) z0.1.1.1)) =
      C ^ 2 / (6 * κ) * (N * (e z0 + g * room G.v L (N * H) z0.1.1.1)) + δ * (N / (N + 1)) := by field_simp; ring
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [e1]; linarith

/-- **One world, learning inside an episode.** `value_rate`, word for word, for every agent `f` that sticks to the frozen critic until `log det P` has
fallen by `ℓ` within the episode: it may refreeze then, or plan anew at every step. -/
theorem sticks_rate [Nonempty m] {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c.toClaims f) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0
        (agent f mf (s0, z0, z0, H) τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) H) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + lost W ℓ c.toClaims f mf (s0, z0, z0, H) (N * H) := by
  have hκ := scale_pos hC hℓ hβ hJ hN
  obtain ⟨F⟩ := exists_fan m hs hs1
  have hq : 0 < 1 - s ^ 2 := by nlinarith
  have hc : 0 < (s / (1 + s)) ^ Fintype.card m := by positivity
  have hc1 : (s / (1 + s)) ^ Fintype.card m ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one (by linarith)).2 (by linarith))
  have pays : Pays G W (gauge F 1 W : Bel k m Λ → ℝ) := gauge_pays F one_pos hq hc hc1 W
  have h := score_sticks hκ hℓ hC hH hL0 hL c.toClaims mf hf z0 N W pays (one_div_nonneg.2 hq.le) (fun z s a => gauge_write F hq hκ.le W z s a)
    ((best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start))
    fun ω hω z => optimism (T := world G W) c hC (z := z) (div_pos ((ledger hκ hℓ hL hL0 Q W pays hω).e_pos z) hκ)
      ((ledger hκ hℓ hL hL0 Q W pays hω).stand z) (cost_form _ hκ z)
  have g0 := gauge_le F one_pos hq W z0 (fun u hu => look_le_far W z0 hu)
  rw [div_one, toll_eq s] at g0
  have h2 := h.trans (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (one_div_nonneg.2 hq.le) ((add_le_add_left g0 _).trans hW)) _)
  linarith [ret_le_episodes (T := world G W) E N π]

/-- The same with the price of `BamdpFrozen`, smaller when an outcome is one number. -/
theorem sticks_rate_off [Nonempty m] {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c.toClaims f) (W : m → k → ℝ) (hW : off W z0 + Fintype.card m * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0
        (agent f mf (s0, z0, z0, H) τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) H) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + lost W ℓ c.toClaims f mf (s0, z0, z0, H) (N * H) := by
  have hκ := scale_pos hC hℓ hβ hJ hN
  have pays : Pays G W (off W : Bel k m Λ → ℝ) := ⟨fun z => apart_nonneg z.1.1.2 _ _, fun z s a =>
    (swapCost_le G.v_pos z.1.1.2 (G.φ s a) W (mean z)).trans (le_of_eq rfl)⟩
  have h := score_sticks hκ hℓ hC hH hL0 hL c.toClaims mf hf z0 N W pays (Nat.cast_nonneg (Fintype.card m)) (fun z s a => off_write Q hκ.le W z s a)
    ((best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start))
    fun ω hω z => optimism (T := world G W) c hC (z := z) (div_pos ((ledger hκ hℓ hL hL0 Q W pays hω).e_pos z) hκ)
      ((ledger hκ hℓ hL hL0 Q W pays hω).stand z) (cost_form _ hκ z)
  have h2 := h.trans (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (Nat.cast_nonneg _) hW) _)
  linarith [ret_le_episodes (T := world G W) E N π]

end KDA

/-! ### 3. The mean over the prior -/

section Mean

open Bamdp.Gaussian Bamdp.Frozen Bamdp.Value

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

variable [Finite A] [Nonempty A]

variable (G Q τ H) in
/-- The score `e` of memory against world at the episode starts among the next `n` steps, summed, in the mean over the agent's life in `W`. -/
noncomputable def strew (e : (m → k → ℝ) × Bel k m Λ → ℝ) (hκ : 0 ≤ κ) (f : Full S (Bel k m Λ) → A) :
    ℕ → (m → k → ℝ) × Full S (Bel k m Λ) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, q => (if q.2.2.2.2 = H then ENNReal.ofReal (e (q.1, q.2.2.1)) else 0)
      + ∫⁻ y, strew e hκ f n (q.1, next τ (kdaMemo G κ hκ Q) H q.2 (f q.2) y) ∂((model G).likK (q.1, (q.2.1, f q.2)))

variable {e : (m → k → ℝ) × Bel k m Λ → ℝ} (he : Measurable e) (hκ : 0 ≤ κ) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)

include mf in
lemma strew_next (n : ℕ) (h : Measurable (strew G τ H Q e hκ f n)) : Measurable fun r : ((m → k → ℝ) × Full S (Bel k m Λ)) × (m → ℝ) =>
    strew G τ H Q e hκ f n (r.1.1, next τ (kdaMemo G κ hκ Q) H r.1.2 (f r.1.2) r.2) :=
  h.comp (measurable_fst.fst.prodMk ((next_meas H).comp ((measurable_fst.snd.prodMk (mf.comp measurable_fst.snd)).prodMk measurable_snd)))

include he mf in
lemma strew_meas (n : ℕ) : Measurable (strew G τ H Q e hκ f n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have g : Measurable fun q : (m → k → ℝ) × Full S (Bel k m Λ) => (q.1, (q.2.1, f q.2)) :=
      measurable_fst.prodMk (measurable_snd.fst.prodMk (mf.comp measurable_snd))
    refine Measurable.add (Measurable.ite (measurable_snd.snd.snd.snd (MeasurableSet.singleton H))
      (he.comp (measurable_fst.prodMk measurable_snd.snd.fst)).ennreal_ofReal measurable_const) ?_
    exact (strew_next hκ mf n ih).lintegral_kernel_prod_right' (κ := (model G).likK.comap _ g)

/-- It is finite in every world, for a score that writes raise by little. -/
lemma strew_le (hκ' : 0 < κ) (c : Claims τ (kdaMemo G κ hκ Q) E) (f : Full S (Bel k m Λ) → A) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L)
    (W : m → k → ℝ) {w : Bel k m Λ → ℝ} (hw : ∀ z, e (W, z) ≤ w z) (he' : Pays G W w) {g : ℝ} (hg : 0 ≤ g) (hG : Grows G κ hκ Q W w g)
    (n : ℕ) (x : Full S (Bel k m Λ)) : strew G τ H Q e hκ f n (W, x) ≤
      ENNReal.ofReal ((tally hκ' one_pos hL hL0 W he' hg hG one_pos c f).acc n x) := by
  set B := tally hκ' one_pos hL hL0 W he' hg hG one_pos c f
  induction n generalizing x with
  | zero => exact bot_le
  | succ n ih =>
    refine le_trans ?_ (ENNReal.ofReal_le_ofReal (B.step n x))
    have i0 : 0 ≤ ∫ y, B.acc n (next τ (kdaMemo G κ hκ Q) H x (f x) y) ∂(world G W (x.1, f x)) := integral_nonneg fun y => B.nonneg _ _
    have t0 : (0 : ℝ) ≤ if x.2.2.2 = H then (ledger hκ' one_pos hL hL0 Q W he' one_pos).e x.2.1 else 0 := by
      split_ifs
      · exact ((ledger hκ' one_pos hL hL0 Q W he' one_pos).e_pos _).le
      · exact le_rfl
    rw [ENNReal.ofReal_add t0 i0]
    refine add_le_add ?_ ?_
    · dsimp only
      split_ifs
      · exact ENNReal.ofReal_le_ofReal ((hw _).trans (le_add_of_nonneg_right zero_le_one))
      · exact bot_le
    · rw [ofReal_integral_eq_lintegral_ofReal (B.int n x) (Filter.Eventually.of_forall fun y => B.nonneg _ _)]
      exact lintegral_mono fun y => ih _

lemma strew_ne_top (hκ' : 0 < κ) (c : Claims τ (kdaMemo G κ hκ Q) E) (f : Full S (Bel k m Λ) → A) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L)
    (W : m → k → ℝ) {w : Bel k m Λ → ℝ} (hw : ∀ z, e (W, z) ≤ w z) (he' : Pays G W w) {g : ℝ} (hg : 0 ≤ g) (hG : Grows G κ hκ Q W w g)
    (n : ℕ) (x : Full S (Bel k m Λ)) : strew G τ H Q e hκ f n (W, x) ≠ ∞ :=
  ne_top_of_le_ne_top ENNReal.ofReal_ne_top (strew_le hκ hκ' c f hL hL0 W hw he' hg hG n x)

include mf in
/-- By Bayes' rule the mean score is bounded by the same number again at every later episode start, whatever the agent does. -/
lemma strew_mean {b : ℝ≥0∞} (he : Measurable e) (hb : ∀ z s, ∫⁻ W, ENNReal.ofReal (e (W, z)) ∂(drawn G z s) ≤ b) (n : ℕ) (x : Full S (Bel k m Λ)) :
    ∫⁻ W, strew G τ H Q e hκ f n (W, x) ∂(drawn G x.2.1 x.1) ≤ starts H n x.2.2.2 * b := by
  induction n generalizing x with
  | zero => simp [strew, starts]
  | succ n ih =>
    have sm := (strew_next (G := G) (τ := τ) (H := H) (Q := Q) hκ mf n (strew_meas he hκ mf n)).comp (f := fun p : (m → k → ℝ) × (m → ℝ) => ((p.1, x), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
    have by' := (model G).bayes_test (x.1, x.2.1.1) (f x) sm
    have hm : Measurable fun W : m → k → ℝ => if x.2.2.2 = H then ENNReal.ofReal (e (W, x.2.1)) else 0 := by
      split_ifs
      · exact (he.comp (f := fun W => (W, x.2.1)) (measurable_id.prodMk measurable_const)).ennreal_ofReal
      · exact measurable_const
    simp only [strew]
    rw [lintegral_add_left hm]
    have h2 : ∫⁻ W, ∫⁻ y, strew G τ H Q e hκ f n (W, next τ (kdaMemo G κ hκ Q) H x (f x) y) ∂((model G).likK (W, (x.1, f x))) ∂(drawn G x.2.1 x.1)
        ≤ starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * b := by
      refine by'.le.trans ?_
      have e : ∀ y, ∫⁻ W, strew G τ H Q e hκ f n (W, next τ (kdaMemo G κ hκ Q) H x (f x) y) ∂((model G).postK ((model G).upd (x.1, x.2.1.1) (f x) y))
          ≤ starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * b := fun y => by
        have h := ih (next τ (kdaMemo G κ hκ Q) H x (f x) y)
        rw [next_clock, next_live, drawn_state _ _ (G.move x.1 (f x) y)] at h
        exact h
      refine (lintegral_mono e).trans ?_
      rw [lintegral_const, measure_univ, mul_one]
    refine (add_le_add_right h2 _).trans ?_
    rw [starts]
    generalize starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) = q
    by_cases h : x.2.2.2 = H
    · simp only [h, ite_true]; push_cast; rw [add_mul, one_mul]; exact add_le_add_left (hb _ _) _
    · simp [h]

/-- **World by world, with a mean over the prior.** In each world the loss is paid for by `X W`, whose mean over worlds drawn from the prior is
at most `N · share k m θ s`; `m k` is replaced by a multiple of `k + m`, with no logarithm of the length of life. The policy compared with may be
the best one for that world. -/
theorem sticks_loss_mean [Nonempty m] (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) (c' : Critic τ (kdaMemo G κ hκ.le Q) E) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c'.toClaims f) (z0 : Bel k m Λ) (N : ℕ) :
    ∃ X : (m → k → ℝ) → ℝ, Integrable X (drawn G z0 s0) ∧ ∫ W, X W ∂(drawn G z0 s0) ≤ N * share k m θ s ∧
      ∀ W, 0 ≤ X W ∧ ∀ π : Policy A (ℝ × (m → ℝ)),
        (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (agent f mf (s0, z0, z0, H) τ (kdaMemo G κ hκ.le Q) H) Prod.fst 1 (N * H) ≤
          C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + lost W ℓ c'.toClaims f mf (s0, z0, z0, H) (N * H) := by
  let c := c'.toClaims
  obtain ⟨F⟩ := exists_fan m hs hs1
  have hq : 0 < 1 - s ^ 2 := by nlinarith
  have r1 : s / (1 + s) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  have hc : 0 < (s / (1 + s)) ^ Fintype.card m := by positivity
  have hc1 : (s / (1 + s)) ^ Fintype.card m ≤ 1 := pow_le_one₀ (by positivity) r1
  have pays : ∀ W, Pays G W (gauge F θ W : Bel k m Λ → ℝ) := gauge_pays F hθ hq hc hc1
  let E0 : (m → k → ℝ) × Bel k m Λ → ℝ := fun p => gauge F θ p.1 p.2
  have mE : Measurable E0 := ((Real.measurable_log.comp (soft_meas F)).add_const _).const_mul _
  have l0 : 0 ≤ Real.log (1 / (s / (1 + s)) ^ Fintype.card m) := Real.log_nonneg ((one_le_div hc).2 hc1)
  have fin : ∀ W n x, strew G τ H Q E0 hκ.le f n (W, x) ≠ ∞ := fun W n x => by
    have a1 : 1 ≤ 1 / (1 - s ^ 2) := (one_le_div hq).2 (by nlinarith)
    set a := 1 / (1 - s ^ 2)
    set b := 2 / θ * Real.log (1 / (s / (1 + s)) ^ Fintype.card m)
    have b0 : 0 ≤ b := by positivity
    have o0 : ∀ z : Bel k m Λ, 0 ≤ off W z := fun z => apart_nonneg z.1.1.2 _ _
    refine strew_ne_top (e := E0) (G := G) (Q := Q) (τ := τ) (H := H) hκ.le hκ c f hL hL0 W (w := fun z => a * (off W z + b)) (fun z => ?_)
      ⟨fun z => mul_nonneg (by linarith) (add_nonneg (o0 z) b0), fun z s a' => ?_⟩ (g := a * Fintype.card m) (by positivity) (fun z s a' => ?_) n x
    · exact gauge_le F hθ hq W z fun u hu => look_le W z hu
    · refine (swapCost_le G.v_pos z.1.1.2 (G.φ s a') W (mean z)).trans ?_
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (width_nonneg G z s a')) (by have := G.v_pos; positivity)
      have : off W z ≤ a * (off W z + b) := (le_add_of_nonneg_right b0).trans (le_mul_of_one_le_left (add_nonneg (o0 z) b0) a1)
      exact this
    · have h := off_write (G := G) Q hκ.le W z s a'
      refine ⟨(h.1.add (integrable_const b)).const_mul a, ?_⟩
      rw [integral_const_mul, integral_add h.1 (integrable_const b)]
      simp only [integral_const, probReal_univ, one_smul]
      have := mul_le_mul_of_nonneg_left h.2 (show 0 ≤ a by linarith)
      linarith
  have share0 : 0 ≤ share k m θ s := by
    have : 0 ≤ Real.log (1 / (1 - θ)) := Real.log_nonneg ((one_le_div (sub_pos.2 h1)).2 (by linarith))
    rw [share, ← toll_eq s]; positivity
  have hmean := strew_mean (e := E0) (G := G) (Q := Q) (τ := τ) (H := H) hκ.le mf mE (fun z s' => gauge_mean (G := G) F hθ h1 hq hc hc1 z s') (N * H) (s0, z0, z0, H)
  dsimp only at hmean
  rw [starts_eq hH, toll_eq s] at hmean
  change _ ≤ (N : ℝ≥0∞) * ENNReal.ofReal (share k m θ s) at hmean
  have mX : Measurable fun W => strew G τ H Q E0 hκ.le f (N * H) (W, (s0, z0, z0, H)) :=
    (strew_meas mE hκ.le mf _).comp (f := fun W => (W, (s0, z0, z0, H))) (measurable_id.prodMk measurable_const)
  have top : (N : ℝ≥0∞) * ENNReal.ofReal (share k m θ s) ≠ ∞ := ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top
  refine ⟨fun W => (strew G τ H Q E0 hκ.le f (N * H) (W, (s0, z0, z0, H))).toReal, integrable_toReal_of_lintegral_ne_top mX.aemeasurable
    (ne_top_of_le_ne_top top hmean), ?_, fun W => ⟨ENNReal.toReal_nonneg, fun π => ?_⟩⟩
  · rw [integral_toReal mX.aemeasurable (Filter.Eventually.of_forall fun W => (fin W _ _).lt_top)]
    refine (ENNReal.toReal_mono top hmean).trans (le_of_eq ?_)
    rw [ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_ofReal share0]
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  set ω := δ * (6 * κ) / (C ^ 2 * (N + 1)) with hωe
  have lik : ∀ n x, ∫⁻ y, strew G τ H Q E0 hκ.le f n (W, next τ (kdaMemo G κ hκ.le Q) H x (f x) y) ∂(world G W (x.1, f x)) ≤
      strew G τ H Q E0 hκ.le f (n + 1) (W, x) := fun n x => le_add_self
  have ms : ∀ n x, Measurable fun y => strew G τ H Q E0 hκ.le f n (W, next τ (kdaMemo G κ hκ.le Q) H x (f x) y) := fun n x =>
    (strew_next (G := G) (τ := τ) (H := H) (Q := Q) hκ.le mf n (strew_meas mE hκ.le mf n)).comp (f := fun y => ((W, x), y)) (measurable_const.prodMk measurable_id)
  let B : Tally c f (ledger hκ hℓ hL hL0 Q W (pays W) hω) :=
    { acc := fun n x => (strew G τ H Q E0 hκ.le f n (W, x)).toReal + starts H n x.2.2.2 * ω
      nonneg := fun n x => add_nonneg ENNReal.toReal_nonneg (by positivity)
      int := fun n x => by
        simp only [next_clock]
        exact (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))).add (integrable_const _)
      step := fun n x => by
        simp only [next_clock]
        rw [integral_add (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))) (integrable_const _),
          integral_const, probReal_univ, one_smul, integral_toReal (ms n x).aemeasurable (Filter.Eventually.of_forall fun y => (fin W _ _).lt_top)]
        have s1 : strew G τ H Q E0 hκ.le f (n + 1) (W, x) = (if x.2.2.2 = H then ENNReal.ofReal (gauge F θ W x.2.1) else 0)
          + ∫⁻ y, strew G τ H Q E0 hκ.le f n (W, next τ (kdaMemo G κ hκ.le Q) H x (f x) y) ∂(world G W (x.1, f x)) := rfl
        have s2 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) := by
          rw [starts]; push_cast; rfl
        rw [s1, s2, ENNReal.toReal_add (by split_ifs <;> simp) (ne_top_of_le_ne_top (fin W _ _) (lik n x))]
        have h1 := (pays W).1 x.2.1
        change (if x.2.2.2 = H then gauge F θ W x.2.1 + ω else 0) + _ ≤ _
        split_ifs
        all_goals first
          | rw [ENNReal.toReal_ofReal h1]; linarith
          | rw [ENNReal.toReal_zero]; linarith }
  have h := loyal_loss (c := c) mf (L := ledger hκ hℓ hL hL0 Q W (pays W) hω)
    (fee_ok hκ hℓ hC.le hL hL0 W (pays W) hω c) hf B hC hκ (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH
    ((best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start))
    (fun z => optimism (T := world G W) c' hC (z := z) (div_pos ((ledger hκ hℓ hL hL0 Q W (pays W) hω).e_pos z) hκ)
      ((ledger hκ hℓ hL hL0 Q W (pays W) hω).stand z) (cost_form _ hκ z)) z0 N
  have hb := ret_le_episodes (T := world G W) E N π
  refine (sub_le_sub_right hb _).trans ?_
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * ((strew G τ H Q E0 hκ.le f (N * H) (W, (s0, z0, z0, H))).toReal + starts H (N * H) H * ω)
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + lost W ℓ c f mf (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e : C ^ 2 / (6 * κ) * (N * ω) = δ * (N / (N + 1)) := by rw [hωe]; field_simp
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [mul_add, e]; linarith

/-- **The mean over the prior, learning inside an episode**, against the best policy of each world, for `κ` tuned with `share k m θ s`, which is known. `D` is
anything below the loss less critic errors; that it is integrable is asked for, not derived. -/
theorem sticks_rate_mean {J s : ℝ} {N : ℕ} [Nonempty m] (hC : 0 < C) (hℓ : 0 < ℓ) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ (share k m θ s) J N) (scale_pos hC hℓ (share_pos hs hs1 hθ h1) hJ hN).le Q) E)
    {f : Full S (Bel k m Λ) → A} (mf : Measurable f) (hf : Sticks ℓ c.toClaims f)
    (π : (m → k → ℝ) → Policy A (ℝ × (m → ℝ))) {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ (real τ (world G W)).ret s0 (π W) Prod.fst 1 (N * H)
      - (real τ (world G W)).ret s0
        (agent f mf (s0, z0, z0, H) τ (kdaMemo G (scale C ℓ (share k m θ s) J N) (scale_pos hC hℓ (share_pos hs hs1 hθ h1) hJ hN).le Q) H)
        Prod.fst 1 (N * H) - lost W ℓ c.toClaims f mf (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ C * (√(12 * slack ℓ * (N * share k m θ s * J)) + J / ℓ) := by
  have hβ := share_pos (k := k) (m := m) hs hs1 hθ h1
  have κ0 := scale_pos hC hℓ hβ hJ hN
  obtain ⟨X, iX, eX, h⟩ := sticks_loss_mean κ0 hℓ hC hH hL0 hL hs hs1 hθ h1 c mf hf z0 N
  have w := slack_pos hℓ
  set κ := scale C ℓ (share k m θ s) J N
  have i2 : Integrable (fun W => C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * J) (drawn G z0 s0) := (iX.const_mul _).add (integrable_const _)
  refine (integral_mono hD i2 fun W => ?_).trans ?_
  · have a := (h W).2 (π W)
    have b := hDle W
    have r := mul_le_mul_of_nonneg_left hroom (show 0 ≤ 18 * (κ * slack ℓ) + C / ℓ by positivity)
    dsimp only; linarith
  · rw [integral_add (iX.const_mul _) (integrable_const _), integral_const_mul, integral_const, probReal_univ, one_smul]
    have h3 := mul_le_mul_of_nonneg_left eX (show 0 ≤ C ^ 2 / (6 * κ) by positivity)
    exact (add_le_add_left h3 _).trans (balance hC hℓ hβ hJ hN).le

end Mean

/-! ### 4. The rule that refreezes -/

section Rule

open Bamdp.Gaussian Bamdp.Frozen Bamdp.Value

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

/-- As `next`, but the memory acted on is also replaced by the live one inside an episode, once `log det P` has fallen by `r` since it was frozen. -/
noncomputable def turn (τ : Task S A (m → ℝ)) (M : Memo S A (m → ℝ) (Bel k m Λ)) (H : ℕ) (r : ℝ) (x : Full S (Bel k m Λ)) (a : A) (y : m → ℝ) :
    Full S (Bel k m Λ) :=
  let z := M.upd x.2.1 x.1 a y
  if x.2.2.2 ≤ 1 then (τ.move x.1 a y, z, z, H) else (τ.move x.1 a y, z, if r ≤ drop x.2.2.1 z then z else x.2.2.1, x.2.2.2 - 1)

/-- State, live memory, the memory acted on, and clock after a history. -/
noncomputable def later (τ : Task S A (m → ℝ)) (M : Memo S A (m → ℝ) (Bel k m Λ)) (H : ℕ) (r : ℝ) (x0 : Full S (Bel k m Λ)) :
    ∀ n, Hist A (ℝ × (m → ℝ)) n → Full S (Bel k m Λ)
  | 0, _ => x0
  | n + 1, h => turn τ M H r (later τ M H r x0 n (Fin.init h)) (h (Fin.last n)).1 (h (Fin.last n)).2.2

lemma turn_meas (M : Memo S A (m → ℝ) (Bel k m Λ)) (r : ℝ) : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => turn τ M H r p.1.1 p.1.2 p.2 := by
  have hs : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => p.1.1.1 := measurable_fst.fst.fst
  have hz : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => p.1.1.2.1 := measurable_fst.fst.snd.fst
  have hf : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => p.1.1.2.2.1 := measurable_fst.fst.snd.snd.fst
  have hc : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => p.1.1.2.2.2 := measurable_fst.fst.snd.snd.snd
  have ha : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => p.1.2 := measurable_fst.snd
  have hm : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => τ.move p.1.1.1 p.1.2 p.2 :=
    τ.move_meas.comp ((hs.prodMk ha).prodMk measurable_snd)
  have hu : Measurable fun p : (Full S (Bel k m Λ) × A) × (m → ℝ) => M.upd p.1.1.2.1 p.1.1.1 p.1.2 p.2 :=
    M.upd_meas.comp ((hz.prodMk (hs.prodMk ha)).prodMk measurable_snd)
  refine Measurable.ite (hc (measurableSet_Iic (a := 1))) (hm.prodMk (hu.prodMk (hu.prodMk measurable_const)))
    (hm.prodMk (hu.prodMk (Measurable.prodMk (Measurable.ite ?_ hu hf) ((Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp hc))))
  exact measurableSet_le measurable_const (drop_meas.comp (hf.prodMk hu))

lemma later_meas (M : Memo S A (m → ℝ) (Bel k m Λ)) (r : ℝ) (x0 : Full S (Bel k m Λ)) : ∀ n, Measurable (later τ M H r x0 n)
  | 0 => measurable_const
  | n + 1 => by
    have h1 := (later_meas M r x0 n).comp (measurable_init (A := A) (O := ℝ × (m → ℝ)) (k := n))
    have h2 : Measurable fun h : Hist A (ℝ × (m → ℝ)) (n + 1) => h (Fin.last n) := measurable_pi_apply _
    exact (turn_meas M r).comp ((h1.prodMk h2.fst).prodMk h2.snd.snd)

/-- **The rule.** Act by the critic of the memory held; hold the live one anew at each episode start and whenever `log det P` has fallen by `r`. -/
noncomputable def refreeze {hκ : 0 ≤ κ} (r : ℝ) (c : Claims τ (kdaMemo G κ hκ Q) E) (x0 : Full S (Bel k m Λ)) : Policy A (ℝ × (m → ℝ)) :=
  Policy.det (fun n h => c.play (later τ (kdaMemo G κ hκ Q) H r x0 n h)) fun n => (play_meas c).comp (later_meas _ r x0 n)

/-! ##### The rule sticks to the frozen critic long enough

The memory held goes into the notes, so that the rule becomes an agent of the kind `Sticks` speaks of. -/

variable (G Q) in
/-- Notes that hold a copy of the live memory, the memory acted on, and a clock. -/
noncomputable def diary (κ : ℝ) (hκ : 0 ≤ κ) (H : ℕ) (r : ℝ) : Notes S A (m → ℝ) (Bel k m Λ × (Bel k m Λ × ℕ)) where
  note l s a y :=
    let z := (kdaMemo G κ hκ Q).upd l.1 s a y
    (z, (if l.2.2 ≤ 1 then z else if r ≤ drop l.2.1 z then z else l.2.1, if l.2.2 ≤ 1 then H else l.2.2 - 1))
  note_meas := by
    have hu : Measurable fun p : ((Bel k m Λ × (Bel k m Λ × ℕ)) × (S × A)) × (m → ℝ) => (kdaMemo G κ hκ Q).upd p.1.1.1 p.1.2.1 p.1.2.2 p.2 :=
      (kdaMemo G κ hκ Q).upd_meas.comp
        (f := fun p : ((Bel k m Λ × (Bel k m Λ × ℕ)) × (S × A)) × (m → ℝ) => ((p.1.1.1, p.1.2), p.2))
        ((measurable_fst.fst.fst.prodMk measurable_fst.snd).prodMk measurable_snd)
    have hh : Measurable fun p : ((Bel k m Λ × (Bel k m Λ × ℕ)) × (S × A)) × (m → ℝ) => p.1.1.2.1 := measurable_fst.fst.snd.fst
    have hc : Measurable fun p : ((Bel k m Λ × (Bel k m Λ × ℕ)) × (S × A)) × (m → ℝ) => p.1.1.2.2 := measurable_fst.fst.snd.snd
    have i1 : MeasurableSet {p : ((Bel k m Λ × (Bel k m Λ × ℕ)) × (S × A)) × (m → ℝ) | p.1.1.2.2 ≤ 1} := hc (measurableSet_Iic (a := 1))
    exact hu.prodMk ((Measurable.ite i1 hu (Measurable.ite (measurableSet_le measurable_const (drop_meas.comp (hh.prodMk hu))) hu hh)).prodMk
      (Measurable.ite i1 measurable_const ((Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp hc)))

/-- The memory without the diary. -/
def strip (z : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ))) : Bel k m Λ := (z.1, z.2.1.2)

/-- The memory with a fresh diary. -/
def pad (H : ℕ) (z : Bel k m Λ) : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) := (z.1, (z, (z, H)))

lemma strip_meas : Measurable (strip : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) → Bel k m Λ) := measurable_fst.prodMk measurable_snd.fst.snd

/-- The critic does not read the diary. -/
noncomputable def lift {hκ : 0 ≤ κ} (r : ℝ) (c : Critic τ (kdaMemo G κ hκ Q) E) : Critic τ (kdaMemo G κ hκ (diary G Q κ hκ H r)) E where
  V z := c.V (strip z)
  act z := c.act (strip z)
  V_meas h := (c.V_meas h).comp (f := fun p : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) × S => (strip p.1, p.2)) ((strip_meas.comp measurable_fst).prodMk measurable_snd)
  act_meas h := (c.act_meas h).comp (f := fun p : Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)) × S => (strip p.1, p.2)) ((strip_meas.comp measurable_fst).prodMk measurable_snd)
  V_zero _ := c.V_zero _
  V_nonneg _ := c.V_nonneg _
  V_le _ := c.V_le _
  V_cap _ := c.V_cap _
  under z := c.under (strip z)
  under_meas := c.under_meas.comp strip_meas
  under_nonneg _ := c.under_nonneg _
  under_le _ := c.under_le _
  low z _ _ a on := c.low (strip z) a on

/-- The rule, reading the diary. -/
noncomputable def reader {hκ : 0 ≤ κ} (r : ℝ) (c : Critic τ (kdaMemo G κ hκ Q) E) (x : Full S (Bel k m (Bel k m Λ × (Bel k m Λ × ℕ)))) : A :=
  if drop x.2.2.1 x.2.1 < r then c.act (strip x.2.2.1) (x.2.2.2 - 1) x.1 else c.act x.2.1.2.2.1 (x.2.2.2 - 1) x.1

lemma reader_meas {hκ : 0 ≤ κ} (r : ℝ) (c : Critic τ (kdaMemo G κ hκ Q) E) : Measurable (reader r c) := by
  have pm := play_meas c.toClaims
  refine Measurable.ite (measurableSet_lt (drop_meas.comp (measurable_snd.snd.fst.prodMk measurable_snd.fst)) measurable_const) ?_ ?_
  · exact pm.comp (f := fun x : Full S (Bel k m (Bel k m Λ × (Bel k m Λ × ℕ))) => (x.1, strip x.2.1, strip x.2.2.1, x.2.2.2))
      (measurable_fst.prodMk ((strip_meas.comp measurable_snd.fst).prodMk ((strip_meas.comp measurable_snd.snd.fst).prodMk measurable_snd.snd.snd)))
  · exact pm.comp (f := fun x : Full S (Bel k m (Bel k m Λ × (Bel k m Λ × ℕ))) => (x.1, strip x.2.1, x.2.1.2.2.1, x.2.2.2))
      (measurable_fst.prodMk ((strip_meas.comp measurable_snd.fst).prodMk (measurable_snd.fst.snd.snd.fst.prodMk measurable_snd.snd.snd)))

/-- It sticks to the frozen critic for every `ℓ ≤ r`. -/
lemma reader_sticks {hκ : 0 ≤ κ} {r : ℝ} (hr : ℓ ≤ r) (c : Critic τ (kdaMemo G κ hκ Q) E) : Sticks ℓ (lift r c).toClaims (reader r c) := fun x hx => by
  have : drop x.2.2.1 x.2.1 < r := lt_of_lt_of_le hx hr
  unfold reader; rw [ite_eq_left this]; rfl

lemma drop_upd {Λ' : Type*} [MeasurableSpace Λ'] (hκ : 0 ≤ κ) (Q' : Notes S A (m → ℝ) Λ') (z z' : Bel k m Λ') (s : S) (a : A) (y : m → ℝ) :
    drop z z' ≤ drop z ((kdaMemo G κ hκ Q').upd z' s a y) := by
  have h := logdet_step (φ := G.φ s a) G.v_pos z'.1.1.2
  have g : 0 ≤ Real.log (1 + width G z' s a / G.v) := Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (width_nonneg G z' s a) G.v_pos.le))
  change _ ≤ Real.log z.1.1.1.det - Real.log (Belief.stepP G.v (G.φ s a) z'.1.1.1).det
  unfold drop; change 0 ≤ Real.log (1 + G.φ s a ⬝ᵥ z'.1.1.1 *ᵥ G.φ s a / G.v) at g
  linarith

variable {hκ : 0 ≤ κ} (r : ℝ) (c : Critic τ (kdaMemo G κ hκ Q) E) (z0 : Bel k m Λ)

/-- The same life, with and without the diary. -/
lemma same_life : ∀ n (h : Hist A (ℝ × (m → ℝ)) n),
    let X := after τ (kdaMemo G κ hκ (diary G Q κ hκ H r)) H (s0, pad H z0, pad H z0, H) n h
    let R := later τ (kdaMemo G κ hκ Q) H r (s0, z0, z0, H) n h
    R = (X.1, strip X.2.1, X.2.1.2.2.1, X.2.2.2) ∧ X.2.1.2.1 = strip X.2.1 ∧ X.2.1.2.2.2 = X.2.2.2 ∧
      (drop X.2.2.1 X.2.1 < r → X.2.1.2.2.1 = strip X.2.2.1) ∧
      after τ (kdaMemo G κ hκ Q) H (s0, z0, z0, H) n h = (X.1, strip X.2.1, strip X.2.2.1, X.2.2.2)
  | 0, _ => ⟨rfl, rfl, rfl, fun _ => rfl, rfl⟩
  | n + 1, h => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := same_life n (Fin.init h)
    dsimp only at h1 h2 h3 h4 h5 ⊢
    rw [later, after, after, h1, h5]
    set X := after τ (kdaMemo G κ hκ (diary G Q κ hκ H r)) H (s0, pad H z0, pad H z0, H) n (Fin.init h)
    set a := (h (Fin.last n)).1
    set y := (h (Fin.last n)).2.2
    have mono := drop_upd (G := G) hκ (diary G Q κ hκ H r) X.2.2.1 X.2.1 X.1 a y
    have e1 : strip ((kdaMemo G κ hκ (diary G Q κ hκ H r)).upd X.2.1 X.1 a y) = (kdaMemo G κ hκ Q).upd (strip X.2.1) X.1 a y := rfl
    have e2 : ((kdaMemo G κ hκ (diary G Q κ hκ H r)).upd X.2.1 X.1 a y).2.1 = (kdaMemo G κ hκ Q).upd (strip X.2.1) X.1 a y := by rw [← h2]; rfl
    have e3 : ((kdaMemo G κ hκ (diary G Q κ hκ H r)).upd X.2.1 X.1 a y).2.2.2 = if X.2.2.2 ≤ 1 then H else X.2.2.2 - 1 := by rw [← h3]; rfl
    have e4 : ((kdaMemo G κ hκ (diary G Q κ hκ H r)).upd X.2.1 X.1 a y).2.2.1 = if X.2.2.2 ≤ 1 then (kdaMemo G κ hκ Q).upd (strip X.2.1) X.1 a y
        else if r ≤ drop X.2.1.2.2.1 ((kdaMemo G κ hκ Q).upd (strip X.2.1) X.1 a y) then (kdaMemo G κ hκ Q).upd (strip X.2.1) X.1 a y
          else X.2.1.2.2.1 := by rw [← h3, ← h2]; rfl
    unfold turn next
    dsimp only
    by_cases hc : X.2.2.2 ≤ 1
    · simp only [hc, ite_true] at e3 e4 ⊢
      exact ⟨by rw [e1, e4], by rw [e2, e1], e3, fun _ => by rw [e4, e1], by rw [e1]⟩
    · simp only [hc, ite_false] at e3 e4 ⊢
      refine ⟨by rw [e1, e4], by rw [e2, e1], e3, fun hd => ?_, by rw [e1]⟩
      have e5 := h4 (mono.trans_lt hd)
      rw [e4, e5, ite_eq_right]
      exact not_le.2 hd

lemma refreeze_eq : refreeze r c.toClaims (s0, z0, z0, H) =
    agent (reader r c) (reader_meas r c) (s0, pad H z0, pad H z0, H) τ (kdaMemo G κ hκ (diary G Q κ hκ H r)) H := by
  unfold refreeze agent
  congr 1
  funext n h
  obtain ⟨h1, -, -, h4, -⟩ := same_life (s0 := s0) (τ := τ) (H := H) (G := G) (Q := Q) (hκ := hκ) r z0 n h
  rw [h1]
  unfold reader Claims.play
  split_ifs with hd
  · dsimp only; rw [h4 hd]
  · rfl

/-- The fee at the states where the rule goes, over `n` steps in the world `W`: errors of the critic of each episode's first memory. The errors of
the critics of memories taken up later in an episode do not appear. -/
noncomputable def missed (W : m → k → ℝ) {hκ : 0 ≤ κ} (ℓ r : ℝ) (c : Claims τ (kdaMemo G κ hκ Q) E) (x0 : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, fee ℓ c (after τ (kdaMemo G κ hκ Q) H x0 j h) ∂((real τ (world G W)).law x0.1 (refreeze r c x0) j)

lemma missed_eq (W : m → k → ℝ) (n : ℕ) : lost W ℓ (lift r c).toClaims (reader r c) (reader_meas r c) (s0, pad H z0, pad H z0, H) n =
    missed W ℓ r c.toClaims (s0, z0, z0, H) n := by
  unfold lost missed
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [refreeze_eq]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  obtain ⟨-, -, -, -, h5⟩ := same_life (s0 := s0) (τ := τ) (H := H) (G := G) (Q := Q) (hκ := hκ) r z0 j h
  dsimp only at h5 ⊢
  rw [h5]; rfl

end Rule

/-! ### 5. Its loss -/

section Rates

open Bamdp.Gaussian Bamdp.Frozen Bamdp.Value

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

variable [Finite A] [Nonempty A]

/-- **The rate in one world for the rule that refreezes** inside an episode whenever `log det P` has fallen by `r` since the last freeze. With `κ`
tuned to some `ℓ ≤ r` it is the bound of `value_rate`: nothing is added for the plans made inside an episode, and critic errors are charged only for the
critic of each episode's first memory. -/
theorem refreeze_rate [Nonempty m] {β J r : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) {s : ℝ} (hs : 0 < s) (hs1 : s < 1) (hr : ℓ ≤ r) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ)
    (hW : 1 / (1 - s ^ 2) * (far W z0 + toll m s) + 1 / (1 - s ^ 2) * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (refreeze r c.toClaims (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + missed W ℓ r c.toClaims (s0, z0, z0, H) (N * H) := by
  rw [refreeze_eq, ← missed_eq]
  exact sticks_rate hC hℓ hβ hJ hN hH hL0 hL hs hs1 (pad H z0) hroom (lift r c) (reader_meas r c) (reader_sticks hr c) W hW π

/-- The same with the price of `BamdpFrozen`, smaller when an outcome is one number. -/
theorem refreeze_rate_off [Nonempty m] {β J r : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hr : ℓ ≤ r) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ)
    (hW : off W z0 + Fintype.card m * J ≤ β) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (refreeze r c.toClaims (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + missed W ℓ r c.toClaims (s0, z0, z0, H) (N * H) := by
  rw [refreeze_eq, ← missed_eq]
  exact sticks_rate_off hC hℓ hβ hJ hN hH hL0 hL (pad H z0) hroom (lift r c) (reader_meas r c) (reader_sticks hr c) W hW π

/-- **The mean over the prior** for the rule that refreezes, against the best policy of each world. `D` is anything below the loss less critic errors;
that it is integrable is asked for, not derived. -/
theorem refreeze_rate_mean [Nonempty m] {J s r : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hs : 0 < s) (hs1 : s < 1) (hθ : 0 < θ) (h1 : θ < 1) (hr : ℓ ≤ r) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ (share k m θ s) J N) (scale_pos hC hℓ (share_pos hs hs1 hθ h1) hJ hN).le Q) E)
    (π : (m → k → ℝ) → Policy A (ℝ × (m → ℝ))) {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ (real τ (world G W)).ret s0 (π W) Prod.fst 1 (N * H)
      - (real τ (world G W)).ret s0 (refreeze r c.toClaims (s0, z0, z0, H)) Prod.fst 1 (N * H) - missed W ℓ r c.toClaims (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ C * (√(12 * slack ℓ * (N * share k m θ s * J)) + J / ℓ) := by
  refine sticks_rate_mean (z0 := pad H z0) hC hℓ hJ hN hH hL0 hL hs hs1 hθ h1 hroom (lift r c) (reader_meas r c) (reader_sticks hr c) π (D := D) hD
    fun W => ?_
  have h := hDle W
  rw [refreeze_eq, ← missed_eq] at h
  exact h

end Rates

namespace Cart

open Bamdp.Gaussian Bamdp.Gaussian.Cart Bamdp.Frozen Bamdp.Frozen.Cart

/-- **All hypotheses hold together** in the cart, at every episode length and count, for every threshold `r ≥ 1 / 2` and in every world whose
squared weights sum to at most `R`. The bound is that of `frozen_cart` before rounding. -/
theorem refreeze_cart {R r : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) (hr : 1 / 2 ≤ r) :
    let M := kdaMemo (cart H) (tuned R H N) (tuned_pos hR hH hN).le noNotes
    (∃ c : Critic (task H) M (rounds hH), ∀ x, c.err x = 0) ∧ ∀ c : Critic (task H) M (rounds hH), (∀ x, c.err x = 0) →
      ∀ W : Fin 2 → Fin 2 → ℝ, ∑ j, W j ⬝ᵥ W j ≤ R → ∀ π : Policy Bool (ℝ × (Fin 2 → ℝ)),
        (real (task H) (Frozen.world (cart H) W)).ret (0, 0) π Prod.fst 1 (N * H)
            - (real (task H) (Frozen.world (cart H) W)).ret (0, 0) (refreeze r c.toClaims ((0, 0), blank, blank, H)) Prod.fst 1 (N * H) ≤
          H * (√(12 * slack (1 / 2) * (N * (R + 2 * info H N) * info H N)) + 2 * info H N) := by
  intro M
  have J0 := info_pos hH hN
  refine ⟨exact_critic M _ (Nat.cast_nonneg H) fun _ => measurable_const, fun c hc W hW π => ?_⟩
  have h := refreeze_rate_off (Nat.cast_pos.2 hH) (by norm_num) (by positivity : 0 < R + 2 * info H N) J0 hN hH zero_le_two (feat H) hr blank
    (room_blank H N).le c W (by rw [off_blank, Fintype.card_fin]; push_cast; linarith) π
  have hu : ∀ z, c.under z = 0 := fun z => by
    have h1 := hc ((0, 0), z, z, 0)
    have h2 := c.under_nonneg z
    have h3 := (over_mem c.toClaims (Nat.cast_nonneg H) z (0 - 1) (0, 0)).1
    unfold Claims.err at h1; dsimp only at h1; linarith
  have z : missed W (1 / 2) r c.toClaims ((0, 0), blank, blank, H) (N * H) = 0 := by unfold missed fee; simp [hc, hu]
  exact h.trans (le_of_eq ((congrArg (fun t => _ + t) z).trans (by ring)))

end Cart

section Axioms

#print axioms loyal_loss
#print axioms sticks_rate
#print axioms sticks_rate_off
#print axioms sticks_rate_mean
#print axioms refreeze_rate
#print axioms refreeze_rate_off
#print axioms refreeze_rate_mean
#print axioms Cart.refreeze_cart

end Axioms

end Bamdp.Refreeze
