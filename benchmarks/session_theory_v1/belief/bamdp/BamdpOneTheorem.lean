import BamdpEnoughBits

/-!
# One theorem: a small state, told numbers, one log

Moves known; the world, with its law at the start, isn't. The agent holds a state of a fixed kind and nothing else. It is a fixed rule by the state and `m`, the episodes done: in each state it takes the way and the writes with the least told number `t m s u k`, lost now counted at `θ` of its price. The numbers may be any at all. No law, no critic of laws and no record is in its hands.

**The theorem** (`one_theorem`, `beside_any`). Let `C` solve the one equation for states of this kind (`BamdpOneEquation`). From a blank start, with writes that may keep the state (`keep`) and may do as from the blank one (`asIf`; without it the theorem is false: `filled`, review),

  `(1 - κ) · loss ≤ (K / θ) · (3 V 1 + 6 Σ V (m + 1) / (m + 1)) + b`,

`V n` the least any agent on such states can lose in `n` episodes. All that is wrong with the agent stands in ONE sum along its own life, in the mean over the law it makes itself:

  `Σ (3 · what its told falls are off by + the slack of its choice) ≤ κ Σ cert + b`.

* **The critic** (`Tells`, `Holds`): told falls, by ONE good way with its writes no less than `θ` of the true ones, by what is taken no more than `K` times them. No other way is asked anything, nor what is told of the place it is at.
* **The memory**: `V`. It is enough that one agent on such states does well (`beside_any`; `EnoughBits.by_one`).
* **The log**: `Σ V (m + 1) / (m + 1)`, at most `(1 + log N) · V N`. By hand: a constant times `V N` where `V` stays between two multiples of one power of `N`.

**Is each part needed?**
* The critic: `closed_and_blind`, below. A critic too low by more than one `cert` at every record: `short_fails`, by a reader of `BamdpOwnCritic`. That a bound on the critic's factor alone won't do: `SlowCritic.rough`, for agents by the record. The price `K / θ` itself is paid in full in one body (`price`, review).
* The memory: every agent on such states loses `V` (`none_under`), and `V N ≥ N / 4` where there are too few states (`EnoughBits.few_fail`).
* The log: `log_lost`. In a play without chance whoever goes by the exact equation loses `log (N + 1)`, where another loses `3`. That is a log lost by GOING BY THE EQUATION; another rule may lose none there. It is lost in a body with a world not known too (`log_in_a_body`, review). Both prices at once: not shown.

**The circle.** What a state tells hangs on the rule, and the rule on what the state tells.
* It closes (`closes`): the law after `m` episodes hangs only on the rules before, so a rule that is its own best answer is had one episode at a time, and it is a table by `m` and state. (A reader has the same: `a_program`.)
* To close isn't enough (`closed_and_blind`). On two states a rule is its own best answer; its critic is exact at every law it makes and nowhere too low; no change of its ways alone or of its writes alone helps; and it loses half of all episodes for ever, where another loses `1 / 2` in all. It never writes, so it never sees that a write would tell. So checks along its own life don't show the fault. The theorem asks for the fall by one good write, taken or not. By hand: with `θ = K` its told falls are off by a sixth or more in each episode, so three times that is all of `cert`, and no `κ < 1` will do.

**What fails in the joining.**
* The falls must be those of the critic of the STATES. By the falls of the critic for the whole record what the states give away comes into the same sum (`by_record`), and every agent pays its own (`none_less`). But that is a price along one's own life, not the price of the memory. A reader's example (`astray`, in `review/untilwrong/UntilWrongOneEquation.lean`): who goes by the record's critic loses three eighths of each episode for ever, another on the same bit 20 in all.
* A start that knows something: the theorem is false there (`knows`, same file). The fault is the clock. At `m = 0` the equation looks one episode ahead and may write over what is worth more later. Count the start as `n` episodes lived, and for the next `n + 1` episodes the bound holds from ANY start, `3 e² K / θ` and no log (`from_any`). It mends no more than that: for every clock there is a play, again without chance, where the agent by that clock loses `N` and another a constant (`no_longer`). So who is told `N` begins the clock at `N - 1`, and needs no log.

**On "near-optimal and tractable".** To STATE the agent and its bound takes nothing exponential: a number for each `m`, state, way and write, and what they must hold to by one good way and by the one taken. But the true falls are those of a critic that solves an equation on laws of world and state. How it, or numbers near it, are found, what that costs, and how one would check `Holds` without it, isn't treated. A small state makes the rule small, not the search for it.

What it does not say.
* That going by the equation is better than simpler rules. A reader shows that rules made for 1, 2, 4, … episodes, each begun blank, are within `1 + log₂ N` too (`restart`). The bound says it does no harm.
* Which states are enough for a given body, beyond the examples in `BamdpEnoughBits`.
* `closes` is existence: its numbers are read off the rule.
* Nothing on moves that aren't known, on imagined worlds, or on how a best choice is computed.
* The ground is telescoping and algebra. Not new in kind: approximate dynamic programming on information states, errors counted along the policy's own path (Kakade and Langford 2002), and person-by-person optima in team decision problems (Radner 1962) for the blind rule. Named from memory.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneTheorem
open OneLineMemory OneEquation

/-! ## Told numbers in the one equation, without chance -/

section Chanceless
variable {P : Type*} {A : P → Type*} (Q : Play P A)

/-- What a way comes to: lost now, and what the critic `f` says of the place after it. -/
noncomputable def comes (f : P → ℝ≥0∞) (p : P) (x : A p) : ℝ≥0∞ := Q.cost p x + f (Q.next p x)

/-- **What told numbers must hold to**, at the place `p`, where the agent takes `a`. `T x` is what it is told the way `x` comes to, lost now counted at `θ` of its price. `now` is what the critic says of the place it is at; the fall by `x` is `now - comes x`. With one number `C` common to all ways, whatever it is: by ONE way within `d` of the best the told fall is no less than `θ` of the true one; by the way taken it is no more than `K` times the true one; both but for `θ d`. No other way is asked anything. -/
def Tells (f : P → ℝ≥0∞) (now : ℝ≥0∞) (θ K : ℝ≥0) (d : ℝ≥0∞) (p : P) (T : A p → ℝ≥0∞) (a : A p) : Prop :=
  ∃ C : ℝ≥0, ∃ x, (∀ y, comes Q f p x ≤ comes Q f p y + d) ∧
    T x + θ * now ≤ C + θ * comes Q f p x + θ * d ∧
    C + (θ * Q.cost p a + K * f (Q.next p a)) ≤ T a + K * now + θ * d

/-- What the critic `F` says at `p` by the clock `m`, with the part `2 / (m + 1)` more by which it may fall short of its own equation. -/
noncomputable def word (F : ℕ → P → ℝ≥0∞) (m : ℕ) (p : P) : ℝ≥0∞ := (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m p

variable {Q} {F : ℕ → P → ℝ≥0∞} {θ K κ s : ℝ≥0} {p : ℕ → P} {a : ∀ m, A (p m)} {T : ∀ m, A (p m) → ℝ≥0∞} {d e z : ℕ → ℝ≥0∞} {b : ℝ≥0∞} {N : ℕ}

lemma word_fin {m : ℕ} {p : P} (h : F m p ≠ ⊤) : word F m p ≠ ⊤ := by have := part_le m; unfold word; finiteness

/-- Algebra only. `e` is how far the best way comes to more than `B`, `z` the slack of the choice. -/
lemma one_step {f : P → ℝ≥0∞} {B : ℝ≥0∞} (K0 : 0 < K) {p : P} {T : A p → ℝ≥0∞} {a : A p} {d e z : ℝ≥0∞} (Bt : B ≠ ⊤)
    (hT : Tells Q f B θ K d p T a) (hp : ∀ x, T a ≤ T x + θ * z) (he : ⨅ y, comes Q f p y ≤ B + e) :
    ((θ / K : ℝ≥0) : ℝ≥0∞) * Q.cost p a + f (Q.next p a) ≤ B + ((θ / K : ℝ≥0) : ℝ≥0∞) * (e + 3 * d + z) := by
  obtain ⟨C, x, h1, h2, h3⟩ := hT
  have h4 : comes Q f p x ≤ B + e + d := by
    refine (?_ : _ ≤ (⨅ y, comes Q f p y) + d).trans (add_le_add he le_rfl)
    rw [ENNReal.iInf_add]; exact le_iInf h1
  set l := Q.cost p a
  set g := f (Q.next p a)
  have h5 : (C + θ * B) + (θ * l + K * g) ≤ (C + θ * B) + (K * B + θ * (e + 3 * d + z)) :=
    calc _ = C + (θ * l + K * g) + θ * B := by ring
      _ ≤ T a + K * B + θ * d + θ * B := add_le_add h3 le_rfl
      _ ≤ T x + θ * z + K * B + θ * d + θ * B := by gcongr; exact hp x
      _ = (T x + θ * B) + (θ * z + K * B + θ * d) := by ring
      _ ≤ (C + θ * (B + e + d) + θ * d) + (θ * z + K * B + θ * d) := by
          refine add_le_add (h2.trans ?_) le_rfl
          exact add_le_add (add_le_add le_rfl (mul_le_mul_right h4 _)) le_rfl
      _ = _ := by ring
  have h6 := (ENNReal.add_le_add_iff_left (by finiteness)).1 h5
  have k0 : (K : ℝ≥0∞) ≠ 0 := by exact_mod_cast K0.ne'
  have ck : (K : ℝ≥0∞)⁻¹ * K = 1 := ENNReal.inv_mul_cancel k0 ENNReal.coe_ne_top
  have q : ((θ / K : ℝ≥0) : ℝ≥0∞) = (K : ℝ≥0∞)⁻¹ * θ := by rw [ENNReal.coe_div K0.ne', div_eq_mul_inv, mul_comm]
  rw [q]
  calc _ = (K : ℝ≥0∞)⁻¹ * (θ * l + K * g) := by rw [mul_add, ← mul_assoc, ← mul_assoc, ck, one_mul]
    _ ≤ (K : ℝ≥0∞)⁻¹ * (K * B + θ * (e + 3 * d + z)) := mul_le_mul_right h6 _
    _ = _ := by rw [mul_add, ← mul_assoc, ← mul_assoc, ck, one_mul, mul_assoc]

/-- The errors, up to a share `κ` of what isn't known, summed, are paid by the life itself. -/
lemma paid (θ0 : 0 < θ) (K0 : 0 < K) (fL : ∀ m < N, Q.least (p m) ≠ ⊤) {D S : ℝ≥0∞} (h : ((θ / K : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range N, Q.cost (p m) (a m) ≤ D + ((θ / K : ℝ≥0) : ℝ≥0∞) * S)
    (h1 : κ + s ≤ 1) (hs : S ≤ κ * ∑ m ∈ range N, Q.least (p m) + b) : s * ∑ m ∈ range N, Q.cost (p m) (a m) ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * D + b := by
  have c : ((K / θ : ℝ≥0) : ℝ≥0∞) * ((θ / K : ℝ≥0) : ℝ≥0∞) = 1 := by
    rw [← ENNReal.coe_mul, ← ENNReal.coe_one]; congr 1
    have := θ0.ne'; have := K0.ne'; field_simp
  set L := ∑ m ∈ range N, Q.cost (p m) (a m)
  have h3 : L ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * D + S :=
    calc L = ((K / θ : ℝ≥0) : ℝ≥0∞) * (((θ / K : ℝ≥0) : ℝ≥0∞) * L) := by rw [← mul_assoc, c, one_mul]
      _ ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (D + ((θ / K : ℝ≥0) : ℝ≥0∞) * S) := mul_le_mul_right h _
      _ = _ := by rw [mul_add, ← mul_assoc (_ : ℝ≥0∞) _ S, c, one_mul]
  have h4 := shave (s := s) (κ := κ) (l := L) (x := 0) (y := ((K / θ : ℝ≥0) : ℝ≥0∞) * D + b) (c := ∑ m ∈ range N, Q.least (p m))
    (ENNReal.sum_ne_top.2 fun m hm => fL m (mem_range.1 hm)) (sum_le_sum fun m _ => iInf_le _ _) h1 (by
      rw [add_zero]
      calc L ≤ _ := h3
        _ ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * D + (κ * ∑ m ∈ range N, Q.least (p m) + b) := add_le_add le_rfl hs
        _ = _ := by ring)
  rwa [add_zero] at h4

/-- **One life, one sum.** -/
theorem one_life (θ0 : 0 < θ) (K0 : 0 < K) (hl : Q.Life p a) (fF : ∀ m < N, F m (p m) ≠ ⊤) (fL : ∀ m < N, Q.least (p m) ≠ ⊤)
    (hT : ∀ m < N, Tells Q (F (m + 1)) (word F m (p m)) θ K (d m) (p m) (T m) (a m)) (hp : ∀ m < N, ∀ x, T m (a m) ≤ T m x + θ * z m) (he : ∀ m < N, ⨅ y, comes Q (F (m + 1)) (p m) y ≤ word F m (p m) + e m)
    (h1 : κ + s ≤ 1) (hs : ∑ m ∈ range N, (e m + 3 * d m + z m) ≤ κ * ∑ m ∈ range N, Q.least (p m) + b) :
    s * ∑ m ∈ range N, Q.cost (p m) (a m) ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (F 0 (p 0) + 2 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * F m (p m)) + b := by
  refine paid θ0 K0 fL ?_ h1 hs
  have h2 := one_number (C := fun m => F m (p m)) (l := fun m => Q.cost (p m) (a m)) (d := fun m => ((θ / K : ℝ≥0) : ℝ≥0∞) * (e m + 3 * d m + z m)) (q := 2) (s := θ / K) (N := N) fun m hm => by
    have := one_step K0 (word_fin (fF m hm)) (hT m hm) (hp m hm) (he m hm)
    rwa [← hl m] at this
  rw [← mul_sum] at h2
  exact le_self_add.trans h2

/-- **By a clock that starts at `m₀`**, for a life no longer than that: no log, and nothing asked of the places after the first. -/
theorem clocked (θ0 : 0 < θ) (K0 : 0 < K) (hl : Q.Life p a) {m₀ : ℕ} (hN : N ≤ m₀ + 1) (fF : ∀ m < N, F (m₀ + m) (p m) ≠ ⊤) (fL : ∀ m < N, Q.least (p m) ≠ ⊤)
    (hT : ∀ m < N, Tells Q (F (m₀ + m + 1)) (word F (m₀ + m) (p m)) θ K (d m) (p m) (T m) (a m)) (hp : ∀ m < N, ∀ x, T m (a m) ≤ T m x + θ * z m) (he : ∀ m < N, ⨅ y, comes Q (F (m₀ + m + 1)) (p m) y ≤ word F (m₀ + m) (p m) + e m)
    (h1 : κ + s ≤ 1) (hs : ENNReal.ofReal (Real.exp 2) * ∑ m ∈ range N, (e m + 3 * d m + z m) ≤ κ * ∑ m ∈ range N, Q.least (p m) + b) :
    s * ∑ m ∈ range N, Q.cost (p m) (a m) ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (ENNReal.ofReal (Real.exp 2) * F m₀ (p 0)) + b := by
  refine paid θ0 K0 fL ?_ h1 hs
  set c := 1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m₀ + 1 : ℕ) : ℝ≥0∞)⁻¹ with hc
  have c1 : 1 ≤ c := le_self_add
  have key : ∀ n ≤ N, ((θ / K : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range n, Q.cost (p m) (a m) + F (m₀ + n) (p n) ≤ c ^ n * (F m₀ (p 0) + ((θ / K : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range n, (e m + 3 * d m + z m)) := fun n => by
    induction n with
    | zero => intro _; simp
    | succ n ih =>
      intro hn
      have h := one_step K0 (word_fin (fF n hn)) (hT n hn) (hp n hn) (he n hn)
      rw [← hl n] at h
      have h3 : word F (m₀ + n) (p n) ≤ c * F (m₀ + n) (p n) := by
        refine mul_le_mul_left (add_le_add le_rfl (mul_le_mul_right (ENNReal.inv_le_inv.2 ?_) _)) _
        exact_mod_cast (by omega : m₀ + 1 ≤ m₀ + n + 1)
      set L := ((θ / K : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range n, Q.cost (p m) (a m) with hL
      set E := ((θ / K : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range n, (e m + 3 * d m + z m) with hE
      set E' := ((θ / K : ℝ≥0) : ℝ≥0∞) * (e n + 3 * d n + z n) with hE'
      rw [sum_range_succ, sum_range_succ, mul_add, mul_add _ (∑ m ∈ range n, (e m + 3 * d m + z m)), ← hL, ← hE, ← hE']
      calc _ = L + (((θ / K : ℝ≥0) : ℝ≥0∞) * Q.cost (p n) (a n) + F (m₀ + n + 1) (p (n + 1))) := by rw [add_assoc]; rfl
        _ ≤ L + (c * F (m₀ + n) (p n) + E') := add_le_add le_rfl (h.trans (add_le_add h3 le_rfl))
        _ ≤ c * L + (c * F (m₀ + n) (p n) + E') := add_le_add (le_mul_of_one_le_left' c1) le_rfl
        _ = c * (L + F (m₀ + n) (p n)) + E' := by ring
        _ ≤ c * (c ^ n * (F m₀ (p 0) + E)) + c ^ (n + 1) * E' := add_le_add (mul_le_mul_right (ih (by omega)) _) (le_mul_of_one_le_left' (one_le_pow₀ c1))
        _ = _ := by ring
  have h5 := pow_part 2 (Nat.succ_pos m₀) hN
  refine le_self_add.trans ((key N le_rfl).trans ((mul_le_mul_left h5 _).trans (le_of_eq ?_)))
  rw [show ((2 : ℝ≥0) : ℝ) = 2 by norm_num]; ring
end Chanceless

/-! ## States: the agent -/

section States
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable (B : Body W U O) {G : Set (Rule (S × O) S)}

/-- The numbers the agent is told, any at all: after `m` episodes, in the state `s`, what the way `u` comes to with the writes `k`, where `k o` is the state held next if `o` is shown. One number, lost now and all that comes after together. Neither the world nor the law of the states is in it. -/
abbrev Told (U O S : Type*) := ℕ → S → U → (O → S) → ℝ≥0∞

/-- **The agent**: a fixed rule by the state and `m`. In every state it takes the way and the writes with the least told number, up to `θ z`. `G` are the writes there are. -/
def Picks (t : Told U O S) (θ : ℝ≥0) (z : ℕ → S → ℝ≥0∞) (a : ℕ → Rule S U × G) : Prop :=
  ∀ m s u, ∀ g : G, t m s ((a m).1.1 s) (fun o => (a m).2.1.1 (s, o)) ≤ t m s u (fun o => g.1.1 (s, o)) + θ * z m s

/-- The law of world and state after `m` episodes: made by the body, the start and the rule itself. -/
noncomputable abbrev law (μ : Measure (W × S)) (a : ℕ → Rule S U × G) (m : ℕ) : Measure (W × S) := lived B μ (fun m => (a m).1) (fun m => (a m).2.1) m

/-- What it loses in `N` episodes. -/
noncomputable abbrev loss (μ : Measure (W × S)) (a : ℕ → Rule S U × G) (N : ℕ) : ℝ≥0∞ := loses B μ (fun m => (a m).1) (fun m => (a m).2.1) N

/-- The told numbers in the mean over the law `ν`. -/
noncomputable def mean (t : Told U O S) (m : ℕ) (ν : Measure (W × S)) (x : Rule S U × G) : ℝ≥0∞ := ∫⁻ y, t m y.2 (x.1.1 y.2) (fun o => x.2.1.1 (y.2, o)) ∂ν

/-- **What the told numbers must hold to**: `Tells`, in the mean over the law the agent has made, for the critic `C` read by the clock `c` (`c = m` for a life from its beginning). A way is here a rule for ways and writes, for all states together. -/
def Holds (C : Says W S) (θ K : ℝ≥0) (d : ℝ≥0∞) (t : Told U O S) (μ : Measure (W × S)) [IsProbabilityMeasure μ] (a : ℕ → Rule S U × G) (c m : ℕ) : Prop :=
  Tells (states B G) (asPlay C (c + 1)) (word (asPlay C) c (place B μ (fun m => (a m).1) (fun m => (a m).2.1) m)) θ K d (place B μ (fun m => (a m).1) (fun m => (a m).2.1) m) (mean t m (law B μ a m)) (a m)

/-- What `n` episodes lose at best on states of this kind, with these writes, whatever one goes by. -/
noncomputable def atBest (B : Body W U O) (G : Set (Rule (S × O) S)) (n : ℕ) (μ : Measure (W × S)) [h : IsProbabilityMeasure μ] : ℝ≥0∞ := (states B G).best n ⟨μ, h⟩

variable {B} {t : Told U O S} {θ K κ s : ℝ≥0} {z : ℕ → S → ℝ≥0∞} {d : ℕ → ℝ≥0∞} {a : ℕ → Rule S U × G} {b : ℝ≥0∞} {N : ℕ} {C : Says W S}

/-- Every agent on the states loses that. -/
lemma none_under (μ : Measure (W × S)) [IsProbabilityMeasure μ] (a' : ℕ → Rule S U × G) (n : ℕ) : atBest B G n μ ≤ loss B μ a' n := best_loses (fun m => (a' m).2.2) n

lemma cert_best (hG : G.Nonempty) (μ : Measure (W × S)) [i : IsProbabilityMeasure μ] : cert B μ ≤ atBest B G 1 μ := by
  rw [← states_least hG ⟨μ, i⟩]; exact iInf_mono fun _ => le_self_add

lemma solves_fin (hC : Solves B G C) (c : ℕ) (p : {ν : Measure (W × S) // IsProbabilityMeasure ν}) (h : cert B p.1 ≠ ⊤) : asPlay C c p ≠ ⊤ := by
  have := p.2
  exact ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top (c + 1)) h) ((hC c p.1).trans_le (min_le_left _ _))

lemma picks_mean (hp : Picks t θ z a) (mz : ∀ m, Measurable (z m)) (m : ℕ) (ν : Measure (W × S)) (x : Rule S U × G) : mean t m ν (a m) ≤ mean t m ν x + θ * ∫⁻ y, z m y.2 ∂ν := by
  have m1 : Measurable fun y : W × S => z m y.2 := (mz m).comp measurable_snd
  rw [mean, mean, ← lintegral_const_mul _ m1, ← lintegral_add_right _ (m1.const_mul _)]
  exact lintegral_mono fun y => hp m y.2 _ _

lemma critic_fin {ν : Measure (W × S)} [IsProbabilityMeasure ν] (h : cert B ν ≠ ⊤) (m : ℕ) : critic B m ν ≠ ⊤ :=
  ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) h) ((critic_eq m ν).trans_le (min_le_left _ _))

/-! ## The theorem -/

/-- **One theorem.** The agent holds only a state, and in each goes by the least of its told numbers. Let three times what the told falls are off by, and the slack of its choices, in the mean and summed over its own life, come to no more than a share `κ` of the summed `cert`, and `b` more. Then `1 - κ` of its loss is no more than `K / θ` times ONE log sum of the least that agents on such states can lose, and `b`. -/
theorem one_theorem {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hC : Solves B G C) (θ0 : 0 < θ) (K0 : 0 < K) (hp : Picks t θ z a) (mz : ∀ m, Measurable (z m))
    (hT : ∀ m < N, Holds B C θ K (d m) t (blank π s₀) a m m) (h1 : κ + s ≤ 1)
    (hs : ∑ m ∈ range N, (3 * d m + ∫⁻ y, z m y.2 ∂law B (blank π s₀) a m) ≤ κ * ∑ m ∈ range N, cert B (law B (blank π s₀) a m) + b) :
    s * loss B (blank π s₀) a N ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (3 * atBest B G 1 (blank π s₀) + 6 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * atBest B G (m + 1) (blank π s₀)) + b := by
  have hG : G.Nonempty := ⟨_, hk⟩
  by_cases c : cert B (blank π s₀) = ⊤
  · have k : ((K / θ : ℝ≥0) : ℝ≥0∞) ≠ 0 := by exact_mod_cast (div_pos K0 θ0).ne'
    rw [top_unique (c.ge.trans (cert_best hG _)), ENNReal.mul_top (by norm_num), top_add, ENNReal.mul_top k, top_add]; exact le_top
  have hW := solves_play hG hC
  have w := lived_world (B := B) (act := fun m => (a m).1) (wr := fun m => (a m).2.1) (blank_fst π s₀)
  have fc : ∀ m, cert B (law B (blank π s₀) a m) ≠ ⊤ := fun m => ne_top_of_le_ne_top c (full_blank (w m) 0).1
  set pl := place B (blank π s₀) (fun m => (a m).1) (fun m => (a m).2.1) with hpl
  have hV : ∀ m, asPlay C m (pl m) ≤ 3 * atBest B G (m + 1) (blank π s₀) := fun m =>
    (Play.le_best hW m _).trans (mul_le_mul_right (states_blank ha (w m) _) _)
  have := one_life (Q := states B G) (F := asPlay C) θ0 K0 (p := pl) (a := a) (fun _ => rfl) (N := N) (e := fun _ => 0)
    (fun m _ => solves_fin hC m _ (fc m)) (fun m _ => by rw [states_least hG]; exact fc m)
    hT (fun m _ x => picks_mean hp mz m _ x) (fun m _ => by rw [add_zero]; exact Play.solves_sound (states_stays hk) hW m _) h1 (b := b) (by simp only [states_least hG, zero_add]; exact hs)
  refine this.trans (add_le_add (mul_le_mul_right (add_le_add (hV 0) ?_) _) le_rfl)
  calc _ ≤ 2 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (3 * atBest B G (m + 1) (blank π s₀)) :=
        mul_le_mul_right (sum_le_sum fun m _ => mul_le_mul_right (hV m) _) _
    _ = _ := by rw [mul_sum, mul_sum]; refine sum_congr rfl fun m _ => ?_; ring

/-- **So beside any agent on the same states**, whatever that one goes by, and though it be told `N`: if ONE agent on them does well, so does this one. -/
theorem beside_any {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hk : keep ∈ G) (ha : ∀ g ∈ G, asIf s₀ g ∈ G) (hC : Solves B G C) (θ0 : 0 < θ) (K0 : 0 < K) (hp : Picks t θ z a) (mz : ∀ m, Measurable (z m))
    (hN : 0 < N) (hT : ∀ m < N, Holds B C θ K (d m) t (blank π s₀) a m m) (h1 : κ + s ≤ 1)
    (hs : ∑ m ∈ range N, (3 * d m + ∫⁻ y, z m y.2 ∂law B (blank π s₀) a m) ≤ κ * ∑ m ∈ range N, cert B (law B (blank π s₀) a m) + b) (a' : ℕ → Rule S U × G) :
    s * loss B (blank π s₀) a N ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (3 * (1 + 2 * logs N) * loss B (blank π s₀) a' N) + b := by
  have up : ∀ m < N, atBest B G (m + 1) (blank π s₀) ≤ loss B (blank π s₀) a' N := fun m hm => (Play.best_mono _ hm).trans (none_under _ a' N)
  refine (one_theorem hk ha hC θ0 K0 hp mz hT h1 hs).trans (add_le_add (mul_le_mul_right ?_ _) le_rfl)
  calc _ ≤ 3 * loss B (blank π s₀) a' N + 6 * (logs N * loss B (blank π s₀) a' N) := by
        refine add_le_add (mul_le_mul_right (up 0 hN) _) (mul_le_mul_right ?_ _)
        refine (sum_le_sum fun m hm => mul_le_mul_right (up m (mem_range.1 hm)) _).trans ?_
        rw [← sum_mul]; exact mul_le_mul_left (shares N) _
    _ = _ := by ring

/-- **From ANY start, by a clock that begins at `n`**, for the next `n + 1` episodes: no log, and the start may know what can't be asked again. The errors count `e²` times. -/
theorem from_any {μ : Measure (W × S)} [i : IsProbabilityMeasure μ] (hk : keep ∈ G) (hC : Solves B G C) (θ0 : 0 < θ) (K0 : 0 < K) (hp : Picks t θ z a) (mz : ∀ m, Measurable (z m)) {n : ℕ}
    (fin : ∀ m ≤ n, cert B (law B μ a m) ≠ ⊤) (hT : ∀ m ≤ n, Holds B C θ K (d m) t μ a (n + m) m) (h1 : κ + s ≤ 1)
    (hs : ENNReal.ofReal (Real.exp 2) * ∑ m ∈ range (n + 1), (3 * d m + ∫⁻ y, z m y.2 ∂law B μ a m) ≤ κ * ∑ m ∈ range (n + 1), cert B (law B μ a m) + b) (a' : ℕ → Rule S U × G) :
    s * loss B μ a (n + 1) ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (3 * ENNReal.ofReal (Real.exp 2) * loss B μ a' (n + 1)) + b := by
  have hG : G.Nonempty := ⟨_, hk⟩
  have hW := solves_play hG hC
  set pl := place B μ (fun m => (a m).1) (fun m => (a m).2.1) with hpl
  have := clocked (Q := states B G) (F := asPlay C) θ0 K0 (p := pl) (a := a) (fun _ => rfl) (m₀ := n) (N := n + 1) le_rfl (e := fun _ => 0)
    (fun m hm => solves_fin hC (n + m) _ (fin m (by omega))) (fun m hm => by rw [states_least hG]; exact fin m (by omega))
    (fun m hm => hT m (by omega)) (fun m _ x => picks_mean hp mz m _ x) (fun m _ => by rw [add_zero]; exact Play.solves_sound (states_stays hk) hW (n + m) _) h1 (b := b) (by simp only [states_least hG, zero_add]; exact hs)
  refine this.trans (add_le_add (mul_le_mul_right ?_ _) le_rfl)
  calc _ ≤ ENNReal.ofReal (Real.exp 2) * (3 * loss B μ a' (n + 1)) := mul_le_mul_right ((Play.le_best hW n _).trans (mul_le_mul_right (none_under μ a' (n + 1)) _)) _
    _ = _ := by ring

/-! ## By the critic for the whole record -/

lemma best_gives (m : ℕ) (ν : Measure (W × S)) [i : IsProbabilityMeasure ν] : ⨅ x, comes (states B G) (asPlay (fun m ν _ => critic B m ν) (m + 1)) ⟨ν, i⟩ x ≤ word (asPlay fun m ν _ => critic B m ν) m ⟨ν, i⟩ + gives B G m ν :=
  (le_add_tsub (b := ⨅ u, lacks B ν u + critic B (m + 1) (told B ν u)) (a := ⨅ x : Rule S U × G, lacks B ν x.1 + critic B (m + 1) (left (told B ν x.1) x.2.1))).trans (add_le_add (critic_sound (B := B) m ν) le_rfl)

/-- **By the falls of the critic for the whole record** what the states can't help giving away stands in the same sum, beside the errors and the slack. It is the price along THIS agent's life, not that of the memory: such an agent may lose a share of all episodes where another on the same states loses next to nothing (`astray`, see the header). -/
theorem by_record {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (θ0 : 0 < θ) (K0 : 0 < K) (hp : Picks t θ z a) (mz : ∀ m, Measurable (z m))
    (hT : ∀ m < N, Holds B (fun m ν _ => critic B m ν) θ K (d m) t (blank π s₀) a m m) (h1 : κ + s ≤ 1)
    (hs : ∑ m ∈ range N, (gives B G m (law B (blank π s₀) a m) + 3 * d m + ∫⁻ y, z m y.2 ∂law B (blank π s₀) a m) ≤ κ * ∑ m ∈ range N, cert B (law B (blank π s₀) a m) + b) :
    s * loss B (blank π s₀) a N ≤ ((K / θ : ℝ≥0) : ℝ≥0∞) * (3 * full B 1 (blank π s₀) + 6 * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * full B (m + 1) (blank π s₀)) + b := by
  by_cases c : cert B (blank π s₀) = ⊤
  · have e : full B 1 (blank π s₀) = ⊤ := top_unique (c.ge.trans (cert_full _))
    have k : ((K / θ : ℝ≥0) : ℝ≥0∞) ≠ 0 := by exact_mod_cast (div_pos K0 θ0).ne'
    rw [e, ENNReal.mul_top (by norm_num), top_add, ENNReal.mul_top k, top_add]; exact le_top
  have hG : G.Nonempty := ⟨_, (a 0).2.2⟩
  have w := lived_world (B := B) (act := fun m => (a m).1) (wr := fun m => (a m).2.1) (blank_fst π s₀)
  have fc : ∀ m, cert B (law B (blank π s₀) a m) ≠ ⊤ := fun m => ne_top_of_le_ne_top c (full_blank (w m) 0).1
  have := one_life (Q := states B G) (F := asPlay fun m ν _ => critic B m ν) θ0 K0 (p := place B (blank π s₀) (fun m => (a m).1) (fun m => (a m).2.1)) (a := a) (fun _ => rfl) (N := N)
    (fun m _ => critic_fin (fc m) m) (fun m _ => by rw [states_least hG]; exact fc m) hT (fun m _ x => picks_mean hp mz m _ x) (fun m _ => best_gives m _) h1 (b := b) (by simp only [states_least hG]; exact hs)
  refine this.trans (add_le_add (mul_le_mul_right (add_le_add (critic_blank (w 0) one_pos) ?_) _) le_rfl)
  calc _ ≤ ((2 : ℝ≥0) : ℝ≥0∞) * ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (3 * full B (m + 1) (blank π s₀)) :=
        mul_le_mul_right (sum_le_sum fun m _ => mul_le_mul_right (critic_blank (w m) (Nat.lt_succ_self m)) _) _
    _ = _ := by rw [mul_sum, mul_sum]; refine sum_congr rfl fun m _ => ?_; push_cast; ring

lemma full_twice (ν : Measure (W × S)) [IsProbabilityMeasure ν] (hN : 0 < N) : full B (N + 1) ν ≤ 2 * full B N ν := by
  have h : ∀ u, full B (N + 1) ν ≤ lacks B ν u + full B N ν := fun u => (iInf_le _ u).trans (add_le_add le_rfl (by
    have := full_left (B := B) N (told B ν u) (keep (S := S) (O := O)); rwa [kept] at this))
  calc _ ≤ cert B ν + full B N ν := by rw [cert, ENNReal.iInf_add]; exact le_iInf h
    _ ≤ full B N ν + full B N ν := add_le_add ((cert_full _).trans (full_up _ hN)) le_rfl
    _ = _ := (two_mul _).symm

/-- **The other side, for EVERY agent on such states**, whatever it goes by: what the best agent with the whole record loses, and what the states it lives through can't help giving away, together are no more than eight times what it loses. -/
theorem none_less {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (a : ℕ → Rule S U × G) (hN : 0 < N) :
    full B N (blank π s₀) + ∑ m ∈ range N, gives B G m (law B (blank π s₀) a m) ≤ 8 * loss B (blank π s₀) a N := by
  have h1 := no_less (B := B) (π := π) (s₀ := s₀) (G := G) (act := fun m => (a m).1) (fun m => (a m).2.2) N
  have h2 := full_loses (B := B) (blank π s₀) (fun m => (a m).1) (fun m => (a m).2.1) N
  calc _ ≤ loss B (blank π s₀) a N + (loss B (blank π s₀) a N + 3 * (2 * loss B (blank π s₀) a N)) :=
        add_le_add h2 (h1.trans (add_le_add le_rfl (mul_le_mul_right ((full_twice _ hN).trans (mul_le_mul_right h2 _)) _)))
    _ = _ := by ring

/-! ## The circle of rule and law -/

/-- **It closes.** In any body, with any states and writes, there is a fixed rule by state and `m` that is, up to `δ`, its own best answer to the law it makes, ways and writes for all states together; and fixed numbers, told by the state alone, by which it goes exactly and which hold to the true falls with `θ = K = 1`. The law after `m` episodes hangs only on the rules before, so there is nothing to solve for. The numbers are read off the rule. -/
theorem closes {π : Measure W} {s₀ : S} [IsProbabilityMeasure (blank π s₀)] (hG : G.Nonempty) [Nonempty (Rule S U)] (fin : cert B (blank π s₀) ≠ ⊤) (hC : Solves B G C) {δ : ℝ≥0} (hδ : 0 < δ) :
    ∃ (t : Told U O S) (a : ℕ → Rule S U × G), Goes B G C (fun _ => δ) (blank π s₀) (fun m => (a m).1) (fun m => (a m).2.1) ∧
      Picks t 1 (fun _ _ => 0) a ∧ ∀ m, Holds B C 1 1 δ t (blank π s₀) a m m := by
  classical
  obtain ⟨act, wr, h⟩ := agent_exists B G C hG (z := fun _ => (δ : ℝ≥0∞)) (fun _ => by exact_mod_cast hδ) (blank π s₀)
  let a : ℕ → Rule S U × G := fun m => (act m, ⟨wr m, (h m).1⟩)
  let pl := place B (blank π s₀) act wr
  let c : ℕ → ℝ≥0∞ := fun m => comes (states B G) (asPlay C (m + 1)) (pl m) (a m)
  let t : Told U O S := fun m s u k => if u = (act m).1 s ∧ k = (fun o => (wr m).1 (s, o)) then c m else ⊤
  have tm : ∀ m s, t m s ((act m).1 s) (fun o => (wr m).1 (s, o)) = c m := fun m s => ite_eq_left ⟨rfl, rfl⟩
  have w := lived_world (B := B) (act := act) (wr := wr) (blank_fst π s₀)
  refine ⟨t, a, h, fun m s u g => ?_, fun m => ?_⟩
  · rw [mul_zero, add_zero]
    change t m s ((act m).1 s) (fun o => (wr m).1 (s, o)) ≤ _
    rw [tm]
    change _ ≤ ite _ _ _
    split_ifs
    exacts [le_rfl, le_top]
  · have fA : word (asPlay C) m (pl m) ≠ ⊤ := word_fin (solves_fin hC m _ (ne_top_of_le_ne_top fin (full_blank (w m) 0).1))
    have mt : mean t m (law B (blank π s₀) a m) (a m) = c m := by
      change ∫⁻ y, t m y.2 ((act m).1 y.2) (fun o => (wr m).1 (y.2, o)) ∂lived B (blank π s₀) act wr m = c m
      simp only [tm]; rw [lintegral_const, measure_univ, mul_one]
    refine ⟨(word (asPlay C) m (pl m)).toNNReal, a m, fun y => (h m).2 y.1 y.2.1 y.2.2, ?_, ?_⟩
    · rw [mt, ENNReal.coe_toNNReal fA, ENNReal.coe_one, one_mul, one_mul, one_mul, add_comm (c m)]; exact le_self_add
    · rw [mt, ENNReal.coe_toNNReal fA, ENNReal.coe_one, one_mul, one_mul, one_mul, one_mul, add_comm (c m)]; exact le_self_add

/-- And for ANY told numbers there is such an agent, with no law in its hands: where the states can be counted and any write may be made, each state chooses for itself. -/
theorem picks_exists [Countable S] [MeasurableSingletonClass S] [Nonempty U] (t : Told U O S) (hθ : 0 < θ) {z : ℕ → S → ℝ≥0∞} (hz : ∀ m s, 0 < z m s) : ∃ a : ℕ → Rule S U × (Set.univ : Set (Rule (S × O) S)), Picks t θ z a := by
  have : ∀ m s, ∃ x : U × (Set.univ : Set (Rule (S × O) S)), ∀ u, ∀ g : (Set.univ : Set (Rule (S × O) S)), t m s x.1 (fun o => x.2.1.1 (s, o)) ≤ t m s u (fun o => g.1.1 (s, o)) + θ * z m s := fun m s => by
    have : Nonempty (Set.univ : Set (Rule (S × O) S)) := ⟨⟨keep, trivial⟩⟩
    let f : U × (Set.univ : Set (Rule (S × O) S)) → ℝ≥0∞ := fun x => t m s x.1 (fun o => x.2.1.1 (s, o))
    rcases eq_or_ne (⨅ x, f x) ⊤ with c | c
    · exact ⟨Classical.arbitrary _, fun u g => by rw [show t m s u (fun o => g.1.1 (s, o)) = ⊤ from iInf_eq_top.1 c (u, g), top_add]; exact le_top⟩
    · have p0 : (θ : ℝ≥0∞) * z m s ≠ 0 := mul_ne_zero (by exact_mod_cast hθ.ne') (hz m s).ne'
      obtain ⟨x, hx⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right c p0)
      exact ⟨x, fun u g => hx.le.trans (add_le_add (iInf_le f (u, g)) le_rfl)⟩
  choose f hf using this
  refine ⟨fun m => (⟨fun s => (f m s).1, measurable_of_countable _⟩, ⟨⟨fun y => (f m y.1).2.1.1 y, ?_⟩, trivial⟩), fun m s u g => hf m s u g⟩
  exact measurable_from_prod_countable_right fun s => (f m s).2.1.2.comp measurable_prodMk_left
end States

/-! ### … but to close isn't enough -/

section Mute

/-- A coin lies one way for the whole life. An episode guesses it, loses `1` if wrong, and is shown it either way. -/
noncomputable def coin : Body Bool Bool Bool where
  lack x := if x.2 = x.1 then 0 else 1
  meas := Measurable.of_discrete
  see := Kernel.deterministic Prod.fst measurable_fst
  one := inferInstance

/-- Always the same guess, and nothing ever written. -/
def mute (_ : ℕ) : Rule Bool Bool × (Set.univ : Set (Rule (Bool × Bool) Bool)) := (⟨fun _ => true, measurable_const⟩, ⟨keep, trivial⟩)

/-- To hold what was shown. -/
def look : Rule (Bool × Bool) Bool := ⟨Prod.snd, measurable_snd⟩

instance (s : Bool) : IsProbabilityMeasure (blank even s) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance

lemma half_lacks (s : Bool) (u : Rule Bool Bool) : lacks coin (blank even s) u = 2⁻¹ := by
  rw [lacks, blank, lintegral_map Measurable.of_discrete (by fun_prop), even]
  cases h : u.1 s <;> simp [coin, h]

lemma mute_law (m : ℕ) : law coin (blank even false) mute m = blank even false := by
  induction m with
  | zero => rfl
  | succ m ih => rw [law, lived, ← law, ih]; exact kept _ _

lemma look_knows (ν : Measure (Bool × Bool)) [IsProbabilityMeasure ν] (u : Rule Bool Bool) : lacks coin (left (told coin ν u) look) ⟨id, measurable_id⟩ = 0 := by
  rw [lacks, lint_left _ _ Measurable.of_discrete]
  refine (lint_told ν u (F := fun x : Bool × (Bool × Bool) => coin.lack (x.1, look.1 x.2)) Measurable.of_discrete).trans ?_
  simp [coin, look, Kernel.deterministic_apply]

lemma look_none {C : Says Bool Bool} (hC : Solves coin Set.univ C) (m : ℕ) (ν : Measure (Bool × Bool)) [IsProbabilityMeasure ν] (u : Rule Bool Bool) : C m (left (told coin ν u) look) = 0 := by
  have h : cert coin (left (told coin ν u) look) = 0 := le_antisymm ((iInf_le _ _).trans (look_knows ν u).le) zero_le
  refine le_antisymm ((hC m _).trans_le ((min_le_left _ _).trans ?_)) zero_le
  rw [h, mul_zero]

/-- **A rule that is its own best answer, and loses half of all episodes for ever.** The critic says `1/2`, always.
1. That is nowhere less than what the equation's critic says, whatever the agent has done;
2. it is exactly that at every law the agent itself makes;
3. by it the agent's way and write, of all ways and writes for all states together, are the best at every law it makes;
4. no other ways do better with these writes, and no other writes with these ways.
5. Yet it loses `N / 2`, where another on the same two states loses `1 / 2` in all.
What is wrong is only what is told of a write it doesn't make: that it takes nothing off. -/
theorem closed_and_blind {C : Says Bool Bool} (hC : Solves coin Set.univ C) :
    (∀ m (ν : Measure (Bool × Bool)) [IsProbabilityMeasure ν], ν.map Prod.fst = even → C m ν ≤ 2⁻¹) ∧
    (∀ m, C m (law coin (blank even false) mute m) = 2⁻¹) ∧
    Goes coin Set.univ (fun _ _ _ => 2⁻¹) (fun _ => 0) (blank even false) (fun m => (mute m).1) (fun m => (mute m).2.1) ∧
    (∀ (act : ℕ → Rule Bool Bool) (wr : ℕ → Rule (Bool × Bool) Bool) (N : ℕ), N * (2⁻¹ : ℝ≥0∞) ≤ loses coin (blank even false) act (fun m => (mute m).2.1) N ∧ N * (2⁻¹ : ℝ≥0∞) ≤ loses coin (blank even false) (fun m => (mute m).1) wr N) ∧
    ∀ N, loss coin (blank even false) mute N = N * 2⁻¹ ∧ ∃ act wr, loses coin (blank even false) act wr N ≤ 2⁻¹ := by
  have up : ∀ m (ν : Measure (Bool × Bool)) [IsProbabilityMeasure ν], ν.map Prod.fst = even → C m ν ≤ 2⁻¹ := fun m ν _ hν => by
    refine (hC m ν).trans_le ((min_le_right _ _).trans ((iInf_le _ (⟨fun _ => true, measurable_const⟩, ⟨look, trivial⟩)).trans ?_))
    rw [look_none hC, add_zero]
    have e : lacks coin ν ⟨fun _ => true, measurable_const⟩ = ∫⁻ w, coin.lack (w, true) ∂ν.map Prod.fst := by rw [lintegral_map Measurable.of_discrete measurable_fst]; rfl
    rw [e, hν, even]; simp [coin]
  have : Nonempty (Rule Bool Bool) := ⟨⟨id, measurable_id⟩⟩
  have cb : cert coin (blank even false) = 2⁻¹ := by simp only [cert, half_lacks]; exact iInf_const
  have same : ∀ act : ℕ → Rule Bool Bool, ∀ m, lived coin (blank even false) act (fun m => (mute m).2.1) m = blank even false := fun act m => by
    induction m with
    | zero => rfl
    | succ m ih => rw [lived, ih]; exact kept _ _
  have one : ∀ act : ℕ → Rule Bool Bool, ∀ N, loses coin (blank even false) act (fun m => (mute m).2.1) N = N * 2⁻¹ := fun act N => by
    simp only [loses, same, half_lacks, sum_const, card_range, nsmul_eq_mul]
  refine ⟨up, fun m => ?_, fun m => ⟨trivial, fun u g _ => ?_⟩, fun act wr N => ⟨(one act N).ge, ?_⟩, fun N => ⟨one _ N, fun _ => ⟨id, measurable_id⟩, fun _ => look, ?_⟩⟩
  · have key : ∀ (ν : Measure (Bool × Bool)) [IsProbabilityMeasure ν], ν = blank even false → C m ν = 2⁻¹ := fun ν _ h => ?_
    · exact key _ (mute_law m)
    subst h
    refine le_antisymm (up m _ (blank_fst even false)) ((le_min ?_ (le_iInf fun x => ?_)).trans_eq (hC m _).symm)
    · rw [cb]; exact le_mul_of_one_le_left' (by exact_mod_cast Nat.succ_pos m)
    · rw [half_lacks]; exact le_self_add
  · have e : lived coin (blank even false) (fun m => (mute m).1) (fun m => (mute m).2.1) m = blank even false := mute_law m
    refine (add_le_add (le_of_eq ?_) le_rfl).trans le_self_add
    rw [e, half_lacks, half_lacks]
  · rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun m _ => le_of_eq ?_
    have w := lived_world (B := coin) (act := fun m => (mute m).1) (wr := wr) (blank_fst even false) m
    have e : lacks coin (lived coin (blank even false) (fun m => (mute m).1) wr m) (mute m).1 = ∫⁻ w, coin.lack (w, true) ∂(lived coin (blank even false) (fun m => (mute m).1) wr m).map Prod.fst := by rw [lintegral_map Measurable.of_discrete measurable_fst]; rfl
    rw [e, w, even]; simp [coin]
  · rcases N with _ | N
    · simp [loses]
    rw [loses, sum_range_succ']
    have : ∀ m, lacks coin (lived coin (blank even false) (fun _ => ⟨id, measurable_id⟩) (fun _ => look) (m + 1)) ⟨id, measurable_id⟩ = 0 := fun m => look_knows _ _
    simp only [this, sum_const_zero, zero_add]
    exact (half_lacks false _).le
end Mute

/-! ## The log, and the clock -/

section Ladders

/-- After `k` episodes one loses `1 / (k + 1)`, or `3` once and then nothing ever again. -/
noncomputable def slope : Play (Option ℕ) (fun _ => Bool) where
  cost p x := match p, x with
    | none, _ => 0
    | some k, false => ((k + 1 : ℕ) : ℝ≥0∞)⁻¹
    | some _, true => 3
  next p x := match p, x with
    | none, _ => none
    | some k, false => some (k + 1)
    | some _, true => none

lemma slope_least (k : ℕ) : slope.least (some k) ≤ ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ := iInf_le (fun x => slope.cost (some k) x) false

lemma log_sum (N : ℕ) : Real.log (N + 1 : ℕ) ≤ ∑ m ∈ range N, ((m + 1 : ℕ) : ℝ)⁻¹ := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [sum_range_succ]
    have n1 : (0 : ℝ) < (N + 1 : ℕ) := by positivity
    have h := Real.log_le_sub_one_of_pos (x := ((N + 1 + 1 : ℕ) : ℝ) / (N + 1 : ℕ)) (by positivity)
    rw [Real.log_div (by positivity) (by positivity)] at h
    have e : ((N + 1 + 1 : ℕ) : ℝ) / (N + 1 : ℕ) - 1 = ((N + 1 : ℕ) : ℝ)⁻¹ := by field_simp; push_cast; ring
    linarith

/-- **The log of the bound is really lost, by going by the exact equation**: here every agent that does, up to a slack under `1`, loses `log (N + 1)` or more, and the best way through never more than `3`. In every doubling of the life it waits once more, for in as many episodes as it has lived waiting costs less than `3`. No chance in it. -/
theorem log_lost : slope.Stays ∧ ∀ W, slope.Solves W → ∀ z : ℕ → ℝ≥0∞, (∀ m, z m < 1) → ∀ (p : ℕ → Option ℕ) (a : ∀ _ : ℕ, Bool), p 0 = some 0 → slope.Life p a → slope.Goes W 0 z p a →
    ∀ N : ℕ, ENNReal.ofReal (Real.log (N + 1 : ℕ)) ≤ ∑ m ∈ range N, slope.cost (p m) (a m) ∧ slope.best N (some 0) ≤ 3 := by
  have l0 : slope.least none = 0 := le_antisymm (iInf_le (fun x => slope.cost none x) false) zero_le
  constructor
  · rintro (_ | k) x
    · exact ⟨x, le_rfl, le_rfl⟩
    · cases x with
      | true => exact ⟨true, le_rfl, l0.trans_le zero_le⟩
      | false =>
        refine ⟨false, le_rfl, (slope_least (k + 1)).trans (le_iInf fun x => ?_)⟩
        cases x with
        | false => exact ENNReal.inv_le_inv.2 (by exact_mod_cast Nat.le_succ _)
        | true => exact (part_le _).trans (show (1 : ℝ≥0∞) ≤ 3 by norm_num)
  intro W hW z hz p a h0 hl hg N
  have W1 : ∀ k, W k (some k) ≤ 1 := fun k => (hW k _).trans_le ((min_le_left _ _).trans ((mul_le_mul_right (slope_least k) _).trans (ENNReal.mul_inv_le_one _)))
  have step : ∀ m, p m = some m → a m = false := fun m hm => by
    by_contra c
    rw [Bool.not_eq_false] at c
    have h := hg m false
    rw [hm, c] at h
    simp only [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h
    have h2 : (3 : ℝ≥0∞) ≤ 1 + 1 + z m := (le_self_add.trans h).trans (add_le_add (add_le_add (part_le m) (W1 (m + 1))) le_rfl)
    have h3 : (1 : ℝ≥0∞) + 1 + z m < 3 := by
      calc _ < (1 : ℝ≥0∞) + 1 + 1 := ENNReal.add_lt_add_left (by norm_num) (hz m)
        _ = 3 := by norm_num
    exact absurd h2 (not_le.2 h3)
  have at_ : ∀ m, p m = some m := fun m => by
    induction m with
    | zero => exact h0
    | succ m ih => rw [hl m, step m ih, ih]; rfl
  refine ⟨?_, ?_⟩
  · have e : ∀ m, slope.cost (p m) (a m) = ENNReal.ofReal (((m + 1 : ℕ) : ℝ)⁻¹) := fun m => by
      rw [step m (at_ m), at_ m, ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]; rfl
    simp only [e]
    rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
    refine ENNReal.ofReal_le_ofReal (log_sum N)
  · have n0 : ∀ n, slope.best n none = 0 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => exact le_antisymm ((iInf_le _ false).trans (by change (0 : ℝ≥0∞) + slope.best n none ≤ 0; rw [ih, add_zero])) zero_le
    cases N with
    | zero => exact zero_le
    | succ N => exact (iInf_le _ true).trans (by change (3 : ℝ≥0∞) + slope.best N none ≤ 3; rw [n0, add_zero])

/-- Three places: a clue is held (`0`), lost (`1`), used (`2`). An episode loses `1` till it is used, and to use it costs `c` once. To drop it saves nothing. -/
def hint (c : ℝ≥0∞) : Play (Fin 3) (fun _ => Fin 3) where
  cost p x := if p = 2 then 0 else if p = 0 ∧ x = 2 then c else 1
  next p x := if p = 0 then x else p

/-- **The clock helps for as long as it says, and no longer.** Whatever the clock `m₀` the start is counted as, there is a play, with a start that knows something, where an agent by the exact equation loses `N` in `N` episodes, and another never more than `m₀ + 3`. -/
theorem no_longer (m₀ : ℕ) : ∃ (Q : Play (Fin 3) (fun _ => Fin 3)) (W : ℕ → Fin 3 → ℝ≥0∞) (p : ℕ → Fin 3) (a : ℕ → Fin 3), Q.Stays ∧ Q.Solves W ∧ Q.Life p a ∧
    (∀ m x, Q.cost (p m) (a m) + W (m₀ + m + 1) (p (m + 1)) ≤ Q.cost (p m) x + W (m₀ + m + 1) (Q.next (p m) x)) ∧
    ∀ N : ℕ, ∑ m ∈ range N, Q.cost (p m) (a m) = N ∧ Q.best N (p 0) ≤ ((m₀ + 3 : ℕ) : ℝ≥0∞) := by
  set c : ℝ≥0∞ := ((m₀ + 3 : ℕ) : ℝ≥0∞) with hc
  have c1 : 1 ≤ c := by rw [hc]; exact_mod_cast (by omega : 1 ≤ m₀ + 3)
  have c01 : (hint c).cost 0 1 = 1 := by simp [hint]
  have c02 : (hint c).cost 0 2 = c := by simp [hint]
  have c00 : (hint c).cost 0 0 = 1 := by simp [hint]
  have c1x : ∀ x, (hint c).cost 1 x = 1 := fun x => by simp [hint]
  have c2x : ∀ x, (hint c).cost 2 x = 0 := fun x => by simp [hint]
  have n0 : ∀ x, (hint c).next 0 x = x := fun x => by simp [hint]
  have n1 : ∀ x, (hint c).next 1 x = 1 := fun x => by simp [hint]
  have n2 : ∀ x, (hint c).next 2 x = 2 := fun x => by simp [hint]
  have l1 : (hint c).least 1 = 1 := by simp only [Play.least, c1x, iInf_const]
  have l2 : (hint c).least 2 = 0 := by simp only [Play.least, c2x, iInf_const]
  have l0 : (hint c).least 0 = 1 := le_antisymm ((iInf_le _ 0).trans c00.le) (le_iInf fun x => by fin_cases x; exacts [c00.ge, c01.ge, c1.trans c02.ge])
  have p1 : ∀ (n : ℕ) (X : ℝ≥0∞), (hint c).plan n X 1 = n + X := fun n X => by
    induction n with
    | zero => simp [Play.plan, l1]
    | succ n ih => simp only [Play.plan, c1x, n1, ih, iInf_const]; push_cast; ring
  have p0 : ∀ (n : ℕ) (X : ℝ≥0∞), min (n + X) c ≤ (hint c).plan n X 0 := fun n X => by
    induction n with
    | zero => simp [Play.plan, l0]
    | succ n ih =>
      refine le_iInf fun x => ?_
      rw [n0]
      fin_cases x
      · change _ ≤ (hint c).cost 0 0 + (hint c).plan n X 0
        rw [c00]
        refine le_trans ?_ (add_le_add le_rfl ih)
        rw [← min_add_add_left]
        exact min_le_min (le_of_eq (by push_cast; ring)) le_add_self
      · change _ ≤ (hint c).cost 0 1 + (hint c).plan n X 1
        rw [c01, p1]; exact (min_le_left _ _).trans (le_of_eq (by push_cast; ring))
      · change _ ≤ (hint c).cost 0 2 + (hint c).plan n X 2
        rw [c02]; exact (min_le_right _ _).trans le_self_add
  have W1 : ∀ k : ℕ, (hint c).own k 1 ≤ (k + 1 : ℕ) := fun k => (iInf_le _ 0).trans (by rw [p1]; simp)
  have W0 : ∀ k : ℕ, ((k + 1 : ℕ) : ℝ≥0∞) ≤ c → ((k + 1 : ℕ) : ℝ≥0∞) ≤ (hint c).own k 0 := fun k hk => le_iInf fun n => (le_min (by exact_mod_cast (by omega : k + 1 ≤ n + (k + 1 + n))) hk).trans (p0 n _)
  let p : ℕ → Fin 3 := fun m => if m = 0 then 0 else 1
  have pz : p 0 = 0 := rfl
  have ps : ∀ m, p (m + 1) = 1 := fun m => rfl
  refine ⟨hint c, (hint c).own, p, fun _ => 1, fun q x => ?_, Play.own_solves, fun m => ?_, fun m x => ?_, fun N => ⟨?_, ?_⟩⟩
  · refine ⟨x, le_rfl, ?_⟩
    fin_cases q
    · change (hint c).least ((hint c).next 0 x) ≤ (hint c).least 0
      rw [n0, l0]; fin_cases x; exacts [l0.le, l1.le, l2.trans_le zero_le]
    · change (hint c).least ((hint c).next 1 x) ≤ _; rw [n1]; exact le_rfl
    · change (hint c).least ((hint c).next 2 x) ≤ _; rw [n2]; exact le_rfl
  · cases m with
    | zero => rw [ps, pz, n0]
    | succ m => rw [ps, ps, n1]
  · cases m with
    | zero =>
      rw [ps, pz, c01, n0, add_zero]
      have h1 : 1 + (hint c).own (m₀ + 1) 1 ≤ ((m₀ + 3 : ℕ) : ℝ≥0∞) := (add_le_add le_rfl (W1 (m₀ + 1))).trans (le_of_eq (by push_cast; ring))
      refine h1.trans ?_
      fin_cases x
      · change _ ≤ (hint c).cost 0 0 + (hint c).own (m₀ + 1) 0
        rw [c00]
        exact (le_of_eq (by push_cast; ring)).trans (add_le_add le_rfl (W0 (m₀ + 1) (by rw [hc]; exact_mod_cast (by omega : m₀ + 1 + 1 ≤ m₀ + 3))))
      · change _ ≤ (hint c).cost 0 1 + (hint c).own (m₀ + 1) 1
        rw [c01]
        refine (le_of_eq (by push_cast; ring)).trans (add_le_add le_rfl (?_ : ((m₀ + 1 + 1 : ℕ) : ℝ≥0∞) ≤ _))
        exact le_iInf fun n => by rw [p1]; exact_mod_cast (by omega : m₀ + 1 + 1 ≤ n + (m₀ + 1 + 1 + n))
      · change _ ≤ (hint c).cost 0 2 + (hint c).own (m₀ + 1) 2
        rw [c02]; exact le_self_add
    | succ m => rw [ps, ps, c1x, c1x, n1]
  · have : ∀ m, (hint c).cost (p m) 1 = 1 := fun m => by cases m; exacts [c01, c1x 1]
    simp [this]
  · have b2 : ∀ n, (hint c).best n 2 = 0 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => simp only [Play.best, c2x, n2, ih, add_zero, iInf_const]
    cases N with
    | zero => exact zero_le
    | succ N =>
      refine (iInf_le _ (2 : Fin 3)).trans ?_
      rw [pz, c02, n0, b2, add_zero]
end Ladders

end OneTheorem
end Bamdp

#print axioms Bamdp.OneTheorem.one_step
#print axioms Bamdp.OneTheorem.paid
#print axioms Bamdp.OneTheorem.one_life
#print axioms Bamdp.OneTheorem.clocked
#print axioms Bamdp.OneTheorem.none_under
#print axioms Bamdp.OneTheorem.one_theorem
#print axioms Bamdp.OneTheorem.beside_any
#print axioms Bamdp.OneTheorem.from_any
#print axioms Bamdp.OneTheorem.by_record
#print axioms Bamdp.OneTheorem.none_less
#print axioms Bamdp.OneTheorem.closes
#print axioms Bamdp.OneTheorem.picks_exists
#print axioms Bamdp.OneTheorem.look_knows
#print axioms Bamdp.OneTheorem.closed_and_blind
#print axioms Bamdp.OneTheorem.log_lost
#print axioms Bamdp.OneTheorem.no_longer
