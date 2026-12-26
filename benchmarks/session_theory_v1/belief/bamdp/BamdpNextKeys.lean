import BamdpEpisodes
import BamdpPricedEpisodes

/-!
# A critic that holds what the held way meets, and nothing of the pay

Episodes of `H` acts (`Episodes.Clock`), moves known, pay unknown and near linear in a key `φ`. `Ψ` (`met`) is the mean sum of keys from a place and an act on, by the way of acting that is held. It is read by today's belief. Known kin, from memory: Dayan 1993, Barreto et al. 2017.

**In short.** For the held way `Ψ` never goes stale, whatever the body. But bettered once an episode, a way needs up to `H` episodes to be the best plan, and that may be owed again whenever the best told plan changes (`paid_each_time`; also computed for this agent, 47939); the bound charges it at every fall. Names not found here are in `review/untilwrong/UntilWrongNextKeys.lean`. The bound has `R H · H` for each time a determinant falls by `κ`; a sure world with `d` rooms takes about `d R H² / 4` from an agent of this kind. The same sweep that makes `Ψ` follow the new way can better it at each place as it goes back from the last act: then it is the plan (`swept`), at the same work, and the lag is gone. One such sweep finds it from any way (`pass_plan`, `pass_fixed`, `once_pass`).

**1. Read by today's belief.** `met_reads`: any keys, any body, any belief, no error. `told_exactly`: with all products of two entries of the key it tells the mean pay and a price `φ · G φ`.

**2. One bettering an episode.**
* `better_reads`: it takes `Ψ` and the belief, no more. `never_worse`: at today's belief, from any place. `mended`: after `j` betterings by one belief the way is the best plan wherever at most `j` acts are left. So it can't stick while the belief stays, and `H` are enough (`settles`).
* `once`, `once_sure`: the loss against any agent in one world, for a filter written at each act whose belief is held for the way until a determinant has fallen by `κ`:
  `N (θ + 2 ζ) + R H J / log (1 + R H θ / (κ v E)) + R H (H + (H - 1) J / log κ) + R`, `J = d log (1 + N B / (d v))`.
  Beside `episodes`: `κ` within the log, and the third term. The price is `E / (2 θ) · P`, uncut, so `Ψ` tells it; with sure moves that costs nothing, else `R H` before the log becomes `H` times the most that can be hoped of an act.
* `paid_each_time`: halls that can be crossed one way only, a room at the end of each. All corners of the halls hold "cross to the room thought best". When it is found empty they are all wrong at once, and are mended one place an episode, from the end. `d C - 1` whole episodes earn nothing.
* `follows`: a belief that moves each episode, not held: behind by `2 H` times what the told pay has moved (its greatest move at any act) in the last `H` episodes. Over a life `2 H²` times all it moves.

**3. `Ψ` kept only nearly.** `ε`: by how much `Ψ`, told by the belief, misses its own next word, in units of an act's pay (`off`, `off_reads`).
* As a value it is wrong by `ε` times the acts left (`off_adds`). In the choice that isn't lost: `errs_settled`: `2 ε` an act, where the held way is what `Ψ` tells most of, or where the next word is taken by the best told act there. Errors count only where `Ψ` tells too much on the own way or too little on the best plan's (`errs_where`). The second may lie where the agent never goes (`unseen`), so `ε` can't be read off own data. `OnePass` has `2 (|χ| C + 1) ε` an act.
* `errs`: else the gap between the two is added, where the best plan goes. `follows` bounds it: `(H + 1) ε` an act while the way still changes. Whether that is met isn't shown.
* `ε` is after the belief is put in: a miss of `η` in every number of `Ψ` is up to `η (Σ |m| + Σ |G|)`, and `G` is large at first (`E / (2 θ)`, last column below). When the belief changes, the same miss is told anew.

**4. Size.** `d + d (d + 1) / 2` numbers for each place and act (`pair` holds both halves).
* `few_reads`: `d + r + 1` if the price is `r` fixed directions and one rate for the rest. A rate that must cover the rest falls only as fast as the least known of it. If the directions turn with the belief, their numbers go stale. With one entry of the key at a time, as in a table, all products but the squares are 0: `2 d`.
* `price_stale`: the price kept as ONE number beside `Ψ` is off by what `G` has moved, over all acts left. A `G` that has only fallen leaves it too high, so still hopeful. If the belief is held until a determinant falls by `κ`, that number is stale only then, when the way is too; one more sweep of the held way mends it. So `d + 1` numbers do for `once` (by hand); what is given up is that nothing is stale.

**5. With the price of an honest belief** (`PricedEpisodes`).
* "Better than the held way" isn't enough for `priced_loses`: its proof holds the way lived against two others, the best by the mean and one that asks well, and a poor held way may be far behind both. `nearly_loses`: what each episode's way is short of the best looked at, by its own price, is owed once, with factor `ρ`, and nothing else changes. `follows` says how short that is: by what `m` and `G` have moved in `H` episodes.
* `G` by the `F` of the held way: `F` is the second half of `Ψ` at the start, so no more is kept. But it is circular: `goes_round`, two ways each bettered into the other at one belief (also for the price itself, `goes_round_real`; its cost isn't shown). `mended` then says nothing, as what is told moves with the way. It ends if `F` is taken when the belief changes and held with it: then `(m, G)` is one belief like any other. Whether `priced_loses` holds with that `F` is open there also.

**What it does not say.**
* `once` is not a bound for the agent with the honest price, nor is `paid_each_time` a world for the filter: its agent is told `p j` of a room until it has been there, and then what it pays.
* No agent but this one is shown to pay the lag. More betterings between two episodes divide it, and the swept way has none: `many` and `once_pass`. The rows `s = 30` and `s = 1` below are that.
* That `Ψ` follows the new way is taken as done between two episodes. That is a sweep over all places and acts, `d + d²` numbers each, where the plan needs one number. With endless places something must be fitted, and `ε` is all that is said of it.
* The way is a function of the place and the acts left. Losses in the mean over what is shown. `θ`, `E`, `κ` are told the agent.

**Sizes**, over `R N`, `H = 1000`, `Y = 0.1`, `R = 2`, `S = B = 1`, `ζ = 0`, best `v`, `θ`, `κ`. Computed, not proved. `-`: above 1, says nothing. `slots_loss` is with exact keys and `C = 1000`, from its file.

  | | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `10⁹` | `d = 64`: `10⁶` | `10⁷` | `10⁸` | `10⁹` |
  |---|---|---|---|---|---|---|---|---|
  | `episodes` | 0.05 | 0.011 | 0.003 | 0.0009 | 0.22 | 0.05 | 0.014 | 0.004 |
  | `slots_loss` | 0.16 | 0.026 | 0.005 | | 0.86 | 0.14 | 0.03 | |
  | `once`, sure, `s = 1` (bettered as it is swept) | 0.05 | 0.011 | 0.003 | 0.0009 | 0.22 | 0.05 | 0.014 | 0.004 |
  | `once`, any moves, `s = 1` | 0.15 | 0.05 | 0.019 | 0.007 | 0.38 | 0.14 | 0.05 | 0.018 |
  | `once`, sure, `s = 30` | 0.95 | 0.16 | 0.027 | 0.005 | - | 0.72 | 0.13 | 0.025 |
  | `once_sure`, `s = 1000` | - | - | 0.31 | 0.05 | - | - | - | 0.23 |
  | taken by the halls, `d H² / (4 N)`, rooms near `R` (by `paid_each_time`) | all | 0.25 | 0.025 | 0.0025 | all | all | 0.16 | 0.016 |
  | `E / (2 θ)` at the best `θ`, `s = 1`, sure | 66 | 370 | 1700 | 6700 | 10 | 58 | 270 | 1100 |
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NextKeys
open Ladder hiding best best_top
open LossyMemory Account HeldPlan
open Episodes hiding kept

/-! ### What a held way meets -/

section Keys
variable {G A X ι : Type*} [Fintype X] [Fintype ι] {Q : Map G A X}


/-- **Keys met**: the mean of the sum of the keys, from this act on, with `n` acts after it by the way `π`. No pay is in it. -/
noncomputable def met (Q : Map G A X) (f : G → A → ι → ℝ) (π : G → A) : ℕ → G → A → ι → ℝ
  | 0, g, a => f g a
  | n + 1, g, a => f g a + ∑ x, Q.c g a x • met Q f π n (Q.go g a x) (π (Q.go g a x))

/-- **Told by today's belief it errs by nothing**, whatever is believed, for any body and any way that is held: the told pay of this act and of the `n` after it. -/
theorem met_reads (f : G → A → ι → ℝ) (π : G → A) (b : ι → ℝ) : ∀ n g a, met Q f π n g a ⬝ᵥ b = f g a ⬝ᵥ b + ∑ x, Q.c g a x * along Q (fun _ => π) (fun g a => f g a ⬝ᵥ b) n (Q.go g a x)
  | 0, g, a => by simp [met, along]
  | n + 1, g, a => by
    rw [met, add_dotProduct, sum_dotProduct]
    refine congrArg _ (sum_congr rfl fun x _ => ?_)
    rw [smul_dotProduct, met_reads f π b n, smul_eq_mul, along]

variable {k : Type*} [Fintype k]
/-- The key, and all products of two of its numbers. -/
def pair (f : k → ℝ) : k ⊕ k × k → ℝ := Sum.elim f fun p => f p.1 * f p.2
/-- What is believed: the mean, and the matrix of the price. -/
def both (m : k → ℝ) (P : Matrix k k ℝ) : k ⊕ k × k → ℝ := Sum.elim m fun p => P p.1 p.2

/-- **A price that is a square is told too.** -/
lemma pair_both (f m : k → ℝ) (P : Matrix k k ℝ) : pair f ⬝ᵥ both m P = f ⬝ᵥ m + f ⬝ᵥ P *ᵥ f := by
  simp only [pair, both, dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type, mulVec, mul_sum]
  exact congrArg _ (sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring)

/-- The key, its square along each of a few directions, and its length squared. -/
def few {r : Type*} (q : r → k → ℝ) (f : k → ℝ) : k ⊕ r ⊕ Unit → ℝ := Sum.elim f (Sum.elim (fun i => (q i ⬝ᵥ f) ^ 2) fun _ => f ⬝ᵥ f)

/-- **A price with few directions needs few numbers**: one for each direction kept, and one for all the rest at one rate. The directions are in the keys, so they may not turn; the rates may move as they like. -/
lemma few_reads {r : Type*} [Fintype r] [DecidableEq k] (q : r → k → ℝ) (f m : k → ℝ) (e : r → ℝ) (s : ℝ) :
    few q f ⬝ᵥ Sum.elim m (Sum.elim e fun _ => s) = f ⬝ᵥ m + f ⬝ᵥ (∑ i, e i • vecMulVec (q i) (q i) + s • (1 : Matrix k k ℝ)) *ᵥ f := by
  have h : ∀ i, f ⬝ᵥ (e i • vecMulVec (q i) (q i)) *ᵥ f = (q i ⬝ᵥ f) ^ 2 * e i := fun i => by
    rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
    simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, dotProduct_comm f (q i)]; ring
  rw [add_mulVec, sum_mulVec, dotProduct_add, dotProduct_sum, smul_mulVec, one_mulVec, dotProduct_smul, sum_congr rfl fun i _ => h i]
  simp only [few, dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, univ_unique, sum_singleton, smul_eq_mul]
  ring

variable [Fintype A] [Nonempty A]
lemma along_congr {β : ℕ → G → A} {e e' : G → A → ℝ} (h : ∀ g a, e g a = e' g a) (n g) : along Q β e n g = along Q β e' n g := by
  rw [show e = e' from funext fun g => funext fun a => h g a]

lemma along_add (β : ℕ → G → A) (e e' : G → A → ℝ) : ∀ n g, along Q β (fun g a => e g a + e' g a) n g = along Q β e n g + along Q β e' n g
  | 0, _ => by simp [along]
  | n + 1, g => by simp only [along, along_add β e e' n, mul_add, sum_add_distrib]; ring

lemma along_mul (β : ℕ → G → A) (c : ℝ) (e : G → A → ℝ) : ∀ n g, along Q β (fun g a => c * e g a) n g = c * along Q β e n g
  | 0, _ => by simp [along]
  | n + 1, g => by simp only [along, along_mul β c e n, mul_add, mul_sum]; exact congrArg _ (sum_congr rfl fun x _ => by ring)

lemma along_sub (β : ℕ → G → A) (e e' : G → A → ℝ) (n g) : along Q β (fun g a => e g a - e' g a) n g = along Q β e n g - along Q β e' n g := by
  have h := along_add (Q := Q) β (fun g a => e g a - e' g a) e' n g
  simp only [sub_add_cancel] at h; linarith

lemma along_mono {β : ℕ → G → A} {e e' : G → A → ℝ} (h : ∀ g a, e g a ≤ e' g a) (n g) : along Q β e n g ≤ along Q β e' n g := by
  have h1 := along_le (Q := Q) (β := β) (e := fun g a => e g a - e' g a) (s := 0) (fun g a => by linarith [h g a]) n g
  rw [along_sub, mul_zero] at h1; linarith

lemma along_const (β : ℕ → G → A) (c : ℝ) : ∀ n g, along Q β (fun _ _ => c) n g = n * c
  | 0, _ => by simp [along]
  | n + 1, g => by simp only [along, along_const β c n, ← sum_mul, Q.one]; push_cast; ring

/-- **The one line of it**: the told worth of the held way, pay by the mean and a price that is a square of the key, is read from what it meets by `(m, P)`. -/
theorem told_exactly (φ : G → A → k → ℝ) (π : G → A) (m : k → ℝ) (P : Matrix k k ℝ) (n g) :
    met Q (fun g a => pair (φ g a)) π n g (π g) ⬝ᵥ both m P = along Q (fun _ => π) (fun g a => φ g a ⬝ᵥ m + φ g a ⬝ᵥ P *ᵥ φ g a) (n + 1) g := by
  rw [met_reads]; simp only [pair_both]; rw [along]

/-- **The price kept as one number beside it goes stale**: by what the price's matrix has moved, over all acts left. -/
theorem price_stale (φ : G → A → k → ℝ) (π : G → A) (m : k → ℝ) (P P' : Matrix k k ℝ) (n g) :
    met Q φ π n g (π g) ⬝ᵥ m + along Q (fun _ => π) (fun g a => φ g a ⬝ᵥ P *ᵥ φ g a) (n + 1) g - along Q (fun _ => π) (fun g a => φ g a ⬝ᵥ m + φ g a ⬝ᵥ P' *ᵥ φ g a) (n + 1) g =
      along Q (fun _ => π) (fun g a => φ g a ⬝ᵥ (P - P') *ᵥ φ g a) (n + 1) g := by
  have h : met Q φ π n g (π g) ⬝ᵥ m = along Q (fun _ => π) (fun g a => φ g a ⬝ᵥ m) (n + 1) g := by rw [met_reads, along]
  rw [h, along_add, along_congr (e := fun g a => φ g a ⬝ᵥ (P - P') *ᵥ φ g a) (e' := fun g a => φ g a ⬝ᵥ P *ᵥ φ g a - φ g a ⬝ᵥ P' *ᵥ φ g a) (fun g a => by rw [sub_mulVec, dotProduct_sub]), along_sub]; ring
end Keys

/-! ### One bettering -/

section Better
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {H : ℕ} {left : G → ℕ}

/-- An act, and then the held way for what is left of the episode. -/
noncomputable def look (Q : Map G A X) (left : G → ℕ) (u : G → A → ℝ) (π : G → A) (g : G) (a : A) : ℝ := u g a + ∑ x, Q.c g a x * along Q (fun _ => π) u (left g) (Q.go g a x)
/-- The act told most of, if the held way is kept after it. -/
noncomputable def better (Q : Map G A X) (left : G → ℕ) (u : G → A → ℝ) (π : G → A) (g : G) : A := best (look Q left u π) g

/-- **It is done by what is met and the belief alone.** -/
theorem better_reads {ι : Type*} [Fintype ι] (f : G → A → ι → ℝ) (b : ι → ℝ) (π : G → A) : better Q left (fun g a => f g a ⬝ᵥ b) π = best fun g a => met Q f π (left g) g a ⬝ᵥ b := by
  have h : look Q left (fun g a => f g a ⬝ᵥ b) π = fun g a => met Q f π (left g) g a ⬝ᵥ b := funext fun g => funext fun a => (met_reads f π b _ g a).symm
  exact funext fun g => by rw [better, h]

lemma tick_sum (K : Clock Q H left) {f f' : G → ℝ} {n : ℕ} (g a) (hn : left g = n) (h : ∀ g', left g' + 1 = n → f g' ≤ f' g') (h0 : n = 0 → ∀ g', f g' ≤ f' g') : ∑ x, Q.c g a x * f (Q.go g a x) ≤ ∑ x, Q.c g a x * f' (Q.go g a x) :=
  sum_le_sum fun x _ => by
    rcases (Q.nn g a x).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · refine mul_le_mul_of_nonneg_left ?_ e.le
      rcases Nat.eq_zero_or_pos n with e' | e'
      · exact h0 e' _
      · exact h _ (hn ▸ K.tick g a x e (hn ▸ e'))

/-- **At today's belief the bettered way is never worse**, from any place. -/
theorem never_worse (K : Clock Q H left) (u : G → A → ℝ) (π : G → A) : ∀ n g, left g + 1 = n → along Q (fun _ => π) u n g ≤ along Q (fun _ => better Q left u π) u n g
  | 0, _, h => by omega
  | n + 1, g, h => by
    have hn : left g = n := by omega
    have h1 := le_top (look Q left u π) g (π g)
    rw [← best_top] at h1
    change look Q left u π g (π g) ≤ look Q left u π g (better Q left u π g) at h1
    rw [look, look, hn] at h1
    rw [along, along]
    refine h1.trans (add_le_add_right (tick_sum K g _ hn (fun g' h' => never_worse K u π n g' h') fun e g' => ?_) _)
    subst e; exact le_rfl

lemma along_le_plan (u : G → A → ℝ) (β : ℕ → G → A) : ∀ n g, along Q β u n g ≤ plan Q u n g
  | 0, _ => le_rfl
  | n + 1, g => (add_le_add_right (sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (along_le_plan u β n _) (Q.nn _ _ _)) _).trans (plan_ge u n g (β n g))

/-- **After `j` betterings by one belief the way is the best plan wherever at most `j` acts are left**, this one with them: sure of itself, from any way, and it can't stick. -/
theorem mended (K : Clock Q H left) (u : G → A → ℝ) (π : G → A) : ∀ j n g, left g + 1 = n → n ≤ j → along Q (fun _ => (better Q left u)^[j] π) u n g = plan Q u n g
  | 0, _, _, h, h' => by omega
  | _ + 1, 0, _, h, _ => by omega
  | j + 1, n + 1, g, h, h' => by
    have hn : left g = n := by omega
    refine le_antisymm (along_le_plan _ _ _ _) ?_
    rw [Function.iterate_succ_apply']
    set ρ := (better Q left u)^[j] π with hρ
    have ex : ∀ a, u g a + ∑ x, Q.c g a x * plan Q u n (Q.go g a x) ≤ look Q left u ρ g a := fun a => by
      rw [look, hn]
      refine add_le_add_right (tick_sum K g a hn (fun g' h'' => (mended K u π j n g' h'' (by omega)).ge) fun e g' => ?_) _
      subst e; exact le_rfl
    have h1 := (ex (pick Q u n g)).trans (le_top _ _ _)
    rw [← plan_pick, ← best_top] at h1
    refine h1.trans ?_
    change look Q left u ρ g (better Q left u ρ g) ≤ _
    rw [look, along, hn]
    refine add_le_add_right (tick_sum K g _ hn (fun g' h'' => never_worse K u ρ n g' h'') fun e g' => ?_) _
    subst e; exact le_rfl

/-- **Bettered as it is swept, nothing lags**: a way that at each place is the act told most of, itself being kept after it, is the best plan. Going back from the last act, the places after it are done already, so one sweep finds it. -/
theorem swept (K : Clock Q H left) (u : G → A → ℝ) {π : G → A} (h : better Q left u π = π) (n g) (hg : left g + 1 = n) : along Q (fun _ => π) u n g = plan Q u n g := by
  have h1 := mended K u π n n g hg le_rfl
  rwa [Function.iterate_fixed h] at h1

/-- So many betterings by one belief make any way the best plan of an episode. -/
def Settles (Q : Map G A X) (left : G → ℕ) (H S : ℕ) : Prop := ∀ (u : G → A → ℝ) (π : G → A) j g, S ≤ j → left g + 1 = H → plan Q u H g ≤ along Q (fun _ => (better Q left u)^[j] π) u H g

/-- `H` are enough for any body. -/
theorem settles (K : Clock Q H left) : Settles Q left H H := fun u π j g hj hg => (mended K u π j H g hg hj).ge
end Better

/-! ### A held way, episode after episode -/

section Held
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

/-- What is still owed of the episode, less what is owed after this act. -/
noncomputable def drop (Q : Map G A X) (left : G → ℕ) (π : G → A) (D : G → ℝ) (g : G) : ℝ := D g - if left g = 0 then 0 else ∑ x, Q.c g (π g) x * D (Q.go g (π g) x)

open Classical in
/-- **An agent that holds a way through each episode.** `D` is any count of what the way earns less than the best plan from where an episode begins. No critic is in it. -/
theorem behind (K : Clock Q H left) {write : M → G → A → ℝ → M} {hold : G → M → M → M} (hk : ∀ g ν μ, left g ≠ 0 → hold g ν μ = ν) (way : M → G → A) (D : M → G → ℝ)
    (hD : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ along Q (fun _ => way ν) W.r H g + D ν g)
    {m : ℕ} {g₀ : G} {μ₀ : M} (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ ((m + 1) * H) x₀ - earn (life W write hold) (fun _ h => way h.2.2 h.1) ((m + 1) * H) (g₀, μ₀, μ₀) ≤
      toll (life W write hold) (fun _ h => way h.2.2 h.1) (fun _ h => drop Q left (way h.2.2) (D h.2.2) h.1) ((m + 1) * H) (g₀, μ₀, μ₀) := by
  set T : M → G → ℝ := fun ν g => along Q (fun _ => way ν) W.r (left g + 1) g + D ν g with hT
  set tell : M → G → A → ℝ := fun ν g a => if a = way ν g then T ν g else T ν g - 1 with ht
  have top_is : ∀ ν g, top (tell ν) g = T ν g := fun ν g => le_antisymm (sup'_le _ _ fun a _ => by simp only [ht]; split_ifs <;> linarith) ((le_top (tell ν) g (way ν g)).trans' (by simp only [ht, ite_true]; exact le_rfl))
  have own : act tell = fun (_ : ℕ) (h : G × M × M) => way h.2.2 h.1 := funext fun n => funext fun h => by
    by_contra hne
    have h1 := best_top (tell h.2.2) h.1
    have hne' : best (tell h.2.2) h.1 ≠ way h.2.2 h.1 := hne
    have h2 : tell h.2.2 h.1 (best (tell h.2.2) h.1) = T h.2.2 h.1 - 1 := ite_eq_right hne'
    rw [top_is, h2] at h1; linarith
  have main := owed K (W := W) (write := write) (hold := hold) (tell := tell) (miss := fun _ _ => 0) (fun ν g hg => by rw [top_is, add_zero, hT, ← hg]; subst hg; exact hD ν g rfl) (m := m) (μ₀ := μ₀) h0 C σ hx
  rw [own, zero_add] at main
  refine main.trans (toll_le (fun n h _ => ?_) _ _ .start)
  have t0 : turn W write hold left tell (fun _ _ => 0) n h (way h.2.2 h.1) = 0 := by
    rw [turn]
    split_ifs with e e'
    · rfl
    · simp
    · simp only [hk _ _ _ e, sub_self, mul_zero, sum_const_zero]
  rw [t0, add_zero, excess, drop]
  have ht' : tell h.2.2 h.1 (way h.2.2 h.1) = T h.2.2 h.1 := ite_eq_left rfl
  rw [ht']; simp only [hT, along]
  split_ifs with e
  · simp [e, along]
  · have h2 : ∑ x, Q.c h.1 (way h.2.2 h.1) x * top (tell h.2.2) (Q.go h.1 (way h.2.2 h.1) x) = ∑ x, Q.c h.1 (way h.2.2 h.1) x * (along Q (fun _ => way h.2.2) W.r (left h.1) (Q.go h.1 (way h.2.2 h.1) x) + D h.2.2 (Q.go h.1 (way h.2.2 h.1) x)) := sum_congr rfl fun x _ => by
      rcases (Q.nn h.1 (way h.2.2 h.1) x).eq_or_lt with e' | e'
      · rw [← e', zero_mul, zero_mul]
      · rw [top_is]; simp only [hT]; rw [K.tick _ _ x e' (Nat.pos_of_ne_zero e)]
    rw [h2]; simp only [mul_add, sum_add_distrib]; linarith

lemma come_is {P : G → Prop} {g : G} {a : A} (hP : ∀ x, 0 < Q.c g a x → P (Q.go g a x)) {o : O} (ho : 0 < W.p g a o) : P (W.come g a o) := by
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

/-- **The count.** `x` is owed at an act, `cap` bounds what is still owed of the episode: by `Z` in all where the held memory is good, and `Dₗ` where it isn't. In a good episode `x` is `t` and `a` times what the act adds to the exponential of the nats. `owe` counts the episodes to come that aren't good. -/
theorem count (K : Clock Q H left) {l : Life (G × M × M) A O} {π : ℕ → G × M × M → A} {N : ℕ} {g₀ : G} {μ₀ : M} (h0 : left g₀ + 1 = H) {good : M → Prop} [DecidablePred good] {x cap y : G × M × M → ℝ} {gone : G × M × M → ℝ} {room owe : ℕ → G × M × M → ℝ} {Z Dₗ t a : ℝ}
    (hZ : 0 < Z) (hDₗ : 0 ≤ Dₗ) (ht : 0 ≤ t) (ha : 0 < a)
    (go : ∀ h a o, 0 < l.p h a o → (0 < left h.1 → left (l.next h a o).1 + 1 = left h.1 ∧ (l.next h a o).2.2 = h.2.2) ∧ (left h.1 = 0 → left (l.next h a o).1 + 1 = H))
    (cap_nn : ∀ n h, Some l N (g₀, μ₀, μ₀) n h → 0 ≤ cap h) (cap_start : ∀ n h, Some l N (g₀, μ₀, μ₀) n h → left h.1 + 1 = H → cap h ≤ if good h.2.2 then Z else Dₗ)
    (cap_end : ∀ n h, Some l N (g₀, μ₀, μ₀) (n + 1) h → left h.1 = 0 → x h ≤ cap h)
    (cap_step : ∀ n h o, Some l N (g₀, μ₀, μ₀) (n + 1) h → 0 < left h.1 → 0 < l.p h (π n h) o → x h + cap (l.next h (π n h) o) ≤ cap h)
    (near : ∀ n h, Some l N (g₀, μ₀, μ₀) (n + 1) h → good h.2.2 → x h ≤ t + a * y h)
    (gone_nn : ∀ n h, Some l N (g₀, μ₀, μ₀) n h → 0 ≤ gone h) (gone_start : ∀ n h, Some l N (g₀, μ₀, μ₀) n h → left h.1 + 1 = H → gone h = 0)
    (room_nn : ∀ n h, Some l N (g₀, μ₀, μ₀) n h → 0 ≤ room n h)
    (spends : ∀ n h o, Some l N (g₀, μ₀, μ₀) (n + 1) h → 0 < l.p h (π n h) o → ∃ s, 0 ≤ s ∧ room n (l.next h (π n h) o) + s ≤ room (n + 1) h ∧ Real.exp (gone h) + y h ≤ Real.exp (gone h + s) ∧ (0 < left h.1 → gone (l.next h (π n h) o) = gone h + s))
    (owe_nn : ∀ h, Some l N (g₀, μ₀, μ₀) 0 h → 0 ≤ owe 0 h)
    (owe_in : ∀ n h, Some l N (g₀, μ₀, μ₀) (n + 1) h → 0 < left h.1 → ∑ o, l.p h (π n h) o * owe n (l.next h (π n h) o) ≤ owe (n + 1) h)
    (owe_end : ∀ n h, Some l N (g₀, μ₀, μ₀) (n + 1) h → left h.1 = 0 → ∑ o, l.p h (π n h) o * ((if n = 0 ∨ good (l.next h (π n h) o).2.2 then 0 else 1) + owe n (l.next h (π n h) o)) ≤ owe (n + 1) h) :
    toll l π (fun _ h => x h) N (g₀, μ₀, μ₀) ≤ N * t + Z / Real.log (1 + Z / a) * room N (g₀, μ₀, μ₀) + Dₗ * ((if good μ₀ then 0 else 1) + owe N (g₀, μ₀, μ₀)) := by
  set U := Z / Real.log (1 + Z / a) with hU
  have U0 : 0 ≤ U := div_nonneg hZ.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have cx : ∀ L, 0 ≤ L → min Z (a * (Real.exp L - 1)) ≤ U * L := fun L hL => cut_exp hL ha hZ
  have hl : ∀ g, (0 : ℝ) ≤ H - (left g + 1) := fun g => sub_nonneg.2 (by exact_mod_cast K.lt g)
  set e : ℕ → G × M × M → ℝ := fun _ h => x h with he
  have key : ∀ n h, Some l N (g₀, μ₀, μ₀) n h →
      toll l π e n h ≤ cap h + n * t + U * room n h + Dₗ * owe n h ∧
      (good h.2.2 → ∀ c, c ≤ Z - cap h → c ≤ (H - (left h.1 + 1)) * t + a * (Real.exp (gone h) - 1) →
        c + toll l π e n h ≤ (H - (left h.1 + 1) + n) * t + U * (gone h + room n h) + Dₗ * owe n h) := by
    intro n
    induction n with
    | zero =>
      intro h hh
      have h1 := mul_nonneg U0 (room_nn 0 h hh)
      have h2 := mul_nonneg hDₗ (owe_nn h hh)
      have h3 := cap_nn 0 h hh
      refine ⟨by simp only [toll, Nat.cast_zero, zero_mul]; linarith, fun hg c c1 c2 => ?_⟩
      have h4 := cx _ (gone_nn 0 h hh)
      have h5 := mul_nonneg (hl h.1) ht
      have h6 := mul_nonneg U0 (gone_nn 0 h hh)
      have h7 : c ≤ (H - (left h.1 + 1)) * t + U * gone h := by
        rcases min_choice Z (a * (Real.exp (gone h) - 1)) with h | h <;> rw [h] at h4 <;> linarith
      simp only [toll, Nat.cast_zero, add_zero]; linarith
    | succ n ih =>
      intro h hh
      set b := π n h with hb
      have et : toll l π e (n + 1) h = x h + ∑ o, l.p h b o * toll l π e n (l.next h b o) := rfl
      have some : ∀ o, 0 < l.p h b o → Some l N (g₀, μ₀, μ₀) n (l.next h b o) := fun o ho => hh.next trivial ho
      have nt := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) ht
      have avg : ∀ {f g : O → ℝ} {c B : ℝ}, (∀ o, 0 < l.p h b o → f o ≤ c + Dₗ * g o) → ∑ o, l.p h b o * g o ≤ B → ∑ o, l.p h b o * f o ≤ c + Dₗ * B := fun {f g c B} hf hg => by
        have h2 : ∑ o, l.p h b o * f o ≤ ∑ o, l.p h b o * (c + Dₗ * g o) := sum_le_sum fun o _ => by
          rcases (l.nn h b o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (hf o e) e.le
        simp only [mul_add, sum_add_distrib, ← sum_mul, l.one, one_mul, mul_left_comm _ Dₗ, ← mul_sum] at h2
        linarith [mul_le_mul_of_nonneg_left hg hDₗ]
      have rm : ∀ o, 0 < l.p h b o → U * room n (l.next h b o) ≤ U * room (n + 1) h := fun o ho => by
        obtain ⟨s, s0, s1, -⟩ := spends n h o hh ho
        exact mul_le_mul_of_nonneg_left (by linarith) U0
      rcases Nat.eq_zero_or_pos (left h.1) with hl' | hl'
      · have oe := owe_end n h hh hl'
        have tail : ∀ o, 0 < l.p h b o → toll l π e n (l.next h b o) ≤ n * t + U * room n (l.next h b o) + Dₗ * ((if n = 0 ∨ good (l.next h b o).2.2 then 0 else 1) + owe n (l.next h b o)) := fun o ho => by
          have k := ((go h b o ho).2 hl')
          have k2 : (left (l.next h b o).1 : ℝ) + 1 = H := by exact_mod_cast k
          rcases Nat.eq_zero_or_pos n with hn | hn
          · subst hn
            simp only [toll, true_or, ite_true, Nat.cast_zero, zero_mul, zero_add]
            exact add_nonneg (mul_nonneg U0 (room_nn 0 _ (some o ho))) (mul_nonneg hDₗ (owe_nn _ (some o ho)))
          · have cs := cap_start n _ (some o ho) k
            obtain ⟨i1, i2⟩ := ih _ (some o ho)
            by_cases hg : good (l.next h b o).2.2
            · rw [ite_eq_left hg] at cs
              have := i2 hg 0 (by linarith) (by rw [k2, gone_start n _ (some o ho) k]; simp)
              rw [k2, gone_start n _ (some o ho) k] at this
              rw [ite_eq_left (Or.inr hg)]; linarith
            · rw [ite_eq_right hg] at cs
              rw [ite_eq_right (not_or.2 ⟨hn.ne', hg⟩)]; linarith
        have xc := cap_end n h hh hl'
        rw [et]
        constructor
        · have h2 := avg (c := n * t + U * room (n + 1) h) (fun o ho => (tail o ho).trans (by linarith [rm o ho])) oe
          push_cast; linarith
        · intro hg c c1 c2
          have nr := near n h hh hg
          have h2 := avg (f := fun o => toll l π e n (l.next h b o)) (c := (H + n) * t + U * (gone h + room (n + 1) h) - (c + x h)) (fun o ho => by
            obtain ⟨s, s0, s1, s2, -⟩ := spends n h o hh ho
            have g0 := gone_nn (n + 1) h hh
            have d3 := cx _ (add_nonneg g0 s0)
            have d4 := mul_le_mul_of_nonneg_left s2 ha.le
            have d5 := mul_nonneg (Nat.cast_nonneg (α := ℝ) H) ht
            have d6 : c + x h ≤ H * t + U * (gone h + s) := by
              rw [hl'] at c2; push_cast at c2
              rcases min_choice Z (a * (Real.exp (gone h + s) - 1)) with h5 | h5 <;> rw [h5] at d3 <;> linarith
            have d7 := mul_le_mul_of_nonneg_left s1 U0
            linarith [tail o ho]) oe
          rw [hl']; push_cast; linarith
      · have oi := owe_in n h hh hl'
        rw [et]
        have kk : ∀ o, 0 < l.p h b o → (left (l.next h b o).1 : ℝ) + 1 = left h.1 := fun o ho => by exact_mod_cast ((go h b o ho).1 hl').1
        constructor
        · have h2 := avg (f := fun o => toll l π e n (l.next h b o)) (c := cap h - x h + n * t + U * room (n + 1) h) (fun o ho => by
            linarith [(ih _ (some o ho)).1, rm o ho, cap_step n h o hh hl' ho]) oi
          push_cast; linarith
        · intro hg c c1 c2
          have nr := near n h hh hg
          have h2 := avg (f := fun o => toll l π e n (l.next h b o)) (c := (H - left h.1 + n) * t + U * (gone h + room (n + 1) h) - (c + x h)) (fun o ho => by
            obtain ⟨s, s0, s1, s2, s3⟩ := spends n h o hh ho
            have s3 := s3 hl'
            have d4 := mul_le_mul_of_nonneg_left s2 ha.le
            have h3 := (ih _ (some o ho)).2
            rw [((go h b o ho).1 hl').2, kk o ho, s3] at h3
            have h4 := h3 hg (c + x h) (by linarith [cap_step n h o hh hl' ho]) (by linarith)
            have d7 := mul_le_mul_of_nonneg_left s1 U0
            linarith) oi
          push_cast; linarith
  have hk : ((left g₀ : ℝ)) + 1 = H := by exact_mod_cast h0
  obtain ⟨i1, i2⟩ := key N _ .start
  have cs := cap_start N _ .start h0
  by_cases hg : good μ₀
  · rw [ite_eq_left hg] at cs ⊢
    have := i2 hg 0 (by linarith) (by simp only; rw [hk, gone_start N _ .start h0]; simp)
    simp only [hk, gone_start N _ .start h0] at this; linarith
  · rw [ite_eq_right hg] at cs ⊢; linarith

/-- For the count: a bound on an act's `e` is owed along the way, cut at what an episode can lose (`least`), and what is left to owe of an episode is never more than `Z`, whatever chance does. -/
def Caps (Q : Map G A X) (left : G → ℕ) (H : ℕ) (least X Z : ℝ) : Prop := ∀ (π : G → A) (e : G → A → ℝ), (∀ g a, 0 ≤ e g a ∧ e g a ≤ X) → ∃ D cap : G → ℝ,
  (∀ g, left g + 1 = H → min least (along Q (fun _ => π) e H g) ≤ D g ∧ cap g ≤ Z) ∧ (∀ g, 0 ≤ cap g) ∧ (∀ g, left g = 0 → drop Q left π D g ≤ cap g) ∧ (∀ g, drop Q left π D g ≤ e g (π g)) ∧
  ∀ g, 0 < left g → ∀ x, 0 < Q.c g (π g) x → drop Q left π D g + cap (Q.go g (π g) x) ≤ cap g

/-- **Sure moves**, whatever law an episode begins by: an episode counts once, however large the hope. -/
theorem caps_sure (K : Clock Q H left) {away : G → A → G} (hs : ∀ g a x, 0 < Q.c g a x → 0 < left g → Q.go g a x = away g a) {least X : ℝ} (hl : 0 ≤ least) : Caps Q left H least X least := fun π e he => by
  set D₀ : G → ℝ := fun g => along Q (fun _ => π) e (left g + 1) g with hD₀
  have nn : ∀ n g, 0 ≤ along Q (fun _ => π) e n g := fun n g => by
    have := along_mono (Q := Q) (β := fun _ => π) (e := fun _ _ => 0) (e' := e) (fun g a => (he g a).1) n g
    rwa [along_const, mul_zero] at this
  have one : ∀ g, 0 < left g → ∀ f : G → ℝ, ∑ x, Q.c g (π g) x * f (Q.go g (π g) x) = f (away g (π g)) := fun g hg f => by
    rw [show f (away g (π g)) = ∑ x, Q.c g (π g) x * f (away g (π g)) by rw [← sum_mul, Q.one, one_mul]]
    refine sum_congr rfl fun x _ => ?_
    rcases (Q.nn g (π g) x).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · rw [hs g _ x e hg]
  have lt : ∀ g, 0 < left g → left (away g (π g)) + 1 = left g := fun g hg => by
    obtain ⟨x, hx⟩ : ∃ x, 0 < Q.c g (π g) x := by
      by_contra h; push Not at h
      have := sum_nonpos fun x (_ : x ∈ univ) => h x
      rw [Q.one] at this; linarith
    rw [← hs g _ x hx hg]; exact K.tick g _ x hx hg
  have step : ∀ g, 0 < left g → D₀ g = e g (π g) + D₀ (away g (π g)) := fun g hg => by
    simp only [hD₀]; rw [along, one g hg, lt g hg]
  refine ⟨fun g => min least (D₀ g), fun g => min least (D₀ g), fun g hg => ⟨by simp only [hD₀]; rw [hg], min_le_left _ _⟩, fun g => le_min hl (nn _ _), fun g hg => by rw [drop, ite_eq_left hg, sub_zero], fun g => ?_, fun g hg x hx => ?_⟩
  · rw [drop]
    split_ifs with hg
    · rw [sub_zero]; refine (min_le_right _ _).trans ?_
      simp only [hD₀]; rw [hg]; simp [along]
    · have hg' := Nat.pos_of_ne_zero hg
      rw [one g hg' fun g => min least (D₀ g), step g hg']
      have := (he g (π g)).1
      rcases min_choice least (D₀ (away g (π g))) with h | h <;> rw [h]
      · linarith [min_le_left least (e g (π g) + D₀ (away g (π g)))]
      · linarith [min_le_right least (e g (π g) + D₀ (away g (π g)))]
  · rw [drop, ite_eq_right hg.ne', one g hg fun g => min least (D₀ g), hs g _ x hx hg]; linarith

/-- **Any moves**: an episode counts for all that can be hoped in it. -/
theorem caps_any (K : Clock Q H left) {least X : ℝ} (hX : 0 ≤ X) : Caps Q left H least X (X * H) := fun π e he => by
  have dr : ∀ g, drop Q left π (fun g => along Q (fun _ => π) e (left g + 1) g) g = e g (π g) := fun g => by
    rw [drop, along]
    split_ifs with hg
    · simp [hg, along]
    · have : ∑ x, Q.c g (π g) x * along Q (fun _ => π) e (left (Q.go g (π g) x) + 1) (Q.go g (π g) x) = ∑ x, Q.c g (π g) x * along Q (fun _ => π) e (left g) (Q.go g (π g) x) := sum_congr rfl fun x _ => by
        rcases (Q.nn g (π g) x).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · rw [K.tick g _ x e (Nat.pos_of_ne_zero hg)]
      rw [this]; ring
  refine ⟨fun g => along Q (fun _ => π) e (left g + 1) g, fun g => X * (left g + 1), fun g hg => ⟨by change _ ≤ along Q (fun _ => π) e (left g + 1) g; rw [hg]; exact min_le_right _ _, le_of_eq (by rw [← hg]; push_cast; ring)⟩, fun g => by positivity, fun g hg => ?_, fun g => (dr g).le, fun g hg x hx => ?_⟩
  · rw [dr]; change _ ≤ X * ((left g : ℝ) + 1); rw [hg]; simpa using (he g (π g)).2
  · rw [dr]
    have : (left (Q.go g (π g) x) : ℝ) + 1 = left g := by exact_mod_cast K.tick g _ x hx hg
    change _ + X * ((left (Q.go g (π g) x) : ℝ) + 1) ≤ X * ((left g : ℝ) + 1)
    rw [this]; linarith [(he g (π g)).2]
end Held

/-! ### One bettering an episode -/

section Agent
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}
variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E θ c κ Z : ℝ} {N s : ℕ} {g₀ : G}

/-- A filter's covariance and mean. -/
abbrev Bel (k : Type*) := Matrix k k ℝ × (k → ℝ)
/-- The memory: the belief now, the belief the way is bettered by, the way held, and how often it has been bettered by that belief. -/
abbrev Mem (G A k : Type*) := Bel k × Bel k × (G → A) × ℕ

/-- Told pay: the mean, and a price that is a square of the key. Nothing is cut. -/
noncomputable def priced (φ : G → A → k → ℝ) (c : ℝ) (b : Bel k) (g : G) (a : A) : ℝ := φ g a ⬝ᵥ b.2 + φ g a ⬝ᵥ (c • b.1) *ᵥ φ g a

open Classical in
/-- **What is done when an episode ends.** The belief that is held is changed for the one there is once a determinant has fallen by `κ`. The way is bettered ONCE, by what the way held so far meets and the held belief (`renew_reads`). -/
noncomputable def renew (Q : Map G A X) (left : G → ℕ) (φ : G → A → k → ℝ) (c κ : ℝ) (ν : Mem G A k) (b : Bel k) : Mem G A k :=
  if κ * b.1.det ≤ ν.2.1.1.det then (b, b, better Q left (priced φ c b) ν.2.2.1, 1) else (b, ν.2.1, better Q left (priced φ c ν.2.1) ν.2.2.1, ν.2.2.2 + 1)

/-- The way is bettered by reading what it meets. -/
lemma renew_reads (b : Bel k) (π : G → A) : better Q left (priced φ c b) π = best fun g a => met Q (fun g a => pair (φ g a)) π (left g) g a ⬝ᵥ both b.2 (c • b.1) := by
  rw [← better_reads]; congr 1; funext g a; rw [pair_both, priced]

/-- The filter is written at every act. -/
noncomputable def note (φ : G → A → k → ℝ) (v : ℝ) (μ : Mem G A k) (g : G) (a : A) (y : ℝ) : Mem G A k := ((Belief.stepP v (φ g a) μ.1.1, μ.1.2 + (y - φ g a ⬝ᵥ μ.1.2) • Belief.gain v μ.1.1 (φ g a)), μ.2)

open Classical in
/-- Held through an episode. -/
noncomputable def through (Q : Map G A X) (left : G → ℕ) (φ : G → A → k → ℝ) (c κ : ℝ) (g : G) (ν μ : Mem G A k) : Mem G A k := if left g = 0 then renew Q left φ c κ ν μ.1 else ν

/-- **The agent's life.** -/
noncomputable abbrev goes (W : World Q O) (left : G → ℕ) (φ : G → A → k → ℝ) (v c κ : ℝ) := life W (note φ v) (through Q left φ c κ)
/-- It acts by the way it holds. -/
def acts : ℕ → G × Mem G A k × Mem G A k → A := fun _ h => h.2.2.2.2.1 h.1
/-- At first: nothing known, and any way. -/
def fresh (π₀ : G → A) : Mem G A k := ((1, 0), (1, 0), π₀, 0)

/-- What holds of the memories. -/
structure Sound (Q : Map G A X) (left : G → ℕ) (H : ℕ) (φ : G → A → k → ℝ) (c κ : ℝ) (h : G × Mem G A k × Mem G A k) : Prop where
  held : h.2.2.2.1.1.PosDef
  start : h.2.2.1.1.PosDef
  now : h.2.1.1.1.PosDef
  form : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * h.2.1.1.1.det ≤ x ⬝ᵥ h.2.1.1.1 *ᵥ x * h.2.2.2.1.1.det
  fell : h.2.1.1.1.det ≤ h.2.2.1.1.det
  less : h.2.2.1.1.det ≤ h.2.2.2.1.1.det
  ripe : h.2.2.2.1.1.det ≤ κ * h.2.2.1.1.det
  one : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x ≤ x ⬝ᵥ x
  one' : ∀ x, x ⬝ᵥ h.2.1.1.1 *ᵥ x ≤ x ⬝ᵥ x
  way : ∃ π, h.2.2.2.2.1 = (better Q left (priced φ c h.2.2.2.1))^[h.2.2.2.2.2] π
  begin_ : left h.1 + 1 = H → h.2.1.1 = h.2.2.1

lemma sound (K : Clock Q H left) (hv : 0 < v) (hκ : 1 ≤ κ) (π₀ : G → A) {n h} (hh : Some (goes W left φ v c κ) N (g₀, fresh π₀, fresh π₀) n h) : Sound Q left H φ c κ h := by
  classical
  induction hh with
  | start => exact ⟨.one, .one, .one, fun x => le_rfl, le_rfl, le_rfl, by simp only [fresh, det_one]; linarith, fun x => by simp [fresh], fun x => by simp [fresh], ⟨π₀, rfl⟩, fun _ => rfl⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    set f := φ h.1 a
    set P := h.2.1.1.1 with hPd
    have i2 : P.PosDef := ih.now
    have hP' : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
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
    have one' : ∀ x, x ⬝ᵥ Belief.stepP v f P *ᵥ x ≤ x ⬝ᵥ x := fun x => by
      rw [step_form i2]
      have : 0 ≤ (v + f ⬝ᵥ P *ᵥ f)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 := mul_nonneg (inv_nonneg.2 hs.le) (sq_nonneg _)
      linarith [ih.one' x]
    have form : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * (Belief.stepP v f P).det ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * h.2.2.2.1.1.det := fun x => by
      refine le_of_mul_le_mul_right ?_ hs
      calc x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * (Belief.stepP v f P).det * (v + z) = x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * P.det * v := by rw [mul_assoc, hdet]; ring
        _ ≤ x ⬝ᵥ P *ᵥ x * h.2.2.2.1.1.det * v := mul_le_mul_of_nonneg_right (ih.form x) hv.le
        _ = x ⬝ᵥ P *ᵥ x * v * h.2.2.2.1.1.det := by ring
        _ ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) * h.2.2.2.1.1.det := mul_le_mul_of_nonneg_right (hstep x) ih.held.det_pos.le
        _ = _ := by ring
    have fell : (Belief.stepP v f P).det ≤ P.det := by
      have h1 : (Belief.stepP v f P).det * v ≤ P.det * v := by rw [← hdet]; exact mul_le_mul_of_nonneg_left (by linarith) hP'.det_pos.le
      exact le_of_mul_le_mul_right h1 hv
    have e1 : ((goes W left φ v c κ).next h a o).2.1.1.1 = Belief.stepP v f P := rfl
    by_cases ho : left h.1 = 0
    · have e2 : ((goes W left φ v c κ).next h a o).2.2 = renew Q left φ c κ h.2.2 ((goes W left φ v c κ).next h a o).2.1.1 := ite_eq_left ho
      set b' := ((goes W left φ v c κ).next h a o).2.1.1 with hb'
      have eb : b'.1 = Belief.stepP v f P := rfl
      by_cases hr : κ * b'.1.det ≤ h.2.2.2.1.1.det
      · have e3 : renew Q left φ c κ h.2.2 b' = (b', b', better Q left (priced φ c b') h.2.2.2.2.1, 1) := ite_eq_left hr
        have k0 : (Belief.stepP v f P).det ≤ κ * (Belief.stepP v f P).det := le_mul_of_one_le_left hP'.det_pos.le hκ
        have e5 : (goes W left φ v c κ).next h a o = (((goes W left φ v c κ).next h a o).1, ((goes W left φ v c κ).next h a o).2.1, (b', b', better Q left (priced φ c b') h.2.2.2.2.1, 1)) := Prod.ext rfl (Prod.ext rfl (e2.trans e3))
        rw [e5]
        exact ⟨hP', hP', hP', fun x => le_rfl, le_rfl, le_rfl, k0, one', one', ⟨h.2.2.2.2.1, rfl⟩, fun _ => rfl⟩
      · have e3 : renew Q left φ c κ h.2.2 b' = (b', h.2.2.2.1, better Q left (priced φ c h.2.2.2.1) h.2.2.2.2.1, h.2.2.2.2.2 + 1) := ite_eq_right hr
        obtain ⟨π, hπ⟩ := ih.way
        have e5 : (goes W left φ v c κ).next h a o = (((goes W left φ v c κ).next h a o).1, ((goes W left φ v c κ).next h a o).2.1, (b', h.2.2.2.1, better Q left (priced φ c h.2.2.2.1) h.2.2.2.2.1, h.2.2.2.2.2 + 1)) := Prod.ext rfl (Prod.ext rfl (e2.trans e3))
        rw [e5]
        exact ⟨ih.held, hP', hP', form, le_rfl, (fell.trans ih.fell).trans ih.less, (not_le.1 hr).le, ih.one, one', ⟨π, by change better Q left _ _ = _; rw [hπ, Function.iterate_succ_apply']⟩, fun _ => rfl⟩
    · have e2 : ((goes W left φ v c κ).next h a o).2.2 = h.2.2 := ite_eq_right ho
      have e5 : (goes W left φ v c κ).next h a o = (((goes W left φ v c κ).next h a o).1, ((goes W left φ v c κ).next h a o).2.1, h.2.2) := Prod.ext rfl (Prod.ext rfl e2)
      rw [e5]
      refine ⟨ih.held, ih.start, hP', form, fell.trans ih.fell, ih.less, ih.ripe, ih.one, one', ih.way, fun hb => ?_⟩
      have h1 := (come_left K hp).1 (Nat.pos_of_ne_zero ho)
      have h2 : left (W.come h.1 a o) + 1 = H := hb
      have := K.lt h.1; omega

lemma clocked (K : Clock Q H left) {l : Life (G × Mem G A k × Mem G A k) A O} (hl : ∀ h a o, (l.next h a o).1 = W.come h.1 a o) (hp : ∀ h a o, l.p h a o = W.p h.1 a o) {x₀} {m : ℕ} (h0 : left x₀.1 + 1 = H) (hN : N = (m + 1) * H) {n h} (hh : Some l N x₀ n h) :
    n = 0 ∨ ∃ m, n = m * H + left h.1 + 1 := by
  induction hh with
  | start => exact Or.inr ⟨m, by rw [hN, Nat.succ_mul]; omega⟩
  | next _ _ hpo ih =>
    rename_i n h a o _ _
    rw [hp] at hpo; rw [hl]
    obtain ⟨m, hm⟩ := ih.resolve_left (Nat.succ_ne_zero n)
    rcases Nat.eq_zero_or_pos (left h.1) with e | e
    · have h1 := (come_left K hpo).2 e
      rcases m with _ | m
      · left; omega
      · right; exact ⟨m, by rw [Nat.succ_mul] at hm; omega⟩
    · have h1 := (come_left K hpo).1 e
      exact Or.inr ⟨m, by omega⟩

lemma plan_along (u : G → A → ℝ) : ∀ n g, plan Q u n g = along Q (pick Q u) u n g
  | 0, _ => rfl
  | n + 1, g => by rw [plan_pick, along]; exact congrArg _ (sum_congr rfl fun x _ => by rw [plan_along u n])

lemma short (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (π : G → A) (n g) : plan Q W.r n g - along Q (fun _ => π) W.r n g ≤ R * n := by
  have h1 := along_le (Q := Q) (β := pick Q W.r) hhi n g
  have h2 := along_mono (Q := Q) (β := fun _ => π) (e := fun _ _ => lo) hlo n g
  rw [along_const] at h2; rw [plan_along]; linarith
end Agent

section Once
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}
variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E θ κ Z : ℝ} {N s : ℕ} {g₀ : G}

lemma avg_le {p f g : O → ℝ} (h0 : ∀ o, 0 ≤ p o) (h1 : ∑ o, p o = 1) {C n T : ℝ} (hn : 0 ≤ n) (hf : ∀ o, 0 < p o → f o ≤ C + n * g o) (hg : ∑ o, p o * g o ≤ T) : ∑ o, p o * f o ≤ C + n * T := by
  have h2 : ∑ o, p o * f o ≤ ∑ o, p o * (C + n * g o) := sum_le_sum fun o _ => by
    rcases (h0 o).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · exact mul_le_mul_of_nonneg_left (hf o e) e.le
  simp only [mul_add, sum_add_distrib, ← sum_mul, h1, one_mul, mul_left_comm _ n, ← mul_sum] at h2
  linarith [mul_le_mul_of_nonneg_left hg hn]

/-- **One bettering an episode, after a belief that is held until a determinant has fallen by `κ`.** Behind any agent, told the world, on any record: the doubt at own acts, `N (θ + 2 ζ)`; the episodes in which much is learned; and `s` whole episodes for the first belief and `s - 1` for each of the `J / log κ` later ones, `s` the betterings that make any way the best plan (`Settles`; `H` do for any body, `settles`). `Z` is `R H` where moves are sure (`caps_sure`), else `H` times the most that can be hoped of an act (`caps_any`). -/
theorem once [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hκ : 1 < κ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hs : Settles Q left H s) (hs1 : 1 ≤ s) (hZ : 0 < Z) (hcap : Caps Q left H (R * H) (θ + 2 * ζ + E / θ * B) Z) (π₀ : G → A)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left φ v (E / (2 * θ)) κ) acts N (g₀, fresh π₀, fresh π₀) ≤
      N * (θ + 2 * ζ) + Z * (nats k B v N / Real.log (1 + Z * θ / (κ * v * E))) + R * H * (s + (s - 1) * (nats k B v N / Real.log κ)) + R := by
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
  have hκ0 : 0 < κ := by linarith
  have lκ : 0 < Real.log κ := Real.log_pos hκ
  set c := E / (2 * θ) with hcd
  set l := goes W left φ v c κ with hl
  set π : ℕ → G × Mem G A k × Mem G A k → A := acts with hπ
  set x₁ : G × Mem G A k × Mem G A k := (g₀, fresh π₀, fresh π₀) with hx₁
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1.1) (fun _ h => h.2.1.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.1.2) • _ = h.2.1.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : G × Mem G A k × Mem G A k) => h.2.1.1.1) (fun _ h => h.2.1.1.2) w ζ Y S v N with hst
  have sd : ∀ {n h}, Some l N x₁ n h → Sound Q left H φ c κ h := fun hh => sound K hv hκ.le π₀ hh
  set F : Bel k → Prop := fun μ => μ.1.PosDef ∧ (∀ x, x ⬝ᵥ μ.1 *ᵥ x ≤ x ⬝ᵥ x) ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  -- where the doubt covers
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ θ / 2 + c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    have z0 : 0 ≤ φ g a ⬝ᵥ μ.1 *ᵥ φ g a := Gaussian.form_nonneg hμ.1 _
    set z := φ g a ⬝ᵥ μ.1 *ᵥ φ g a
    have h1 : |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √z := (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2.2) (Real.sqrt_nonneg _))
    refine h1.trans ?_
    rw [← Real.sqrt_mul hE0.le]
    have h4 := sq_nonneg (θ - √(E * z))
    have h5 := Real.sq_sqrt (mul_nonneg hE0.le z0)
    rw [show θ / 2 + c * z = (θ ^ 2 + E * z) / (2 * θ) by rw [hcd]; field_simp, le_div_iff₀ (by positivity)]
    linarith
  set e : Bel k → G → A → ℝ := fun μ g a => priced φ c μ g a - W.r g a + (θ / 2 + ζ) with he
  have pe : ∀ μ g a, priced φ c μ g a = φ g a ⬝ᵥ μ.2 + c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ g a => by rw [priced, smul_mulVec, dotProduct_smul, smul_eq_mul]
  have e0 : ∀ μ, F μ → ∀ g a, 0 ≤ e μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; simp only [he, pe]; linarith
  have e1 : ∀ μ, F μ → ∀ g a, e μ g a ≤ (θ + 2 * ζ) + E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).2
    have h2 := (abs_le.1 (hr' g a)).1
    have h3 : E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) = 2 * (c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a)) := by rw [hcd]; field_simp
    rw [dotProduct_sub] at h1; simp only [he, pe]; linarith
  have e2 : ∀ μ, F μ → ∀ g a, e μ g a ≤ θ + 2 * ζ + E / θ * B := fun μ hμ g a =>
    (e1 μ hμ g a).trans (add_le_add_right (mul_le_mul_of_nonneg_left ((hμ.2.1 _).trans (hB g a)) (by positivity)) _)
  set u : Bel k → G → A → ℝ := priced φ c with hu
  set good : Mem G A k → Prop := fun ν => F ν.2.1 ∧ s ≤ ν.2.2.2 ∧ ∃ π', ν.2.2.1 = (better Q left (u ν.2.1))^[ν.2.2.2] π' with hgood
  have RH : 0 < R * H := by positivity
  -- what is owed of an episode, and what bounds it
  have ex : ∀ ν : Mem G A k, ∃ D cap : G → ℝ, (∀ g, left g + 1 = H → plan Q W.r H g ≤ along Q (fun _ => ν.2.2.1) W.r H g + D g ∧ cap g ≤ if good ν then Z else R * H) ∧ (∀ g, 0 ≤ cap g) ∧ (∀ g, left g = 0 → drop Q left ν.2.2.1 D g ≤ cap g) ∧
      (∀ g, good ν → drop Q left ν.2.2.1 D g ≤ e ν.2.1 g (ν.2.2.1 g)) ∧ ∀ g, 0 < left g → ∀ x, 0 < Q.c g (ν.2.2.1 g) x → drop Q left ν.2.2.1 D g + cap (Q.go g (ν.2.2.1 g) x) ≤ cap g := fun ν => by
    by_cases hg : good ν
    · obtain ⟨D, cap, h1, h2, h3, h4, h5⟩ := hcap ν.2.2.1 (e ν.2.1) fun g a => ⟨e0 _ hg.1 g a, e2 _ hg.1 g a⟩
      refine ⟨D, cap, fun g hl => ⟨?_, by rw [ite_eq_left hg]; exact (h1 g hl).2⟩, h2, h3, fun g _ => h4 g, h5⟩
      obtain ⟨hf, hj, π', hπ'⟩ := hg
      have i1 := short hlo hhi ν.2.2.1 H g
      have i2 := hs (u ν.2.1) π' _ g hj hl
      rw [← hπ'] at i2
      have i3 := along_le_plan (Q := Q) (u ν.2.1) (pick Q W.r) H g
      have i4 := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - u ν.2.1 g a) (s := θ / 2 + ζ) (fun g a => by have := e0 _ hf g a; simp only [he] at this; linarith) H g
      rw [along_sub, ← plan_along] at i4
      have i5 : along Q (fun _ => ν.2.2.1) (e ν.2.1) H g = along Q (fun _ => ν.2.2.1) (u ν.2.1) H g - along Q (fun _ => ν.2.2.1) W.r H g + H * (θ / 2 + ζ) := by
        rw [← along_sub, ← along_const (Q := Q) (fun _ => ν.2.2.1) (θ / 2 + ζ) H g, ← along_add]
      have i6 := (h1 g hl).1
      rcases min_choice (R * H) (along Q (fun _ => ν.2.2.1) (e ν.2.1) H g) with h | h <;> rw [h] at i6 <;> linarith
    · obtain ⟨D, cap, h1, h2, h3, h4, h5⟩ := caps_any (least := R * H) K hR.le ν.2.2.1 (fun _ _ => R) fun g a => ⟨hR.le, le_rfl⟩
      refine ⟨D, cap, fun g hl => ⟨?_, by rw [ite_eq_right hg]; exact (h1 g hl).2⟩, h2, h3, fun g h => (hg h).elim, h5⟩
      have i1 := short hlo hhi ν.2.2.1 H g
      have i6 := (h1 g hl).1
      rw [along_const, mul_comm (H : ℝ), min_self] at i6; linarith
  choose D cap hD using ex
  have main := behind K (W := W) (write := note φ v) (hold := through Q left φ c κ) (fun g ν μ h => ite_eq_right h) (fun ν => ν.2.2.1) D (fun ν g h => ((hD ν).1 g h).1) (m := m) (μ₀ := fresh π₀) h0 C σ hx
  rw [← hN] at main
  refine main.trans ?_
  set bad : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have fails : ∀ n h, Some l N x₁ n h → ¬F h.2.1.1 → 1 ≤ bad n h := fun n h hh hn => by
    have hP := (sd hh).now
    have h1 : E < Belief.energy h.2.1.1.1 h.2.1.1.2 w := not_le.1 fun hle => hn ⟨hP, (sd hh).one', hle⟩
    have h2 := Mm.nats_le hv hB0 Rd.key hh
    have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1.1 h.2.1.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have fair : ∀ n h, Some l N x₁ (n + 1) h → ∑ o, l.p h (π n h) o * bad n (l.next h (π n h) o) ≤ bad (n + 1) h := fun n h hh => by
    have h1 := stake_step Mm hv hY hζ Rd hh (π n h)
    have e1 : ∑ o, l.p h (π n h) o * bad n (l.next h (π n h) o) = 1 / N * ∑ o, l.p h (π n h) o * Real.exp (st n (l.next h (π n h) o)) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hbad]; ring
    exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity))
  -- the held belief may fail once, and then for good
  set q : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => if F h.2.2.2.1 then min 1 (bad n h) else 1 with hq
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have q0 : ∀ n h, 0 ≤ q n h := fun n h => by simp only [hq]; split_ifs; exacts [le_min zero_le_one (bad0 _ _), zero_le_one]
  have q1 : ∀ n h, q n h ≤ 1 := fun n h => by simp only [hq]; split_ifs; exacts [min_le_left _ _, le_rfl]
  have nextν : ∀ h a o, (l.next h a o).2.2 = if left h.1 = 0 then renew Q left φ c κ h.2.2 (l.next h a o).2.1.1 else h.2.2 := fun h a o => by
    by_cases e : left h.1 = 0
    · rw [ite_eq_left e]; exact ite_eq_left e
    · rw [ite_eq_right e]; exact ite_eq_right e
  have heldb : ∀ h a o, (l.next h a o).2.2.2.1 = h.2.2.2.1 ∨ (l.next h a o).2.2.2.1 = (l.next h a o).2.1.1 := fun h a o => by
    rw [nextν]
    split_ifs with e
    · rw [renew]; split_ifs
      · exact Or.inr rfl
      · exact Or.inl rfl
    · exact Or.inl rfl
  have qs : ∀ n h, Some l N x₁ (n + 1) h → ∑ o, l.p h (π n h) o * q n (l.next h (π n h) o) ≤ q (n + 1) h := fun n h hh => by
    have a1 : ∑ o, l.p h (π n h) o * q n (l.next h (π n h) o) ≤ 1 := by
      calc _ ≤ ∑ o, l.p h (π n h) o * 1 := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (q1 _ _) (l.nn _ _ _)
        _ = 1 := by rw [← sum_mul, l.one, one_mul]
    by_cases hf : F h.2.2.2.1
    · have : q (n + 1) h = min 1 (bad (n + 1) h) := ite_eq_left hf
      rw [this]
      refine le_min a1 (le_trans (sum_le_sum fun o _ => ?_) (fair n h hh))
      rcases (l.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · refine mul_le_mul_of_nonneg_left ?_ e.le
        simp only [hq]
        split_ifs with hf'
        · exact min_le_right _ _
        · rcases heldb h (π n h) o with e' | e'
          · rw [e'] at hf'; exact (hf' hf).elim
          · rw [e'] at hf'; exact fails n _ (hh.next trivial e) hf'
    · rw [show q (n + 1) h = 1 from ite_eq_right hf]; exact a1
  set room : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => Gaussian.room v B n h.2.1.1.1 with hroom
  set J : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => (room n h + Real.log h.2.2.2.1.1.det - Real.log h.2.1.1.1.det) / Real.log κ with hJd
  set owe : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J n h + (((n - 1) / H : ℕ) : ℝ) * q n h with howe
  have room0 : ∀ n h, Some l N x₁ n h → 0 ≤ room n h := fun n h hh => Gaussian.room_nonneg hv hB0 (sd hh).now n
  have J0 : ∀ n h, Some l N x₁ n h → 0 ≤ J n h := fun n h hh => div_nonneg (by
    have := Real.log_le_log (sd hh).now.det_pos ((sd hh).fell.trans (sd hh).less)
    linarith [room0 n h hh]) lκ.le
  -- one write
  have wr : ∀ n h o, Some l N x₁ (n + 1) h → room n (l.next h (π n h) o) + Real.log (1 + φ h.1 (π n h) ⬝ᵥ h.2.1.1.1 *ᵥ φ h.1 (π n h) / v) ≤ room (n + 1) h ∧
      Real.log (l.next h (π n h) o).2.1.1.1.det + Real.log (1 + φ h.1 (π n h) ⬝ᵥ h.2.1.1.1 *ᵥ φ h.1 (π n h) / v) = Real.log h.2.1.1.1.det := fun n h o hh =>
    ⟨Gaussian.room_step hv (hB h.1 _) (sd hh).now n, Gaussian.logdet_step (φ := φ h.1 (π n h)) hv (sd hh).now⟩
  have turn : ∀ n h o, Some l N x₁ (n + 1) h → 0 < l.p h (π n h) o →
      (if left h.1 = 0 ∧ (l.next h (π n h) o).2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - (l.next h (π n h) o).2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J n (l.next h (π n h) o) ≤ ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h := fun n h o hh hp => by
    obtain ⟨w1, w2⟩ := wr n h o hh
    have hh' := hh.next (o := o) trivial hp
    have d' := (sd hh').now.det_pos
    set h' := l.next h (π n h) o with hh'd
    have sn : (0 : ℝ) ≤ ((s - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
    have same : h'.2.2.2.1 = h.2.2.2.1 → J n h' ≤ J (n + 1) h := fun e' => by
      simp only [hJd]; rw [e']; exact div_le_div_of_nonneg_right (by linarith) lκ.le
    by_cases e : left h.1 = 0
    · have en : h'.2.2 = renew Q left φ c κ h.2.2 h'.2.1.1 := (nextν h _ o).trans (ite_eq_left e)
      by_cases hr : κ * h'.2.1.1.1.det ≤ h.2.2.2.1.1.det
      · rw [renew, ite_eq_left hr] at en
        have k1 : h'.2.2.2.1 = h'.2.1.1 := by rw [en]
        have k2 : h'.2.2.2.2.2 = 1 := by rw [en]
        have k3 : J n h' + 1 ≤ J (n + 1) h := by
          have := Real.log_le_log (mul_pos hκ0 d') hr
          rw [Real.log_mul hκ0.ne' d'.ne'] at this
          simp only [hJd]; rw [k1, div_add_one lκ.ne']; exact div_le_div_of_nonneg_right (by linarith) lκ.le
        have k4 : (if left h.1 = 0 ∧ h'.2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - h'.2.2.2.2.2 : ℕ) : ℝ) ≤ ((s - 1 : ℕ) : ℝ) := by
          rw [k2]
          by_cases hs2 : 1 < s
          · rw [ite_eq_left ⟨e, hs2⟩]; exact_mod_cast (by omega : 1 + (s - 1 - 1) ≤ s - 1)
          · rw [ite_eq_right fun h => hs2 h.2, zero_add]; exact_mod_cast (by omega : s - 1 - 1 ≤ s - 1)
        have k5 := mul_le_mul_of_nonneg_left k3 sn
        linarith [Nat.cast_nonneg (α := ℝ) (s - 1 - h.2.2.2.2.2)]
      · rw [renew, ite_eq_right hr] at en
        have k1 := mul_le_mul_of_nonneg_left (same (by rw [en])) sn
        have k2 : h'.2.2.2.2.2 = h.2.2.2.2.2 + 1 := by rw [en]
        have k4 : (if left h.1 = 0 ∧ h'.2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - h'.2.2.2.2.2 : ℕ) : ℝ) ≤ ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) := by
          rw [k2]
          by_cases hs2 : h.2.2.2.2.2 + 1 < s
          · rw [ite_eq_left ⟨e, hs2⟩]; exact_mod_cast (by omega : 1 + (s - 1 - (h.2.2.2.2.2 + 1)) ≤ s - 1 - h.2.2.2.2.2)
          · rw [ite_eq_right fun h => hs2 h.2, zero_add]; exact_mod_cast (by omega : s - 1 - (h.2.2.2.2.2 + 1) ≤ s - 1 - h.2.2.2.2.2)
        linarith
    · have en : h'.2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right e)
      have k1 := mul_le_mul_of_nonneg_left (same (by rw [en])) sn
      rw [ite_eq_right fun h => e h.1, en]; linarith
  have T := count K (l := l) (π := π) (N := N) (g₀ := g₀) (μ₀ := fresh π₀) h0 (good := good) (x := fun h => drop Q left h.2.2.2.2.1 (D h.2.2) h.1) (cap := fun h => cap h.2.2 h.1)
    (y := fun h => φ h.1 (h.2.2.2.2.1 h.1) ⬝ᵥ h.2.2.2.1.1 *ᵥ φ h.1 (h.2.2.2.2.1 h.1) / (κ * v)) (gone := fun h => Real.log h.2.2.1.1.det - Real.log h.2.1.1.1.det) (room := room) (owe := owe) (Z := Z) (Dₗ := R * H) (t := θ + 2 * ζ) (a := κ * v * E / θ)
    hZ RH.le (by positivity) (by positivity)
    (go := fun h a o ho => ⟨fun h1 => ⟨(come_left K ho).1 h1, (nextν h a o).trans (ite_eq_right h1.ne')⟩, fun h1 => (come_left K ho).2 h1⟩)
    (cap_nn := fun n h _ => (hD h.2.2).2.1 h.1) (cap_start := fun n h _ h1 => ((hD h.2.2).1 h.1 h1).2)
    (cap_end := fun n h _ h1 => (hD h.2.2).2.2.1 h.1 h1)
    (cap_step := fun n h o hh h1 ho => by
      have en : (l.next h (π n h) o).2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right h1.ne')
      rw [en]
      exact come_is (W := W) (P := fun g' => drop Q left h.2.2.2.2.1 (D h.2.2) h.1 + cap h.2.2 g' ≤ cap h.2.2 h.1) (fun x hx => (hD h.2.2).2.2.2.2 h.1 h1 x hx) ho)
    (near := fun n h _ hg => by
      refine ((hD h.2.2).2.2.2.1 h.1 hg).trans ((e1 _ hg.1 _ _).trans (le_of_eq ?_))
      field_simp)
    (gone_nn := fun n h hh => sub_nonneg.2 (Real.log_le_log (sd hh).now.det_pos (sd hh).fell))
    (gone_start := fun n h hh h1 => by rw [(sd hh).begin_ h1, sub_self])
    (room_nn := room0)
    (spends := fun n h o hh ho => by
      obtain ⟨w1, w2⟩ := wr n h o hh
      have S1 := sd hh
      set f := φ h.1 (π n h) with hf
      set z := f ⬝ᵥ h.2.1.1.1 *ᵥ f with hz
      have z0 : 0 ≤ z := Gaussian.form_nonneg S1.now f
      have z1 : 0 < 1 + z / v := by positivity
      refine ⟨Real.log (1 + z / v), Real.log_nonneg (le_add_of_nonneg_right (by positivity)), w1, ?_, fun h1 => ?_⟩
      · rw [Real.exp_add, Real.exp_log z1, Real.exp_sub, Real.exp_log S1.start.det_pos, Real.exp_log S1.now.det_pos, mul_add, mul_one]
        refine add_le_add_right ?_ _
        change f ⬝ᵥ h.2.2.2.1.1 *ᵥ f / (κ * v) ≤ _
        rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (mul_pos S1.now.det_pos hv)]
        have h3 := S1.form f
        have h4 := mul_le_mul_of_nonneg_left S1.ripe z0
        calc f ⬝ᵥ h.2.2.2.1.1 *ᵥ f * (h.2.1.1.1.det * v) = f ⬝ᵥ h.2.2.2.1.1 *ᵥ f * h.2.1.1.1.det * v := by ring
          _ ≤ z * (κ * h.2.2.1.1.det) * v := mul_le_mul_of_nonneg_right (h3.trans h4) hv.le
          _ = _ := by ring
      · have en : (l.next h (π n h) o).2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right h1.ne')
        rw [en]; linarith)
    (owe_nn := fun h hh => add_nonneg (add_nonneg (Nat.cast_nonneg _) (mul_nonneg (Nat.cast_nonneg _) (J0 0 h hh))) (mul_nonneg (Nat.cast_nonneg _) (q0 _ _)))
    (owe_in := fun n h hh h1 => by
      have eo : owe (n + 1) h = ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h + ((n / H : ℕ) : ℝ) * q (n + 1) h := by simp only [howe, Nat.add_sub_cancel]
      rw [eo]
      refine avg_le (l.nn h _) (l.one h _) (Nat.cast_nonneg _) (fun o e => ?_) (qs n h hh)
      have h3 := turn n h o hh e
      rw [ite_eq_right fun h => h1.ne' h.1, zero_add] at h3
      have h4 : (((n - 1) / H : ℕ) : ℝ) ≤ ((n / H : ℕ) : ℝ) := by exact_mod_cast Nat.div_le_div_right (Nat.sub_le n 1)
      exact add_le_add h3 (mul_le_mul_of_nonneg_right h4 (q0 _ _)))
    (owe_end := fun n h hh h1 => by
      have cl := clocked K (l := l) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (m := m) (x₀ := x₁) h0 hN hh
      obtain ⟨m', hm'⟩ := cl.resolve_left (Nat.succ_ne_zero n)
      have hn : n = m' * H := by omega
      have eo : owe (n + 1) h = ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h + ((n / H : ℕ) : ℝ) * q (n + 1) h := by simp only [howe, Nat.add_sub_cancel]
      rw [eo]
      refine avg_le (l.nn h _) (l.one h _) (Nat.cast_nonneg _) (fun o e => ?_) (qs n h hh)
      have h3 := turn n h o hh e
      have q0' := q0 n (l.next h (π n h) o)
      rcases Nat.eq_zero_or_pos n with n0 | n0
      · subst n0
        have : (0 : ℝ) ≤ if left h.1 = 0 ∧ (l.next h (π 0 h) o).2.2.2.2.2 < s then (1 : ℝ) else 0 := by split_ifs <;> norm_num
        simp only [true_or, ite_true, howe, Nat.zero_sub, Nat.zero_div, Nat.cast_zero, zero_mul, add_zero, zero_add]
        linarith
      · have m0 : 0 < m' := Nat.pos_of_ne_zero fun e => by rw [e, zero_mul] at hn; omega
        have d1 : n / H = m' := by rw [hn]; exact Nat.mul_div_cancel _ hH
        have d2 : (n - 1) / H = m' - 1 := by
          obtain ⟨j, rfl⟩ : ∃ j, m' = j + 1 := ⟨m' - 1, by omega⟩
          rw [Nat.div_eq_iff hH]; rw [hn, Nat.succ_mul]; constructor <;> simp only [Nat.add_sub_cancel] <;> omega
        have d3 : (((n - 1) / H : ℕ) : ℝ) + 1 = ((n / H : ℕ) : ℝ) := by rw [d1, d2]; exact_mod_cast Nat.sub_add_cancel m0
        have d4 : (if n = 0 ∨ good (l.next h (π n h) o).2.2 then (0 : ℝ) else 1) ≤ (if left h.1 = 0 ∧ (l.next h (π n h) o).2.2.2.2.2 < s then (1 : ℝ) else 0) + q n (l.next h (π n h) o) := by
          by_cases hg : good (l.next h (π n h) o).2.2
          · rw [ite_eq_left (Or.inr hg)]; split_ifs <;> linarith
          · rw [ite_eq_right (not_or.2 ⟨n0.ne', hg⟩)]
            by_cases hf : F (l.next h (π n h) o).2.2.2.1
            · by_cases hj : (l.next h (π n h) o).2.2.2.2.2 < s
              · rw [ite_eq_left ⟨h1, hj⟩]; linarith
              · exact (hg ⟨hf, not_lt.1 hj, (sd (hh.next (o := o) trivial e)).way⟩).elim
            · rw [show q n (l.next h (π n h) o) = 1 from ite_eq_right hf]; split_ifs <;> linarith
        rw [← d3, add_mul, one_mul]
        simp only [howe]; linarith)
  refine T.trans ?_
  -- the sum
  have h3 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h3
  have h3' : room N x₁ ≤ nats k B v N := h3
  have eU : Z / (κ * v * E / θ) = Z * θ / (κ * v * E) := by field_simp
  rw [eU]
  have U0 : 0 ≤ Z / Real.log (1 + Z * θ / (κ * v * E)) := div_nonneg hZ.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have g1 := mul_le_mul_of_nonneg_left h3' U0
  have F1 : F (1, 0) := ⟨.one, fun x => by simp, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩
  have b1 : bad N x₁ ≤ 1 / N := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, fresh, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    simpa only [hbad, mul_one] using mul_le_mul_of_nonneg_left h5 (by positivity : (0 : ℝ) ≤ 1 / N)
  have b2 : q N x₁ ≤ 1 / N := by
    have : q N x₁ = min 1 (bad N x₁) := ite_eq_left F1
    rw [this]; exact (min_le_right _ _).trans b1
  have b3 : R * H * ((((N - 1) / H : ℕ) : ℝ) * q N x₁) ≤ R := by
    have h6 : (((N - 1) / H : ℕ) : ℝ) * H ≤ N := by exact_mod_cast (Nat.div_mul_le_self _ _).trans (Nat.sub_le _ _)
    calc _ ≤ R * H * ((((N - 1) / H : ℕ) : ℝ) * (1 / N)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b2 (Nat.cast_nonneg _)) RH.le
      _ = R * ((((N - 1) / H : ℕ) : ℝ) * H / N) := by ring
      _ ≤ R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) hR.le
      _ = R := mul_one _
  have j1 : J N x₁ ≤ nats k B v N / Real.log κ := by
    have e6 : J N x₁ = (room N x₁ + Real.log (1 : Matrix k k ℝ).det - Real.log (1 : Matrix k k ℝ).det) / Real.log κ := rfl
    rw [e6]; exact div_le_div_of_nonneg_right (by linarith) lκ.le
  have s1 : ((s - 1 : ℕ) : ℝ) = s - 1 := by rw [Nat.cast_sub hs1, Nat.cast_one]
  have s0 : (0 : ℝ) ≤ s - 1 := by rw [← s1]; exact Nat.cast_nonneg _
  have o1 : owe N x₁ = (s - 1) + (s - 1) * J N x₁ + (((N - 1) / H : ℕ) : ℝ) * q N x₁ := by
    simp only [howe]; rw [show (s - 1 - x₁.2.2.2.2.2 : ℕ) = s - 1 from rfl, s1]
  have i1 : (if good (fresh π₀) then (0 : ℝ) else 1) ≤ 1 := by split_ifs <;> norm_num
  have g2 : R * H * ((if good (fresh π₀) then 0 else 1) + owe N x₁) ≤ R * H * (s + (s - 1) * (nats k B v N / Real.log κ)) + R := by
    have := mul_le_mul_of_nonneg_left (add_le_add i1 (add_le_add_right (mul_le_mul_of_nonneg_left j1 s0) ((s : ℝ) - 1))) RH.le
    rw [o1]; linarith
  have g3 : Z * (nats k B v N / Real.log (1 + Z * θ / (κ * v * E))) = Z / Real.log (1 + Z * θ / (κ * v * E)) * nats k B v N := by ring
  rw [g3]
  linarith
/-- **Sure moves**, any body: `s = H`, `Z = R H`. -/
theorem once_sure [Nonempty k] (K : Clock Q H left) {away : G → A → G} (hm : ∀ g a x, 0 < Q.c g a x → 0 < left g → Q.go g a x = away g a) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hκ : 1 < κ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (π₀ : G → A)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes W left φ v (E / (2 * θ)) κ) acts N (g₀, fresh π₀, fresh π₀) ≤
      N * (θ + 2 * ζ) + R * H * (nats k B v N / Real.log (1 + R * H * θ / (κ * v * E))) + R * H * (H + (H - 1) * (nats k B v N / Real.log κ)) + R := by
  have hH : 0 < H := by omega
  have RH : 0 < R * H := mul_pos hR (Nat.cast_pos.2 hH)
  exact once K hv hY hS0 hR hθ hκ hr' hc hS hB hE hlo hhi (settles K) hH RH (caps_sure K hm RH.le) π₀ hN h0 C σ hx
end Once

/-! ### The bettering is paid for at every change of belief -/

section Halls
variable {d L C : ℕ} {δ : ℝ} {p : ℕ → ℝ}

/-- Halls `0 … d`, each `C` acts long, a room of `L` acts at the end of each. In a hall one may cross to any lower one, never back; in a room one stays. An episode begins in the topmost hall. All is sure. -/
def halls (d L C : ℕ) (hL : 0 < L) : Map (ℕ × Fin (C + L)) (Fin (d + 1)) Unit where
  c _ _ _ := 1
  go g a _ := if g.2.val = 0 then (d, ⟨C + L - 1, by omega⟩) else (if g.2.val < L then g.1 else min g.1 a.val, ⟨g.2.val - 1, by omega⟩)
  nn _ _ _ := zero_le_one
  one _ _ := by simp

lemma halls_clock (hL : 0 < L) : Clock (halls d L C hL) (C + L) (fun g => g.2.val) where
  lt g := g.2.isLt
  tick g a x _ hg := by simp only [halls, ite_eq_right hg.ne']; omega
  fresh g a x _ hg := by simp only [halls, ite_eq_left hg]; omega
  law g g' a a' hg hg' f := by simp only [halls, ite_eq_left hg, ite_eq_left hg']

/-- What acts pay: in room `j` an act pays `q j`, in hall `j` it costs `δ j`. -/
def fee (δ : ℝ) (L : ℕ) (q : ℕ → ℝ) (g : ℕ × Fin (C + L)) (_ : Fin (d + 1)) : ℝ := if g.2.val < L then q g.1 else -(δ * g.1)

/-- The room one comes to. -/
def ends (L : ℕ) (π : ℕ × Fin (C + L) → Fin (d + 1)) : (l : ℕ) → l < C + L → ℕ → ℕ
  | 0, _, j => j
  | l + 1, h, j => ends L π l (by omega) (if l + 1 < L then j else min j (π (j, ⟨l + 1, h⟩)).val)

open Classical in
/-- What is told of a room: `p j`, until one has been there; then what it pays, which is nothing but in room `d`. -/
noncomputable def word (p : ℕ → ℝ) (d : ℕ) (seen : Set ℕ) (j : ℕ) : ℝ := if j ∈ seen ∧ j ≠ d then 0 else p j

/-- **The agent**, episode by episode: the way it holds, and the rooms it has seen. -/
noncomputable def halled (p : ℕ → ℝ) (δ : ℝ) (d L C : ℕ) (hL : 0 < L) : ℕ → (ℕ × Fin (C + L) → Fin (d + 1)) × Set ℕ
  | 0 => (fun _ => 0, ∅)
  | e + 1 => (better (halls d L C hL) (fun g => g.2.val) (fee δ L (word p d (halled p δ d L C hL e).2)) (halled p δ d L C hL e).1,
      insert (ends L (better (halls d L C hL) (fun g => g.2.val) (fee δ L (word p d (halled p δ d L C hL e).2)) (halled p δ d L C hL e).1) (C + L - 1) (by omega) d) (halled p δ d L C hL e).2)

variable (hL : 0 < L) (π : ℕ × Fin (C + L) → Fin (d + 1)) (q : ℕ → ℝ)

/-- The worth of the held way from hall or room `j`, `l` acts left after this one. -/
noncomputable def vl (l : ℕ) (hl : l < C + L) (j : ℕ) : ℝ := along (halls d L C hL) (fun _ => π) (fee δ L q) (l + 1) (j, ⟨l, hl⟩)

lemma vl_room : ∀ l (h : l < C + L) j, l < L → vl (δ := δ) hL π q l h j = (l + 1) * q j
  | 0, h, j, hl => by simp [vl, along, fee, hl]
  | l + 1, h, j, hl => by
    have h1 := vl_room l (by omega) j (by omega)
    have h2 : vl (δ := δ) hL π q (l + 1) h j = q j + vl (δ := δ) hL π q l (by omega) j := by
      rw [vl, along]; simp [halls, fee, hl, vl]
    rw [h2, h1]; push_cast; ring

lemma vl_hall (l : ℕ) (h : l + 1 < C + L) (j : ℕ) (hl : L ≤ l + 1) : vl (δ := δ) hL π q (l + 1) h j = -(δ * j) + vl (δ := δ) hL π q l (by omega) (min j (π (j, ⟨l + 1, h⟩)).val) := by
  rw [vl, along]; simp [halls, fee, not_lt.2 hl, vl]

lemma look_hall (l : ℕ) (h : l + 1 < C + L) (j : ℕ) (hl : L ≤ l + 1) (a) : look (halls d L C hL) (fun g => g.2.val) (fee δ L q) π (j, ⟨l + 1, h⟩) a = -(δ * j) + vl (δ := δ) hL π q l (by omega) (min j a.val) := by
  rw [look]; simp [halls, fee, not_lt.2 hl, vl]

/-- Below hall `k` nothing is to be had. -/
lemma vl_low (hδ : 0 ≤ δ) {k : ℕ} (h0 : ∀ j < k, q j ≤ 0) : ∀ l (h : l < C + L) j, j < k → vl (δ := δ) hL π q l h j ≤ 0
  | 0, h, j, hj => by rw [vl_room hL π q 0 h j hL]; simpa using h0 j hj
  | l + 1, h, j, hj => by
    by_cases hl : l + 1 < L
    · rw [vl_room hL π q _ h j hl]; exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (h0 j hj)
    · rw [vl_hall hL π q l h j (not_lt.1 hl)]
      have h1 := vl_low hδ h0 l (by omega) (min j (π (j, ⟨l + 1, h⟩)).val) (lt_of_le_of_lt (min_le_left _ _) hj)
      have h2 : 0 ≤ δ * j := by positivity
      linarith

lemma vl_zero (h0 : q 0 = 0) : ∀ l (h : l < C + L), vl (δ := δ) hL π q l h 0 = 0
  | 0, h => by rw [vl_room hL π q 0 h 0 hL, h0, mul_zero]
  | l + 1, h => by
    by_cases hl : l + 1 < L
    · rw [vl_room hL π q _ h 0 hl, h0, mul_zero]
    · rw [vl_hall hL π q l h 0 (not_lt.1 hl), Nat.zero_min, vl_zero h0 l]; simp

/-- After `i` betterings by a belief under which `k` is the best room: from hall `k` and above one crosses to `k` where at most `i` places of the hall are left, and further off still to a room that is known to be bad. -/
def Lag (k i : ℕ) (π : ℕ × Fin (C + L) → Fin (d + 1)) : Prop := ∀ j, k ≤ j → j ≤ d → ∀ l (h : l < C + L), L ≤ l → (l < L + i → min j (π (j, ⟨l, h⟩)).val = k) ∧ (L + i ≤ l → min j (π (j, ⟨l, h⟩)).val < k)

variable {π q}
lemma vl_mended {k i : ℕ} (hkd : k ≤ d) (hI : Lag k i π) : ∀ l (h : l < C + L), L ≤ l → l < L + i → ∀ j, k ≤ j → j ≤ d → vl (δ := δ) hL π q l h j = -(δ * j) - δ * k * (l - L : ℕ) + L * q k
  | 0, h, h1, _, j, _, _ => by omega
  | l + 1, h, h1, h2, j, hj, hj' => by
    rw [vl_hall hL π q l h j h1, (hI j hj hj' _ h h1).1 h2]
    by_cases hl : l < L
    · have : l + 1 = L := by omega
      rw [vl_room hL π q l _ k hl, show l + 1 - L = 0 by omega]
      have e : (l : ℝ) + 1 = L := by exact_mod_cast this
      rw [e]; push_cast; ring
    · rw [vl_mended hkd hI l (by omega) (not_lt.1 hl) (by omega) k le_rfl hkd, show l + 1 - L = (l - L) + 1 by omega]; push_cast; ring

/-- **One bettering mends one place more of each hall.** -/
lemma lag_step (hδ : 0 < δ) {k i : ℕ} (hk : 1 ≤ k) (hkd : k ≤ d) (q0 : q 0 = 0) (hlow : ∀ j < k, q j ≤ 0) (hbest : ∀ j, k < j → j ≤ d → q j < q k) (hbig : δ * d * (C + L) < L * q k) (hI : Lag k i π) :
    Lag k (i + 1) (better (halls d L C hL) (fun g => g.2.val) (fee δ L q) π) := by
  have L0 : (0 : ℝ) < L := by exact_mod_cast hL
  have dk : δ * k * (C + L) ≤ δ * d * (C + L) := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (by exact_mod_cast hkd) hδ.le) (by positivity)
  have qk : 0 < L * q k := lt_of_le_of_lt (by positivity) hbig
  intro j hj hj' l h hl
  obtain ⟨l, rfl⟩ : ∃ l', l = l' + 1 := ⟨l - 1, by omega⟩
  set a := better (halls d L C hL) (fun g => g.2.val) (fee δ L q) π (j, ⟨l + 1, h⟩) with ha
  set v := vl (δ := δ) hL π q l (by omega) with hv
  have top : ∀ x : ℕ, x ≤ j → v x ≤ v (min j a.val) := fun x hx => by
    have h1 := le_top (look (halls d L C hL) (fun g => g.2.val) (fee δ L q) π) (j, ⟨l + 1, h⟩) ⟨x, by omega⟩
    rw [← best_top] at h1
    change _ ≤ look _ _ _ _ _ a at h1
    rw [look_hall hL π q l h j hl, look_hall hL π q l h j hl] at h1
    simp only [min_eq_right hx] at h1; linarith
  have mj : min j a.val ≤ j := min_le_left _ _
  set x := min j a.val with hx
  have low : x < k → v x ≤ 0 := fun h => vl_low hL π q hδ.le hlow l _ x h
  constructor
  · intro hi
    have h1 := top k hj
    by_contra hne
    by_cases hl' : l < L
    · have hr : ∀ y, v y = (l + 1) * q y := fun y => vl_room hL π q l _ y hl'
      have qp : 0 < q k := pos_of_mul_pos_right qk L0.le
      have l0 : (0 : ℝ) < l + 1 := by positivity
      rw [hr, hr] at h1
      have h2 := le_of_mul_le_mul_left h1 l0
      rcases lt_or_gt_of_ne hne with h3 | h3
      · linarith [hlow x h3]
      · linarith [hbest x h3 (mj.trans hj')]
    · have hm : ∀ y, k ≤ y → y ≤ d → v y = -(δ * y) - δ * k * (l - L : ℕ) + L * q k := vl_mended hL hkd hI l _ (not_lt.1 hl') (by omega)
      rw [hm k le_rfl hkd] at h1
      rcases lt_or_gt_of_ne hne with h3 | h3
      · have h4 := low h3
        have h5 : ((l - L : ℕ) : ℝ) + 1 ≤ C + L := by exact_mod_cast (by omega : l - L + 1 ≤ C + L)
        have h6 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ δ * k)
        linarith
      · rw [hm x h3.le (mj.trans hj')] at h1
        have : δ * k < δ * x := mul_lt_mul_of_pos_left (by exact_mod_cast h3) hδ
        linarith
  · intro hi
    by_contra hne
    have h3 := not_lt.1 hne
    have h1 := top 0 (Nat.zero_le _)
    have h0 : v 0 = 0 := vl_zero hL π q q0 l _
    rw [h0] at h1
    obtain ⟨l', rfl⟩ : ∃ l', l = l' + 1 := ⟨l - 1, by omega⟩
    have h4 : v x = -(δ * x) + vl (δ := δ) hL π q l' (by omega) (min x (π (x, ⟨l' + 1, by omega⟩)).val) := vl_hall hL π q l' (by omega) x (by omega)
    have h5 := vl_low hL π q hδ.le hlow l' (by omega) _ ((hI x h3 (mj.trans hj') (l' + 1) (by omega) (by omega)).2 (by omega))
    have h6 : 0 < δ * x := mul_pos hδ (by exact_mod_cast (by omega : 0 < x))
    linarith

variable (π) in
lemma ends_le : ∀ l (h : l < C + L) j, ends L π l h j ≤ j
  | 0, _, _ => le_rfl
  | l + 1, h, j => by rw [ends]; refine (ends_le l _ _).trans ?_; split_ifs; exacts [le_rfl, min_le_left _ _]

lemma ends_at {k i : ℕ} (hkd : k ≤ d) (hI : Lag k i π) : ∀ l (h : l < C + L), l < L + i → ends L π l h k = k
  | 0, _, _ => rfl
  | l + 1, h, hl => by
    rw [ends]
    split_ifs with h1
    · exact ends_at hkd hI l _ (by omega)
    · rw [(hI k le_rfl hkd _ h (not_lt.1 h1)).1 hl]; exact ends_at hkd hI l _ (by omega)

/-- Rooms below `k` seen, and `i` places mended since. -/
def Stage (p : ℕ → ℝ) (δ : ℝ) (d L C : ℕ) (hL : 0 < L) (e k i : ℕ) : Prop := Lag k i (halled p δ d L C hL e).1 ∧ ∀ j, 1 ≤ j → j ≤ d → (j ∈ (halled p δ d L C hL e).2 ↔ j < k)

lemma stage_mends (hδ : 0 < δ) (p0 : p 0 = 0) (hp : ∀ j j', 1 ≤ j → j < j' → j' ≤ d → p j' < p j) (hbig : δ * d * (C + L) < L * p d) {e k i : ℕ} (hk : 1 ≤ k) (hkd : k ≤ d) (hS : Stage p δ d L C hL e k i) :
    Lag k (i + 1) (halled p δ d L C hL (e + 1)).1 := by
  obtain ⟨hI, hs⟩ := hS
  have hq : ∀ j, k ≤ j → j ≤ d → word p d (halled p δ d L C hL e).2 j = p j := fun j h1 h2 => ite_eq_right fun h => absurd ((hs j (by omega) h2).1 h.1) (by omega)
  have hz : word p d (halled p δ d L C hL e).2 0 = 0 := by rw [word]; split_ifs; exacts [rfl, p0]
  refine lag_step hL hδ hk hkd hz (fun j hj => ?_) (fun j h1 h2 => ?_) ?_ hI
  · rcases Nat.eq_zero_or_pos j with h | h
    · rw [h, hz]
    · exact le_of_eq (ite_eq_left ⟨(hs j h (by omega)).2 hj, by omega⟩)
  · rw [hq j h1.le h2, hq k le_rfl hkd]; exact hp k j hk h1 h2
  · rw [hq k le_rfl hkd]
    refine hbig.trans_le (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
    rcases Nat.lt_or_ge k d with h | h
    · exact (hp k d hk h le_rfl).le
    · rw [le_antisymm hkd h]

/-- **Where the agent is after `e` episodes.** -/
lemma stages (hδ : 0 < δ) (hC : 0 < C) (p0 : p 0 = 0) (hp : ∀ j j', 1 ≤ j → j < j' → j' ≤ d → p j' < p j) (hbig : δ * d * (C + L) < L * p d) :
    ∀ e, e < d * C → Stage p δ d L C hL e (e / C + 1) (e % C)
  | 0, he => by
    refine ⟨fun j _ _ l h _ => ⟨fun h => by simp at h; omega, fun _ => by simp [halled]⟩, fun j h1 _ => ?_⟩
    simp only [halled, Set.mem_empty_iff_false, false_iff, Nat.zero_div]; omega
  | e + 1, he => by
    have ih := stages hδ hC p0 hp hbig e (by omega)
    have hkd : e / C + 1 ≤ d := Nat.succ_le_of_lt ((Nat.div_lt_iff_lt_mul hC).2 (by omega))
    have hm := stage_mends hL hδ p0 hp hbig (Nat.le_add_left 1 _) hkd ih
    have hr := Nat.mod_lt e hC
    set k := e / C + 1 with hk
    set i := e % C with hi
    have hein : ∀ j, j ∈ (halled p δ d L C hL (e + 1)).2 ↔ j = ends L (halled p δ d L C hL (e + 1)).1 (C + L - 1) (by omega) d ∨ j ∈ (halled p δ d L C hL e).2 := fun j => Iff.rfl
    have first : ends L (halled p δ d L C hL (e + 1)).1 (C + L - 1) (by omega) d = ends L (halled p δ d L C hL (e + 1)).1 (C + L - 2) (by omega) (min d ((halled p δ d L C hL (e + 1)).1 (d, ⟨C + L - 1, by omega⟩)).val) := by
      obtain ⟨l, hl⟩ : ∃ l, C + L = l + 2 := ⟨C + L - 2, by omega⟩
      have e1 : C + L - 1 = l + 1 := by omega
      have e2 : C + L - 2 = l := by omega
      simp only [e1, e2, ends]
      rw [ite_eq_right (by omega)]
    have hk1 := hm d hkd le_rfl (C + L - 1) (by omega) (by omega)
    by_cases h1 : i + 1 < C
    · have e1 : (e + 1) / C = e / C := by rw [Nat.succ_div_of_not_dvd]; intro h; have := Nat.mod_eq_zero_of_dvd h; rw [Nat.add_mod, ← hi] at this; rcases Nat.lt_or_ge 1 C with h2 | h2 <;> simp [Nat.mod_eq_of_lt, h2, h1] at this
      have e2 : (e + 1) % C = i + 1 := by
        have := Nat.div_add_mod e C; have := Nat.div_add_mod (e + 1) C; rw [e1] at this; omega
      rw [e1, e2]
      refine ⟨hm, fun j h2 h3 => ?_⟩
      rw [hein, ih.2 j h2 h3, first]
      have h4 := ends_le (halled p δ d L C hL (e + 1)).1 (C + L - 2) (by omega) (min d ((halled p δ d L C hL (e + 1)).1 (d, ⟨C + L - 1, by omega⟩)).val)
      have h5 := hk1.2 (by omega)
      omega
    · have hie : i + 1 = C := by omega
      have hdiv := Nat.div_add_mod e C
      have e3 : e + 1 = C * k := by rw [hk, Nat.mul_succ]; omega
      have e1 : (e + 1) / C = k := by rw [e3]; exact Nat.mul_div_cancel_left _ hC
      have e2 : (e + 1) % C = 0 := by rw [e3]; exact Nat.mul_mod_right _ _
      have hkd' : k < d := by
        have : C * k < C * d := by rw [← e3, mul_comm C d]; exact he
        exact lt_of_mul_lt_mul_left this (Nat.zero_le _)
      rw [e1, e2]
      refine ⟨fun j h2 h3 l h h4 => ⟨fun h5 => by omega, fun _ => ?_⟩, fun j h2 h3 => ?_⟩
      · rw [(hm j (by omega) h3 l h h4).1 (by omega)]; omega
      · rw [hein, ih.2 j h2 h3, first, hk1.1 (by omega), ends_at hkd hm _ _ (by omega)]; omega

/-- What the rooms pay: nothing, but the last. -/
noncomputable def truth (p : ℕ → ℝ) (d : ℕ) : ℕ → ℝ := word p d Set.univ

lemma vl_straight (q : ℕ → ℝ) : ∀ l (h : l < C + L), L ≤ l → vl (δ := δ) hL (fun _ => Fin.last d) q l h d = L * q d - δ * d * (l + 1 - L : ℕ)
  | 0, h, h1 => by omega
  | l + 1, h, h1 => by
    rw [vl_hall hL _ q l h d h1]
    simp only [Fin.val_last, min_self]
    by_cases hl : l < L
    · have : l + 1 = L := by omega
      rw [vl_room hL _ q l _ d hl, show l + 1 + 1 - L = 1 by omega]
      have e : (l : ℝ) + 1 = L := by exact_mod_cast this
      rw [e]; push_cast; ring
    · rw [vl_straight q l _ (not_lt.1 hl), show l + 1 + 1 - L = (l + 1 - L) + 1 by omega]; push_cast; ring

/-- **The lag is paid at every change of belief.** Told of each room more than of the next, and right of all it has seen, the agent earns nothing in `d C - 1` whole episodes. In each the best way earns `L p d` less `δ d C`. By the best plan of its belief it would have seen all rooms in `d` episodes (by hand). -/
theorem paid_each_time (hδ : 0 < δ) (hC : 0 < C) (p0 : p 0 = 0) (hp : ∀ j j', 1 ≤ j → j < j' → j' ≤ d → p j' < p j) (hbig : δ * d * (C + L) < L * p d) :
    ((d * C - 1 : ℕ) : ℝ) * (L * p d - δ * d * C) ≤ ∑ e ∈ range (d * C - 1), (plan (halls d L C hL) (fee δ L (truth p d)) (C + L) (d, ⟨C + L - 1, by omega⟩)
      - along (halls d L C hL) (fun _ => (halled p δ d L C hL (e + 1)).1) (fee δ L (truth p d)) (C + L) (d, ⟨C + L - 1, by omega⟩)) := by
  rw [← nsmul_eq_mul, ← card_range (d * C - 1), ← sum_const, card_range]
  refine sum_le_sum fun e he => ?_
  have he : e < d * C - 1 := mem_range.1 he
  have hkd : e / C + 1 ≤ d := Nat.succ_le_of_lt ((Nat.div_lt_iff_lt_mul hC).2 (by omega))
  have hm := stage_mends hL hδ p0 hp hbig (Nat.le_add_left 1 _) hkd (stages hL hδ hC p0 hp hbig e (by omega))
  have best := along_le_plan (Q := halls d L C hL) (fee δ L (truth p d)) (fun _ _ => Fin.last d) (C + L) (d, ⟨C + L - 1, by omega⟩)
  have h1 : along (halls d L C hL) (fun _ _ => Fin.last d) (fee δ L (truth p d)) (C + L) (d, ⟨C + L - 1, by omega⟩) = L * p d - δ * d * C := by
    have h := vl_straight (δ := δ) (d := d) (C := C) hL (truth p d) (C + L - 1) (by omega) (by omega)
    rw [vl, show C + L - 1 + 1 = C + L by omega, show C + L - L = C by omega] at h
    rw [h, truth, word, ite_eq_right fun h => h.2 rfl]
  have h2 : along (halls d L C hL) (fun _ => (halled p δ d L C hL (e + 1)).1) (fee δ L (truth p d)) (C + L) (d, ⟨C + L - 1, by omega⟩) ≤ 0 := by
    set π := (halled p δ d L C hL (e + 1)).1 with hπ
    have low : ∀ j < d, truth p d j ≤ 0 := fun j hj => le_of_eq (ite_eq_left ⟨Set.mem_univ _, hj.ne⟩)
    have hm' := hm d hkd le_rfl (C + L - 1) (by omega) (by omega)
    have hlt : min d (π (d, ⟨C + L - 1, by omega⟩)).val < d := by
      by_cases hi : e % C + 1 < C
      · exact (hm'.2 (by omega)).trans_le hkd
      · have hr := Nat.mod_lt e hC
        rw [hm'.1 (by omega)]
        have := Nat.div_add_mod e C
        have h3 : C * (e / C + 1) < C * d := by rw [Nat.mul_succ, mul_comm C d]; omega
        exact lt_of_mul_lt_mul_left h3 (Nat.zero_le _)
    have hv : vl (δ := δ) hL π (truth p d) (C + L - 1) (by omega) d ≤ 0 := by
      have gen : ∀ m (h : m < C + L), m = C + L - 1 → vl (δ := δ) hL π (truth p d) m h d ≤ 0 := fun m h e => by
        rcases m with _ | m
        · omega
        · have hLm : L ≤ m + 1 := by omega
          rw [vl_hall hL π (truth p d) m h d hLm]
          have h5 := vl_low (δ := δ) hL π (truth p d) hδ.le low m (by omega) (min d (π (d, ⟨m + 1, h⟩)).val) (by simp only [e]; exact hlt)
          have : 0 ≤ δ * d := by positivity
          linarith
      exact gen _ _ rfl
    rwa [vl, show C + L - 1 + 1 = C + L by omega] at hv
  linarith
end Halls

/-! ### What is met, kept only nearly, and a belief that moves each episode -/

section Errs
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {H : ℕ} {left : G → ℕ} {ε : ℝ}

/-- By how much a critic misses its own next word: this act's told pay, and what it tells of the held way at the place come to. -/
noncomputable def off (Q : Map G A X) (left : G → ℕ) (u : G → A → ℝ) (π : G → A) (q : G → A → ℝ) (g : G) (a : A) : ℝ := q g a - (u g a + if left g = 0 then 0 else ∑ x, Q.c g a x * q (Q.go g a x) (π (Q.go g a x)))

/-- What is met, kept as `Ψ`, misses its next word by a key; told by a belief `b` that is `off · b`. -/
theorem off_reads {ι : Type*} [Fintype ι] (f Ψ : G → A → ι → ℝ) (π : G → A) (b : ι → ℝ) (g a) :
    off Q left (fun g a => f g a ⬝ᵥ b) π (fun g a => Ψ g a ⬝ᵥ b) g a = (Ψ g a - (f g a + if left g = 0 then 0 else ∑ x, Q.c g a x • Ψ (Q.go g a x) (π (Q.go g a x)))) ⬝ᵥ b := by
  rw [off, sub_dotProduct, add_dotProduct]
  split_ifs
  · rw [zero_dotProduct]
  · rw [sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]

/-- **As a value it is wrong by all acts left.** -/
theorem off_adds (K : Clock Q H left) {u : G → A → ℝ} {π : G → A} {q : G → A → ℝ} (h : ∀ g a, |off Q left u π q g a| ≤ ε) : ∀ n g, left g + 1 = n → |q g (π g) - along Q (fun _ => π) u n g| ≤ n * ε
  | 0, _, h => by omega
  | n + 1, g, hg => by
    have hn : left g = n := by omega
    have h1 := h g (π g)
    rw [off] at h1; rw [along]
    rcases Nat.eq_zero_or_pos n with e | e
    · subst e; rw [ite_eq_left hn, add_zero] at h1; simpa [along] using h1
    · rw [ite_eq_right (by omega)] at h1
      have h2 : |∑ x, Q.c g (π g) x * (q (Q.go g (π g) x) (π (Q.go g (π g) x)) - along Q (fun _ => π) u n (Q.go g (π g) x))| ≤ n * ε := by
        refine (abs_sum_le_sum_abs _ _).trans ?_
        calc _ ≤ ∑ x, Q.c g (π g) x * (n * ε) := sum_le_sum fun x _ => by
              rw [abs_mul, abs_of_nonneg (Q.nn _ _ _)]
              rcases (Q.nn g (π g) x).eq_or_lt with e' | e'
              · rw [← e', zero_mul, zero_mul]
              · exact mul_le_mul_of_nonneg_left (off_adds K h n _ (by rw [← hn]; exact K.tick g _ x e' (by omega))) e'.le
          _ = _ := by rw [← sum_mul, Q.one, one_mul]
      simp only [mul_sub, sum_sub_distrib] at h2
      rw [abs_le] at h1 h2 ⊢
      push_cast; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- The most that is told, above what is told of the held way. -/
noncomputable def gap (π : G → A) (q : G → A → ℝ) (g : G) : ℝ := top q g - q g (π g)

/-- What the bettered way earns is no less than it tells but for its own acts, one act each. -/
lemma own_acts (K : Clock Q H left) {u : G → A → ℝ} {π : G → A} {q : G → A → ℝ} (h : ∀ g a, |off Q left u π q g a| ≤ ε) : ∀ n g, left g + 1 = n → top q g ≤ along Q (fun _ => best q) u n g + n * ε
  | 0, _, h => by omega
  | n + 1, g, hg => by
    have hn : left g = n := by omega
    have h1 := (abs_le.1 (h g (best q g))).2
    rw [off, show q g (best q g) = top q g from best_top q g] at h1; rw [along]
    rcases Nat.eq_zero_or_pos n with e | e
    · subst e; rw [ite_eq_left hn] at h1; simp only [along, mul_zero, sum_const_zero]; push_cast; linarith
    · rw [ite_eq_right (by omega)] at h1
      have h2 := tick_sum K (f := fun g' => q g' (π g')) (f' := fun g' => along Q (fun _ => best q) u n g' + n * ε) g (best q g) hn (fun g' hg' => (le_top q g' _).trans (own_acts K h n g' hg')) (fun e' => by omega)
      simp only [mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul] at h2
      push_cast; linarith

/-- **What a wrong `Ψ` costs the bettered way against the best plan**: twice `ε` an act, and where the best plan goes the gap between the held way and the best that is told. If the held way is already what is told most of, or the next word is the best one's (`off` by `best q`), that is `2 ε` an act: no factor for time. -/
theorem errs (K : Clock Q H left) {u : G → A → ℝ} {π : G → A} {q : G → A → ℝ} (h : ∀ g a, |off Q left u π q g a| ≤ ε) (n g) (hg : left g + 1 = n) :
    plan Q u n g - along Q (fun _ => best q) u n g ≤ 2 * n * ε + along Q (pick Q u) (fun g a => if left g = 0 then 0 else ∑ x, Q.c g a x * gap π q (Q.go g a x)) n g := by
  have h1 := own_acts K h n g hg
  have h2 := too_little K u q n g hg
  have h3 : along Q (pick Q u) (fun g a => max 0 (-excess Q left u q g a)) n g ≤ along Q (pick Q u) (fun g a => ε + if left g = 0 then 0 else ∑ x, Q.c g a x * gap π q (Q.go g a x)) n g := along_mono (fun g a => by
    have h4 := (abs_le.1 (h g a)).1
    have e0 : 0 ≤ ε := (abs_nonneg _).trans (h g a)
    have gn : ∀ g, 0 ≤ gap π q g := fun g => sub_nonneg.2 (le_top q g _)
    rw [off] at h4; rw [excess]
    split_ifs with hl
    · rw [ite_eq_left hl] at h4; exact max_le (by linarith) (by linarith)
    · rw [ite_eq_right hl] at h4
      have h5 : 0 ≤ ∑ x, Q.c g a x * gap π q (Q.go g a x) := sum_nonneg fun x _ => mul_nonneg (Q.nn _ _ _) (gn _)
      have h6 : ∑ x, Q.c g a x * gap π q (Q.go g a x) = ∑ x, Q.c g a x * top q (Q.go g a x) - ∑ x, Q.c g a x * q (Q.go g a x) (π (Q.go g a x)) := by simp only [gap, mul_sub, sum_sub_distrib]
      exact max_le (by linarith) (by linarith)) n g
  rw [along_add, along_const] at h3
  linarith

/-- With no gap: `2 ε` an act. -/
theorem errs_settled (K : Clock Q H left) {u : G → A → ℝ} {q : G → A → ℝ} (h : ∀ g a, |off Q left u (best q) q g a| ≤ ε) (n g) (hg : left g + 1 = n) :
    plan Q u n g - along Q (fun _ => best q) u n g ≤ 2 * n * ε := by
  have h1 := errs K h n g hg
  have h2 : along Q (pick Q u) (fun g a => if left g = 0 then 0 else ∑ x, Q.c g a x * gap (best q) q (Q.go g a x)) n g = along Q (pick Q u) (fun _ _ => 0) n g := along_congr (fun g a => by simp [gap, best_top]) n g
  rw [h2, along_const, mul_zero, add_zero] at h1; exact h1

/-- **One bettering an episode after a belief that moves each episode, by a `Ψ` that is only nearly right**: behind the best plan of today's belief by what the told pay has moved in the last `n` episodes, times `2 n`, and by `(n² + n) ε`. `n` is the acts of an episode. -/
theorem follows (K : Clock Q H left) {u q : ℕ → G → A → ℝ} {π : ℕ → G → A} {δ : ℕ → ℝ} (hδ : ∀ j, 0 ≤ δ j) (hπ : ∀ j, π (j + 1) = best (q j)) (h : ∀ j g a, |off Q left (u j) (π j) (q j) g a| ≤ ε)
    (hu : ∀ j g a, |u (j + 1) g a - u j g a| ≤ δ (j + 1)) : ∀ n j g, left g + 1 = n → n ≤ j + 1 → plan Q (u j) n g - along Q (fun _ => π (j + 1)) (u j) n g ≤ (n ^ 2 + n) * ε + 2 * n * ∑ i ∈ range n, δ (j - i) := by
  have key : ∀ n j g, left g + 1 = n → n ≤ j + 1 → plan Q (u j) n g ≤ top (q j) g + n ^ 2 * ε + 2 * n * ∑ i ∈ range n, δ (j - i) := by
    intro n
    induction n with
    | zero => intro j g h; omega
    | succ n ih =>
      intro j g hg hj
      have hn : left g = n := by omega
      set a := pick Q (u j) n g with ha
      have h1 := (abs_le.1 (h j g a)).1
      have h0 := le_top (q j) g a
      rw [off] at h1; rw [plan_pick, ← ha]
      rcases Nat.eq_zero_or_pos n with e | e
      · subst e; rw [ite_eq_left hn] at h1
        have := hδ j
        simp only [plan, mul_zero, sum_const_zero, range_one, sum_singleton, Nat.sub_zero, zero_add]; push_cast; linarith
      · rw [ite_eq_right (by omega)] at h1
        obtain ⟨j, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
        set D := ∑ i ∈ range n, δ (j - i) with hD
        have D0 : 0 ≤ D := sum_nonneg fun _ _ => hδ _
        have h2 := tick_sum K (f := fun g' => plan Q (u (j + 1)) n g') (f' := fun g' => q (j + 1) g' (π (j + 1) g') + (n ^ 2 * ε + 2 * n * D + 2 * n * ε + 2 * n * δ (j + 1))) g a hn (fun g' hg' => by
          have i1 := (abs_le.1 (off_adds K (h (j + 1)) n g' hg')).1
          have i2 := own_acts K (h j) n g' hg'
          rw [← hπ] at i2
          have i3 := ih j g' hg' (by omega)
          have i4 := along_le (Q := Q) (β := pick Q (u (j + 1))) (e := fun g a => u (j + 1) g a - u j g a) (s := δ (j + 1)) (fun g a => (abs_le.1 (hu j g a)).2) n g'
          have i5 := falls (Q := Q) (u (j + 1)) (u j) n g'
          have i6 := along_le (Q := Q) (β := fun _ => π (j + 1)) (e := fun g a => u j g a - u (j + 1) g a) (s := δ (j + 1)) (fun g a => by linarith [(abs_le.1 (hu j g a)).1]) n g'
          rw [along_sub] at i6
          linarith) (fun e' => by omega)
        simp only [mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul] at h2
        have e1 : ∑ i ∈ range (n + 1), δ (j + 1 - i) = D + δ (j + 1) := by
          rw [sum_range_succ', hD]; simp only [Nat.sub_zero, Nat.add_sub_add_right]
        rw [e1]
        have := hδ (j + 1)
        push_cast; nlinarith
  intro n j g hg hj
  have h1 := key n j g hg hj
  have h2 := own_acts K (h j) n g hg
  rw [← hπ] at h2; linarith
end Errs

/-! ### The price of an honest belief, lived by a way that is only nearly best -/

section Nearly
open PricedEpisodes (Body price stays doubt stays_nonneg stays_mono stays_more stays_succ asks_mono shown_counts asked_comes told_psd doubt_nonneg doubt_mono step_root one_episode Under later_pos)
open MeasureTheory
open scoped ENNReal
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : PricedEpisodes.Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F P₀ : Matrix k k ℝ} {τ : ℝ} {T : U → O → Matrix k k ℝ} {menu : H → Set U} {ε ρ c S K c₀ : ℝ} {N : ℕ} {σ : ℕ → H → U} {short : ℕ → ℝ}

/-- As `PricedEpisodes.Priced`, but the way lived may be worth `short n` less than the best looked at. -/
def Nearly (B : Body k U O L) (M : PricedEpisodes.Mind k H Y) (g : ι → k → ℝ) (F : Matrix k k ℝ) (τ : ℝ) (T : U → O → Matrix k k ℝ) (menu : H → Set U) (short : ℕ → ℝ) (σ : ℕ → H → U) : Prop :=
  ∀ n h, σ n h ∈ menu h ∧ ∀ u ∈ menu h, B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) u ≤ B.worth T (price g F τ n (M.C h)⁻¹) (M.mean h) (σ n h) + short n

lemma nearly_chosen (Q : PricedEpisodes.Fits B M top g F P₀ τ T menu ε ρ c S K N) (hP : Nearly B M g F τ T menu short σ) {n h} (hn : n < N) (hh : Under P₀ (M.C h)⁻¹) :
    ∃ b : O → ℝ, (∀ o, 0 ≤ b o) ∧ (∀ o h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L (σ n h) o → Under P₀ (M.C h')⁻¹ ∧ stays g F τ n (M.C h')⁻¹ ≤ b o) ∧
      top (M.mean h) - B.pay (M.mean h) (σ n h) + ∑ o, B.p (σ n h) o * b o + doubt g (M.C h)⁻¹ ≤ stays g F τ (n + 1) (M.C h)⁻¹ + short n ∧
      ∃ a, max (stays g F τ n (M.C h)⁻¹ - S) 0 ^ 2 ≤ K * a ∧ ∑ o, B.p (σ n h) o * b o ≤ stays g F τ n (M.C h)⁻¹ - a + c + short n := by
  have τ0 : 0 < τ := by linarith [Q.hτ]
  have p0 := (M.pos h).inv
  set P := (M.C h)⁻¹ with hPd
  set u := σ n h with hu
  obtain ⟨hm, hw⟩ := hP n h
  have hA : ∀ o, (P + B.told Y L u o).PosDef := fun o => p0.add_posSemidef (told_psd B L u o)
  have hs : ∀ o, stays g F τ n (P + B.told Y L u o) ≤ stays g F τ n P - (price g F τ n P * T u o).trace := fun o =>
    asked_comes p0 (hA o) Q.hF (Q.hT u o) Q.hτ (fun y => (Q.warm h u hm o y).trans (mul_le_mul_of_nonneg_left (hh y) (by linarith [Q.hτ]))) (fun y => by
      have := Q.counted h u hm o y; simp only [add_mulVec, dotProduct_add]; linarith) n
  have hsum : ∑ o, B.p u o * stays g F τ n (P + B.told Y L u o) ≤ stays g F τ n P - (price g F τ n P * B.shows T u).trace := by
    calc _ ≤ ∑ o, B.p u o * (stays g F τ n P - (price g F τ n P * T u o).trace) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hs o) (B.nn u o)
      _ = _ := by simp only [mul_sub, sum_sub_distrib, ← sum_mul]; rw [B.one, one_mul, B.asked]
  have hup := Q.up (M.mean h) u
  refine ⟨fun o => stays g F τ n (P + B.told Y L u o), fun o => stays_nonneg (hA o) Q.hF τ0 n, fun o h' e => ⟨fun y => ?_, by rw [e]⟩, ?_, ?_⟩
  · have := (told_psd B (Y := Y) L u o).dotProduct_mulVec_nonneg y
    rw [e, add_mulVec, dotProduct_add]; simp only [star_trivial] at this; linarith [hh y]
  · obtain ⟨u₀, m0, h1, -, h3⟩ := Q.best h
    have h4 := hw u₀ m0
    have h5 := asks_mono (g := g) (F := F) (P := P) τ0 h3 n
    have h6 := shown_counts (g := g) p0 Q.hF τ0 n
    rw [stays_succ]
    simp only [Body.worth] at h4
    linarith
  · obtain ⟨u₁, m1, h1⟩ := Q.asks h hh n hn
    have h4 := hw u₁ m1
    have h5 := Q.near h u₁ m1
    simp only [Body.worth] at h4
    exact ⟨_, h1, by linarith⟩

lemma nearly_worse (Q : PricedEpisodes.Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (h0 : ∀ n, 0 ≤ short n) (hP : Nearly B M g F τ T menu short σ) (n) (hn : n ≤ N) : ∀ h, Under P₀ (M.C h)⁻¹ →
    ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ ENNReal.ofReal (n * ε + ρ * (stays g F τ n (M.C h)⁻¹ + ∑ i ∈ range n, short i)) := by
  have hρ : 0 ≤ ρ := by linarith [Q.hρ]
  induction n with
  | zero => intro h _; simp [Body.lose]
  | succ n ih =>
    intro h hh
    obtain ⟨b, b0, b1, b2, -⟩ := nearly_chosen Q hP (Nat.lt_of_succ_le hn) hh
    obtain ⟨u₀, -, h1, h2, -⟩ := Q.best h
    set s := ∑ i ∈ range n, short i with hs
    have s0 : 0 ≤ s := sum_nonneg fun i _ => h0 i
    have e : ∑ o, B.p (σ n h) o * (n * ε + ρ * (b o + s)) = n * ε + ρ * (∑ o, B.p (σ n h) o * b o + s) := by
      have e1 : ∀ o, B.p (σ n h) o * (n * ε + ρ * (b o + s)) = B.p (σ n h) o * (n * ε + ρ * s) + ρ * (B.p (σ n h) o * b o) := fun o => by ring
      simp only [e1, sum_add_distrib, ← sum_mul, ← mul_sum, B.one]; ring
    have hε := Q.hε
    refine (one_episode Q hσ n h h1 h2 (b := fun o => n * ε + ρ * (b o + s)) (fun o => add_nonneg (by positivity) (mul_nonneg hρ (add_nonneg (b0 o) s0))) fun o h' e => ?_).trans (ENNReal.ofReal_le_ofReal ?_)
    · obtain ⟨h3, h4⟩ := b1 o h' e
      exact (ih (by omega) h' h3).trans (ENNReal.ofReal_le_ofReal (by gcongr))
    · rw [e, sum_range_succ, ← hs]; push_cast
      have h5 := Q.up (M.mean h) (σ n h)
      have h6 := mul_le_mul_of_nonneg_left b2 hρ
      nlinarith [Q.hρ]

lemma nearly_early (Q : PricedEpisodes.Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (h0 : ∀ n, 0 ≤ short n) (hP : Nearly B M g F τ T menu short σ) (hc₀ : doubt g P₀ ≤ c₀) {J : ℕ} (hJ : 0 < J) (r) (hr : r ≤ J) : ∀ n ≤ N, ∀ h, Under P₀ (M.C h)⁻¹ →
    ∫⁻ w, M.bel h w * B.lose M top σ n w h ≤ ENNReal.ofReal (n * ε + ρ * ((1 - (((J : ℝ) - r) / J) ^ 2) * S + (((J : ℝ) - r) / J) ^ 2 * stays g F τ n (M.C h)⁻¹ + r * (K / J ^ 2 + 2 * c + c₀) + ∑ i ∈ range n, short i)) := by
  have hρ : 0 ≤ ρ := by linarith [Q.hρ]
  have J0 : (0 : ℝ) < J := by exact_mod_cast hJ
  have τ0 : 0 < τ := by linarith [Q.hτ]
  induction r with
  | zero =>
    intro n hn h hh
    refine (nearly_worse Q hσ h0 hP n hn h hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
    simp only [Nat.cast_zero, sub_zero, div_self J0.ne']; ring
  | succ r ih =>
    intro n hn h hh
    cases n with
    | zero => simp [Body.lose]
    | succ n =>
      obtain ⟨b, b0, b1, -, a, h7, h8⟩ := nearly_chosen Q hP (Nat.lt_of_succ_le hn) hh
      obtain ⟨u₀, m0, h1, h2, -⟩ := Q.best h
      have c0 : 0 ≤ c := by have := Q.near h u₀ m0; linarith
      have d0 : 0 ≤ c₀ := (doubt_nonneg Q.hP₀).trans hc₀
      have hε := Q.hε; have hK := Q.hK; have hS := Q.hS
      set s := ∑ i ∈ range n, short i with hs
      have s0 : 0 ≤ s := sum_nonneg fun i _ => h0 i
      set z : ℝ := J - r with hz
      have z1 : 1 ≤ z := by have : ((r : ℝ) + 1) ≤ J := by exact_mod_cast hr
                            linarith
      have z2 : z ≤ J := by have : (0 : ℝ) ≤ r := Nat.cast_nonneg r
                            linarith
      have hl : (z / J) ^ 2 ≤ 1 := pow_le_one₀ (by positivity) ((div_le_one J0).2 z2)
      set X := K / (J : ℝ) ^ 2 + 2 * c + c₀ with hX
      have X0 : 0 ≤ X := by positivity
      set d := fun o => (n : ℝ) * ε + ρ * ((1 - (z / J) ^ 2) * S + (z / J) ^ 2 * b o + r * X + s) with hd
      have e : ∑ o, B.p (σ n h) o * d o = n * ε + ρ * ((1 - (z / J) ^ 2) * S + (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o + r * X + s) := by
        have e1 : ∀ o, B.p (σ n h) o * d o = B.p (σ n h) o * (n * ε + ρ * ((1 - (z / J) ^ 2) * S + r * X + s)) + ρ * (z / J) ^ 2 * (B.p (σ n h) o * b o) := fun o => by simp only [hd]; ring
        simp only [e1, sum_add_distrib, ← sum_mul, ← mul_sum, B.one]; ring
      refine (one_episode Q hσ n h h1 h2 (b := d) (fun o => ?_) fun o h' e => ?_).trans (ENNReal.ofReal_le_ofReal ?_)
      · have := b0 o
        have : 0 ≤ (1 - (z / J) ^ 2) * S := mul_nonneg (by linarith) hS
        positivity
      · obtain ⟨h3, h4⟩ := b1 o h' e
        exact (ih (by omega) n (by omega) h' h3).trans (ENNReal.ofReal_le_ofReal (by simp only [hd]; gcongr))
      · rw [e, sum_range_succ, ← hs]
        have h5 := Q.near h _ (hP n h).1
        have h9 : doubt g (M.C h)⁻¹ ≤ c₀ := (doubt_mono Q.hP₀ (M.pos h).inv hh).trans hc₀
        have h10 := step_root hK J0 z1 h7
        have h11 := stays_more (g := g) (M.pos h).inv Q.hF τ0 n
        have h12 : ((z - 1) / J) ^ 2 * stays g F τ n (M.C h)⁻¹ ≤ ((z - 1) / J) ^ 2 * stays g F τ (n + 1) (M.C h)⁻¹ := by gcongr
        have h13 : (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o ≤ (z / J) ^ 2 * (stays g F τ n (M.C h)⁻¹ - S - a) + (z / J) ^ 2 * S + (c + short n) := by nlinarith [mul_le_mul_of_nonneg_left h8 (sq_nonneg (z / J)), h0 n]
        have h14 : c ≤ ρ * c := le_mul_of_one_le_left c0 Q.hρ
        have e2 : (J : ℝ) - (r + 1 : ℕ) = z - 1 := by rw [hz]; push_cast; ring
        have h15 : (z / J) ^ 2 * ∑ o, B.p (σ n h) o * b o + (1 - (z / J) ^ 2) * S + r * X + doubt g (M.C h)⁻¹ + c ≤ (1 - ((z - 1) / J) ^ 2) * S + ((z - 1) / J) ^ 2 * stays g F τ (n + 1) (M.C h)⁻¹ + ((r + 1 : ℕ) : ℝ) * X + short n := by
          push_cast; rw [hX] at *; nlinarith
        have h16 := mul_le_mul_of_nonneg_left h15 hρ
        rw [e2]; push_cast at h16 ⊢
        nlinarith

/-- **The priced agent, lived nearly**: what each episode's way is short of the best by its own price is owed once, and nothing more. That the way is better than the last one isn't enough: `short` is against the best looked at. -/
theorem nearly_loses (Q : PricedEpisodes.Fits B M top g F P₀ τ T menu ε ρ c S K N) (hσ : ∀ n, Measurable (σ n)) (h0 : ∀ n, 0 ≤ short n) (hP : Nearly B M g F τ T menu short σ) (hc₀ : doubt g P₀ ≤ c₀) {J : ℕ} (hJ : 0 < J) {h : H} (hh : Under P₀ (M.C h)⁻¹) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (N * ε + ρ * (S + K / J + J * (2 * c + c₀) + ∑ i ∈ range N, short i)) := by
  have J0 : (0 : ℝ) < J := by exact_mod_cast hJ
  refine (nearly_early Q hσ h0 hP hc₀ hJ J le_rfl N le_rfl h hh).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [sub_self, zero_div]; field_simp; ring
end Nearly

/-- **The price by what the held way shows may go round.** Two ways, each with a key of its own; `P = 1`, `D = 1`, two terms of `PricedEpisodes.price`, their factor put as `1 / 2`. The price takes the held way's own showing `f` as sure to come, so the other way looks dearer to know. If their pay by the mean is near, each is bettered into the other, for as long as the belief stays. -/
theorem goes_round {f x : ℝ} (hf : 0 < f) (hx : 0 < x) (hx' : x < 1 / 2 * (1 - 1 / (1 + f) ^ 2)) :
    let told : Bool → Bool → ℝ := fun held w => (if w then x else 0) + 1 / 2 * (1 + 1 / (1 + if w = held then f else 0) ^ 2)
    told true true < told true false ∧ told false false < told false true := by
  have h1 : 1 / (1 + f) ^ 2 < 1 := by rw [div_lt_one (by positivity)]; nlinarith
  constructor <;> simp <;> norm_num at * <;> linarith
end NextKeys
end Bamdp

#print axioms Bamdp.NextKeys.met_reads
#print axioms Bamdp.NextKeys.told_exactly
#print axioms Bamdp.NextKeys.price_stale
#print axioms Bamdp.NextKeys.few_reads
#print axioms Bamdp.NextKeys.better_reads
#print axioms Bamdp.NextKeys.never_worse
#print axioms Bamdp.NextKeys.mended
#print axioms Bamdp.NextKeys.swept
#print axioms Bamdp.NextKeys.settles
#print axioms Bamdp.NextKeys.behind
#print axioms Bamdp.NextKeys.count
#print axioms Bamdp.NextKeys.caps_sure
#print axioms Bamdp.NextKeys.caps_any
#print axioms Bamdp.NextKeys.once
#print axioms Bamdp.NextKeys.once_sure
#print axioms Bamdp.NextKeys.paid_each_time
#print axioms Bamdp.NextKeys.off_adds
#print axioms Bamdp.NextKeys.errs
#print axioms Bamdp.NextKeys.errs_settled
#print axioms Bamdp.NextKeys.follows
#print axioms Bamdp.NextKeys.nearly_loses
#print axioms Bamdp.NextKeys.goes_round
