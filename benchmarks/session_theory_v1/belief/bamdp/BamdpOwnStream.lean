import Mathlib.Tactic
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-!
# A list of rules, one real life, no play-outs

`BamdpBonusCritic.best_of` plays the rules of a list out in worlds drawn from the belief. Here the learner has one life and only claims: `e t i` is what it says at time `t` that rule `i` would still earn if followed from there. It follows the largest claim. Everything is in pay.
No prior and no model of the world enters.

**1. Which errors are charged.** `identity`, `stream`: pay ≥ claim for `i` at the start - drops of the rule followed - claim left at the end (nothing, if the length of life is known). A drop is the claim before less what was earned less the claim after. For a rule that is not followed only its claim at the start counts. This holds for each stream, whatever moves the
claims, and all drops can be read off it. `shortfall`: the same in the mean over lives. Against the truth there is one number more, by how much the claim for `i` was too low at the start.
It is bookkeeping, not a guarantee: the drops are what was promised at the start less what was earned, plus the gains at the switches. If the claim for `i` was too high at the start, that excess is in the bound too, and only the truth about `i` would take it out again. And a drop is charged for the whole
rest of the life, though the learner may switch at once: that is where the gains at the switches come in.

**2. What may happen to the claims of the others.**
* `ledger`, `price_of_others`, in claims for the whole rest of the life: the drops add up to the excess of all claims over the truth at the start plus the net change of that excess while a rule is not followed. So the loss against `i` is at most the excess of the *others* at the start plus that change.
* `free_updates`: free is what adds nothing to that change: holding a claim while the truth holds, and lowering one. A claim that goes below the truth and comes back cancels itself. Noise of mean 0 is not free: what goes down comes back, since nothing is claimed for anyone at the end of the life, but what
  goes up and is followed stays in the sum.
  These bounds say something only if the excess at the start is small against the life. For saved versions that all start at the ceiling it is not, and the next two count better.
* `signed`: for claims per episode, against what each version earns in that episode: the loss is at most the sum of (how much `i` is claimed too low + how much the one followed is claimed too high), with signs. What moves all claims alike cancels.
* `saved`: the loss is at most the sum of `y` (the claim followed is below the truth of `i`) plus the sum of `z` (what the claim followed is still too high by from raises without evidence) plus, for each other version, the sum of `b j` over its own episodes, what its claim is too high by for want of evidence.
  So a fading claim for `i` is free until the claim followed falls below `μ i`, and then costs in every episode. Raises cost only in the episodes in which they are followed.

**3. A high start or a trial that no claim asks for.** `low_start`: if the claim for `i` moves only on own evidence and starts below what the others hold, `i` is never followed. `price`: every learner, with or without claims, random or not, that would lose at most `ε` where one of the other versions is
better by `g` loses at least `c (1 - ε / (g N))` for each of them where none is. So starting high is not the only way: trying a rule against the claims does as well. But the trials have to be paid for. `saved_const` gives the other side: `K - 1` times `B`, the sum of `b`. Without noise, when one episode
settles a claim, `B` is the excess of one episode. With a learning rate `α` and a start too high by `u` it is `u / α` (`rate_sum`). With noise `b` is of order `1 / √n` and has no bounded sum; then `saved` gives order `√(K N)`, times the root of a logarithm for the usual widths (by hand).

**4. Length of life unknown.** `saved` holds for each number of episodes. `balance`: rules that go on learning, each from its own episodes only, and that say how far they may be behind a level `μ`, `R j n` after `n` own episodes. A rule that was never followed claims `T`, which has to be at least `μ`. If what
*one* of them says is true, the learner is behind `μ` by at most the sum of `R j + c` over the rules it followed, `R j` at the count before its last episode, true or not.

What it does not say. `low` and `high` in `saved` and `true_i` in `balance` cannot be checked on the stream: they are the unmeasured number again, now at all times. With noise they hold with some chance only. What each rule earns must not depend on which others were followed: in `saved` and `price` it is fixed,
in `balance` it depends on the own episodes alone. In `saved` the claims may depend on everything, as with one network behind all of them; in `balance` a claim depends on the own episodes only.
Where the rules change what the others can earn, `stream`, `shortfall` and the ledger hold. `signed` holds too, but it then compares with what `i` would earn in episode `t` after what the learner has done, not with a life in which `i` was followed from the start. There I expect that no learner is good for
every length of life at once (not proved).

Known before: following the largest claim (upper confidence bounds: Lai and Robbins 1985, Auer, Cesa-Bianchi and Fischer 2002), the lower bound with noise, of order `√(K N)` (Auer, Cesa-Bianchi, Freund and Schapire 2002), and `balance` in substance (Cutkosky, Das and Purohit 2020; Abbasi-Yadkori, Pacchiano and
Phan 2020; Pacchiano, Dann, Gentile and Bartlett 2020).
-/

open MeasureTheory
open scoped BigOperators
namespace Bamdp.OwnStream
variable {ι : Type*}

/-! ### What the real stream charges -/

/-- **An identity.** `e t i` is what the learner claims at time `t` for the pay to come if `i` is followed from there, `p t` the rule it follows, `r t` the pay. Whatever moves the claims, and whether or not the largest is followed: pay is the claim at the start, less the
drops of the rule followed, plus what the switches gain, less the claim that is left. -/
theorem identity (e : ℕ → ι → ℝ) (p : ℕ → ι) (r : ℕ → ℝ) (γ : ℝ) (N : ℕ) :
    ∑ t ∈ Finset.range N, γ ^ t * r t + γ ^ N * e N (p N) = e 0 (p 0) - ∑ t ∈ Finset.range N, γ ^ t * (e t (p t) - r t - γ * e (t + 1) (p t)) +
      ∑ t ∈ Finset.range N, γ ^ (t + 1) * (e (t + 1) (p (t + 1)) - e (t + 1) (p t)) := by
  induction N with
  | zero => simp
  | succ N ih => rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ]; linear_combination ih

/-- **Following the largest claim.** For a rule `i` only its claim at the start enters. The rule followed is charged the drop of its own claim against what it earned. Nothing is asked of the claims of the others at any later time. -/
theorem stream {e : ℕ → ι → ℝ} {p : ℕ → ι} (hp : ∀ t i, e t i ≤ e t (p t)) (r : ℕ → ℝ) {γ : ℝ} (hγ : 0 ≤ γ) (N : ℕ) (i : ι) :
    e 0 i - ∑ t ∈ Finset.range N, γ ^ t * (e t (p t) - r t - γ * e (t + 1) (p t)) - γ ^ N * e N (p N) ≤ ∑ t ∈ Finset.range N, γ ^ t * r t := by
  have h := identity e p r γ N
  have h1 : 0 ≤ ∑ t ∈ Finset.range N, γ ^ (t + 1) * (e (t + 1) (p (t + 1)) - e (t + 1) (p t)) := Finset.sum_nonneg fun t _ => mul_nonneg (pow_nonneg hγ _) (sub_nonneg.2 (hp _ _))
  linarith [hp 0 i]

/-- **The same against the truth, in the mean over lives.** `J` is any number, for example the mean pay of a life in which `i` is followed from the start. Every term but `J` can be estimated from real streams. The life has a known length `N`, so nothing is claimed at its end. -/
theorem shortfall {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {e : ℕ → ι → Ω → ℝ} {p : ℕ → Ω → ι} {r : ℕ → Ω → ℝ} {N : ℕ} (hN : ∀ ω, e N (p N ω) ω ≤ 0)
    (hp : ∀ t i ω, e t i ω ≤ e t (p t ω) ω) (hr : ∀ t, Integrable (r t) P) (hd : ∀ t, Integrable (fun ω => e t (p t ω) ω - r t ω - e (t + 1) (p t ω) ω) P) (i : ι) (h0 : Integrable (e 0 i) P) (J : ℝ) :
    J - ∑ t ∈ Finset.range N, ∫ ω, r t ω ∂P ≤ (J - ∫ ω, e 0 i ω ∂P) + ∑ t ∈ Finset.range N, ∫ ω, (e t (p t ω) ω - r t ω - e (t + 1) (p t ω) ω) ∂P := by
  have h : ∀ ω, e 0 i ω ≤ ∑ t ∈ Finset.range N, r t ω + ∑ t ∈ Finset.range N, (e t (p t ω) ω - r t ω - e (t + 1) (p t ω) ω) := fun ω => by
    have := stream (e := fun t i => e t i ω) (p := fun t => p t ω) (fun t i => hp t i ω) (fun t => r t ω) (γ := 1) zero_le_one N i
    simp only [one_pow, one_mul] at this; linarith [hN ω]
  have h1 := integral_mono h0 ((integrable_finsetSum _ fun t _ => hr t).add (integrable_finsetSum _ fun t _ => hd t)) h
  simp only [Pi.add_apply] at h1
  rw [integral_add (integrable_finsetSum _ fun t _ => hr t) (integrable_finsetSum _ fun t _ => hd t), integral_finsetSum _ fun t _ => hr t, integral_finsetSum _ fun t _ => hd t] at h1
  linarith

/-! ### What bounds the drops: what happens to the rules that are not followed -/

section Ledger
variable {M A O : Type*} [Fintype O] [Fintype ι] [DecidableEq ι]

/-- One life. In memory `m` the act `a` has the outcome `o` with chance `ch m a o`, pays `pay m a o` and leaves the memory `nxt m a o`. The memory holds all that the learner keeps, its weights too. -/
structure Life (M A O : Type*) [Fintype O] where
  ch : M → A → O → ℝ
  pay : M → A → O → ℝ
  nxt : M → A → O → M
  pos : ∀ m a o, 0 ≤ ch m a o
  one : ∀ m a, ∑ o, ch m a o = 1

variable (G : Life M A O)

/-- Mean of `f` after the act `a`. -/
def Life.mean (a : A) (m : M) (f : O → ℝ) : ℝ := ∑ o, G.ch m a o * f o

/-- Mean over the life of the sum of `x`, with `n` episodes to come and the acts `s`. -/
def Life.along (s : ℕ → M → A) (x : ℕ → M → ℝ) : ℕ → M → ℝ
  | 0, _ => 0
  | n + 1, m => x (n + 1) m + G.mean (s (n + 1) m) m fun o => Life.along s x n (G.nxt m (s (n + 1) m) o)

/-- Mean pay to come if the rule `f` is followed for `n` episodes from the memory `m`. -/
def Life.worth (f : M → A) : ℕ → M → ℝ
  | 0, _ => 0
  | n + 1, m => G.mean (f m) m fun o => G.pay m (f m) o + Life.worth f n (G.nxt m (f m) o)

variable (π : ι → M → A) (est : ℕ → ι → M → ℝ) (p : ℕ → M → ι)

/-- The act of the learner: that of the rule it follows. -/
def act (n : ℕ) (m : M) : A := π (p n m) m

/-- By how much the claim for `i` is above the truth, with `n` episodes to come. -/
def Life.excess (n : ℕ) (i : ι) (m : M) : ℝ := est n i m - G.worth (π i) n m

/-- Mean drop of the claim of the rule followed, against what it earned. -/
def Life.drop : ℕ → M → ℝ
  | 0, _ => 0
  | n + 1, m => est (n + 1) (p (n + 1) m) m - G.mean (act π p (n + 1) m) m fun o => G.pay m (act π p (n + 1) m) o + est n (p (n + 1) m) (G.nxt m (act π p (n + 1) m) o)

/-- Mean change of the excess of the rules that are not followed, with its sign. -/
def Life.rise : ℕ → M → ℝ
  | 0, _ => 0
  | n + 1, m => ∑ j ∈ Finset.univ.erase (p (n + 1) m), (G.mean (act π p (n + 1) m) m (fun o => G.excess π est n j (G.nxt m (act π p (n + 1) m) o)) - G.excess π est (n + 1) j m)

/-- Mean pay of the learner over `n` episodes. -/
def Life.earned : ℕ → M → ℝ := G.along (act π p) fun n m => G.mean (act π p n m) m (G.pay m (act π p n m))

variable {G π est p}
omit [Fintype ι] [DecidableEq ι] in
lemma mean_add (a : A) (m : M) (f g : O → ℝ) : G.mean a m (fun o => f o + g o) = G.mean a m f + G.mean a m g := by simp only [Life.mean, mul_add, Finset.sum_add_distrib]
omit [Fintype ι] [DecidableEq ι] in
lemma mean_sub (a : A) (m : M) (f g : O → ℝ) : G.mean a m (fun o => f o - g o) = G.mean a m f - G.mean a m g := by simp only [Life.mean, mul_sub, Finset.sum_sub_distrib]
omit [Fintype ι] [DecidableEq ι] in
lemma mean_mono (a : A) (m : M) {f g : O → ℝ} (h : ∀ o, f o ≤ g o) : G.mean a m f ≤ G.mean a m g := Finset.sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h o) (G.pos m a o)
omit [DecidableEq ι] in
lemma mean_sum (a : A) (m : M) (f : ι → O → ℝ) : G.mean a m (fun o => ∑ j, f j o) = ∑ j, G.mean a m (f j) := by
  simp only [Life.mean, Finset.mul_sum]; exact Finset.sum_comm

/-- **Where the drops come from.** Over a life the drops of the rules followed add up to the excess of all claims at the start plus the net change, while a rule is not followed, of its claim above the truth. -/
theorem ledger (h0 : ∀ i m, est 0 i m = 0) (n : ℕ) (m : M) : G.along (act π p) (G.drop π est p) n m = ∑ j, G.excess π est n j m + G.along (act π p) (G.rise π est p) n m := by
  induction n generalizing m with
  | zero => simp [Life.along, Life.excess, Life.worth, h0]
  | succ n ih =>
    have e : G.drop π est p (n + 1) m = G.excess π est (n + 1) (p (n + 1) m) m - G.mean (act π p (n + 1) m) m (fun o => G.excess π est n (p (n + 1) m) (G.nxt m (act π p (n + 1) m) o)) := by
      simp only [Life.drop, Life.excess, Life.worth, mean_sub, mean_add]
      rw [show π (p (n + 1) m) m = act π p (n + 1) m from rfl]; ring
    simp only [Life.along, ih]
    rw [mean_add, mean_sum, e, Life.rise, Finset.sum_sub_distrib, ← Finset.add_sum_erase _ _ (Finset.mem_univ (p (n + 1) m)), ← Finset.add_sum_erase _ (fun j => G.excess π est (n + 1) j m) (Finset.mem_univ (p (n + 1) m))]
    ring

/-- The bound of `stream` in the mean. -/
theorem stream_mean (h0 : ∀ i m, est 0 i m = 0) (hp : ∀ n i m, est n i m ≤ est n (p n m) m) (i : ι) (n : ℕ) (m : M) : est n i m ≤ G.earned π p n m + G.along (act π p) (G.drop π est p) n m := by
  induction n generalizing m i with
  | zero => simp [Life.along, Life.earned, h0]
  | succ n ih =>
    refine (hp _ i m).trans ?_
    have := mean_mono (G := G) (act π p (n + 1) m) m (fun o => ih (p (n + 1) m) (G.nxt m (act π p (n + 1) m) o))
    rw [mean_add] at this
    simp only [Life.along, Life.earned, Life.drop, mean_add] at this ⊢
    linarith

/-- **The price of the other rules.** Against following `i` from the start the learner loses at most what the *other* claims were too high at the start, plus the net change of the excess of claims while they were not followed. The excess of `i` at the start cancels. -/
theorem price_of_others (h0 : ∀ i m, est 0 i m = 0) (hp : ∀ n i m, est n i m ≤ est n (p n m) m) (i : ι) (n : ℕ) (m : M) :
    G.worth (π i) n m - G.earned π p n m ≤ ∑ j ∈ Finset.univ.erase i, G.excess π est n j m + G.along (act π p) (G.rise π est p) n m := by
  have h1 := stream_mean (G := G) (π := π) h0 hp i n m
  rw [ledger h0, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at h1
  have h2 : G.excess π est n i m = est n i m - G.worth (π i) n m := rfl
  linarith

omit [Fintype ι] [DecidableEq ι] in
lemma along_le {s : ℕ → M → A} {x : ℕ → M → ℝ} (hx : ∀ n m, x n m ≤ 0) (n : ℕ) (m : M) : G.along s x n m ≤ 0 := by
  induction n generalizing m with
  | zero => exact le_rfl
  | succ n ih => exact add_nonpos (hx _ _) (Finset.sum_nonpos fun o _ => mul_nonpos_of_nonneg_of_nonpos (G.pos _ _ o) (ih _))

/-- **Free updates.** If no claim gains on the truth in the mean while it is not followed, the loss is at most what the other claims were too high at the start. Since nothing is claimed at the end, `h0`, a claim that is below the truth can come back only by being followed. -/
theorem free_updates (h0 : ∀ i m, est 0 i m = 0) (hp : ∀ n i m, est n i m ≤ est n (p n m) m)
    (free : ∀ n m, ∀ j ≠ p (n + 1) m, G.mean (act π p (n + 1) m) m (fun o => G.excess π est n j (G.nxt m (act π p (n + 1) m) o)) ≤ G.excess π est (n + 1) j m) (i : ι) (n : ℕ) (m : M) :
    G.worth (π i) n m - G.earned π p n m ≤ ∑ j ∈ Finset.univ.erase i, G.excess π est n j m := by
  have h1 : G.along (act π p) (G.rise π est p) n m ≤ 0 := along_le (fun n m => by
    cases n with
    | zero => exact le_rfl
    | succ n => exact Finset.sum_nonpos fun j hj => sub_nonpos.2 (free n m j (Finset.ne_of_mem_erase hj))) n m
  linarith [price_of_others (G := G) (π := π) h0 hp i n m]
end Ledger

/-! ### Saved versions: claims per episode -/

section Saved
variable [Fintype ι] [DecidableEq ι]

/-- How often `j` was followed before `t`. -/
def count (p : ℕ → ι) (j : ι) (t : ℕ) : ℕ := ((Finset.range t).filter fun s => p s = j).card

omit [Fintype ι] in
lemma count_succ (p : ℕ → ι) (j : ι) (t : ℕ) : count p j (t + 1) = count p j t + if p t = j then 1 else 0 := by
  unfold count; rw [Finset.range_add_one, Finset.filter_insert]
  split_ifs with h
  · rw [Finset.card_insert_of_notMem (by simp)]
  · simp

lemma count_sum (p : ℕ → ι) (t : ℕ) : ∑ j, count p j t = t := by
  induction t with
  | zero => simp [count]
  | succ t ih => simp only [count_succ, Finset.sum_add_distrib, ih]; simp

omit [Fintype ι] [DecidableEq ι] in
/-- **Two errors per episode, with their signs.** Rule `j` would earn `μ t j` in episode `t`, and `v t j` is claimed for it at time `t`. The loss against `i` is at most how much `i` is claimed too low plus how much the one followed is claimed too high. What moves all claims alike cancels. -/
theorem signed {v : ℕ → ι → ℝ} {p : ℕ → ι} (hp : ∀ t j, v t j ≤ v t (p t)) (μ : ℕ → ι → ℝ) (i : ι) (N : ℕ) :
    ∑ t ∈ Finset.range N, (μ t i - μ t (p t)) ≤ ∑ t ∈ Finset.range N, ((μ t i - v t i) + (v t (p t) - μ t (p t))) :=
  Finset.sum_le_sum fun t _ => by linarith [hp t i]

/-- A sum over the episodes of what depends on the version followed and how often it was followed before. -/
lemma sum_count (p : ℕ → ι) (f : ι → ℕ → ℝ) (N : ℕ) : ∑ t ∈ Finset.range N, f (p t) (count p (p t) t) = ∑ j, ∑ n ∈ Finset.range (count p j N), f j n := by
  induction N with
  | zero => simp [count]
  | succ N ih =>
    rw [Finset.sum_range_succ, ih]
    have : ∀ j, ∑ n ∈ Finset.range (count p j (N + 1)), f j n = ∑ n ∈ Finset.range (count p j N), f j n + if p N = j then f j (count p j N) else 0 := fun j => by
      rw [count_succ]; split_ifs
      · rw [Finset.sum_range_succ]
      · simp
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true]

/-- **What a high start costs over the life.** Version `j` earns `μ j` in every episode. After `n` episodes of its own the claim for `j` is at most `b j n` above that, but for `z`, what is left of raises made while it was not followed. `y` is by how much the claim followed is below the truth of `i`. Both
count only while `i` is not followed. Then the loss against `i` is at most the sum of `y`, the sum of `z`, and for each *other* version the sum of `b j` over its own episodes. -/
theorem saved (p : ℕ → ι) {v : ℕ → ι → ℝ} (μ : ι → ℝ) (i : ι) {b : ι → ℕ → ℝ} {y z : ℕ → ℝ} (hy : ∀ t, 0 ≤ y t) (hz : ∀ t, 0 ≤ z t) (low : ∀ t, p t ≠ i → μ i ≤ v t (p t) + y t)
    (high : ∀ t, p t ≠ i → v t (p t) ≤ μ (p t) + b (p t) (count p (p t) t) + z t) (N : ℕ) :
    ∑ t ∈ Finset.range N, (μ i - μ (p t)) ≤ ∑ t ∈ Finset.range N, y t + ∑ t ∈ Finset.range N, z t + ∑ j ∈ Finset.univ.erase i, ∑ n ∈ Finset.range (count p j N), b j n := by
  have h1 : ∑ t ∈ Finset.range N, (μ i - μ (p t)) ≤ ∑ t ∈ Finset.range N, (y t + z t + (if p t = i then 0 else b (p t) (count p (p t) t))) := Finset.sum_le_sum fun t _ => by
    split_ifs with h
    · rw [h]; linarith [hy t, hz t]
    · linarith [low t h, high t h]
  refine h1.trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, sum_count p (fun j n => if j = i then 0 else b j n) N]
  refine add_le_add le_rfl (le_of_eq ?_)
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  simp only [if_true, Finset.sum_const_zero, zero_add]
  exact Finset.sum_congr rfl fun j hj => by simp only [if_neg (Finset.ne_of_mem_erase hj)]

/-- If the sums of `b` are at most `B`, that is `B` for each other version, however long the life. -/
theorem saved_const (p : ℕ → ι) {v : ℕ → ι → ℝ} (μ : ι → ℝ) (i : ι) {b : ι → ℕ → ℝ} {y z : ℕ → ℝ} {B : ℝ} (hy : ∀ t, 0 ≤ y t) (hz : ∀ t, 0 ≤ z t) (low : ∀ t, p t ≠ i → μ i ≤ v t (p t) + y t)
    (high : ∀ t, p t ≠ i → v t (p t) ≤ μ (p t) + b (p t) (count p (p t) t) + z t) (hB : ∀ j n, ∑ k ∈ Finset.range n, b j k ≤ B) (N : ℕ) :
    ∑ t ∈ Finset.range N, (μ i - μ (p t)) ≤ ∑ t ∈ Finset.range N, y t + ∑ t ∈ Finset.range N, z t + (Fintype.card ι - 1) * B := by
  refine (saved p μ i hy hz low high N).trans (add_le_add le_rfl ((Finset.sum_le_sum fun j _ => hB j _).trans (le_of_eq ?_)))
  rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i), nsmul_eq_mul, Finset.card_univ, Nat.cast_sub (Fintype.card_pos_iff.2 ⟨i⟩), Nat.cast_one]

/-- With a learning rate `α`, a start too high by `u` costs `u / α` for each version. -/
lemma rate_sum {u α : ℝ} (hu : 0 ≤ u) (h0 : 0 < α) (h1 : α ≤ 1) (n : ℕ) : ∑ k ∈ Finset.range n, u * (1 - α) ^ k ≤ u / α := by
  have key : α * ∑ k ∈ Finset.range n, (1 - α) ^ k = 1 - (1 - α) ^ n := by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, mul_add, ih, pow_succ]; ring
  rw [← Finset.mul_sum, le_div_iff₀ h0]
  have : 0 ≤ (1 - α) ^ n := pow_nonneg (by linarith) n
  nlinarith

/-! ### Rules that go on learning, each from its own episodes, for a life of unknown length -/

/-- What is claimed per episode for `j` after `n` episodes of its own: what it earned plus what it says it is still short of, over `n`. Before its first episode it is `T`. -/
noncomputable def claim (S R : ι → ℕ → ℝ) (T : ℝ) (j : ι) (n : ℕ) : ℝ := if n = 0 then T else (S j n + R j n) / n

/-- **Learning rules, and no length of life.** `S j n` is what `j` earned in its first `n` own episodes, `R j n` how far it says it may be behind `μ` per episode in all. The largest claim is followed. If the claim of *one* rule `i` never falls below `μ`, the learner is behind `μ` by at most
`R j + c` for each rule it followed, `R j` at the count before its last episode, whether or not what `j` says is true. `c` is the most that one episode can fall short. -/
theorem balance {S R : ι → ℕ → ℝ} (hS : ∀ j, S j 0 = 0) {T μ c : ℝ} (p : ℕ → ι) (hp : ∀ t j, claim S R T j (count p j t) ≤ claim S R T (p t) (count p (p t) t)) (i : ι)
    (true_i : ∀ t, μ ≤ claim S R T i (count p i t)) (hc : ∀ j n, μ - (S j (n + 1) - S j n) ≤ c) (N : ℕ) :
    N * μ - ∑ j, S j (count p j N) ≤ ∑ j, if count p j N = 0 then 0 else (if count p j N = 1 then 0 else R j (count p j N - 1)) + c := by
  have key : ∀ t j, count p j t * μ - S j (count p j t) ≤ if count p j t = 0 then 0 else (if count p j t = 1 then 0 else R j (count p j t - 1)) + c := fun t j => by
    induction t with
    | zero => simp [count, hS]
    | succ t ih =>
      by_cases h : p t = j
      · rw [count_succ, if_pos h]
        set n := count p j t with hn
        have h1 := (true_i t).trans (hp t i)
        rw [h, ← hn] at h1
        have h2 := hc j n
        rw [if_neg (Nat.succ_ne_zero n), Nat.add_sub_cancel]
        by_cases h0 : n = 0
        · rw [h0, hS] at h2; simp [h0]; linarith
        · rw [if_neg (by omega)]
          rw [claim, if_neg h0, le_div_iff₀ (by positivity)] at h1
          push_cast; linarith
      · rw [count_succ, if_neg h, add_zero]; exact ih
  calc _ = ∑ j, (count p j N * μ - S j (count p j N)) := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul]; congr 2; exact_mod_cast (count_sum p N).symm
    _ ≤ _ := Finset.sum_le_sum fun j _ => key N j
end Saved

/-! ### A high start, or a trial that no claim asks for -/

section Lower
variable [Fintype ι] [DecidableEq ι]

/-- What was followed and what it paid. -/
def past (pick : List (ι × ℝ) → ι) (x : ℕ → ℝ) : ℕ → List (ι × ℝ)
  | 0 => []
  | t + 1 => past pick x t ++ [(pick (past pick x t), x t)]

omit [Fintype ι] [DecidableEq ι] in
/-- **A low start is never found out.** If the claim for `i` moves only on evidence from `i`, starts below `a`, and at each time some claim is at `a` or above, then `i` is never followed, whatever it would pay. -/
theorem low_start {v : List (ι × ℝ) → ι → ℝ} {pick : List (ι × ℝ) → ι} (hp : ∀ H j, v H j ≤ v H (pick H)) {i : ι} {k : ℕ → ι} (hold : ∀ H j x, j ≠ i → v (H ++ [(j, x)]) i = v H i) {x : ℕ → ℝ} {a : ℝ}
    (keep : ∀ t, a ≤ v (past pick x t) (k t)) (low : v [] i < a) (t : ℕ) : pick (past pick x t) ≠ i := by
  have h : ∀ t, v (past pick x t) i = v [] i ∧ pick (past pick x t) ≠ i := fun t => by
    have ne : ∀ {H k}, v H i = v [] i → a ≤ v H k → pick H ≠ i := fun e ha h => by have := ha.trans (hp _ _); rw [h, e] at this; exact absurd low (not_lt.2 this)
    induction t with
    | zero => exact ⟨rfl, ne rfl (keep 0)⟩
    | succ t ih =>
      have e : v (past pick x (t + 1)) i = v [] i := by rw [past, hold _ _ _ ih.2, ih.1]
      exact ⟨e, ne e (keep (t + 1))⟩
  exact (h t).2

/-- Mean loss over `n` more episodes of a learner that follows `j` with chance `q H j` after the past `H`. Version `j` pays `w j` for sure, the best pays `top`. -/
def lost (q : List (ι × ℝ) → ι → ℝ) (w : ι → ℝ) (top : ℝ) : ℕ → List (ι × ℝ) → ℝ
  | 0, _ => 0
  | n + 1, H => ∑ j, q H j * (top - w j + lost q w top n (H ++ [(j, w j)]))

/-- Chance that `i` is not followed in `n` more episodes, in the world `w`. -/
def spared (q : List (ι × ℝ) → ι → ℝ) (w : ι → ℝ) (i : ι) : ℕ → List (ι × ℝ) → ℝ
  | 0, _ => 1
  | n + 1, H => ∑ j, q H j * if j = i then 0 else spared q w i n (H ++ [(j, w j)])

variable {q : List (ι × ℝ) → ι → ℝ} {w : ι → ℝ} (hq : ∀ H j, 0 ≤ q H j) (h1 : ∀ H, ∑ j, q H j = 1)
include hq h1

lemma spared_mem (i : ι) (n : ℕ) (H : List (ι × ℝ)) : 0 ≤ spared q w i n H ∧ spared q w i n H ≤ 1 := by
  induction n generalizing H with
  | zero => simp [spared]
  | succ n ih =>
    refine ⟨Finset.sum_nonneg fun j _ => mul_nonneg (hq _ _) (by split_ifs; exacts [le_rfl, (ih _).1]), ?_⟩
    rw [← h1 H]; exact Finset.sum_le_sum fun j _ => mul_le_of_le_one_right (hq _ _) (by split_ifs; exacts [zero_le_one, (ih _).2])

/-- In the world where `i` is better than all by `g`, who does not follow it loses `g` each time. Until then the two worlds look alike. -/
lemma lost_there {top g : ℝ} (hg : 0 ≤ g) (hw : ∀ j, w j ≤ top) (i : ι) (n : ℕ) (H : List (ι × ℝ)) : g * n * spared q w i n H ≤ lost q (Function.update w i (top + g)) (top + g) n H := by
  induction n generalizing H with
  | zero => simp [spared, lost]
  | succ n ih =>
    rw [spared, lost, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hm := fun H => spared_mem (w := w) hq h1 i n H
    by_cases h : j = i
    · have := (mul_nonneg (mul_nonneg hg n.cast_nonneg) (hm (H ++ [(j, Function.update w i (top + g) j)])).1).trans (ih _)
      rw [if_pos h, mul_zero, mul_zero]; refine mul_nonneg (hq _ _) ?_
      rw [h, Function.update_self] at this ⊢; linarith
    · rw [if_neg h, Function.update_of_ne h]
      have h2 := ih (H ++ [(j, w j)]); have h3 := hm (H ++ [(j, w j)])
      have h4 : g * (n + 1 : ℕ) * spared q w i n (H ++ [(j, w j)]) ≤ top + g - w j + lost q (Function.update w i (top + g)) (top + g) n (H ++ [(j, w j)]) := by
        push_cast; nlinarith [hw j, mul_le_mul_of_nonneg_left h3.2 hg]
      calc _ = q H j * (g * (n + 1 : ℕ) * spared q w i n (H ++ [(j, w j)])) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left h4 (hq _ _)

/-- In the world where `o` is best and each other version costs `c` an episode, each one that is tried is paid for. -/
lemma lost_here {top c : ℝ} (hc : 0 ≤ c) {o : ι} (ho : w o = top) (hw : ∀ j ≠ o, w j = top - c) (n : ℕ) (H : List (ι × ℝ)) : c * ∑ i ∈ Finset.univ.erase o, (1 - spared q w i n H) ≤ lost q w top n H := by
  induction n generalizing H with
  | zero => simp [spared, lost]
  | succ n ih =>
    have e : c * ∑ i ∈ Finset.univ.erase o, (1 - spared q w i (n + 1) H) = ∑ j, q H j * (c * ∑ i ∈ Finset.univ.erase o, (1 - if j = i then 0 else spared q w i n (H ++ [(j, w j)]))) := by
      have : ∀ i, 1 - spared q w i (n + 1) H = ∑ j, q H j * (1 - if j = i then 0 else spared q w i n (H ++ [(j, w j)])) := fun i => by
        simp only [mul_sub, mul_one, Finset.sum_sub_distrib, h1, spared]
      simp only [this, Finset.mul_sum]; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
    rw [e, lost]
    refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hq _ _)
    refine le_trans ?_ (add_le_add le_rfl (ih _))
    by_cases h : j = o
    · rw [h, ho, sub_self, zero_add]
      exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i hi => by rw [if_neg (Finset.ne_of_mem_erase hi).symm]) hc
    · have hj : j ∈ Finset.univ.erase o := Finset.mem_erase.2 ⟨h, Finset.mem_univ _⟩
      rw [← Finset.add_sum_erase _ _ hj, ← Finset.add_sum_erase _ (fun i => 1 - spared q w i n (H ++ [(j, w j)])) hj, if_pos rfl, hw j h]
      have h2 : ∑ i ∈ (Finset.univ.erase o).erase j, (1 - if j = i then 0 else spared q w i n (H ++ [(j, w j)])) = ∑ i ∈ (Finset.univ.erase o).erase j, (1 - spared q w i n (H ++ [(j, w j)])) :=
        Finset.sum_congr rfl fun i hi => by rw [if_neg (Finset.ne_of_mem_erase hi).symm]
      have h3 := spared_mem (w := w) hq h1 j n (H ++ [(j, top - c)])
      rw [hw j h] at h2; rw [h2]; nlinarith [h3.2]

/-- **The price is forced on every learner**, with claims or without, random or not. One version is known to pay `top`, the others `c` less. If the learner would lose no more than `ε` in each world where one of the others pays `g` more than `top` instead, it loses at least
`c (1 - ε / (g N))` for each of them in the world where none does. -/
theorem price {top c g ε : ℝ} (hc : 0 ≤ c) (hg : 0 < g) {o : ι} (ho : w o = top) (hw : ∀ j ≠ o, w j = top - c) {N : ℕ} (hN : 0 < N) (hε : ∀ i ≠ o, lost q (Function.update w i (top + g)) (top + g) N [] ≤ ε) :
    (Fintype.card ι - 1) * (c * (1 - ε / (g * N))) ≤ lost q w top N [] := by
  have hle : ∀ j, w j ≤ top := fun j => by by_cases h : j = o; exacts [(h ▸ ho).le, by rw [hw j h]; linarith]
  have hgN : 0 < g * N := mul_pos hg (by exact_mod_cast hN)
  refine le_trans ?_ (lost_here hq h1 hc ho hw N [])
  calc _ = c * ∑ i ∈ Finset.univ.erase o, (1 - ε / (g * N)) := by
        rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ o), nsmul_eq_mul, Finset.card_univ, Nat.cast_sub (Fintype.card_pos_iff.2 ⟨o⟩), Nat.cast_one]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i hi => by
        have := (lost_there hq h1 hg.le hle i N []).trans (hε i (Finset.ne_of_mem_erase hi))
        have : spared q w i N [] ≤ ε / (g * N) := (le_div_iff₀ hgN).2 (by linarith)
        linarith) hc
end Lower

end Bamdp.OwnStream
#print axioms Bamdp.OwnStream.identity
#print axioms Bamdp.OwnStream.stream
#print axioms Bamdp.OwnStream.shortfall
#print axioms Bamdp.OwnStream.ledger
#print axioms Bamdp.OwnStream.price_of_others
#print axioms Bamdp.OwnStream.free_updates
#print axioms Bamdp.OwnStream.signed
#print axioms Bamdp.OwnStream.saved
#print axioms Bamdp.OwnStream.saved_const
#print axioms Bamdp.OwnStream.rate_sum
#print axioms Bamdp.OwnStream.balance
#print axioms Bamdp.OwnStream.low_start
#print axioms Bamdp.OwnStream.price
