import BamdpLossyMemory

/-!
# The least memory for a given loss

How many values must a memory have, if its agent is to lose no more than so much? From below and from above. `best` is the value of the best agent that reads the whole record, `earn π` that of `π`, both in the mean over the chances of a `Life`; for `Ladder.bayes` that is the mean over the prior.

**What a value of memory is worth.** By a map of the record, drawn up afresh at each act, a value is an act (`map_holds`): no agent needs more values than there are acts, for the memory may hold the act itself. That is why `memory_enough` was so cheap. By a memory written step by step (`Written`), which can't look back at the record, a value at a cut in the life is a *plan* (`written_plan`): what to do for all that may still be seen. So what is hard is the write.

**1. From below.** `gate`, `gate_lots`, `gate_bayes`. Let `T` be records with `n` acts left, no plan within `ε` of the best at more than `r` of them. An agent on a written memory with `M` values that comes to each of them with a chance of `p` at least loses `p ε (|T| - r M)` at least. Which records are met is the agent's doing, so that is asked of the agent: each has the chance `p` *or* it loses `ℓ` anyhow. At a gate that all must pass the first holds for all. The loss is a mean, over the prior too, and lots for the write and the act don't help. `map_needs` is the same for any map, with acts for plans.

**2. How near the two sides come.** `cut_exact`: at one cut they meet, with no factor of 2, for an agent that reads the record; a written memory that doesn't see all the record holds may do worse at any size (`UntilWrongLeast.Blind.apart`). `M` values there earn no more than who chooses, from the whole record, the best of some `M` plans; and who comes to the cut as the best agent does and then chooses so loses only what the best of the plans loses there. (Coming another way, to where fewer plans do, may be better still; the memory is counted at the cut only.) So the size is a *cover* of records by plans, not a packing. `pairs`: counting records of which no two share a good plan can be off as far as one likes: any two share a perfect one, and still half as many plans as records are needed. `map_enough`: from above for maps, over the whole life, by a cover with acts, up to the part `ε` of the act's price.

**3. Beside the posteriors, and beside what is to be learned.** `quiz`: `K` bits are shown one by one to who moves on, then a question is drawn. `quiz_posteriors`: `2 ^ K` posteriors, `K log 2` nats to learn, whatever is asked.
* `parity_enough`: asked is a parity: two values lose nothing.
* `index_needs`, `index_enough`: asked is any one bit: `2 ^ K` values lose nothing, fewer lose `(r + 1) / K` times what `M` balls of radius `r` leave uncovered, for any `r`.
* `worlds_enough`: without chance one never need remember more than which world it is: a value for each world will do, for any agent. With an even prior the log of that is what there is to learn.
* `more_than_learned`: **with chance one may.** There is one bit to learn. A sign leaves odds, one of `K`, and then a bet on the odds is asked: fewer than `K` values lose. The bit isn't known when the bet is made, and how far it is known must be remembered.

**4. The write.** `index_needs` is this too: a map of the record needs two values there, a written memory `2 ^ K` to lose nothing, and exponentially many to lose no more than a small fixed part (balls of radius a small part of `K` are exponentially few of all strings; known, not proved here). `futures_exact`: the least written memory of a given agent has as many values as the agent has futures.

What it does not say.
* `cut_exact` is for one cut. One write has to serve all cuts at once; the largest of the cuts isn't enough: two values can do at each cut and three be needed for all (`UntilWrongLeast.Join`). How far apart the sizes can be is open. Finite-state machines that are only partly specified have the same trouble: covers must be closed (Paull, Unger 1959).
* `gate` with `r` asks about plans, which are many. It is of use where one can count, as in `quiz`.
* `futures_exact` counts futures after records that can't come as well, and is for one agent. The least memory among all agents that lose little may be smaller.
* In `more_than_learned` the bets grow as `K ^ 2`. With bounded pay close odds are cheap to merge: `M` values lose on the order of `1 / M ^ 2` there (not proved).
* In `worlds_enough` the memory may read how many acts there have been, and must: without, one known world can need `N` values (`UntilWrongLeast.Clock`). Its rules replay the agent's life in the world it names; the work is in the rules, not in the value. With an uneven prior the number of worlds is more than its entropy says.
* Values are counted, not numbers of a state. A state of real numbers has as many values as its noise and rounding let through, and nothing here says how many that is.
* Nothing on how a good memory is found.

Only pigeons: `few`, and `gate`, `map_needs`, `index_needs`, `more_than_learned` by it. Only telescoping: `cut_loss`, `map_enough`. Not new in kind: one-way communication and the index problem, by which streaming needs its space (Kremer, Nisan, Ron 1999), Myhill and Nerode for `futures_exact`, finite-state controllers (Hansen 1998), rate and distortion for a decision (Sims 2003), approximate information states (Subramanian, Sinha, Seraj, Mahajan 2022). Beside the older files: `BamdpLatent.enough_iff` says which maps lose nothing, `BamdpLatent.lossy` and `BamdpCritic.memory_errors` what additive errors cost, `BamdpLossy` what a fading write does. None counts values.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace LeastMemory
open Ladder LossyMemory

variable {H A O M E Ω : Type*} [Fintype O]

/-! ### Pigeons -/

/-- `K` cases, each with weight `p` at least; a value of memory leads to one plan, and a plan is within `ε` at `r` cases at most. -/
lemma few {J S : Type*} [DecidableEq S] [Fintype M] {T : Finset J} {G : J → S → ℝ} {q : J → ℝ} {p ε : ℝ} {r : ℕ} (hp : 0 ≤ p) (hq : ∀ j ∈ T, p ≤ q j) (hG : ∀ j ∈ T, ∀ s, 0 ≤ G j s) (hε : 0 ≤ ε) (g : J → M) (s : M → S)
    (h : ∀ μ, #{j ∈ T | G j (s μ) < ε} ≤ r) : p * ε * (#T - r * Fintype.card M) ≤ ∑ j ∈ T, q j * G j (s (g j)) := by
  classical
  have h1 : #{j ∈ T | G j (s (g j)) < ε} ≤ r * Fintype.card M := by
    have : ({j ∈ T | G j (s (g j)) < ε} : Finset J) ⊆ univ.biUnion fun μ => {j ∈ T | G j (s μ) < ε} := fun j hj => by
      obtain ⟨a, b⟩ := mem_filter.1 hj
      exact mem_biUnion.2 ⟨g j, mem_univ _, mem_filter.2 ⟨a, b⟩⟩
    refine (card_le_card this).trans (card_biUnion_le.trans ((sum_le_sum fun μ _ => h μ).trans ?_))
    simp [mul_comm]
  have h2 : ∀ j ∈ T, p * ε * (1 - if G j (s (g j)) < ε then 1 else 0) ≤ q j * G j (s (g j)) := fun j hj => by
    split_ifs with hc
    · simpa using mul_nonneg (hp.trans (hq j hj)) (hG j hj _)
    · rw [sub_zero, mul_one]; exact mul_le_mul (hq j hj) (not_lt.1 hc) hε (hp.trans (hq j hj))
  have h3 := sum_le_sum h2
  rw [← mul_sum, sum_sub_distrib, sum_boole, sum_const, nsmul_eq_mul, mul_one] at h3
  refine le_trans (mul_le_mul_of_nonneg_left ?_ (mul_nonneg hp hε)) h3
  have : (#{j ∈ T | G j (s (g j)) < ε} : ℝ) ≤ r * Fintype.card M := by exact_mod_cast h1
  linarith

/-- Any two cases may have a perfect plan in common and still half as many plans as cases be needed: plans are pairs of cases. So it isn't enough to look at records two by two. -/
theorem pairs (K : ℕ) : let G : Fin K → Fin K × Fin K → ℝ := fun j a => if j = a.1 ∨ j = a.2 then 0 else 1
    (∀ i j, ∃ a, G i a = 0 ∧ G j a = 0) ∧ ∀ (M : Type) [Fintype M] (g : Fin K → M) (s : M → Fin K × Fin K), (K : ℝ) - 2 * Fintype.card M ≤ ∑ j, G j (s (g j)) := by
  classical
  refine ⟨fun i j => ⟨(i, j), by simp⟩, fun M _ g s => ?_⟩
  have := few (T := univ) (G := fun (j : Fin K) (a : Fin K × Fin K) => if j = a.1 ∨ j = a.2 then (0 : ℝ) else 1) (q := fun _ => 1) (p := 1) (ε := 1) (r := 2) zero_le_one (fun _ _ => le_rfl) (fun j _ a => by split_ifs <;> norm_num) zero_le_one g s fun μ => by
    refine (card_le_card (t := {(s μ).1, (s μ).2}) fun j hj => ?_).trans card_le_two
    have := (mem_filter.1 hj).2
    by_contra hc
    simp only [mem_insert, mem_singleton] at hc
    simp [hc] at this
  simpa using this

/-! ### Coming to a cut -/

section Cut
variable (L : Life H A O)

/-- The mean of `F` over the records with `n` acts left, `k` acts from here. -/
noncomputable def arrive (π : ℕ → H → A) (n : ℕ) (F : H → ℝ) : ℕ → H → ℝ
  | 0, h => F h
  | k + 1, h => ∑ o, L.p h (π (n + k) h) o * arrive π n F k (L.next h (π (n + k) h) o)

open Classical in
/-- The chance to be at `x` with `n` acts left. -/
noncomputable def chance (π : ℕ → H → A) (n : ℕ) (x : H) (k : ℕ) (h : H) : ℝ := arrive L π n (fun y => if y = x then 1 else 0) k h

/-- What is earned up to the cut, and `F` for what comes after it. -/
noncomputable def through (π : ℕ → H → A) (n : ℕ) (F : H → ℝ) : ℕ → H → ℝ
  | 0, h => F h
  | k + 1, h => ∑ o, L.p h (π (n + k) h) o * (L.pay h (π (n + k) h) o + through π n F k (L.next h (π (n + k) h) o))

variable (see : H → E)

/-- What a plan earns from the cut on. It reads the acts left and what was seen since the cut, the newest first, not what lies before. -/
noncomputable def follow (s : ℕ → List E → A) : ℕ → List E → H → ℝ
  | 0, _, _ => 0
  | n + 1, l, h => ∑ o, L.p h (s n (see h :: l)) o * (L.pay h (s n (see h :: l)) o + follow s n (see h :: l) (L.next h (s n (see h :: l)) o))

/-- **A memory written step by step**: from itself, what is seen, the act and what is seen next. The act is by the memory and what is seen. Both may read the acts left. -/
structure Written (write : ℕ → M → E → A → E → M) (act : ℕ → M → E → A) (m : ℕ → H → M) (π : ℕ → H → A) : Prop where
  acts : ∀ n h, π n h = act n (m (n + 1) h) (see h)
  writes : ∀ n h a o, m n (L.next h a o) = write n (m (n + 1) h) (see h) a (see (L.next h a o))
end Cut

variable {L : Life H A O} {see : H → E} {π σ : ℕ → H → A} {F G : H → ℝ} {n : ℕ} {ε p ℓ : ℝ}

lemma arrive_le (h : ∀ x, F x ≤ G x) : ∀ k x, arrive L π n F k x ≤ arrive L π n G k x
  | 0, x => h x
  | k + 1, _ => sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (arrive_le h k _) (L.nn _ _ _)

lemma arrive_sum {J : Type*} (T : Finset J) (F : J → H → ℝ) (c : J → ℝ) : ∀ k x, arrive L π n (fun y => ∑ j ∈ T, F j y * c j) k x = ∑ j ∈ T, arrive L π n (F j) k x * c j
  | 0, _ => rfl
  | k + 1, x => by
    simp only [arrive, arrive_sum T F c k, mul_sum, sum_mul]
    rw [sum_comm]; exact sum_congr rfl fun j _ => sum_congr rfl fun o _ => by ring

lemma through_earn : ∀ k x, through L π n (earn L π n) k x = earn L π (n + k) x
  | 0, _ => rfl
  | k + 1, x => by rw [← add_assoc, earn, through]; exact sum_congr rfl fun o _ => by rw [through_earn k]

lemma through_le (h : ∀ x, F x ≤ G x) : ∀ k x, through L π n F k x ≤ through L π n G k x
  | 0, x => h x
  | k + 1, _ => sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (through_le h k _)) (L.nn _ _ _)

lemma through_sub : ∀ k x, through L π n F k x - through L π n G k x = arrive L π n (fun y => F y - G y) k x
  | 0, _ => rfl
  | k + 1, x => by
    simp only [through, arrive, ← through_sub k, ← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring

/-- A memory with value `μ` at the cut is a plan. -/
lemma written_plan [Nonempty A] {write : ℕ → M → E → A → E → M} {act : ℕ → M → E → A} {m : ℕ → H → M} (h : Written L see write act m π) (n : ℕ) (μ : M) : ∃ s : ℕ → List E → A, ∀ x, m n x = μ → earn L π n x = follow L see s n [] x := by
  let st : List E → ℕ → M := fun l => l.rec (fun _ => μ) fun e l ih => match l with
    | [] => fun _ => μ
    | e' :: _ => fun j => write j (ih (j + 1)) e' (act j (ih (j + 1)) e') e
  let s : ℕ → List E → A := fun j l => match l with
    | [] => Classical.arbitrary A
    | e :: l => act j (st (e :: l) (j + 1)) e
  have key : ∀ n l x, m n x = st (see x :: l) n → earn L π n x = follow L see s n l x := fun n => by
    induction n with
    | zero => exact fun _ _ _ => rfl
    | succ n ih =>
      intro l x hx
      have ha : π n x = s n (see x :: l) := by rw [h.acts, hx]
      rw [earn, follow, ha]
      refine sum_congr rfl fun o _ => ?_
      rw [ih (see x :: l) _ (by rw [h.writes, hx])]
  exact ⟨s, fun x hx => key n [] x hx⟩

section Best
variable [Fintype A] [Nonempty A]

lemma through_best : ∀ k x, through L π n (best L n) k x ≤ best L (n + k) x
  | 0, _ => le_rfl
  | k + 1, x => by
    have h1 := (best_top (L := L)).2 (n + k) x (π (n + k) x)
    unfold price at h1
    refine le_trans (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (through_best k _)) (L.nn _ _ _)) ?_
    rw [← add_assoc]; linarith

/-- What is lost after the cut is lost. -/
lemma cut_loss (k x) : arrive L π n (fun y => best L n y - earn L π n y) k x ≤ best L (n + k) x - earn L π (n + k) x := by
  rw [← through_sub, through_earn]; linarith [through_best (L := L) (π := π) (n := n) k x]

/-- At records of a finite set, each by its chance. -/
lemma cut_loss_at (T : Finset H) (k x) : ∑ y ∈ T, chance L π n y k x * (best L n y - earn L π n y) ≤ best L (n + k) x - earn L π (n + k) x := by
  classical
  refine le_trans ?_ (cut_loss k x)
  have := arrive_sum (L := L) (π := π) (n := n) T (fun j y => if y = j then (1 : ℝ) else 0) (fun y => best L n y - earn L π n y) k x
  refine le_trans (le_of_eq ?_) (arrive_le (F := fun y => ∑ j ∈ T, (if y = j then (1 : ℝ) else 0) * (best L n j - earn L π n j)) (fun y => ?_) k x)
  · rw [this]; rfl
  · simp only [ite_mul, one_mul, zero_mul, sum_ite_eq]
    split_ifs
    · exact le_rfl
    · linarith [earn_best (L := L) (π := π) n y]

/-- **What fewer values must lose.** -/
theorem gate [Fintype M] {write : ℕ → M → E → A → E → M} {act : ℕ → M → E → A} {m : ℕ → H → M} (hw : Written L see write act m π) {T : Finset H} {r k : ℕ} {h₀ : H} (hp : 0 ≤ p) (hε : 0 ≤ ε)
    (plans : ∀ s : ℕ → List E → A, #{y ∈ T | best L n y - follow L see s n [] y < ε} ≤ r) (pass : ℓ ≤ best L (n + k) h₀ - earn L π (n + k) h₀ ∨ ∀ y ∈ T, p ≤ chance L π n y k h₀) :
    min ℓ (p * ε * (#T - r * Fintype.card M)) ≤ best L (n + k) h₀ - earn L π (n + k) h₀ := by
  classical
  rcases pass with h | h
  · exact (min_le_left _ _).trans h
  refine (min_le_right _ _).trans (le_trans ?_ (cut_loss_at T k h₀))
  choose s hs using written_plan hw n
  have h1 : ∀ y ∈ T, ∀ μ : M, m n y = μ → best L n y - earn L π n y = best L n y - follow L see (s μ) n [] y := fun y _ μ hy => by rw [hs μ y hy]
  -- plans that no record comes with are cut off at the best
  have h2 := few (T := T) (G := fun y (s : ℕ → List E → A) => max (best L n y - follow L see s n [] y) 0) (q := fun y => chance L π n y k h₀) (r := r) hp h (fun _ _ _ => le_max_right _ _) hε (m n) s fun μ => (card_le_card fun y hy => by
    obtain ⟨a, b⟩ := mem_filter.1 hy
    exact mem_filter.2 ⟨a, (le_max_left _ _).trans_lt b⟩).trans (plans (s μ))
  refine h2.trans (le_of_eq (sum_congr rfl fun y hy => ?_))
  rw [← h1 y hy _ rfl, max_eq_left (by linarith [earn_best (L := L) (π := π) n y])]

/-- With lots `ω`, drawn for the write, the act or both: a mean of agents without. -/
theorem gate_lots [Fintype Ω] {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (hν1 : ∑ ω, ν ω = 1) [Fintype M] {write : Ω → ℕ → M → E → A → E → M} {act : Ω → ℕ → M → E → A} {m : Ω → ℕ → H → M} {π : Ω → ℕ → H → A} (hw : ∀ ω, Written L see (write ω) (act ω) (m ω) (π ω)) {T : Finset H} {r k : ℕ} {h₀ : H} (hp : 0 ≤ p) (hε : 0 ≤ ε)
    (plans : ∀ s : ℕ → List E → A, #{y ∈ T | best L n y - follow L see s n [] y < ε} ≤ r) (pass : ∀ ω, ℓ ≤ best L (n + k) h₀ - earn L (π ω) (n + k) h₀ ∨ ∀ y ∈ T, p ≤ chance L (π ω) n y k h₀) :
    min ℓ (p * ε * (#T - r * Fintype.card M)) ≤ best L (n + k) h₀ - ∑ ω, ν ω * earn L (π ω) (n + k) h₀ := by
  have h1 := sum_le_sum fun ω (_ : ω ∈ univ) => mul_le_mul_of_nonneg_left (gate (hw ω) hp hε plans (pass ω)) (hν ω)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hν1, one_mul] at h1
  simpa [mul_sub] using h1

/-- **Both sides meet at a cut.** `K` values of a written memory there are `K` plans: no agent with them earns more than if it chose, from the whole record, the best of its plans at the cut. And the best agent up to the cut that then chooses among given plans loses what the best of them loses at the records it comes to, and nothing else. -/
theorem cut_exact [Fintype M] [Nonempty M] {write : ℕ → M → E → A → E → M} {act : ℕ → M → E → A} {m : ℕ → H → M} (hw : Written L see write act m π) (n : ℕ) :
    (∃ s : M → ℕ → List E → A, ∀ k h, earn L π (n + k) h ≤ through L π n (fun y => univ.sup' univ_nonempty fun μ => follow L see (s μ) n [] y) k h) ∧
    ∃ β : ℕ → H → A, ∀ (s : M → ℕ → List E → A) (k : ℕ) (h : H), best L (n + k) h - through L β n (fun y => univ.sup' univ_nonempty fun μ => follow L see (s μ) n [] y) k h = arrive L β n (fun y => best L n y - univ.sup' univ_nonempty fun μ => follow L see (s μ) n [] y) k h := by
  constructor
  · choose s hs using written_plan hw n
    refine ⟨s, fun k h => ?_⟩
    rw [← through_earn]
    exact through_le (fun y => by rw [hs (m n y) y rfl]; exact le_sup' (fun μ => follow L see (s μ) n [] y) (mem_univ (m n y))) k h
  · obtain ⟨β, hβ⟩ := best_met (L := L)
    refine ⟨β, fun s k h => ?_⟩
    rw [← through_sub]; congr 1
    rw [← hβ, ← through_earn]; congr 1; funext y; exact hβ n y

/-! ### Any map of the record: `K` values are `K` acts -/

/-- **With a map of the record nobody needs more values than there are acts**: the memory holds the act. -/
theorem map_holds (π : ℕ → H → A) : ∃ (m : ℕ → H → A) (act : A → A), ∀ n h, π n h = act (m n h) := ⟨π, id, fun _ _ => rfl⟩

/-- From below: `T` records with `n + 1` acts left, no act within `ε` of the best at more than `r` of them. -/
theorem map_needs [Fintype M] {m : H → M} {act : M → A} (hm : ∀ h, π n h = act (m h)) {T : Finset H} {r k : ℕ} {h₀ : H} (hp : 0 ≤ p) (hε : 0 ≤ ε) (acts : ∀ a, #{y ∈ T | price L (best L) n y a < ε} ≤ r)
    (pass : ℓ ≤ best L (n + 1 + k) h₀ - earn L π (n + 1 + k) h₀ ∨ ∀ y ∈ T, p ≤ chance L π (n + 1) y k h₀) : min ℓ (p * ε * (#T - r * Fintype.card M)) ≤ best L (n + 1 + k) h₀ - earn L π (n + 1 + k) h₀ := by
  classical
  rcases pass with h | h
  · exact (min_le_left _ _).trans h
  refine (min_le_right _ _).trans (le_trans ?_ (cut_loss_at T k h₀))
  refine (few (T := T) (G := fun y a => price L (best L) n y a) (q := fun y => chance L π (n + 1) y k h₀) (r := r) hp h (fun y _ a => best_top.2 n y a) hε m act fun μ => acts _).trans (sum_le_sum fun y hy => mul_le_mul_of_nonneg_left ?_ (hp.trans (h y hy)))
  have : earn L π (n + 1) y ≤ ∑ o, L.p y (π n y) o * (L.pay y (π n y) o + best L n (L.next y (π n y) o)) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_best n _)) (L.nn _ _ _)
  rw [price, ← hm]; linarith

/-- From above: acts `B n i`, of which one is within `ε` of its price and `e` of the best at each record that is met. -/
theorem map_enough {I : Type*} (B : ℕ → I → A) {Φ : ℕ → H → ℝ} {e : ℕ → H → ℝ} {N : ℕ} {h₀ : H} (h0 : ∀ h, Φ 0 h = 0) (cover : ∀ n h, ∃ i, price L (best L) n h (B n i) ≤ ε * price L Φ n h (B n i) + e n h) :
    ∃ m : ℕ → H → I, (1 - ε) * (best L N h₀ - earn L (fun n h => B n (m n h)) N h₀) ≤ ε * (Φ N h₀ - best L N h₀) + toll L (fun n h => B n (m n h)) e N h₀ := by
  choose m hm using cover
  refine ⟨m, ?_⟩
  have h1 := toll_le (L := L) (π := fun n h => B n (m n h)) (N := N) (h₀ := h₀) (fun n h _ => hm n h) N h₀ .start
  rw [toll_price (π := fun n h => B n (m n h)) (fun _ => rfl), toll_add, toll_mul ε (e := fun n h => price L Φ n h (B n (m n h))), toll_price (π := fun n h => B n (m n h)) h0] at h1
  linarith
end Best

/-! ### The write -/

section Write
open UntilWrong (Step World tot tot_nil tot_cons)
open PriceOfNats
open NoChance (Body)
variable {X Θ : Type*} [Fintype Θ]

/-- **`gate` for the mean over a prior**, and a memory `keep upd m₀` of the record, with lots `ω`. The last step and the place are seen, all before that is known by the memory only. -/
theorem gate_bayes {O : Type*} [Fintype O] [Fintype A] [Nonempty A] [Fintype M] [Fintype Ω] {w : Θ → World X A O} {ρ : Θ → ℝ} (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (hν1 : ∑ ω, ν ω = 1) {upd : Ω → M → Step X A → M} {m₀ : M} {act : Ω → ℕ → M → X → A} {T : Finset (List (Step X A) × X)} {n k r : ℕ} {p ε ℓ : ℝ} {x₀ : X} (hp : 0 ≤ p) (hε : 0 ≤ ε)
    (plans : ∀ s : ℕ → List (Option (Step X A) × X) → A, #{y ∈ T | best (bayes w ρ hρ hρ1) n y - follow (bayes w ρ hρ hρ1) (fun h => (h.1.head?, h.2)) s n [] y < ε} ≤ r)
    (pass : ∀ ω, ℓ ≤ best (bayes w ρ hρ hρ1) (n + k) ([], x₀) - earn (bayes w ρ hρ hρ1) (fun n h => act ω n (keep (upd ω) m₀ h.1) h.2) (n + k) ([], x₀) ∨ ∀ y ∈ T, p ≤ chance (bayes w ρ hρ hρ1) (fun n h => act ω n (keep (upd ω) m₀ h.1) h.2) n y k ([], x₀)) :
    min ℓ (p * ε * (#T - r * Fintype.card M)) ≤ best (bayes w ρ hρ hρ1) (n + k) ([], x₀) - ∑ ω, ν ω * paid w ρ (fun R x => act ω (n + k - R.length - 1) (keep (upd ω) m₀ R) x) x₀ (n + k) := by
  have h : ∀ ω, paid w ρ (fun R x => act ω (n + k - R.length - 1) (keep (upd ω) m₀ R) x) x₀ (n + k) = earn (bayes w ρ hρ hρ1) (fun n h => act ω n (keep (upd ω) m₀ h.1) h.2) (n + k) ([], x₀) := fun ω =>
    paid_eq hρ hρ1 x₀ fun i R x hi => by rw [show n + k - R.length - 1 = i by omega]
  simp only [h]
  exact gate_lots (see := fun h : List (Step X A) × X => (h.1.head?, h.2)) (write := fun ω _ μ _ _ e => e.1.elim μ (upd ω μ)) (act := fun ω n μ e => act ω n μ e.2) (m := fun ω _ h => keep (upd ω) m₀ h.1) hν hν1 (fun ω => ⟨fun _ _ => rfl, fun _ _ _ _ => rfl⟩) hp hε plans pass

/-- What an agent does from a record on, whatever comes. -/
def futures (π : List (Step X A) → X → A) (R : List (Step X A)) : List (Step X A) → X → A := fun T x => π (T ++ R) x

/-- **The least written memory of a given agent is the number of its futures** (Myhill, Nerode). -/
theorem futures_exact (π : List (Step X A) → X → A) :
    (∀ (upd : M → Step X A → M) (m₀ : M) (act : M → X → A), (∀ R x, π R x = act (keep upd m₀ R) x) → ∃ g : M → (List (Step X A) → X → A), Set.range (futures π) ⊆ Set.range g) ∧
    ∃ (upd : Set.range (futures π) → Step X A → Set.range (futures π)) (m₀ : Set.range (futures π)) (act : Set.range (futures π) → X → A), ∀ R x, π R x = act (keep upd m₀ R) x := by
  constructor
  · intro upd m₀ act h
    refine ⟨fun μ T x => act (T.foldr (fun s μ => upd μ s) μ) x, ?_⟩
    rintro _ ⟨R, rfl⟩
    refine ⟨keep upd m₀ R, ?_⟩
    have : ∀ T, T.foldr (fun s μ => upd μ s) (keep upd m₀ R) = keep upd m₀ (T ++ R) := fun T => by
      induction T with
      | nil => rfl
      | cons s T ih => rw [List.foldr_cons, ih]; rfl
    funext T x
    exact (congrArg (act · x) (this T)).trans (h (T ++ R) x).symm
  · let m₀ : Set.range (futures π) := ⟨futures π [], Set.mem_range_self []⟩
    let upd : Set.range (futures π) → Step X A → Set.range (futures π) := fun F s => ⟨fun T x => F.1 (T ++ [s]) x, by
      obtain ⟨_, R, rfl⟩ := F
      exact ⟨s :: R, by funext T x; simp [futures]⟩⟩
    have h : ∀ R, (keep upd m₀ R).1 = futures π R := fun R => by
      induction R with
      | nil => rfl
      | cons s R ih => funext T x; simp only [keep, upd, ih]; simp [futures]
    exact ⟨upd, m₀, fun F x => F.1 [] x, fun R x => by change _ = (keep upd m₀ R).1 [] x; rw [h]; rfl⟩

/-- **Without chance nothing need be remembered beyond which world it may be**: any agent can be run on a written memory with a value for each world. -/
theorem worlds_enough [Nonempty Θ] (b : Θ → Body X A) (π : List (Step X A) → X → A) (x₀ : X) :
    ∃ (upd : ℕ → Θ → Step X A → Θ) (act : ℕ → Θ → X → A) (m : List (Step X A) → Θ), (∀ s R, m (s :: R) = upd R.length (m R) s) ∧ ∀ θ N, ((b θ).life (fun R => act R.length (m R)) x₀ N) = (b θ).life π x₀ N := by
  classical
  let lab : ℕ → List (Step X A) → Θ := fun t R => if h : ∃ θ, ((b θ).life π x₀ t).1 = R then h.choose else Classical.arbitrary Θ
  have hlab : ∀ θ t, ((b (lab t ((b θ).life π x₀ t).1)).life π x₀ t).1 = ((b θ).life π x₀ t).1 := fun θ t => by
    have h : ∃ θ', ((b θ').life π x₀ t).1 = ((b θ).life π x₀ t).1 := ⟨θ, rfl⟩
    simp only [lab]; rw [dite_eq_left h]; exact h.choose_spec
  let upd : ℕ → Θ → Step X A → Θ := fun t μ s => lab (t + 1) (s :: ((b μ).life π x₀ t).1)
  let m : List (Step X A) → Θ := fun R => R.rec (lab 0 []) fun s R μ => upd R.length μ s
  refine ⟨upd, fun t μ x => π ((b μ).life π x₀ t).1 x, m, fun _ _ => rfl, fun θ N => ?_⟩
  have len : ∀ N, ((b θ).life π x₀ N).1.length = N := fun N => by
    induction N with
    | zero => rfl
    | succ N ih => rw [life_rec, List.length_cons, ih]
  have hm : ∀ N, m ((b θ).life π x₀ N).1 = lab N ((b θ).life π x₀ N).1 := fun N => by
    induction N with
    | zero => rfl
    | succ N ih =>
      rw [life_rec]
      change upd _ (m _) _ = _
      rw [ih, len]; simp only [upd]; rw [hlab]
  induction N with
  | zero => rfl
  | succ N ih =>
    simp only [Body.life, ih]
    rw [hm, len, hlab]

/-! ### Bits shown one by one, and a question -/

section Quiz
variable {Q : Type*} [Fintype Q] [Nonempty Q] {K : ℕ}

/-- The `k`th bit just seen; none left; the question. -/
inductive Stop (Q : Type*) | seen (k : ℕ) (b : Bool) | ready | asked (q : Q)

/-- Bit `k`, counted from one. -/
def bit (z : Fin K → Bool) : ℕ → Bool
  | 0 => false
  | k + 1 => if h : k < K then z ⟨k, h⟩ else false

/-- To move on (`true`) shows the next bit, to stay shows nothing. When the bits are gone a question is drawn, and the right answer `f q z` pays `1`. -/
noncomputable def quiz (f : Q → (Fin K → Bool) → Bool) (z : Fin K → Bool) : World (Stop Q) Bool Q where
  p _ _ _ := (Fintype.card Q : ℝ)⁻¹
  pay x a _ := match x with
    | .asked q => if a = f q z then 1 else 0
    | _ => 0
  next x a q := match x with
    | .seen k b => if a then (if k < K then .seen (k + 1) (bit z (k + 1)) else .ready) else .seen k b
    | .ready => .asked q
    | .asked _ => .ready
  pos _ _ _ := by positivity
  one _ _ := by simp

/-- The record of who moved on `k` times. -/
def shown (z : Fin K → Bool) : ℕ → List (Step (Stop Q) Bool)
  | 0 => []
  | k + 1 => ⟨.seen k (bit z k), true, 0, .seen (k + 1) (bit z (k + 1))⟩ :: shown z k

/-- All bits shown, the question still to come. -/
def passed (z : Fin K → Bool) : List (Step (Stop Q) Bool) := ⟨.seen K (bit z K), true, 0, .ready⟩ :: shown z K

/-- The chance of a right answer after that. -/
noncomputable def right (f : Q → (Fin K → Bool) → Bool) (π : List (Step (Stop Q) Bool) → Stop Q → Bool) (z : Fin K → Bool) : ℝ :=
  ∑ q, (Fintype.card Q : ℝ)⁻¹ * if π (⟨.ready, π (passed z) .ready, 0, .asked q⟩ :: passed z) (.asked q) = f q z then 1 else 0

variable {f : Q → (Fin K → Bool) → Bool} {π : List (Step (Stop Q) Bool) → Stop Q → Bool}

lemma avg (c : ℝ) : ∑ _q : Q, (Fintype.card Q : ℝ)⁻¹ * c = c := by simp

lemma ready_low (z) : ∀ n R, n ≤ 1 → (quiz f z).mean π (tot Step.r) n R .ready = tot Step.r R
  | 0, _, _ => rfl
  | 1, R, _ => by simp only [World.mean, tot_cons, World.step]; simp only [quiz, zero_add]; exact avg _
  | n + 2, _, h => by omega

/-- Too late to be asked. -/
lemma late (z) : ∀ n R k b, n + k ≤ K + 2 → (quiz f z).mean π (tot Step.r) n R (.seen k b) = tot Step.r R
  | 0, _, _, _, _ => rfl
  | n + 1, R, k, b, h => by
    have e : ∀ q, (quiz f z).mean π (tot Step.r) n ((quiz f z).step (.seen k b) (π R (.seen k b)) q :: R) ((quiz f z).next (.seen k b) (π R (.seen k b)) q) = tot Step.r R := fun q => by
      have t : tot Step.r ((quiz f z).step (.seen k b) (π R (.seen k b)) q :: R) = tot Step.r R := by rw [tot_cons]; exact zero_add _
      cases ha : π R (.seen k b)
      · exact (late z n _ k b (by omega)).trans (ha ▸ t)
      · by_cases hk : k < K
        · have : (quiz f z).next (.seen k b) true q = .seen (k + 1) (bit z (k + 1)) := by simp [quiz, hk]
          rw [this]; exact (late z n _ (k + 1) _ (by omega)).trans (ha ▸ t)
        · have : (quiz f z).next (.seen k b) true q = .ready := by simp [quiz, hk]
          rw [this]; exact (ready_low z n _ (by omega)).trans (ha ▸ t)
    simp only [World.mean, e]; exact avg _

lemma shown_tot (z : Fin K → Bool) : ∀ k, tot Step.r (shown (Q := Q) z k) = 0
  | 0 => rfl
  | k + 1 => by rw [shown, tot_cons, shown_tot z k]; simp

lemma right_nonneg (z) : 0 ≤ right f π z := sum_nonneg fun q _ => mul_nonneg (by positivity) (by split_ifs <;> norm_num)

/-- Who doesn't move on earns nothing, who does is asked. -/
lemma quiz_way (z) : ∀ i j, i + j = K → (quiz f z).mean π (tot Step.r) (i + 3) (shown z j) (.seen j (bit z j)) ≤ right f π z ∧
    ((∀ k ≤ K, π (shown z k) (.seen k (bit z k)) = true) → (quiz f z).mean π (tot Step.r) (i + 3) (shown z j) (.seen j (bit z j)) = right f π z)
  | i, j, h => by
    cases ha : π (shown z j) (.seen j (bit z j))
    · refine ⟨?_, fun h' => by rw [h' j (by omega)] at ha; cases ha⟩
      have e : (quiz f z).mean π (tot Step.r) (i + 3) (shown z j) (.seen j (bit z j)) = 0 := by
        rw [World.mean, ha]
        have : ∀ q, (quiz f z).mean π (tot Step.r) (i + 2) ((quiz f z).step (.seen j (bit z j)) false q :: shown z j) ((quiz f z).next (.seen j (bit z j)) false q) = 0 := fun q => by
          refine (late z (i + 2) _ j (bit z j) (by omega)).trans ?_
          rw [tot_cons, shown_tot]; exact zero_add _
        simp only [this, mul_zero, sum_const_zero]
      rw [e]; exact right_nonneg z
    · match i, h with
      | i + 1, h =>
        have hj : j < K := by omega
        have e : (quiz f z).mean π (tot Step.r) (i + 1 + 3) (shown z j) (.seen j (bit z j)) = (quiz f z).mean π (tot Step.r) (i + 3) (shown z (j + 1)) (.seen (j + 1) (bit z (j + 1))) := by
          rw [show i + 1 + 3 = i + 3 + 1 by omega, World.mean, ha]
          have : ∀ q, (quiz f z).step (.seen j (bit z j)) true q = ⟨.seen j (bit z j), true, 0, .seen (j + 1) (bit z (j + 1))⟩ := fun q => by simp [quiz, World.step, hj]
          have h2 : ∀ q, (quiz f z).next (.seen j (bit z j)) true q = .seen (j + 1) (bit z (j + 1)) := fun q => by simp [quiz, hj]
          simp only [this, h2]; exact avg _
        rw [e]; exact quiz_way z i (j + 1) (by omega)
      | 0, h =>
        obtain rfl : j = K := by omega
        have e : (quiz f z).mean π (tot Step.r) (0 + 3) (shown z j) (.seen j (bit z j)) = right f π z := by
          rw [show 0 + 3 = 2 + 1 by rfl, World.mean, ha]
          have h1 : ∀ q, (quiz f z).step (.seen j (bit z j)) true q = ⟨.seen j (bit z j), true, 0, .ready⟩ := fun q => by simp [quiz, World.step]
          have h2 : ∀ q, (quiz f z).next (.seen j (bit z j)) true q = .ready := fun q => by simp [quiz]
          simp only [h1, h2]
          refine (avg _).trans ?_
          change (quiz f z).mean π (tot Step.r) 2 (passed z) .ready = _
          rw [World.mean]
          refine sum_congr rfl fun q _ => ?_
          congr 1
          rw [World.mean]
          simp only [World.mean, World.step, tot_cons, quiz]
          rw [show tot Step.r (passed (Q := Q) z) = 0 by rw [passed, tot_cons, shown_tot]; simp]
          simp only [add_zero]
          exact avg _
        exact ⟨e.le, fun _ => e⟩

lemma quiz_paid : paid (quiz f) (even _) π (.seen 0 false) (K + 3) ≤ ∑ z, even (Fin K → Bool) z * right f π z ∧
    ((∀ z : Fin K → Bool, ∀ k ≤ K, π (shown z k) (.seen k (bit z k)) = true) → paid (quiz f) (even _) π (.seen 0 false) (K + 3) = ∑ z, even (Fin K → Bool) z * right f π z) :=
  ⟨sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (quiz_way z K 0 rfl).1 (even_nonneg z), fun h => sum_congr rfl fun z _ => congrArg (even _ z * ·) ((quiz_way z K 0 rfl).2 (h z))⟩

lemma right_le (z) : right f π z ≤ 1 := (sum_le_sum fun q _ => mul_le_mul_of_nonneg_left (by split_ifs <;> norm_num) (by positivity)).trans (avg (Q := Q) 1).le

/-- Nobody earns more than `1`. -/
lemma quiz_most : paid (quiz f) (even _) π (.seen 0 false) (K + 3) ≤ 1 :=
  quiz_paid.1.trans ((sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (right_le z) (even_nonneg z)).trans (by rw [← sum_mul, PriceOfNats.even_sum, one_mul]))

/-- Moves on until asked. -/
def reply (ans : M → Q → Bool) (μ : M) : Stop Q → Bool
  | .asked q => ans μ q
  | _ => true

/-- A written memory that is in state `c k z` after `k` bits and answers right from `c K z` earns `1`. -/
lemma quiz_kept {upd : M → Step (Stop Q) Bool → M} (c : ℕ → (Fin K → Bool) → M) {m₀ : M} (ans : M → Q → Bool) (h0 : ∀ z, c 0 z = m₀) (h1 : ∀ k < K, ∀ z, upd (c k z) ⟨.seen k (bit z k), true, 0, .seen (k + 1) (bit z (k + 1))⟩ = c (k + 1) z)
    (h2 : ∀ μ k b, upd μ ⟨.seen k b, true, 0, .ready⟩ = μ) (h3 : ∀ μ a q, upd μ ⟨.ready, a, 0, .asked q⟩ = μ) (h4 : ∀ z q, ans (c K z) q = f q z) :
    paid (quiz f) (even _) (fun R => reply ans (keep upd m₀ R)) (.seen 0 false) (K + 3) = 1 := by
  have hk : ∀ z, ∀ k ≤ K, keep upd m₀ (shown z k) = c k z := fun z k hk => by
    induction k with
    | zero => exact (h0 z).symm
    | succ k ih => rw [shown, keep, ih (by omega), h1 k (by omega)]
  rw [quiz_paid.2 fun z k _ => rfl]
  have : ∀ z, right f (fun R => reply ans (keep upd m₀ R)) z = 1 := fun z => by
    refine Eq.trans (sum_congr rfl fun q _ => ?_) (avg (Q := Q) 1)
    simp only [keep, h3, reply]
    rw [passed, keep, h2, hk z K le_rfl, h4, ite_eq_left rfl]
  simp only [this, ← sum_mul, PriceOfNats.even_sum, one_mul]

/-- How many strings differ from a given one in `r` places at most. -/
lemma ball (c : Fin K → Bool) (r : ℕ) : #{z : Fin K → Bool | #{q | c q ≠ z q} ≤ r} ≤ ∑ i ∈ range (r + 1), K.choose i := by
  classical
  have h1 : #{z : Fin K → Bool | #{q | c q ≠ z q} ≤ r} ≤ #((range (r + 1)).biUnion fun i => powersetCard i (univ : Finset (Fin K))) := by
    refine card_le_card_of_injOn (fun z => univ.filter fun q => c q ≠ z q) (fun z hz => ?_) fun z _ z' _ h => funext fun q => ?_
    · have := (mem_filter.1 (mem_coe.1 hz)).2
      exact mem_coe.2 (mem_biUnion.2 ⟨_, mem_range.2 (Nat.lt_succ_of_le this), mem_powersetCard.2 ⟨subset_univ _, rfl⟩⟩)
    · have := Finset.ext_iff.1 h q
      simp only [mem_filter, mem_univ, true_and] at this
      revert this; cases c q <;> cases z q <;> cases z' q <;> simp
  refine h1.trans (card_biUnion_le.trans (le_of_eq (sum_congr rfl fun i _ => by simp)))

/-- **Any one bit may be asked: all must be kept.** Lots `ω` for the write and the act. With `M` values, the chance of a wrong answer is at least `(r + 1) / K` times the part of all strings that `M` balls of radius `r` leave uncovered. -/
theorem index_needs [NeZero K] [Fintype Ω] {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (hν1 : ∑ ω, ν ω = 1) [Fintype M] (upd : Ω → M → Step (Stop (Fin K)) Bool → M) (m₀ : M) (act : Ω → M → Stop (Fin K) → Bool) (r : ℕ) :
    ((r : ℝ) + 1) / K * (1 - Fintype.card M * (∑ i ∈ range (r + 1), K.choose i : ℕ) / 2 ^ K) ≤
      1 - ∑ ω, ν ω * paid (quiz fun q z => z q) (even _) (fun R => act ω (keep (upd ω) m₀ R)) (.seen 0 false) (K + 3) := by
  classical
  have K0 : (0 : ℝ) < K := Nat.cast_pos.2 (Nat.pos_of_ne_zero (NeZero.ne K))
  have one : ∀ ω, paid (quiz fun q z => z q) (even _) (fun R => act ω (keep (upd ω) m₀ R)) (.seen 0 false) (K + 3) ≤ 1 - ((r : ℝ) + 1) / K * (1 - Fintype.card M * (∑ i ∈ range (r + 1), K.choose i : ℕ) / 2 ^ K) := fun ω => by
    refine quiz_paid.1.trans ?_
    let g : (Fin K → Bool) → M := fun z => keep (upd ω) m₀ (passed z)
    let ans : M → Fin K → Bool := fun μ q => act ω (upd ω μ ⟨.ready, act ω μ .ready, 0, .asked q⟩) (.asked q)
    have h1 : ∀ z, right (fun q z => z q) (fun R => act ω (keep (upd ω) m₀ R)) z = 1 - (#{q | ans (g z) q ≠ z q} : ℝ) / K := fun z => by
      have : ∀ q, ((Fintype.card (Fin K) : ℝ)⁻¹ * if ans (g z) q = z q then 1 else 0) = (Fintype.card (Fin K) : ℝ)⁻¹ * 1 - (if ans (g z) q ≠ z q then 1 else 0) / K := fun q => by
        by_cases h : ans (g z) q = z q <;> simp [h, div_eq_inv_mul]
      refine (sum_congr rfl fun q _ => this q).trans ?_
      rw [sum_sub_distrib, avg, ← sum_div, sum_boole]
    set S : Finset (Fin K → Bool) := {z | #{q | ans (g z) q ≠ z q} ≤ r} with hS
    have h2 : #S ≤ Fintype.card M * ∑ i ∈ range (r + 1), K.choose i := by
      have : S ⊆ univ.biUnion fun μ => {z | #{q | ans μ q ≠ z q} ≤ r} := fun z hz => mem_biUnion.2 ⟨g z, mem_univ _, by simpa [hS] using hz⟩
      refine (card_le_card this).trans (card_biUnion_le.trans ((sum_le_sum fun μ _ => ball (ans μ) r).trans ?_))
      simp
    have h3 : ∀ z, right (fun q z => z q) (fun R => act ω (keep (upd ω) m₀ R)) z ≤ 1 - ((r : ℝ) + 1) / K * (1 - if z ∈ S then 1 else 0) := fun z => by
      rw [h1]
      split_ifs with hz
      · have : (0 : ℝ) ≤ (#{q | ans (g z) q ≠ z q} : ℝ) / K := by positivity
        linarith
      · have : r + 1 ≤ #{q | ans (g z) q ≠ z q} := by simp only [hS, mem_filter, mem_univ, true_and, not_le] at hz; exact hz
        have h4 : ((r : ℝ) + 1) / K ≤ (#{q | ans (g z) q ≠ z q} : ℝ) / K := div_le_div_of_nonneg_right (by exact_mod_cast this) K0.le
        linarith
    refine (sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (h3 z) (even_nonneg z)).trans ?_
    have ev : ∀ z, even (Fin K → Bool) z = (2 ^ K : ℝ)⁻¹ := fun z => by simp [even]
    have h5 : ∑ z, even (Fin K → Bool) z * (1 - ((r : ℝ) + 1) / K * (1 - if z ∈ S then 1 else 0)) = 1 - ((r : ℝ) + 1) / K * (1 - #S / 2 ^ K) := by
      have : ∀ z, even (Fin K → Bool) z * (1 - ((r : ℝ) + 1) / K * (1 - if z ∈ S then 1 else 0)) = even (Fin K → Bool) z * (1 - ((r : ℝ) + 1) / K) + ((r : ℝ) + 1) / K * (2 ^ K : ℝ)⁻¹ * if z ∈ S then 1 else 0 := fun z => by rw [ev]; ring
      rw [sum_congr rfl fun z _ => this z, sum_add_distrib, ← sum_mul, PriceOfNats.even_sum, ← mul_sum, sum_boole, show (univ.filter fun z => z ∈ S) = S by ext; simp]; ring
    rw [h5]
    have h6 : (#S : ℝ) / 2 ^ K ≤ Fintype.card M * (∑ i ∈ range (r + 1), K.choose i : ℕ) / 2 ^ K := div_le_div_of_nonneg_right (by exact_mod_cast h2) (by positivity)
    have := mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ ((r : ℝ) + 1) / K)
    linarith
  have := sum_le_sum fun ω (_ : ω ∈ univ) => mul_le_mul_of_nonneg_left (one ω) (hν ω)
  rw [← sum_mul, hν1, one_mul] at this; linarith

/-- With all of them kept nothing is lost: `2 ^ K` values, written step by step. -/
theorem index_enough [NeZero K] : ∃ (upd : (Fin K → Bool) → Step (Stop (Fin K)) Bool → (Fin K → Bool)) (m₀ : Fin K → Bool) (act : (Fin K → Bool) → Stop (Fin K) → Bool), paid (quiz fun q z => z q) (even _) (fun R => act (keep upd m₀ R)) (.seen 0 false) (K + 3) = 1 := by
  classical
  let upd : (Fin K → Bool) → Step (Stop (Fin K)) Bool → (Fin K → Bool) := fun μ s => match s.y with
    | .seen (k + 1) b => fun i => if (i : ℕ) = k then b else μ i
    | _ => μ
  refine ⟨upd, fun _ => false, reply fun μ q => μ q, ?_⟩
  have h0 : ∀ z : Fin K → Bool, (fun i : Fin K => if (i : ℕ) < 0 then z i else false) = fun _ => false := fun z => by simp
  refine quiz_kept (f := fun q z => z q) (upd := upd) (m₀ := fun _ => false) (fun k z i => if (i : ℕ) < k then z i else false) (fun μ q => μ q) h0 (fun k hk z => funext fun i => ?_) (fun _ _ _ => rfl) (fun _ _ _ => rfl) fun z q => ite_eq_left q.2
  simp only [upd, bit, hk, dite_true]
  by_cases h : (i : ℕ) = k
  · simp only [h, ite_true, lt_add_iff_pos_right, Nat.lt_add_one]; congr 1; exact Fin.ext h.symm
  · simp only [h, ite_false]
    by_cases h' : (i : ℕ) < k
    · simp [h', Nat.lt_succ_of_lt h']
    · rw [ite_eq_right h', ite_eq_right (by omega)]

/-- The parity of the first `k` bits. -/
def parity (z : Fin K → Bool) : ℕ → Bool
  | 0 => false
  | k + 1 => xor (parity z k) (bit z (k + 1))

/-- **The same bits, the same posteriors, another question: two values do.** Asked is the parity of all, turned or not by the question. -/
theorem parity_enough (t : Q → Bool) : ∃ (upd : Bool → Step (Stop Q) Bool → Bool) (act : Bool → Stop Q → Bool), paid (quiz fun q (z : Fin K → Bool) => xor (parity z K) (t q)) (even _) (fun R => act (keep upd false R)) (.seen 0 false) (K + 3) = 1 := by
  let upd : Bool → Step (Stop Q) Bool → Bool := fun μ s => match s.y with
    | .seen _ b => xor μ b
    | _ => μ
  refine ⟨upd, reply fun μ q => xor μ (t q), ?_⟩
  exact quiz_kept (upd := upd) (fun k z => parity z k) (fun μ q => xor μ (t q)) (fun _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl) fun _ _ => rfl

lemma shown_mass (z z' : Fin K → Bool) : ∀ k ≤ K, (0 < mass (quiz f) (even _) (shown z k) z' ↔ ∀ i : Fin K, (i : ℕ) < k → z' i = z i) ∧ 0 ≤ mass (quiz f) (even _) (shown z k) z'
  | 0, _ => ⟨by simp [shown, mass, even], even_nonneg _⟩
  | k + 1, hk => by
    classical
    obtain ⟨h1, h2⟩ := shown_mass z z' k (by omega)
    have hk' : k < K := by omega
    have e : mass (quiz f) (even _) (shown z (k + 1)) z' = mass (quiz f) (even _) (shown z k) z' * if z' ⟨k, hk'⟩ = z ⟨k, hk'⟩ then 1 else 0 := by
      rw [shown, mass]; congr 1
      simp only [quiz, World.step, bit, hk', dite_true, ite_true, Step.mk.injEq, true_and, Stop.seen.injEq]
      split_ifs <;> simp
    rw [e]
    split_ifs with h
    · rw [mul_one]
      refine ⟨h1.trans ⟨fun h3 i hi => ?_, fun h3 i hi => h3 i (by omega)⟩, h2⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hc | hc
      · exact h3 i hc
      · rw [show i = ⟨k, hk'⟩ from Fin.ext hc]; exact h
    · rw [mul_zero]
      exact ⟨⟨fun h3 => absurd h3 (lt_irrefl _), fun h3 => absurd (h3 ⟨k, hk'⟩ (Nat.lt_succ_self k)) h⟩, le_rfl⟩

/-- Whatever will be asked, there are `2 ^ K` posteriors when the bits have been shown, and `K log 2` nats to learn. -/
theorem quiz_posteriors : (Function.Injective fun z : Fin K → Bool => post (quiz f) (even _) (passed (Q := Q) z)) ∧ unknown (quiz f) (even (Fin K → Bool)) [] = K * Real.log 2 := by
  classical
  have e : ∀ z z' : Fin K → Bool, mass (quiz f) (even _) (passed z) z' = mass (quiz f) (even _) (shown z K) z' := fun z z' => by
    rw [passed, mass]
    simp [quiz, World.step]
  refine ⟨fun z z' h => ?_, ?_⟩
  · have h1 : 0 < mass (quiz f) (even _) (passed z) z := by rw [e]; exact (shown_mass z z K le_rfl).1.2 fun _ _ => rfl
    have h2 : 0 < whole (quiz f) (even _) (passed z) := h1.trans_le (single_le_sum (fun i _ => mass_nonneg even_nonneg i _) (mem_univ z))
    have h3 : post (quiz f) (even _) (passed z') z ≠ 0 := fun h5 => (div_pos h1 h2).ne' ((congrFun h z).trans h5)
    have h4 : 0 < mass (quiz f) (even _) (passed z') z := (mass_nonneg even_nonneg _ _).lt_of_ne fun h5 => h3 (by rw [post, ← h5, zero_div])
    rw [e] at h4
    exact funext fun i => (shown_mass z' z K le_rfl).1.1 h4 i i.2
  · rw [unknown_nil PriceOfNats.even_sum]
    simp only [even, Real.negMulLog, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, sum_const, card_univ, nsmul_eq_mul, Real.log_inv]
    push_cast; rw [Real.log_pow]; field_simp
end Quiz

/-! ### One bit to learn, much to remember -/

section Wager
variable {K : ℕ} [NeZero K]

/-- Before the sign, at the sign, and at the gate, where the sign is gone. -/
inductive Desk (K : ℕ) | start | saw (o : Fin K) | gate

/-- The odds that a sign `o` leaves. -/
noncomputable def odds (o : Fin K) : ℝ := (2 * (o : ℕ) + 1) / (2 * K)

lemma K_pos : (0 : ℝ) < K := Nat.cast_pos.2 (Nat.pos_of_ne_zero (NeZero.ne K))

lemma odds_sum : ∑ o : Fin K, odds o = K / 2 := by
  have K0 := K_pos (K := K)
  have g : ∀ n : ℕ, ∑ i ∈ range n, (2 * (i : ℝ) + 1) = n ^ 2 := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
  simp only [odds, ← sum_div]
  rw [Fin.sum_univ_eq_sum_range fun i => 2 * (i : ℝ) + 1, g]; field_simp

lemma odds_mem (o : Fin K) : 0 ≤ odds o ∧ odds o ≤ 1 := by
  have K0 := K_pos (K := K)
  refine ⟨by unfold odds; positivity, (div_le_one (by positivity)).2 ?_⟩
  have : (o : ℝ) + 1 ≤ K := by exact_mod_cast o.2
  linarith

lemma odds_far {o a : Fin K} (h : a ≠ o) : 1 / (K : ℝ) ^ 2 ≤ (odds o - odds a) ^ 2 := by
  have K0 := K_pos (K := K)
  have : odds o - odds a = (((o : ℕ) : ℤ) - ((a : ℕ) : ℤ) : ℤ) / (K : ℝ) := by unfold odds; push_cast; field_simp; ring
  rw [this, div_pow]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have h1 : ((o : ℕ) : ℤ) - ((a : ℕ) : ℤ) ≠ 0 := fun hc => h (Fin.ext (by omega))
  have h2 : (1 : ℤ) ≤ (((o : ℕ) : ℤ) - ((a : ℕ) : ℤ)) ^ 2 := Int.add_one_le_iff.2 ((sq_nonneg _).lt_of_ne (pow_ne_zero 2 h1).symm)
  exact_mod_cast h2

/-- Two worlds, alike likely. A sign, one of `K`, leaves the odds `odds o`; it is gone when one comes to the gate, where one bets on the odds. -/
noncomputable def wager (C : ℝ) (θ : Bool) : World (Desk K) (Fin K) (Fin K) where
  p x _ o := match x with
    | .start => if θ then 2 * odds o / K else 2 * (1 - odds o) / K
    | _ => (K : ℝ)⁻¹
  pay x a _ := match x with
    | .gate => -(C * K ^ 2 * ((if θ then 1 else 0) - odds a) ^ 2)
    | _ => 0
  next x _ o := match x with
    | .start => .saw o
    | _ => .gate
  pos x _ o := by
    have := odds_mem o
    have K0 := K_pos (K := K)
    cases x <;> cases θ <;> simp <;> exact div_nonneg (by linarith) K0.le
  one x _ := by
    have K0 := K_pos (K := K)
    have h := odds_sum (K := K)
    cases x <;> cases θ <;> simp [← sum_div, ← mul_sum, sum_sub_distrib, h] <;> field_simp
    ring

/-- What has been lived when the gate is reached. -/
def met (π : List (Step (Desk K) (Fin K)) → Desk K → Fin K) (o : Fin K) : List (Step (Desk K) (Fin K)) :=
  let s : Step (Desk K) (Fin K) := ⟨.start, π [] .start, 0, .saw o⟩
  [⟨.saw o, π [s] (.saw o), 0, .gate⟩, s]

lemma wager_paid (C : ℝ) (π : List (Step (Desk K) (Fin K)) → Desk K → Fin K) : paid (wager C) (even Bool) π .start 3 = -(C * K) * ∑ o : Fin K, ((odds o - odds (π (met π o) .gate)) ^ 2 + odds o * (1 - odds o)) := by
  have K0 := K_pos (K := K)
  have c : ∀ x : ℝ, ∑ _o : Fin K, (K : ℝ)⁻¹ * x = x := fun x => by simp; field_simp
  have h : ∀ θ, (wager C θ).mean π (fun R => tot (fun s => s.r) R) 3 [] .start = ∑ o : Fin K, (if θ then 2 * odds o / K else 2 * (1 - odds o) / K) * -(C * K ^ 2 * ((if θ then 1 else 0) - odds (π (met π o) .gate)) ^ 2) := fun θ => by
    simp only [World.mean]
    refine sum_congr rfl fun o _ => ?_
    refine congrArg _ ?_
    refine Eq.trans (sum_congr rfl fun o' _ => congrArg _ ?_) (c _)
    refine Eq.trans (sum_congr rfl fun o'' _ => congrArg _ ?_) (c _)
    simp only [World.step, wager, tot_cons, tot_nil, add_zero]; rfl
  simp only [paid, bar, Fintype.sum_bool]
  have h1 := h true
  have h2 := h false
  rw [h1, h2, mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun o _ => ?_
  simp only [even, Fintype.card_bool, ite_true, Bool.false_eq_true, ite_false]
  field_simp; push_cast; ring

/-- **What must be remembered can be more than what must be learned**, by as much as one likes. All there is to learn is one bit. Who comes to the gate with fewer than `K` values of memory, by any map of the record, loses `C` times the part that is missing. -/
theorem more_than_learned {C : ℝ} (hC : 0 ≤ C) : unknown (wager (K := K) C) (even Bool) [] = Real.log 2 ∧
    ∃ β : List (Step (Desk K) (Fin K)) → Desk K → Fin K, ∀ (π : List (Step (Desk K) (Fin K)) → Desk K → Fin K) (M : Type) [Fintype M] (g : Fin K → M) (act : M → Fin K), (∀ o, π (met π o) .gate = act (g o)) → C * (1 - Fintype.card M / K) ≤ paid (wager C) (even Bool) β .start 3 - paid (wager C) (even Bool) π .start 3 := by
  classical
  have K0 := K_pos (K := K)
  refine ⟨?_, fun R _ => match R with | [_, ⟨_, _, _, .saw o⟩] => o | _ => ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩, fun π M _ g act h => ?_⟩
  · rw [unknown_nil PriceOfNats.even_sum]; simp [even, Real.negMulLog]
  rw [wager_paid, wager_paid]
  have h1 := few (T := univ) (G := fun (o a : Fin K) => (odds o - odds a) ^ 2) (q := fun _ => 1) (p := 1) (ε := 1 / (K : ℝ) ^ 2) (r := 1) zero_le_one (fun _ _ => le_rfl) (fun _ _ _ => sq_nonneg _) (by positivity) g act fun μ => by
    refine (card_le_card (t := {act μ}) fun o ho => ?_).trans (card_singleton _).le
    have := (mem_filter.1 ho).2
    rw [mem_singleton]; by_contra hc
    exact absurd (odds_far (Ne.symm hc)) (not_le.2 this)
  simp only [one_mul, Nat.cast_one, card_univ, Fintype.card_fin] at h1
  simp only [sum_add_distrib, h]
  have h2 : ∀ o : Fin K, (odds o - odds o) ^ 2 = 0 := fun o => by ring
  simp only [met, h2, sum_const_zero]
  have h3 := mul_le_mul_of_nonneg_left h1 (mul_nonneg hC K0.le)
  have h4 : C * K * (1 / (K : ℝ) ^ 2 * (K - Fintype.card M)) = C * (1 - Fintype.card M / K) := by field_simp
  rw [h4] at h3; linarith
end Wager
end Write

end LeastMemory
end Bamdp

#print axioms Bamdp.LeastMemory.pairs
#print axioms Bamdp.LeastMemory.gate
#print axioms Bamdp.LeastMemory.gate_lots
#print axioms Bamdp.LeastMemory.gate_bayes
#print axioms Bamdp.LeastMemory.cut_exact
#print axioms Bamdp.LeastMemory.map_needs
#print axioms Bamdp.LeastMemory.map_enough
#print axioms Bamdp.LeastMemory.futures_exact
#print axioms Bamdp.LeastMemory.worlds_enough
#print axioms Bamdp.LeastMemory.index_needs
#print axioms Bamdp.LeastMemory.index_enough
#print axioms Bamdp.LeastMemory.parity_enough
#print axioms Bamdp.LeastMemory.quiz_posteriors
#print axioms Bamdp.LeastMemory.more_than_learned
