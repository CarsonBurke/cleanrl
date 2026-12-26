import BamdpReading

/-!
# One latent, one objective: what is lost, and which latents are enough

A life is one run of acts and outcomes. `q` says how likely an outcome is given all that was lived, the unknown world averaged in (`prior_pay`: nothing is lost by that, so `best` is the Bayes optimum over whole lives). A policy may use the whole history: any memory, any learning. A claim `F n h` is a number for the pay of the `n` acts left. The *write* at an act is pay plus the claim after what came is in the memory, less the claim before. `Life.write` is its mean given the history: the part that could be foreseen.

**The identity.**
* `root`: a life earns its first claim plus the foreseeable writes on its way. Any claims, any learner. (`BamdpWrites.life_pays` is this for one run, without means.)
* `two_lives`: with any one set of claims, one policy earns more than another by the foreseeable writes on its own way less those on the other's.

**Both halves.**
* `both_halves`: at every memory no write can be foreseen under the own act, and no gain under any other act, **exactly if** the claims are the Bayes-optimal worth and the acts Bayes-optimal.
* `cost`: own writes foreseeable down to `-u` and gains up to `e` cost at most `n (u + e)` in a life of `n` acts. `cost_tight`: and can cost that.
* `way_not_enough`: asked only on the own way it is not enough, even with claims right everywhere about the own policy: what pays may lie two acts off.

**Which latents.** `m` is any function of the history. `Agrees` is the one objective, met: `Q` of the latent equals the mean of pay and worth of the next latent.
* `agrees_best`: then the acts best by `Q` are Bayes-optimal.
* `enough_iff`: such a `Q` exists exactly if `m` never merges two histories between which the worth of an act differs.
* `foretells_enough`: it is enough that `m` foretells the mean pay of every plan as well as the history does. It need hold no belief and needn't foretell what will be seen.
* `runs_not_enough`: the plans must be ones that react to what is seen. A latent can foretell the pay of every fixed run of acts and miss half the worth.
* `lossy`: any latent and claims, acts best by them. The loss is at most `√(n X) + √(n X')`. `X` is by how much the squared error of the objective is larger with the latent than with the best foreteller from the whole history, summed over the own life; `X'` is the same over the life of the best policy.
* `earns_claim`: `X` alone gives that the life earns what it claims at its start. The rest of the loss is a first claim that is too low, and the own life doesn't show it.

What it does not say.
* Finitely many acts and outcomes; an outcome can hold the whole body, rounded. Bounded pay isn't needed.
* Nothing on how such a latent or such claims are found, nor from how much living: `BamdpMoments`.
* All means are over the prior. In one life they are met only as far as moments are alike.
* `X'` is on a way that the learner may never go.
* Not new: Bellman's equation on histories, the performance difference (Kakade, Langford), approximate information states (Subramanian and others), value-equivalent models (Grimm and others). `runs_not_enough` is the known gap between open and closed loop.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Latent
open Finset

/-- One life, as it looks to one who knows the prior: `q h a o` is how likely `o` is after act `a`, given **all** that was lived, `h` (latest first, across episodes). What isn't known of the world is averaged in already (`prior`). `r` is pay; it is read off what is seen. -/
structure Life (A O : Type*) [Fintype O] where
  q : List (A × O) → A → O → ℝ
  r : List (A × O) → A → O → ℝ
  pos : ∀ h a o, 0 ≤ q h a o
  one : ∀ h a, ∑ o, q h a o = 1

section Def
variable {A O M : Type*} [Fintype O]

/-- The mean of the pay of act `a` and of the claim `F` read **after** what came of it is in the memory. -/
def Life.next (L : Life A O) (h : List (A × O)) (a : A) (F : List (A × O) → ℝ) : ℝ := ∑ o, L.q h a o * (L.r h a o + F ((a, o) :: h))

/-- What policy `π` earns in `n` more acts. `π n h` may use all of `h`: any memory, any learning, dice too if they are in `O`. -/
def Life.pay (L : Life A O) (π : ℕ → List (A × O) → A) : ℕ → List (A × O) → ℝ
  | 0, _ => 0
  | n + 1, h => L.next h (π n h) (L.pay π n)

/-- The mean of the sum of `x` over the `n` acts to come, under `π`. -/
def Life.along (L : Life A O) (π : ℕ → List (A × O) → A) (x : ℕ → List (A × O) → ℝ) : ℕ → List (A × O) → ℝ
  | 0, _ => 0
  | n + 1, h => x n h + ∑ o, L.q h (π n h) o * L.along π x n ((π n h, o) :: h)

/-- What the write to the claim will be in the mean if act `a` is taken: the part of the error of worth that can be foreseen. -/
def Life.write (L : Life A O) (F : ℕ → List (A × O) → ℝ) (n : ℕ) (h : List (A × O)) (a : A) : ℝ := L.next h a (F n) - F (n + 1) h

/-- What the best policy with this memory of everything and this prior earns: the Bayes optimum. -/
noncomputable def Life.best [Fintype A] [Nonempty A] (L : Life A O) : ℕ → List (A × O) → ℝ
  | 0, _ => 0
  | n + 1, h => univ.sup' univ_nonempty fun a => L.next h a (L.best n)
end Def

variable {A O M : Type*} [Fintype O] {L : Life A O} {F G : ℕ → List (A × O) → ℝ} {π σ : ℕ → List (A × O) → A}

lemma next_add (h : List (A × O)) (a : A) (F G : List (A × O) → ℝ) : L.next h a (fun h => F h + G h) = L.next h a F + ∑ o, L.q h a o * G ((a, o) :: h) := by
  rw [Life.next, Life.next, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring

lemma next_le {h : List (A × O)} {a : A} {F G : List (A × O) → ℝ} (hFG : ∀ o, F ((a, o) :: h) ≤ G ((a, o) :: h)) : L.next h a F ≤ L.next h a G :=
  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by linarith [hFG o]) (L.pos h a o)

/-! ### The identity -/

/-- **The root.** For any learner, any world, any prior and any claims `F` that end at 0: a life earns what was claimed at the start and the sum of the writes to that claim that could be foreseen on its way. -/
theorem root (h0 : ∀ h, F 0 h = 0) (π : ℕ → List (A × O) → A) : ∀ (n : ℕ) (h : List (A × O)), L.pay π n h = F n h + L.along π (fun n h => L.write F n h (π n h)) n h
  | 0, h => by rw [Life.pay, Life.along, h0, add_zero]
  | n + 1, h => by
    have e : L.pay π n = fun h => F n h + L.along π (fun n h => L.write F n h (π n h)) n h := funext (root h0 π n)
    rw [Life.pay, Life.along, e, next_add, Life.write]; ring

/-- **Two lives, one set of claims.** Whatever is claimed, one policy earns more than another by the writes that could be foreseen on its way, less those on the way of the other. -/
theorem two_lives (h0 : ∀ h, F 0 h = 0) (σ π : ℕ → List (A × O) → A) (n : ℕ) (h : List (A × O)) :
    L.pay σ n h - L.pay π n h = L.along σ (fun n h => L.write F n h (σ n h)) n h - L.along π (fun n h => L.write F n h (π n h)) n h := by
  rw [root h0 σ, root h0 π]; ring

lemma along_le {x y : ℕ → List (A × O) → ℝ} (hxy : ∀ n h, x n h ≤ y n h) : ∀ n h, L.along π x n h ≤ L.along π y n h
  | 0, _ => le_rfl
  | n + 1, h => add_le_add (hxy n h) (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (along_le hxy n _) (L.pos _ _ _))

lemma along_const (c : ℝ) : ∀ n h, L.along π (fun _ _ => c) n h = n * c
  | 0, h => by simp [Life.along]
  | n + 1, h => by rw [Life.along, sum_congr rfl fun o _ => by rw [along_const c n], ← sum_mul, L.one]; push_cast; ring

lemma along_lin (x y : ℕ → List (A × O) → ℝ) (a b : ℝ) : ∀ n h, L.along π (fun n h => a * x n h + b * y n h) n h = a * L.along π x n h + b * L.along π y n h
  | 0, h => by simp [Life.along]
  | n + 1, h => by
    simp only [Life.along, along_lin x y a b n, mul_add, sum_add_distrib, mul_sum]
    rw [sum_congr rfl fun o _ => mul_left_comm (L.q h (π n h) o) a _, sum_congr (g := fun o => b * (L.q h (π n h) o * L.along π y n ((π n h, o) :: h))) rfl fun o _ => mul_left_comm _ b _]; ring

section Best
variable [Fintype A] [Nonempty A]

lemma pay_le_best (π : ℕ → List (A × O) → A) : ∀ n h, L.pay π n h ≤ L.best n h
  | 0, _ => le_rfl
  | n + 1, h => (next_le fun _ => pay_le_best π n _).trans (le_sup' (fun a => L.next h a (L.best n)) (mem_univ (π n h)))

/-- The optimum is reached, by one policy for all memories. -/
lemma best_policy (L : Life A O) : ∃ σ : ℕ → List (A × O) → A, ∀ n, L.pay σ n = L.best n := by
  choose σ hσ using fun (n : ℕ) (h : List (A × O)) => exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => L.next h a (L.best n)
  refine ⟨σ, fun n => ?_⟩
  induction n with
  | zero => rfl
  | succ n ih => funext h; rw [Life.pay, ih, Life.best, (hσ n h).2]

/-- **Both halves in one statement.** Claims are the Bayes-optimal worth, and the acts Bayes-optimal, exactly if at every memory no write can be foreseen under the own act and no gain under any other. -/
theorem both_halves (h0 : ∀ h, F 0 h = 0) : (∀ n h, L.write F n h (π n h) = 0 ∧ ∀ a, L.write F n h a ≤ 0) ↔ (∀ n, F n = L.best n) ∧ ∀ n, L.pay π n = L.best n := by
  constructor
  · intro H
    have e : ∀ n, F n = L.best n := fun n => by
      induction n with
      | zero => exact funext h0
      | succ n ih =>
        funext h
        have h1 := H n h
        simp only [Life.write, ih] at h1
        have h2 : L.next h (π n h) (L.best n) ≤ L.best (n + 1) h := le_sup' (fun a => L.next h a (L.best n)) (mem_univ (π n h))
        exact le_antisymm (by linarith [h1.1]) (sup'_le _ _ fun a _ => by linarith [h1.2 a])
    refine ⟨e, fun n => ?_⟩
    induction n with
    | zero => rfl
    | succ n ih => funext h; rw [Life.pay, ih, ← e, ← e]; linarith [(H n h).1, show L.write F n h (π n h) = L.next h (π n h) (F n) - F (n + 1) h from rfl]
  · rintro ⟨e1, e2⟩ n h
    refine ⟨?_, fun a => ?_⟩
    · rw [Life.write, e1, e1, ← e2, ← e2]; exact sub_self _
    · rw [Life.write, e1, e1]; exact sub_nonpos.2 (le_sup' (fun a => L.next h a (L.best n)) (mem_univ a))

/-- **What an error costs.** `u`: how far the own writes can be foreseen downwards. `e`: how large a gain under another act can be foreseen. A life of `n` acts loses at most `n (u + e)`. -/
theorem cost {u e : ℝ} (h0 : ∀ h, F 0 h = 0) (own : ∀ n h, -u ≤ L.write F n h (π n h)) (other : ∀ n h a, L.write F n h a ≤ e) (n : ℕ) (h : List (A × O)) : L.best n h - L.pay π n h ≤ n * (u + e) := by
  obtain ⟨σ, hσ⟩ := best_policy L
  have h1 := two_lives (L := L) h0 σ π n h
  have h2 := along_le (L := L) (π := σ) (fun n h => other n h (σ n h)) n h
  have h3 := along_le (L := L) (π := π) own n h
  rw [along_const] at h2 h3
  rw [← hσ, h1]; linarith

end Best

/-- It can cost that much. -/
theorem cost_tight {u e : ℝ} (hu : 0 ≤ u) (he : 0 ≤ e) : ∃ (L : Life Bool Unit) (π : ℕ → List (Bool × Unit) → Bool), (∀ n h, -u ≤ L.write (fun _ _ => 0) n h (π n h)) ∧ (∀ n h a, L.write (fun _ _ => 0) n h a ≤ e) ∧ ∀ n h, L.best n h - L.pay π n h = n * (u + e) := by
  let L : Life Bool Unit := ⟨fun _ _ _ => 1, fun _ a _ => if a then e else -u, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
  have b : ∀ n h, L.best n h = n * e := fun n => by
    induction n with
    | zero => intro h; simp [Life.best]
    | succ n ih =>
      intro h
      have : ∀ a, L.next h a (L.best n) = (if a then e else -u) + n * e := fun a => by simp [Life.next, L, ih]
      rw [Life.best, sup'_congr univ_nonempty rfl fun a _ => this a]
      refine le_antisymm (sup'_le _ _ fun a _ => ?_) (le_trans (le_of_eq ?_) (le_sup' (fun a : Bool => (if a then e else -u) + n * e) (mem_univ true)))
      · cases a <;> simp <;> linarith
      · simp; ring
  have p : ∀ n h, L.pay (fun _ _ => false) n h = n * -u := fun n => by
    induction n with
    | zero => intro h; simp [Life.pay]
    | succ n ih => intro h; simp [Life.pay, Life.next, L, ih]; ring
  refine ⟨L, fun _ _ => false, fun n h => by simp [Life.write, Life.next, L], fun n h a => ?_, fun n h => by rw [b, p]; ring⟩
  cases a <;> simp [Life.write, Life.next, L]
  linarith

/-- **The own way isn't enough.** Claims right about the own policy at every memory, no gain by any other act at any memory that the own life comes to, and yet 2 is lost: what pays lies two acts off the way. So the second half has to hold where the life doesn't go. -/
theorem way_not_enough : ∃ (L : Life Bool Unit) (π : ℕ → List (Bool × Unit) → Bool), (∀ n h, L.write (L.pay π) n h (π n h) = 0) ∧ (∀ a, L.write (L.pay π) 1 [] a ≤ 0) ∧ (∀ a, L.write (L.pay π) 0 [(π 1 [], ())] a ≤ 0) ∧ L.pay π 2 [] = 0 ∧ 2 ≤ L.best 2 [] := by
  let L : Life Bool Unit := ⟨fun _ _ _ => 1, fun h a _ => if a = true then (if h = [] then -1 else if h = [(true, ())] then 3 else 0) else 0, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
  have p : ∀ n h, L.pay (fun _ _ => false) n h = 0 := fun n => by
    induction n with
    | zero => intro h; rfl
    | succ n ih => intro h; simp [Life.pay, Life.next, L, ih]
  refine ⟨L, fun _ _ => false, fun n h => sub_self _, fun a => ?_, fun a => ?_, p _ _, ?_⟩
  · cases a <;> simp [Life.write, Life.next, p, L]
  · cases a <;> simp [Life.write, Life.next, p, L]
  · refine le_trans ?_ (pay_le_best (fun _ _ => true) 2 [])
    simp [Life.pay, Life.next, L]; norm_num

/-! ### The prior -/

section Prior
variable {Θ : Type*} [Fintype Θ] [Nonempty Θ]

/-- Weight of world `θ` and of all that was lived in it. -/
def seen (w : Θ → ℝ) (W : Θ → Life A O) (θ : Θ) : List (A × O) → ℝ
  | [] => w θ
  | (a, o) :: h => seen w W θ h * (W θ).q h a o

lemma seen_nonneg {w : Θ → ℝ} (hw : ∀ θ, 0 ≤ w θ) (W : Θ → Life A O) (θ : Θ) : ∀ h, 0 ≤ seen w W θ h
  | [] => hw θ
  | (a, o) :: h => mul_nonneg (seen_nonneg hw W θ h) ((W θ).pos h a o)

/-- The worlds of a prior, seen as one life. -/
noncomputable def prior (w : Θ → ℝ) (hw : ∀ θ, 0 ≤ w θ) (W : Θ → Life A O) (r : List (A × O) → A → O → ℝ) : Life A O where
  q h a o := if ∑ θ, seen w W θ h = 0 then (W (Classical.arbitrary Θ)).q h a o else (∑ θ, seen w W θ h * (W θ).q h a o) / ∑ θ, seen w W θ h
  r := r
  pos h a o := by
    split_ifs
    · exact (W _).pos h a o
    · exact div_nonneg (sum_nonneg fun θ _ => mul_nonneg (seen_nonneg hw W θ h) ((W θ).pos h a o)) (sum_nonneg fun θ _ => seen_nonneg hw W θ h)
  one h a := by
    split_ifs with h0
    · exact (W _).one h a
    · rw [← sum_div, sum_comm, sum_congr rfl fun θ _ => by rw [← mul_sum, (W θ).one, mul_one], div_self h0]

/-- **Nothing is lost by it**: the mean over worlds of what any policy earns is what it earns in that one life. So `best` is the Bayes optimum for the prior `w`. -/
theorem prior_pay {w : Θ → ℝ} (hw : ∀ θ, 0 ≤ w θ) (W : Θ → Life A O) {r : List (A × O) → A → O → ℝ} (hr : ∀ θ, (W θ).r = r) (π : ℕ → List (A × O) → A) : ∀ n h,
    ∑ θ, seen w W θ h * (W θ).pay π n h = (∑ θ, seen w W θ h) * (prior w hw W r).pay π n h
  | 0, h => by simp [Life.pay]
  | n + 1, h => by
    have h1 : ∀ o, ∑ θ, seen w W θ ((π n h, o) :: h) = (∑ θ, seen w W θ h) * (prior w hw W r).q h (π n h) o := fun o => by
      simp only [prior, seen]
      split_ifs with h0
      · rw [h0, zero_mul]
        exact sum_eq_zero fun θ hθ => by rw [(sum_eq_zero_iff_of_nonneg fun θ _ => seen_nonneg hw W θ h).1 h0 θ hθ, zero_mul]
      · rw [mul_div_cancel₀ _ h0]
    have e1 : ∀ θ, seen w W θ h * (W θ).pay π (n + 1) h = ∑ o, (seen w W θ ((π n h, o) :: h) * r h (π n h) o + seen w W θ ((π n h, o) :: h) * (W θ).pay π n ((π n h, o) :: h)) := fun θ => by
      rw [Life.pay, Life.next, mul_sum, hr]; exact sum_congr rfl fun o _ => by rw [seen]; ring
    rw [sum_congr rfl fun θ _ => e1 θ, sum_comm, Life.pay, Life.next, mul_sum]
    refine sum_congr rfl fun o _ => ?_
    rw [sum_add_distrib, ← sum_mul, prior_pay hw W hr π n, h1]
    have e2 : (prior w hw W r).r = r := rfl
    rw [e2]; ring
end Prior

/-! ### Which latents are enough -/

section Memory
variable [Fintype A] [Nonempty A]

/-- The worth of a latent: that of its best act. -/
noncomputable def worth (Q : ℕ → M → A → ℝ) : ℕ → M → ℝ
  | 0, _ => 0
  | n + 1, x => univ.sup' univ_nonempty (Q n x)

/-- The one objective is met: `Q` agrees with pay and the worth of the latent after it took in what came. -/
def Agrees (L : Life A O) (m : List (A × O) → M) (Q : ℕ → M → A → ℝ) : Prop := ∀ n h a, Q n (m h) a = L.next h a fun h => worth Q n (m h)

/-- **An agreeing claim is the optimum**, whatever the latent `m` is, and acts that are best by it are Bayes-optimal. -/
theorem agrees_best {m : List (A × O) → M} {Q : ℕ → M → A → ℝ} (hQ : Agrees L m Q) : (∀ n h, worth Q n (m h) = L.best n h) ∧ ∀ π : ℕ → List (A × O) → A, (∀ n h, Q n (m h) (π n h) = worth Q (n + 1) (m h)) → ∀ n, L.pay π n = L.best n := by
  have h1 : ∀ n h, worth Q n (m h) = L.best n h := fun n => by
    induction n with
    | zero => exact fun _ => rfl
    | succ n ih => intro h; rw [worth, Life.best]; exact sup'_congr _ rfl fun a _ => by rw [hQ, funext ih]
  refine ⟨h1, fun π hπ n => ?_⟩
  induction n with
  | zero => rfl
  | succ n ih => funext h; rw [Life.pay, ih, ← h1, ← hπ, hQ, funext (h1 n)]

/-- **Exactly these latents are enough**: those that never give two histories one latent if the worth of an act differs between them. Nothing about worlds, outcomes or doubt is asked. -/
theorem enough_iff (m : List (A × O) → M) : (∃ Q, Agrees L m Q) ↔ ∀ n a h h', m h = m h' → L.next h a (L.best n) = L.next h' a (L.best n) := by
  classical
  constructor
  · rintro ⟨Q, hQ⟩ n a h h' e
    have h1 := (agrees_best hQ).1 n
    rw [← funext h1, ← hQ, ← hQ, e]
  · intro H
    let Q : ℕ → M → A → ℝ := fun n x a => if hx : ∃ h, m h = x then L.next hx.choose a (L.best n) else 0
    have hQ : ∀ n h a, Q n (m h) a = L.next h a (L.best n) := fun n h a => by
      have hx : ∃ h', m h' = m h := ⟨h, rfl⟩
      simp only [Q, dif_pos hx]; exact H n a _ _ hx.choose_spec
    have h1 : ∀ n h, worth Q n (m h) = L.best n h := fun n h => by
      cases n with
      | zero => rfl
      | succ n => rw [worth, Life.best]; exact sup'_congr _ rfl fun a _ => hQ n h a
    exact ⟨Q, fun n h a => by rw [hQ, funext (h1 n)]⟩

/-- What the plan `σ` pays from `h` on. A plan goes by what is seen after `h`, `s`. -/
def Life.follow (L : Life A O) (h : List (A × O)) (σ : ℕ → List (A × O) → A) : ℕ → List (A × O) → ℝ
  | 0, _ => 0
  | n + 1, s => ∑ o, L.q (s ++ h) (σ n s) o * (L.r (s ++ h) (σ n s) o + L.follow h σ n ((σ n s, o) :: s))

/-- The latent foretells the pay of what may follow as well as the whole history does: for each plan, the same mean pay where the latent is the same. -/
def Foretells (L : Life A O) (m : List (A × O) → M) : Prop := ∀ h h', m h = m h' → ∀ σ n, L.follow h σ n [] = L.follow h' σ n []

lemma follow_le (h : List (A × O)) (σ : ℕ → List (A × O) → A) : ∀ n s, L.follow h σ n s ≤ L.best n (s ++ h)
  | 0, _ => le_rfl
  | n + 1, s => (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (follow_le h σ n _)) (L.pos _ _ _)).trans (le_sup' (fun a => L.next (s ++ h) a (L.best n)) (mem_univ (σ n s)))

/-- **A latent that foretells pay is enough.** It need not hold a belief, nor foretell what will be seen. -/
theorem foretells_enough {m : List (A × O) → M} (hm : Foretells L m) : ∃ Q, Agrees L m Q := by
  refine (enough_iff m).2 fun n a => ?_
  have key : ∀ h h', m h = m h' → L.next h a (L.best n) ≤ L.next h' a (L.best n) := fun h h' e => by
    obtain ⟨π, hπ⟩ := best_policy L
    let σ : ℕ → List (A × O) → A := fun j s => if s = [] then a else π j (s ++ h)
    have h1 : ∀ j s, s ≠ [] → L.follow h σ j s = L.best j (s ++ h) := fun j => by
      induction j with
      | zero => exact fun _ _ => rfl
      | succ j ih =>
        intro s hs
        have e1 : σ j s = π j (s ++ h) := by simp only [σ]; rw [ite_eq_right hs]
        rw [Life.follow, e1, ← hπ, Life.pay, Life.next, hπ]
        exact sum_congr rfl fun o _ => by rw [ih _ (List.cons_ne_nil _ _)]; rfl
    have e0 : σ n [] = a := by simp [σ]
    have h2 : L.follow h σ (n + 1) [] = L.next h a (L.best n) := by
      rw [Life.follow, e0, Life.next]; exact sum_congr rfl fun o _ => by rw [h1 _ _ (List.cons_ne_nil _ _)]; rfl
    have h3 : L.follow h' σ (n + 1) [] ≤ L.next h' a (L.best n) := by
      rw [Life.follow, e0, Life.next]; exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (follow_le h' σ n _)) (L.pos _ _ _)
    rw [← h2, hm h h' e]; exact h3
  exact fun h h' e => le_antisymm (key h h' e) (key h' h e.symm)

/-! ### A latent that foretells worse -/

/-- By how much the squared error of the objective is larger at `h`, `a` with the latent than with the best foreteller from the whole history. The target is the learner's own: pay and the worth of the next latent. -/
noncomputable def worse (L : Life A O) (m : List (A × O) → M) (Q : ℕ → M → A → ℝ) (n : ℕ) (h : List (A × O)) (a : A) : ℝ :=
  ∑ o, L.q h a o * (L.r h a o + worth Q n (m ((a, o) :: h)) - Q n (m h) a) ^ 2 - ∑ o, L.q h a o * (L.r h a o + worth Q n (m ((a, o) :: h)) - L.next h a fun h => worth Q n (m h)) ^ 2

lemma worse_eq (m : List (A × O) → M) (Q : ℕ → M → A → ℝ) (n : ℕ) (h : List (A × O)) (a : A) : worse L m Q n h a = (Q n (m h) a - L.next h a fun h => worth Q n (m h)) ^ 2 := by
  have h1 := L.one h a
  set T := L.next h a fun h => worth Q n (m h) with hT
  have h2 : ∑ o, L.q h a o * (L.r h a o + worth Q n (m ((a, o) :: h))) = T := rfl
  have : ∀ x, ∑ o, L.q h a o * (L.r h a o + worth Q n (m ((a, o) :: h)) - x) ^ 2 = ∑ o, L.q h a o * (L.r h a o + worth Q n (m ((a, o) :: h))) ^ 2 - 2 * x * T + x ^ 2 := fun x => by
    rw [← h2, mul_sum, ← sum_sub_distrib]
    conv_rhs => rw [← mul_one (x ^ 2), ← h1, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun o _ => by ring
  rw [worse, this, this]; ring

lemma along_root {x : ℕ → List (A × O) → ℝ} (n : ℕ) (h : List (A × O)) (h2 : 0 ≤ L.along π (fun n h => x n h ^ 2) n h) : L.along π x n h ≤ √(n * L.along π (fun n h => x n h ^ 2) n h) := by
  have := Reading.two_sqrt (L := 2 * L.along π x n h) (a := L.along π (fun n h => x n h ^ 2) n h) (b := n) h2 (Nat.cast_nonneg n) fun t ht => by
    have h1 : 2 * L.along π x n h ≤ L.along π (fun n h => (1 / t) * x n h ^ 2 + t * 1) n h := by
      have := along_lin (L := L) (π := π) x x 2 0 n h
      simp only [zero_mul, add_zero] at this
      rw [← this]
      refine along_le (fun n h => ?_) n h
      have : 1 / t * x n h ^ 2 + t * 1 - 2 * x n h = (x n h - t) ^ 2 / t := by field_simp; ring
      rw [← sub_nonneg, this]; positivity
    rw [along_lin (fun n h => x n h ^ 2) (fun _ _ => 1), along_const] at h1
    linarith [h1, show 1 / t * L.along π (fun n h => x n h ^ 2) n h = L.along π (fun n h => x n h ^ 2) n h / t by ring]
  rw [mul_comm (n:ℝ)]; linarith

lemma along_nonneg {x : ℕ → List (A × O) → ℝ} (hx : ∀ n h, 0 ≤ x n h) (n : ℕ) (h : List (A × O)) : 0 ≤ L.along π x n h := by
  have := along_le (L := L) (π := π) (x := fun _ _ => 0) hx n h
  rwa [along_const, mul_zero] at this

/-- **What a lossy latent costs.** Any latent, any claims, acts best by them. The loss against the Bayes optimum over `n` acts is at most `√(n X)` for the own way and `√(n X')` for the way of the best policy; `X` is the sum over that way of how much worse the latent foretells the learner's own target than the whole history does. -/
theorem lossy {m : List (A × O) → M} {Q : ℕ → M → A → ℝ} (hπ : ∀ n h, Q n (m h) (π n h) = worth Q (n + 1) (m h)) (hσ : ∀ n, L.pay σ n = L.best n) (n : ℕ) (h : List (A × O)) :
    L.best n h - L.pay π n h ≤ √(n * L.along π (fun n h => worse L m Q n h (π n h)) n h) + √(n * L.along σ (fun n h => worse L m Q n h (σ n h)) n h) := by
  have h1 := two_lives (L := L) (F := fun n h => worth Q n (m h)) (fun _ => rfl) σ π n h
  have h2 := along_le (L := L) (π := σ) (x := fun n h => L.write (fun n h => worth Q n (m h)) n h (σ n h)) (y := fun n h => L.next h (σ n h) (fun h => worth Q n (m h)) - Q n (m h) (σ n h))
    (fun n h => sub_le_sub_left (le_sup' (Q n (m h)) (mem_univ _)) _) n h
  have h3 : L.along π (fun n h => L.write (fun n h => worth Q n (m h)) n h (π n h)) n h = - L.along π (fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) n h := by
    have := along_lin (L := L) (π := π) (fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) (fun _ _ => 0) (-1) 0 n h
    simp only [zero_mul, add_zero, neg_one_mul, neg_sub] at this
    rw [← this]; simp only [Life.write, hπ]
  have h4 := along_root (L := L) (π := σ) (x := fun n h => L.next h (σ n h) (fun h => worth Q n (m h)) - Q n (m h) (σ n h)) n h (along_nonneg (fun _ _ => sq_nonneg _) n h)
  have h5 := along_root (L := L) (π := π) (x := fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) n h (along_nonneg (fun _ _ => sq_nonneg _) n h)
  simp only [worse_eq]
  simp only [sub_sq_comm (L.next _ _ _)] at h4
  rw [hσ] at h1; linarith

/-- The own way alone: the life earns what was claimed at its start, up to `√(n X)`. All the rest of the loss is what the first claim is too low. -/
theorem earns_claim {m : List (A × O) → M} {Q : ℕ → M → A → ℝ} (hπ : ∀ n h, Q n (m h) (π n h) = worth Q (n + 1) (m h)) (n : ℕ) (h : List (A × O)) :
    worth Q n (m h) - √(n * L.along π (fun n h => worse L m Q n h (π n h)) n h) ≤ L.pay π n h := by
  have h1 := root (L := L) (F := fun n h => worth Q n (m h)) (fun _ => rfl) π n h
  have h3 : L.along π (fun n h => L.write (fun n h => worth Q n (m h)) n h (π n h)) n h = - L.along π (fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) n h := by
    have := along_lin (L := L) (π := π) (fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) (fun _ _ => 0) (-1) 0 n h
    simp only [zero_mul, add_zero, neg_one_mul, neg_sub] at this
    rw [← this]; simp only [Life.write, hπ]
  have h5 := along_root (L := L) (π := π) (x := fun n h => Q n (m h) (π n h) - L.next h (π n h) fun h => worth Q n (m h)) n h (along_nonneg (fun _ _ => sq_nonneg _) n h)
  simp only [worse_eq]
  linarith

end Memory

/-! ### Foretelling fixed runs of acts is not enough -/

/-- Three acts. What comes first tells if the lamp works, by an even chance. Then `none` looks, and shows a bit. Then a guess pays 1 if it is right: it is for sure if the lamp worked, the look was taken, and the guess is the bit shown; else by an even chance. -/
noncomputable def lamp : Life (Option Bool) Bool where
  q h a o := match h, a with
    | [(none, b), (_, true)], some g => if (o = true ↔ g = b) then 1 else 0
    | _, _ => 1 / 2
  r h a o := if h.length = 2 ∧ o = true then 1 else 0
  pos h a o := by split <;> [split_ifs; skip] <;> norm_num
  one h a := by
    split
    · rename_i b _ g; cases b <;> cases g <;> simp
    · simp

/-- **A latent has to foretell plans that react.** Whether the lamp works changes the mean pay of no fixed run of acts, but the worth from 1/2 to 1. So a latent that leaves it out foretells all fixed runs and is not enough. -/
theorem runs_not_enough : (∀ (σ : ℕ → Option Bool) (n : ℕ), n ≤ 2 → lamp.follow [(none, true)] (fun n _ => σ n) n [] = lamp.follow [(none, false)] (fun n _ => σ n) n []) ∧ 1 ≤ lamp.best 2 [(none, true)] ∧ lamp.best 2 [(none, false)] ≤ 1 / 2 := by
  refine ⟨fun σ n hn => ?_, ?_, ?_⟩
  · interval_cases n
    · rfl
    · simp [Life.follow, lamp]
    · rcases h1 : σ 1 with _ | b1 <;> rcases h0 : σ 0 with _ | b0 <;> simp [Life.follow, lamp, h1, h0] <;> cases b0 <;> norm_num
  · refine le_trans (le_of_eq ?_) (pay_le_best (L := lamp) (fun n h => if n = 1 then none else match h with | (_, b) :: _ => some b | [] => none) 2 [(none, true)])
    simp [Life.pay, Life.next, lamp]
  · have h1 : ∀ x, lamp.best 1 [x, (none, false)] ≤ 1 / 2 := fun x => sup'_le _ _ fun a _ => by
      rcases x with ⟨_ | _, _⟩ <;> cases a <;> simp [Life.next, lamp, Life.best]
    refine sup'_le _ _ fun a _ => (next_le (G := fun _ => 1 / 2) fun o => h1 _).trans ?_
    cases a <;> simp [Life.next, lamp] <;> norm_num
end Latent
end Bamdp

#print axioms Bamdp.Latent.root
#print axioms Bamdp.Latent.two_lives
#print axioms Bamdp.Latent.both_halves
#print axioms Bamdp.Latent.cost
#print axioms Bamdp.Latent.cost_tight
#print axioms Bamdp.Latent.way_not_enough
#print axioms Bamdp.Latent.prior_pay
#print axioms Bamdp.Latent.agrees_best
#print axioms Bamdp.Latent.enough_iff
#print axioms Bamdp.Latent.foretells_enough
#print axioms Bamdp.Latent.worse_eq
#print axioms Bamdp.Latent.lossy
#print axioms Bamdp.Latent.earns_claim
#print axioms Bamdp.Latent.runs_not_enough
