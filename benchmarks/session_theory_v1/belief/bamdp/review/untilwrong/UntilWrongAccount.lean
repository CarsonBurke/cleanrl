import BamdpAccount

/-!
`BamdpAccount`, read against its prose.

* `raised_unique`: a forecast and a doubt leave one `D` only. `D` looks ahead by the true chances and the true next *record*, and what the memory in that record will hold depends on the pay that isn't known. So `Raised` is an agent that is told, though moves are known and `g`, `q` are read off the record.
* `Trap`: moves known, no chance, two keys of length 1, `|w| = 1`; the first act picks a door for good, one door pays 1 an act. One filter, one record, one doubt for both worlds.
  `sure_told`: `Raised` loses at most 4 in each world, whatever `N`. `every_agent`: every agent on the record loses all `N` in one of them. `no_agent`: so for `4 < N` no agent is `Raised` in both. `filter_told`: the same with the filter and chance, for `one_life`.
* `same_key`: in `Reads` prices at one key differ by `2 ζ` at most, at any two records. Read as the agent's own belief, no act may teach it anything of a price.
* `says_after`: `life_says` holds for a `σ` picked when the life is over.
* `ball_needs`: `d` acts in one place, no chance, `|w| = S`, keys of length 1: every agent loses `S (d - 1) / 2` in the mean of `d` worlds. So `2 d S √B` is within about 4 of what must be, and not `2 √d`.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset Matrix
namespace Bamdp
namespace Account
namespace Checks
open Ladder LossyMemory

/-! ### One `D` -/

theorem raised_unique {H A O : Type*} [Fintype O] {L : Life H A O} {g q : ℕ → H → A → ℝ} {D D' : ℕ → H → ℝ} {π π' : ℕ → H → A}
    (h : Raised L g q D π) (h' : Raised L g q D' π') : ∀ n x, D n x = D' n x
  | 0, x => by rw [h.last, h'.last]
  | n + 1, x => by
    have e : ∀ a, ∑ o, L.p x a o * D n (L.next x a o) = ∑ o, L.p x a o * D' n (L.next x a o) := fun a => by simp only [raised_unique h h' n]
    have h1 := h.own n x; have h2 := h'.top n x (π n x); have h3 := h'.own n x; have h4 := h.top n x (π' n x)
    have e1 := e (π n x); have e2 := e (π' n x)
    unfold drop at h1 h2 h3 h4; linarith

/-- In `Reads` a price is the same at every record that shows the same key, but for `2 ζ`. -/
theorem same_key {H A O k : Type*} [Fintype O] [Fintype k] [DecidableEq k] {L : Life H A O} {Ψ : ℕ → H → ℝ} {φ : ℕ → H → A → k → ℝ} {N : ℕ} {h₀ : H} {w : k → ℝ} {ζ Y S B : ℝ} (R : Reads L Ψ φ N h₀ w ζ Y S B)
    {n n' h h' a a'} (hh : Some L N h₀ (n + 1) h) (hh' : Some L N h₀ (n' + 1) h') (e : φ n h a = φ n' h' a') : |price L Ψ n h a - price L Ψ n' h' a'| ≤ 2 * ζ := by
  have h1 := abs_le.1 (R.read n h a hh); have h2 := abs_le.1 (R.read n' h' a' hh')
  rw [e] at h1; exact abs_le.2 ⟨by linarith, by linarith⟩

/-! ### The agent is told -/

namespace Trap

/-- What was done and what it paid, last first. -/
abbrev Rec := List (Bool × ℝ)

/-- The door one is behind after act `a`: that of the first act of the life. -/
def door : Rec → Bool → Bool
  | [], a => a
  | s :: h, _ => door h s.1

/-- Door `θ` pays 1 an act, the other nought. -/
noncomputable def L (θ : Bool) : Life Rec Bool Unit where
  p _ _ _ := 1
  next h a _ := (a, if door h a = θ then 1 else 0) :: h
  pay h a _ := if door h a = θ then 1 else 0
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- One key a door. -/
def φ (_ : ℕ) (h : Rec) (a : Bool) : Bool → ℝ := Pi.single (door h a) 1

/-- The weights of world `θ`. -/
def w (θ : Bool) : Bool → ℝ := -Pi.single θ 1

variable {θ : Bool} {N : ℕ}

lemma shown_eq (n h a o) : shown (L θ) (fun _ _ => 0) n h a o = φ n h a ⬝ᵥ w θ := by
  cases e : door h a <;> cases θ <;> simp [shown, L, φ, w, e]

lemma price_eq (n h a) : price (L θ) (fun _ _ => 0) n h a = φ n h a ⬝ᵥ w θ := by
  rw [← shown_eq (θ := θ) n h a ()]; simp [price, shown, L]

lemma w_one : w θ ⬝ᵥ w θ ≤ 1 ^ 2 := by cases θ <;> simp [w]
lemma φ_one (n h a) : φ n h a ⬝ᵥ φ n h a ≤ 1 := by simp [φ]

/-- Told, one earns 1 an act. -/
lemma told : ∀ (n : ℕ) (h : Rec), (∀ a, door h a = θ) ∨ h = [] → earn (L θ) (fun _ _ => θ) n h = n
  | 0, _, _ => by simp [earn]
  | n + 1, h, hh => by
    have e : door h θ = θ := by rcases hh with hh | rfl; exacts [hh θ, rfl]
    have := told n ((θ, 1) :: h) (.inl fun a => e)
    simp only [earn, L, e, ite_true, univ_unique, sum_singleton, one_mul] at this ⊢
    rw [this]; push_cast; ring

/-- Behind the wrong door nothing is ever paid. -/
lemma stuck (π : ℕ → Rec → Bool) : ∀ (n : ℕ) (h : Rec), (∀ a, door h a ≠ θ) → earn (L θ) π n h = 0
  | 0, _, _ => rfl
  | n + 1, h, hh => by
    have := stuck π n ((π n h, 0) :: h) fun a => hh _
    simp only [earn, L, hh, ite_false, univ_unique, sum_singleton, one_mul, zero_add] at this ⊢
    exact this

/-- **Every agent that lives by its record loses the whole life in one of the two worlds.** -/
theorem every_agent (π : ℕ → Rec → Bool) (N : ℕ) : ∃ θ σ, earn (L θ) σ N [] - earn (L θ) π N [] = N := by
  cases N with
  | zero => exact ⟨true, fun _ _ => true, by simp [earn]⟩
  | succ n =>
    refine ⟨!π n [], fun _ _ => !π n [], ?_⟩
    rw [told _ _ (.inr rfl)]
    have e : (π n [] = !π n []) = False := by cases π n [] <;> simp
    have := stuck (θ := !π n []) π n [(π n [], 0)] fun a => by simp only [door]; cases π n [] <;> simp
    simp only [earn, L, door, e, ite_false, univ_unique, sum_singleton, one_mul, zero_add] at this ⊢
    rw [this]; push_cast; ring

/-- The door found out, and what it was seen to pay. The record settles both. -/
def U (_ : ℕ) : Rec → Submodule ℝ (Bool → ℝ)
  | [] => ⊥
  | s :: h => ℝ ∙ (Pi.single (door h s.1) 1 : Bool → ℝ)
def m (_ : ℕ) : Rec → Bool → ℝ
  | [] => 0
  | s :: h => Pi.single (door h s.1) (-s.2)

/-- One memory fits both worlds. -/
theorem fitted (θ : Bool) (N : ℕ) : Fitted (L θ) (fun _ _ => 0) φ N [] U m where
  U0 := rfl
  grow n h a o _ _ := by cases h <;> simp [U, L, φ, door]
  only n h _ := by
    cases h with
    | nil => exact Submodule.zero_mem _
    | cons s h => exact Submodule.mem_span_singleton.2 ⟨-s.2, by rw [← Pi.single_smul]; simp [m]⟩
  keep n h a o hh _ x hx := by
    cases hh with
    | start => rw [show x = 0 from (Submodule.mem_bot ℝ).1 hx]; simp
    | @next _ h' a' o' _ _ => by_cases e : door h' a' = θ <;> simp [m, L, door, e]
  fit n h a o _ _ := by rw [shown_eq]; cases e : door h a <;> cases θ <;> simp [m, L, φ, w, e]

open Classical in
/-- The doubt of `sure_life`, `S = B = 1`. -/
noncomputable def q (n : ℕ) (h : Rec) (a : Bool) : ℝ := 1 * √1 * if φ n h a ∈ U (n + 1) h then 0 else 1

theorem sure_told {D π} (hR : Raised (L θ) (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) q D π) (σ : ℕ → Rec → Bool) : earn (L θ) σ N [] - earn (L θ) π N [] ≤ 4 := by
  have := sure_life (N := N) (fitted θ N) (fun _ => rfl) (fun n h a o _ _ => shown_eq n h a o) w_one zero_le_one φ_one hR σ
  norm_num at this; linarith

/-- **No agent is the agent of `sure_life` in both worlds**, though moves, record, memory, critic, keys and doubt are one and the same in both. -/
theorem no_agent (hN : 4 < N) (π : ℕ → Rec → Bool) : ¬∀ θ, ∃ D, Raised (L θ) (fun n h a => φ n h a ⬝ᵥ m (n + 1) h) q D π := fun h => by
  obtain ⟨θ, σ, e⟩ := every_agent π N
  obtain ⟨D, hD⟩ := h θ
  have h1 := sure_told (N := N) hD σ
  have : (4 : ℝ) < N := by exact_mod_cast hN
  linarith

/-- The filter, read off the record. -/
noncomputable def P (v : ℝ) (n : ℕ) : Rec → Matrix Bool Bool ℝ
  | [] => 1
  | s :: h => Belief.stepP v (φ n h s.1) (P v n h)
noncomputable def mf (v : ℝ) (n : ℕ) : Rec → Bool → ℝ
  | [] => 0
  | s :: h => mf v n h + (-s.2 - φ n h s.1 ⬝ᵥ mf v n h) • Belief.gain v (P v n h) (φ n h s.1)

lemma P_same (v : ℝ) (n n' : ℕ) : ∀ h, P v n h = P v n' h
  | [] => rfl
  | s :: h => by rw [P, P, P_same v n n' h]; rfl
lemma mf_same (v : ℝ) (n n' : ℕ) : ∀ h, mf v n h = mf v n' h
  | [] => rfl
  | s :: h => by rw [mf, mf, mf_same v n n' h, P_same v n n' h]; rfl

theorem memory (θ : Bool) (N : ℕ) (v : ℝ) : Memory (L θ) (fun _ _ => 0) φ v N [] (P v) (mf v) where
  P0 := rfl
  m0 := rfl
  writeP n h a o _ _ := by rw [P_same v (n + 1) n]; rfl
  writem n h a o _ _ := by
    rw [mf_same v (n + 1) n, P_same v (n + 1) n]
    simp only [shown, zero_sub, add_zero]; rfl

theorem reads (θ : Bool) (N : ℕ) {Y : ℝ} (hY : 0 ≤ Y) : Reads (L θ) (fun _ _ => 0) φ N [] (w θ) 0 Y 1 1 where
  read n h a _ := by rw [price_eq]; simp
  chance n h a o _ _ := by rw [price_eq, shown_eq]; simpa using hY
  weight := w_one
  key := φ_one

/-- **The same for `one_life`**: an agent on the record that is `Raised` in both worlds has a bound of no less than `N`. The bound grows as `√N` but for logarithms, so for a long life there is none. -/
theorem filter_told {v Y : ℝ} (hv : 0 < v) (hY : 0 < Y) (hN : 0 < N) (π : ℕ → Rec → Bool)
    (h : ∀ θ, ∃ D, Raised (L θ) (fun n h a => φ n h a ⬝ᵥ mf v (n + 1) h) (doubt (far Bool 0 Y 1 1 v N) φ (P v)) D π) :
    (N : ℝ) ≤ √(far Bool 0 Y 1 1 v N * 1) * (2 * (nats Bool 1 v N / Real.log 2) + 1) + 2 * √(N * (far Bool 0 Y 1 1 v N * v) * (nats Bool 1 v N / Real.log 2)) := by
  obtain ⟨θ, σ, e⟩ := every_agent π N
  obtain ⟨D, hD⟩ := h θ
  have := one_life (memory θ N v) hv hY le_rfl hN zero_le_one (reads θ N hY.le) (fun _ => rfl) hD σ
  rw [e] at this; simpa using this

end Trap

/-! ### `σ` picked when the life is over -/

section After
variable {H A O k : Type*} [Fintype O] [Fintype k] [DecidableEq k] [Nonempty k] {L : Life H A O} {Ψ : ℕ → H → ℝ} {φ : ℕ → H → A → k → ℝ} {v ζ Y S B : ℝ} {N : ℕ} {h₀ : H} {P : ℕ → H → Matrix k k ℝ} {m : ℕ → H → k → ℝ} {w : k → ℝ}

/-- `life_says` with an agent `σ h` for each record `h` a life can end with. -/
theorem says_after (M : Memory L Ψ φ v N h₀ P m) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hB0 : 0 ≤ B) (R : Reads L Ψ φ N h₀ w ζ Y S B) (h0 : ∀ h, Ψ 0 h = 0) (π : ℕ → H → A) (σ : H → ℕ → H → A) :
    atEnd L π (fun h => |earn L (σ h) N h₀ - said L Ψ φ N h₀ m (σ h) h|) N h₀ ≤ √(off k ζ Y S B v N) * √(atEnd L π (fun h => keys L φ N h₀ (σ h) ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ (σ h)) N h₀) + N * ζ := by
  have h1 := atEnd_le (π := π) (F := fun h => |earn L (σ h) N h₀ - said L Ψ φ N h₀ m (σ h) h|) (G := fun h => 1 * (√(Belief.energy (P 0 h) (m 0 h) w) * √(keys L φ N h₀ (σ h) ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ (σ h))) + N * ζ)
    (fun h hh => by rw [one_mul]; exact way_says M hv R h0 (σ h) hh) N h₀ .start
  rw [atEnd_lin, one_mul] at h1
  have h2 := atEnd_root (π := π) (F := fun h => Belief.energy (P 0 h) (m 0 h) w) (G := fun h => keys L φ N h₀ (σ h) ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ (σ h))
    (fun h hh => Gaussian.form_nonneg (M.pos hv hh).inv _) (fun h hh => Gaussian.form_nonneg (M.pos hv hh) _) N h₀ .start
  have h3 := mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (M.energy_mean hv hY hζ hB0 R π)) (Real.sqrt_nonneg (atEnd L π (fun h => keys L φ N h₀ (σ h) ⬝ᵥ P 0 h *ᵥ keys L φ N h₀ (σ h)) N h₀))
  linarith
end After

/-! ### What the ball needs -/

namespace Ball
variable {d : Type*} [Fintype d] [DecidableEq d]

/-- One place, no chance: act `j` pays `S`, the others nought. -/
noncomputable def L (S : ℝ) (j : d) : Life (List (d × ℝ)) d Unit where
  p _ _ _ := 1
  next h a _ := (a, if a = j then S else 0) :: h
  pay _ a _ := if a = j then S else 0
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- It is linear in keys of length 1, one an act, by weights of length `S`. -/
lemma linear (S : ℝ) (j : d) (n h a) : price (L S j) (fun _ _ => 0) n h a = (Pi.single a 1 : d → ℝ) ⬝ᵥ -Pi.single j S := by
  by_cases e : a = j <;> simp [price, L, e, Pi.single_apply]
lemma size (S : ℝ) (j : d) : (-Pi.single j S : d → ℝ) ⬝ᵥ -Pi.single j S = S ^ 2 := by simp [sq]

variable {S : ℝ}

lemma step (j : d) (π n h) : earn (L S j) π (n + 1) h = (if π n h = j then S else 0) + earn (L S j) π n ((π n h, if π n h = j then S else 0) :: h) := by
  simp [earn, L]

lemma most (hS : 0 ≤ S) (j : d) (π) : ∀ n h, earn (L S j) π n h ≤ n * S
  | 0, _ => by simp [earn]
  | n + 1, h => by
    rw [step]; have := most hS j π n ((π n h, if π n h = j then S else 0) :: h)
    push_cast; split_ifs at this ⊢ <;> linarith

lemma told (j : d) : ∀ n h, earn (L S j) (fun _ _ => j) n h = n * S
  | 0, _ => by simp [earn]
  | n + 1, h => by rw [step, told j n]; push_cast; simp; ring

/-- `K` acts not tried yet cost `S` for each try but the last. -/
lemma tries (hS : 0 ≤ S) (π : ℕ → List (d × ℝ) → d) : ∀ (n : ℕ) (K : Finset d) (h), #K ≤ n → S * (#K * (#K - 1) / 2) ≤ ∑ j ∈ K, (n * S - earn (L S j) π n h)
  | 0, K, h, hK => by simp [card_eq_zero.1 (Nat.le_zero.1 hK)]
  | n + 1, K, h, hK => by
    set a := π n h with ha
    -- one try takes `a` off; in every other world it paid nought
    have key : ∀ K' : Finset d, a ∉ K' → #K' ≤ n → S * #K' + S * (#K' * (#K' - 1) / 2) ≤ ∑ j ∈ K', (((n + 1 : ℕ) : ℝ) * S - earn (L S j) π (n + 1) h) := fun K' h1 h2 => by
      have h3 := tries hS π n K' ((a, 0) :: h) h2
      have e : ∀ j ∈ K', (((n + 1 : ℕ) : ℝ) * S - earn (L S j) π (n + 1) h) = S + (n * S - earn (L S j) π n ((a, 0) :: h)) := fun j hj => by
        have : a ≠ j := fun e => h1 (e ▸ hj)
        rw [step, ← ha]; simp only [this, ite_false]; push_cast; ring
      rw [sum_congr rfl e, sum_add_distrib, sum_const, nsmul_eq_mul]; linarith
    have nn : ∀ j, 0 ≤ ((n + 1 : ℕ) : ℝ) * S - earn (L S j) π (n + 1) h := fun j => sub_nonneg.2 (most hS j π _ _)
    rcases K.eq_empty_or_nonempty with rfl | hne
    · simp
    -- drop `a`, or any other if `a` was tried before
    obtain ⟨b, hb, hab⟩ : ∃ b ∈ K, a ∉ K.erase b := by
      by_cases h1 : a ∈ K
      · exact ⟨a, h1, notMem_erase a K⟩
      · obtain ⟨b, hb⟩ := hne; exact ⟨b, hb, fun h => h1 (mem_of_mem_erase h)⟩
    have hc : #(K.erase b) + 1 = #K := card_erase_add_one hb
    have h2 := key (K.erase b) hab (by omega)
    have h3 := add_sum_erase K (fun j => ((n + 1 : ℕ) : ℝ) * S - earn (L S j) π (n + 1) h) hb
    have hc' : (#K : ℝ) = #(K.erase b) + 1 := by exact_mod_cast hc.symm
    rw [← h3, hc']
    linarith [nn b]

/-- **In the ball every agent loses `S (d - 1) / 2` in the mean of `d` worlds**, against being told; no chance, one place, for any length from `d` on. -/
theorem ball_needs [Nonempty d] (hS : 0 ≤ S) (π : ℕ → List (d × ℝ) → d) {N : ℕ} (hN : Fintype.card d ≤ N) :
    S * (Fintype.card d - 1) / 2 ≤ (∑ j, (earn (L S j) (fun _ _ => j) N [] - earn (L S j) π N [])) / Fintype.card d := by
  have h := tries hS π N univ [] hN
  have hd : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  simp only [told]
  rw [le_div_iff₀ hd]; rw [card_univ] at h; linarith

end Ball
end Checks
end Account
end Bamdp

#print axioms Bamdp.Account.Checks.raised_unique
#print axioms Bamdp.Account.Checks.same_key
#print axioms Bamdp.Account.Checks.Trap.every_agent
#print axioms Bamdp.Account.Checks.Trap.sure_told
#print axioms Bamdp.Account.Checks.Trap.no_agent
#print axioms Bamdp.Account.Checks.Trap.filter_told
#print axioms Bamdp.Account.Checks.says_after
#print axioms Bamdp.Account.Checks.Ball.ball_needs
