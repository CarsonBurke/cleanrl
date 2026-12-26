import BamdpLeastMemory

/-!
# Checks on `BamdpLeastMemory`

* `Join`: **the largest of the cuts isn't enough.** At every cut of the life two plans serve all records without loss, and every written memory with two values loses a twelfth at least; three lose nothing. This settles the open point of the header.
* `Blind`: the second half of `cut_exact` is for who reads the record. Where the record isn't seen no written memory of any size gets there.
* `gate_met`: `gate_lots` with records of each draw's own. Records hold the agent's acts, so one list for all can't be met by who does harmless things otherwise.
* `Clock`: the clock of `worlds_enough` is a memory: in one world, without chance, a memory that isn't told the time needs a value for each act.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntilWrongLeast
open Ladder LossyMemory LeastMemory

/-! ### One write for all the cuts -/
namespace Join

/-- A record: a case `i` is shown and gone, then a sign `e`, shown and gone, then a question `q`. -/
inductive Rec | start | shown (i : Fin 3) | gone (i : Fin 3) | sign (i : Fin 3) (e : Bool) | hold (i : Fin 3) (e : Bool) | ask (i : Fin 3) (e q : Bool) | over
deriving DecidableEq
/-- What is seen of it. -/
inductive See | nothing | shown (i : Fin 3) | sign (e : Bool) | ask (q : Bool)

def see : Rec → See
  | .shown i => .shown i
  | .sign _ e => .sign e
  | .ask _ _ q => .ask q
  | _ => .nothing

/-- The right answers; both are where nothing is said. -/
def good (i : Fin 3) (e q a : Bool) : Bool := match e with
  | false => if i = 0 then q || !a else if i = 1 then !q || !a else a == q
  | true => if i = 2 then a == !q else a == q

noncomputable def life : Life Rec Bool (Fin 3 × Bool × Bool) where
  p _ _ _ := 1 / 12
  next h _ o := match h with
    | .start => .shown o.1
    | .shown i => .gone i
    | .gone i => .sign i o.2.1
    | .sign i e => .hold i e
    | .hold i e => .ask i e o.2.2
    | _ => .over
  pay h a _ := match h with
    | .ask i e q => if good i e q a then 1 else 0
    | _ => 0
  nn _ _ _ := by norm_num
  one _ _ := by simp

/-- The records that can come with so many acts left, of six. -/
def On : ℕ → Rec → Prop
  | 6, .start => True | 5, .shown _ => True | 4, .gone _ => True | 3, .sign _ _ => True | 2, .hold _ _ => True | 1, .ask _ _ _ => True
  | _, _ => False

lemma twelfth (c : ℝ) : ∑ _o : Fin 3 × Bool × Bool, (1 / 12 : ℝ) * c = c := by simp

/-- At most 1 is ever earned. -/
lemma best_one : ∀ n y, best life n y ≤ if n = 0 ∨ y = Rec.over then 0 else 1 := by
  classical
  refine best_le (Φ := fun n y => if n = 0 ∨ y = Rec.over then (0 : ℝ) else 1) ⟨fun _ => by simp, fun n h a => ?_⟩
  have key : ∀ o, life.pay h a o + (if n = 0 ∨ life.next h a o = Rec.over then (0 : ℝ) else 1) ≤ if n + 1 = 0 ∨ h = Rec.over then (0 : ℝ) else 1 := fun o => by
    rcases h with _ | _ | _ | _ | _ | _ | _ <;> simp [life] <;> split_ifs <;> norm_num
  have := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (key o) (life.nn h a o)
  rw [show ∑ o, life.p h a o * (if n + 1 = 0 ∨ h = Rec.over then (0 : ℝ) else 1) = _ from twelfth _] at this
  exact sub_nonneg.2 this

/-- What the last answers of an agent are worth. -/
lemma earn_six (π : ℕ → Rec → Bool) : earn life π 6 .start = ∑ i, ∑ e, ∑ q, 1 / 12 * if good i e q (π 0 (.ask i e q)) then 1 else 0 := by
  have h1 : ∀ i e q, earn life π 1 (.ask i e q) = if good i e q (π 0 (.ask i e q)) then 1 else 0 := fun i e q => by
    simp only [earn, add_zero]; exact twelfth _
  have h2 : ∀ i e, earn life π 2 (.hold i e) = ∑ o : Fin 3 × Bool × Bool, 1 / 12 * if good i e o.2.2 (π 0 (.ask i e o.2.2)) then 1 else 0 := fun i e => by
    rw [earn]; refine sum_congr rfl fun o _ => ?_
    rw [show life.next (.hold i e) (π 1 (.hold i e)) o = .ask i e o.2.2 from rfl, h1]; simp [life]
  have h3 : ∀ i e, earn life π 3 (.sign i e) = earn life π 2 (.hold i e) := fun i e => by
    rw [earn]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth _)
    rw [show life.next (.sign i e) (π 2 (.sign i e)) o = .hold i e from rfl]; simp [life]
  have h4 : ∀ i, earn life π 4 (.gone i) = ∑ o : Fin 3 × Bool × Bool, 1 / 12 * earn life π 2 (.hold i o.2.1) := fun i => by
    rw [earn]; refine sum_congr rfl fun o _ => ?_
    rw [show life.next (.gone i) (π 3 (.gone i)) o = .sign i o.2.1 from rfl, h3]; simp [life]
  have h5 : ∀ i, earn life π 5 (.shown i) = earn life π 4 (.gone i) := fun i => by
    rw [earn]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth _)
    rw [show life.next (.shown i) (π 4 (.shown i)) o = .gone i from rfl]; simp [life]
  have h6 : earn life π 6 .start = ∑ o : Fin 3 × Bool × Bool, 1 / 12 * earn life π 4 (.gone o.1) := by
    rw [earn]; refine sum_congr rfl fun o _ => ?_
    rw [show life.next .start (π 5 .start) o = .shown o.1 from rfl, h5]; simp [life]
  rw [h6]
  simp only [h4, h2, Fintype.sum_prod_type, Fintype.sum_bool, Fin.sum_univ_three]
  ring

/-- **Two values lose**, whatever they are, however they are written, and with a clock. -/
theorem two_lose {M : Type*} [Fintype M] (hM : Fintype.card M ≤ 2) {write : ℕ → M → See → Bool → See → M} {act : ℕ → M → See → Bool} {m : ℕ → Rec → M} {π : ℕ → Rec → Bool} (hw : Written life see write act m π) :
    earn life π 6 .start ≤ 1 - 1 / 12 := by
  classical
  have h1 : ∀ i e, m 2 (.hold i e) = write 2 (write 3 (m 4 (.gone i)) .nothing (act 3 (m 4 (.gone i)) .nothing) (.sign e)) (.sign e) (act 2 (write 3 (m 4 (.gone i)) .nothing (act 3 (m 4 (.gone i)) .nothing) (.sign e)) (.sign e)) .nothing := fun i e => by
    have a := hw.writes 3 (.gone i) (π 3 (.gone i)) (0, e, e)
    have b := hw.writes 2 (.sign i e) (π 2 (.sign i e)) (0, e, e)
    rw [hw.acts 3] at a; rw [hw.acts 2] at b
    simp only [life, see] at a b
    rw [b, a]
  have h2 : ∀ i e q, π 0 (.ask i e q) = act 0 (write 1 (m 2 (.hold i e)) .nothing (act 1 (m 2 (.hold i e)) .nothing) (.ask q)) (.ask q) := fun i e q => by
    have a := hw.writes 1 (.hold i e) (π 1 (.hold i e)) (0, e, q)
    rw [hw.acts 1] at a
    simp only [life, see] at a
    rw [hw.acts 0, a]; rfl
  obtain ⟨w, hw'⟩ : ∃ w : M → Bool → M, ∀ i e, m 2 (.hold i e) = w (m 4 (.gone i)) e :=
    ⟨fun μ e => write 2 (write 3 μ .nothing (act 3 μ .nothing) (.sign e)) (.sign e) (act 2 (write 3 μ .nothing (act 3 μ .nothing) (.sign e)) (.sign e)) .nothing, h1⟩
  obtain ⟨r, hr⟩ : ∃ r : M → Bool → Bool, ∀ i e q, π 0 (.ask i e q) = r (w (m 4 (.gone i)) e) q :=
    ⟨fun μ q => act 0 (write 1 μ .nothing (act 1 μ .nothing) (.ask q)) (.ask q), fun i e q => by rw [h2, hw']⟩
  have pig : ∀ a b c : M, a = b ∨ a = c ∨ b = c := fun a b c => by
    by_contra h; push Not at h
    have := card_le_univ ({a, b, c} : Finset M)
    rw [card_eq_three.2 ⟨a, b, c, h.1, h.2.1, h.2.2, rfl⟩] at this; omega
  have miss : ∃ i e q, good i e q (r (w (m 4 (.gone i)) e) q) = false := by
    by_contra h; push Not at h
    simp only [ne_eq, Bool.not_eq_false] at h
    have a := h 0; have b := h 1; have c := h 2
    set x := m 4 (.gone 0); set y := m 4 (.gone 1); set z := m 4 (.gone 2)
    have a1 := a false false; have a3 := a true false; have b2 := b false true; have b3 := b true false
    have c1 := c false false; have c2 := c false true; have c3 := c true false; have c4 := c true true
    simp [good] at a1 a3 b2 b3 c1 c2 c3 c4
    rcases pig x y z with e | e | e
    · rw [← e] at b2
      rcases pig (w x false) (w z false) (w z true) with e' | e' | e'
      · rw [e', c2] at b2; cases b2
      · rw [e', c3] at a1; cases a1
      · rw [e', c3] at c1; cases c1
    · rw [e, c3] at a3; cases a3
    · rw [e, c3] at b3; cases b3
  obtain ⟨i, e, q, h⟩ := miss
  rw [earn_six]
  simp only [hr]
  have h3 : ∀ i' e' q', (1 / 12 * if good i' e' q' (r (w (m 4 (.gone i')) e') q') then (1 : ℝ) else 0) ≤ 1 / 12 * (1 - if i' = i then (if e' = e then (if q' = q then 1 else 0) else 0) else 0) := fun i' e' q' => by
    by_cases h' : i' = i ∧ e' = e ∧ q' = q
    · obtain ⟨rfl, rfl, rfl⟩ := h'; simp [h]
    · have : (if i' = i then (if e' = e then (if q' = q then (1 : ℝ) else 0) else 0) else 0) = 0 := by
        split_ifs with h1 h2 h3 <;> first | rfl | exact absurd ⟨h1, h2, h3⟩ h'
      rw [this]; split_ifs <;> norm_num
  refine (sum_le_sum fun i' _ => sum_le_sum fun e' _ => sum_le_sum fun q' _ => h3 i' e' q').trans (le_of_eq ?_)
  simp only [← mul_sum, sum_sub_distrib, sum_ite_eq', sum_ite_irrel, sum_const_zero, mem_univ, ite_true]
  simp; norm_num

/-- Which of the two last tables serves: `q`, or its contrary. -/
def table (i : Fin 3) (e : Bool) : Fin 3 := if e then (if i = 2 then 1 else 0) else (if i = 1 then 1 else 0)
def tells (t : Fin 3) (q : Bool) : Bool := if t = 0 then q else !q
lemma table_good : ∀ i e q, good i e q (tells (table i e) q) = true := by decide

/-- **Three values lose nothing.** -/
theorem three_do : ∃ (write : ℕ → Fin 3 → See → Bool → See → Fin 3) (act : ℕ → Fin 3 → See → Bool) (m : ℕ → Rec → Fin 3) (π : ℕ → Rec → Bool), Written life see write act m π ∧ earn life π 6 .start = 1 := by
  let act : ℕ → Fin 3 → See → Bool := fun _ μ e => match e with | .ask q => tells μ q | _ => false
  let write : ℕ → Fin 3 → See → Bool → See → Fin 3 := fun _ μ x _ y => match x, y with
    | _, .shown i => i
    | .sign e, .nothing => table μ e
    | .ask _, _ => 0
    | _, _ => μ
  let m : ℕ → Rec → Fin 3 := fun _ h => match h with
    | .shown i => i | .gone i => i | .sign i _ => i | .hold i e => table i e | .ask i e _ => table i e | _ => 0
  refine ⟨write, act, m, fun n h => act n (m (n + 1) h) (see h), ⟨fun _ _ => rfl, fun n h a o => ?_⟩, ?_⟩
  · rcases h with _ | _ | _ | _ | _ | _ | _ <;> rfl
  · rw [earn_six]
    have : ∀ i e q, good i e q (act 0 (m 1 (.ask i e q)) (see (.ask i e q))) = true := table_good
    simp only [this, ite_true]; simp; norm_num

section Plans
variable {s : ℕ → List See → Bool}

lemma f1 {l i e q} (h : good i e q (s 0 (.ask q :: l)) = true) : follow life see s 1 l (.ask i e q) = 1 := by
  simp only [follow, add_zero]
  refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  simp only [life, see, h, ite_true]
lemma f2 {l i e} (h : ∀ q, good i e q (s 0 (.ask q :: .nothing :: l)) = true) : follow life see s 2 l (.hold i e) = 1 := by
  rw [follow]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  change 1 / 12 * (0 + follow life see s 1 (.nothing :: l) (.ask i e o.2.2)) = _; rw [f1 (h _), zero_add]
lemma f3 {l i e} (h : ∀ q, good i e q (s 0 (.ask q :: .nothing :: .sign e :: l)) = true) : follow life see s 3 l (.sign i e) = 1 := by
  rw [follow]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  change 1 / 12 * (0 + follow life see s 2 (.sign e :: l) (.hold i e)) = _; rw [f2 h, zero_add]
lemma f4 {l i} (h : ∀ e q, good i e q (s 0 (.ask q :: .nothing :: .sign e :: .nothing :: l)) = true) : follow life see s 4 l (.gone i) = 1 := by
  rw [follow]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  change 1 / 12 * (0 + follow life see s 3 (.nothing :: l) (.sign i o.2.1)) = _; rw [f3 (h _), zero_add]
lemma f5 {l i} (h : ∀ e q, good i e q (s 0 (.ask q :: .nothing :: .sign e :: .nothing :: .shown i :: l)) = true) : follow life see s 5 l (.shown i) = 1 := by
  rw [follow]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  change 1 / 12 * (0 + follow life see s 4 (.shown i :: l) (.gone i)) = _; rw [f4 h, zero_add]
lemma f6 {l} (h : ∀ i e q, good i e q (s 0 (.ask q :: .nothing :: .sign e :: .nothing :: .shown i :: .nothing :: l)) = true) : follow life see s 6 l .start = 1 := by
  rw [follow]; refine Eq.trans (sum_congr rfl fun o _ => ?_) (twelfth 1)
  change 1 / 12 * (0 + follow life see s 5 (.nothing :: l) (.shown o.1)) = _; rw [f5 (h _), zero_add]
end Plans

/-- At `gone` the first two cases go together: `false` to the first sign, `q` to the second. -/
def group (g e q : Bool) : Bool := if g then (if e then !q else q) else (e && q)
lemma group_good : ∀ i e q, good i e q (group (i == 2) e q) = true := by decide

/-- **Two plans serve every cut**, each cut taken alone: the best there is, 1, is earned from each record that can come, by one of two plans. -/
theorem two_plans (n : ℕ) : ∃ s : Bool → ℕ → List See → Bool, ∀ y, On n y → ∃ μ, follow life see (s μ) n [] y = 1 := by
  have none' : (∀ y, ¬ On n y) → ∃ s : Bool → ℕ → List See → Bool, ∀ y, On n y → ∃ μ, follow life see (s μ) n [] y = 1 := fun h => ⟨fun _ _ _ => false, fun y hy => absurd hy (h y)⟩
  let late : Bool → ℕ → List See → Bool := fun μ _ l => match l with
    | [.ask q, .nothing, .sign e, .nothing, .shown i] => tells (table i e) q
    | [.ask q, .nothing, .sign e, .nothing, .shown i, .nothing] => tells (table i e) q
    | [.ask q, .nothing, .sign e, .nothing] => group μ e q
    | [.ask q, .nothing, .sign e] => group μ e q
    | [.ask q, .nothing] => tells (if μ then 1 else 0) q
    | _ => μ
  match n with
  | 0 => exact none' fun y => by cases y <;> exact id
  | 1 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      rename_i i e q; exact ⟨tells (table i e) q, f1 (table_good i e q)⟩⟩
  | 2 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      rename_i i e; exact ⟨table i e == 1, f2 fun q => (by decide : ∀ i e q, good i e q (tells (if (table i e == 1) = true then 1 else 0) q) = true) i e q⟩⟩
  | 3 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      rename_i i e; exact ⟨i == 2, f3 fun q => group_good i e q⟩⟩
  | 4 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      rename_i i; exact ⟨i == 2, f4 fun e q => group_good i e q⟩⟩
  | 5 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      rename_i i; exact ⟨true, f5 fun e q => table_good i e q⟩⟩
  | 6 => exact ⟨late, fun y hy => by
      cases y <;> try exact absurd hy id
      exact ⟨true, f6 fun i e q => table_good i e q⟩⟩
  | n + 7 => exact none' fun y => by cases y <;> exact id

/-- So no cut alone costs anything: at each record that can come the better of the two plans loses nothing against the best agent. -/
theorem cuts_free (n : ℕ) : ∃ s : Bool → ℕ → List See → Bool, ∀ y, On n y → ∃ μ, best life n y - follow life see (s μ) n [] y ≤ 0 := by
  obtain ⟨s, h⟩ := two_plans n
  refine ⟨s, fun y hy => (h y hy).imp fun μ e => ?_⟩
  rw [e]; have := best_one n y; split_ifs at this <;> linarith

/-- Nobody earns more than 1 from any record, and from the start that is met (`three_do`). -/
theorem best_start : best life 6 .start = 1 := by
  obtain ⟨_, _, _, π, _, h⟩ := three_do
  exact le_antisymm ((best_one 6 .start).trans (by simp)) (h.symm.le.trans (earn_best (L := life) (π := π) (6 : ℕ) (Rec.start : Rec)))
end Join

/-! ### Who reads the record and who sees it -/
namespace Blind

/-- A coin falls, unseen; then it is to be named. -/
noncomputable def life : Life (Option Bool) Bool Bool where
  p _ _ _ := 1 / 2
  next h _ o := some (h.getD o)
  pay h a _ := if h = some a then 1 else 0
  nn _ _ _ := by norm_num
  one _ _ := by norm_num

/-- **`cut_exact`'s two halves apart, by a half of all pay.** With one act left two plans, "heads" and "tails", chosen from the record, lose nothing after any way of coming there. No written memory of any size, with one value or endlessly many, earns more than 1/2: what is seen doesn't show the record. -/
theorem apart : (∃ s : Bool → ℕ → List Unit → Bool, ∀ β : ℕ → Option Bool → Bool, through life β 1 (fun y => univ.sup' univ_nonempty fun μ => follow life (fun _ => ()) (s μ) 1 [] y) 1 none = 1) ∧
    ∀ (M : Type) (write : ℕ → M → Unit → Bool → Unit → M) (act : ℕ → M → Unit → Bool) (m : ℕ → Option Bool → M) (π : ℕ → Option Bool → Bool), Written life (fun _ => ()) write act m π → earn life π 2 none = 1 / 2 := by
  constructor
  · refine ⟨fun μ _ _ => μ, fun β => ?_⟩
    have h : ∀ μ b, follow life (fun _ => ()) (fun _ _ => μ) 1 [] (some b) = if b = μ then 1 else 0 := fun μ b => by
      simp only [follow, life, Fintype.sum_bool, Option.some.injEq]; ring
    have h1 : ∀ b, (univ.sup' univ_nonempty fun μ => follow life (fun _ => ()) (fun _ _ => μ) 1 [] (some b)) = 1 := fun b =>
      le_antisymm (sup'_le _ _ fun μ _ => by rw [h]; split_ifs <;> norm_num) (by
        have := le_sup' (fun μ => follow life (fun _ => ()) (fun _ _ => μ) 1 [] (some b)) (mem_univ b)
        rwa [h, ite_eq_left rfl] at this)
    simp only [through, show ∀ a o, life.next none a o = some o from fun _ _ => rfl, h1]
    simp [life]
  · intro M write act m π hw
    have h : ∀ o, π 0 (some o) = π 0 (some true) := fun o => by
      have a := hw.writes 1 none true o
      have b := hw.writes 1 none true true
      rw [show life.next none true o = some o from rfl] at a
      rw [show life.next none true true = some true from rfl] at b
      rw [hw.acts 0, hw.acts 0, a, b]
    simp only [earn, Fintype.sum_bool, show ∀ a o, life.next none a o = some o from fun _ _ => rfl, add_zero]
    rw [h false]
    simp only [life, Option.some.injEq]
    cases π 0 (some true) <;> simp <;> norm_num
end Blind

/-! ### Records of each draw's own -/

section Gate
variable {H A O M E Ω : Type*} [Fintype O] {L : Life H A O} {see : H → E} {n : ℕ} {ε p ℓ : ℝ} [Fintype A] [Nonempty A]

/-- **`gate_lots` with the records chosen after the lot**: only how many there are is common to all. A record holds the agent's own acts, so who does harmless things in another way comes to other records with the same tale. -/
theorem gate_met [Fintype Ω] {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (hν1 : ∑ ω, ν ω = 1) [Fintype M] {write : Ω → ℕ → M → E → A → E → M} {act : Ω → ℕ → M → E → A} {m : Ω → ℕ → H → M} {π : Ω → ℕ → H → A} (hw : ∀ ω, Written L see (write ω) (act ω) (m ω) (π ω)) {T : Ω → Finset H} {t r k : ℕ} {h₀ : H} (hp : 0 ≤ p) (hε : 0 ≤ ε)
    (many : ∀ ω, t ≤ #(T ω)) (plans : ∀ ω (s : ℕ → List E → A), #{y ∈ T ω | best L n y - follow L see s n [] y < ε} ≤ r) (pass : ∀ ω, ℓ ≤ best L (n + k) h₀ - earn L (π ω) (n + k) h₀ ∨ ∀ y ∈ T ω, p ≤ chance L (π ω) n y k h₀) :
    min ℓ (p * ε * (t - r * Fintype.card M)) ≤ best L (n + k) h₀ - ∑ ω, ν ω * earn L (π ω) (n + k) h₀ := by
  have h1 := sum_le_sum fun ω (_ : ω ∈ univ) => mul_le_mul_of_nonneg_left ((min_le_min_left ℓ (mul_le_mul_of_nonneg_left (sub_le_sub_right (Nat.cast_le.2 (many ω)) _) (mul_nonneg hp hε))).trans (gate (hw ω) hp hε (plans ω) (pass ω))) (hν ω)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hν1, one_mul] at h1
  simpa [mul_sub] using h1
end Gate

/-! ### The clock -/
namespace Clock
open UntilWrong (Step tot tot_cons tot_nil)
open NoChance (Body)

/-- To wait pays 1/2, to take it pays 1 and ends it. One world, no chance, nothing to learn. -/
noncomputable def purse : Body Bool Bool where
  pay x a := if x then 0 else if a then 1 else 1 / 2
  next x a := x || a

/-- Who can count takes it with the last act. -/
theorem told_time (N : ℕ) : purse.earns (fun R _ => R.length == N) false (N + 1) = (N + 1 : ℕ) / 2 + 1 / 2 := by
  have h : ∀ n ≤ N, (purse.life (fun R _ => R.length == N) false n).1.length = n ∧ (purse.life (fun R _ => R.length == N) false n).2 = false ∧ tot Step.r (purse.life (fun R _ => R.length == N) false n).1 = n / 2 := fun n => by
    induction n with
    | zero => intro _; simp [Body.life]
    | succ n ih =>
      intro hn
      obtain ⟨a, b, c⟩ := ih (by omega)
      have d : (n == N) = false := by simp; omega
      simp only [Body.life, List.length_cons, a, b, d, tot_cons, c]
      refine ⟨trivial, rfl, ?_⟩
      simp [Body.step, purse]; ring
  obtain ⟨a, b, c⟩ := h N le_rfl
  simp only [Body.earns, Body.life, tot_cons, a, b, c, beq_self_eq_true]
  simp [Body.step, purse]; ring

/-- **Without a clock fewer values than acts lose**: a half, in a single world that is known from the start. `worlds_enough` gives one value here, and the time. -/
theorem untold {M : Type*} [Fintype M] (upd : M → Step Bool Bool → M) (m₀ : M) (act : M → Bool → Bool) {N : ℕ} (hN : Fintype.card M < N) : purse.earns (fun R => act (keep upd m₀ R)) false N ≤ N / 2 := by
  classical
  let s : ℕ → M := fun t => (fun μ => upd μ (purse.step false false))^[t] m₀
  have ss : ∀ t, s (t + 1) = upd (s t) (purse.step false false) := fun t => Function.iterate_succ_apply' _ _ _
  -- who hasn't taken it within so many acts as there are values never does
  have loop : (∀ t < Fintype.card M, act (s t) false = false) → ∀ t, act (s t) false = false := fun h => by
    obtain ⟨i, hi, j, hj, hij, e⟩ := exists_ne_map_eq_of_card_lt_of_maps_to (s := range (Fintype.card M + 1)) (t := (univ : Finset M)) (by simp) (f := s) fun _ _ => mem_univ _
    wlog hlt : i < j generalizing i j
    · exact this j hj i hi hij.symm e.symm (by omega)
    have hj' := mem_range.1 hj
    have per : ∀ d, s (i + d) = s (j + d) := fun d => by
      induction d with
      | zero => exact e
      | succ d ih => rw [← add_assoc, ← add_assoc, ss, ss, ih]
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
      by_cases ht : t < Fintype.card M
      · exact h t ht
      · have := per (t - j)
        rw [show j + (t - j) = t by omega] at this
        rw [← this]; exact ih _ (by omega)
  have key : ∀ n, ((purse.life (fun R => act (keep upd m₀ R)) false n).2 = false ∧ keep upd m₀ (purse.life (fun R => act (keep upd m₀ R)) false n).1 = s n ∧ tot Step.r (purse.life (fun R => act (keep upd m₀ R)) false n).1 = n / 2 ∧ ∀ t < n, act (s t) false = false) ∨
      ((purse.life (fun R => act (keep upd m₀ R)) false n).2 = true ∧ ∃ t < n, act (s t) false = true ∧ (∀ t' < t, act (s t') false = false) ∧ tot Step.r (purse.life (fun R => act (keep upd m₀ R)) false n).1 = t / 2 + 1) := fun n => by
    induction n with
    | zero => left; exact ⟨rfl, rfl, by simp [Body.life], fun t ht => absurd ht (by omega)⟩
    | succ n ih =>
      rcases ih with ⟨a, b, c, d⟩ | ⟨a, t, ht, b, c, d⟩
      · simp only [Body.life, a, b, tot_cons, c, keep]
        cases ha : act (s n) false
        · left
          refine ⟨rfl, (ss n).symm, ?_, fun t ht => ?_⟩
          · simp [Body.step, purse]; ring
          · rcases Nat.lt_succ_iff_lt_or_eq.1 ht with h | rfl
            exacts [d t h, ha]
        · right
          refine ⟨rfl, n, by omega, ha, d, ?_⟩
          simp [Body.step, purse]; ring
      · right
        simp only [Body.life, a, tot_cons, d]
        exact ⟨rfl, t, by omega, b, c, by simp [Body.step, purse]⟩
  rcases key N with ⟨-, -, c, -⟩ | ⟨-, t, -, b, c, d⟩
  · exact c.le
  · have ht : t < Fintype.card M := by
      by_contra h
      rw [loop (fun t' h' => c t' (by omega)) t] at b; cases b
    rw [Body.earns, d]
    have : (t : ℝ) + 2 ≤ N := by exact_mod_cast (by omega : t + 2 ≤ N)
    linarith
end Clock
end UntilWrongLeast
end Bamdp

#print axioms Bamdp.UntilWrongLeast.Join.two_lose
#print axioms Bamdp.UntilWrongLeast.Join.three_do
#print axioms Bamdp.UntilWrongLeast.Join.two_plans
#print axioms Bamdp.UntilWrongLeast.Join.cuts_free
#print axioms Bamdp.UntilWrongLeast.Join.best_start
#print axioms Bamdp.UntilWrongLeast.Blind.apart
#print axioms Bamdp.UntilWrongLeast.gate_met
#print axioms Bamdp.UntilWrongLeast.Clock.told_time
#print axioms Bamdp.UntilWrongLeast.Clock.untold
