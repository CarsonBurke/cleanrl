import Mathlib.Tactic

/-!
# A five-transition score for every three-state positive chain

The observed block starts at i. The loss reads only its state word, the deterministic
reward of each visited state and the prediction at i. It has no transition-matrix
argument. In conditional expectation it gives the true squared value error up to
one common positive multiplier and a term independent of the prediction.

The three weights are entries of the adjugate, multiplied by the chance of a
fixed three-edge tour. Insert a cycle into the tour and append a path to make
each monomial an ordinary observed prefix. The realized weights can be negative.
-/

open Finset
namespace TourScore
noncomputable section

abbrev State := Fin 3
abbrev Path := List State
abbrev Kernel := State → State → ℝ

structure Law (P : Kernel) : Prop where
  pos : ∀ i j, 0 < P i j
  total : ∀ i, ∑ j, P i j = 1

/-- Unnormalized expectation as a linear map on observed paths. -/
def read (P : Kernel) (i : State) : ℕ → (Path → ℝ) → ℝ
  | 0, f => f []
  | n+1, f => ∑ j, P i j * read P j n (fun t => f (j::t))

def hit : Path → Path → ℝ
  | [], _ => 1
  | _::_, [] => 0
  | i::p, j::x => if i = j then hit p x else 0

def weight (P : Kernel) (i : State) : Path → ℝ
  | [] => 1
  | j::p => P i j * weight P j p

variable (P : Kernel)

lemma read_const (hp : Law P) (n : ℕ) (i : State) (a : ℝ) :
    read P i n (fun _ => a) = a := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    simp only [read, ih, ← sum_mul, hp.total, one_mul]

lemma read_add (n : ℕ) (i : State) (f g : Path → ℝ) :
    read P i n (fun w => f w + g w) = read P i n f + read P i n g := by
  induction n generalizing i f g with
  | zero => rfl
  | succ n ih =>
    rw [read, read, read, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    rw [ih j (fun w => f (j::w)) (fun w => g (j::w)), mul_add]

lemma read_sub (n : ℕ) (i : State) (f g : Path → ℝ) :
    read P i n (fun w => f w - g w) = read P i n f - read P i n g := by
  induction n generalizing i f g with
  | zero => rfl
  | succ n ih =>
    rw [read, read, read, ← sum_sub_distrib]
    refine sum_congr rfl fun j _ => ?_
    rw [ih j (fun w => f (j::w)) (fun w => g (j::w)), mul_sub]

lemma read_mul (n : ℕ) (i : State) (a : ℝ) (f : Path → ℝ) :
    read P i n (fun w => a * f w) = a * read P i n f := by
  induction n generalizing i f with
  | zero => rfl
  | succ n ih =>
    rw [read, read, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [ih j (fun w => f (j::w))]
    ring

theorem read_hit (hp : Law P) (n : ℕ) (i : State) (p : Path) (hlen : p.length ≤ n) :
    read P i n (hit p) = weight P i p := by
  induction p generalizing n i with
  | nil => exact read_const P hp n i 1
  | cons j p ih =>
    cases n with
    | zero => simp at hlen
    | succ n =>
      rw [read, sum_eq_single j]
      · simp only [hit, ite_true, weight]
        rw [ih n j (by simpa using hlen)]
      · intro k _ hk
        simp [hit, Ne.symm hk, read_const P hp]
      · simp

variable (γ : ℝ) (i j k : State)

/-- A word in these formulas lists states *after* the initial one.
A₀₀ is the two diagonal contributions and the two-cycle. -/
def a0 (f : Path → ℝ) :=
  f [j,k,i] - γ * f [j,j,k,i] - γ * f [j,k,k,i] +
    γ^2 * f [j,j,k,k,i] - γ^2 * f [j,k,j,k,i]

def a1 (f : Path → ℝ) :=
  γ * f [j,k,i,j] - γ^2 * f [j,k,k,i,j] + γ^2 * f [j,k,i,k,j]

def a2 (f : Path → ℝ) :=
  γ * f [j,k,i,k] - γ^2 * f [j,j,k,i,k] + γ^2 * f [j,k,i,j,k]

/-- A local block score. The known scalar γ is supplied by the evaluation law. -/
def block (r : State → ℝ) (v : ℝ) (x : Path) : ℝ :=
  ((1-γ)*v^2/2 - v*r i) * a0 γ i j k (fun w => hit w x) +
  ((1-γ)*v^2/2 - v*r j) * a1 γ i j k (fun w => hit w x) +
  ((1-γ)*v^2/2 - v*r k) * a2 γ i j k (fun w => hit w x)

def tour := P i j * P j k * P k i

def m0 := (1-γ*P j j) * (1-γ*P k k) - γ^2 * P j k * P k j
def m1 := γ*P i j*(1-γ*P k k) + γ^2 * P i k * P k j
def m2 := γ*P i k*(1-γ*P j j) + γ^2 * P i j * P j k

def detA :=
  (1-γ*P i i) * m0 P γ j k - γ*P j i * m1 P γ i j k - γ*P k i * m2 P γ i j k

lemma coefficients (hp : Law P) :
    read P i 5 (fun x => a0 γ i j k (fun w => hit w x)) = tour P i j k * m0 P γ j k ∧
    read P i 5 (fun x => a1 γ i j k (fun w => hit w x)) = tour P i j k * m1 P γ i j k ∧
    read P i 5 (fun x => a2 γ i j k (fun w => hit w x)) = tour P i j k * m2 P γ i j k := by
  have hh (p : Path) (h : p.length ≤ 5) : read P i 5 (hit p) = weight P i p := read_hit P hp 5 i p h
  simp only [a0, a1, a2, read_sub, read_add, read_mul]
  simp (disch := simp) only [hh]
  simp only [tour, m0, m1, m2, weight]
  exact ⟨by ring, by ring, by ring⟩

/-- Only observed rewards are needed. Every contributing word starts in i
and visits j and k before its last transition. -/
theorem observed (r r' : State → ℝ) (v : ℝ) (x : Path)
    (h : ∀ l ∈ i :: x, r l = r' l) :
    block γ i j k r v x = block γ i j k r' v x := by
  have first : r i = r' i := h i (by simp)
  have zero (p : Path) (l : State) (hl : l ∈ p) (hx : l ∉ x) : hit p x = 0 := by
    clear h first
    induction p generalizing x with
    | nil => simp at hl
    | cons a p ih =>
      cases x with
      | nil => rfl
      | cons b x =>
        simp only [hit]
        split_ifs with hab
        · subst b
          simp only [List.mem_cons, not_or] at hx
          exact ih x (by simpa [hx.1] using hl) hx.2
        · rfl
  unfold block
  rw [first]
  congr 1
  · congr 1
    by_cases hj : j ∈ x
    · rw [h j (by simp [hj])]
    · simp [a1, zero [j,k,i,j] j (by simp) hj, zero [j,k,k,i,j] j (by simp) hj,
          zero [j,k,i,k,j] j (by simp) hj]
  · by_cases hk : k ∈ x
    · rw [h k (by simp [hk])]
    · simp [a2, zero [j,k,i,k] k (by simp) hk, zero [j,j,k,i,k] k (by simp) hk,
          zero [j,k,i,j,k] k (by simp) hk]

def Value (P : Kernel) (γ : ℝ) (r V : State → ℝ) : Prop :=
  ∀ a, r a = V a - γ * ∑ b, P a b * V b

def Cyclic (i j k : State) : Prop :=
  ∀ f : State → ℝ, ∑ l, f l = f i + f j + f k

theorem adj_row (order : Cyclic i j k) (r V : State → ℝ) (hv : Value P γ r V) :
    m0 P γ j k * r i + m1 P γ i j k * r j + m2 P γ i j k * r k =
    detA P γ i j k * V i := by
  rw [hv i, hv j, hv k, order, order, order]
  unfold detA m0 m1 m2
  ring

theorem det_sum (hp : Law P) (order : Cyclic i j k) :
    detA P γ i j k =
      (1-γ) * (m0 P γ j k + m1 P γ i j k + m2 P γ i j k) := by
  have h : Value P γ (fun _ => 1-γ) (fun _ => 1) := by
    intro a
    simp [hp.total]
  have he := adj_row P γ i j k order _ _ h
  linarith

theorem det_pos (hp : Law P) (order : Cyclic i j k) (hg : 0 < γ) (hg' : γ < 1) :
    0 < detA P γ i j k := by
  have H (s : State) : P s i + P s j + P s k = 1 := by
    rw [← order (P s)]
    exact hp.total s
  have Hj : 1 - γ * P j j = 1 - γ + γ * P j i + γ * P j k := by
    linear_combination -γ * H j
  have Hk : 1 - γ * P k k = 1 - γ + γ * P k i + γ * P k j := by
    linear_combination -γ * H k
  have a := hp.pos j i
  have b := hp.pos k i
  have c := hp.pos j k
  have d := hp.pos k j
  have e := hp.pos i j
  have f := hp.pos i k
  have g := sub_pos.mpr hg'
  have h0 : 0 < m0 P γ j k := by
    unfold m0
    rw [Hj, Hk]
    have heq : ∀ x y u v : ℝ, (x+u)*(y+v)-u*v=x*y+x*v+y*u := by intros; ring
    rw [show γ^2 * P j k * P k j = (γ * P j k) * (γ * P k j) by ring, heq]
    positivity
  rw [det_sum P γ i j k hp order]
  unfold m1 m2
  rw [Hj, Hk]
  positivity

theorem conditional (hp : Law P) (order : Cyclic i j k) (r V : State → ℝ)
    (hv : Value P γ r V) (v : ℝ) :
    read P i 5 (block γ i j k r v) =
      tour P i j k * detA P γ i j k * ((v-V i)^2-(V i)^2) / 2 := by
  obtain ⟨h₀,h₁,h₂⟩ := coefficients P γ i j k hp
  unfold block
  simp only [read_add, read_mul]
  rw [h₀,h₁,h₂]
  have hadj := adj_row P γ i j k order r V hv
  have hdet := det_sum P γ i j k hp order
  linear_combination -(tour P i j k * v)*hadj - (tour P i j k * v^2/2)*hdet

def multiplier := tour P 0 1 2 * detA P γ 0 1 2

theorem cyclic_base : Cyclic 0 1 2 := by
  intro f
  rw [Fin.sum_univ_three]

theorem cyclic_one : Cyclic 1 2 0 := by
  intro f
  rw [cyclic_base f]
  ring

theorem cyclic_two : Cyclic 2 0 1 := by
  intro f
  rw [cyclic_base f]
  ring

theorem rotate : tour P j k i * detA P γ j k i = tour P i j k * detA P γ i j k := by
  unfold tour detA m0 m1 m2
  ring

/-- The score has no dependence on P, the discounted value or an independently
sampled continuation. Only its performance is a function of P. -/
def issued (γ : ℝ) (i : State) (r : State → ℝ) (v : ℝ) :=
   block γ i (i+1) (i+2) r v

theorem multiplier_pos (hp : Law P) (hg : 0 < γ) (hg' : γ < 1) :
    0 < multiplier P γ := by
  have h := det_pos P γ 0 1 2 hp cyclic_base hg hg'
  have h₀ := hp.pos 0 1
  have h₁ := hp.pos 1 2
  have h₂ := hp.pos 2 0
  unfold multiplier tour
  positivity

/-- Exact conditional price, with a common multiplier at all three starts. -/
theorem common (hp : Law P) (r V : State → ℝ) (hv : Value P γ r V) (v : ℝ) :
    read P i 5 (issued γ i r v) =
      multiplier P γ * ((v-V i)^2-(V i)^2) / 2 := by
  fin_cases i
  · exact conditional P γ 0 1 2 hp cyclic_base r V hv v
  · have h := conditional P γ 1 2 0 hp cyclic_one r V hv v
    rw [rotate P γ 0 1 2] at h
    exact h
  · have h := conditional P γ 2 0 1 hp cyclic_two r V hv v
    rw [rotate P γ 1 2 0, rotate P γ 0 1 2] at h
    exact h

/-- Applies also when the reported answers must share a compressed representation.
The starting weights can be any distribution. -/
theorem price (hp : Law P) (hg : 0 < γ) (hg' : γ < 1)
    (r V : State → ℝ) (hv : Value P γ r V) (report μ : State → ℝ) :
    0 < multiplier P γ ∧
    ∑ s, μ s * (read P s 5 (issued γ s r (report s)) - read P s 5 (issued γ s r (V s))) =
      multiplier P γ * ∑ s, μ s * ((report s - V s)^2 / 2) := by
  refine ⟨multiplier_pos P γ hp hg hg', ?_⟩
  rw [mul_sum]
  refine sum_congr rfl fun s _ => ?_
  rw [common P γ s hp r V hv, common P γ s hp r V hv]
  ring

/-- The word (0,1,1,2,0,1) with zero rewards actually gives negative curvature.
Here the list omits the already known initial zero. -/
theorem signed (hg : 0 < γ) (hg' : γ < 1) :
    issued γ 0 (fun _ => 0) 1 [1,1,2,0,1] < 0 := by
  change block γ 0 1 2 (fun _ => 0) 1 [1,1,2,0,1] < 0
  norm_num [block, a0, a1, a2, hit]
  nlinarith

end
end TourScore

#print axioms TourScore.read_hit
#print axioms TourScore.coefficients
#print axioms TourScore.observed
#print axioms TourScore.adj_row
#print axioms TourScore.det_pos
#print axioms TourScore.conditional
#print axioms TourScore.multiplier_pos
#print axioms TourScore.common
#print axioms TourScore.price
#print axioms TourScore.signed
