import BamdpLatent

/-!
# Does one state with one write supply the second half?

* `loss_split`, `start_decides`: if a life earns what it claims, what it loses is what its **first claim** is too low, exactly. It is optimal exactly if that claim isn't below the best.
* `rest_point`: a world of one unknown, that shows only at the `D + 1`-th try. The latent holds all there is to know (`latent_enough`). Every error under the own act is 0, whatever comes, at every memory, not only the lived ones. No other act has a foreseeable gain at any memory but those with exactly `D` tries in vain. The life earns 0, and what is lost has no bound.
* `other_point`: in every world other claims meet the lived half too, and lose nothing. The lived half doesn't choose between them.
* `silent`: on the own way of `rest_point` the act that would show it is never taken, so no likeness to a lived act can speak for it.
* `covered`: what is enough. Every act on the best way is like one that was lived, or claimed high enough from the start.
* `informed`: claims of what one who knew the world would earn have the second half for nothing, and lose by the first.
-/

open Finset
namespace Bamdp
namespace PrincipleChecks
open Latent

section General
variable {A O C : Type*} [Fintype O] [Fintype A] [Nonempty A] {L : Life A O} {F : ℕ → List (A × O) → ℝ} {π σ : ℕ → List (A × O) → A}

theorem loss_split (h0 : ∀ h, F 0 h = 0) (n : ℕ) (h : List (A × O)) : L.best n h - L.pay π n h = (L.best n h - F n h) - L.along π (fun n h => L.write F n h (π n h)) n h := by
  rw [root (L := L) h0 π n h]; ring

/-- **The whole second half is one number, there before the first act.** -/
theorem start_decides (h0 : ∀ h, F 0 h = 0) (n : ℕ) (h : List (A × O)) (own : L.along π (fun n h => L.write F n h (π n h)) n h = 0) : L.pay π n h = L.best n h ↔ L.best n h ≤ F n h := by
  have h1 := loss_split (L := L) (π := π) h0 n h
  have h2 := pay_le_best (L := L) π n h
  rw [own, sub_zero] at h1
  constructor <;> intro h3
  · linarith
  · exact le_antisymm h2 (by linarith)

theorem other_point (L : Life A O) : ∃ (F : ℕ → List (A × O) → ℝ) (π : ℕ → List (A × O) → A), (∀ h, F 0 h = 0) ∧ (∀ n h, L.write F n h (π n h) = 0) ∧ ∀ n, L.pay π n = L.best n := by
  obtain ⟨σ, hσ⟩ := best_policy L
  exact ⟨L.best, σ, fun _ => rfl, fun n h => by rw [Life.write, ← hσ, ← hσ]; exact sub_self _, hσ⟩

/-- The memories that a life of `N` acts by `π` can come to, with the acts left. -/
inductive On (L : Life A O) (π : ℕ → List (A × O) → A) (N : ℕ) : ℕ → List (A × O) → Prop
  | start : On L π N N []
  | step {n h} (o : O) : On L π N (n + 1) h → L.q h (π n h) o ≠ 0 → On L π N n ((π n h, o) :: h)

omit [Fintype A] [Nonempty A] in
lemma along_on {N : ℕ} {x : ℕ → List (A × O) → ℝ} {e : ℝ} (hx : ∀ n h, On L π N (n + 1) h → x n h ≤ e) : ∀ n h, On L π N n h → L.along π x n h ≤ n * e
  | 0, h, _ => by simp [Life.along]
  | n + 1, h, hh => by
    have h1 : ∑ o, L.q h (π n h) o * L.along π x n ((π n h, o) :: h) ≤ ∑ o, L.q h (π n h) o * (n * e) := sum_le_sum fun o _ => by
      by_cases hq : L.q h (π n h) o = 0
      · rw [hq, zero_mul, zero_mul]
      · exact mul_le_mul_of_nonneg_left (along_on hx n _ (hh.step o hq)) (L.pos _ _ _)
    rw [← sum_mul, L.one, one_mul] at h1
    rw [Life.along]; push_cast; linarith [hx n h hh]

/-- **What is enough.** `κ` says which acts at which moments the latent takes for alike; the mean corrections of like ones differ by at most `ε`. The life earns what it claims. Every act on a best way is like one that was lived where nothing could be foreseen, or its claim was high enough anyway. Then at most `ε` an act is lost. -/
theorem covered {κ : ℕ → List (A × O) → A → C} {ε : ℝ} (hε : 0 ≤ ε) (h0 : ∀ h, F 0 h = 0) (N : ℕ) (own : L.along π (fun n h => L.write F n h (π n h)) N [] = 0) (hσ : ∀ n, L.pay σ n = L.best n)
    (like : ∀ n h a n' h' a', κ n h a = κ n' h' a' → L.write F n h a ≤ L.write F n' h' a' + ε)
    (cover : ∀ n h, On L σ N (n + 1) h → (∃ n' h', On L π N (n' + 1) h' ∧ L.write F n' h' (π n' h') = 0 ∧ κ n h (σ n h) = κ n' h' (π n' h')) ∨ L.write F n h (σ n h) ≤ 0) : L.best N [] - L.pay π N [] ≤ N * ε := by
  have h1 := two_lives (L := L) h0 σ π N []
  rw [own, hσ, sub_zero] at h1
  rw [h1]
  refine along_on (fun n h hh => ?_) N [] .start
  rcases cover n h hh with ⟨n', h', _, hw, hk⟩ | hw
  · have := like _ _ _ _ _ _ hk; rwa [hw, zero_add] at this
  · exact hw.trans hε
end General

/-! ### The world -/

/-- Has the good way shown itself? -/
def good (h : List (Bool × Bool)) : Bool := h.any Prod.snd
/-- How often the unknown act was tried. -/
def tries (h : List (Bool × Bool)) : ℕ := h.countP Prod.fst

/-- Act `false` pays 0 and shows nothing. Act `true` costs 1; with chance `p` it is a good one, which shows at its `D + 1`-th try, and from then on it pays `G`. -/
noncomputable def way (D : ℕ) (p G : ℝ) (hp : 0 ≤ p) (hp1 : p ≤ 1) : Life Bool Bool where
  q h a o :=
    let u : ℝ := if a then (if good h then 1 else if tries h = D then p else 0) else 0
    if o then u else 1 - u
  r _ a o := if a then (if o then G else -1) else 0
  pos h a o := by dsimp only; split_ifs <;> linarith
  one h a := by simp

variable {D : ℕ} {p G : ℝ} {hp : 0 ≤ p} {hp1 : p ≤ 1}

/-- The learner: leaves the unknown act alone till it has shown to be good. -/
def stay (_ : ℕ) (h : List (Bool × Bool)) : Bool := good h

@[simp] lemma good_cons (a o : Bool) (h) : good ((a, o) :: h) = (o || good h) := rfl
@[simp] lemma tries_cons (a o : Bool) (h) : tries ((a, o) :: h) = tries h + if a then 1 else 0 := by cases a <;> simp [tries]

lemma next_way (h : List (Bool × Bool)) (a : Bool) (F : List (Bool × Bool) → ℝ) : (way D p G hp hp1).next h a F =
    if a then (if good h then G + F ((true, true) :: h) else if tries h = D then p * (G + F ((true, true) :: h)) + (1 - p) * (-1 + F ((true, false) :: h)) else -1 + F ((true, false) :: h)) else F ((false, false) :: h) := by
  cases a <;> cases hg : good h <;> by_cases ht : tries h = D <;> simp [Life.next, way, hg, ht]

lemma pay_stay (n : ℕ) : ∀ h, (way D p G hp hp1).pay stay n h = if good h then n * G else 0 := by
  induction n with
  | zero => intro h; simp [Life.pay]
  | succ n ih => intro h; cases hg : good h <;> rw [Life.pay, next_way] <;> simp [ih, stay, hg]; ring

/-- The one who tries the act `D + 1` times and goes by what it showed. -/
def dare (D : ℕ) (_ : ℕ) (h : List (Bool × Bool)) : Bool := good h || decide (tries h ≤ D)

lemma dare_good (n : ℕ) : ∀ h, good h = true → (way D p G hp hp1).pay (dare D) n h = n * G := by
  induction n with
  | zero => intro h _; simp [Life.pay]
  | succ n ih => intro h hg; rw [Life.pay, next_way, ih _ (by simp)]; simp [dare, hg]; ring

lemma dare_bad (n : ℕ) : ∀ h, good h = false → D < tries h → (way D p G hp hp1).pay (dare D) n h = 0 := by
  induction n with
  | zero => intro h _ _; simp [Life.pay]
  | succ n ih =>
    intro h hg ht
    have e : dare D n h = false := by simp [dare, hg, ht]
    rw [Life.pay, next_way, e, ih ((false, false) :: h) (by simp [hg]) (by simpa using ht)]; simp

lemma dare_pays (n : ℕ) : ∀ j h, good h = false → tries h + j = D → (way D p G hp hp1).pay (dare D) (n + 1 + j) h = p * ((n + 1) * G) - (1 - p) - j := fun j => by
  induction j with
  | zero =>
    intro h hg ht
    have ht : tries h = D := ht
    have e : dare D n h = true := by simp [dare, ht]
    have b := dare_bad (D := D) (p := p) (G := G) (hp := hp) (hp1 := hp1) n ((true, false) :: h) (by simp [hg]) (by simp [ht])
    have g := dare_good (D := D) (p := p) (G := G) (hp := hp) (hp1 := hp1) n ((true, true) :: h) (by simp)
    rw [add_zero, Life.pay, next_way, e, b, g]; simp [hg, ht]; ring
  | succ j ih =>
    intro h hg ht
    have e : dare D (n + 1 + j) h = true := by simp [dare]; right; omega
    have b := ih ((true, false) :: h) (by simp [hg]) (by simp; omega)
    have hne : tries h ≠ D := by omega
    change (way D p G hp hp1).pay (dare D) (n + 1 + j + 1) h = _
    rw [Life.pay, next_way, e, b]; simp [hg, hne]; ring

/-- **The strongest counterexample here.** -/
theorem rest_point (D : ℕ) {p G : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (hG : 0 ≤ G) :
    let L := way D p G hp hp1
    let F := L.pay stay
    (∀ n h o, L.q h (stay n h) o ≠ 0 → L.r h (stay n h) o + F n ((stay n h, o) :: h) - F (n + 1) h = 0) ∧
    (∀ n h, good h = true ∨ tries h ≠ D → ∀ a, L.write F n h a ≤ 0) ∧
    ∀ n, L.pay stay (n + 1 + D) [] = 0 ∧ p * ((n + 1) * G) - (1 - p) - D ≤ L.best (n + 1 + D) [] := by
  intro L F
  refine ⟨fun n h o hq => ?_, fun n h ht a => ?_, fun n => ⟨by rw [pay_stay]; simp [good], ?_⟩⟩
  · simp only [F, L, pay_stay]
    cases hg : good h <;> cases o <;> simp [L, way, stay, hg] at hq ⊢
    ring
  · have hn : (0:ℝ) ≤ n * G := by positivity
    simp only [Life.write, F, L, next_way, pay_stay]
    cases hg : good h <;> cases a
    · simp [hg]
    · have ht : tries h ≠ D := by simpa [hg] using ht
      simp [hg, ht]
    · simp [hg]; linarith
    · simp [hg]; linarith
  · rw [← dare_pays (D := D) (G := G) (hp := hp) (hp1 := hp1) n D [] rfl (by simp [tries])]
    exact pay_le_best _ _ _

/-- On its way the unknown act is never taken, in whichever world. -/
theorem silent (N : ℕ) : ∀ n h, On (way D p G hp hp1) stay N n h → good h = false ∧ tries h = 0 ∧ stay n h = false := by
  have key : ∀ n h, On (way D p G hp hp1) stay N n h → good h = false ∧ tries h = 0 := fun n h hh => by
    induction hh with
    | start => exact ⟨rfl, rfl⟩
    | step o hh hq ih =>
      obtain ⟨h1, h2⟩ := ih
      cases o
      · simp [stay, h1, h2]
      · simp [way, stay, h1] at hq
  exact fun n h hh => ⟨(key n h hh).1, (key n h hh).2, (key n h hh).1⟩

/-- Whether it showed, and how often it was tried, is all there is to know: such a latent is enough for exact claims of every act. -/
theorem latent_enough : ∃ Q, Agrees (way D p G hp hp1) (fun h => (good h, tries h)) Q := by
  have key : ∀ (F : List (Bool × Bool) → ℝ), (∀ h h', (good h, tries h) = (good h', tries h') → F h = F h') → ∀ a h h', (good h, tries h) = (good h', tries h') → (way D p G hp hp1).next h a F = (way D p G hp hp1).next h' a F := fun F hF a h h' e => by
    obtain ⟨e1, e2⟩ := Prod.mk.inj e
    refine sum_congr rfl fun o _ => ?_
    rw [hF ((a, o) :: h) ((a, o) :: h') (by simp [e1, e2])]
    simp only [way, e1, e2]
  refine (enough_iff _).2 fun n => ?_
  have b : ∀ n h h', (good h, tries h) = (good h', tries h') → (way D p G hp hp1).best n h = (way D p G hp hp1).best n h' := fun n => by
    induction n with
    | zero => exact fun _ _ _ => rfl
    | succ n ih => exact fun h h' e => sup'_congr _ rfl fun a _ => key _ ih a h h' e
  exact key _ (b n)

/-! ### Claims of what one who knew would earn -/

/-- Act `true` finds out, for nothing. Act `false` pays .9 to one who hasn't, 1 to one who has. (What pays 1 is one of several doors, and a wrong one costs much.) The claim `n`, what one who knows earns in `n` acts, leaves no act a foreseeable gain. The act best by it never finds out: a tenth of an act is lost each time. -/
theorem informed : ∃ L : Life Bool Unit, (∀ n h a, L.write (fun n _ => (n:ℝ)) n h a ≤ 0) ∧ (∀ n h, L.next h true (fun _ => (n:ℝ)) < L.next h false fun _ => (n:ℝ)) ∧ (∀ n, L.pay (fun _ _ => false) n [] = 0.9 * n) ∧ ∀ n : ℕ, (n:ℝ) ≤ L.best (n + 1) [] := by
  let L : Life Bool Unit := ⟨fun _ _ _ => 1, fun h a _ => if a then 0 else if h.any Prod.fst then 1 else 0.9, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩
  have p0 : ∀ n h, h.any Prod.fst = false → L.pay (fun _ _ => false) n h = 0.9 * n := fun n => by
    induction n with
    | zero => intro h _; simp [Life.pay]
    | succ n ih => intro h hh; rw [Life.pay, Life.next, Fintype.sum_unique, ih _ (by simpa using hh)]; simp only [L, hh]; push_cast; norm_num; ring
  have p1 : ∀ n h, h.any Prod.fst = true → L.pay (fun _ h => !h.any Prod.fst) n h = n := fun n => by
    induction n with
    | zero => intro h _; simp [Life.pay]
    | succ n ih => intro h hh; rw [Life.pay, Life.next, Fintype.sum_unique, ih _ (by simp [hh])]; simp only [L, hh]; push_cast; simp; ring
  refine ⟨L, fun n h a => ?_, fun n h => ?_, fun n => p0 n [] rfl, fun n => ?_⟩
  · simp only [Life.write, Life.next, L, Fintype.sum_unique]; push_cast
    cases a <;> cases h.any Prod.fst <;> simp <;> linarith
  · simp only [Life.next, L, Fintype.sum_unique]
    cases h.any Prod.fst <;> norm_num
  · refine le_trans (le_of_eq ?_) (pay_le_best (fun _ h => !h.any Prod.fst) (n + 1) [])
    rw [Life.pay, Life.next, Fintype.sum_unique, p1 n _ (by simp)]; simp [L]

end PrincipleChecks
end Bamdp

#print axioms Bamdp.PrincipleChecks.loss_split
#print axioms Bamdp.PrincipleChecks.start_decides
#print axioms Bamdp.PrincipleChecks.other_point
#print axioms Bamdp.PrincipleChecks.covered
#print axioms Bamdp.PrincipleChecks.rest_point
#print axioms Bamdp.PrincipleChecks.silent
#print axioms Bamdp.PrincipleChecks.latent_enough
#print axioms Bamdp.PrincipleChecks.informed
