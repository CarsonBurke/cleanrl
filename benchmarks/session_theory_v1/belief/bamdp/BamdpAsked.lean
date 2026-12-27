import BamdpTurnByTurn

/-!
# The critic of a memory need only answer what is asked

`BamdpTurnByTurn` wants the slopes `G`, `K` of what comes after by readout and doubt, as many numbers as the memory has. But a turn's pull uses them only for the write made
there: `ask r b q = Gᵀ b - (K + Kᵀ) q`, `b qᵀ` being the write to the readout and `q` its way.

* `pullKey`: the pull on the key needs the slope by the landing and one answer.
* `readout_alone`: of the readout alone, the same question is the only one. Each turn adds `(X · b) f` and the act's own reading of the memory.
* `closes`: the answers have a Bellman equation of their own, with two answers at the next turn, **the same question and that about the write made**, and no others. So one landing
  teaches the answers to as many questions as one likes, and nothing is multiplied up over turns by hand. For any actor with slopes, good or bad.

Astra's. Limits. An answer for every question holds all that `G` and `K` do, so this spares room and work and not what must be learnt; it grows small only if the keys
that will be met lie in few directions. Errors go from turn to turn through both answers, and nothing here says that learning it settles. Both answers are means over the belief.
-/

namespace BamdpAsked

open Finset Matrix BamdpWayBack BamdpTurnByTurn

variable {o k ι O : Type*} [Fintype o] [Fintype k] [Fintype ι] [Fintype O]

/-- What slopes say of a write `b qᵀ` in the readout and `q qᵀ` in the doubt. -/
def ask (r : Slopes o k) (b : o → ℝ) (q : k → ℝ) : k → ℝ := back r.2.1 r.2.2 q b

variable (A : Agent o k ι) (v : ℝ) (p : O → ℝ) (z : O → o → ℝ)

/-- What this turn adds to the answer. `X` is the pull on the landing, the pay's own in it; `B` the answer about the write made here. -/
noncomputable def adds (f : k → ℝ) (σ : ℝ) (h : k → ℝ) (ξ X : o → ℝ) (B : k → ℝ) (b : o → ℝ) (q : k → ℝ) : k → ℝ :=
  (X ⬝ᵥ b) • f - σ⁻¹ • ((f ⬝ᵥ q) • B + (B ⬝ᵥ q) • f) - (σ⁻¹ * (X ⬝ᵥ ξ - σ⁻¹ * (B ⬝ᵥ h)) * (f ⬝ᵥ q)) • f

omit [Fintype O] in
theorem ask_add (r s : Slopes o k) (b : o → ℝ) (q : k → ℝ) : ask (r + s) b q = ask r b q + ask s b q := by
  simp only [ask, back, Prod.snd_add, Prod.fst_add, vecMul_add, add_mulVec]
  abel

theorem ask_smul (c : ℝ) (r : Slopes o k) (b : o → ℝ) (q : k → ℝ) : ask (c • r) b q = c • ask r b q := by
  simp only [ask, back, Prod.smul_snd, Prod.smul_fst, vecMul_smul, smul_mulVec, smul_sub, smul_add]

theorem ask_sum (r : O → Slopes o k) (b : o → ℝ) (q : k → ℝ) : ask (∑ w, p w • r w) b q = ∑ w, p w • ask (r w) b q := by
  classical
  have h : ∀ s : Finset O, ask (∑ w ∈ s, p w • r w) b q = ∑ w ∈ s, p w • ask (r w) b q := fun s => by
    induction s using Finset.induction_on with
    | empty => simp [ask, back]
    | insert a s h ih => rw [sum_insert h, sum_insert h, ask_add, ih, ask_smul]
  exact h _

/-- What this turn's choice of act gives straight to the slopes, the pull `w` on the key and the pay in it. -/
noncomputable def straight (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) (y : o → ℝ) (w : k → ℝ) :
    Slopes o k :=
  ((A.pull n x M P u y w).1, (A.pull n x M P u y w).2.1, (A.pull n x M P u y w).2.2.1)

/-- The pull on the key needs one answer only: that about the write made here. -/
noncomputable def pullKey (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (ξ X : o → ℝ) (B : k → ℝ) : k → ℝ :=
  X ᵥ* read v M P f ξ + (wide v P f)⁻¹ • (B ᵥ* left v P f)

/-- One turn: the same question asked of the next state, what the act's choice adds, and what the landing and the write add. -/
theorem one_turn (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) (ξ : o → ℝ) (r : Slopes o k)
    (b : o → ℝ) (q : k → ℝ) :
    let f := A.key n x M P u
    let y := land v M P f ξ
    let X := r.1 + A.payLand n x M P u y
    let B := ask r ξ (way v P f)
    ask (turn A v n x M P u ξ r).1 b q
      = ask r b q + ask (straight A n x M P u y (pullKey v M P f ξ X B)) b q + adds f (wide v P f) (way v P f) ξ X B b q := by
  intro f y X B
  simp only [ask, turn, straight, pullKey, back, onRead, onDoubt, onKey, adds, vecMul_add, add_mulVec, smul_mulVec, vecMul_smul,
    vecMulVec_mulVec, vecMul_vecMulVec]
  funext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  simp only [f, y, X, B, ask, back, dotProduct_comm q, dotProduct_comm b, Pi.sub_apply, Pi.add_apply]
  ring

/-- **What is asked closes on itself**: the answer at one turn needs two answers at the next, the same question and that about the write made. -/
theorem closes (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) (b : o → ℝ) (q : k → ℝ) :
    ask (slope A v p z (n + 1) x M P u) b q = ∑ w, p w •
      (let f := A.key n x M P u
       let y := land v M P f (z w)
       let r := slope A v p z n y (read v M P f (z w)) (left v P f) u
       let X := r.1 + A.payLand n x M P u y
       let B := ask r (z w) (way v P f)
       ask r b q + ask (straight A n x M P u y (pullKey v M P f (z w) X B)) b q + adds f (wide v P f) (way v P f) (z w) X B b q) := by
  rw [BamdpTurnByTurn.slope, ask_sum]
  exact sum_congr rfl fun w _ => congrArg (p w • ·) (one_turn A v n x M P u (z w) _ b q)

/-- **Asked of the readout alone, the same question is all that is asked**: each turn adds what the act's choice and the landing's own slope say, and nothing is multiplied. -/
theorem readout_alone (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) (b : o → ℝ) :
    ask (BamdpTurnByTurn.slope A v p z (n + 1) x M P u) b 0 = ∑ w, p w •
      (let f := A.key n x M P u
       let y := land v M P f (z w)
       let r := BamdpTurnByTurn.slope A v p z n y (read v M P f (z w)) (left v P f) u
       let X := r.1 + A.payLand n x M P u y
       let B := ask r (z w) (way v P f)
       ask r b 0 + ask (straight A n x M P u y (pullKey v M P f (z w) X B)) b 0 + (X ⬝ᵥ b) • f) := by
  rw [closes]
  simp [adds]

#print axioms readout_alone
#print axioms closes

end BamdpAsked
