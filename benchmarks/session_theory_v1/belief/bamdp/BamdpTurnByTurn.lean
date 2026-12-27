import BamdpWayBack

/-!
# The whole pull is a sum of one-turn pulls, so a critic's faults add and don't multiply

`BamdpWayBack` takes the slope of a life back along its path: a product over the turns, which soon drowns in its own noise where the body doesn't
contract. Here the mean of what comes after is taken back instead, one turn at a time. The state is what is seen, the readout and the doubt; the
weights are held.

* `turn_by_turn`: the slope of the worth by the weights is the mean sum, over the turns of a life, of each turn's own pull. That pull goes back through one
  landing and one write only, and asks for three slopes of what comes after: by the landing, by the readout, by the doubt. The last two hold the worth of
  what the act teaches.
* `faults_add`: put a critic's slopes for the true ones. If that puts one turn's pull off by at most `e`, the whole is off by at most the mean sum of `e` along
  a life drawn from the belief. No product of slopes comes in, and faults count only where the agent goes. That is for a critic that is given: one learnt from its own next slopes has the
  product back in the learning.
* With `BamdpWayBack.told_wrong`, what such a fault costs a step goes as its square.

Kin: following a critic's slope through a one-turn model at landings really lived is known (value gradients). What is added is that the memory's write is
inside the turn, so the same slope holds the worth of looking.

Limits. The product hasn't gone away; it is in the critic, whose slopes must be known, not its values: a critic near in value may be far in slope. If the worth itself has steep
slopes, as at a hard contact or where the agent reacts strongly to its own learning, so must the critic. The law of the surprises is a finite one
that no act changes, and the mean is over the belief: in one body the landing's slope is the new readout's, off by what is yet unknown. How a critic should read a
memory of some thousands of numbers is open.
-/

namespace BamdpTurnByTurn

open Finset Matrix BamdpWayBack

variable {o k ι O : Type*} [Fintype o] [Fintype k] [Fintype ι] [Fintype O]

/-- Slopes by what is seen, the readout and the doubt. -/
abbrev Slopes (o k : Type*) := (o → ℝ) × Matrix o k ℝ × Matrix k k ℝ

variable (A : Agent o k ι) (v : ℝ) (p : O → ℝ) (z : O → o → ℝ)

/-- What the rest of the life is worth to the belief. `p` is the law of the surprises `z`. -/
noncomputable def worth : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → ℝ
  | 0, _, _, _, _ => 0
  | n + 1, x, M, P, u => ∑ w, p w *
      (let f := A.key n x M P u
       A.pay n x M P u (land v M P f (z w)) + worth n (land v M P f (z w)) (read v M P f (z w)) (left v P f) u)

/-- One turn's pull, given the slopes `r` of what comes after its landing. -/
noncomputable def turn (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) (ξ : o → ℝ)
    (r : Slopes o k) : Slopes o k × (ι → ℝ) :=
  let f := A.key n x M P u
  let y := land v M P f ξ
  let X := r.1 + A.payLand n x M P u y
  let q := A.pull n x M P u y (onKey v M P f ξ X r.2.1 r.2.2)
  ((q.1, onRead f X r.2.1 + q.2.1, onDoubt v P f ξ X r.2.1 r.2.2 + q.2.2.1), q.2.2.2)

/-- The true slopes of the worth by where the body and the memory are. -/
noncomputable def slope : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → Slopes o k
  | 0, _, _, _, _ => 0
  | n + 1, x, M, P, u => ∑ w, p w •
      (let f := A.key n x M P u
       (turn A v n x M P u (z w) (slope n (land v M P f (z w)) (read v M P f (z w)) (left v P f) u)).1)

/-- **The pull told turn by turn**: at each turn of a life, that turn's pull alone, with a critic's slopes `c` for all that comes after. -/
noncomputable def told (c : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → Slopes o k) :
    ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → ι → ℝ
  | 0, _, _, _, _ => 0
  | n + 1, x, M, P, u => ∑ w, p w •
      (let f := A.key n x M P u
       (turn A v n x M P u (z w) (c n (land v M P f (z w)) (read v M P f (z w)) (left v P f))).2
        + told c n (land v M P f (z w)) (read v M P f (z w)) (left v P f) u)

/-- Slopes met with a way to move. -/
def meet (r : Slopes o k) (x' : o → ℝ) (M' : Matrix o k ℝ) (P' : Matrix k k ℝ) : ℝ :=
  r.1 ⬝ᵥ x' + on r.2.1 M' + on r.2.2 P'

omit [Fintype O] in
theorem on_sum {m n : Type*} [Fintype m] [Fintype n] (s : Finset O) (B : O → Matrix m n ℝ) (C : Matrix m n ℝ) :
    on (∑ w ∈ s, B w) C = ∑ w ∈ s, on (B w) C := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [on_comm 0, on_zero]
  | insert a s h ih => rw [sum_insert h, sum_insert h, on_add, ih]

theorem meet_sum (r : O → Slopes o k) (x' : o → ℝ) (M' : Matrix o k ℝ) (P' : Matrix k k ℝ) :
    meet (∑ w, p w • r w) x' M' P' = ∑ w, p w * meet (r w) x' M' P' := by
  simp only [meet, Prod.fst_sum, Prod.snd_sum, Prod.smul_fst, Prod.smul_snd, sum_dotProduct, on_sum, on_smul,
    smul_dotProduct, smul_eq_mul, ← sum_add_distrib, mul_add]

variable {v}

/-- One turn back, whatever comes after, if that has slopes. -/
theorem turn_runs (hv : 0 < v) (n : ℕ) (ξ : o → ℝ) (F : (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → ℝ)
    (r : Slopes o k) (g : ι → ℝ) {x : ℝ → o → ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ} {u : ℝ → ι → ℝ}
    {x' M' P' u'} {t : ℝ} (hx : Runs x x' t) (hM : Runs₂ M M' t) (hP : Runs₂ P P' t) (hu : Runs u u' t)
    (psd : (P t).PosSemidef)
    (after : ∀ {y : ℝ → o → ℝ} {N : ℝ → Matrix o k ℝ} {Q : ℝ → Matrix k k ℝ} {y' N' Q'},
      y t = land v (M t) (P t) (A.key n (x t) (M t) (P t) (u t)) ξ →
      N t = read v (M t) (P t) (A.key n (x t) (M t) (P t) (u t)) ξ →
      Q t = left v (P t) (A.key n (x t) (M t) (P t) (u t)) →
      Runs y y' t → Runs₂ N N' t → Runs₂ Q Q' t →
      HasDerivAt (fun s => F (y s) (N s) (Q s) (u s)) (meet r y' N' Q' + g ⬝ᵥ u') t) :
    HasDerivAt (fun s =>
        A.pay n (x s) (M s) (P s) (u s) (land v (M s) (P s) (A.key n (x s) (M s) (P s) (u s)) ξ)
        + F (land v (M s) (P s) (A.key n (x s) (M s) (P s) (u s)) ξ) (read v (M s) (P s) (A.key n (x s) (M s) (P s) (u s)) ξ)
          (left v (P s) (A.key n (x s) (M s) (P s) (u s))) (u s))
      (meet (turn A v n (x t) (M t) (P t) (u t) ξ r).1 x' M' P'
        + ((turn A v n (x t) (M t) (P t) (u t) ξ r).2 + g) ⬝ᵥ u') t := by
  have sym : (P t)ᵀ = P t := BamdpLearntAnyway.sym psd
  have hf := A.key_runs n psd hx hM hP hu
  have op : 0 < v + A.key n (x t) (M t) (P t) (u t) ⬝ᵥ P t *ᵥ A.key n (x t) (M t) (P t) (u t) :=
    add_pos_of_pos_of_nonneg hv (BamdpExactBody.nn psd _)
  have hy := land_runs (f := fun s => A.key n (x s) (M s) (P s) (u s)) ξ sym op hM hP hf
  have a := (A.pay_runs n psd hx hM hP hu hy).fun_add
    (after rfl rfl rfl hy (read_runs (f := fun s => A.key n (x s) (M s) (P s) (u s)) ξ sym op hM hP hf)
      (left_runs (f := fun s => A.key n (x s) (M s) (P s) (u s)) sym op hP hf))
  refine a.congr_deriv ?_
  set f := A.key n (x t) (M t) (P t) (u t) with ef
  set y := land v (M t) (P t) f ξ with ey
  have c := A.pulls n (x t) (M t) (P t) (u t) y
    (onKey v (M t) (P t) f ξ (r.1 + A.payLand n (x t) (M t) (P t) (u t) y) r.2.1 r.2.2) x' M' P' u'
    (M' *ᵥ f + M t *ᵥ A.dkey n (x t) (M t) (P t) (u t) x' M' P' u'
      + dwide v (P t) P' f (A.dkey n (x t) (M t) (P t) (u t) x' M' P' u') • ξ) psd
  have b := turn_back v (M t) M' (P t) P' f (A.dkey n (x t) (M t) (P t) (u t) x' M' P' u') ξ
    (r.1 + A.payLand n (x t) (M t) (P t) (u t) y) r.2.1 r.2.2
  rw [add_dotProduct] at b
  simp only [meet, turn, ← ef, ← ey, on_add, add_dotProduct] at b c ⊢
  linear_combination b + c

/-- **The whole pull is the sum of the turns' own**, each with the true slopes of what comes after. -/
theorem turn_by_turn (hv : 0 < v) (n : ℕ) {x : ℝ → o → ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ}
    {u : ℝ → ι → ℝ} {x' M' P' u'} {t : ℝ} (hx : Runs x x' t) (hM : Runs₂ M M' t) (hP : Runs₂ P P' t) (hu : Runs u u' t)
    (psd : (P t).PosSemidef) :
    HasDerivAt (fun s => worth A v p z n (x s) (M s) (P s) (u s))
      (meet (slope A v p z n (x t) (M t) (P t) (u t)) x' M' P'
        + told A v p z (fun j x M P => slope A v p z j x M P (u t)) n (x t) (M t) (P t) (u t) ⬝ᵥ u') t := by
  induction n generalizing x M P x' M' P' with
  | zero => simpa [worth, slope, told, meet, on_comm 0, on_zero] using hasDerivAt_const t (0 : ℝ)
  | succ n ih =>
    have psd' := left_psd hv psd (A.key n (x t) (M t) (P t) (u t))
    simp only [worth, slope, told]
    rw [meet_sum, sum_dotProduct, ← sum_add_distrib]
    refine HasDerivAt.fun_sum fun w _ => ?_
    rw [smul_dotProduct, smul_eq_mul, ← mul_add]
    refine HasDerivAt.const_mul (p w) ?_
    exact turn_runs A hv n (z w) (worth A v p z n) _ _ hx hM hP hu psd
      fun ey eN eQ hy hN hQ => by
        have h := ih hy hN hQ (by rw [eQ]; exact psd')
        rwa [ey, eN, eQ] at h

variable (v)

/-- One turn's pull with the critic `c`, in the mean over its landing. -/
noncomputable def one (c : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → Slopes o k) (n : ℕ) (x : o → ℝ)
    (M : Matrix o k ℝ) (P : Matrix k k ℝ) (u : ι → ℝ) : ι → ℝ :=
  ∑ w, p w • (turn A v n x M P u (z w) (c n (land v M P (A.key n x M P u) (z w))
    (read v M P (A.key n x M P u) (z w)) (left v P (A.key n x M P u)))).2

/-- The mean sum of `e` over the places and memories the agent goes through. -/
noncomputable def along (e : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → ℝ) (u : ι → ℝ) :
    ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → ℝ
  | 0, _, _, _ => 0
  | n + 1, x, M, P => e n x M P + ∑ w, p w *
      (let f := A.key n x M P u
       along e u n (land v M P f (z w)) (read v M P f (z w)) (left v P f))

/-- **A critic's faults add, they don't multiply**, and count only where the agent goes: if its slopes put one turn's pull off by at most `e`, the
whole life's pull is off by at most the mean sum of `e` over the life. -/
theorem faults_add (hp : ∀ w, 0 ≤ p w) (u : ι → ℝ) (c d : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → Slopes o k)
    (e : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → ℝ)
    (off : ∀ n x M P, ‖one A v p z c n x M P u - one A v p z d n x M P u‖ ≤ e n x M P)
    (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) :
    ‖told A v p z c n x M P u - told A v p z d n x M P u‖ ≤ along A v p z e u n x M P := by
  induction n generalizing x M P with
  | zero => simp [told, along]
  | succ n ih =>
    have split : ∀ c, told A v p z c (n + 1) x M P u = one A v p z c n x M P u + ∑ w, p w •
        told A v p z c n (land v M P (A.key n x M P u) (z w)) (read v M P (A.key n x M P u) (z w))
          (left v P (A.key n x M P u)) u := fun c => by
      simp only [told, one, smul_add, sum_add_distrib]
    rw [split, split, add_sub_add_comm, ← sum_sub_distrib]
    refine (norm_add_le _ _).trans (add_le_add (off _ _ _ _) ((norm_sum_le _ _).trans (sum_le_sum fun w _ => ?_)))
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg (hp w)]
    exact mul_le_mul_of_nonneg_left (ih _ _ _) (hp w)

#print axioms turn_runs
#print axioms turn_by_turn
#print axioms faults_add

end BamdpTurnByTurn
