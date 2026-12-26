import BamdpOnRecord


/-!
# The equation over the history, and what one life can learn of it

A body without chance. `h` is all that was lived so far.

**What pins the claims in the middle of one life.** The claim is acts left times a rate of the memory, and a rest; both may be anything. The act is part of what a moment reads.
* `tied`: claims at lived moments, each with the acts then left, always part by the pay in between. So one constant is open there, and it is the same for all acts.
* `comes_back`: one return to a moment that reads the same pins the rate of its memory.
* `pinned`: a moment with the try and one without were each lived once, and the memory of each came back once. Then all claims that fit agree on their difference, with any number of acts left. The lesson itself needn't come back.
* `never_back`: a memory that never comes back leaves its rate open, and only that. A claim lived `m` acts ago is open by `m` times it.
A tally of pay or a clock of one's own in the key does harm only by this: nothing ever reads the same again. The claims of `any_policy` (review/history) are of that kind.

**Which equation.**
* `history_adds_nothing`: written without a mean, and with claim 0 at the end of life, `claim (h, a) = pay + claim (h', best act)` is solved by the claims of the body itself, as if it were known. Histories that end at one place get the same claim, and nothing that was taught is worth anything.
* `own_acts`: that a try teaches something comes in by one of two ways. Either there is a mean over what the history leaves open, or the next act is the learner's own, as it takes it, and not the best there is. In one body a try is worth what it leads this learner to do later. The mean over bodies is then the mean over lessons.

**Against.**
* `what_it_teaches`: no record says what something never done will teach, also not to a learner that goes on learning. Bodies with the same record make all acts after it pay any `c`, for the whole life left.

**For.** `c` is the key of trying now less that of not trying, `d` the lived differences of keys.
* `put_together_or_free`: `c` is a sum of lived differences, or weights that fit all that was lived give the try any worth. That is the likeness that is needed. If some weights do fit, no more is.
* `enough`: made of whole lessons, `m` with the try and `m'` without, its doubt is at most the luck of one lesson times `1/m + 1/m'`.
* `needed`: it is at least about `v / m`. Lessons count, however many acts they take.
* `judged`: when the doubt is small against what the try is worth, the state sides with the try.

**What the key has to read.**
* `same_after`: if the moment after the try reads like the moment after not trying, what was taught cancels, for all weights that fit.
* That it has to read *what* was taught is not shown here. On a made-up life it needn't, if the next act is as lived and the write goes along the foretold next key; along the lived one it then went wrong (`truth_costs`, review/history).
* `read_again`: read with today's act, a key that doesn't show what was known claims too much, by what the lived acts fall short of the best one.

What would make it empty.
* `pinned` and `never_back` take the claim as a line in the acts left. If the two may be read together in any way, nothing carries over from one number of acts left to another. While a learner still gets better the true pay to come need not be such a line. And both take links that can be fitted exactly; with luck in them, `enough` and `needed` are the measure.
* A try at a memory at which it was never lived is in neither. Its claim is open by any amount, unless other keys make it like.
* `history_adds_nothing` with chance in the body: then a mean is there, but only over the body's chance.
* `what_it_teaches` needs a place never met, and allows every body with this record.
* `enough` takes `v` for each act as the luck of an act, so `v l` for a lesson. If lessons are unlike by a steady amount, more of them don't help. `put_together_or_free` is nearly empty if the key has fewer numbers than were lived differences: then `c` is mostly a sum of them, and all hangs on whether any weights fit.
* `same_after` takes weights that fit both links. A state whose claims are moved by each write, and never solved over the record, isn't in it.
* The first try isn't valued by any of this.

Not new: Bayes-adaptive and history-based decision problems; that a linear reading is settled on the row space only; elliptical doubt.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Lessons
open Finset LifeList Matrix OnRecord

/-! ### What pins the claims in the middle of a life -/

section Pins
variable {K M : Type*} [DecidableEq K] [DecidableEq M]

/-- The claim with `n` acts left at a moment that reads `k`: `n` times the rate of its memory `mem k`, and a rest. The act is part of `k`. -/
def claimed (mem : K → M) (g : M → ℝ) (u : K → ℝ) (n : ℝ) (k : K) : ℝ := n * g (mem k) + u k

/-- The claims fit all links lived until `T`. `κ t` is how moment `t` reads, `N - t` the acts left, the next act is as lived. -/
def Fits (mem : K → M) (κ : ℕ → K) (r : ℕ → ℝ) (N : ℝ) (T : ℕ) (g : M → ℝ) (u : K → ℝ) : Prop := ∀ t < T, claimed mem g u (N - t) (κ t) = r t + claimed mem g u (N - (t + 1 : ℕ)) (κ (t + 1))

variable {mem : K → M} {κ : ℕ → K} {r : ℕ → ℝ} {N : ℝ} {T : ℕ} {g g' : M → ℝ} {u u' : K → ℝ}

omit [DecidableEq K] [DecidableEq M] in
/-- **Lived moments are always tied**: the claims at two of them, each with the acts then left, part by the pay in between. -/
theorem tied (h : Fits mem κ r N T g u) (i : ℕ) (hi : i ≤ T) : claimed mem g u N (κ 0) = ∑ t ∈ range i, r t + claimed mem g u (N - i) (κ i) := by
  induction i with
  | zero => simp
  | succ i ih => rw [ih (by omega), h i (by omega), sum_range_succ]; ring

omit [DecidableEq K] [DecidableEq M] in
/-- **One return pins a rate.** If a moment reads as an earlier one did, whatever lay between, the rate of its memory is the mean pay in between. -/
theorem comes_back (h : Fits mem κ r N T g u) {a b : ℕ} (ab : a ≤ b) (hb : b ≤ T) (back : κ b = κ a) : ((b:ℝ) - a) * g (mem (κ a)) = ∑ t ∈ Ico a b, r t := by
  have h1 := tied h a (ab.trans hb)
  have h2 := tied h b hb
  rw [back] at h2
  rw [sum_Ico_eq_sub _ ab]
  simp only [claimed] at h1 h2
  linarith

omit [DecidableEq K] [DecidableEq M] in
/-- **Then all is pinned.** `i` and `j` are lived moments, say one with the try and one without, and the memory of each came back once, at any moment of its own. Then all claims that fit the lived links agree on the difference of the two, with any number of acts left. So if the pay to come has this form, it is the difference in the pay to come. -/
theorem pinned (h : Fits mem κ r N T g u) (h' : Fits mem κ r N T g' u') {i j : ℕ} (hi : i ≤ T) (hj : j ≤ T)
    (ri : ∃ a b, a < b ∧ b ≤ T ∧ κ b = κ a ∧ mem (κ a) = mem (κ i)) (rj : ∃ a b, a < b ∧ b ≤ T ∧ κ b = κ a ∧ mem (κ a) = mem (κ j)) (n : ℝ) :
    claimed mem g u n (κ i) - claimed mem g u n (κ j) = claimed mem g' u' n (κ i) - claimed mem g' u' n (κ j) := by
  have rate : ∀ m, (∃ a b, a < b ∧ b ≤ T ∧ κ b = κ a ∧ mem (κ a) = m) → g m = g' m := fun m ⟨a, b, ab, hb, back, e⟩ => by
    have h1 := comes_back h ab.le hb back
    rw [← comes_back h' ab.le hb back, e] at h1
    exact mul_left_cancel₀ (sub_ne_zero.2 (Nat.cast_injective.ne ab.ne')) h1
  have e1 := rate _ ri
  have e2 := rate _ rj
  have a1 := tied h i hi
  have a2 := tied h j hj
  have b1 := tied h' i hi
  have b2 := tied h' j hj
  simp only [claimed] at *
  rw [← e1] at b1 ⊢
  rw [← e2] at b2 ⊢
  linarith

/-- **What is left open if a memory never comes back.** All moments with memory `m` read differently. Then its rate can be anything, `x`: other claims fit all lived links just as well, are the same at every lived moment with the acts then left, and the same for all other memories. With `n` acts left the claim at a moment `i` of this memory moves by `x - g m` for each act between then and now. -/
theorem never_back (h : Fits mem κ r N T g u) (m : M) (once : ∀ i ≤ T, ∀ j ≤ T, mem (κ i) = m → κ i = κ j → i = j) (x : ℝ) :
    ∃ (g' : M → ℝ) (u' : K → ℝ), Fits mem κ r N T g' u' ∧ g' m = x ∧ (∀ n k, mem k ≠ m → claimed mem g' u' n k = claimed mem g u n k) ∧
      ∀ i ≤ T, mem (κ i) = m → ∀ n, claimed mem g' u' n (κ i) = claimed mem g u n (κ i) + (n - (N - i)) * (x - g m) := by
  classical
  let at_ : K → ℝ := fun k => if hk : ∃ i ≤ T, κ i = k then (hk.choose : ℝ) else 0
  have hat : ∀ i ≤ T, mem (κ i) = m → at_ (κ i) = i := fun i hi e => by
    have hk : ∃ j ≤ T, κ j = κ i := ⟨i, hi, rfl⟩
    simp only [at_, dif_pos hk]
    exact congrArg _ (once i hi _ hk.choose_spec.1 e hk.choose_spec.2.symm).symm
  let g' : M → ℝ := fun m' => if m' = m then x else g m'
  let u' : K → ℝ := fun k => if mem k = m then u k - (N - at_ k) * (x - g m) else u k
  have other : ∀ n k, mem k ≠ m → claimed mem g' u' n k = claimed mem g u n k := fun n k hk => by simp [claimed, g', u', hk]
  have own : ∀ i ≤ T, mem (κ i) = m → ∀ n, claimed mem g' u' n (κ i) = claimed mem g u n (κ i) + (n - (N - i)) * (x - g m) := fun i hi e n => by
    simp only [claimed, g', u', e, if_true, hat i hi e]; ring
  have lived : ∀ i ≤ T, claimed mem g' u' (N - i) (κ i) = claimed mem g u (N - i) (κ i) := fun i hi => by
    by_cases e : mem (κ i) = m
    · rw [own i hi e]; ring
    · exact other _ _ e
  exact ⟨g', u', fun t ht => by rw [lived t ht.le, lived (t + 1) ht]; exact h t ht, by simp [g'], other, own⟩
end Pins

/-! ### Which equation -/

/-- **Without a mean the equation over the history is the body's own.** `place h` is where a history ends, `push h a` the history with act `a` and all that came of it. A body without chance. Any claim that solves the equation at all histories, with the best act next, is the most the body pays from that place, known or not. Two histories that end at one place get the same claim, whatever they were taught. -/
theorem history_adds_nothing {S A H : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {place : H → S} {push : H → A → H} (goes : ∀ h a, place (push h a) = f (place h) a) {claim : ℕ → H → ℝ} {V : ℕ → S → ℝ}
    (h0 : ∀ h, claim 0 h = 0) (eq : ∀ n h, claim (n + 1) h = univ.sup' univ_nonempty fun a => r (place h) a + claim n (push h a))
    (v0 : ∀ s, V 0 s = 0) (veq : ∀ n s, V (n + 1) s = univ.sup' univ_nonempty fun a => r s a + V n (f s a)) (n : ℕ) : ∀ h, claim n h = V n (place h) := by
  induction n with
  | zero => intro h; rw [h0, v0]
  | succ n ih => intro h; rw [eq, veq]; simp only [ih, goes]

/-- A learner that takes the sure act (1/2) until it has seen the other pay. -/
noncomputable abbrev kept (g : ℝ) (known : Bool) (n : ℕ) : ℝ := pay (fun (_ : Unit) (_ : Bool) => ()) (fun _ b => if b then g else 1 / 2) (fun m _ b x _ => m || (b && decide (1 / 2 < x))) (fun m _ => m) known () n

/-- **With the learner's own acts next, what was taught is in it, in one body too.** `g` is what the other act pays, 1 or 0. A try and then `n` acts of its own, less `n + 1` acts without the try: `(n + 1) / 2` where it pays, `-1/2` where not. The mean of the two is `n / 4`; one body only ever shows one of them. -/
theorem own_acts (n : ℕ) : (1 + kept 1 true n) - kept 1 false (n + 1) = (n + 1) / 2 ∧ (0 + kept 0 false n) - kept 0 false (n + 1) = -1 / 2 ∧ ((n + 1) / 2 + -1 / 2 : ℝ) / 2 = n / 4 := by
  have h1 : ∀ n, kept 1 true n = n := fun n => by
    have : ∀ t, (at' (fun (_ : Unit) (_ : Bool) => ()) (fun _ b => if b then (1:ℝ) else 1 / 2) (fun m _ b x _ => m || (b && decide (1 / 2 < x))) (fun m _ => m) true () t).1 = true := fun t => by
      induction t with
      | zero => rfl
      | succ t ih => simp only [at', ih, Bool.true_or]
    simp only [kept, pay, did, this]; simp
  have h2 : ∀ g n, kept g false n = n / 2 := fun g n => by
    have : ∀ t, (at' (fun (_ : Unit) (_ : Bool) => ()) (fun _ b => if b then g else 1 / 2) (fun m _ b x _ => m || (b && decide (1 / 2 < x))) (fun m _ => m) false () t).1 = false := fun t => by
      induction t with
      | zero => rfl
      | succ t ih => simp only [at', ih, Bool.false_or, Bool.false_and]
    simp only [kept, pay, did, this]; simp; ring
  rw [h1, h2, h2, h2]; push_cast
  refine ⟨by ring, by ring, by ring⟩

/-! ### Against -/

/-- **What an act teaches can't be read off the record, also for a learner that goes on learning.** Its life runs over lived acts until time `t`, then it does something new, `z`. Some place `p` was never met. There is a body with the same record where from then on every act pays `c`, whatever the learner is or writes, for all the life left. A life that stays with what was lived is paid the same in all of them (`settled`). -/
theorem what_it_teaches {S A M : Type*} [DecidableEq S] [DecidableEq A] {f : S → A → S} {r : S → A → ℝ} {w : M → S → A → ℝ → S → M} {a : M → S → A} (R : Set (S × A)) (p : S) (fresh : ∀ b, (p, b) ∉ R) (m : M) (s : S) (t : ℕ)
    (on : ∀ i < t, did f r w a m s i ∈ R) (new : did f r w a m s t ∉ R) (c : ℝ) :
    ∃ (f' : S → A → S) (r' : S → A → ℝ), (∀ z ∈ R, f' z.1 z.2 = f z.1 z.2 ∧ r' z.1 z.2 = r z.1 z.2) ∧ ∀ n, pay f' r' w a m s (t + n) = pay f r w a m s t + n * c := by
  classical
  set z := did f r w a m s t with hz
  let f' : S → A → S := fun x b => if x = p ∨ (x, b) = z then p else f x b
  let r' : S → A → ℝ := fun x b => if x = p ∨ (x, b) = z then c else r x b
  have old : ∀ y ∈ R, ¬(y.1 = p ∨ (y.1, y.2) = z) := fun y hy h => h.elim (fun e => fresh y.2 (by rw [← e]; exact hy)) fun e => new (by rw [← e]; exact hy)
  have hf : ∀ y ∈ R, f' y.1 y.2 = f y.1 y.2 := fun y hy => if_neg (old y hy)
  have hr : ∀ y ∈ R, r' y.1 y.2 = r y.1 y.2 := fun y hy => if_neg (old y hy)
  obtain ⟨same, paid⟩ := settled (w := w) (a := a) R hf hr m s t on
  have dt : did f' r' w a m s t = z := by rw [hz]; simp only [did, same t le_rfl]
  have there : ∀ n, (did f' r' w a m s (t + n)).1 = p ∨ did f' r' w a m s (t + n) = z := fun n => by
    induction n with
    | zero => exact .inr dt
    | succ n ih =>
      left
      change f' (did f' r' w a m s (t + n)).1 (did f' r' w a m s (t + n)).2 = p
      exact if_pos ih
  refine ⟨f', r', fun y hy => ⟨hf y hy, hr y hy⟩, fun n => ?_⟩
  have h2 : ∑ i ∈ range n, r' (did f' r' w a m s (t + i)).1 (did f' r' w a m s (t + i)).2 = n * c := by
    rw [sum_congr rfl fun i _ => (if_pos (there i) : r' (did f' r' w a m s (t + i)).1 (did f' r' w a m s (t + i)).2 = c)]; simp
  rw [pay, sum_range_add, h2, ← pay, paid]

section Keys
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ}

/-- **The likeness that is needed, and that nothing less will do.** `d t` are the lived differences, key of a moment less key of the next, and `c` the key of trying now less that of not trying. Either `c` is put together from lived differences, and all weights that agree on what was lived agree on what the try is worth. Or it isn't, and weights that agree on all that was lived give the try any worth. -/
theorem put_together_or_free (d : ℕ → k → ℝ) (n : ℕ) (c : k → ℝ) :
    ((∃ b : ℕ → ℝ, c = ∑ t ∈ range n, b t • d t) ∧ ∀ θ θ' : k → ℝ, (∀ t < n, d t ⬝ᵥ θ' = d t ⬝ᵥ θ) → c ⬝ᵥ θ' = c ⬝ᵥ θ) ∨
      ∀ (θ : k → ℝ) (x : ℝ), ∃ θ' : k → ℝ, (∀ t < n, d t ⬝ᵥ θ' = d t ⬝ᵥ θ) ∧ c ⬝ᵥ θ' = x := by
  by_cases h : c ∈ Submodule.span ℝ (d '' (range n : Set ℕ))
  · left
    obtain ⟨b, hb⟩ := (Submodule.mem_span_image_finset_iff_exists_fun ℝ).1 h
    refine ⟨⟨fun t => if ht : t ∈ range n then b ⟨t, ht⟩ else 0, ?_⟩, fun θ θ' e => ?_⟩
    · rw [← hb, ← sum_coe_sort (range n)]; exact sum_congr rfl fun t _ => by simp only [dif_pos t.2]
    · rw [← hb, sum_dotProduct, sum_dotProduct]
      exact sum_congr rfl fun t _ => by rw [smul_dotProduct, smul_dotProduct, e t (mem_range.1 t.2)]
  · right
    obtain ⟨g, hg, hk⟩ := Submodule.exists_le_ker_of_notMem h
    have rep : ∀ z : k → ℝ, z ⬝ᵥ (fun i => g (Pi.single i 1)) = g z := fun z => by
      rw [LinearMap.pi_apply_eq_sum_univ g z, dotProduct]
      refine sum_congr rfl fun i _ => ?_
      rw [smul_eq_mul]; congr 2; ext j; simp [Pi.single_apply, eq_comm]
    intro θ x
    refine ⟨θ + ((x - c ⬝ᵥ θ) / g c) • fun i => g (Pi.single i 1), fun t ht => ?_, ?_⟩
    · have : g (d t) = 0 := hk (Submodule.subset_span ⟨t, by simpa using ht, rfl⟩)
      rw [dotProduct_add, dotProduct_smul, rep, this]; simp
    · rw [dotProduct_add, dotProduct_smul, rep, smul_eq_mul, div_mul_cancel₀ _ hg]; ring

/-- **How many are enough.** Lessons `i` are stretches `I i` of the life, apart from each other, each of at most `l` acts. If the try's key is put together from whole lessons, `b i` of each, its doubt is at most `v l` (the luck of one lesson) times `Σ b²`. For the mean of `m` lessons with the try less the mean of `m'` without: `v l (1/m + 1/m')`. The life between lessons doesn't come in. -/
theorem enough {ι : Type*} [DecidableEq ι] (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) (J : Finset ι) (I : ι → Finset ℕ) (b : ι → ℝ) (l : ℕ) (inside : ∀ i ∈ J, I i ⊆ range n) (len : ∀ i ∈ J, #(I i) ≤ l) (apart : (J : Set ι).PairwiseDisjoint I)
    (c : k → ℝ) (like : c = ∑ i ∈ J, b i • ∑ t ∈ I i, d t) : c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v * l * ∑ i ∈ J, b i ^ 2 := by
  let a : ℕ → ℝ := fun t => ∑ i ∈ J, if t ∈ I i then b i else 0
  have at_ : ∀ i ∈ J, ∀ t ∈ I i, a t = b i := fun i hi t ht => by
    simp only [a]
    rw [sum_eq_single_of_mem i hi fun j hj hne => if_neg fun h => disjoint_left.1 (apart hj hi hne) h ht, if_pos ht]
  have sub : J.biUnion I ⊆ range n := biUnion_subset.2 inside
  have out : ∀ t ∈ range n, t ∉ J.biUnion I → a t = 0 := fun t _ ht => sum_eq_zero fun i hi => if_neg fun h => ht (mem_biUnion.2 ⟨i, hi, h⟩)
  have e1 : ∑ t ∈ range n, a t • d t = c := by
    rw [← sum_subset sub fun t h1 h2 => by rw [out t h1 h2, zero_smul], sum_biUnion apart, like]
    exact sum_congr rfl fun i hi => by rw [smul_sum]; exact sum_congr rfl fun t ht => by rw [at_ i hi t ht]
  have e2 : ∑ t ∈ range n, a t ^ 2 ≤ l * ∑ i ∈ J, b i ^ 2 := by
    rw [← sum_subset sub fun t h1 h2 => by rw [out t h1 h2]; ring, sum_biUnion apart, mul_sum]
    refine sum_le_sum fun i hi => ?_
    rw [sum_congr rfl fun t ht => by rw [at_ i hi t ht], sum_const, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast len i hi) (sq_nonneg _)
  have h := Far.put_together (d := d) hv hP c a n
  rw [e1, sub_self, zero_dotProduct, add_zero] at h
  calc _ ≤ v * ∑ t ∈ range n, a t ^ 2 := h
    _ ≤ v * (l * ∑ i ∈ J, b i ^ 2) := mul_le_mul_of_nonneg_left e2 hv.le
    _ = _ := by ring

/-- **How many are needed: lessons count, acts don't.** Let `y` be something in the key that trying now would change by 1 and that the life changed only in its lessons, `J`, by at most 1 each. Then the doubt of the try is at least `1 / (y·P0⁻¹y + m / v)` after `m` lessons, however long they or the life were. -/
theorem needed (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) (J : Finset ℕ) (c y : k → ℝ) (try' : c ⬝ᵥ y = 1) (still : ∀ t < n, t ∉ J → d t ⬝ᵥ y = 0) (one : ∀ t ∈ J, |d t ⬝ᵥ y| ≤ 1) :
    1 ≤ (c ⬝ᵥ cov v P0 d n *ᵥ c) * (y ⬝ᵥ P0⁻¹ *ᵥ y + #J / v) := by
  have h := Far.cauchy (cov_pos (φ := d) hv hP n) c y
  rw [try', one_pow, Far.sure_form hv hP] at h
  refine h.trans (mul_le_mul_of_nonneg_left ?_ ?_)
  · have : ∑ t ∈ range n, (d t ⬝ᵥ y) ^ 2 ≤ #J := by
      calc _ ≤ ∑ t ∈ range n, (if t ∈ J then (1:ℝ) else 0) := sum_le_sum fun t ht => by
            split_ifs with hj
            · exact (sq_le_one_iff_abs_le_one _).2 (one t hj)
            · rw [still t (mem_range.1 ht) hj]; norm_num
        _ ≤ _ := by
            rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
            exact_mod_cast card_le_card fun t ht => (mem_filter.1 ht).2
    rw [div_eq_inv_mul]
    have := mul_le_mul_of_nonneg_left this (inv_nonneg.2 hv.le)
    linarith
  · simpa using (cov_pos (φ := d) hv hP n).posSemidef.dotProduct_mulVec_nonneg c

/-- **Then the try is judged rightly.** `θ` are any weights that say rightly that the try is worth it (`c·θ > 0`). If its doubt, times how far `θ` is from the start and from what was lived, is less than the square of that worth, the state says so too. -/
theorem judged (hv : 0 < v) (hP : P0.PosDef) (θ c : k → ℝ) (n : ℕ) (worth : 0 < c ⬝ᵥ θ) (small : (c ⬝ᵥ cov v P0 d n *ᵥ c) * (Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2) < (c ⬝ᵥ θ) ^ 2) : 0 < c ⬝ᵥ Far.told v P0 w0 d r n := by
  have h := (Far.far_error (w0 := w0) (d := d) (r := r) hv hP θ c n).trans_lt small
  have := abs_lt_of_sq_lt_sq h worth.le
  rw [dotProduct_sub, abs_lt] at this
  linarith [this.1]

/-! ### What the key has to read -/

/-- **The moment after the try has to read differently.** Two lived links from alike moments, one with the try and one without, and the next key is the same `x'`. Then any weights that fit both say that the try is worth its pay at once and no more. What it taught cancels, however the weights are found. -/
theorem same_after {x x₁ x' θ : k → ℝ} {r₁ r₀ : ℝ} (h1 : r₁ = (x₁ - x') ⬝ᵥ θ) (h0 : r₀ = (x - x') ⬝ᵥ θ) : (x₁ - x) ⬝ᵥ θ = r₁ - r₀ := by
  rw [h1, h0, ← sub_dotProduct]; congr 1; abel

/-- **A key that doesn't read what is known can't be read again with today's act.** After a try the moments `i` (shares `q`) have the same acts with the same keys `z`, but the life took act `b i` by what it had seen. Read with the act that is best today, the pay to come after the try is claimed higher by just what the acts lived claim less than that one. Read as lived, it isn't. -/
theorem read_again {ι A : Type*} [Fintype ι] [Fintype A] [Nonempty A] {q : ι → ℝ} (hq : ∀ i, 0 ≤ q i) (one : ∑ i, q i = 1) (z : A → k → ℝ) (θ : k → ℝ) (b : ι → A) :
    let today := univ.sup' univ_nonempty fun a => z a ⬝ᵥ θ
    today - ∑ i, q i * (z (b i) ⬝ᵥ θ) = ∑ i, q i * (today - z (b i) ⬝ᵥ θ) ∧ 0 ≤ ∑ i, q i * (today - z (b i) ⬝ᵥ θ) := by
  intro today
  refine ⟨?_, sum_nonneg fun i _ => mul_nonneg (hq i) (sub_nonneg.2 (le_sup' (fun a => z a ⬝ᵥ θ) (mem_univ (b i))))⟩
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, one, one_mul]
end Keys
end Lessons
end Bamdp

#print axioms Bamdp.Lessons.tied
#print axioms Bamdp.Lessons.comes_back
#print axioms Bamdp.Lessons.pinned
#print axioms Bamdp.Lessons.never_back
#print axioms Bamdp.Lessons.history_adds_nothing
#print axioms Bamdp.Lessons.own_acts
#print axioms Bamdp.Lessons.what_it_teaches
#print axioms Bamdp.Lessons.put_together_or_free
#print axioms Bamdp.Lessons.enough
#print axioms Bamdp.Lessons.needed
#print axioms Bamdp.Lessons.judged
#print axioms Bamdp.Lessons.same_after
#print axioms Bamdp.Lessons.read_again
