import BamdpFar

/-!
# What cheaper forms keep of the reach

* A chain with a claim for each place, one-step differences: `crawl` (in the order lived news moves about `1 / α` passes a link), `reverse` (in reverse with full shares one pass does it, without any doubt), `reverse_crawl` (with small shares not), `trace` (TD(λ)).
* Forms of the doubt: `one_way` (along a single way the doubt is the λ = 1 trace, with one number for each place), `blocks` (kept in blocks of `s` places, news moves one block a pass), `pending` (a diagonal with a low rank needs a direction for each piece of news still out), `heavy` (Gershgorin's bound, for `pending`).

What it doesn't say: these are chains with keys apart. `blocks` is about links in the order lived.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarCheap
open Finset

/-! ### One link at a time -/

/-- A way of places, each with a claim of its own, counted from its end: place 0 is where the news stands, place `i + 1` leads to place `i` and pays nothing. A write of link `i` with share `α`, as one-step TD does it. -/
def link (α : ℝ) (i : ℕ) (V : ℕ → ℝ) : ℕ → ℝ := Function.update V (i + 1) (V (i + 1) + α * (0 + V i - V (i + 1)))

/-- One pass in the order lived: the farthest link first, `n` links. -/
def lived (α : ℝ) : ℕ → (ℕ → ℝ) → ℕ → ℝ
  | 0, V => V
  | n + 1, V => lived α n (link α n V)

/-- One pass in reverse: the link at the news first. -/
def turned (α : ℝ) : ℕ → (ℕ → ℝ) → ℕ → ℝ
  | 0, V => V
  | n + 1, V => link α n (turned α n V)

/-- Before anything is learnt: the news is 1, all else 0. -/
def news : ℕ → ℝ := fun i => if i = 0 then 1 else 0

lemma lived_far (α : ℝ) : ∀ (n : ℕ) (V : ℕ → ℝ) (i : ℕ), n < i → lived α n V i = V i
  | 0, _, _, _ => rfl
  | n + 1, V, i, h => by rw [lived, lived_far α n _ i (by omega), link, Function.update_of_ne (by omega)]

lemma lived_eq (α : ℝ) : ∀ (n : ℕ) (V : ℕ → ℝ), lived α n V 0 = V 0 ∧ ∀ i < n, lived α n V (i + 1) = (1 - α) * V (i + 1) + α * V i
  | 0, _ => ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | n + 1, V => by
    obtain ⟨h0, h1⟩ := lived_eq α n (link α n V)
    refine ⟨by rw [lived, h0, link, Function.update_of_ne (by omega)], fun i hi => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | rfl
    · rw [lived, h1 i h, link, Function.update_of_ne (by omega), Function.update_of_ne (by omega)]
    · rw [lived, lived_far α _ _ _ (Nat.lt_succ_self _), link, Function.update_self]; ring

lemma turned_far (α : ℝ) : ∀ (n : ℕ) (V : ℕ → ℝ) (i : ℕ), n < i → turned α n V i = V i
  | 0, _, _, _ => rfl
  | n + 1, V, i, h => by rw [turned, link, Function.update_of_ne (by omega), turned_far α n V i (by omega)]

lemma turned_eq (α : ℝ) : ∀ (n : ℕ) (V : ℕ → ℝ), turned α n V 0 = V 0 ∧ ∀ i < n, turned α n V (i + 1) = (1 - α) * V (i + 1) + α * turned α n V i
  | 0, _ => ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | n + 1, V => by
    obtain ⟨h0, h1⟩ := turned_eq α n V
    refine ⟨by rw [turned, link, Function.update_of_ne (by omega), h0], fun i hi => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | rfl
    · rw [turned, link, Function.update_of_ne (by omega), Function.update_of_ne (by omega), h1 i h]
    · rw [turned, link, Function.update_self, Function.update_of_ne (by omega), turned_far α _ _ _ (Nat.lt_succ_self _)]; ring

/-- **A pass in the order lived moves news one link**, whatever the share written: after `j` passes nothing beyond `j` links has heard. -/
theorem one_link (α : ℝ) (n : ℕ) : ∀ (j i : ℕ), j < i → (lived α n)^[j] news i = 0
  | 0, i, h => by simp [news]; omega
  | j + 1, i, h => by
    rw [Function.iterate_succ_apply']
    obtain ⟨m, rfl⟩ : ∃ m, i = m + 1 := ⟨i - 1, by omega⟩
    by_cases hm : m < n
    · rw [(lived_eq α n _).2 m hm, one_link α n j _ (by omega), one_link α n j _ (by omega)]; ring
    · rw [lived_far α n _ _ (by omega), one_link α n j _ (by omega)]

/-- **How slow it is with small shares.** After `j` passes the place `i` links off holds at most `s^j (α / (s - 1 + α))^i` of the news, for each `s ≥ 1`. So about `i / α` passes are needed. -/
theorem crawl {α s : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (hs : 1 ≤ s) (n : ℕ) : ∀ j i : ℕ, 0 ≤ (lived α n)^[j] news i ∧ (lived α n)^[j] news i ≤ s ^ j * (α / (s - 1 + α)) ^ i := by
  have hp : 0 < s - 1 + α := by linarith
  have hq : 0 < α / (s - 1 + α) := div_pos hα hp
  have e : (1 - α) * (α / (s - 1 + α)) + α = s * (α / (s - 1 + α)) := by field_simp; ring
  intro j
  induction j with
  | zero => intro i; by_cases h : i = 0 <;> simp [news, h]; positivity
  | succ j ih =>
    intro i
    rw [Function.iterate_succ_apply']
    have more : s ^ j * (α / (s - 1 + α)) ^ i ≤ s ^ (j + 1) * (α / (s - 1 + α)) ^ i := by gcongr; omega
    rcases i with _ | m
    · rw [(lived_eq α n _).1]; exact ⟨(ih 0).1, (ih 0).2.trans more⟩
    by_cases hm : m < n
    · rw [(lived_eq α n _).2 m hm]
      refine ⟨add_nonneg (mul_nonneg (by linarith) (ih _).1) (mul_nonneg hα.le (ih _).1), ?_⟩
      calc _ ≤ (1 - α) * (s ^ j * (α / (s - 1 + α)) ^ (m + 1)) + α * (s ^ j * (α / (s - 1 + α)) ^ m) :=
            add_le_add (mul_le_mul_of_nonneg_left (ih _).2 (by linarith)) (mul_le_mul_of_nonneg_left (ih _).2 hα.le)
        _ = s ^ j * (α / (s - 1 + α)) ^ m * ((1 - α) * (α / (s - 1 + α)) + α) := by ring
        _ = _ := by rw [e]; ring
    · rw [lived_far α n _ _ (by omega)]; exact ⟨(ih _).1, (ih _).2.trans more⟩

/-- **In reverse with full shares one pass does it**: every place has the news. No doubt matrix is needed for that. -/
theorem reverse (n : ℕ) : ∀ i ≤ n, turned 1 n news i = 1
  | 0, _ => by rw [(turned_eq 1 n _).1]; simp [news]
  | i + 1, h => by rw [(turned_eq 1 n _).2 i (by omega), reverse n i (by omega)]; ring

/-- **In reverse with small shares it crawls too.** Place `i` holds at most `s^j (α s / (s - 1 + α))^i`: about `i (1 - α) / α` passes. -/
theorem reverse_crawl {α s : ℝ} (hα : 0 < α) (hα1 : α ≤ 1) (hs : 1 ≤ s) (n : ℕ) : ∀ j i : ℕ, i ≤ n → 0 ≤ (turned α n)^[j] news i ∧ (turned α n)^[j] news i ≤ s ^ j * (α * s / (s - 1 + α)) ^ i := by
  have hp : 0 < s - 1 + α := by linarith
  have hs0 : 0 < s := by linarith
  have hq : 0 < α * s / (s - 1 + α) := by positivity
  have e : (1 - α) * (α * s / (s - 1 + α)) + α * s = s * (α * s / (s - 1 + α)) := by field_simp; ring
  intro j
  induction j with
  | zero => intro i _; by_cases h : i = 0 <;> simp [news, h]; positivity
  | succ j ih =>
    intro i
    rw [Function.iterate_succ_apply']
    induction i with
    | zero =>
      intro _; rw [(turned_eq α n _).1]
      exact ⟨(ih 0 (Nat.zero_le _)).1, (ih 0 (Nat.zero_le _)).2.trans (by gcongr; omega)⟩
    | succ m im =>
      intro hm
      have im := im (by omega)
      rw [(turned_eq α n _).2 m (by omega)]
      refine ⟨add_nonneg (mul_nonneg (by linarith) (ih _ hm).1) (mul_nonneg hα.le im.1), ?_⟩
      calc _ ≤ (1 - α) * (s ^ j * (α * s / (s - 1 + α)) ^ (m + 1)) + α * (s ^ (j + 1) * (α * s / (s - 1 + α)) ^ m) :=
            add_le_add (mul_le_mul_of_nonneg_left (ih _ hm).2 (by linarith)) (mul_le_mul_of_nonneg_left im.2 hα.le)
        _ = s ^ j * (α * s / (s - 1 + α)) ^ m * ((1 - α) * (α * s / (s - 1 + α)) + α * s) := by ring
        _ = _ := by rw [e]; ring

/-- One pass in the order lived with a trace: each link's error is written at all places gone through before, less by `lam` for each link between. Of the news, place `i + 1` gets `α lam^i`. -/
def traced (α lam : ℝ) (n : ℕ) (V : ℕ → ℝ) (i : ℕ) : ℝ := V i + ∑ j ∈ range n, if j < i then α * lam ^ (i - (j + 1)) * (0 + V j - V (j + 1)) else 0

theorem trace (α lam : ℝ) {n i : ℕ} (hn : 0 < n) : traced α lam n news (i + 1) = α * lam ^ i := by
  rw [traced, sum_eq_single 0]
  · simp [news]
  · intro j _ hj; simp [news, hj]
  · intro h; exact absurd (mem_range.2 hn) h

/-! ### On one way, the doubt is a trace -/

section OneWay
variable {N : ℕ}

/-- The doubt after `t` links of one way, places kept apart, pays without noise: those gone through hang together fully, the rest not at all. -/
noncomputable def tied (t : ℕ) : Matrix (Fin (N + 1)) (Fin (N + 1)) ℝ := fun i j => if i.1 ≤ t ∧ j.1 ≤ t then 1 / ((t:ℝ) + 1) else if i = j then 1 else 0

/-- **Along one way the write along the doubt is the write along a trace that doesn't fade.** The write for the link from place `t` to the next goes evenly to all places gone through, and the doubt keeps its form. One number per place holds it. -/
theorem one_way {t : ℕ} (ht : t + 1 < N + 1) :
    let d : Fin (N + 1) → ℝ := Pi.single ⟨t, by omega⟩ 1 - Pi.single ⟨t + 1, ht⟩ 1
    (∀ i : Fin (N + 1), i.1 ≤ t → Belief.gain 0 (tied t) d i = 1 / ((t:ℝ) + 2)) ∧ Belief.stepP 0 d (tied t) = tied (N := N) (t + 1) := by
  intro d
  have h1 : (0:ℝ) < (t:ℝ) + 1 := by positivity
  have h2 : (0:ℝ) < (t:ℝ) + 2 := by positivity
  have hP : ∀ i, (tied (N := N) t *ᵥ d) i = tied t i ⟨t, by omega⟩ - tied t i ⟨t + 1, ht⟩ := fun i => by
    simp only [d, mulVec_sub, Pi.sub_apply, mulVec_single, MulOpposite.op_one, one_smul, col_apply]
  have hv : ∀ i : Fin (N + 1), (tied (N := N) t *ᵥ d) i = if i.1 ≤ t then 1 / ((t:ℝ) + 1) else if i.1 = t + 1 then -1 else 0 := fun i => by
    rw [hP]; simp only [tied, Fin.ext_iff]
    by_cases a : i.1 ≤ t
    · have : i.1 ≠ t + 1 := by omega
      simp [a, this]
    · by_cases b : i.1 = t + 1
      · simp [b]
      · have : i.1 ≠ t := by omega
        simp [a, b, this]
  have hS : Belief.spread 0 (tied (N := N) t) d = ((t:ℝ) + 2) / (t + 1) := by
    have : d ⬝ᵥ tied t *ᵥ d = (tied t *ᵥ d) ⟨t, by omega⟩ - (tied (N := N) t *ᵥ d) ⟨t + 1, ht⟩ := by simp only [d, sub_dotProduct, single_one_dotProduct]
    rw [Belief.spread, this, hv, hv]; simp; field_simp; ring
  have hg : ∀ i : Fin (N + 1), Belief.gain 0 (tied t) d i = if i.1 ≤ t then 1 / ((t:ℝ) + 2) else if i.1 = t + 1 then -(((t:ℝ) + 1) / (t + 2)) else 0 := fun i => by
    rw [Belief.gain, Pi.smul_apply, hv, hS, smul_eq_mul]; split_ifs
    · field_simp
    · field_simp
    · rw [mul_zero]
  refine ⟨fun i hi => by rw [hg, ite_eq_left hi], ?_⟩
  have sym : ∀ i j, tied (N := N) t i j = tied t j i := fun i j => by simp only [tied, and_comm, eq_comm]
  ext i j
  have h6 : (vecMulVec (Belief.gain 0 (tied t) d) d * tied (N := N) t) i j = Belief.gain 0 (tied t) d i * (tied t *ᵥ d) j := by
    rw [vecMulVec_mul, vecMulVec_apply, vecMul, mulVec, dotProduct, dotProduct]
    congr 1; exact sum_congr rfl fun l _ => by rw [sym l j, mul_comm]
  rw [Belief.stepP, Belief.kda, Matrix.add_apply, Matrix.sub_mul, Matrix.one_mul, Matrix.sub_apply, h6, vecMulVec_apply, Pi.zero_apply, mul_zero, add_zero, hg, hv]
  simp only [tied, Fin.ext_iff]
  push_cast
  by_cases a : i.1 ≤ t <;> by_cases b : j.1 ≤ t
  · simp [a, b, Nat.le_succ_of_le a, Nat.le_succ_of_le b]; field_simp; ring
  · by_cases c : j.1 = t + 1
    · have : i.1 ≠ t + 1 := by omega
      simp [a, c, this, Nat.le_succ_of_le a]; field_simp; ring
    · have : ¬ j.1 ≤ t + 1 := by omega
      simp [a, b, c, this]
  · by_cases c : i.1 = t + 1
    · have : t + 1 ≠ j.1 := by omega
      simp [b, c, this, Nat.le_succ_of_le b]; field_simp; ring
    · have : ¬ i.1 ≤ t + 1 := by omega
      simp [a, b, c, this]
  · by_cases c : i.1 = t + 1 <;> by_cases e : j.1 = t + 1
    · simp [c, e]; field_simp; ring
    · have h3 : ¬ j.1 ≤ t + 1 := by omega
      simp [b, c, e, h3]
    · have h3 : ¬ i.1 ≤ t + 1 := by omega
      simp [a, c, e, h3]
    · have h3 : ¬ i.1 ≤ t + 1 := by omega
      simp [a, b, c, h3]
end OneWay

/-! ### Doubt kept in blocks -/

/-- What any rule can do at link `i` whose doubt is kept in blocks of `s` places: without error it writes nothing, and it writes only in the blocks of the link's two ends. -/
def InBlocks (s i : ℕ) (V W : ℕ → ℝ) : Prop := (V (i + 1) = V i → W = V) ∧ ∀ j, j / s ≠ i / s → j / s ≠ (i + 1) / s → W j = V j

/-- **News moves one block a pass**, in the order lived, whatever the rule does within its blocks, and however it changes from write to write. `V j m` are the claims in pass `j` after `m` of its `n` links, the farthest first. So `n` links take at least `n / s` passes. -/
theorem blocks {s n : ℕ} (V : ℕ → ℕ → ℕ → ℝ) (h0 : ∀ i, 1 ≤ i → V 0 0 i = 0) (hs : 0 < s)
    (write : ∀ j, ∀ m < n, InBlocks s (n - (m + 1)) (V j m) (V j (m + 1))) (next : ∀ j, V (j + 1) 0 = V j n) : ∀ j i, j < i / s → V j 0 i = 0 := by
  intro j
  induction j with
  | zero => intro i hi; exact h0 i (by by_contra h; have : i = 0 := by omega
                                       subst this; simp at hi)
  | succ j ih =>
    have key : ∀ m ≤ n, (∀ i, j + 1 < i / s → V j m i = 0) ∧ (j + 1 ≤ (n - m) / s → ∀ i, j < i / s → V j m i = 0) := fun m => by
      induction m with
      | zero => exact fun _ => ⟨fun i hi => ih i (by omega), fun _ => ih⟩
      | succ m im =>
        intro hm
        obtain ⟨hA, hB⟩ := im (by omega)
        obtain ⟨w1, w2⟩ := write j m (by omega)
        have e : n - (m + 1) + 1 = n - m := by omega
        rw [e] at w1 w2
        have mono : (n - (m + 1)) / s ≤ (n - m) / s := Nat.div_le_div_right (by omega)
        have up : (n - m) / s ≤ (n - (m + 1)) / s + 1 := by
          rw [← Nat.add_div_right _ hs]; exact Nat.div_le_div_right (by omega)
        by_cases h : j + 1 ≤ (n - (m + 1)) / s
        · have hB := hB (h.trans mono)
          have same : V j (m + 1) = V j m := w1 (by rw [hB _ (by omega), hB _ (by omega)])
          rw [same]; exact ⟨hA, fun _ => hB⟩
        · exact ⟨fun i hi => by rw [w2 i (by omega) (by omega)]; exact hA i hi, fun h' => absurd h' h⟩
    intro i hi
    rw [next]; exact (key n le_rfl).1 i hi

/-! ### Doubt kept in few directions -/

/-- A square table whose diagonal outweighs the rest of each row is not singular (Gershgorin). -/
lemma heavy {m : ℕ} (B : Matrix (Fin m) (Fin m) ℝ) (h : ∀ i, ∑ j ∈ univ.erase i, |B i j| < |B i i|) : B.det ≠ 0 := by
  intro h0
  obtain ⟨x, hx, hB⟩ := exists_mulVec_eq_zero_iff.2 h0
  obtain ⟨l, hl⟩ : ∃ l, x l ≠ 0 := by by_contra hn; push Not at hn; exact hx (funext hn)
  obtain ⟨i, _, hi⟩ := exists_max_image univ (fun j => |x j|) ⟨l, mem_univ l⟩
  have pos : 0 < |x i| := (abs_pos.2 hl).trans_le (hi l (mem_univ l))
  have h1 := congrFun hB i
  rw [mulVec, dotProduct, ← add_sum_erase _ _ (mem_univ i), Pi.zero_apply] at h1
  have h2 : |B i i| * |x i| ≤ (∑ j ∈ univ.erase i, |B i j|) * |x i| := by
    rw [← abs_mul, eq_neg_of_add_eq_zero_left h1, abs_neg, sum_mul]
    exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hi j (mem_univ j)) (abs_nonneg _))
  exact absurd (le_of_mul_le_mul_right h2 pos) (not_le.2 (h i))

/-- **One direction for each piece of news still out.** `m` ways gone, each with a start and an end of its own; what follows each end isn't known yet. Doubt is kept as one number a place and a rest `L`. If news at each end is to reach its own start for the most part, more than all it spills on, and that at every start, `L` has rank `m` or more. -/
theorem pending {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} (D : k → ℝ) (L : Matrix k k ℝ) (start last : Fin m → k) (apart : ∀ i j, start i ≠ last j)
    (reach : ∀ i, ∑ j ∈ univ.erase i, |(diagonal D + L) (start i) (last j)| < |(diagonal D + L) (start i) (last i)|) : m ≤ L.rank := by
  let B : Matrix (Fin m) (Fin m) ℝ := L.submatrix start last
  have hB : ∀ i j, (diagonal D + L) (start i) (last j) = B i j := fun i j => by simp [B, diagonal_apply_ne _ (apart i j)]
  have hd : B.det ≠ 0 := heavy B fun i => by simpa only [hB] using reach i
  have h1 : B.rank = m := by rw [rank_of_isUnit B ((isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 hd)), Fintype.card_fin]
  calc m = B.rank := h1.symm
    _ ≤ L.rank := by
      have : B = (1 : Matrix k k ℝ).submatrix start id * L * (1 : Matrix k k ℝ).submatrix id last := by
        ext i j; simp [B, Matrix.mul_apply, Matrix.one_apply]
      rw [this]; exact (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)

end FarCheap
end Bamdp

#print axioms Bamdp.FarCheap.one_link
#print axioms Bamdp.FarCheap.crawl
#print axioms Bamdp.FarCheap.reverse
#print axioms Bamdp.FarCheap.reverse_crawl
#print axioms Bamdp.FarCheap.trace
#print axioms Bamdp.FarCheap.one_way
#print axioms Bamdp.FarCheap.blocks
#print axioms Bamdp.FarCheap.pending
