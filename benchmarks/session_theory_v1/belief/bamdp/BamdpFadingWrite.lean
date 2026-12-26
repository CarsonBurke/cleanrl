import BamdpOnePass

/-!
# One write an act, with doubt that comes back

Setting of `BamdpKeyedLead` and `BamdpOnePass`: episodes, moves known, pay unknown and linear, `ε = 0`. For the critic a matrix and a vector, no list of acts, nothing read again. Two writes: (a) the key to its target as a number, (b) the key less the kept next key to the pay, as KTD does.

**In short.** One act deep, (a) has a bound with no schedule: a root of episodes times how far targets move (`one_deep`). It is worse than kept acts, and in one computed world this rule does lose like the root. For critics more acts deep there is no useful bound here, and no world where every fading fails. (b) must give doubt back too: without it, it locks in for ever (`locks_in`). For a WRITTEN key, what is so by today's hopes lies between today's word and the old number (`between`; at any depth, `deep`). Not for keys read from others (`elsewhere`). Names not found here are in `review/untilwrong/UntilWrongFading.lean`.

**(a), one act deep** (`Mem`, `write`). `P` is the doubt, `m` the weights. The write erases the doubt along the key and writes along `P a`. A key with doubt left is told the most there is, `D`.
* **All that is read together is of one age.** Targets are taken by the hopes of the day `s` when doubt last came back, so the pay's filter of that day is kept beside today's. As all only falls since, no key is told too little, whatever its parts and their signs (`told_over`). Mixed ages do tell too little, and own errors needn't show it (`two_days`; a run that loses for ever by it: `runs_low`).
* **The rule for letting go is its own errors.** They are added up; at `c` all doubt comes back. No rate is told.
* `one_deep`: too much told of own acts, in any run, so in the mean: `(|χ| D + c + D) (1 + √(n (G 0 - G n) / c))`, `n` episodes, `G 0 - G n` all that targets moved. It isn't circular: the targets are made of hopes, not of this critic.
* `moves_of`, `one_deep_root`: that move is at most `C |χ| D` where a few keys span the others with parts `C`. So `(2 |χ| + 1) D (1 + √(C n))`. `lacks_le`: what is lacked of any act is this and what the hopes were too high at the own act; the loss in pay adds what they were too high at the act after it (`real_lack`).
* The root is the rule's own (computed: one act best and falling evenly by `D / 2`, the others worth nothing, 10 keys: 27, 101, 331 episodes lost in `10³`, `10⁴`, `10⁵`). It isn't shown for every such memory. With one key an act a number that is only lowered needs no doubt back and no root (`one_backup`).

**(b)** 
* `between`: with next acts kept from an earlier day, the word today is at most what is so, the number of that day at least. The gap is the fall of the kept plan's own worth. So a written key owes doubt only for the fall of its own kept plan. A key read from written ones with parts `p` owes `∑ |p i| · gap i`, also where nothing it leads to has moved (`elsewhere`, `read_off`).
* `must_meet_next`: when it has fallen, the memory can't tell if another act at the next place is now better. Any rule, drawn or not, that goes by own keys, kept next keys, numbers and pays, and doesn't look up its own hopes for the other acts at the next place, does the act again and pays a quarter once in one body, or doesn't and pays it for ever in the other. One that looks loses nothing (`sees`).
* `locks_in`: the KTD write with no doubt back, any gain: a quarter an episode, for ever, own errors all 0. (a) gets this one right: its number still says 1, so the act is done again. In `must_meet_again` it is (b) that is right. Doubt that grows doesn't open the lock unless the choice reads it (`locks_in_any`).
* So it isn't the count of changes of the best act that costs, but the falls of kept plans. Two acts nearly alike may change places often and cost little (by hand).

**More acts deep.** By hand, not proved.
* Hold the hopes, keep a doubt for each number of acts left, and give doubt back above wherever a lower one is written. That is right, but writes are bounded only by `(1 + |χ|) ^ depth` for each letting go. With sure moves, written from the last act up, `H |χ|` do.
* If the critic's own doubts count as moves of the targets above, each act of depth multiplies. There the thought IS circular. Holding hopes cuts that at one act only.
* (b) passes news of the pay through all acts at once while kept plans stay best; (a) passes it one act a visit.

**Computed** in drawn worlds with `ε = 0` (jobs 47933, 47934; true pay filter, `Y` = .1; not the agent of `one_deep` but least squares over keys, fading each episode). Episodes lost in all, one error of the mean about a twentieth unless said. 20 places, 4 acts, 8 keys, 30 pays, 24 worlds; the last column 60 places, 24 keys, 80 pays, 12 worlds.

  | | `H = 5`, `10⁴` episodes | `H = 20`, `10⁴` | `H = 80`, `3000` | larger, `H = 20`, `10⁴` |
  |---|---|---|---|---|
  | kept acts read anew | 3.3 | 1.3 | .76 | 2.6 ± .2 |
  | (a), no fading | 3.3 | 1.5 | .93 | 3.6 |
  | (a), doubt back by own told moves, 30 | 3.7 | 1.35 | .86 | 3.4 |
  | the same, 300 | 215 ± 18 | 1.3 | .84 | 289 ± 22 |
  | (b), no fading | 46 ± 8 | 50 ± 10 | 17 ± 3 | 8.8 ± 1.6 |
  | (b), memory of 100 episodes | 7.2 | 8.5 | 9.1 | 12.2 ± .8 |
  | (b), doubt back by own told moves, 30 | 4.0 | 1.25 | .78 | 4.3 ± .8 |

  "By own told moves": the kept weights go down by `exp (- 30 · move)`, `move` the most any told worth has moved since the last episode, for each act left. No blow-up with depth is seen. (b) with it is as good as kept acts at `H = 20, 80` in the small worlds, not at `H = 5` nor in the larger ones. The 30 is still a number to be told, and ten times that can fail (for (b) 97 ± 9 at `H = 5`, 26 ± 2 in the larger).

**Sizes** of the bound, over `R N`, `H = 1000`, `D = R H`, `C = 1`, `c = |χ| D`. ONE act of an episode read by the critic; the others' bounds are for all acts. All but that one are planned exactly by hopes here, so this is the price of one act's critic, not of an agent to set beside `slots_loss`. Nothing is said before `(2 |χ| + 1)² C` episodes: about 5e5 acts for 10 keys, 1.7e7 for 64. With the pay's part as in `slots_loss`, `Y = .1`.

  | | `d = 10`: `10⁶` | `10⁷` | `10⁸` | `d = 64`: `10⁶` | `10⁷` | `10⁸` |
  |---|---|---|---|---|---|---|
  | critic, `one_deep_root` | .69 | .21 | .067 | 4.2 | 1.3 | .41 |
  | with the pay | .78 | .23 | .07 | 4.6 | 1.4 | .43 |
  | `slots_loss` | .16 | .026 | .005 | .86 | .14 | .03 |
  | `spanned_loss` | .11 | .020 | .005 | .51 | .10 | .022 |

What it does not say.
* `Falls` can be weakened: hopes may rise if they are never below the truth, and `G` then counts all falls (`one_deep_any`). `one_deep_root` still needs hopes that never rise; for a filter with chance in the pay the falls may add up like `√n` (rough, by hand).
* One act deep only, `ε = 0` only, episodes only. What follows the act must be read by hopes alone.
* Nothing says that (b) with the doubt of `between` has a bound, nor that a root is needed by the best memory of this kind.
* `must_meet_next` costs once for each fall; it is no world where every fading fails.

Not new in kind. Fading least squares for pay that drifts: Russac, Vernade, Cappe 2019; starting anew when errors add up is known there too. KTD: Geist, Pietquin 2010. From memory.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FadingWrite
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)

/-! ### One act deep: a matrix, a vector, and a sum of own errors -/

section OneDeep
variable {j : Type*} [Fintype j] [DecidableEq j]

/-- What is kept for the critic. `P`: the doubt, by direction. `m`: the weights. `s`: when the hopes were taken that it is written by. `w`: own errors since then. `r` only counts how often it was let go. -/
structure Mem (j : Type*) where
  P : Matrix j j ℝ
  m : j → ℝ
  s : ℕ
  w : ℝ
  r : ℕ

variable {D c : ℝ} {θ : ℕ → j → ℝ} {x : ℕ → j → ℝ} {K : Set (j → ℝ)} {G : ℕ → ℝ}

open Classical in
/-- **What is told** of a key: the weights' word, or the most there is where doubt is left. -/
noncomputable def told (D : ℝ) (σ : Mem j) (a : j → ℝ) : ℝ := if a ⬝ᵥ σ.P *ᵥ a = 0 then a ⬝ᵥ σ.m else D

open Classical in
/-- **The one write**, at the own act's key `a`. Where doubt is left: erase the doubt along the key, write the target by the hopes of `s` along the doubt for the key, `P a`, as the filter's gain is. Where none is left: add up by how much today's target is under what was told; when that comes to `c`, let all doubt back and take today's hopes. -/
noncomputable def write (c : ℝ) (θ : ℕ → j → ℝ) (t : ℕ) (a : j → ℝ) (σ : Mem j) : Mem j :=
  if a ⬝ᵥ σ.P *ᵥ a = 0 then
    (if c ≤ σ.w + (a ⬝ᵥ σ.m - a ⬝ᵥ θ (t + 1)) then ⟨1, 0, t + 1, 0, σ.r + 1⟩ else { σ with w := σ.w + (a ⬝ᵥ σ.m - a ⬝ᵥ θ (t + 1)) })
  else { σ with P := σ.P - (a ⬝ᵥ σ.P *ᵥ a)⁻¹ • vecMulVec (σ.P *ᵥ a) (σ.P *ᵥ a), m := σ.m + ((a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m) / (a ⬝ᵥ σ.P *ᵥ a)) • σ.P *ᵥ a }

/-- The memory after `t` episodes, whatever the own keys `x` were. `θ (t + 1)` is what is so by the hopes of the `t`-th. -/
noncomputable def kept (c : ℝ) (θ x : ℕ → j → ℝ) : ℕ → Mem j
  | 0 => ⟨1, 0, 0, 0, 0⟩
  | t + 1 => write c θ t (x t) (kept c θ x t)

/-- How the targets move: they only fall, for the keys there are, and by no more than `G` does. -/
structure Falls (K : Set (j → ℝ)) (D : ℝ) (θ : ℕ → j → ℝ) (G : ℕ → ℝ) : Prop where
  most : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t ≤ D
  least : ∀ a ∈ K, ∀ t, 0 ≤ a ⬝ᵥ θ t
  falls : ∀ a ∈ K, ∀ s t, s ≤ t → a ⬝ᵥ θ t ≤ a ⬝ᵥ θ s
  moves : ∀ a ∈ K, ∀ s t, s ≤ t → a ⬝ᵥ θ s - a ⬝ᵥ θ t ≤ G s - G t
  mono : ∀ s t, s ≤ t → G t ≤ G s

/-- What holds of the memory at `t`. -/
structure Right (c : ℝ) (θ : ℕ → j → ℝ) (G : ℕ → ℝ) (t : ℕ) (σ : Mem j) : Prop where
  symm : σ.Pᵀ = σ.P
  twice : σ.P * σ.P = σ.P
  reads : σ.P *ᵥ (θ σ.s - σ.m) = θ σ.s - σ.m
  past : σ.s ≤ t
  w0 : 0 ≤ σ.w
  wc : σ.w < c
  moved : σ.w ≤ (t - σ.s : ℝ) * (G σ.s - G t)
  few : c * (σ.r : ℝ) ^ 2 ≤ σ.s * (G 0 - G σ.s)

lemma form_sq {P : Matrix j j ℝ} (h1 : Pᵀ = P) (h2 : P * P = P) (a : j → ℝ) : a ⬝ᵥ P *ᵥ a = (P *ᵥ a) ⬝ᵥ (P *ᵥ a) := by
  conv_lhs => rw [← h2, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, h1]

lemma trace_nn {P : Matrix j j ℝ} (h1 : Pᵀ = P) (h2 : P * P = P) : 0 ≤ P.trace := by
  have e : P.trace = ∑ i, ∑ k, P i k ^ 2 := by
    conv_lhs => rw [← h2]
    refine sum_congr rfl fun i _ => ?_
    rw [diag_apply, Matrix.mul_apply]
    refine sum_congr rfl fun k _ => ?_
    rw [sq]; congr 1; exact congrFun (congrFun h1 i) k
  rw [e]; exact sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

lemma told_right {t : ℕ} {σ : Mem j} (h : Right c θ G t σ) {a : j → ℝ} (ha : a ⬝ᵥ σ.P *ᵥ a = 0) : a ⬝ᵥ σ.m = a ⬝ᵥ θ σ.s := by
  rw [form_sq h.symm h.twice] at ha
  have h1 : σ.P *ᵥ a = 0 := dotProduct_self_eq_zero.1 ha
  have h2 : a ⬝ᵥ (θ σ.s - σ.m) = 0 := by rw [← h.reads, dotProduct_mulVec, ← mulVec_transpose, h.symm, h1, zero_dotProduct]
  rw [dotProduct_sub] at h2; linarith

/-- **Never too little is told**, of any key there is, met or not, whatever its parts and their signs: what is read together is of one age, and since then all has only fallen. -/
theorem told_over (F : Falls K D θ G) {t t' : ℕ} (ht : t ≤ t') {σ : Mem j} (h : Right c θ G t σ) {a : j → ℝ} (ha : a ∈ K) : a ⬝ᵥ θ t' ≤ told D σ a := by
  unfold told; split_ifs with h1
  · rw [told_right h h1]; exact F.falls a ha _ _ (h.past.trans ht)
  · exact F.most a ha _

lemma told_most (F : Falls K D θ G) {t : ℕ} {σ : Mem j} (h : Right c θ G t σ) {a : j → ℝ} (ha : a ∈ K) : told D σ a ≤ D := by
  unfold told; split_ifs with h1
  · rw [told_right h h1]; exact F.most a ha _
  · exact le_rfl

lemma right_write (F : Falls K D θ G) (hc : 0 < c) {t : ℕ} {σ : Mem j} (h : Right c θ G t σ) {a : j → ℝ} (ha : a ∈ K) : Right c θ G (t + 1) (write c θ t a σ) := by
  have p := h.past
  have p' : (σ.s : ℝ) ≤ t := by exact_mod_cast p
  unfold write; split_ifs with h1 h2
  · -- let go
    rw [told_right h h1] at h2
    have e1 := F.moves a ha σ.s (t + 1) (by omega)
    have g1 := F.mono t (t + 1) (by omega); have g2 := F.mono σ.s t p; have g0 := F.mono 0 σ.s (by omega)
    have key : c ≤ ((t : ℝ) + 1 - σ.s) * (G σ.s - G (t + 1)) := by nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]
    refine ⟨transpose_one, one_mul 1, by simp, le_rfl, le_rfl, hc, by simp, ?_⟩
    simp only; push_cast
    set s : ℝ := (σ.s : ℝ) with hs; set τ : ℝ := (t : ℝ) + 1 - s; set g := G 0 - G (Mem.s σ); set f := G (Mem.s σ) - G (t + 1); set r : ℝ := (σ.r : ℝ) with hr
    have s0 : 0 ≤ s := Nat.cast_nonneg _
    have τ0 : 0 ≤ τ := by simp only [τ]; linarith
    have g3 : 0 ≤ g := by simp only [g]; linarith
    have f0 : 0 ≤ f := by simp only [f]; linarith
    have r0 : 0 ≤ r := Nat.cast_nonneg _
    have few : c * r ^ 2 ≤ s * g := h.few
    have q : 2 * (c * r) ≤ s * f + τ * g := by
      refine abs_le_of_sq_le_sq' (a := 2 * (c * r)) ?_ (by positivity) |>.2
      have q1 : c * r ^ 2 * c ≤ s * g * (τ * f) := mul_le_mul few key hc.le (by positivity)
      nlinarith [sq_nonneg (s * f - τ * g)]
    have e : ((t : ℝ) + 1) * (G 0 - G (t + 1)) = (s + τ) * (g + f) := by simp only [τ, g, f]; ring
    rw [e]; nlinarith
  · -- one more own error
    rw [told_right h h1] at h2 ⊢
    have e0 := F.falls a ha σ.s (t + 1) (by omega)
    have e1 := F.moves a ha σ.s (t + 1) (by omega)
    have g1 := F.mono t (t + 1) (by omega)
    refine ⟨h.symm, h.twice, h.reads, by simp only; omega, by simp only; linarith [h.w0], by simpa using h2, ?_, h.few⟩
    simp only; push_cast
    nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]
  · -- a write
    set q := a ⬝ᵥ σ.P *ᵥ a with hq
    set f := σ.P *ᵥ a with hf
    have ff : f ⬝ᵥ f = q := (form_sq h.symm h.twice a).symm
    have Pf : σ.P *ᵥ f = f := by rw [hf, mulVec_mulVec, h.twice]
    have fP : f ᵥ* σ.P = f := by rw [← mulVec_transpose, h.symm, Pf]
    have g1 := F.mono t (t + 1) (by omega); have g2 := F.mono σ.s t p
    have az : f ⬝ᵥ (θ σ.s - σ.m) = a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m := by
      rw [hf, ← dotProduct_sub, ← h.reads, dotProduct_mulVec a, ← mulVec_transpose, h.symm, dotProduct_mulVec, ← mulVec_transpose, h.symm, mulVec_mulVec, h.twice]
    refine ⟨?_, ?_, ?_, by simp only; omega, h.w0, h.wc, ?_, h.few⟩
    · simp only [transpose_sub, transpose_smul, transpose_vecMulVec, h.symm]
    · simp only [sub_mul, mul_sub, h.twice, smul_mul_assoc, mul_smul_comm, mul_vecMulVec, vecMulVec_mul, Pf, fP]
      rw [vecMulVec_mulVec, ff]
      ext i i'; simp [vecMulVec_apply, h1]
    · simp only
      have e : θ σ.s - (σ.m + ((a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m) / q) • f) = (θ σ.s - σ.m) - ((a ⬝ᵥ θ σ.s - a ⬝ᵥ σ.m) / q) • f := by abel
      rw [e, sub_mulVec, mulVec_sub, mulVec_smul, h.reads, Pf, smul_mulVec, vecMulVec_mulVec, dotProduct_sub, dotProduct_smul, ff, az]
      ext i; simp [h1]
    · simp only; push_cast
      nlinarith [h.moved, mul_nonneg (sub_nonneg.2 p') (sub_nonneg.2 g1)]

theorem right_kept (F : Falls K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) : ∀ t, Right c θ G t (kept c θ x t)
  | 0 => ⟨transpose_one, one_mul 1, by simp [kept], le_rfl, le_rfl, hc, by simp [kept], by simp [kept]⟩
  | t + 1 => right_write F hc (right_kept F hc hx t) (hx t)

/-- What is told too much of the own acts, in all. -/
noncomputable def tooMuch (D c : ℝ) (θ x : ℕ → j → ℝ) (n : ℕ) : ℝ := ∑ t ∈ range n, (told D (kept c θ x t) (x t) - x t ⬝ᵥ θ (t + 1))

lemma tooMuch_le (F : Falls K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) (n : ℕ) :
    tooMuch D c θ x n ≤ (Fintype.card j * D + c + D) * (kept c θ x n).r + (Fintype.card j - (kept c θ x n).P.trace) * D + (kept c θ x n).w := by
  induction n with
  | zero => simp [tooMuch, kept]
  | succ n ih =>
    have h := right_kept (c := c) F hc hx n
    have h' := right_kept (c := c) F hc hx (n + 1)
    have t0 := trace_nn h.symm h.twice
    have D0 : 0 ≤ D := (F.least _ (hx n) 0).trans (F.most _ (hx n) 0)
    have b1 := told_most F h (hx n); have b2 := F.least _ (hx n) (n + 1)
    rw [tooMuch, sum_range_succ, ← tooMuch]
    set σ := kept c θ x n with hσ
    have e : kept c θ x (n + 1) = write c θ n (x n) σ := rfl
    rw [e]; unfold write told at *
    split_ifs with h1 h2
    · rw [ite_eq_left h1] at b1
      simp only [trace_one, sub_self, zero_mul, add_zero]; push_cast
      nlinarith [mul_nonneg t0 D0, h.wc]
    · simp only; linarith
    · rw [ite_eq_right h1] at b1
      have e2 : (σ.P - (x n ⬝ᵥ σ.P *ᵥ x n)⁻¹ • vecMulVec (σ.P *ᵥ x n) (σ.P *ᵥ x n)).trace = σ.P.trace - 1 := by
        rw [trace_sub, trace_smul, trace_vecMulVec, ← form_sq h.symm h.twice, smul_eq_mul, inv_mul_cancel₀ h1]
      simp only [e2]; linarith

/-- **One write an act, with doubt that comes back by the agent's own errors.** `n` episodes, one act of each read by the critic. What it tells too much of the own acts is `|χ| + 1` times the most there is, and as much again for each time it lets go; and that is as often as the root of `n (G 0 - G n) / c`, with `G 0 - G n` all that targets moved. No rate is told, and `G` isn't known to it. -/
theorem one_deep (F : Falls K D θ G) (hc : 0 < c) (hx : ∀ t, x t ∈ K) (n : ℕ) :
    tooMuch D c θ x n ≤ (Fintype.card j * D + c + D) * (1 + √(n * (G 0 - G n) / c)) := by
  have h := right_kept (c := c) F hc hx n
  have D0 : 0 ≤ D := (F.least _ (hx n) 0).trans (F.most _ (hx n) 0)
  have t0 := trace_nn h.symm h.twice
  have r1 : ((kept c θ x n).r : ℝ) ≤ √(n * (G 0 - G n) / c) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [le_div_iff₀ hc]
    have g1 := F.mono 0 (kept c θ x n).s (by omega); have g2 := F.mono _ _ h.past
    calc _ = c * ((kept c θ x n).r : ℝ) ^ 2 := by ring
      _ ≤ _ := h.few
      _ ≤ _ := mul_le_mul (by exact_mod_cast h.past) (by linarith) (by linarith) (Nat.cast_nonneg _)
  have h1 := tooMuch_le (c := c) F hc hx n
  have h2 := mul_le_mul_of_nonneg_left r1 (by positivity : 0 ≤ Fintype.card j * D + c + D)
  nlinarith [h.wc, mul_nonneg t0 D0]

/-- **How far targets can move in all**: `C` times the most there is for each of a few keys that all others are read from, parts at most `C`. Nothing rises, so each of the few comes down once. -/
theorem moves_of {ι : Type*} [Fintype ι] {B : ι → j → ℝ} {C : ℝ} (hB : ∀ i, B i ∈ K) (span : ∀ a ∈ K, ∃ p : ι → ℝ, (∀ i, |p i| ≤ C) ∧ a = ∑ i, p i • B i) (hC : 0 ≤ C)
    (most : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t ≤ D) (least : ∀ a ∈ K, ∀ t, 0 ≤ a ⬝ᵥ θ t) (falls : ∀ a ∈ K, ∀ s t, s ≤ t → a ⬝ᵥ θ t ≤ a ⬝ᵥ θ s) :
    Falls K D θ (fun t => C * ∑ i, B i ⬝ᵥ θ t) ∧ ∀ n, C * ∑ i, B i ⬝ᵥ θ 0 - C * ∑ i, B i ⬝ᵥ θ n ≤ C * (Fintype.card ι * D) := by
  refine ⟨⟨most, least, falls, fun a ha s t hst => ?_, fun s t hst => mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => falls _ (hB i) s t hst) hC⟩, fun n => ?_⟩
  · obtain ⟨p, hp, rfl⟩ := span a ha
    rw [← mul_sub, ← sum_sub_distrib, sum_dotProduct, sum_dotProduct, ← sum_sub_distrib, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_sub]
    exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans (hp i)) (sub_nonneg.2 (falls _ (hB i) s t hst))
  · rw [← mul_sub, ← sum_sub_distrib]
    refine mul_le_mul_of_nonneg_left ((sum_le_sum fun i _ => (by linarith [most _ (hB i) 0, least _ (hB i) n] : B i ⬝ᵥ θ 0 - B i ⬝ᵥ θ n ≤ D)).trans_eq (by simp)) hC

/-- Both together, letting go at `|χ|` times the most there is: `(2 |χ| + 1) D (1 + √(C n))`. -/
theorem one_deep_root {B : j → j → ℝ} {C : ℝ} [Nonempty j] (hD : 0 < D) (hB : ∀ i, B i ∈ K) (span : ∀ a ∈ K, ∃ p : j → ℝ, (∀ i, |p i| ≤ C) ∧ a = ∑ i, p i • B i) (hC : 0 ≤ C)
    (most : ∀ a ∈ K, ∀ t, a ⬝ᵥ θ t ≤ D) (least : ∀ a ∈ K, ∀ t, 0 ≤ a ⬝ᵥ θ t) (falls : ∀ a ∈ K, ∀ s t, s ≤ t → a ⬝ᵥ θ t ≤ a ⬝ᵥ θ s) (hx : ∀ t, x t ∈ K) (n : ℕ) :
    tooMuch D (Fintype.card j * D) θ x n ≤ (2 * Fintype.card j + 1) * D * (1 + √(C * n)) := by
  obtain ⟨F, hF⟩ := moves_of hB span hC most least falls
  have d0 : (0 : ℝ) < Fintype.card j := Nat.cast_pos.2 Fintype.card_pos
  refine (one_deep F (by positivity) hx n).trans ?_
  have : √(n * (C * ∑ i, B i ⬝ᵥ θ 0 - C * ∑ i, B i ⬝ᵥ θ n) / (Fintype.card j * D)) ≤ √(C * n) := by
    refine Real.sqrt_le_sqrt ?_
    rw [div_le_iff₀ (by positivity)]
    have := mul_le_mul_of_nonneg_left (hF n) (Nat.cast_nonneg (α := ℝ) n)
    linarith
  calc _ ≤ (Fintype.card j * D + Fintype.card j * D + D) * (1 + √(C * n)) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ = _ := by ring

/-- **What the agent lacks of any act there is**: what hope and critic told too much of its own. `u` the hopes, `r` the pay, `χ` the keys. -/
theorem lacks_le {A : Type*} (F : Falls K D θ G) {t : ℕ} {σ : Mem j} (h : Right c θ G t σ) {χ : A → j → ℝ} (hχ : ∀ a, χ a ∈ K) {u r : A → ℝ} (hu : ∀ a, r a ≤ u a) {own : A}
    (best : ∀ a, u a + told D σ (χ a) ≤ u own + told D σ (χ own)) (a : A) :
    (r a + χ a ⬝ᵥ θ (t + 1)) - (r own + χ own ⬝ᵥ θ (t + 1)) ≤ (u own - r own) + (told D σ (χ own) - χ own ⬝ᵥ θ (t + 1)) := by
  linarith [best a, hu a, told_over F (Nat.le_succ t) h (hχ a)]
end OneDeep

/-! ### The key less the next key -/

section NextKey
variable {P A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q₀ : Map P A X}

/-- **What the kept next act leaves open.** `f` is what was told of the acts at the next places when the key was written, `π` the best of them then, `f'` what is told today, nowhere more. The word of the kept next act today is never above what is so, the number kept then never below. They differ by how far the kept plan ITSELF has fallen, no more and no less: if it hasn't, the old word is right, whatever else has moved. -/
theorem between {f f' : P → A → ℝ} (h : ∀ y b, f' y b ≤ f y b) {π : P → A} (hπ : ∀ y, f y (π y) = top f y) (x : P) (a : A) :
    ahead Q₀ (fun y => f' y (π y)) x a ≤ ahead Q₀ (top f') x a ∧ ahead Q₀ (top f') x a ≤ ahead Q₀ (top f) x a ∧
      ahead Q₀ (top f) x a - ahead Q₀ (fun y => f' y (π y)) x a = ahead Q₀ (fun y => f y (π y) - f' y (π y)) x a := by
  refine ⟨ahead_mono (fun y => le_top f' y (π y)) x a, ahead_mono (fun y => sup'_le _ _ fun b _ => (h y b).trans (le_top f y b)) x a, ?_⟩
  simp only [ahead, ← sum_sub_distrib, ← mul_sub, hπ]

/-- What the two acts of the room are told to be worth. At first the first is hoped to pay 1. The second pays a half, or in the TWIN nothing. -/
noncomputable def room (y : ℝ) (t : Bool) (b : Fin 2) : ℝ := if b = 0 then y else if t then 0 else 1 / 2

/-- At the door: the first act leads to the room, the second pays a quarter. What each is worth once the room's first act is known to pay nothing. -/
noncomputable def door (t : Bool) (a : Fin 2) : ℝ := if a = 0 then top (fun _ : Unit => room 0 t) () else 1 / 4

/-- What is seen at an own act: which act of the room is best today, by number, so its key; and what that is worth. -/
noncomputable def seen (t : Bool) (y : ℝ) (a : Fin 2) : Option (Fin 2 × ℝ) := if a = 0 then some (best (fun _ : Unit => room y t) (), top (fun _ : Unit => room y t) ()) else none

/-- An agent that keeps ALL it did, with the next act kept and its worth, and does by it what it likes. What it lacks of the best act. -/
noncomputable def lacks (t : Bool) (σ : List (Fin 2 × Option (Fin 2 × ℝ)) → Fin 2) : ℕ → List (Fin 2 × Option (Fin 2 × ℝ)) → ℝ
  | 0, _ => 0
  | n + 1, h => (top (fun _ : Unit => door t) () - door t (σ h)) + lacks t σ n ((σ h, seen t 0 (σ h)) :: h)

lemma tops (t : Bool) (y : ℝ) : top (fun _ : Unit => room y t) () = max y (if t then 0 else 1 / 2) := by
  refine le_antisymm (sup'_le _ _ fun a _ => ?_) (max_le ?_ ?_)
  · fin_cases a <;> simp [room]
  · exact le_trans (le_of_eq (by simp [room])) (le_top _ () 0)
  · exact le_trans (le_of_eq (by simp [room])) (le_top _ () 1)

lemma door_top (t : Bool) : top (fun _ : Unit => door t) () = if t then 1 / 4 else 1 / 2 := by
  have h := tops t 0
  refine le_antisymm (sup'_le _ _ fun a _ => ?_) ?_
  · fin_cases a <;> cases t <;> simp [door, h]; norm_num
  · refine le_trans (le_of_eq ?_) (le_top _ () (if t then 1 else 0))
    cases t <;> simp [door, h]

/-- **The key less the next key must meet acts again too.** Two bodies. While the room's first act is hoped to pay 1, an act at the door shows the same in both: the same next act, the same number (first line). Then the first act is known to pay nothing, the same news in both. The kept next key says so of the first act at the door; it doesn't say whether another act of the room is now better. So ANY memory of own keys, kept next keys, numbers and pays, with any fading, does the act again and pays for it in the one, or doesn't and pays for ever in the other. -/
theorem must_meet_next (σ : List (Fin 2 × Option (Fin 2 × ℝ)) → Fin 2) (n : ℕ) (h : List (Fin 2 × Option (Fin 2 × ℝ))) :
    (∀ a, seen true 1 a = seen false 1 a) ∧ (1 / 4 ≤ lacks true σ n h ∨ (n : ℝ) / 4 ≤ lacks false σ n h) := by
  have t1 := tops true 0; have t2 := tops false 0
  constructor
  · intro a
    have b : ∀ t, best (fun _ : Unit => room 1 t) () = 0 := fun t => by
      by_contra e
      have h1 := Episodes.best_top (fun _ : Unit => room 1 t) ()
      rw [tops t 1] at h1
      have h2 : best (fun _ : Unit => room 1 t) () = 1 := by
        have := (best (fun _ : Unit => room 1 t) ()).isLt; ext; simp; have : (best (fun _ : Unit => room 1 t) ()).val ≠ 0 := fun h => e (Fin.ext h)
        omega
      rw [h2] at h1; cases t <;> simp [room] at h1; norm_num at h1
    unfold seen; rw [b, b, tops true 1, tops false 1]; norm_num
  · have nn : ∀ t n h, 0 ≤ lacks t σ n h := fun t n => by
      induction n with
      | zero => intro h; exact le_rfl
      | succ n ih => intro h; exact add_nonneg (sub_nonneg.2 (le_top (fun _ : Unit => door t) () _)) (ih _)
    induction n generalizing h with
    | zero => right; simp [lacks]
    | succ n ih =>
      by_cases ha : σ h = 0
      · left
        have h1 : top (fun _ : Unit => door true) () - door true (σ h) = 1 / 4 := by rw [door_top, ha]; simp [door, t1]
        rw [lacks, h1]; linarith [nn true n ((σ h, seen true 0 (σ h)) :: h)]
      · have ha' : σ h = 1 := by
          have := (σ h).isLt; ext; simp; have : (σ h).val ≠ 0 := fun h' => ha (Fin.ext h')
          omega
        have h1 : top (fun _ : Unit => door false) () - door false (σ h) = 1 / 4 := by rw [door_top, ha']; simp [door]; norm_num
        have same : seen true 0 (σ h) = seen false 0 (σ h) := by rw [ha']; simp [seen]
        rcases ih ((σ h, seen true 0 (σ h)) :: h) with h2 | h2
        · left; rw [lacks]; linarith [sub_nonneg.2 (le_top (fun _ : Unit => door true) () (σ h))]
        · right; rw [lacks, h1, ← same]; push_cast; linarith

/-- The word of the kept next act `z` for the first act at the door; the second is told right. -/
noncomputable def word (z : Fin 2) (a : Fin 2) : ℝ := if a = 0 then room 0 false z else 1 / 4

/-- **Without doubt that comes back it locks in.** The body where the room's second act pays a half. `M` is all the agent keeps, `z` the kept next act its word goes by; it does what it is told most of. An own act's write may change `M` in any way, but not where the own act's word was right and its next act still best (`calm`): so for any gain. Kept from the time the first was hoped to pay 1, the word at the door is 0, the other act's a quarter; each own error from then on is nothing, and a quarter is lost for ever. -/
theorem locks_in {M : Type*} (z : M → Fin 2) (wr : M → Fin 2 → M) (calm : ∀ μ, wr μ 1 = μ) {μ : M} (hμ : z μ = 0) (n : ℕ) :
    let own := fun μ => best (fun _ : Unit => word (z μ)) ()
    let go := fun t => (fun μ => wr μ (own μ))^[t] μ
    ∑ t ∈ range n, (top (fun _ : Unit => door false) () - door false (own (go t))) = n * (1 / 4) ∧ ∀ t, word (z (go t)) (own (go t)) = door false (own (go t)) := by
  intro own go
  have o : own μ = 1 := by
    by_contra e
    have h0 : own μ = 0 := by
      have := (own μ).isLt; ext; simp; have : (own μ).val ≠ 1 := fun h' => e (Fin.ext h')
      omega
    have h1 := Episodes.best_top (fun _ : Unit => word (z μ)) ()
    have h2 := le_top (fun _ : Unit => word (z μ)) () 1
    change word (z μ) (own μ) = _ at h1
    rw [← h1, h0, hμ] at h2; simp [word, room] at h2; norm_num at h2
  have st : ∀ t, go t = μ := fun t => by
    induction t with
    | zero => rfl
    | succ t ih => simp only [go, Function.iterate_succ_apply'] at ih ⊢; rw [ih, o, calm]
  constructor
  · rw [sum_congr rfl fun t _ => by rw [st t, o, door_top], sum_const, card_range, nsmul_eq_mul]; simp [door]; norm_num
  · intro t; rw [st t, o]; simp [word, door]
end NextKey

/-! ### The number written today, beside numbers of another day -/

section Ages
/-- **Own errors don't show it all, if targets of two days are read together.** Keys `a`, `b` and `c = 2 b - a`; worth at first 1, 3/4, 1/2, then `a` falls to 0, `b` with it to 1/4, `c` stays (first line: one set of weights each time, and nothing rises). `a` was written before, `b` after, each right on its day. The weights then tell `c` a half less than nothing, a full 1 too little, and are right at `b`: if `b` is what is done, no own error is ever seen. In `one_deep` both are written by the hopes of one day. -/
theorem two_days : let a : Fin 2 → ℝ := ![1, 0]; let b : Fin 2 → ℝ := ![0, 1]; let c : Fin 2 → ℝ := 2 • b - a
    (∃ θ θ' : Fin 2 → ℝ, (a ⬝ᵥ θ = 1 ∧ b ⬝ᵥ θ = 3 / 4 ∧ c ⬝ᵥ θ = 1 / 2) ∧ (a ⬝ᵥ θ' = 0 ∧ b ⬝ᵥ θ' = 1 / 4 ∧ c ⬝ᵥ θ' = 1 / 2)) ∧
      ∀ m : Fin 2 → ℝ, a ⬝ᵥ m = 1 → b ⬝ᵥ m = 1 / 4 → c ⬝ᵥ m = -(1 / 2) := by
  refine ⟨⟨![1, 3 / 4], ![0, 1 / 4], ?_, ?_⟩, fun m h1 h2 => ?_⟩
  · simp [dotProduct, Fin.sum_univ_two]; norm_num
  · simp [dotProduct, Fin.sum_univ_two]; norm_num
  · simp [dotProduct, Fin.sum_univ_two] at h1 h2 ⊢; rw [h1, h2]; norm_num
end Ages
end FadingWrite
end Bamdp

#print axioms Bamdp.FadingWrite.told_over
#print axioms Bamdp.FadingWrite.one_deep
#print axioms Bamdp.FadingWrite.moves_of
#print axioms Bamdp.FadingWrite.one_deep_root
#print axioms Bamdp.FadingWrite.lacks_le
#print axioms Bamdp.FadingWrite.between
#print axioms Bamdp.FadingWrite.must_meet_next
#print axioms Bamdp.FadingWrite.locks_in
#print axioms Bamdp.FadingWrite.two_days
