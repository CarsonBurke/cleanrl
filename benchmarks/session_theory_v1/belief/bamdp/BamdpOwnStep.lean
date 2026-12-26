import BamdpOwnDoubt

/-!
# The step a doubt sets for itself

`OwnDoubt.own_step`: a plain write at the key `f` with step `β |f|² = q / (V + q)`, `q = f · C f` what the memory claims to have wrong there, `V` the noise. No step size, no length of life, no matrix in the write; `C` is what it costs to know `q`. Everything here follows `C` along a list of keys, so it holds for any keys, whoever chose them and by whatever. What `C` then says of the error is another matter (4).

**1. What it is worth.**
* `best`: any other step leaves more of `tr C` after this pay, by `|f|² (V + q)` times the square of how far it is off. It is the best plain write at each pay, by itself. `not_ahead`: over two pays it isn't, and over a life neither: with `V` told four times too small, so with larger steps, `C / P` ended at 1.70 where it was 1.85 (`d = 64`, weights `1 / i`, `10⁴` pays).
* `rough` (`lo = 1`): `∑ q² / (V + q) ≤ B tr C₀` for any keys with `|f|² ≤ B`. `spent`: so `∑ q ≤ T + √(T V N)`, `T = B tr C₀`.

**2. Beside the filter.** Its `∑ q / (V + q)` is at most `d log (1 + N B c / (d V))` or so (`BamdpFar.mends`, `BamdpLifeList.bits_le`).
* `same`: at a key that `C` only stretches the step is the filter's own. So for keys at right angles the two are one, and `d log N` holds.
* `turning`: **in general it doesn't, and `√(T V N)` is the right order.** From an even prior, in two directions already, there are keys at which `own_step` reads `√(c V N / 2)` in all. They turn slowly: each is a little off what is known, and the write moves the doubt on to what is at right angles to it, where the filter would have used what the two have in common. So `C / P` has no bound: from the two sums it must reach `√N / log N` or so (by hand).
* **Sizes** (`V = c = 1`, worked out, mlq job 47888): the turning keys have `C / P` of 10, 33, 105 at worst after `10³`, `10⁴`, `10⁵` pays, about `√(N / 10)`. Keys drawn at random, `10⁴` pays, mean and worst of 400 keys: even keys 1.00 and 1.0 (`d = 10`), 1.02 and 1.0 (`d = 64`); weights `1 / i`: 1.26 and 1.7 (`d = 10`), 1.85 and 3.1 (`64`), 2.06 and 3.9 (`256`), still rising in the last two. Whether random keys of uneven weight have `d log N` I don't know.

**3. The doubt read roughly, `κ q` for `q`.**
* `rough`: with `lo ≤ κ ≤ 2 - lo` at each key all of 1 holds with `T / lo` for `T`. Too small by any factor only slows it. `stuck`: **too large by more than 2 is another thing**: from `q ≤ V (κ - 2) / κ` on, no write there brings `C` lower.
* **`r` columns in place of `q`**, each told noise by a step they set themselves. There is no theorem on them: the steps hang on their own draw, so `OwnDoubt.second_step` and `which` don't apply. Worked out (jobs 47888 to 47893, one seed), after `10⁴` pays. "Says" is what the columns read over the `C` that their steps truly leave, in the mean over 400 keys.

      d, keys                exact   r = 4        r = 16       r = 64       r = 256
      10, even        C / P  1.00    2.98         1.11         1.04         1.01
                      says           0.21         0.75         0.93         0.97
      64, even        C / P  1.02    1.94         1.15         1.06         1.03
                      says           0.27         0.85         0.94         0.99
      64, 1 / i       C / P  1.85    2.94         2.01         1.92         1.87
                      says           0.44         0.80         0.94         0.97
      256, 1 / i      C / P  2.06    2.65         2.20         2.11         2.07
                      says           0.55         0.85         0.93         0.98
      64, picked      C / P  1.42    3.81         2.27         1.69         1.50
                      says           0.07         0.29         0.68         0.87

  Keys given beforehand: the columns say too little, by a fifth or so at 16, and the write hardly suffers; the steps don't stop. **Picked** is an agent that asks, out of 16 keys, for the one its columns doubt most: there 16 columns say 0.59, 0.39, 0.29 of what is so after 100, `10³`, `10⁴` pays, and 4 say 0.33, 0.17, 0.07. So with few columns such an agent does come to believe itself too much, more so with time; with 64 it was 0.84, 0.70, 0.68. At single keys it is worse: 0.21 at the least with 16 columns and even keys, 0.06 when picked. To halve the reading for safety against `stuck` made things worse (`C / P` 1.61 for 1.15 at `d = 64`).
* **The step asks for one number, `q` at the key now written, and not for a doubt at all acts.** So columns have cheaper rivals. Jobs 47896 to 47899, one draw of the keys: the true error of `m` over the filter's after `10⁴` pays, 64 lives, `d = 64` (last column 256). *Turned*: the first half of life has keys in one half of the directions only, the second in the other. "One number": `tr C` spread evenly, `q = |f|² tr C / d`, taken down as `best` says. "Kept `j`": `j` directions of `C`, and one number for the rest.

      where q comes from       numbers     even    1 / i   turned  | d = 256, 1 / i
      exact C                  d²          1.02    1.89    1.00    | 2.06
      columns, r = 4           4 d         1.75    3.01    1.79    | 2.70
      columns, r = 16          16 d        1.14    2.15    1.17    | 2.20
      one number               1           1.02    2.66    9.81    | 2.15
      kept 4                   4 d + 5     1.02    2.16    8.92    | 2.04
      kept 16                  16 d + 17   1.02    1.94    5.18    | 2.00
      errors seen, last 1/4    1           2.85    3.26    3.99    | 2.28
      errors seen, last 1000   1           3.53    3.65    3.77    | 2.15
      the same, V told 0.9     1           15.5    17.0    16.9    | 4.51
      fixed step 0.1           0           8.22    8.52    8.09    | 3.00
      kept 4, filter's gain    4 d + 5     1.02    1.57    9.11    | 1.67
      kept 16, filter's gain   16 d + 17   1.01    1.11    6.22    | 1.34

  ("The same" is the last quarter.) **The errors lately seen don't do.** `q` is their mean square less `V`; over `H` pays that is uncertain by `V √(2 / H)`, and `q` itself is about `d V / n`. So it is lost in the noise from about `n = d² / 8` on (by hand: 500 for `d = 64`, 8000 for 256; the runs fit), the steps stay too large (0.024 for 0.006 at the end), and `V` off by a tenth sets a floor. Until then it is nearly as good as the rest. Bins of like keys made it worse. **One number does as well as `C` where keys are even and nothing new comes**, better than 16 columns. **If the directions are kept anyway, the filter's gain by them beats the plain write with the exact `C`** where keys are uneven. **Columns are the best of these for their size where keys turn to something new late**: they know that nothing was written there, the one number doesn't. Then 200 pays after the turn the one number is at 5.4, 16 columns at 1.2. 16 kept directions are fewer than the 32 that life had there; I expect enough of them to do as well, not tried.
* `wrong`: noise or prior told wrong. If the true ones are at most `ρ` times those told, the true `C` is at most `ρ` times the claimed one, for any steps. `V` told `λ` times too large is, for the steps, a prior told `λ` times too small. Worked out: claims off by the factor told and no more, `C / P` at most 3.1 for `λ = 4` and 2.0 for `λ = 1 / 4` after `10⁴` pays (`d = 256`, `1 / i`, job 47893).

**4. Keys chosen by the agent on its record.** True: 1, 2 and 3 to the letter, as `C`, `q`, the steps and `P` hang on the keys only. `below`: `x · P x ≤ x · C x` at every `x`, always, so for a Gaussian prior and noise, both told right, the claimed doubt is never below the exact one. (`C` itself; what columns say can be.) Not true: that `C` is the mean square of what `m` has wrong.
* Given the record that is `x · P x + (x · (s - m))²`, `s` the filter's mean, for a Gaussian prior and noise. The second part can be worked out from the record, and `C` doesn't hold it. With keys given beforehand it is `C - P` in the mean over records (`Told.apart`); an agent that picks by its record can pick where it is large. How large it can get I don't have.
* `chosen`: a small case, signs and not Gaussian: `5 / 9` is wrong where `5 / 12` is claimed. (In one direction and with Gaussian law nothing goes wrong: there `m` is `s`.)
* So `spent` bounds the doubts an agent spends, on its own way too. It is no bound on its loss, as long as nothing says that they are large enough.

Not new, from memory and not looked up: `own_step` is the best step of normalised least mean squares with a variable step, error power over error power and noise (Slock 1993; Shin, Sayed, Song 2004), and `best` is their reason for it. The sum in `rough` is telescoping. Low rank and one number for the rest is a known way to keep a covariance small, also from memory. I haven't seen `turning` put down, nor `rough` and `stuck` in this form, but haven't searched.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OwnStep
open HeldPlan OwnDoubt

variable {k : Type*} [Fintype k] [DecidableEq k] {V B : ℝ} {C P : Matrix k k ℝ} {f : k → ℝ}

/-- Nothing reads below nought. -/
def Pos (C : Matrix k k ℝ) : Prop := ∀ x, 0 ≤ x ⬝ᵥ C *ᵥ x

/-- **The step**, when the doubt at the key is taken to be `κ` times what it is. `κ = 1`: `OwnDoubt.own_step`. -/
noncomputable def pace (V : ℝ) (C : Matrix k k ℝ) (f : k → ℝ) (κ : ℝ) : ℝ := κ * (f ⬝ᵥ C *ᵥ f) / ((f ⬝ᵥ f) * (V + κ * (f ⬝ᵥ C *ᵥ f)))

/-! ### One write -/

lemma Pos.moved (h : Pos C) (hV : 0 ≤ V) (β : ℝ) (f : k → ℝ) : Pos (moved β V C f) := fun x => by
  rw [moved_form]; have := h (x - (β * (f ⬝ᵥ x)) • f); positivity

lemma Pos.trace (h : Pos C) : 0 ≤ C.trace := sum_nonneg fun i _ => by simpa using h (Pi.single i 1)

/-- What one plain write does to the whole of the doubt. -/
lemma trace_moved (β V : ℝ) (C : Matrix k k ℝ) (f : k → ℝ) : (moved β V C f).trace = C.trace - 2 * β * (f ⬝ᵥ C *ᵥ f) + β ^ 2 * (f ⬝ᵥ f) * (V + f ⬝ᵥ C *ᵥ f) := by
  have e1 : (vecMulVec f f * C).trace = f ⬝ᵥ C *ᵥ f := by rw [vecMulVec_mul, trace_vecMulVec, dotProduct_comm, ← dotProduct_mulVec]
  have e2 : (C * vecMulVec f f).trace = f ⬝ᵥ C *ᵥ f := by rw [trace_mul_comm, e1]
  have e3 : (vecMulVec f f * C * vecMulVec f f).trace = (f ⬝ᵥ f) * (f ⬝ᵥ C *ᵥ f) := by
    rw [trace_mul_comm, ← Matrix.mul_assoc, vecMulVec_mul_vecMulVec, vecMulVec_smul, smul_mul_assoc, trace_smul, e1, smul_eq_mul]
  have e : moved β V C f = C - β • (vecMulVec f f * C) - β • (C * vecMulVec f f) + β ^ 2 • (vecMulVec f f * C * vecMulVec f f) + (β ^ 2 * V) • vecMulVec f f := by
    rw [moved]; simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, smul_mul_assoc, mul_smul_comm, smul_sub, smul_smul, sq]; abel
  rw [e]; simp only [trace_add, trace_sub, trace_smul, smul_eq_mul, e1, e2, e3, trace_vecMulVec]; ring

/-- **`own_step` is the best plain write there is at this pay**: any other step `β` leaves more, by the square of how far it is off. -/
theorem best (hV : 0 < V) (hC : Pos C) (hf : f ≠ 0) (β : ℝ) :
    (moved β V C f).trace = C.trace - (f ⬝ᵥ C *ᵥ f) ^ 2 / ((f ⬝ᵥ f) * (V + f ⬝ᵥ C *ᵥ f)) + (f ⬝ᵥ f) * (V + f ⬝ᵥ C *ᵥ f) * (β - pace V C f 1) ^ 2 := by
  have h1 : 0 < f ⬝ᵥ f := lt_of_le_of_ne (dot_nonneg f) fun e => hf (dotProduct_self_eq_zero.1 e.symm)
  have h2 : 0 < V + f ⬝ᵥ C *ᵥ f := by linarith [hC f]
  rw [trace_moved, pace, one_mul]; field_simp; ring

/-- The number that decides about a rough doubt. -/
lemma rough_num {q κ : ℝ} (hV : 0 < V) (hq : 0 ≤ q) (h0 : 0 ≤ κ) (h2 : κ ≤ 2) :
    min κ (2 - κ) * (q ^ 2 / (V + q)) ≤ 2 * (κ * q / (V + κ * q)) * q - (κ * q / (V + κ * q)) ^ 2 * (V + q) := by
  have hK : 0 < V + κ * q := by positivity
  have hQ : 0 < V + q := by positivity
  have e : 2 * (κ * q / (V + κ * q)) * q - (κ * q / (V + κ * q)) ^ 2 * (V + q) = κ * q ^ 2 * ((2 - κ) * V + κ * q) / (V + κ * q) ^ 2 := by field_simp; ring
  rw [e, mul_div_assoc', div_le_div_iff₀ hQ (by positivity)]
  rcases le_total κ 1 with h | h
  · rw [min_eq_left (by linarith)]
    have h3 : (V + κ * q) * (V + κ * q) ≤ ((2 - κ) * V + κ * q) * (V + q) := mul_le_mul (by nlinarith) (by nlinarith) hK.le (by nlinarith [mul_nonneg h0 hq])
    calc _ = κ * q ^ 2 * ((V + κ * q) * (V + κ * q)) := by ring
      _ ≤ κ * q ^ 2 * (((2 - κ) * V + κ * q) * (V + q)) := mul_le_mul_of_nonneg_left h3 (by positivity)
      _ = _ := by ring
  · rw [min_eq_right (by linarith)]
    have hm : 0 ≤ 2 - κ := by linarith
    have h3 : (2 - κ) * (V + κ * q) ≤ (2 - κ) * V + κ * q := by nlinarith [mul_nonneg h0 hq, mul_nonneg hm hq]
    have h4 : V + κ * q ≤ κ * (V + q) := by nlinarith
    calc _ = q ^ 2 * (((2 - κ) * (V + κ * q)) * (V + κ * q)) := by ring
      _ ≤ q ^ 2 * (((2 - κ) * V + κ * q) * (κ * (V + q))) := mul_le_mul_of_nonneg_left (mul_le_mul h3 h4 hK.le (by nlinarith [mul_nonneg h0 hq])) (sq_nonneg q)
      _ = _ := by ring

lemma pace_len (hf : f ≠ 0) (κ : ℝ) : pace V C f κ * (f ⬝ᵥ f) = κ * (f ⬝ᵥ C *ᵥ f) / (V + κ * (f ⬝ᵥ C *ᵥ f)) := by
  have h1 : f ⬝ᵥ f ≠ 0 := fun e => hf (dotProduct_self_eq_zero.1 e)
  rw [pace, mul_comm (f ⬝ᵥ f), ← div_div, div_mul_cancel₀ _ h1]

/-- One write with a doubt that is `κ` times what it should be, `κ` below 2. -/
lemma rough_step (hV : 0 < V) (hC : Pos C) (hB : f ⬝ᵥ f ≤ B) {κ : ℝ} (h0 : 0 ≤ κ) (h2 : κ ≤ 2) :
    min κ (2 - κ) * ((f ⬝ᵥ C *ᵥ f) ^ 2 / (V + f ⬝ᵥ C *ᵥ f)) ≤ B * (C.trace - (moved (pace V C f κ) V C f).trace) := by
  by_cases hf : f = 0
  · subst hf; simp [trace_moved]
  have h1 : 0 < f ⬝ᵥ f := lt_of_le_of_ne (dot_nonneg f) fun e => hf (dotProduct_self_eq_zero.1 e.symm)
  have h3 := rough_num hV (hC f) h0 h2
  rw [← pace_len hf κ] at h3
  have h4 : 0 ≤ min κ (2 - κ) * ((f ⬝ᵥ C *ᵥ f) ^ 2 / (V + f ⬝ᵥ C *ᵥ f)) := mul_nonneg (le_min h0 (by linarith)) (div_nonneg (sq_nonneg _) (by linarith [hC f]))
  have e : (f ⬝ᵥ f) * (C.trace - (moved (pace V C f κ) V C f).trace) = 2 * (pace V C f κ * (f ⬝ᵥ f)) * (f ⬝ᵥ C *ᵥ f) - (pace V C f κ * (f ⬝ᵥ f)) ^ 2 * (V + f ⬝ᵥ C *ᵥ f) := by rw [trace_moved]; ring
  rw [← e] at h3
  have h5 : 0 ≤ C.trace - (moved (pace V C f κ) V C f).trace := by by_contra hn; nlinarith [not_le.1 hn]
  exact h3.trans (mul_le_mul_of_nonneg_right hB h5)

/-- **Above 2 it can stick.** A doubt taken `κ > 2` times too large: once it is down to `(κ - 2) / κ` of `V` no write there brings it lower, at the key or in the whole. -/
theorem stuck (hV : 0 < V) (hC : Pos C) (hf : f ≠ 0) {κ : ℝ} (hκ : 0 ≤ κ) (h : κ * (f ⬝ᵥ C *ᵥ f) ≤ (κ - 2) * V) :
    f ⬝ᵥ C *ᵥ f ≤ f ⬝ᵥ moved (pace V C f κ) V C f *ᵥ f ∧ C.trace ≤ (moved (pace V C f κ) V C f).trace := by
  have h1 : 0 < f ⬝ᵥ f := lt_of_le_of_ne (dot_nonneg f) fun e => hf (dotProduct_self_eq_zero.1 e.symm)
  set q := f ⬝ᵥ C *ᵥ f with hq
  have q0 : 0 ≤ q := hC f
  have hK : 0 < V + κ * q := by positivity
  set t := κ * q / (V + κ * q) with ht
  have key : 2 * t * q - t ^ 2 * (V + q) ≤ 0 := by
    have e : 2 * t * q - t ^ 2 * (V + q) = κ * q ^ 2 * ((2 - κ) * V + κ * q) / (V + κ * q) ^ 2 := by rw [ht]; field_simp; ring
    rw [e]; exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)) (by positivity)
  have hp : pace V C f κ * (f ⬝ᵥ f) = t := pace_len hf κ
  constructor
  · rw [moved_form, hp, show f - t • f = (1 - t) • f by rw [sub_smul, one_smul], mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← hq]
    linarith [show pace V C f κ ^ 2 * V * (f ⬝ᵥ f) ^ 2 = t ^ 2 * V by rw [← hp]; ring]
  · have e : (f ⬝ᵥ f) * (C.trace - (moved (pace V C f κ) V C f).trace) = 2 * t * q - t ^ 2 * (V + q) := by rw [trace_moved, ← hq, ← hp]; ring
    rw [← e] at key
    by_contra hn; nlinarith [mul_pos h1 (sub_pos.2 (not_le.1 hn))]

/-! ### Any keys -/

/-- `∑ F (q)` over the writes: what is read at each key when it is met, the step made with `κ` times that. -/
noncomputable def sums (V : ℝ) (F : ℝ → ℝ) : Matrix k k ℝ → List ((k → ℝ) × ℝ) → ℝ
  | _, [] => 0
  | C, f :: l => F (f.1 ⬝ᵥ C *ᵥ f.1) + sums V F (moved (pace V C f.1 f.2) V C f.1) l

/-- What is claimed after all writes. -/
noncomputable def after (V : ℝ) : Matrix k k ℝ → List ((k → ℝ) × ℝ) → Matrix k k ℝ
  | C, [] => C
  | C, f :: l => after V (moved (pace V C f.1 f.2) V C f.1) l

/-- **Any keys, with a rough doubt.** If the doubt at each key is taken `κ` times what it is, `lo ≤ κ ≤ 2 - lo`: `lo ∑ q² / (V + q) ≤ B tr C₀`. No step size and no length of life to choose. -/
theorem rough {lo : ℝ} (hV : 0 < V) (hB : 0 ≤ B) (hlo : 0 ≤ lo) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → (∀ f ∈ l, f.1 ⬝ᵥ f.1 ≤ B ∧ lo ≤ f.2 ∧ f.2 ≤ 2 - lo) →
    lo * sums V (fun q => q ^ 2 / (V + q)) C l ≤ B * (C.trace - (after V C l).trace)
  | [], C, _, _ => by simp [sums, after]
  | f :: l, C, hC, h => by
    obtain ⟨h1, h2, h3⟩ := h f List.mem_cons_self
    have h4 := rough hV hB hlo l _ (hC.moved hV.le (pace V C f.1 f.2) f.1) fun g hg => h g (List.mem_cons_of_mem _ hg)
    have h5 := rough_step hV hC h1 (hlo.trans h2) (by linarith)
    have h6 : 0 ≤ (f.1 ⬝ᵥ C *ᵥ f.1) ^ 2 / (V + f.1 ⬝ᵥ C *ᵥ f.1) := div_nonneg (sq_nonneg _) (by linarith [hC f.1])
    have h7 := mul_le_mul_of_nonneg_right (le_min h2 (by linarith : lo ≤ 2 - f.2)) h6
    rw [sums, after]; linarith

lemma after_pos (hV : 0 < V) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → Pos (after V C l)
  | [], _, h => h
  | _ :: l, _, h => after_pos hV l _ (h.moved hV.le _ _)

/-- **The sum of the doubts themselves**, at the keys as they are met: `T + √(T V N)`, `T = B tr C₀ / lo`. -/
theorem spent {lo : ℝ} (hV : 0 < V) (hB : 0 ≤ B) (hlo : 0 < lo) (l : List ((k → ℝ) × ℝ)) (hC : Pos C) (h : ∀ f ∈ l, f.1 ⬝ᵥ f.1 ≤ B ∧ lo ≤ f.2 ∧ f.2 ≤ 2 - lo) :
    sums V id C l ≤ B * C.trace / lo + √(B * C.trace / lo * V * l.length) := by
  have h1 := rough hV hB hlo.le l C hC h
  have h2 := (after_pos hV l C hC).trace
  set T := B * C.trace / lo with hT
  have hT0 : 0 ≤ T := div_nonneg (mul_nonneg hB hC.trace) hlo.le
  have h3 : sums V (fun q => q ^ 2 / (V + q)) C l ≤ T := by rw [hT, le_div_iff₀ hlo]; nlinarith [mul_nonneg hB h2]
  -- one number for the whole: `q ≤ (x / 2) (V + q) + q² / (2 x (V + q))`
  have h4 : ∀ x : ℝ, 0 < x → ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → 2 * sums V id C l ≤ x * (V * l.length + sums V id C l) + sums V (fun q => q ^ 2 / (V + q)) C l / x := fun x hx l => by
    induction l with
    | nil => intro C _; simp [sums]
    | cons f l ih =>
      intro C hC
      have h5 := ih _ (hC.moved hV.le (pace V C f.1 f.2) f.1)
      have q0 := hC f.1
      simp only [sums, id, List.length_cons, Nat.cast_add, Nat.cast_one, add_div]
      set q := f.1 ⬝ᵥ C *ᵥ f.1
      have h6 : 2 * q ≤ x * (V + q) + q ^ 2 / (V + q) / x := by
        have : 0 < V + q := by linarith
        have e : x * (V + q) + q ^ 2 / (V + q) / x - 2 * q = (x * (V + q) - q) ^ 2 / (x * (V + q)) := by field_simp; ring
        have : 0 ≤ (x * (V + q) - q) ^ 2 / (x * (V + q)) := by positivity
        linarith
      linarith
  set Q := sums V id C l
  set n : ℝ := (l.length : ℝ) with hn
  have n0 : 0 ≤ n := Nat.cast_nonneg _
  have h5 : Q ^ 2 ≤ T * (V * n + Q) ∨ Q ≤ 0 := by
    by_cases hQ : Q ≤ 0
    · exact .inr hQ
    push Not at hQ
    left
    have hW : 0 < V * n + Q := by positivity
    have h6 := h4 (Q / (V * n + Q)) (by positivity) l C hC
    have e : Q / (V * n + Q) * (V * n + Q) = Q := div_mul_cancel₀ _ hW.ne'
    rw [e] at h6
    have h7 : Q ≤ T / (Q / (V * n + Q)) := by linarith [div_le_div_of_nonneg_right h3 (by positivity : 0 ≤ Q / (V * n + Q))]
    rw [le_div_iff₀ (by positivity), mul_div_assoc', div_le_iff₀ hW] at h7; linarith
  have hs := Real.sqrt_nonneg (T * V * n)
  have hs2 := Real.sq_sqrt (by positivity : 0 ≤ T * V * n)
  rcases h5 with h5 | h5
  · by_contra hc; push Not at hc
    nlinarith [mul_nonneg hT0 hs]
  · linarith

/-! ### Beside the filter -/

/-- At a key that `C` only stretches the step is the filter's own. So for keys at right angles, any of them as often as one likes, `own_step` is the filter. -/
theorem same (hV : 0 < V) {c : ℝ} (hc : 0 ≤ c) (hf : f ≠ 0) (h : C *ᵥ f = c • f) : pace V C f 1 • f = Belief.gain V C f := by
  have h1 : 0 < f ⬝ᵥ f := lt_of_le_of_ne (dot_nonneg f) fun e => hf (dotProduct_self_eq_zero.1 e.symm)
  rw [Belief.gain, Belief.spread, pace, h, smul_smul, dotProduct_smul, smul_eq_mul, one_mul]
  congr 1; field_simp

/-- **The filter's doubt is never above the claimed one, at any key, whatever was written and whoever chose the keys**: one write by any gain keeps it so. -/
theorem below (hV : 0 < V) (hP : Pᵀ = P) (hP0 : Pos P) (h : ∀ x, x ⬝ᵥ P *ᵥ x ≤ x ⬝ᵥ C *ᵥ x) (f g x : k → ℝ) : x ⬝ᵥ filtered V f P *ᵥ x ≤ x ⬝ᵥ told V f g g C *ᵥ x := by
  have hK : 0 < V + f ⬝ᵥ P *ᵥ f := by linarith [hP0 f]
  have h1 := gain_dot f x hP hK.ne'
  have h2 := h (x - (x ⬝ᵥ g) • f)
  have h3 : f ⬝ᵥ P *ᵥ x = x ⬝ᵥ P *ᵥ f := by rw [dotProduct_mulVec, ← mulVec_transpose, hP, dotProduct_comm]
  rw [told_form, filtered, Matrix.sub_mulVec, dotProduct_sub, vecMulVec_mulVec]
  simp only [op_smul_eq_smul, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm (Belief.gain V P f) x] at h2 ⊢
  rw [← h3]
  rw [← h3] at h2
  set G := x ⬝ᵥ Belief.gain V P f
  rw [h1] at h2 ⊢
  nlinarith [mul_nonneg hK.le (sq_nonneg (x ⬝ᵥ g - G))]

/-- **Noise or prior told wrong**, with any steps. If the true `C`, `V` are at most `r` times the claimed ones, so is the true `C` after the write. -/
theorem wrong {C' : Matrix k k ℝ} {V' r : ℝ} (hV : V ≤ r * V') (h : ∀ x, x ⬝ᵥ C *ᵥ x ≤ r * (x ⬝ᵥ C' *ᵥ x)) (β : ℝ) (f x : k → ℝ) : x ⬝ᵥ moved β V C f *ᵥ x ≤ r * (x ⬝ᵥ moved β V' C' f *ᵥ x) := by
  rw [moved_form, moved_form]
  have h1 := h (x - (β * (f ⬝ᵥ x)) • f)
  have h2 := mul_le_mul_of_nonneg_left hV (mul_nonneg (sq_nonneg β) (sq_nonneg (f ⬝ᵥ x)))
  linarith

/-! ### Keys that turn -/

/-- Between a direction that reads less than `δ` and one that reads more there is one that reads `δ`. -/
lemma meet {δ : ℝ} {x y : k → ℝ} (hx : x ⬝ᵥ x = 1) (hy : y ⬝ᵥ y = 1) (h1 : x ⬝ᵥ C *ᵥ x ≤ δ) (h2 : δ ≤ y ⬝ᵥ C *ᵥ y) : ∃ u : k → ℝ, u ⬝ᵥ u = 1 ∧ u ⬝ᵥ C *ᵥ u = δ := by
  wlog hb : 0 ≤ x ⬝ᵥ y generalizing x
  · exact this (x := -x) (by rw [neg_dotProduct, dotProduct_neg, neg_neg, hx]) (by rwa [mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]) (by rw [neg_dotProduct]; linarith [not_le.1 hb])
  set u : ℝ → k → ℝ := fun s => (1 - s) • x + s • y with hu
  have e1 : ∀ s, u s ⬝ᵥ u s = (1 - s) ^ 2 + s ^ 2 + 2 * s * (1 - s) * (x ⬝ᵥ y) := fun s => by
    simp only [hu, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, hx, hy, dotProduct_comm y x]; ring
  have e2 : ∀ s, u s ⬝ᵥ C *ᵥ u s = (1 - s) ^ 2 * (x ⬝ᵥ C *ᵥ x) + s ^ 2 * (y ⬝ᵥ C *ᵥ y) + s * (1 - s) * (x ⬝ᵥ C *ᵥ y + y ⬝ᵥ C *ᵥ x) := fun s => by
    simp only [hu, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
  have hc : ContinuousOn (fun s => u s ⬝ᵥ C *ᵥ u s - δ * (u s ⬝ᵥ u s)) (Set.Icc 0 1) := by
    simp only [e1, e2]; fun_prop
  obtain ⟨s, ⟨h3, h4⟩, h5⟩ := intermediate_value_Icc (zero_le_one (α := ℝ)) hc (show (0 : ℝ) ∈ Set.Icc _ _ by
    simp only [e1, e2]; constructor <;> norm_num <;> linarith)
  have h6 : 0 < u s ⬝ᵥ u s := by
    rw [e1]; have := mul_nonneg (mul_nonneg h3 (sub_nonneg.2 h4)) hb
    nlinarith [sq_nonneg (1 - 2 * s)]
  have h7 : (√(u s ⬝ᵥ u s))⁻¹ * (√(u s ⬝ᵥ u s))⁻¹ = (u s ⬝ᵥ u s)⁻¹ := by rw [← mul_inv, Real.mul_self_sqrt h6.le]
  refine ⟨(√(u s ⬝ᵥ u s))⁻¹ • u s, ?_, ?_⟩
  · rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, h7, inv_mul_cancel₀ h6.ne']
  · rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, h7, inv_mul_eq_iff_eq_mul₀ h6.ne']
    simp only at h5; linarith

/-- What the step leaves of the reading at its own key. -/
lemma own_read (hV : 0 < V) (hC : Pos C) (h : f ⬝ᵥ f = 1) : f ⬝ᵥ moved (pace V C f 1) V C f *ᵥ f = (f ⬝ᵥ C *ᵥ f) * V / (V + f ⬝ᵥ C *ᵥ f) := by
  have hK : 0 < V + f ⬝ᵥ C *ᵥ f := by linarith [hC f]
  rw [moved_form, pace, h, one_mul, one_mul, mul_one, show f - (f ⬝ᵥ C *ᵥ f / (V + f ⬝ᵥ C *ᵥ f)) • f = (1 - f ⬝ᵥ C *ᵥ f / (V + f ⬝ᵥ C *ᵥ f)) • f by rw [sub_smul, one_smul], mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]
  field_simp; ring

/-- `N` keys, each reading `δ` when it is met. -/
lemma level [Nonempty k] {δ : ℝ} (hV : 0 < V) (hδ : 0 < δ) : ∀ (N : ℕ) (C : Matrix k k ℝ), Pos C → (∃ x : k → ℝ, x ⬝ᵥ x = 1 ∧ x ⬝ᵥ C *ᵥ x ≤ δ) → Fintype.card k * δ + N * (δ ^ 2 / (V + δ)) ≤ C.trace →
    ∃ l : List ((k → ℝ) × ℝ), l.length = N ∧ (∀ f ∈ l, f.1 ⬝ᵥ f.1 = 1 ∧ f.2 = 1) ∧ sums V id C l = N * δ
  | 0, _, _, _, _ => ⟨[], rfl, by simp, by simp [sums]⟩
  | N + 1, C, hC, ⟨x, hx, hxδ⟩, ht => by
    push_cast at ht
    have hd : 0 < δ ^ 2 / (V + δ) := by positivity
    obtain ⟨i, -, hi⟩ : ∃ i ∈ univ, δ ≤ C i i := by
      refine exists_le_of_sum_le univ_nonempty ?_
      rw [sum_const, card_univ, nsmul_eq_mul]
      have : 0 ≤ (N : ℝ) * (δ ^ 2 / (V + δ)) := by positivity
      exact le_trans (by linarith) ht
    obtain ⟨u, hu, huδ⟩ := meet (C := C) hx (y := Pi.single i 1) (by simp) hxδ (by simpa using hi)
    have h0 : u ≠ 0 := fun h => by rw [h, dotProduct_zero] at hu; exact zero_ne_one hu
    have h1 := best hV hC h0 (pace V C u 1)
    rw [hu, huδ, sub_self, one_mul] at h1
    obtain ⟨l, h2, h3, h4⟩ := level hV hδ N _ (hC.moved hV.le (pace V C u 1) u) ⟨u, hu, by
      rw [own_read hV hC hu, huδ, div_le_iff₀ (by positivity)]; nlinarith⟩ (by rw [h1]; linarith)
    refine ⟨(u, 1) :: l, by simp [h2], fun f hf => ?_, ?_⟩
    · rcases List.mem_cons.1 hf with rfl | hf
      exacts [⟨hu, rfl⟩, h3 f hf]
    · simp only [sums, h4, huδ, id]; push_cast; ring

/-- One key over and over: `q` is down to `q V / (V + M q)`, and what is at right angles to it stays. -/
lemma again (hV : 0 < V) (h : f ⬝ᵥ f = 1) : ∀ (M : ℕ) (C : Matrix k k ℝ), Pos C →
    f ⬝ᵥ after V C (List.replicate M (f, 1)) *ᵥ f = (f ⬝ᵥ C *ᵥ f) * V / (V + M * (f ⬝ᵥ C *ᵥ f)) ∧ ∀ y, f ⬝ᵥ y = 0 → y ⬝ᵥ after V C (List.replicate M (f, 1)) *ᵥ y = y ⬝ᵥ C *ᵥ y
  | 0, C, _ => by simp [after, hV.ne']
  | M + 1, C, hC => by
    obtain ⟨h1, h2⟩ := again hV h M _ (hC.moved hV.le (pace V C f 1) f)
    rw [List.replicate_succ, after]
    refine ⟨?_, fun y hy => ?_⟩
    · rw [h1, own_read hV hC h]
      have q0 := hC f
      set q := f ⬝ᵥ C *ᵥ f
      have hK : 0 < V + q := by linarith
      push_cast; field_simp; ring
    · rw [h2 y hy, moved_form, hy]; simp

lemma sums_append (F : ℝ → ℝ) : ∀ (l l' : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), sums V F C (l ++ l') = sums V F C l + sums V F (after V C l) l'
  | [], _, _ => by simp [sums, after]
  | _ :: l, l', _ => by simp only [List.cons_append, sums, after, sums_append F l l']; ring

lemma sums_nonneg (hV : 0 < V) : ∀ (l : List ((k → ℝ) × ℝ)) (C : Matrix k k ℝ), Pos C → 0 ≤ sums V id C l
  | [], _, _ => le_rfl
  | f :: l, _, hC => add_nonneg (hC f.1) (sums_nonneg hV l _ (hC.moved hV.le _ _))

/-- **Where keys turn, `√N` is what it comes to**, in two directions already. From `c` times the unit matrix there are `N + √(2 V N / c) + 1` keys of length 1 at most at which `own_step` reads `√(c V N / 2)` in all. -/
theorem turning {c : ℝ} (hc : 0 < c) (hV : 0 < V) (hk : 2 ≤ Fintype.card k) {N : ℕ} (hN : 8 * V ≤ c * N) :
    ∃ l : List ((k → ℝ) × ℝ), (l.length : ℝ) ≤ N + √(2 * V * N / c) + 1 ∧ (∀ f ∈ l, f.1 ⬝ᵥ f.1 = 1 ∧ f.2 = 1) ∧ √(c * V * N / 2) ≤ sums V id (c • (1 : Matrix k k ℝ)) l := by
  have hN0 : (0 : ℝ) < N := by by_contra h; nlinarith [not_lt.1 h]
  have : Nonempty k := Fintype.card_pos_iff.1 (by omega)
  obtain ⟨i⟩ := id this
  have hk' : (2 : ℝ) ≤ Fintype.card k := by exact_mod_cast hk
  set C : Matrix k k ℝ := c • 1 with hCd
  have form : ∀ x, x ⬝ᵥ C *ᵥ x = c * (x ⬝ᵥ x) := fun x => by rw [hCd, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have hC : Pos C := fun x => by rw [form]; exact mul_nonneg hc.le (dot_nonneg x)
  set δ := √(c * V / (2 * N)) with hδd
  have hδ : 0 < δ := Real.sqrt_pos.2 (by positivity)
  have hδ2 : δ ^ 2 = c * V / (2 * N) := Real.sq_sqrt (by positivity)
  have hδc : δ ≤ c / 4 := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [div_le_iff₀ (by positivity)]; nlinarith
  set M := ⌈V / δ⌉₊ with hM
  have hM1 : V / δ ≤ M := Nat.le_ceil _
  have hM2 : (M : ℝ) < V / δ + 1 := Nat.ceil_lt_add_one (by positivity)
  have hVδ : V / δ = √(2 * V * N / c) := by
    symm; rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), ← sq, div_pow, hδ2]; field_simp
  set e : k → ℝ := Pi.single i 1 with he
  have e1 : e ⬝ᵥ e = 1 := by simp [he]
  obtain ⟨h1, h2⟩ := again (V := V) hV e1 M C hC
  have hC' := after_pos hV (List.replicate M (e, 1)) C hC
  set C' := after V C (List.replicate M (e, 1))
  have ht : c * (Fintype.card k - 1) ≤ C'.trace := by
    have h3 : ∀ j, (if j = i then 0 else c) ≤ C' j j := fun j => by
      split_ifs with hj
      · simpa using hC' (Pi.single j 1)
      · have := h2 (Pi.single j 1) (by simp [he, hj])
        rw [form] at this; simp at this; exact this.ge
    refine le_trans (le_of_eq ?_) (sum_le_sum fun j _ => h3 j)
    have e3 : ∀ j, (if j = i then (0 : ℝ) else c) = c - if j = i then c else 0 := fun j => by split_ifs <;> ring
    simp only [e3, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, sum_ite_eq', mem_univ, ite_true]; ring
  have h4 : N * (δ ^ 2 / (V + δ)) ≤ c / 2 := by
    calc _ ≤ N * (δ ^ 2 / V) := by gcongr; linarith
      _ = _ := by rw [hδ2]; field_simp
  obtain ⟨l, h5, h6, h7⟩ := level (k := k) hV hδ N C' hC' ⟨e, e1, by
    rw [h1, form, e1, mul_one, div_le_iff₀ (by positivity)]
    rw [div_le_iff₀ hδ] at hM1; nlinarith [mul_le_mul_of_nonneg_left hM1 hc.le, mul_pos hδ hV]⟩ (by nlinarith [mul_le_mul_of_nonneg_left hδc (by linarith : (0 : ℝ) ≤ Fintype.card k)])
  refine ⟨List.replicate M (e, 1) ++ l, ?_, fun f hf => ?_, ?_⟩
  · rw [List.length_append, List.length_replicate, h5]; push_cast; rw [← hVδ]; linarith
  · rcases List.mem_append.1 hf with hf | hf
    · rw [List.eq_of_mem_replicate hf]; exact ⟨e1, rfl⟩
    · exact h6 f hf
  · rw [sums_append, h7]
    have e4 : √(c * V * N / 2) = N * δ := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
      rw [show (N * δ) * (N * δ) = N ^ 2 * δ ^ 2 by ring, hδ2]; field_simp
    rw [e4]; linarith [sums_nonneg hV (List.replicate M (e, (1 : ℝ))) C hC]

/-! ### Two examples -/

/-- **Best at each pay isn't best over two.** Here a first step of `1 / 3` in place of `1 / 2` leaves less after the second. -/
theorem not_ahead : ∃ (C : Matrix (Fin 2) (Fin 2) ℝ) (f g : Fin 2 → ℝ) (β β' : ℝ), Cᵀ = C ∧ Pos C ∧
    (moved β' 1 (moved β 1 C f) g).trace < (moved (pace 1 (moved (pace 1 C f 1) 1 C f) g 1) 1 (moved (pace 1 C f 1) 1 C f) g).trace := by
  refine ⟨!![1, 1 / 2; 1 / 2, 1], ![1, 0], ![1, 1], 1 / 3, 10 / 29, ?_, fun x => ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> rfl
  · simp only [dotProduct, mulVec, Fin.sum_univ_two, of_apply, cons_val_zero, cons_val_one]
    nlinarith [sq_nonneg (x 0 + x 1), sq_nonneg (x 0), sq_nonneg (x 1)]
  · have e : ∀ β, (![1, 1] : Fin 2 → ℝ) ⬝ᵥ moved β 1 !![1, 1 / 2; 1 / 2, 1] ![1, 0] *ᵥ ![1, 1] = 3 - 3 * β + 2 * β ^ 2 := fun β => by
      rw [moved_form]; simp [dotProduct, mulVec, Fin.sum_univ_two]; ring
    have e' : ∀ β, (moved β 1 !![1, 1 / 2; 1 / 2, 1] (![1, 0] : Fin 2 → ℝ)).trace = 2 - 2 * β + 2 * β ^ 2 := fun β => by
      rw [trace_moved]; simp [dotProduct, mulVec, Fin.sum_univ_two, trace_fin_two]; ring
    have p1 : pace 1 !![1, 1 / 2; 1 / 2, 1] (![1, 0] : Fin 2 → ℝ) 1 = 1 / 2 := by simp [pace, dotProduct, mulVec, Fin.sum_univ_two]; norm_num
    have p2 : pace 1 (moved (1 / 2) 1 !![1, 1 / 2; 1 / 2, 1] (![1, 0] : Fin 2 → ℝ)) ![1, 1] 1 = 1 / 3 := by rw [pace, e]; simp [dotProduct, Fin.sum_univ_two]; norm_num
    rw [p1, p2, trace_moved (10 / 29), trace_moved (1 / 3) 1 (moved (1 / 2) 1 _ _), e, e, e', e']; simp [dotProduct, Fin.sum_univ_two]; norm_num

/-- A coin's two sides. -/
def side (b : Bool) : ℝ := if b then 1 else -1

/-- **Keys chosen on the record.** One weight, plus or minus 1, noise the same; the key is 1 each time, but nought for the second pay where the first came to nought. The steps are `own_step`'s, `1 / 2` and `1 / 3`, and so are the claims: 1, `1 / 2`, `1 / 3`. What the memory has wrong is `5 / 9` in the mean square, and what is claimed `5 / 12`. -/
theorem chosen : let y : Bool → Bool → ℝ := fun w η => side w + side η
    let m : Bool → Bool → Bool → ℝ := fun w η η' => y w η / 2 + if y w η = 0 then 0 else (side w + side η' - y w η / 2) / 3
    (∑ w, ∑ η, ∑ η', (side w - m w η η') ^ 2) / 8 = 5 / 9 ∧ (∑ w, ∑ η, ∑ _η' : Bool, if y w η = 0 then (1 / 2 : ℝ) else 1 / 3) / 8 = 5 / 12 := by
  simp only [Fintype.sum_bool, side]; norm_num

end OwnStep
end Bamdp

#print axioms Bamdp.OwnStep.best
#print axioms Bamdp.OwnStep.stuck
#print axioms Bamdp.OwnStep.rough
#print axioms Bamdp.OwnStep.spent
#print axioms Bamdp.OwnStep.same
#print axioms Bamdp.OwnStep.below
#print axioms Bamdp.OwnStep.wrong
#print axioms Bamdp.OwnStep.turning
#print axioms Bamdp.OwnStep.not_ahead
#print axioms Bamdp.OwnStep.chosen
