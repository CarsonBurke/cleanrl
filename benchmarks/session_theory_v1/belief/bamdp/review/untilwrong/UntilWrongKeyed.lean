import BamdpKeyedLead


/-!
# A reading of `BamdpKeyedLead`

**What `Linear` asks**
* `few_next`: with `ε = 0` all places that follow any act are `|χ| |X|` at most, whatever is done. Endless places are then there only for where a life starts.
* `apart`: acts that lead apart, more of them than keys (sure moves to more places than keys): `ε` is at least half of all an episode can pay.
* `draws_linear`: a body that has it, with `ε = 0`: each act draws one of `|χ|` fixed laws of the next place, and the weights are the keys.

**`log (1 / v')` isn't needed at `ε = 0`**
* `spanned_loss`: list an own act only if its key is outside the span of the listed ones, tell the most of such keys, and read the others exactly. The critic then costs two episodes a key, once; at most `|χ|` acts are listed (`listed_le`); no `Θ`, no `v'` and no `κ` are told.
* It rests on `BreaksOnce`, which is `Breaks` but that `near` is asked only while the plan isn't broken by this act. `BreaksOnce.loss` is the proof of `Breaks.loss`, copied, with that one premise handed on.

**Which write**
* `one_write`: in the room of `told_once` and `replaced` one write at the own key does do, along `P f`, the way of KTD's gain.
* `own_error`: in a room with one act more, no write by the own act's error does, whatever its gain, where the mean is what is told.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace KeyedLead
namespace Checks
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)

/-! ### What `Linear` asks of the body -/

section Asks
variable {P A X j : Type*} [Fintype X] [Fintype j] {Q₀ : Map P A X} {χ : P → A → j → ℝ} {H : ℕ} {lo R Θ ε : ℝ}

/-- **Acts that lead apart need a key each.** Some acts, no two of which can lead to the same place, and more of them than there are keys: then `ε` is at least half of all an episode can pay, what one number for all of them has too. Sure moves to more places than there are keys are such. -/
theorem apart {ι : Type*} [Fintype ι] (hC : Linear Q₀ χ H lo R Θ ε) (e : ι → P × A) (who : P → ι) (hw : ∀ i x, 0 < Q₀.c (e i).1 (e i).2 x → who (Q₀.go (e i).1 (e i).2 x) = i) (hR : 0 ≤ R) (hd : Fintype.card j < Fintype.card ι) : H * R / 2 ≤ ε := by
  classical
  have dep : ¬ LinearIndependent ℝ fun i => χ (e i).1 (e i).2 := fun h => by
    have := h.fintype_card_le_finrank
    rw [Module.finrank_fintype_fun_eq_card] at this; omega
  obtain ⟨g, g0, i₀, hi₀⟩ := Fintype.not_linearIndependent_iff.1 dep
  have side : ∀ s : ℝ, s = 1 ∨ s = -1 → ∑ i, g i * (H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g i)) ≤ ε * ∑ i, |g i| ∧ -(ε * ∑ i, |g i|) ≤ ∑ i, g i * (H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g i)) := fun s hs => by
    set f : P → ℝ := fun x => H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g (who x)) with hf
    have q : (0 : ℝ) ≤ H * R := by positivity
    obtain ⟨θ, -, h2⟩ := hC H le_rfl f fun x => by
      simp only [hf]
      rcases hs with rfl | rfl <;> rcases lt_trichotomy (g (who x)) 0 with h | h | h <;> simp [h, sign_neg, sign_pos] <;> constructor <;> linarith
    have h3 : ∀ i, ahead Q₀ f (e i).1 (e i).2 = H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g i) := fun i => by
      unfold ahead
      calc _ = ∑ x, Q₀.c (e i).1 (e i).2 x * (H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g i)) := sum_congr rfl fun x _ => by
            rcases (Q₀.nn (e i).1 (e i).2 x).eq_or_lt with h | h
            · rw [← h, zero_mul, zero_mul]
            · simp only [hf]; rw [hw i x h]
        _ = _ := by rw [← sum_mul, Q₀.one, one_mul]
    have h4 : ∑ i, g i * (χ (e i).1 (e i).2 ⬝ᵥ θ) = 0 := by
      have : (∑ i, g i • χ (e i).1 (e i).2) ⬝ᵥ θ = 0 := by rw [g0, zero_dotProduct]
      rw [sum_dotProduct] at this; simpa [smul_dotProduct] using this
    have h5 : |∑ i, g i * (H * (lo + R / 2) + s * (H * R / 2) * SignType.sign (g i))| ≤ ε * ∑ i, |g i| := by
      calc _ = |∑ i, g i * (ahead Q₀ f (e i).1 (e i).2 - χ (e i).1 (e i).2 ⬝ᵥ θ)| := by
            congr 1; simp only [mul_sub, sum_sub_distrib, h4, sub_zero]; exact sum_congr rfl fun i _ => by rw [h3]
        _ ≤ ∑ i, |g i * (ahead Q₀ f (e i).1 (e i).2 - χ (e i).1 (e i).2 ⬝ᵥ θ)| := abs_sum_le_sum_abs _ _
        _ ≤ ∑ i, |g i| * ε := sum_le_sum fun i _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h2 _ _) (abs_nonneg _)
        _ = _ := by rw [← sum_mul, mul_comm]
    exact ⟨(abs_le.1 h5).2, (abs_le.1 h5).1⟩
  have a1 := (side 1 (.inl rfl)).1
  have a2 := (side (-1) (.inr rfl)).2
  have a3 : ∑ i, g i * (H * (lo + R / 2) + 1 * (H * R / 2) * SignType.sign (g i)) - ∑ i, g i * (H * (lo + R / 2) + -1 * (H * R / 2) * SignType.sign (g i)) = 2 * (H * R / 2) * ∑ i, |g i| := by
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun i _ => by rw [← self_mul_sign (g i)]; ring
  have pos : 0 < ∑ i, |g i| := sum_pos' (fun i _ => abs_nonneg _) ⟨i₀, mem_univ _, abs_pos.2 hi₀⟩
  refine le_of_mul_le_mul_right ?_ pos
  linarith

/-- **With `ε = 0` the places after an act are few**: `|χ| |X|` at most, `X` the outcomes one act can have, however many places the body has and whatever is done. So the endless places are there only for who starts there. -/
theorem few_next (hC : Linear Q₀ χ H lo R Θ 0) (hH : 0 < H) (hR : 0 < R) : ∃ T : Finset P, T.card ≤ Fintype.card j * Fintype.card X ∧ ∀ x a y, 0 < Q₀.c x a y → Q₀.go x a y ∈ T := by
  classical
  -- a set of acts whose keys span all keys
  obtain ⟨b, hb, hspan, hli⟩ := exists_linearIndependent ℝ (Set.range fun e : P × A => χ e.1 e.2)
  have fin : b.Finite := hli.setFinite
  have := fin.fintype
  have card : Fintype.card b ≤ Fintype.card j := by
    have := hli.fintype_card_le_finrank
    rwa [Module.finrank_fintype_fun_eq_card] at this
  have pick : ∀ f : b, ∃ e : P × A, χ e.1 e.2 = f.1 := fun f => by simpa using hb f.2
  choose e he using pick
  refine ⟨univ.image fun p : b × X => Q₀.go (e p.1).1 (e p.1).2 p.2, ?_, fun x a y hy => ?_⟩
  · refine card_image_le.trans ?_
    rw [card_univ, Fintype.card_prod]; exact Nat.mul_le_mul_right _ card
  · by_contra hn
    have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
    set z := Q₀.go x a y with hz
    set f₀ : P → ℝ := fun _ => H * lo with hf₀
    set f₁ : P → ℝ := fun x => H * lo + if x = z then H * R else 0 with hf₁
    have p : 0 ≤ (H : ℝ) * R := by positivity
    obtain ⟨θ₀, -, h0⟩ := hC H le_rfl f₀ fun x => by simp only [hf₀]; constructor <;> linarith
    obtain ⟨θ₁, -, h1⟩ := hC H le_rfl f₁ fun x => by simp only [hf₁]; split_ifs <;> constructor <;> linarith
    have on : ∀ g ∈ b, g ⬝ᵥ (θ₁ - θ₀) = 0 := fun g hg => by
      have e0 := abs_nonpos_iff.1 (h0 (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2)
      have e1 := abs_nonpos_iff.1 (h1 (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2)
      rw [he] at e0 e1
      have e2 : ahead Q₀ f₁ (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2 = ahead Q₀ f₀ (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2 := sum_congr rfl fun y' _ => by
        rcases (Q₀.nn (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2 y').eq_or_lt with h | h
        · rw [← h, zero_mul, zero_mul]
        · have : Q₀.go (e ⟨g, hg⟩).1 (e ⟨g, hg⟩).2 y' ≠ z := fun h' => hn (h' ▸ mem_image.2 ⟨(⟨g, hg⟩, y'), mem_univ _, rfl⟩)
          simp only [hf₁, hf₀, this, ite_false, add_zero]
      rw [dotProduct_sub]; simp only at e0 e1; linarith
    have hm : ∀ g ∈ Submodule.span ℝ b, g ⬝ᵥ (θ₁ - θ₀) = 0 := fun g hg => by
      induction hg using Submodule.span_induction with
      | mem g hg => exact on g hg
      | zero => simp
      | add g g' _ _ h h' => rw [add_dotProduct, h, h', add_zero]
      | smul c g _ h => rw [smul_dotProduct, h, smul_zero]
    have all : χ x a ⬝ᵥ (θ₁ - θ₀) = 0 := hm _ (by rw [hspan]; exact Submodule.subset_span ⟨(x, a), rfl⟩)
    have e0 := abs_nonpos_iff.1 (h0 x a)
    have e1 := abs_nonpos_iff.1 (h1 x a)
    have e2 : ahead Q₀ f₀ x a + Q₀.c x a y * (H * R) ≤ ahead Q₀ f₁ x a := by
      unfold ahead
      rw [← add_sum_erase _ _ (mem_univ y), ← add_sum_erase _ (fun y => Q₀.c x a y * f₁ (Q₀.go x a y)) (mem_univ y)]
      have h3 : ∑ y' ∈ univ.erase y, Q₀.c x a y' * f₀ (Q₀.go x a y') ≤ ∑ y' ∈ univ.erase y, Q₀.c x a y' * f₁ (Q₀.go x a y') := sum_le_sum fun y' _ => mul_le_mul_of_nonneg_left (by simp only [hf₀, hf₁]; split_ifs <;> linarith) (Q₀.nn _ _ _)
      have h4 : f₁ (Q₀.go x a y) = H * lo + H * R := by simp only [hf₁]; rw [ite_eq_left hz.symm]
      rw [h4]; simp only [hf₀] at h3 ⊢; linarith
    have := mul_pos hy (mul_pos hH' hR)
    rw [dotProduct_sub] at all; linarith
end Asks

section Drawn
variable {P A X I : Type*} [Fintype X] [Fintype I]

/-- An act draws one of `I` laws, by its place and itself, and the law draws the next place. -/
def draws (ω : P → A → I → ℝ) (p : I → X → ℝ) (land : I → X → P) (h0 : ∀ x a i, 0 ≤ ω x a i) (h1 : ∀ x a, ∑ i, ω x a i = 1) (p0 : ∀ i y, 0 ≤ p i y) (p1 : ∀ i, ∑ y, p i y = 1) : Map P A (I × X) where
  c x a z := ω x a z.1 * p z.1 z.2
  go _ _ z := land z.1 z.2
  nn x a z := mul_nonneg (h0 x a z.1) (p0 z.1 z.2)
  one x a := by rw [Fintype.sum_prod_type]; simp only [← mul_sum, p1, mul_one, h1]

/-- **A body that has `Linear` with `ε = 0`** and as many keys as laws, from endless places: the weights are the keys. Its acts matter by which law they make likely. -/
theorem draws_linear (ω : P → A → I → ℝ) (p : I → X → ℝ) (land : I → X → P) (h0 : ∀ x a i, 0 ≤ ω x a i) (h1 : ∀ x a, ∑ i, ω x a i = 1) (p0 : ∀ i y, 0 ≤ p i y) (p1 : ∀ i, ∑ y, p i y = 1) (H : ℕ) {lo R : ℝ} (hlo : 0 ≤ lo) (hR : 0 ≤ R) :
    Linear (draws ω p land h0 h1 p0 p1) ω H lo R (√(Fintype.card I) * (H * (lo + R))) 0 := fun l hl f hf => by
  refine ⟨fun i => ∑ y, p i y * f (land i y), ?_, fun x a => ?_⟩
  · have h : ∀ i, (∑ y, p i y * f (land i y)) * (∑ y, p i y * f (land i y)) ≤ (H * (lo + R)) ^ 2 := fun i => by
      have a1 : 0 ≤ ∑ y, p i y * f (land i y) := sum_nonneg fun y _ => mul_nonneg (p0 i y) ((by positivity : (0 : ℝ) ≤ l * lo).trans (hf _).1)
      have a2 : ∑ y, p i y * f (land i y) ≤ H * (lo + R) := by
        calc _ ≤ ∑ y, p i y * (H * (lo + R)) := sum_le_sum fun y _ => mul_le_mul_of_nonneg_left ((hf _).2.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hl) (by positivity))) (p0 i y)
          _ = _ := by rw [← sum_mul, p1, one_mul]
      rw [← sq]; exact pow_le_pow_left₀ a1 a2 2
    calc _ ≤ ∑ _i : I, (H * (lo + R)) ^ 2 := sum_le_sum fun i _ => h i
      _ = _ := by rw [mul_pow (√_), Real.sq_sqrt (by positivity), sum_const, nsmul_eq_mul, card_univ]
  · refine abs_nonpos_iff.2 (sub_eq_zero.2 ?_)
    simp only [ahead, draws, dotProduct]
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun i _ => by rw [mul_sum]; exact sum_congr rfl fun y _ => by ring
end Drawn

/-! ### A plan that breaks but once: `Breaks`, asked for less -/

section Any
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

/-- `Breaks`, but `near` has one premise more: that this act doesn't break the plan. -/
structure BreaksOnce (W : World Q O) (left : G → ℕ) (H N : ℕ) (write : M → G → A → ℝ → M) (tell : M → G → A → ℝ) (g₀ : G) (μ₀ : M) (F : M → Prop) (gone : M → M → ℝ) (up y : G × M × M → ℝ) (room : ℕ → M → ℝ) (bad : ℕ → G × M × M → ℝ) (lo R t a b : ℝ) : Prop where
  start : F μ₀
  range : ∀ μ g, (left g + 1) * lo ≤ top (tell μ) g ∧ top (tell μ) g ≤ (left g + 1) * (lo + R)
  begins : ∀ μ g, left g + 1 = H → F μ → plan Q W.r H g ≤ top (tell μ) g
  near : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → F h.2.2 → (a + b) * (Real.exp (up h) - 1) ≤ R * H → excess Q left W.r (tell h.2.2) h.1 (act tell n h) ≤ t + a * y h + b / H * (Real.exp (gone h.2.2 h.2.1) - 1)
  self : ∀ μ, gone μ μ = 0
  gone_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ gone h.2.2 h.2.1
  ups : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → gone h.2.2 (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) = up h
  grows : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → Real.exp (gone h.2.2 h.2.1) + y h ≤ Real.exp (up h)
  y_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ y h
  spends : ∀ n h o, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → up h + room n (write h.2.1 h.1 (act tell n h) (W.pay h.1 (act tell n h) o)) ≤ gone h.2.2 h.2.1 + room (n + 1) h.2.1
  room_nn : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → 0 ≤ room n h.2.1
  bad_nn : ∀ n h, 0 ≤ bad n h
  fails : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) n h → ¬F h.2.1 → 1 ≤ bad n h
  fair : ∀ n h, Some (life W write (begun left)) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (act tell n h) o * bad n ((life W write (begun left)).next h (act tell n h) o) ≤ bad (n + 1) h

/-- As `Breaks.loss`. -/
theorem BreaksOnce.loss {write : M → G → A → ℝ → M} {tell : M → G → A → ℝ} {g₀ : G} {μ₀ : M} {F : M → Prop} {gone : M → M → ℝ} {up y : G × M × M → ℝ} {room : ℕ → M → ℝ} {bad : ℕ → G × M × M → ℝ} {lo R t a' b' : ℝ} {N m : ℕ}
    (T : BreaksOnce W left H N write tell g₀ μ₀ F gone up y room bad lo R t a' b') (K : Clock Q H left) (hR : 0 < R) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (ht : 0 ≤ t) (ha' : 0 < a') (hb' : 0 ≤ b') (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H)
    {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (life W write (begun left)) (act tell) N (g₀, μ₀, μ₀) ≤ N * t + 2 * (R * H / Real.log (1 + R * H / (a' + b'))) * room N μ₀ + 2 * (R * H) * (m * bad N (g₀, μ₀, μ₀)) := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have H1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  set π : ℕ → G × M × M → A := act tell with hπ
  set l := life W write (begun left) with hl
  set x₁ : G × M × M := (g₀, μ₀, μ₀) with hx₁
  set Kk := R * H with hKk
  have K0 : 0 < Kk := by positivity
  set aa := a' + b' with haa
  have aa0 : 0 < aa := by positivity
  set miss : M → G → ℝ := fun μ _ => if F μ then 0 else Kk with hmiss
  -- a plan is within what acts can pay
  have pl : ∀ n g, plan Q W.r n g ≤ n * (lo + R) := fun n => by
    induction n with
    | zero => intro g; simp [plan]
    | succ n ih =>
      intro g
      refine sup'_le univ_nonempty _ fun a _ => ?_
      have h1 : ∑ x, Q.c g a x * plan Q W.r n (Q.go g a x) ≤ ∑ x, Q.c g a x * (n * (lo + R)) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _) (Q.nn _ _ _)
      rw [← sum_mul, Q.one, one_mul] at h1
      push_cast; linarith [hhi g a]
  have hm : ∀ ν g, left g + 1 = H → plan Q W.r H g ≤ top (tell ν) g + miss ν g := fun ν g hg => by
    by_cases hf : F ν
    · simp only [hmiss, ite_eq_left hf]; linarith [T.begins ν g hg hf]
    · simp only [hmiss, ite_eq_right hf]
      have h1 := (T.range ν g).1
      have h2 : (left g : ℝ) + 1 = H := by exact_mod_cast hg
      rw [h2] at h1; linarith [pl H g]
  have main := owed K (W := W) (write := write) (hold := begun left) (tell := tell) (miss := miss) hm (m := m) (μ₀ := μ₀) h0 C σ hx
  rw [← hN] at main
  refine main.trans ?_
  rw [show miss μ₀ g₀ = 0 from ite_eq_left T.start, zero_add]
  set cost : ℕ → G × M × M → ℝ := fun n h => excess Q left W.r (tell h.2.2) h.1 (act tell n h) + turn W write (begun left) left tell miss n h (act tell n h) with hcost
  set U := Kk / Real.log (1 + Kk / aa) with hU
  have lg0 : 0 < Real.log (1 + Kk / aa) := Real.log_pos (lt_add_of_pos_right _ (by positivity))
  have U0 : 0 ≤ U := div_nonneg K0.le lg0.le
  have cx : ∀ L, 0 ≤ L → min Kk (aa * (Real.exp L - 1)) ≤ U * L := fun L hL => cut_exp hL aa0 K0
  set e : ℕ → G × M × M → ℝ := fun n h => 2 * Kk * bad n h with he
  have e0 : ∀ n h, 0 ≤ e n h := fun n h => mul_nonneg (by positivity) (T.bad_nn n h)
  set sl : G × M × M → ℝ := fun h => top (tell h.2.2) h.1 - (left h.1 + 1) * lo with hsl
  have slK : ∀ h, sl h ≤ Kk := fun h => by
    have h1 := (T.range h.2.2 h.1).2
    have h2 : (left h.1 : ℝ) + 1 ≤ H := by exact_mod_cast K.lt h.1
    have h3 := mul_le_mul_of_nonneg_right h2 hR.le
    simp only [hsl, hKk]; linarith
  have key : ∀ n (m : ℕ) h, Some l N x₁ n h → n = m * H + left h.1 + 1 →
      toll l π cost n h ≤ sl h + n * t + 2 * U * room n h.2.1 + m * e n h ∧
      (F h.2.2 → aa * (Real.exp (gone h.2.2 h.2.1) - 1) ≤ Kk → toll l π cost n h + (a' + b' * ((H - (left h.1 + 1)) / H)) * (Real.exp (gone h.2.2 h.2.1) - 1) ≤ n * t + 2 * U * (gone h.2.2 h.2.1 + room n h.2.1) + m * e n h) := by
    intro n
    induction n with
    | zero => intro m h _ h1; omega
    | succ n ih =>
      intro m h hh h1
      set a := π n h with ha
      set next := fun o => l.next h a o with hnext
      set μ' := fun o => write h.2.1 h.1 a (W.pay h.1 a o) with hμ'
      set x := excess Q left W.r (tell h.2.2) h.1 a with hxd
      set g := gone h.2.2 h.2.1 with hg
      set g' := up h with hg'
      have g0 : 0 ≤ g := T.gone_nn _ _ hh
      have eg0 : 0 ≤ Real.exp g - 1 := by linarith [Real.one_le_exp g0]
      have gr : Real.exp g + y h ≤ Real.exp g' := T.grows n h hh
      have y0 := T.y_nn n h hh
      have gg : g ≤ g' := Real.exp_le_exp.1 (by linarith)
      have et : toll l π cost (n + 1) h = x + turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) := rfl
      have em : ∑ o, W.p h.1 a o * e n (next o) ≤ e (n + 1) h := by
        have e1 : ∑ o, W.p h.1 a o * e n (next o) = 2 * Kk * ∑ o, W.p h.1 a o * bad n (next o) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [he]; ring
        rw [e1]; exact mul_le_mul_of_nonneg_left (T.fair n h hh) (by positivity)
      have n1 : ∀ o, (next o).2.1 = μ' o := fun _ => rfl
      have n2 : ∀ o, (next o).1 = W.come h.1 a o := fun _ => rfl
      have some : ∀ o, 0 < W.p h.1 a o → Some l N x₁ n (next o) := fun o ho => hh.next trivial ho
      have m0 : (0 : ℝ) ≤ m := m.cast_nonneg
      have rg : ∀ o, 2 * U * (g' + room n (μ' o)) ≤ 2 * U * (g + room (n + 1) h.2.1) := fun o => mul_le_mul_of_nonneg_left (T.spends n h o hh) (by positivity)
      have rm : ∀ o, 2 * U * room n (μ' o) ≤ 2 * U * room (n + 1) h.2.1 := fun o => mul_le_mul_of_nonneg_left (by linarith [T.spends n h o hh]) (by positivity)
      have nt := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) ht
      have avg : ∀ {f : O → ℝ} {c : ℝ}, (∀ o, 0 < W.p h.1 a o → f o ≤ c + m * e n (next o)) → ∑ o, W.p h.1 a o * f o ≤ c + m * e (n + 1) h := fun {f c} hg => by
        have h2 : ∑ o, W.p h.1 a o * f o ≤ ∑ o, W.p h.1 a o * (c + m * e n (next o)) := sum_le_sum fun o _ => by
          rcases (W.nn h.1 a o).eq_or_lt with e | e
          · rw [← e, zero_mul, zero_mul]
          · exact mul_le_mul_of_nonneg_left (hg o e) e.le
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, one_mul, mul_left_comm _ (m : ℝ), ← mul_sum] at h2
        linarith [mul_le_mul_of_nonneg_left em m0]
      -- the act that breaks
      have brk : Kk < aa * (Real.exp g' - 1) → 2 * Kk ≤ 2 * U * g' := fun hc => by
        have := cx g' (g0.trans gg); rw [min_eq_left hc.le] at this; linarith
      have coef : ∀ q : ℝ, 0 ≤ q → q ≤ 1 → (a' + b' * q) * (Real.exp g - 1) ≤ aa * (Real.exp g - 1) := fun q q0 q1 => mul_le_mul_of_nonneg_right (by have := mul_le_mul_of_nonneg_left q1 hb'; simp only [haa]; linarith) eg0
      have q01 : 0 ≤ ((H : ℝ) - (left h.1 + 1)) / H ∧ ((H : ℝ) - (left h.1 + 1)) / H ≤ 1 := by
        have h2 : (left h.1 : ℝ) + 1 ≤ H := by exact_mod_cast K.lt h.1
        exact ⟨div_nonneg (by linarith) hH'.le, (div_le_one hH').2 (by linarith [(left h.1).cast_nonneg (α := ℝ)])⟩
      have nr : F h.2.2 → aa * (Real.exp g' - 1) ≤ Kk → x + (a' + b' * ((H - (left h.1 + 1)) / H)) * (Real.exp g - 1) ≤ t + (a' + b' * ((H - left h.1) / H)) * (Real.exp g' - 1) := fun hf hq => by
        have h2 : x ≤ t + a' * y h + b' / H * (Real.exp g - 1) := T.near n h hh hf hq
        have h3 := mul_le_mul_of_nonneg_left gr ha'.le
        have h4 : ((H : ℝ) - left h.1) / H = (H - (left h.1 + 1)) / H + 1 / H := by ring
        have h5 : 0 ≤ b' * (((H : ℝ) - left h.1) / H) := by rw [h4]; exact mul_nonneg hb' (add_nonneg q01.1 (by positivity))
        have h6 := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 gg) h5
        have h7 : b' / H * (Real.exp g - 1) + b' * ((H - (left h.1 + 1)) / H) * (Real.exp g - 1) = b' * (((H : ℝ) - left h.1) / H) * (Real.exp g - 1) := by rw [h4]; ring
        linarith
      rcases Nat.eq_zero_or_pos (left h.1) with hl' | hl'
      · set after : O → ℝ := fun o => (if n = 0 then 0 else miss (μ' o) (W.come h.1 a o)) + toll l π cost n (next o) with hafter
        have ea : turn W write (begun left) left tell miss n h a + ∑ o, W.p h.1 a o * toll l π cost n (next o) = ∑ o, W.p h.1 a o * after o := by
          have eb : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = μ' o := fun o => ite_eq_left hl'
          rw [turn, ite_eq_left hl']
          simp only [eb, hafter, mul_add, sum_add_distrib]
          split_ifs <;> simp
        have tail : ∀ o, 0 < W.p h.1 a o → after o ≤ n * t + 2 * U * room n (μ' o) + m * e n (next o) := fun o ho => by
          simp only [hafter]
          have rm0 := mul_nonneg (by positivity : 0 ≤ 2 * U) (T.room_nn n _ (some o ho))
          rcases m with _ | m
          · have : n = 0 := by omega
            subst this
            simp only [ite_true, toll, Nat.cast_zero, zero_mul, zero_add, add_zero]
            exact rm0
          · have hmH : (m + 1) * H = m * H + H := Nat.succ_mul m H
            rw [ite_eq_right (by omega : n ≠ 0)]
            have k' := (come_left K ho).2 hl'
            have e4 : (next o).2.2 = μ' o := ite_eq_left hl'
            have h2 := ih m (next o) (some o ho) (by rw [n2]; omega)
            rw [n1, e4, T.self] at h2
            push_cast
            by_cases hf : F (μ' o)
            · have h3 := h2.2 hf (by simpa using K0.le)
              simp only [hmiss, ite_eq_left hf]
              rw [Real.exp_zero, sub_self, mul_zero, add_zero, zero_add] at h3
              linarith only [h3, e0 n (next o)]
            · have h3 := h2.1
              have h4 : 2 * Kk ≤ e n (next o) := le_mul_of_one_le_right (by linarith) (T.fails n _ (some o ho) hf)
              simp only [hmiss, ite_eq_right hf]
              linarith [slK (next o)]
        have xs : x ≤ sl h := by
          rw [hxd, excess, ite_eq_left hl', add_zero]
          simp only [hsl, hl', Nat.cast_zero, zero_add, one_mul]
          linarith [le_top (tell h.2.2) h.1 a, hlo h.1 a]
        rw [et, add_assoc, ea]
        push_cast
        constructor
        · have h2 := avg (f := after) (c := n * t + 2 * U * room (n + 1) h.2.1) fun o ho => by linarith [tail o ho, rm o]
          linarith
        · intro hFν hle
          have h2 := avg (f := after) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - 2 * U * g') fun o ho => by linarith [tail o ho, rg o]
          rcases le_or_gt (aa * (Real.exp g' - 1)) Kk with hc | hc
          · have h3 := nr hFν hc
            have h4 := cx g' (g0.trans gg)
            rw [min_eq_right hc] at h4
            have h5 : ((H : ℝ) - left h.1) / H = 1 := by rw [hl', Nat.cast_zero, sub_zero, div_self hH'.ne']
            rw [h5, mul_one, ← haa] at h3
            have h6 := mul_nonneg U0 (g0.trans gg)
            linarith
          · linarith [brk hc, slK h, coef _ q01.1 q01.2]
      · have hold : ∀ o, begun left h.1 h.2.2 (write h.2.1 h.1 a (W.pay h.1 a o)) = h.2.2 := fun o => ite_eq_right hl'.ne'
        have e4 : ∀ o, (next o).2.2 = h.2.2 := hold
        have t0 : turn W write (begun left) left tell miss n h a = 0 := by
          rw [turn, ite_eq_right hl'.ne']; simp only [hold, sub_self, mul_zero, sum_const_zero]
        have kk : ∀ o, 0 < W.p h.1 a o → (left (next o).1 : ℝ) + 1 = left h.1 := fun o ho => by rw [n2]; exact_mod_cast (come_left K ho).1 hl'
        have hn : ∀ o, 0 < W.p h.1 a o → n = m * H + left (next o).1 + 1 := fun o ho => by have := (come_left K ho).1 hl'; rw [n2]; omega
        have xs : x + ∑ o, W.p h.1 a o * sl (next o) ≤ sl h := by
          have h2 : ∑ o, W.p h.1 a o * sl (next o) = ∑ o, W.p h.1 a o * top (tell h.2.2) (W.come h.1 a o) - left h.1 * lo := by
            have h3 : ∀ o, W.p h.1 a o * sl (next o) = W.p h.1 a o * top (tell h.2.2) (W.come h.1 a o) - W.p h.1 a o * (left h.1 * lo) := fun o => by
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e]; ring
              · simp only [hsl]; rw [kk o e, e4, n2]; ring
            rw [sum_congr rfl fun o _ => h3 o, sum_sub_distrib, ← sum_mul, W.one, one_mul]
          rw [h2, W.moves]
          simp only [hsl, hxd, excess, ite_eq_right hl'.ne']
          linarith [le_top (tell h.2.2) h.1 a, hlo h.1 a]
        rw [et, t0, add_zero]
        push_cast
        constructor
        · have h2 := avg (f := fun o => toll l π cost n (next o) - sl (next o)) (c := n * t + 2 * U * room (n + 1) h.2.1) fun o ho => by
            have h3 := (ih m (next o) (some o ho) (hn o ho)).1
            rw [n1] at h3; linarith [rm o]
          simp only [mul_sub, sum_sub_distrib] at h2
          linarith
        · intro hFν hle
          rcases le_or_gt (aa * (Real.exp g' - 1)) Kk with hc | hc
          · have h2 := avg (f := fun o => toll l π cost n (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - (a' + b' * ((H - left h.1) / H)) * (Real.exp g' - 1)) fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).2
              have e5 : gone h.2.2 (μ' o) = g' := T.ups n h o hh
              rw [e4, kk o ho, n1, e5] at h3
              linarith [h3 hFν hc, rg o]
            linarith [nr hFν hc]
          · have h2 := avg (f := fun o => toll l π cost n (next o) - sl (next o)) (c := n * t + 2 * U * (g + room (n + 1) h.2.1) - 2 * U * g') fun o ho => by
              have h3 := (ih m (next o) (some o ho) (hn o ho)).1
              rw [n1] at h3; linarith [rg o]
            simp only [mul_sub, sum_sub_distrib] at h2
            linarith [brk hc, slK h, coef _ q01.1 q01.2]
  have h2 := (key N m x₁ .start (by rw [hN]; exact (Nat.succ_mul m H).trans (by rw [add_assoc]; exact congrArg _ h0.symm))).2 T.start (by simp only [hx₁]; rw [T.self]; simpa using K0.le)
  simp only [hx₁, T.self, Real.exp_zero, sub_self, mul_zero, add_zero, zero_add, he] at h2
  linarith
end Any

/-! ### Only new directions listed -/

section Spans
variable {P A X Y : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A] {j : Type*} [Fintype j] [DecidableEq j]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {χ : P → A → j → ℝ} {lo R Θ : ℝ}

/-- What the listed keys span. -/
def met (χ : P → A → j → ℝ) (S : List (P × A)) : Submodule ℝ (j → ℝ) := Submodule.span ℝ {f | ∃ e ∈ S, χ e.1 e.2 = f}

lemma met_mono {S S' : List (P × A)} (h : ∀ e ∈ S, e ∈ S') : met χ S ≤ met χ S' := Submodule.span_mono fun _ ⟨e, he, h'⟩ => ⟨e, h e he, h'⟩

open Classical in
/-- Some weights that read `t` at all listed places: least squares, say. -/
noncomputable def fits (χ : P → A → j → ℝ) (t : P → A → ℝ) (S : List (P × A)) : j → ℝ := if h : ∃ m, ∀ e ∈ S, χ e.1 e.2 ⬝ᵥ m = t e.1 e.2 then h.choose else 0

open Classical in
/-- **The critic.** What is in the span of the listed keys is read by them; anything else is told the most acts can pay. -/
noncomputable def beyond (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) : ℕ → P → A → ℝ
  | 0, _, _ => 0
  | l + 1, x, a => if χ x a ∈ met χ S then χ x a ⬝ᵥ fits χ (ahead Q₀ (top fun x a => u (x, Fin.ofNat (H + 1) l) a + beyond Q₀ H χ lo R S u l x a)) S else (l + 1) * (lo + R)

noncomputable def told' (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) (l : ℕ) (x : P) (a : A) : ℝ := u (x, Fin.ofNat (H + 1) l) a + beyond Q₀ H χ lo R S u l x a
noncomputable def tells' (Q₀ : Map P A X) (H : ℕ) (χ : P → A → j → ℝ) (lo R : ℝ) (S : List (P × A)) (u : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) (a : A) : ℝ := u g a + beyond Q₀ H χ lo R S u g.2.val g.1 a

variable {S : List (P × A)} {u : P × Fin (H + 1) → A → ℝ}

/-- In the span it is read right, whatever is told of the places after. -/
lemma fits_eq (hC : Linear Q₀ χ H lo R Θ 0) {l : ℕ} (hl : l ≤ H) {f : P → ℝ} (hf : ∀ x, l * lo ≤ f x ∧ f x ≤ l * (lo + R)) {x : P} {a : A} (hx : χ x a ∈ met χ S) : χ x a ⬝ᵥ fits χ (ahead Q₀ f) S = ahead Q₀ f x a := by
  classical
  obtain ⟨θ, -, h2⟩ := hC l hl f hf
  have h3 : ∀ x a, χ x a ⬝ᵥ θ = ahead Q₀ f x a := fun x a => by linarith [abs_nonpos_iff.1 (h2 x a)]
  have ex : ∃ m, ∀ e ∈ S, χ e.1 e.2 ⬝ᵥ m = ahead Q₀ f e.1 e.2 := ⟨θ, fun e _ => h3 _ _⟩
  have h4 : ∀ g ∈ met χ S, g ⬝ᵥ fits χ (ahead Q₀ f) S = g ⬝ᵥ θ := fun g hg => by
    unfold met at hg
    induction hg using Submodule.span_induction with
    | mem g hg => obtain ⟨e, he, rfl⟩ := hg; rw [h3, fits, dite_eq_left ex]; exact ex.choose_spec e he
    | zero => simp
    | add g g' _ _ h h' => rw [add_dotProduct, h, h', add_dotProduct]
    | smul c g _ h => rw [smul_dotProduct, h, smul_dotProduct]
  rw [h4 _ hx, h3]

lemma top_told (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {l : ℕ} (h : ∀ x a, (l : ℝ) * lo ≤ beyond Q₀ H χ lo R S u l x a ∧ beyond Q₀ H χ lo R S u l x a ≤ l * (lo + R)) (x : P) :
    ((l + 1 : ℕ) : ℝ) * lo ≤ top (told' Q₀ H χ lo R S u l) x ∧ top (told' Q₀ H χ lo R S u l) x ≤ (l + 1 : ℕ) * (lo + R) := by
  push_cast
  constructor
  · refine le_trans ?_ (le_top _ x (Classical.arbitrary A))
    unfold told'; linarith [(h x (Classical.arbitrary A)).1, (hu (x, Fin.ofNat (H + 1) l) (Classical.arbitrary A)).1]
  · refine sup'_le univ_nonempty _ fun a _ => ?_
    unfold told'; linarith [(h x a).2, (hu (x, Fin.ofNat (H + 1) l) a).2]

lemma beyond_range (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) : ∀ l ≤ H, ∀ x a, (l : ℝ) * lo ≤ beyond Q₀ H χ lo R S u l x a ∧ beyond Q₀ H χ lo R S u l x a ≤ l * (lo + R)
  | 0, _, x, a => by simp [beyond]
  | l + 1, hl, x, a => by
    have r := top_told hu (beyond_range hR hC hu l (by omega))
    by_cases hx : χ x a ∈ met χ S
    · have e : beyond Q₀ H χ lo R S u (l + 1) x a = ahead Q₀ (top (told' Q₀ H χ lo R S u l)) x a := by
        rw [beyond, ite_eq_left hx]; exact fits_eq hC hl r hx
      have b1 := ahead_mono (Q := Q₀) (fun x => (r x).1) x a
      have b2 := ahead_mono (Q := Q₀) (fun x => (r x).2) x a
      rw [ahead_const] at b1 b2
      rw [e]; exact ⟨b1, b2⟩
    · rw [beyond, ite_eq_right hx]; push_cast
      exact ⟨mul_le_mul_of_nonneg_left (by linarith) (by positivity), le_rfl⟩

/-- Over one act: right in the span, and never too little. -/
lemma beyond_eq (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {l : ℕ} (hl : l + 1 ≤ H) {x : P} {a : A} (hx : χ x a ∈ met χ S) :
    beyond Q₀ H χ lo R S u (l + 1) x a = ahead Q₀ (top (told' Q₀ H χ lo R S u l)) x a := by
  rw [beyond, ite_eq_left hx]; exact fits_eq hC hl (top_told hu (beyond_range hR hC hu l (by omega))) hx

lemma beyond_ge (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {l : ℕ} (hl : l + 1 ≤ H) (x : P) (a : A) :
    ahead Q₀ (top (told' Q₀ H χ lo R S u l)) x a ≤ beyond Q₀ H χ lo R S u (l + 1) x a := by
  by_cases hx : χ x a ∈ met χ S
  · exact (beyond_eq hR hC hu hl hx).ge
  · have b2 := ahead_mono (Q := Q₀) (fun x => (top_told hu (beyond_range (S := S) hR hC hu l (by omega)) x).2) x a
    rw [ahead_const] at b2
    rw [beyond, ite_eq_right hx]; exact_mod_cast b2

lemma tells'_top (g : P × Fin (H + 1)) : top (tells' Q₀ H χ lo R S u) g = top (told' Q₀ H χ lo R S u g.2.val) g.1 := by
  have : tells' Q₀ H χ lo R S u g = told' Q₀ H χ lo R S u g.2.val g.1 := by
    funext a; unfold tells' told'; congr 2; exact Prod.ext rfl (Fin.ext (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt g.2.isLt]))
  unfold top; rw [this]

lemma over_plan' (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) {r : P × Fin (H + 1) → A → ℝ} (hr : ∀ g a, r g a ≤ u g a) :
    ∀ l (i : Fin (H + 1)) (x : P), i.val = l → plan (rounds Q₀ H s b h0 h1) r (l + 1) (x, i) ≤ top (tells' Q₀ H χ lo R S u) (x, i)
  | 0, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    simp only [plan, mul_zero, sum_const_zero, add_zero, tells', hi, beyond]; exact hr _ _
  | l + 1, i, x, hi => by
    refine sup'_le univ_nonempty _ fun a _ => le_trans ?_ (le_top _ (x, i) a)
    rw [round_sum (plan (rounds Q₀ H s b h0 h1) r (l + 1)) hi]
    have hl : l + 1 ≤ H := by omega
    have h2 := ahead_mono (Q := Q₀) (f := fun y => plan (rounds Q₀ H s b h0 h1) r (l + 1) (y, Fin.ofNat (H + 1) l)) (f' := top (told' Q₀ H χ lo R S u l)) (fun y => by
      have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
      have := over_plan' hR hC hu hr l (Fin.ofNat (H + 1) l) y e
      rwa [tells'_top, e] at this) x a
    simp only [tells', hi]
    linarith [hr (x, i) a, beyond_ge (S := S) hR hC hu hl x a]

lemma tells'_excess (hR : 0 ≤ R) (hC : Linear Q₀ χ H lo R Θ 0) (hu : ∀ g a, lo ≤ u g a ∧ u g a ≤ lo + R) (r : P × Fin (H + 1) → A → ℝ) (g : P × Fin (H + 1)) {a : A} (hx : χ g.1 a ∈ met χ S) :
    excess (rounds Q₀ H s b h0 h1) (fun g => g.2.val) r (tells' Q₀ H χ lo R S u) g a = u g a - r g a := by
  obtain ⟨x, i⟩ := g
  rcases hi : i.val with _ | l
  · simp only [excess, hi, ite_true, tells', beyond]; ring
  · have hl : l + 1 ≤ H := by omega
    have e : (Fin.ofNat (H + 1) l).val = l := by rw [Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
    rw [excess, ite_eq_right (by simp only [hi]; omega), round_sum (top (tells' Q₀ H χ lo R S u)) hi]
    simp only [tells'_top, e, tells', hi]
    rw [beyond_eq hR hC hu hl hx]; ring
end Spans

section SpanAgent
variable {P A X Y O : Type*} [Fintype X] [Fintype Y] [Fintype O] [Fintype A] [Nonempty A] {j k : Type*} [Fintype j] [DecidableEq j] [Fintype k] [DecidableEq k]
variable {Q₀ : Map P A X} {H : ℕ} {s : Y → ℝ} {b : Y → P} {h0 : ∀ y, 0 ≤ s y} {h1 : ∑ y, s y = 1} {W : World (rounds Q₀ H s b h0 h1) O}
variable {χ : P → A → j → ℝ} {φ : P × Fin (H + 1) → A → k → ℝ} {w : k → ℝ} {v ζ Y' S E B Θ lo R θ : ℝ} {N m : ℕ} {g₀ : P × Fin (H + 1)}

open Classical in
/-- An own act is listed if its key is outside what the listed ones span. -/
noncomputable def list' (χ : P → A → j → ℝ) (L : List (P × A)) (x : P) (a : A) : List (P × A) := if χ x a ∈ met χ L then L else (x, a) :: L

noncomputable def writes' (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v : ℝ) (μ : Mem P A k) (g : P × Fin (H + 1)) (a : A) (y : ℝ) : Mem P A k := ((filter φ v 0 0 0 0).write μ.1 g a y, list' χ μ.2 g.1 a)
noncomputable def hears' (Q₀ : Map P A X) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (ζ E lo R : ℝ) (μ : Mem P A k) : P × Fin (H + 1) → A → ℝ := tells' Q₀ H χ lo R μ.2 ((filter φ 0 ζ E lo R).hope μ.1)

/-- The agent: the critic is made anew from at most `|χ|` own acts when an episode begins. It is told nothing of the critic's size or grain. -/
noncomputable abbrev spanned (W : World (rounds Q₀ H s b h0 h1) O) (φ : P × Fin (H + 1) → A → k → ℝ) (χ : P → A → j → ℝ) (v : ℝ) := life W (writes' φ χ v) (begun fun g => g.2.val)

lemma list'_len (L : List (P × A)) (x : P) (a : A) (h : L.length ≤ Module.finrank ℝ (met χ L)) : (list' χ L x a).length ≤ Module.finrank ℝ (met χ (list' χ L x a)) := by
  by_cases hx : χ x a ∈ met χ L
  · rw [list', ite_eq_left hx]; exact h
  · rw [list', ite_eq_right hx]
    have lt : met χ L < met χ ((x, a) :: L) := lt_of_le_of_ne (met_mono fun e he => List.mem_cons_of_mem _ he) fun e => hx (by rw [e]; exact Submodule.subset_span ⟨(x, a), List.mem_cons_self, rfl⟩)
    have := Submodule.finrank_lt_finrank_of_lt lt
    rw [List.length_cons]; omega

lemma spanned_inv (hv : 0 < v) {n h} (hh : Some (spanned W φ χ v) N (g₀, ((1, 0), []), ((1, 0), [])) n h) :
    Follow h.2.2.1.1 h.2.1.1.1 ∧ h.2.2.2 <:+ h.2.1.2 ∧ h.2.1.2.length ≤ Module.finrank ℝ (met χ h.2.1.2) := by
  induction hh with
  | start => exact ⟨.self .one, List.suffix_rfl, by simp⟩
  | @next n h a o hh _ _ ih =>
    obtain ⟨i1, i2, i3⟩ := ih
    set l := spanned W φ χ v
    have s1 := i1.step hv (φ h.1 a)
    have s2 : h.2.2.2 <:+ list' χ h.2.1.2 h.1.1 a := by
      unfold list'; split_ifs
      · exact i2
      · exact i2.trans (List.suffix_cons _ _)
    have s3 := list'_len (χ := χ) h.2.1.2 h.1.1 a i3
    by_cases ho : h.1.2.val = 0
    · have e2 : (l.next h a o).2.2 = (l.next h a o).2.1 := ite_eq_left ho
      rw [e2]; exact ⟨.self s1.pos', List.suffix_rfl, s3⟩
    · have e2 : (l.next h a o).2.2 = h.2.2 := ite_eq_right ho
      rw [e2]; exact ⟨s1, s2, s3⟩

/-- **At most as many own acts are listed as there are keys**, in any life. -/
theorem listed_le (hv : 0 < v) {n h} (hh : Some (spanned W φ χ v) N (g₀, ((1, 0), []), ((1, 0), [])) n h) : h.2.1.2.length ≤ Fintype.card j :=
  (spanned_inv hv hh).2.2.trans ((Submodule.finrank_le _).trans_eq (Module.finrank_fintype_fun_eq_card ℝ))

/-- **`keyed_loss` at `ε = 0` with no `v'`, no `Θ` and no `log (1 / v')`.** The critic costs two episodes a key, once, on top of what the pay costs. -/
theorem spanned_loss [Nonempty k] (hv : 0 < v) (hY : 0 < Y') (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ)
    (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y') (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B) (hE : E = reach k ζ Y' S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hC : Linear Q₀ χ H lo R Θ 0)
    (hN : N = (m + 1) * (H + 1)) (h0' : g₀.2.val + 1 = H + 1) {H' : Type*} {L : Life H' A O} {b' : H' → P × Fin (H + 1)} (C : Over W L b') (σ : ℕ → H' → A) {x₀ : H'} (hx : b' x₀ = g₀) :
    earn L σ N x₀ - earn (spanned W φ χ v) (act (hears' Q₀ φ χ ζ E lo R)) N (g₀, ((1, 0), []), ((1, 0), [])) ≤
      N * (θ + 2 * ζ) + 2 * (R * (H + 1 : ℕ)) * (nats k B v N / Real.log (1 + R * (H + 1 : ℕ) / (v * E / θ)) + Fintype.card j) + 2 * R := by
  classical
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB00 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB00 N
  have hSE : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hSE
  set tell : Mem P A k → P × Fin (H + 1) → A → ℝ := hears' Q₀ φ χ ζ E lo R with htell
  set π : ℕ → (P × Fin (H + 1)) × Mem P A k × Mem P A k → A := act tell with hπ
  set l := spanned W φ χ v with hl
  set x₁ : (P × Fin (H + 1)) × Mem P A k × Mem P A k := (g₀, ((1, 0), []), ((1, 0), [])) with hx₁
  have K : Clock (rounds Q₀ H s b h0 h1) (H + 1) (fun g => g.2.val) := rounds_clock Q₀ H s b h0 h1
  set hope := fun μ : Mem P A k => (filter φ 0 ζ E lo R).hope μ.1 with hhope
  have rng : ∀ μ g a, lo ≤ hope μ g a ∧ hope μ g a ≤ lo + R := fun μ g a => ⟨cut_low _ _ _, cut_top hR.le _⟩
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1.1) (fun _ h => h.2.1.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.1.2) • _ = h.2.1.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y' S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : (P × Fin (H + 1)) × Mem P A k × Mem P A k) => h.2.1.1.1) (fun _ h => h.2.1.1.2) w ζ Y' S v N with hst
  set F : Mem P A k → Prop := fun μ => μ.1.1.PosDef ∧ Belief.energy μ.1.1 μ.1.2 w ≤ E with hF
  have inv : ∀ {n h}, Some l N x₁ n h → _ := fun hh => spanned_inv hv hh
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.1.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have high : ∀ μ, F μ → ∀ g a, W.r g a ≤ hope μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  have amgm : ∀ {c e z : ℝ}, 0 < c → 0 ≤ e → 0 ≤ z → 2 * (√e * √z) ≤ e / c + c * z := fun {c e z} hc he hz => by
    have h1 := sq_nonneg (√e - c * √z)
    have h2 := Real.sq_sqrt he
    have h3 := Real.sq_sqrt hz
    rw [show e / c + c * z = (e + c ^ 2 * z) / c by field_simp, le_div_iff₀ hc]
    have h4 : (√e - c * √z) ^ 2 = √e ^ 2 - 2 * c * (√e * √z) + c ^ 2 * √z ^ 2 := by ring
    rw [h4, h2, h3] at h1; linarith
  set aa := v * E / θ with haa
  have a0 : 0 < aa := by positivity
  set Kk := R * (H + 1 : ℕ) with hKk
  have K0 : 0 < Kk := by positivity
  have lg0 : 0 < Real.log (1 + Kk / aa) := Real.log_pos (lt_add_of_pos_right _ (by positivity))
  set bad : ℕ → (P × Fin (H + 1)) × Mem P A k × Mem P A k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  -- a new direction is priced at a little over what breaks a plan
  have all : ∀ δ > 0, earn L σ N x₀ - earn l π N x₁ ≤ N * (θ + 2 * ζ) + 2 * (Kk / Real.log (1 + Kk / aa)) * (nats k B v N + (Real.log (1 + Kk / aa) + δ) * Fintype.card j) + 2 * R := by
    intro δ hδ
    set Λ := Real.log (1 + Kk / aa) + δ with hΛ
    have Λ0 : 0 < Λ := by positivity
    have brk : ∀ z, Λ ≤ z → ¬ (aa + 0) * (Real.exp z - 1) ≤ Kk := fun z hz hle => by
      have h2 : 1 + Kk / aa < Real.exp z := by
        rw [← Real.log_lt_iff_lt_exp (by positivity)]; linarith
      have h3 : aa * (Kk / aa) = Kk := by field_simp
      have h4 := mul_lt_mul_of_pos_left h2 a0
      rw [mul_add, h3] at h4
      rw [add_zero] at hle; linarith
    set gone : Mem P A k → Mem P A k → ℝ := fun ν μ => nats' ν.1.1 μ.1.1 + Λ * ((μ.2.length : ℝ) - ν.2.length) with hgone
    set y : (P × Fin (H + 1)) × Mem P A k × Mem P A k → ℝ := fun h => φ h.1 (π 0 h) ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 (π 0 h) / v with hy
    set room : ℕ → Mem P A k → ℝ := fun n μ => Gaussian.room v B n μ.1.1 + Λ * ((Fintype.card j : ℝ) - μ.2.length) with hroom
    have grow : ∀ (L : List (P × A)) x a, (L.length : ℝ) ≤ (list' χ L x a).length := fun L x a => by
      unfold list'; split_ifs
      · exact le_rfl
      · rw [List.length_cons]; push_cast; linarith
    have T : BreaksOnce W (fun g => g.2.val) (H + 1) N (writes' φ χ v) tell g₀ ((1, 0), []) F gone (fun h => gone h.2.2 (writes' φ χ v h.2.1 h.1 (π 0 h) 0)) y room bad lo R (θ + 2 * ζ) aa 0 :=
      { start := ⟨.one, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩
        range := fun μ g => by
          rw [htell]; unfold hears'; rw [tells'_top]
          have := top_told (rng μ) (beyond_range (S := μ.2) hR.le hC (rng μ) g.2.val (by omega)) g.1
          push_cast at this; exact this
        begins := fun μ g hg hμ => by
          obtain ⟨x, i⟩ := g
          exact over_plan' (s := s) (b := b) (h0 := h0) (h1 := h1) hR.le hC (rng μ) (high μ hμ) H i x (by simpa using hg)
        near := fun n h hh hμ hq => by
          obtain ⟨i1, i2, -⟩ := inv hh
          set a := π 0 h with ha
          by_cases hk : χ h.1.1 a ∈ met χ h.2.2.2
          · have e1 := tells'_excess (s := s) (b := b) (h0 := h0) (h1 := h1) (S := h.2.2.2) hR.le hC (rng h.2.2) W.r h.1 hk
            refine e1.trans_le ?_
            set z := φ h.1 a ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 a with hz
            have z0 : 0 ≤ z := Gaussian.form_nonneg hμ.1 _
            have h1 := (abs_le.1 (two _ hμ h.1 a)).2
            have h2 := (abs_le.1 (hr' h.1 a)).1
            have h3 := amgm (c := E / θ) (by positivity) hE0.le z0
            rw [show E / (E / θ) = θ by field_simp] at h3
            rw [dotProduct_sub] at h1
            have h4 : aa * y h = E / θ * z := by simp only [hy, haa]; rw [← ha, ← hz]; field_simp
            rw [h4, zero_div, zero_mul, add_zero]
            exact cut_sub (hlo _ _) (by linarith) (by positivity)
          · refine absurd hq (brk _ ?_)
            have g1 : 0 ≤ nats' h.2.2.1.1 (Belief.stepP v (φ h.1 a) h.2.1.1.1) := (i1.step hv _).nn
            have g2 : (h.2.2.2.length : ℝ) + 1 ≤ (list' χ h.2.1.2 h.1.1 a).length := by
              by_cases hk' : χ h.1.1 a ∈ met χ h.2.1.2
              · have ne : h.2.2.2.length ≠ h.2.1.2.length := fun e => hk (by rw [i2.eq_of_length e]; exact hk')
                have := i2.length_le
                rw [list', ite_eq_left hk']; exact_mod_cast (by omega : h.2.2.2.length + 1 ≤ h.2.1.2.length)
              · rw [list', ite_eq_right hk', List.length_cons]; exact_mod_cast Nat.succ_le_succ i2.length_le
            change Λ ≤ nats' h.2.2.1.1 (Belief.stepP v (φ h.1 a) h.2.1.1.1) + Λ * (((list' χ h.2.1.2 h.1.1 a).length : ℝ) - h.2.2.2.length)
            have := mul_le_mul_of_nonneg_left (show (1 : ℝ) ≤ ((list' χ h.2.1.2 h.1.1 a).length : ℝ) - h.2.2.2.length by linarith) Λ0.le
            linarith
        self := fun μ => by simp [hgone, nats']
        gone_nn := fun n h hh => add_nonneg (inv hh).1.nn (mul_nonneg Λ0.le (sub_nonneg.2 (by exact_mod_cast (inv hh).2.1.length_le)))
        ups := fun n h o _ => rfl
        grows := fun n h hh => by
          obtain ⟨i1, i2, -⟩ := inv hh
          have g1 := i1.grows hv (φ h.1 (π 0 h))
          have g2 := grow h.2.1.2 h.1.1 (π 0 h)
          have p1 : 0 ≤ φ h.1 (π 0 h) ⬝ᵥ h.2.2.1.1 *ᵥ φ h.1 (π 0 h) / v := div_nonneg (Gaussian.form_nonneg i1.pos _) hv.le
          have g3 : (0 : ℝ) ≤ h.2.1.2.length - h.2.2.2.length := sub_nonneg.2 (by exact_mod_cast i2.length_le)
          have x2 := Real.one_le_exp (mul_nonneg Λ0.le g3)
          have g4 : Real.exp (Λ * ((h.2.1.2.length : ℝ) - h.2.2.2.length)) ≤ Real.exp (Λ * (((list' χ h.2.1.2 h.1.1 (π 0 h)).length : ℝ) - h.2.2.2.length)) := Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (by linarith) Λ0.le)
          change Real.exp (_ + _) + _ ≤ Real.exp (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + _)
          rw [Real.exp_add, Real.exp_add]
          refine le_trans ?_ (mul_le_mul g1 g4 (by positivity) (by positivity))
          have q1 := mul_nonneg p1 (sub_nonneg.2 x2)
          simp only [hy]; linarith
        y_nn := fun n h hh => div_nonneg (Gaussian.form_nonneg (inv hh).1.pos _) hv.le
        spends := fun n h o hh => by
          obtain ⟨i1, -, -⟩ := inv hh
          have r1 := Gaussian.room_step hv (hB h.1 (π 0 h)) i1.pos' n
          have d1 := Gaussian.logdet_step (φ := φ h.1 (π 0 h)) hv i1.pos'
          change (nats' h.2.2.1.1 (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + Λ * (((list' χ h.2.1.2 h.1.1 (π 0 h)).length : ℝ) - h.2.2.2.length)) + (Gaussian.room v B n (Belief.stepP v (φ h.1 (π 0 h)) h.2.1.1.1) + Λ * ((Fintype.card j : ℝ) - (list' χ h.2.1.2 h.1.1 (π 0 h)).length)) ≤ (nats' h.2.2.1.1 h.2.1.1.1 + Λ * ((h.2.1.2.length : ℝ) - h.2.2.2.length)) + (Gaussian.room v B (n + 1) h.2.1.1.1 + Λ * ((Fintype.card j : ℝ) - h.2.1.2.length))
          unfold nats'; linarith
        room_nn := fun n h hh => add_nonneg (Gaussian.room_nonneg hv hB00 (inv hh).1.pos' n) (mul_nonneg Λ0.le (sub_nonneg.2 (by exact_mod_cast listed_le hv hh)))
        bad_nn := fun n h => by simp only [hbad]; positivity
        fails := fun n h hh hn => by
          have hP := (inv hh).1.pos'
          have h1 : E < Belief.energy h.2.1.1.1 h.2.1.1.2 w := not_le.1 fun hle => hn ⟨hP, hle⟩
          have h2 := Mm.nats_le hv hB00 Rd.key hh
          have h3 : 4 * Y' ^ 2 / v * st n h = Belief.energy h.2.1.1.1 h.2.1.1.2 w - S ^ 2 + (Y' + ζ) ^ 2 / v * Real.log h.2.1.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
            rw [hst, stake, ← mul_assoc, show 4 * Y' ^ 2 / v * (v / (4 * Y' ^ 2)) = 1 by field_simp, one_mul]
          have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y' + ζ) ^ 2 / v)
          have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
          have h6 : E = S ^ 2 + (Y' + ζ) ^ 2 / v * nats k B v N + 4 * Y' ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
          have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y' ^ 2 / v * Real.log N ≤ 4 * Y' ^ 2 / v * st n h) (by positivity)
          have h8 := Real.exp_le_exp.2 h7
          rw [Real.exp_log hN'] at h8
          simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
        fair := fun n h hh => by
          have h1 := stake_step Mm hv hY hζ Rd hh (act tell n h)
          have e1 : ∑ o, W.p h.1 (act tell n h) o * bad n (l.next h (act tell n h) o) = 1 / N * ∑ o, W.p h.1 (act tell n h) o * Real.exp (st n (l.next h (act tell n h) o)) := by
            rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hbad]; ring
          exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity)) }
    have main := T.loss K hR hlo hhi (by positivity) a0 le_rfl hN h0' C σ hx
    refine main.trans ?_
    have r1 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at r1
    have U0 : 0 ≤ 2 * (Kk / Real.log (1 + Kk / aa)) := by positivity
    have e : room N ((1, 0), []) ≤ nats k B v N + Λ * Fintype.card j := by
      simp only [hroom, List.length_nil, Nat.cast_zero, sub_zero]; exact add_le_add r1 le_rfl
    have r3 := mul_le_mul_of_nonneg_left e U0
    rw [add_zero, ← hKk]
    have h4 : 2 * Kk * (m * bad N x₁) ≤ 2 * R := by
      have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
        simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
        exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
      have h6 : (m : ℝ) * (H + 1 : ℕ) ≤ N := by rw [hN]; push_cast; nlinarith
      calc 2 * Kk * (m * bad N x₁) ≤ 2 * Kk * (m * (1 / N * 1)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (by positivity)) m.cast_nonneg) (by positivity)
        _ = 2 * R * (m * (H + 1 : ℕ) / N) := by rw [hKk]; ring
        _ ≤ 2 * R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) (by positivity)
        _ = _ := mul_one _
    exact add_le_add (add_le_add le_rfl r3) h4
  refine le_of_forall_pos_le_add fun c hc => ?_
  set D := 2 * (Kk / Real.log (1 + Kk / aa)) * Fintype.card j with hD
  have D0 : 0 ≤ D := by positivity
  refine (all (c / (D + 1)) (by positivity)).trans ?_
  have h2 : D * (c / (D + 1)) ≤ c := by
    rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
  have h3 : 2 * (Kk / Real.log (1 + Kk / aa)) * (nats k B v N + (Real.log (1 + Kk / aa) + c / (D + 1)) * Fintype.card j) = 2 * Kk * (nats k B v N / Real.log (1 + Kk / aa) + Fintype.card j) + D * (c / (D + 1)) := by
    have alg : ∀ (K L J d q : ℝ), L ≠ 0 → 2 * (K / L) * (J + (L + q) * d) = 2 * K * (J / L + d) + 2 * (K / L) * d * q := fun K L J d q hL => by field_simp; ring
    exact alg _ _ _ _ _ lg0.ne'
  rw [h3]; linarith
end SpanAgent

/-! ### Which single write -/

section Single
open Fails hiding keys

/-- **In the room of `told_once` and `replaced` a single write does do**: the own key alone, once, to today's target, along `P f` with `P` the inverse of what was listed, as KTD's gain is. It leaves the other listed key where it was. After the first episode all is right. -/
theorem one_write (n : ℕ) :
    (!![1, -1; -1, 2] : Matrix (Fin 2) (Fin 2) ℝ) * (vecMulVec (Fails.keys 0) (Fails.keys 0) + vecMulVec (Fails.keys 1) (Fails.keys 1)) = 1 ∧
    earn (stay fun m a => Fails.along (!![1, -1; -1, 2] *ᵥ Fails.keys a) (Fails.keys a) (follows a) m) does (2 * (n + 1)) (none, ![1, -1 / 2]) = n * (1 / 2) := by
  constructor
  · ext i i'; fin_cases i <;> fin_cases i' <;> simp [Fails.keys, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
  · have d0 : (!![1, -1; -1, 2] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ Fails.keys 0 = ![1, -1] := by ext i; fin_cases i <;> simp [Fails.keys]
    have d1 : (!![1, -1; -1, 2] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ Fails.keys 1 = ![0, 1] := by ext i; fin_cases i <;> simp [Fails.keys]; norm_num
    have pick : ∀ k, does k (none, ![1, -1 / 2]) = 0 := fun k => by
      by_contra e
      have h3 := le_top (reads ![1, -1 / 2]) none 0
      rw [← Episodes.best_top] at h3
      have : ∀ a : Fin 3, a ≠ 0 → reads ![1, -1 / 2] none a < reads ![1, -1 / 2] none 0 := fun a ha => by fin_cases a <;> simp_all [reads, fees, Fails.keys] <;> norm_num
      exact absurd (this _ e) (not_lt.2 h3)
    have go : Fails.along (!![1, -1; -1, 2] *ᵥ Fails.keys 0) (Fails.keys 0) (follows 0) ![1, -1 / 2] = ![0, 1 / 2] := by
      rw [d0]; ext i; fin_cases i <;> simp [Fails.along, Fails.keys, follows]; norm_num
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
    simp only [pick, univ_unique, sum_singleton]
    set wr : (Fin 2 → ℝ) → Fin 3 → Fin 2 → ℝ := fun m a => Fails.along (!![1, -1; -1, 2] *ᵥ Fails.keys a) (Fails.keys a) (follows a) m with hwr
    have e1 : (stay wr).next (none, ![1, -1 / 2]) 0 default = (some 0, ![0, 1 / 2]) := by
      simp only [stay, inn, hall, hwr, ite_true]; rw [go]
    have e2 : ∀ a', (stay wr).next (some 0, ![0, 1 / 2]) a' default = (none, ![0, 1 / 2]) := fun a' => by simp [stay, inn, hall]
    rw [e1, earn]
    simp only [univ_unique, sum_singleton]
    rw [e2, for_ever (a := 1) (by simp only [hwr]; rw [d1]; ext i; fin_cases i <;> simp [Fails.along, Fails.keys, follows]) fun a ha => by fin_cases a <;> simp_all [reads, fees, Fails.keys]; norm_num]
    simp [stay, inn, hall, fees, worth']

/-- Four rooms: pay at the door, what follows, and the keys. `(0, 1 / 2)` reads all four right. -/
noncomputable def due (g : Option (Fin 4)) (a : Fin 4) : ℝ := match g with | none => ![-1 / 2, 0, 1 / 4, -1 / 2] a | some i => ![0, 1 / 2, 0, 1 / 2] i
def kin : Fin 4 → Fin 2 → ℝ := ![![1, 0], ![-1, 1], ![0, 0], ![0, 1]]
noncomputable def tolds (m : Fin 2 → ℝ) (g : Option (Fin 4)) (a : Fin 4) : ℝ := due g a + if g = none then kin a ⬝ᵥ m else 0

/-- Any agent whose weights move by the own act's error to today's target, along ANY direction `G` of anything else it keeps, and that keep whatever way it likes. -/
noncomputable def moved {M : Type*} (G : M → (Fin 2 → ℝ) → Fin 4 → Fin 2 → ℝ) (kp : M → (Fin 2 → ℝ) → Fin 4 → M) : Life (Option (Fin 4) × (Fin 2 → ℝ) × M) (Fin 4) Unit where
  p _ _ _ := 1
  pay h a _ := due h.1 a
  next h a _ := if h.1 = none then (some a, h.2.1 + (due (some a) 0 - kin a ⬝ᵥ h.2.1) • G h.2.2 h.2.1 a, kp h.2.2 h.2.1 a) else (none, h.2)
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- **No write by the own act's error alone does in general.** The first act was hoped to lead to a half and leads to nothing; the fourth is right. The second, the best, has the difference of their keys, so nothing new, and is told a half too little. The third is done, and its reading is right: no error, no move, for ever, whatever the gain. (What is told is the mean; a doubt that comes back isn't covered.) -/
theorem own_error {M : Type*} (G : M → (Fin 2 → ℝ) → Fin 4 → Fin 2 → ℝ) (kp : M → (Fin 2 → ℝ) → Fin 4 → M) (n : ℕ) : ∀ μ : M,
    earn (moved G kp) (fun _ h => best (tolds h.2.1) h.1) (2 * n) (none, ![1 / 2, 1 / 2], μ) = n * (1 / 4) ∧ ∀ m, earn (moved G kp) (fun _ _ => 1) (2 * n) (none, m, μ) = n * (1 / 2) := by
  induction n with
  | zero => intro μ; simp [earn]
  | succ n ih =>
    intro μ
    have pick : best (tolds ![1 / 2, 1 / 2]) none = 2 := by
      by_contra e
      have h3 := le_top (tolds ![1 / 2, 1 / 2]) none 2
      rw [← Episodes.best_top] at h3
      have : ∀ a : Fin 4, a ≠ 2 → tolds ![1 / 2, 1 / 2] none a < tolds ![1 / 2, 1 / 2] none 2 := fun a ha => by fin_cases a <;> simp_all [tolds, due, kin] <;> norm_num
      exact absurd (this _ e) (not_lt.2 h3)
    constructor
    · rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
      simp only [pick, univ_unique, sum_singleton]
      have e1 : (moved G kp).next (none, ![1 / 2, 1 / 2], μ) 2 default = (some 2, ![1 / 2, 1 / 2], kp μ ![1 / 2, 1 / 2] 2) := by simp [moved, due, kin]
      rw [e1, earn]
      simp only [univ_unique, sum_singleton]
      have e2 : ∀ a', (moved G kp).next (some 2, ![1 / 2, 1 / 2], kp μ ![1 / 2, 1 / 2] 2) a' default = (none, ![1 / 2, 1 / 2], kp μ ![1 / 2, 1 / 2] 2) := fun a' => by simp [moved]
      rw [e2, (ih _).1]; push_cast; simp [moved, due]; ring
    · intro m
      rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
      simp only [univ_unique, sum_singleton]
      rw [show (moved G kp).next (none, m, μ) 1 default = (some 1, m + (due (some 1) 0 - kin 1 ⬝ᵥ m) • G μ m 1, kp μ m 1) by simp [moved], earn]
      simp only [univ_unique, sum_singleton]
      rw [show ∀ m' : (Fin 2 → ℝ) × M, (moved G kp).next (some 1, m') 1 default = (none, m') from fun _ => by simp [moved], (ih _).2]
      push_cast; simp [moved, due]; ring

/-- The four are read right by one set of weights. -/
lemma kin_right (a : Fin 4) : kin a ⬝ᵥ ![0, 1 / 2] = due (some a) 0 := by fin_cases a <;> simp [kin, due]
end Single

end Checks
end KeyedLead
end Bamdp

#print axioms Bamdp.KeyedLead.Checks.apart
#print axioms Bamdp.KeyedLead.Checks.few_next
#print axioms Bamdp.KeyedLead.Checks.draws_linear
#print axioms Bamdp.KeyedLead.Checks.BreaksOnce.loss
#print axioms Bamdp.KeyedLead.Checks.listed_le
#print axioms Bamdp.KeyedLead.Checks.spanned_loss
#print axioms Bamdp.KeyedLead.Checks.one_write
#print axioms Bamdp.KeyedLead.Checks.own_error
