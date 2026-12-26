import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Data.List.Chain
import Mathlib.Data.Fintype.Card
import Mathlib.Algebra.Ring.GeomSum
import Mathlib.Tactic

/-!
# Loops, and what a gap in one is worth

A plain world, no histories: states, acts, one act after another in one life. No list of skills; loops come in as what recorded steps contain.

**What a gap is worth.** A loop pays `G` an act once its gaps are closed, the present one `g`. A gap closes for good with chance `q`, and a try takes `c` acts and tells.
* `worth_eq`: with `n` acts left, trying the gaps of one loop in turn adds `Q (n - C) (G - g) - g · (mean acts spent)`, with `Q` the chance that **all** close and `C` the acts to try them all. `which_first`: first the gap with the smaller `c / (1 - q)`.
* `not_alone`: one gap by itself is worth nothing while another of the same loop stays open. What has a worth is the loop.
* `each_round`: a value that takes the chance anew each time round counts at most `Q / (1 - Q)` rounds. A closed gap stays closed, so hope must be one answer for the whole plan. If it does slip open again and that ends the matter, the bound is the truth; if it may be tried again, `Q` of all rounds is (`retry`, review/loops).
* `near_best`: "try a loop if (acts left)(gain)(chance) is more than its acts times the highest pay", in **any** order, loses to one who is told beforehand which gaps close at most `min (C H) (n Q (G - g))` for each loop, summed. A loop that in hope pays no more than the present one adds 0.
* `no_promise`: on such loops the rule spends nothing and one that tries everything new pays for each. Read the other way, a loop whose pay is underrated in hope is never tried.

**The best loop of a record.**
* `best_loop`: if no loop of recorded steps pays more than `lam` an act, nothing put together from them pays more than `lam` an act, but for a fixed amount.
* `round`: a recorded loop with gaps between its steps pays its mean less `κ` times the mean gap, to a life that always joins the step best by value less `κ` times distance, up to a fixed amount and `(Lr + κ L - κ)` times the widths of the joins made. Errors add up over a loop. With `κ (1 - L) ≥ Lr` the last term is gone.
* `one_time_round`: where the world drives apart (`L > 1`) the widths themselves grow, and a loop recorded once, without gap, is lost from any start beside it.

**The whole learner.**
* `one_life`: the learner does at every act what may be best for the acts left, for all its record leaves possible. Over `N` acts it loses to the best that knows the world at most `(2 D + 1) H (M + 1) + m₀ H + N δ`. `M` counts, `ε` apart, the acts that are `Promising` at the start: with `m₀` or more acts to follow they may do as well as the best there is. The rest cost nothing. `D` acts lead from any state to any other.
* `one_life_plain`: the same with exact records, where nothing is assumed of the learner's hope.
* `not_promising`: an act on no plan that in hope pays the best rate is out, once `m₀` is large enough.

What it does not say.
* `one_life` needs `D`: a way back from everywhere. A body that falls and stays down has none.
* `M` is small only if hope is bounded beforehand: how far an act may lead, what it may pay. If anything may follow any new act, every one is promising.
* The world of `one_life` is deterministic, a known act's error `δ` for `ε > 0` is assumed (it follows if the hoped values have a bounded slope, as in C-PACE), and finding the best plan is taken for granted.
* `near_best` is for loops that share no gap and chances that are right. That one told beforehand earns at least what any learner does is not in the file.
* `round` follows one loop. That the best over all loops can be had so is the same with that loop.
* Not new: metric E3 (Kakade, Kearns, Langford), C-PACE (Pazis, Parr), UCRL2 and its diameter, mean cycles (Karp), Weitzman's boxes.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Loops
/-! ### What a gap is worth -/

section Gap
variable {g G n : ℝ}

/-- A loop pays `G` an act once all its gaps are closed; the present one pays `g`. A gap `(q, c)` closes with chance `q`, for good, and a try takes `c` acts that pay nothing and tells which. The gaps are tried in turn; at the first that doesn't close the life goes back to `g`. This is what `n` acts then pay in the mean. -/
def worth (g G : ℝ) : List (ℝ × ℝ) → ℝ → ℝ
  | [], n => n * G
  | (q, c) :: l, n => q * worth g G l (n - c) + (1 - q) * ((n - c) * g)

/-- Acts spent in the mean. -/
def spent : List (ℝ × ℝ) → ℝ
  | [] => 0
  | (q, c) :: l => c + q * spent l

/-- The chance that all close. -/
def all (l : List (ℝ × ℝ)) : ℝ := (l.map Prod.fst).prod

/-- **What the gaps of one loop are worth, together.** The chance that all close times the gain over the acts then left, less the pay given up. So trying is best just if `all l (n - total) (G - g) > g · spent l`. -/
theorem worth_eq : ∀ (l : List (ℝ × ℝ)) (n : ℝ), worth g G l n = n * g + (all l * (n - (l.map Prod.snd).sum) * (G - g) - g * spent l)
  | [], n => by simp [worth, all, spent]; ring
  | (q, c) :: l, n => by
    rw [worth, worth_eq l, spent]
    simp only [all, List.map_cons, List.prod_cons, List.sum_cons]; ring

/-- **One gap alone is worth nothing** if another of the loop can never close (chance `0`): trying it only costs. So a value set on each gap by itself, or on the best pay after one more step of discovery, never starts on a loop with two gaps, whatever it would pay. -/
theorem not_alone {l : List (ℝ × ℝ)} (h : (0:ℝ) ∈ l.map Prod.fst) (n : ℝ) : worth g G l n = n * g - g * spent l := by
  rw [worth_eq, all, List.prod_eq_zero h]; ring

/-- **Which gap of a loop first:** the one with the smaller `c / (1 - q)`, cheap and likely to fail. -/
theorem which_first {q c q' c' : ℝ} (h : c * (1 - q') ≤ c' * (1 - q)) (l : List (ℝ × ℝ)) : ∀ l₀ : List (ℝ × ℝ), (∀ x ∈ l₀, 0 ≤ x.1) → spent (l₀ ++ (q, c) :: (q', c') :: l) ≤ spent (l₀ ++ (q', c') :: (q, c) :: l)
  | [], _ => by simp only [List.nil_append, spent]; linarith
  | (p, d) :: l₀, h0 => by
    simp only [List.cons_append, spent]
    have h1 := which_first h l l₀ fun x hx => h0 x (List.mem_cons_of_mem _ hx)
    have h2 : 0 ≤ p := h0 (p, d) List.mem_cons_self
    have := mul_le_mul_of_nonneg_left h1 h2
    linarith

/-- **A gap that is crossed at its risk in every round** is worth next to nothing if a failed pass ends all hope: a value that takes `Q` for the chance to get round, each time anew, counts at most `Q / (1 - Q)` rounds, however long the life. What is closed has to be kept as closed. -/
theorem each_round {Q R : ℝ} (h0 : 0 ≤ Q) (h1 : Q < 1) (hR : 0 ≤ R) (m : ℕ) : ∑ k ∈ Finset.range m, Q ^ (k + 1) * R ≤ Q / (1 - Q) * R := by
  have h2 : (0:ℝ) < 1 - Q := by linarith
  have h3 : ∑ k ∈ Finset.range m, Q ^ k = (1 - Q ^ m) / (1 - Q) := by
    rw [eq_div_iff h2.ne']; exact geom_sum_mul_neg Q m
  rw [← Finset.sum_mul]
  refine mul_le_mul_of_nonneg_right ?_ hR
  calc _ = Q * ∑ k ∈ Finset.range m, Q ^ k := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => pow_succ' Q k
    _ = Q * ((1 - Q ^ m) / (1 - Q)) := by rw [h3]
    _ ≤ Q * (1 / (1 - Q)) := by gcongr; linarith [pow_nonneg h0 m]
    _ = _ := by ring

/-- A loop to be closed: the chance `Q` that all its gaps close, its pay `G`, and `C` acts to try them all. -/
structure Hope where
  Q : ℝ
  G : ℝ
  C : ℝ

/-- Mean pay of the best loop there is, to one who is told at the start which close. -/
noncomputable def told : List Hope → ℝ → ℝ
  | [], g => g
  | x :: l, g => x.Q * told l (max g x.G) + (1 - x.Q) * told l g

open Classical in
/-- **The rule**: come by the loops in any order, and try one if (acts left) · (gain) · (chance) is more than the most that the acts of the try could pay, `C H`. This is what it earns, each try charged in full. -/
noncomputable def earns (H : ℝ) : List Hope → ℝ → ℝ → ℝ
  | [], n, g => n * g
  | x :: l, n, g => if x.C * H < n * (x.Q * (max g x.G - g)) then x.Q * earns H l (n - x.C) (max g x.G) + (1 - x.Q) * earns H l (n - x.C) g else earns H l n g

/-- What one earns that tries everything new. -/
noncomputable def bold : List Hope → ℝ → ℝ → ℝ
  | [], n, g => n * g
  | x :: l, n, g => x.Q * bold l (n - x.C) (max g x.G) + (1 - x.Q) * bold l (n - x.C) g

/-- **Gaps on loops that in hope pay no more than the present one:** the rule leaves them, one that tries everything new pays for each. The same is the rule's weakness: if hope puts a loop at no more than `g` and it would in truth pay more, it is never tried. -/
theorem no_promise {H : ℝ} (hH : 0 ≤ H) : ∀ (l : List Hope), (∀ x ∈ l, x.G ≤ g ∧ 0 ≤ x.C) → ∀ n, earns H l n g = n * g ∧ bold l n g = n * g - (l.map Hope.C).sum * g
  | [], _, n => by simp [earns, bold]
  | x :: l, h, n => by
    obtain ⟨h1, h2⟩ := h x List.mem_cons_self
    have h3 := no_promise hH l fun y hy => h y (List.mem_cons_of_mem _ hy)
    have h4 : ¬ x.C * H < n * (x.Q * (max g x.G - g)) := by
      rw [max_eq_left h1, sub_self, mul_zero, mul_zero]; exact not_lt.2 (mul_nonneg h2 hH)
    refine ⟨by rw [earns, ite_eq_right h4, (h3 n).1], ?_⟩
    rw [bold, max_eq_left h1, (h3 _).2, List.map_cons, List.sum_cons]; ring

lemma told_mem {H : ℝ} : ∀ (l : List Hope), (∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1 ∧ x.G ≤ H) → ∀ g ≤ H, g ≤ told l g ∧ told l g ≤ H
  | [], _, g, hg => ⟨le_rfl, hg⟩
  | x :: l, h, g, hg => by
    obtain ⟨h1, h2, h3⟩ := h x List.mem_cons_self
    have h4 := told_mem l (fun y hy => h y (List.mem_cons_of_mem _ hy))
    obtain ⟨a1, a2⟩ := h4 g hg
    obtain ⟨b1, b2⟩ := h4 (max g x.G) (max_le hg h3)
    have b3 := (le_max_left g x.G).trans b1
    rw [told]; constructor <;> nlinarith

lemma told_lip : ∀ (l : List Hope), (∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1) → ∀ {a b : ℝ}, a ≤ b → told l b - told l a ≤ b - a
  | [], _, a, b, _ => le_rfl
  | x :: l, h, a, b, hab => by
    obtain ⟨h1, h2⟩ := h x List.mem_cons_self
    have h4 := @told_lip l (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have h5 := h4 hab
    have h6 := h4 (max_le_max_right x.G hab)
    have h7 : max b x.G - max a x.G ≤ b - a := by
      rcases le_total b x.G with h | h
      · rw [max_eq_right h, max_eq_right (hab.trans h)]; linarith
      · rw [max_eq_left h]; linarith [le_max_left a x.G]
    rw [told, told]; nlinarith

/-- **The rule is near the best, in any order, and what leads nowhere costs nothing.** Against one who is told which gaps close, and so against the best learner that knows the chances, the rule loses at most, for each loop, the smaller of: what its tries cost, and what it is worth in the mean. A gap on no loop that could pay more than the present one adds nothing. The loops must not share gaps. -/
theorem near_best {H : ℝ} : ∀ (l : List Hope), (∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1 ∧ x.G ≤ H ∧ 0 ≤ x.C) → ∀ (n g g₀ n₀ : ℝ), 0 ≤ g₀ → g₀ ≤ g → g ≤ H → n ≤ n₀ → 0 ≤ n₀ →
    n * told l g - earns H l n g ≤ (l.map fun x => min (x.C * H) (n₀ * (x.Q * (max g₀ x.G - g₀)))).sum
  | [], _, n, g, g₀, n₀, _, _, _, _, _ => by simp [told, earns]
  | x :: l, h, n, g, g₀, n₀, h0, hg0, hg, hn, hn0 => by
    obtain ⟨h1, h2, h3, h4⟩ := h x List.mem_cons_self
    have hl := fun y (hy : y ∈ l) => h y (List.mem_cons_of_mem _ hy)
    have hH := h0.trans (hg0.trans hg)
    have hG := max_le hg h3
    have gap0 : 0 ≤ max g x.G - g := sub_nonneg.2 (le_max_left _ _)
    have gap : max g x.G - g ≤ max g₀ x.G - g₀ := by
      rcases le_total g x.G with h' | h'
      · rw [max_eq_right h', max_eq_right (hg0.trans h')]; linarith
      · rw [max_eq_left h']; linarith [le_max_left g₀ x.G]
    have most : n * (x.Q * (max g x.G - g)) ≤ n₀ * (x.Q * (max g₀ x.G - g₀)) :=
      (mul_le_mul_of_nonneg_right hn (mul_nonneg h1 gap0)).trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left gap h1) hn0)
    rw [List.map_cons, List.sum_cons, told, earns]
    set S := (l.map fun x => min (x.C * H) (n₀ * (x.Q * (max g₀ x.G - g₀)))).sum
    split_ifs with ht
    · have a1 := near_best l hl (n - x.C) (max g x.G) g₀ n₀ h0 (hg0.trans (le_max_left _ _)) hG (by linarith) hn0
      have a2 := near_best l hl (n - x.C) g g₀ n₀ h0 hg0 hg (by linarith) hn0
      have b1 := (told_mem l (fun y hy => ⟨(hl y hy).1, (hl y hy).2.1, (hl y hy).2.2.1⟩) _ hG).2
      have b2 := (told_mem l (fun y hy => ⟨(hl y hy).1, (hl y hy).2.1, (hl y hy).2.2.1⟩) _ hg).2
      rw [min_eq_left (ht.le.trans most)]
      have c1 := mul_le_mul_of_nonneg_left a1 h1
      have c2 := mul_le_mul_of_nonneg_left a2 (sub_nonneg.2 h2)
      have d1 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b1 h4) h1
      have d2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b2 h4) (sub_nonneg.2 h2)
      linarith
    · have a := near_best l hl n g g₀ n₀ h0 hg0 hg hn hn0
      have b0 : told l g ≤ told l (max g x.G) := by
        have mono : ∀ (l : List Hope), (∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1) → ∀ {a b : ℝ}, a ≤ b → told l a ≤ told l b := fun l => by
          induction l with
          | nil => exact fun _ _ _ h => h
          | cons y l ih =>
            intro hy a b hab
            obtain ⟨k1, k2⟩ := hy y List.mem_cons_self
            have ih := @ih fun z hz => hy z (List.mem_cons_of_mem _ hz)
            rw [told, told]
            exact add_le_add (mul_le_mul_of_nonneg_left (ih (max_le_max_right _ hab)) k1) (mul_le_mul_of_nonneg_left (ih hab) (sub_nonneg.2 k2))
        exact mono l (fun y hy => ⟨(hl y hy).1, (hl y hy).2.1⟩) (le_max_left _ _)
      have b := told_lip l (fun y hy => ⟨(hl y hy).1, (hl y hy).2.1⟩) (le_max_left g x.G)
      have key : n * (x.Q * (told l (max g x.G) - told l g)) ≤ min (x.C * H) (n₀ * (x.Q * (max g₀ x.G - g₀))) := by
        rcases le_total 0 n with hn' | hn'
        · have e := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b h1) hn'
          exact le_min (e.trans (not_lt.1 ht)) (e.trans most)
        · have e : n * (x.Q * (told l (max g x.G) - told l g)) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hn' (mul_nonneg h1 (sub_nonneg.2 b0))
          exact e.trans (le_min (mul_nonneg h4 hH) (mul_nonneg hn0 (mul_nonneg h1 (sub_nonneg.2 (le_max_left _ _)))))
      linarith

end Gap

/-! ### The best loop of a record -/

section Record
variable {E : Type*} [Fintype E] {nxt : E → E → Prop} {r : E → ℝ} {lam M : ℝ}

omit [Fintype E] in
lemma twice : ∀ l : List E, ¬ l.Nodup → ∃ a l₁ l₂ l₃, l = l₁ ++ (a :: l₂ ++ a :: l₃)
  | [], h => (h List.nodup_nil).elim
  | b :: l, h => by
    by_cases hb : b ∈ l
    · obtain ⟨s, t, rfl⟩ := List.append_of_mem hb
      exact ⟨b, [], s, t, rfl⟩
    · obtain ⟨a, l₁, l₂, l₃, h'⟩ := twice l fun h' => h (List.nodup_cons.2 ⟨hb, h'⟩)
      exact ⟨a, b :: l₁, l₂, l₃, by rw [h']; rfl⟩

/-- **Lasting pay comes from loops.** `E` are the recorded steps, `nxt e e'` says that `e'` can follow `e`. If no loop pays more than `lam` an act, then whatever is put together from recorded steps pays at most `lam` an act and once a fixed amount more, however long it goes on. -/
theorem best_loop (hM : 0 ≤ M) (hr : ∀ e, r e - lam ≤ M) (loops : ∀ a l, (a :: l).IsChain nxt → nxt ((a :: l).getLast (List.cons_ne_nil a l)) a → ((a :: l).map r).sum ≤ lam * (a :: l).length) :
    ∀ l : List E, l.IsChain nxt → (l.map r).sum ≤ lam * l.length + Fintype.card E * M := by
  classical
  intro l
  induction hn : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    intro hl
    by_cases hd : l.Nodup
    · have h1 : (l.map r).sum ≤ l.length * (lam + M) := by
        have := List.sum_le_length_nsmul (l.map r) (lam + M) fun x hx => by
          obtain ⟨e, -, rfl⟩ := List.mem_map.1 hx; linarith [hr e]
        rwa [nsmul_eq_mul, List.length_map] at this
      have h2 : (l.length : ℝ) ≤ Fintype.card E := by exact_mod_cast hd.length_le_card
      rw [hn] at h1 h2
      nlinarith
    · obtain ⟨a, l₁, l₂, l₃, rfl⟩ := twice l hd
      obtain ⟨c1, c2, c3⟩ := List.isChain_append.1 hl
      obtain ⟨d1, d2, d3⟩ := List.isChain_append.1 c2
      have hloop := loops a l₂ d1 (d3 _ (List.getLast_mem_getLast? _) a (by simp))
      have hrest := ih (l₁ ++ a :: l₃).length (by simp at hn ⊢; omega) _ rfl
        (List.isChain_append.2 ⟨c1, d2, fun x hx y hy => c3 x hx y (by simpa using hy)⟩)
      simp only [List.map_append, List.sum_append, List.length_append, Nat.cast_add] at hrest hloop hn ⊢
      have hn' : (n : ℝ) = l₁.length + ((a :: l₂).length + (a :: l₃).length) := by exact_mod_cast hn.symm
      rw [hn']; linarith

end Record

/-! ### Living by joined steps -/

section Join
variable {S A : Type*} [PseudoMetricSpace S] {f : S → A → S} {r : S → A → ℝ}

/-- **One act by joined steps.** `V` is any value whose slope is at most `κ`. The life is at `x` and does as in the recorded step `y, a`, for which the value stood at `r y a - lam + V (f y a)` less the price `κ · dist x y` of the join. If pay and movement have slopes `Lr` and `L`, the act falls short of `lam` by no more than the change in `V` and `(Lr + κ L - κ) · dist x y`. -/
theorem one_act {V : S → ℝ} {κ L Lr lam : ℝ} (hκ : 0 ≤ κ) (hV : ∀ x y, V x ≤ V y + κ * dist x y) {x y : S} {a : A} (hf : dist (f y a) (f x a) ≤ L * dist x y) (hr : r y a ≤ r x a + Lr * dist x y) (hx : V x ≤ r y a - lam + V (f y a) - κ * dist x y) :
    lam ≤ r x a + (V (f x a) - V x) + (Lr + κ * L - κ) * dist x y := by
  have h1 := hV (f y a) (f x a)
  have h2 := mul_le_mul_of_nonneg_left hf hκ
  nlinarith

/-- What a recorded loop is worth from `x`: the best step to join, less the price. `c i` is the standing of step `i`. -/
noncomputable def join (κ : ℝ) {m : ℕ} (s : Fin (m + 1) → S) (c : Fin (m + 1) → ℝ) (x : S) : ℝ := Finset.univ.sup' Finset.univ_nonempty fun i => c i - κ * dist x (s i)

/-- How the steps of a loop stand to one another: what is earned over the mean from there to the end. -/
noncomputable def stand {m : ℕ} (p : Fin (m + 1) → ℝ) (lam : ℝ) (i : Fin (m + 1)) : ℝ := ∑ k ∈ Finset.Ici i, (p k - lam)

lemma stand_next {m : ℕ} {p : Fin (m + 1) → ℝ} {lam : ℝ} (h : ∑ i, (p i - lam) = 0) (i : Fin (m + 1)) : stand p lam i = p i - lam + stand p lam (i + 1) := by
  have h1 : stand p lam i = p i - lam + ∑ k ∈ Finset.Ioi i, (p k - lam) := by
    rw [stand, ← Finset.insert_Ioi, Finset.sum_insert (by simp)] 
  rw [h1]; congr 1
  rcases eq_or_ne i (Fin.last m) with rfl | hi
  · rw [Fin.last_add_one, stand]
    have h2 : Finset.Ioi (Fin.last m) = ∅ := by ext k; simp [Fin.le_last]
    have h3 : Finset.Ici (0 : Fin (m + 1)) = Finset.univ := by ext k; simp
    rw [h2, h3, h, Finset.sum_empty]
  · rw [stand]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext k
    simp only [Finset.mem_Ioi, Finset.mem_Ici, Fin.lt_def, Fin.le_def, Fin.val_add_one, ite_eq_right hi]
    omega

/-- **What is left of a loop whose pieces don't quite meet.** The record holds the steps `s i, a i`, one after another round a loop, and between the end of one and the start of the next there may be a gap. Let `lam` be their mean pay less `κ` times the mean gap. A life that always does as in the step that is best to join by `join` earns at least `lam` an act, up to a fixed amount and `(Lr + κ L - κ)` times the widths of the joins it makes. So the errors add up and do not multiply; and nothing is lost to the joins if `κ (1 - L) ≥ Lr`. -/
theorem round {κ L Lr lam : ℝ} (hκ : 0 ≤ κ) (hf : ∀ x y a, dist (f y a) (f x a) ≤ L * dist x y) (hr : ∀ x y a, r y a ≤ r x a + Lr * dist x y) {m : ℕ} (s : Fin (m + 1) → S) (a : Fin (m + 1) → A)
    (hlam : ∑ i, (r (s i) (a i) - κ * dist (f (s i) (a i)) (s (i + 1)) - lam) = 0) :
    let c := stand (fun i => r (s i) (a i) - κ * dist (f (s i) (a i)) (s (i + 1))) lam
    ∀ (x : ℕ → S) (i : ℕ → Fin (m + 1)), (∀ t, join κ s c (x t) = c (i t) - κ * dist (x t) (s (i t))) → (∀ t, x (t + 1) = f (x t) (a (i t))) →
      ∀ N : ℕ, N * lam ≤ ∑ t ∈ Finset.range N, r (x t) (a (i t)) + (join κ s c (x N) - join κ s c (x 0)) + (Lr + κ * L - κ) * ∑ t ∈ Finset.range N, dist (x t) (s (i t)) := by
  intro c x i hi hx N
  have hge : ∀ y k, c k - κ * dist y (s k) ≤ join κ s c y := fun y k => Finset.le_sup' (fun i => c i - κ * dist y (s i)) (Finset.mem_univ k)
  have hV : ∀ y z, join κ s c y ≤ join κ s c z + κ * dist y z := fun y z => Finset.sup'_le _ _ fun k _ => by
    have h1 := hge z k
    have h2 := mul_le_mul_of_nonneg_left (dist_triangle_left z (s k) y) hκ
    linarith
  induction N with
  | zero => simp
  | succ N ih =>
    have h := one_act (f := f) (r := r) (lam := lam) hκ hV (x := x N) (y := s (i N)) (a := a (i N)) (hf _ _ _) (hr _ _ _) (by
      have h1 : c (i N) = _ := stand_next hlam (i N)
      have h2 := hge (f (s (i N)) (a (i N))) (i N + 1)
      rw [hi N, h1]
      change _ ≤ _
      have h3 : c (i N + 1) = stand (fun i => r (s i) (a i) - κ * dist (f (s i) (a i)) (s (i + 1))) lam (i N + 1) := rfl
      rw [← h3]; linarith)
    rw [← hx N] at h
    rw [Finset.sum_range_succ, Finset.sum_range_succ]; push_cast; linarith

/-- **One time round is not enough where the world drives apart.** The record holds a loop without any gap: at `0`, do `0`, be at `0` again, and be paid 1. The world doubles what is off, `x ↦ 2 x + a`. A life that starts off by `ε`, however little, and does as in the record is off by `2 ^ t ε`, and the pay stops for good after some acts. A record of the way back, `a = -2 x`, is needed. -/
theorem one_time_round {ε : ℝ} (h : ε ≠ 0) (x : ℕ → ℝ) (h0 : x 0 = ε) (hx : ∀ t, x (t + 1) = 2 * x t + 0) : (∀ t, x t = 2 ^ t * ε) ∧ ∃ T, ∀ t ≥ T, max 0 (1 - |x t|) = 0 := by
  have h1 : ∀ t, x t = 2 ^ t * ε := fun t => by
    induction t with
    | zero => simp [h0]
    | succ t ih => rw [hx, ih]; ring
  refine ⟨h1, ?_⟩
  obtain ⟨T, hT⟩ := pow_unbounded_of_one_lt (1 / |ε|) (one_lt_two : (1:ℝ) < 2)
  refine ⟨T, fun t ht => max_eq_left ?_⟩
  have h2 : (2:ℝ) ^ T ≤ 2 ^ t := pow_le_pow_right₀ one_le_two ht
  have h3 := (div_lt_iff₀ (abs_pos.2 h)).1 (hT.trans_le h2)
  rw [h1, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2 ^ t)]; linarith

end Join

/-! ### The whole learner in one life -/

section Life
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- What is held possible of each act: a most it can pay, and the states it may lead to. The truth is among it. -/
structure Claim (f : S → A → S) (r : S → A → ℝ) (H : ℝ) where
  p : S → A → ℝ
  dest : S → A → Finset S
  mem : ∀ s a, f s a ∈ dest s a
  le : ∀ s a, r s a ≤ p s a
  most : ∀ s a, p s a ≤ H

/-- What `n` acts can pay at most from `s`, for all that is held possible. -/
noncomputable def hope (c : Claim f r H) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, s => Finset.univ.sup' Finset.univ_nonempty fun a => c.p s a + (c.dest s a).sup' ⟨_, c.mem s a⟩ (hope c n)

/-- The same, if the first act is `a`. -/
noncomputable def by_ (c : Claim f r H) (n : ℕ) (s : S) (a : A) : ℝ := c.p s a + (c.dest s a).sup' ⟨_, c.mem s a⟩ (hope c n)

/-- What `n` acts pay to one who knows the world. -/
noncomputable def best (f : S → A → S) (r : S → A → ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, s => Finset.univ.sup' Finset.univ_nonempty fun a => r s a + best f r n (f s a)

lemma by_le (c : Claim f r H) (n : ℕ) (s : S) (a : A) : by_ c n s a ≤ hope c (n + 1) s := Finset.le_sup' (fun a => by_ c n s a) (Finset.mem_univ a)

lemma act_le (c : Claim f r H) (n : ℕ) (s : S) (a : A) : r s a + hope c n (f s a) ≤ hope c (n + 1) s :=
  (add_le_add (c.le s a) (Finset.le_sup' (hope c n) (c.mem s a))).trans (by_le c n s a)

lemma best_act (n : ℕ) (s : S) (a : A) : r s a + best f r n (f s a) ≤ best f r (n + 1) s := Finset.le_sup' (fun a => r s a + best f r n (f s a)) (Finset.mem_univ a)

lemma hope_le (c : Claim f r H) (h0 : 0 ≤ H) : ∀ (n : ℕ) (s : S), hope c n s ≤ n * H
  | 0, s => by simp [hope]
  | n + 1, s => Finset.sup'_le _ _ fun a _ => by
    have : (c.dest s a).sup' ⟨_, c.mem s a⟩ (hope c n) ≤ n * H := Finset.sup'_le _ _ fun y _ => hope_le c h0 n y
    push_cast; linarith [c.most s a]

lemma hope_mono (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a) : ∀ (n : ℕ) (s : S), hope c n s ≤ hope c (n + 1) s
  | 0, s => (add_nonneg (h s (Classical.arbitrary A)) le_rfl).trans (act_le c 0 s _)
  | n + 1, s => Finset.sup'_le _ _ fun a _ => (add_le_add_right (Finset.sup'_le _ _ fun y hy => (hope_mono c h n y).trans (Finset.le_sup' (hope c (n + 1)) hy)) _).trans (by_le c (n + 1) s a)

lemma hope_more (c : Claim f r H) (h0 : 0 ≤ H) : ∀ (n : ℕ) (s : S), hope c (n + 1) s ≤ hope c n s + H
  | 0, s => by have := hope_le c h0 1 s; simp [hope] at this ⊢; simpa [hope] using this
  | n + 1, s => Finset.sup'_le _ _ fun a _ => by
    have h1 : (c.dest s a).sup' ⟨_, c.mem s a⟩ (hope c (n + 1)) ≤ (c.dest s a).sup' ⟨_, c.mem s a⟩ (hope c n) + H :=
      Finset.sup'_le _ _ fun y hy => (hope_more c h0 n y).trans (add_le_add_left (Finset.le_sup' (hope c n) hy) _)
    have h2 := by_le c n s a
    rw [by_] at h2; linarith

/-- The truth as a claim. -/
def truth (h : ∀ s a, r s a ≤ H) : Claim f r H := ⟨r, fun s a => {f s a}, fun _ _ => Finset.mem_singleton_self _, fun _ _ => le_rfl, h⟩

lemma best_eq (h : ∀ s a, r s a ≤ H) : ∀ n, best f r n = hope (truth (f := f) h) n
  | 0 => rfl
  | n + 1 => by funext s; rw [best, hope, best_eq h n]; simp [truth]

/-- In at most `D` acts any state can be reached from any other. -/
def Back (f : S → A → S) (D : ℕ) : Prop := ∀ s s', ∃ l : List A, l.length ≤ D ∧ l.foldl f s = s'

lemma hope_monoN (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a) (s : S) : Monotone fun n => hope c n s := monotone_nat_of_le_succ fun n => hope_mono c h n s

lemma hope_moreN (c : Claim f r H) (h0 : 0 ≤ H) (n : ℕ) (s : S) : ∀ k : ℕ, hope c (n + k) s ≤ hope c n s + k * H
  | 0 => by simp
  | k + 1 => by have := hope_moreN c h0 n s k; have := hope_more c h0 (n + k) s; push_cast; rw [← add_assoc]; linarith

lemma route (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a) (n : ℕ) : ∀ (l : List A) (s : S), hope c n (l.foldl f s) ≤ hope c (n + l.length) s
  | [], s => le_rfl
  | a :: l, s => by
    have h1 := route c h n l (f s a)
    have h2 := act_le c (n + l.length) s a
    simp only [List.foldl_cons, List.length_cons, ← add_assoc]; linarith [h s a]

/-- In hope one can live by the best plan for a while, then go to any state, and hope from there. -/
lemma then_go (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a) {D : ℕ} (hD : Back f D) (n : ℕ) (s' : S) : ∀ (k : ℕ) (s : S), best f r k s + hope c n s' ≤ hope c (n + D + k) s
  | 0, s => by
    obtain ⟨l, h1, rfl⟩ := hD s s'
    rw [best, zero_add]
    exact (route c h n l s).trans (hope_monoN c h s (by omega))
  | k + 1, s => by
    obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) fun a => r s a + best f r k (f s a)
    have h1 := then_go c h hD n s' k (f s a)
    have h2 := act_le c (n + D + k) s a
    rw [best, ha]
    rw [← add_assoc]; linarith

lemma best_le_hope (c : Claim f r H) : ∀ (n : ℕ) (s : S), best f r n s ≤ hope c n s
  | 0, _ => le_rfl
  | n + 1, s => Finset.sup'_le _ _ fun a _ => (add_le_add_right (best_le_hope c n _) _).trans (act_le c n s a)

/-- **What one try can cost**, however long the plan it was part of. -/
lemma one_try (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℕ} (hD : Back f D) (T m : ℕ) (s s' s'' : S) :
    best f r (m + 1 + T) s - best f r m s'' ≤ hope c (m + 1 + T) s - hope c (m + 1) s' + (2 * D + 1) * H := by
  have h0 := fun s a => (h s a).1
  have hH : 0 ≤ H := (h0 s (Classical.arbitrary A)).trans (h s _).2
  set e := truth (f := f) fun s a => (h s a).2
  have e1 : ∀ n s, best f r n s = hope e n s := fun n s => by rw [best_eq fun s a => (h s a).2]
  have go : ∀ (c : Claim f r H) (n : ℕ) (x y : S), hope c n x ≤ hope c n y + D * H := fun c n x y => by
    obtain ⟨l, h1, rfl⟩ := hD y x
    have h2 := (route c h0 n l y).trans (hope_moreN c hH n y l.length)
    have h3 : (l.length : ℝ) * H ≤ D * H := by gcongr
    linarith
  have split : ∀ (k n : ℕ) (x : S), hope e (n + k) x ≤ hope e k x + hope e n s'' + D * H := fun k n => by
    induction k with
    | zero => intro x; simpa [hope] using go e n x s''
    | succ k ih =>
      intro x
      refine Finset.sup'_le _ _ fun a _ => ?_
      have h1 := ih (f x a)
      have h2 := act_le e k x a
      have h3 : (e.dest x a).sup' ⟨_, e.mem x a⟩ (hope e (n + k)) = hope e (n + k) (f x a) := by simp [e, truth]
      change r x a + _ ≤ _
      have h4 : r x a + hope e (n + k) (f x a) ≤ hope e (k + 1) x + hope e n s'' + D * H := by linarith
      rw [← h3] at h4; exact h4
  rcases le_total D T with hT | hT
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hT
    have h1 := then_go c h0 hD (m + 1) s' k s
    have h2 := split k (m + (D + 1)) s
    have h3 := hope_moreN e hH m s'' (D + 1)
    have h4 := split (k + (D + 1)) m s
    have h5 := hope_moreN e hH k s (D + 1)
    have e2 : m + 1 + (D + k) = m + (k + (D + 1)) := by omega
    have e3 : m + 1 + D + k = m + 1 + (D + k) := by omega
    rw [e3] at h1
    rw [e1, e1, e2]; rw [e1] at h1; rw [e2] at h1
    push_cast at *; linarith
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hT
    have h1 : hope c (m + 1) s' ≤ hope c (m + 1 + T) s + k * H := by
      rcases le_total (T + k) (m + 1 + T) with h' | h'
      · obtain ⟨j, hj⟩ := Nat.exists_eq_add_of_le h'
        have a1 := then_go c h0 hD j s' 0 s
        rw [best, zero_add] at a1
        have a2 := hope_moreN c hH j s' k
        rw [show m + 1 = j + k by omega, show j + k + T = j + (T + k) + 0 by omega]; linarith
      · have a1 := hope_le c hH (m + 1) s'
        have a2 : ((m + 1 : ℕ) : ℝ) * H ≤ k * H := by gcongr; omega
        have a3 : 0 ≤ hope c (m + 1 + T) s := hope_monoN c h0 s (Nat.zero_le _)
        linarith
    have h2 := split (T + 1) m s
    have h3 := hope_le e hH (T + 1) s
    rw [e1, e1, show m + 1 + T = m + (T + 1) by omega]
    rw [show m + 1 + T = m + (T + 1) by omega] at h1
    push_cast at *; nlinarith

variable [PseudoMetricSpace (S × A)]

/-- An act is known if one within `ε` of it is recorded. -/
def Known (ε : ℝ) (K : Finset (S × A)) (e : S × A) : Prop := ∃ j ∈ K, dist j e ≤ ε

open Classical in
/-- What is recorded after `e`: it is added if nothing near was there. -/
noncomputable def add (ε : ℝ) (K : Finset (S × A)) (e : S × A) : Finset (S × A) := if Known ε K e then K else insert e K

/-- What the learner earns that at every act does the best for all it holds possible, with the acts left. -/
noncomputable def got (f : S → A → S) (r : S → A → ℝ) (ε : ℝ) (pick : Finset (S × A) → ℕ → S → A) : ℕ → Finset (S × A) → S → ℝ
  | 0, _, _ => 0
  | n + 1, K, s => r s (pick K n s) + got f r ε pick n (add ε K (s, pick K n s)) (f s (pick K n s))

open Classical in
/-- What it does that was not known, with more than `m₀` acts to follow. -/
noncomputable def tried (f : S → A → S) (ε : ℝ) (pick : Finset (S × A) → ℕ → S → A) (m₀ : ℕ) : ℕ → Finset (S × A) → S → List (S × A)
  | 0, _, _ => []
  | n + 1, K, s => (if Known ε K (s, pick K n s) ∨ n < m₀ then [] else [(s, pick K n s)]) ++ tried f ε pick m₀ n (add ε K (s, pick K n s)) (f s (pick K n s))

/-- **Along known steps the hope is paid out**, up to the first act that isn't known. -/
lemma until_new {ε δ : ℝ} {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, Known ε K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ : ℕ) (K : Finset (S × A)) : ∀ (n : ℕ) (s : S),
    hope (c K) n s ≤ got f r ε pick n K s + n * δ ∨ ∃ (m T : ℕ) (s' : S), n = m + 1 + T ∧ ¬ Known ε K (s', pick K m s') ∧
      hope (c K) n s - hope (c K) (m + 1) s' + r s' (pick K m s') + got f r ε pick m (add ε K (s', pick K m s')) (f s' (pick K m s')) ≤ got f r ε pick n K s + T * δ ∧
      tried f ε pick m₀ n K s = (if m < m₀ then [] else [(s', pick K m s')]) ++ tried f ε pick m₀ m (add ε K (s', pick K m s')) (f s' (pick K m s'))
  | 0, s => Or.inl (by simp [hope, got])
  | n + 1, s => by
    by_cases hk : Known ε K (s, pick K n s)
    · have h1 := hc K n s _ hk
      rw [← hpick] at h1
      have h2 : add ε K (s, pick K n s) = K := ite_eq_left hk
      rw [got, tried, h2, ite_eq_left (Or.inl hk), List.nil_append]
      rcases until_new hpick hc hδ m₀ K n (f s (pick K n s)) with h | ⟨m, T, s', h3, h4, h5, h6⟩
      · left; push_cast; linarith
      · exact Or.inr ⟨m, T + 1, s', by omega, h4, by push_cast; linarith, h6⟩
    · refine Or.inr ⟨n, 0, s, rfl, hk, ?_, ?_⟩
      · rw [got]; push_cast; linarith
      · rw [tried]; simp [hk]

lemma got_nonneg {ε : ℝ} {pick : Finset (S × A) → ℕ → S → A} (h : ∀ s a, 0 ≤ r s a) : ∀ (n : ℕ) (K : Finset (S × A)) (s : S), 0 ≤ got f r ε pick n K s
  | 0, _, _ => le_rfl
  | n + 1, _, _ => add_nonneg (h _ _) (got_nonneg h n _ _)

/-- **Loss in one life, for each thing tried.** -/
theorem loss_tried {ε δ : ℝ} {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℕ} (hD : Back f D) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, Known ε K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ n : ℕ) : ∀ (K : Finset (S × A)) (s : S),
    best f r n s - got f r ε pick n K s ≤ (2 * D + 1) * H * ((tried f ε pick m₀ n K s).length + 1) + m₀ * H + n * δ := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro K s
    have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
    have hB : 0 ≤ (2 * D + 1) * H := by positivity
    have hm : 0 ≤ m₀ * H := by positivity
    rcases until_new hpick hc hδ m₀ K n s with h1 | ⟨m, T, s', rfl, -, h2, h3⟩
    · have h2 := best_le_hope (c K) n s
      have h3 : 0 ≤ (2 * D + 1) * H * (((tried f ε pick m₀ n K s).length : ℝ) + 1) := by positivity
      linarith
    · have h4 := one_try (c K) h hD T m s s' (f s' (pick K m s'))
      have h5 := (h s' (pick K m s')).1
      set K' := add ε K (s', pick K m s')
      set s'' := f s' (pick K m s')
      have h8 : 0 ≤ (((tried f ε pick m₀ m K' s'').length : ℕ) : ℝ) := Nat.cast_nonneg _
      have h9 : 0 ≤ ((m + 1 + T : ℕ) : ℝ) * δ := by positivity
      push_cast at *
      by_cases hm' : m < m₀
      · have a1 : best f r m s'' ≤ m * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH m s''
        have a2 : (m : ℝ) * H ≤ m₀ * H := by gcongr
        have a3 := got_nonneg (ε := ε) (pick := pick) (f := f) (fun s a => (h s a).1) m K' s''
        rw [ite_eq_left hm', List.nil_append] at h3
        rw [h3]
        have a4 : 0 ≤ ((m : ℝ) + 1) * δ := by positivity
        have a5 := mul_nonneg hB h8
        linarith
      · have a1 := ih m (by omega) K' s''
        rw [ite_eq_right hm'] at h3
        rw [h3, List.length_append, List.length_singleton]
        push_cast; linarith

omit [Fintype A] [Nonempty A] in
lemma add_ge {ε : ℝ} (K : Finset (S × A)) (e : S × A) : K ⊆ add ε K e := by
  classical
  rw [add]; split_ifs
  · exact fun _ h => h
  · exact Finset.subset_insert _ _

omit [Fintype A] [Nonempty A] in
lemma add_known {ε : ℝ} (hε : 0 ≤ ε) (K : Finset (S × A)) (e : S × A) : Known ε (add ε K e) e := by
  classical
  rw [add]; split_ifs with h
  · exact h
  · exact ⟨e, Finset.mem_insert_self _ _, by simpa using hε⟩

/-- What is tried is new each time, and was in hope as good as the best there is. -/
lemma tried_apart {ε : ℝ} (hε : 0 ≤ ε) {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s)) (m₀ : ℕ) : ∀ (n : ℕ) (K : Finset (S × A)) (s : S),
    (tried f ε pick m₀ n K s).Pairwise (fun e e' => ε < dist e e') ∧ ∀ e ∈ tried f ε pick m₀ n K s, (∀ j ∈ K, ε < dist j e) ∧ ∃ K' ⊇ K, ∃ m, m₀ ≤ m ∧ m < n ∧ best f r (m + 1) e.1 ≤ by_ (c K') m e.1 e.2
  | 0, _, _ => ⟨List.Pairwise.nil, fun _ h => (List.not_mem_nil h).elim⟩
  | n + 1, K, s => by
    obtain ⟨h1, h2⟩ := tried_apart hε hpick m₀ n (add ε K (s, pick K n s)) (f s (pick K n s))
    have h3 : ∀ e ∈ tried f ε pick m₀ n (add ε K (s, pick K n s)) (f s (pick K n s)), (∀ j ∈ K, ε < dist j e) ∧ ∃ K' ⊇ K, ∃ m, m₀ ≤ m ∧ m < n + 1 ∧ best f r (m + 1) e.1 ≤ by_ (c K') m e.1 e.2 := fun e he => by
      obtain ⟨a1, K', a2, m, a3, a4, a5⟩ := h2 e he
      exact ⟨fun j hj => a1 j (add_ge _ _ hj), K', (add_ge _ _).trans a2, m, a3, a4.trans (Nat.lt_succ_self n), a5⟩
    rw [tried]
    split_ifs with hk
    · exact ⟨h1, h3⟩
    · rw [not_or] at hk
      refine ⟨List.pairwise_cons.2 ⟨fun e he => (h2 e he).1 _ ?_, h1⟩, fun e he => ?_⟩
      · classical
        rw [add, ite_eq_right hk.1]; exact Finset.mem_insert_self _ _
      · rcases List.mem_cons.1 he with rfl | he
        · exact ⟨fun j hj => not_le.1 fun h => hk.1 ⟨j, hj, h⟩, K, Finset.Subset.refl _, n, not_lt.1 hk.2, Nat.lt_succ_self n, by rw [← hpick]; exact best_le_hope _ _ _⟩
        · exact h3 e he

/-- An act that is promising to one who holds `c` possible: with some number `m ≥ m₀` of acts to follow it may, for all one knows, do as well as the best there really is. -/
def Promising (c : Claim f r H) (m₀ N : ℕ) : Set (S × A) := {e | ∃ m, m₀ ≤ m ∧ m < N ∧ best f r (m + 1) e.1 ≤ by_ c m e.1 e.2}

/-- **One life, and what isn't promising costs nothing.** Pay is in `[0, H]`, and any state can be reached from any other in `D` acts (so there are finitely many; `review/loops` has a version without that, `one_life_even`). The learner holds possible what `c K` says, given its record `K`; a longer record leaves less possible; and at a known act, one within `ε` of the record, its hope is right up to `δ`. At every act it does what may be best for the acts left. If no more than `M` acts, `ε` apart from one another, are promising to one with the first record, then over `N` acts it earns what the best earns that knows the world, up to `(2 D + 1) H (M + 1) + m₀ H + N δ`. States and acts that aren't promising don't come in, however many there are. -/
theorem one_life {ε δ : ℝ} (hε : 0 ≤ ε) {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℕ} (hD : Back f D) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ K K' : Finset (S × A), K ⊆ K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, Known ε K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ N M : ℕ) (K : Finset (S × A)) (s : S)
    (hM : ∀ F : Finset (S × A), ↑F ⊆ Promising (c K) m₀ N → (∀ e ∈ F, ∀ e' ∈ F, e ≠ e' → ε < dist e e') → F.card ≤ M) :
    best f r N s - got f r ε pick N K s ≤ (2 * D + 1) * H * (M + 1) + m₀ * H + N * δ := by
  classical
  have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
  have h1 := loss_tried h hD hpick hc hδ m₀ N K s
  obtain ⟨h2, h3⟩ := tried_apart hε hpick m₀ N K s
  have hope_less : ∀ {K K' : Finset (S × A)}, K ⊆ K' → ∀ n s, hope (c K') n s ≤ hope (c K) n s := fun {K K'} hK n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun s => Finset.sup'_le _ _ fun a _ => (add_le_add (less K K' hK s a).1 (Finset.sup'_le _ _ fun y hy => (ih y).trans (Finset.le_sup' (hope (c K) n) ((less K K' hK s a).2 hy)))).trans (by_le (c K) n s a)
  have h4 : (tried f ε pick m₀ N K s).Nodup := h2.imp fun {e e'} h h' => by subst h'; rw [dist_self] at h; exact absurd hε (not_le.2 h)
  have h5 : (tried f ε pick m₀ N K s).length ≤ M := by
    rw [← List.toFinset_card_of_nodup h4]
    refine hM _ (fun e he => ?_) fun e he e' he' hne => ?_
    · obtain ⟨-, K', hK, m, a1, a2, a3⟩ := h3 e (List.mem_toFinset.1 he)
      exact ⟨m, a1, a2, a3.trans (add_le_add (less K K' hK _ _).1 (Finset.sup'_le _ _ fun y hy => (hope_less hK m y).trans (Finset.le_sup' (hope (c K) m) ((less K K' hK _ _).2 hy))))⟩
    · have : Std.Symm fun e e' : S × A => ε < dist e e' := ⟨fun _ _ h => by rwa [dist_comm]⟩
      exact h2.forall (List.mem_toFinset.1 he) (List.mem_toFinset.1 he') hne
  have h6 : (2 * D + 1) * H * (((tried f ε pick m₀ N K s).length : ℝ) + 1) ≤ (2 * D + 1) * H * (M + 1) := by gcongr
  linarith

open Classical in
/-- The plainest claims: a recorded act does what it did; any other may pay `H` and lead to any state of `reach`. -/
noncomputable def plain (hr : ∀ s a, r s a ≤ H) (reach : S → A → Finset S) (hf : ∀ s a, f s a ∈ reach s a) (K : Finset (S × A)) : Claim f r H where
  p s a := if (s, a) ∈ K then r s a else H
  dest s a := if (s, a) ∈ K then {f s a} else reach s a
  mem s a := by split_ifs; exacts [Finset.mem_singleton_self _, hf s a]
  le s a := by split_ifs; exacts [le_rfl, hr s a]
  most s a := by split_ifs; exacts [hr s a, le_rfl]

/-- **The same with nothing assumed of the learner's hope.** Records are exact, `ε = δ = 0`, the claims are the plain ones. There is such a learner, and it loses no more than `(2 D + 1) H (M + 1) + m₀ H`, with `M` the number of acts promising at the start. -/
theorem one_life_plain (apart : ∀ e e' : S × A, dist e e' ≤ 0 → e = e') (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℕ} (hD : Back f D) (reach : S → A → Finset S) (hf : ∀ s a, f s a ∈ reach s a) :
    ∃ pick : Finset (S × A) → ℕ → S → A, (∀ K n s, hope (plain (fun s a => (h s a).2) reach hf K) (n + 1) s = by_ (plain (fun s a => (h s a).2) reach hf K) n s (pick K n s)) ∧
      ∀ (m₀ N : ℕ) (K : Finset (S × A)) (s : S) (P : Finset (S × A)), Promising (plain (fun s a => (h s a).2) reach hf K) m₀ N ⊆ ↑P →
        best f r N s - got f r 0 pick N K s ≤ (2 * D + 1) * H * (P.card + 1) + m₀ * H := by
  classical
  set c := plain (fun s a => (h s a).2) reach hf
  have h1 : ∀ K n s, ∃ a, hope (c K) (n + 1) s = by_ (c K) n s a := fun K n s => by
    obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) fun a => by_ (c K) n s a
    exact ⟨a, ha⟩
  choose pick hpick using h1
  refine ⟨pick, hpick, fun m₀ N K s P hP => ?_⟩
  have := one_life le_rfl h hD hpick (fun K K' hK s a => ?_) (fun K n s a hk => ?_) le_rfl m₀ N P.card K s fun F hF _ => Finset.card_le_card fun e he => by exact_mod_cast hP (hF he)
  · simpa using this
  · by_cases h2 : (s, a) ∈ K
    · simp [c, plain, h2, hK h2]
    · by_cases h3 : (s, a) ∈ K'
      · simp [c, plain, h2, h3, (h s a).2, hf s a]
      · simp [c, plain, h2, h3]
  · obtain ⟨j, hj, hd⟩ := hk
    have h2 : (s, a) ∈ K := by rwa [← apart _ _ hd]
    simp [by_, c, plain, h2]

/-- **What is on no good loop, in hope, isn't promising** once enough acts are left: if with `a` first one can in hope earn no more than `γ` an act and `b` once, and the best earns `G` an act less `b'`. -/
theorem not_promising {c : Claim f r H} {m₀ N : ℕ} {G γ b b' : ℝ} {e : S × A} (h1 : ∀ m, by_ c m e.1 e.2 ≤ (m + 1) * γ + b) (h2 : ∀ m : ℕ, (m + 1) * G - b' ≤ best f r (m + 1) e.1) (hG : γ < G) (hm : b + b' < (m₀ + 1) * (G - γ)) : e ∉ Promising c m₀ N := by
  rintro ⟨m, a1, -, a3⟩
  have a4 : ((m₀ : ℝ) + 1) * (G - γ) ≤ (m + 1) * (G - γ) := by
    have : (m₀ : ℝ) ≤ m := by exact_mod_cast a1
    exact mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  linarith [h1 m, h2 m]

end Life
end Loops
end Bamdp

#print axioms Bamdp.Loops.worth_eq
#print axioms Bamdp.Loops.not_alone
#print axioms Bamdp.Loops.which_first
#print axioms Bamdp.Loops.each_round
#print axioms Bamdp.Loops.no_promise
#print axioms Bamdp.Loops.near_best
#print axioms Bamdp.Loops.best_loop
#print axioms Bamdp.Loops.one_act
#print axioms Bamdp.Loops.round
#print axioms Bamdp.Loops.one_time_round
#print axioms Bamdp.Loops.loss_tried
#print axioms Bamdp.Loops.one_life
#print axioms Bamdp.Loops.one_life_plain
#print axioms Bamdp.Loops.not_promising
