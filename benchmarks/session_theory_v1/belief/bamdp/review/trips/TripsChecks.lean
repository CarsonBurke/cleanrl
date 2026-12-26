import BamdpTrips

/-!
# Checks of `BamdpTrips`

* `says_nothing`: `linear_life` chooses its learner after the world. With the one feature 0 it says that in every world some learner loses nothing, and that is all it says.
* `linear_life_fair`: what was meant. One learner for all worlds that are linear in `φ`; in two worlds whose recorded acts did the same it does the same. The bound holds, with a smaller count: only acts that a trip from a start can get to while its pay so far and the hope beyond still reach the best from that start (`Worth`), and a most that is known beforehand for the pay of each act (`cap`).
* `all_new`: if an act that is unknown may lead wherever another act leads from there, and may pay the most, then every new act is `Promising`, with any record. Then `linear_life` counts all dimensions (`all_dims`).
* `worth_sub`: `Worth` never counts more than `Promising`.
* `class_floor`, `class_worst`: `must_pay` in the class of `linear_life_fair`: `d` features, the same `H`, `T`, start and `to_`, `f` known. Any fair rule, whatever it writes, loses `T H d (d - 1) / 2` over the `d` worlds together and `T H (d - 1)` in one of them.
* `class_count`: the count there is all `d`.
* `drawn`: a rule that draws loses as much over the worlds together.
* `no_dims`: one threshold at an unknown place is linear in no finite number of features.
-/

open Matrix
namespace Bamdp
namespace TripsChecks
open Loops Trips

section Nothing
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

theorem says_nothing (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) : ∃ (W : News (S × A)) (pick : List (S × A) → ℕ → S → A), ∀ (T : ℕ) (K : List (S × A)) (s₀ : ℕ → S) (E : ℕ),
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ 0 := by
  obtain ⟨pick, hp⟩ := linear_life (f := f) (V := ℝ) (fun _ => 0) h (fun s a => {f s a}) fun s a => Finset.mem_singleton_self _
  refine ⟨_, pick, fun T K s₀ E => (hp 0 T K s₀ E).trans ?_⟩
  have h1 : ∀ X : Set (S × A), Submodule.span ℝ ((fun _ : S × A => (0:ℝ)) '' X) = ⊥ := fun X => Submodule.span_eq_bot.2 fun x hx => by obtain ⟨_, _, rfl⟩ := hx; rfl
  have h2 : ∀ X : Set (S × A), Module.finrank ℝ (Submodule.span ℝ ((fun _ : S × A => (0:ℝ)) '' X)) = 0 := fun X => by rw [h1]; exact finrank_bot ℝ ℝ
  rw [reach, h2, h2]; simp
end Nothing

section Fair
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- What the acts `l` pay from `s`. -/
def along (f : S → A → S) (r : S → A → ℝ) : List A → S → ℝ
  | [], _ => 0
  | a :: l, s => r s a + along f r l (f s a)

/-- An act that a trip of `T` acts from `s₀` can truly come to, with `m ≥ m₀` acts to follow, where what was paid on the way and what is hoped from there on reach the best from `s₀`. -/
def Worth (c : Claim f r H) (m₀ T : ℕ) (δ : ℝ) (s₀ : S) : Set (S × A) := {e | ∃ (l : List A) (m : ℕ), l.length + m + 1 = T ∧ m₀ ≤ m ∧ l.foldl f s₀ = e.1 ∧ best f r T s₀ ≤ along f r l s₀ + l.length * δ + by_ c m e.1 e.2}

lemma best_along : ∀ (l : List A) (m : ℕ) (s : S), along f r l s + best f r m (l.foldl f s) ≤ best f r (l.length + m) s
  | [], m, s => by simp [along]
  | a :: l, m, s => by
    have h1 := best_along l m (f s a)
    have h2 := best_act (f := f) (r := r) (l.length + m) s a
    rw [along, List.foldl_cons, List.length_cons, show l.length + 1 + m = l.length + m + 1 by omega]; linarith

theorem worth_sub (c : Claim f r H) (m₀ T : ℕ) (s₀ : S) : Worth c m₀ T 0 s₀ ⊆ Promising c m₀ T := by
  rintro e ⟨l, m, h1, h2, h3, h4⟩
  refine ⟨m, h2, by omega, ?_⟩
  have h5 := best_along (f := f) (r := r) l (m + 1) s₀
  rw [h3, show l.length + (m + 1) = T by omega] at h5
  linarith

variable {W : News (S × A)} {pick : List (S × A) → ℕ → S → A} {c : List (S × A) → Claim f r H} {δ : ℝ}

lemma found_from (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (m₀ : ℕ) (K : List (S × A)) {e : S × A} : ∀ (n : ℕ) (s : S), first W pick f m₀ n K s = some e →
    ∃ (l : List A) (m : ℕ), l.length + m + 1 = n ∧ m₀ ≤ m ∧ l.foldl f s = e.1 ∧ hope (c K) n s ≤ along f r l s + l.length * δ + by_ (c K) m e.1 e.2
  | 0, s, h => by simp [first] at h
  | n + 1, s, h => by
    rw [first] at h
    by_cases hk : W.new K (s, pick K n s)
    · rw [ite_eq_left hk] at h
      split_ifs at h with h1
      obtain rfl := Option.some.inj h
      exact ⟨[], n, by simp, h1, rfl, by simp [along, hpick]⟩
    · rw [ite_eq_right hk] at h
      obtain ⟨l, m, a1, a2, a3, a4⟩ := found_from hpick hc m₀ K n _ h
      have h2 := hc K n s _ hk
      rw [← hpick] at h2
      refine ⟨pick K n s :: l, m, by rw [List.length_cons]; omega, a2, a3, ?_⟩
      rw [along, List.length_cons]; push_cast; linarith

/-- `trips`, where only acts `Worth` it from the starts count. -/
theorem trips_from (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ T M : ℕ) (K : List (S × A)) (s₀ : ℕ → S)
    (hM : ∀ l : List (S × A), (∀ e ∈ l, ∃ j, e ∈ Worth (c K) m₀ T δ (s₀ j)) → Fresh W K l → l.length ≤ M) (E : ℕ) :
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ T * H * M + E * (m₀ * H + T * δ) := by
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  have main : ∃ l : List (S × A), (∀ e ∈ l, ∃ j, e ∈ Worth (c K) m₀ T δ (s₀ j)) ∧ Fresh W K l ∧ (l ++ K).Sublist (rec_ W pick f T s₀ K E) ∧
      ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ T * H * l.length + E * (m₀ * H + T * δ) := by
    induction E with
    | zero => exact ⟨[], by simp, trivial, List.Sublist.refl _, by simp⟩
    | succ E ih =>
      obtain ⟨l, h1, h2, h3, h4⟩ := ih
      set R := rec_ W pick f T s₀ K E with hR
      have hb := best_le_hope (c R) T (s₀ E)
      rw [Finset.sum_range_succ]
      rcases hf : first W pick f m₀ T R (s₀ E) with _ | e
      · refine ⟨l, h1, h2, h3.trans (after_ge W pick T _ _), ?_⟩
        have := quiet h hpick hc hδ m₀ R T (s₀ E) hf
        push_cast; linarith
      · obtain ⟨a1, -, a3⟩ := found hpick m₀ R T (s₀ E) hf
        obtain ⟨k, m, b1, b2, b3, b4⟩ := found_from hpick hc m₀ R T (s₀ E) hf
        refine ⟨e :: l, fun x hx => ?_, ⟨W.less h3 a1, h2⟩, (h3.cons_cons e).trans a3, ?_⟩
        · rcases List.mem_cons.1 hx with rfl | hx
          · have hs := (List.sublist_append_right l K).trans h3
            have h5 : by_ (c R) m x.1 x.2 ≤ by_ (c K) m x.1 x.2 := add_le_add (less hs _ _).1 (Finset.sup'_le _ _ fun y hy => (hope_less less hs m y).trans (Finset.le_sup' (hope (c K) m) ((less hs _ _).2 hy)))
            exact ⟨E, k, m, b1, b2, b3, by linarith⟩
          · exact h1 x hx
        · have g1 : best f r T (s₀ E) ≤ T * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH T _
          have g2 := pay_nonneg W pick (f := f) (fun s a => (h s a).1) T R (s₀ E)
          have g3 : 0 ≤ m₀ * H + T * δ := by positivity
          rw [List.length_cons]; push_cast; linarith
  obtain ⟨l, h1, h2, -, h4⟩ := main
  have h5 : (l.length : ℝ) ≤ M := by exact_mod_cast hM l h1 h2
  have h6 : T * H * l.length ≤ T * H * M := by gcongr
  linarith

/-! ### One learner for a class of worlds -/

variable {V Y : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup Y] [Module ℝ Y]

/-- The worlds that are linear in `φ`: pay between 0 and what is known beforehand, next state among those known beforehand, and both, the state read through `g`, linear in `φ`. -/
structure In (φ : S × A → V) (g : S → Y) (cap : S → A → ℝ) (to_ : S → A → Finset S) (f : S → A → S) (r : S → A → ℝ) : Prop where
  pos : ∀ s a, 0 ≤ r s a
  le : ∀ s a, r s a ≤ cap s a
  mem : ∀ s a, f s a ∈ to_ s a
  lin : ∃ w : V →ₗ[ℝ] Y × ℝ, ∀ s a, w (φ (s, a)) = (g (f s a), r s a)

/-- What two worlds have in common if the acts of `K` did the same in both. -/
def Alike (K : List (S × A)) (f f' : S → A → S) (r r' : S → A → ℝ) : Prop := ∀ e ∈ K, f e.1 e.2 = f' e.1 e.2 ∧ r e.1 e.2 = r' e.1 e.2

/-- A learner of the class sees of the world what its record holds, no more. -/
def Fair (φ : S × A → V) (g : S → Y) (cap : S → A → ℝ) (to_ : S → A → Finset S) (pick : (S → A → S) → (S → A → ℝ) → List (S × A) → ℕ → S → A) : Prop :=
  ∀ f f' r r' K, In φ g cap to_ f r → In φ g cap to_ f' r' → Alike K f f' r r' → pick f r K = pick f' r' K

open Classical in
/-- `left`, with `cap` for the pay of a new act. -/
noncomputable def left_ (φ : S × A → V) (cap : S → A → ℝ) (to_ : S → A → Finset S) (f : S → A → S) (r : S → A → ℝ) (hr : ∀ s a, r s a ≤ cap s a) (hH : ∀ s a, cap s a ≤ H) (hf : ∀ s a, f s a ∈ to_ s a) (K : List (S × A)) : Claim f r H where
  p s a := if (outside φ).new K (s, a) then cap s a else r s a
  dest s a := if (outside φ).new K (s, a) then to_ s a else {f s a}
  mem s a := by split_ifs; exacts [hf s a, Finset.mem_singleton_self _]
  le s a := by split_ifs; exacts [hr s a, le_rfl]
  most s a := by split_ifs; exacts [hH s a, (hr s a).trans (hH s a)]

lemma hope_congr {f f' : S → A → S} {r r' : S → A → ℝ} (c : Claim f r H) (c' : Claim f' r' H) (hp : c.p = c'.p) (hd : c.dest = c'.dest) : ∀ n, hope c n = hope c' n
  | 0 => rfl
  | n + 1 => by
    funext s
    rw [hope, hope]
    refine Finset.sup'_congr _ rfl fun a _ => ?_
    rw [hp, hope_congr c c' hp hd n]
    congr 1
    exact Finset.sup'_congr _ (by rw [hd]) fun _ _ => rfl

lemma by_congr {f f' : S → A → S} {r r' : S → A → ℝ} (c : Claim f r H) (c' : Claim f' r' H) (hp : c.p = c'.p) (hd : c.dest = c'.dest) (n : ℕ) (s : S) (a : A) : by_ c n s a = by_ c' n s a := by
  rw [by_, by_, hp, hope_congr c c' hp hd n]
  congr 1
  exact Finset.sup'_congr _ (by rw [hd]) fun _ _ => rfl

/-- An act of the largest value. -/
lemma largest (v : A → ℝ) : ∃ a, Finset.univ.sup' Finset.univ_nonempty v = v a := by
  obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) v
  exact ⟨a, ha⟩

open Classical in
/-- **`linear_life` for one learner that doesn't know the world.** `φ`, `g`, `cap`, `to_` and `H` are given; the learner is one rule for all worlds linear in `φ`, and what it does depends on the world only through what the recorded acts did. In each such world it loses at most `T H` for each dimension that the acts `Worth` it add to the record, and `m₀ H` a trip. -/
theorem linear_life_fair [FiniteDimensional ℝ V] (φ : S × A → V) (g : S → Y) (hg : Function.Injective g) (cap : S → A → ℝ) (hH : ∀ s a, cap s a ≤ H) (to_ : S → A → Finset S) :
    ∃ pick : (S → A → S) → (S → A → ℝ) → List (S × A) → ℕ → S → A, Fair φ g cap to_ pick ∧
      ∀ f r (w : In φ g cap to_ f r) (m₀ T : ℕ) (K : List (S × A)) (s₀ : ℕ → S) (E : ℕ),
        ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay (outside φ) (pick f r) f r T (rec_ (outside φ) (pick f r) f T s₀ K j) (s₀ j)) ≤
          T * H * ((Module.finrank ℝ (Submodule.span ℝ (φ '' ({e | e ∈ K} ∪ {e | ∃ j, e ∈ Worth (left_ φ cap to_ f r w.le hH w.mem K) m₀ T 0 (s₀ j)}))) - Module.finrank ℝ (reach φ K) : ℕ) : ℝ) + E * (m₀ * H) := by
  choose sel hsel using largest (A := A)
  refine ⟨fun f r K n s => if w : In φ g cap to_ f r then sel fun a => by_ (left_ φ cap to_ f r w.le hH w.mem K) n s a else Classical.arbitrary A, fun f f' r r' K w w' hK => ?_, fun f r w m₀ T K s₀ E => ?_⟩
  · funext n s
    obtain ⟨v, hv⟩ := w.lin
    obtain ⟨v', hv'⟩ := w'.lin
    have h1 : ∀ s a, ¬ (outside φ).new K (s, a) → f s a = f' s a ∧ r s a = r' s a := fun s a hn => by
      have := settled φ (w := v) (w' := v') (K := K) (fun e he => by rw [hv e.1 e.2, hv' e.1 e.2, (hK e he).1, (hK e he).2]) hn
      rw [hv, hv', Prod.mk.injEq] at this
      exact ⟨hg this.1, this.2⟩
    beta_reduce
    rw [dite_eq_left w, dite_eq_left w']
    congr 1; funext a
    refine by_congr _ _ ?_ ?_ n s a
    · funext s a; by_cases hn : (outside φ).new K (s, a)
      · simp [left_, hn]
      · simp [left_, hn, (h1 s a hn).2]
    · funext s a; by_cases hn : (outside φ).new K (s, a)
      · simp [left_, hn]
      · simp [left_, hn, (h1 s a hn).1]
  · set c := left_ φ cap to_ f r w.le hH w.mem
    set pick : List (S × A) → ℕ → S → A := fun K n s => sel fun a => by_ (c K) n s a with hp
    have e1 : (fun K n s => if w : In φ g cap to_ f r then sel fun a => by_ (left_ φ cap to_ f r w.le hH w.mem K) n s a else Classical.arbitrary A) = pick := by
      funext K n s; rw [dite_eq_left w]
    change ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay (outside φ) (fun K n s => if w : In φ g cap to_ f r then sel fun a => by_ (left_ φ cap to_ f r w.le hH w.mem K) n s a else Classical.arbitrary A) f r T (rec_ (outside φ) (fun K n s => if w : In φ g cap to_ f r then sel fun a => by_ (left_ φ cap to_ f r w.le hH w.mem K) n s a else Classical.arbitrary A) f T s₀ K j) (s₀ j)) ≤ _
    rw [e1]
    have := trips_from (W := outside φ) (c := c) (δ := 0) (pick := pick) (fun s a => ⟨w.pos s a, (w.le s a).trans (hH s a)⟩) (fun K n s => hsel fun a => by_ (c K) n s a) (fun {K K'} hK s a => ?_) (fun K n s a hk => ?_) le_rfl m₀ T _ K s₀ (fun l hl hf => Nat.le_sub_of_add_le (dims φ K {e | ∃ j, e ∈ Worth (c K) m₀ T 0 (s₀ j)} l hl hf)) E
    · simpa using this
    · by_cases h2 : (outside φ).new K' (s, a)
      · simp [c, left_, h2, (outside φ).less hK h2]
      · by_cases h3 : (outside φ).new K (s, a)
        · simp [c, left_, h2, h3, w.le s a, w.mem s a]
        · simp [c, left_, h2, h3]
    · simp [by_, c, left_, hk]

/-! ### What `Promising` leaves out -/

/-- **Nothing new is left out.** If an unknown act may lead wherever another act leads from the same state, every new act is promising, whatever the record. -/
theorem all_new (φ : S × A → V) (hr : ∀ s a, r s a ≤ H) (to_ : S → A → Finset S) (hf : ∀ s a b, f s b ∈ to_ s a) (K : List (S × A)) {m₀ T : ℕ} (hT : m₀ < T) {e : S × A} (he : (outside φ).new K e) :
    e ∈ Promising (left φ hr to_ (fun s a => hf s a a) K) m₀ T := by
  refine ⟨m₀, le_rfl, hT, Finset.sup'_le _ _ fun b _ => ?_⟩
  have he' : (outside φ).new K (e.1, e.2) := he
  have h1 : f e.1 b ∈ (left φ hr to_ (fun s a => hf s a a) K).dest e.1 e.2 := by simp only [left, ite_eq_left he']; exact hf _ _ _
  have h2 : (left φ hr to_ (fun s a => hf s a a) K).p e.1 e.2 = H := by simp only [left, ite_eq_left he']
  rw [by_, h2]
  exact add_le_add (hr _ _) ((best_le_hope _ _ _).trans (Finset.le_sup' (hope (left φ hr to_ (fun s a => hf s a a) K) m₀) h1))

/-- So `linear_life` counts every dimension there is that the record lacks. -/
theorem all_dims (φ : S × A → V) (hr : ∀ s a, r s a ≤ H) (to_ : S → A → Finset S) (hf : ∀ s a b, f s b ∈ to_ s a) (K : List (S × A)) {m₀ T : ℕ} (hT : m₀ < T) :
    Submodule.span ℝ (φ '' ({e | e ∈ K} ∪ Promising (left φ hr to_ (fun s a => hf s a a) K) m₀ T)) = Submodule.span ℝ (Set.range φ) := by
  refine le_antisymm (Submodule.span_mono (Set.image_subset_range _ _)) (Submodule.span_le.2 ?_)
  rintro _ ⟨e, rfl⟩
  by_cases he : (outside φ).new K e
  · exact Submodule.subset_span ⟨e, Or.inr (all_new φ hr to_ hf K hT he), rfl⟩
  · exact Submodule.span_mono (Set.image_mono Set.subset_union_left) (not_not.1 he)
end Fair

/-! ### The same class, from below -/

section Floor
variable {k : ℕ} {H : ℝ}

/-- From the start `none` an act chooses a way, and the trip stays on it. -/
def go : Option (Fin (k + 1)) → Fin (k + 1) → Option (Fin (k + 1))
  | none, a => some a
  | some b, _ => some b

/-- The way an act is on. -/
def way : Option (Fin (k + 1)) × Fin (k + 1) → Fin (k + 1)
  | (none, a) => a
  | (some b, _) => b

/-- In world `i` the way `i` pays `H` an act; in the world `none` nothing pays. -/
def pays (H : ℝ) (i : Option (Fin (k + 1))) (s : Option (Fin (k + 1))) (a : Fin (k + 1)) : ℝ := if some (way (s, a)) = i then H else 0

/-- One feature for each way. -/
def ways (e : Option (Fin (k + 1)) × Fin (k + 1)) : Fin (k + 1) → ℝ := Pi.single (way e) 1

/-- A state as a point. -/
def spot (s : Option (Fin (k + 1))) : Option (Fin (k + 1)) → ℝ := Pi.single s 1

lemma go_way (s : Option (Fin (k + 1))) (a : Fin (k + 1)) : go s a = some (way (s, a)) := by cases s <;> rfl

lemma spot_inj : Function.Injective (spot (k := k)) := fun s s' h => by
  by_contra hn
  have := congrFun h s
  simp [spot, hn] at this

/-- All these worlds are linear in the `k + 1` features, with the same `H`, the same start and the same known next states. -/
theorem in_class (hH : 0 ≤ H) (i : Option (Fin (k + 1))) : In ways spot (fun _ _ => H) (fun s a => {go s a}) go (pays H i) where
  pos s a := by unfold pays; split_ifs <;> simp [hH]
  le s a := by unfold pays; split_ifs <;> simp [hH]
  mem s a := Finset.mem_singleton_self _
  lin := ⟨∑ b, (LinearMap.proj b : (Fin (k + 1) → ℝ) →ₗ[ℝ] ℝ).smulRight (spot (some b), if some b = i then H else 0), fun s a => by
    rw [LinearMap.sum_apply, Finset.sum_eq_single (way (s, a))]
    · simp [ways, go_way, pays]
    · intro b _ hb; simp [ways, hb]
    · simp⟩

variable {W : News (Option (Fin (k + 1)) × Fin (k + 1))} {pick : (Option (Fin (k + 1)) → Fin (k + 1) → Option (Fin (k + 1))) → (Option (Fin (k + 1)) → Fin (k + 1) → ℝ) → List (Option (Fin (k + 1)) × Fin (k + 1)) → ℕ → Option (Fin (k + 1)) → Fin (k + 1)}

/-- Nothing in `K` is on way `i`. -/
def Clean (i : Fin (k + 1)) (K : List (Option (Fin (k + 1)) × Fin (k + 1))) : Prop := ∀ e ∈ K, way e ≠ i

lemma same (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) {i : Fin (k + 1)} {K : List (Option (Fin (k + 1)) × Fin (k + 1))} (hK : Clean i K) : pick go (pays H (some i)) K = pick go (pays H none) K :=
  hp _ _ _ _ K (in_class hH _) (in_class hH _) fun e he => ⟨rfl, by simp [pays, hK e he]⟩

lemma clean_add {i : Fin (k + 1)} {K : List (Option (Fin (k + 1)) × Fin (k + 1))} (hK : Clean i K) {e : Option (Fin (k + 1)) × Fin (k + 1)} (he : way e ≠ i) : Clean i (Trips.add W K e) := by
  rw [Trips.add]; split_ifs
  · intro x hx; rcases List.mem_cons.1 hx with rfl | hx; exacts [he, hK x hx]
  · exact hK

/-- On another way than `i` the world `i` is the world where nothing pays. -/
lemma dull (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) {i b : Fin (k + 1)} (hb : b ≠ i) : ∀ (n : ℕ) (K : List (Option (Fin (k + 1)) × Fin (k + 1))), Clean i K →
    pay W (pick go (pays H (some i))) go (pays H (some i)) n K (some b) = 0 ∧ after W (pick go (pays H (some i))) go n K (some b) = after W (pick go (pays H none)) go n K (some b) ∧ Clean i (after W (pick go (pays H (some i))) go n K (some b))
  | 0, K, hK => ⟨rfl, rfl, hK⟩
  | n + 1, K, hK => by
    have h0 := same hH hp hK
    obtain ⟨h1, h2, h3⟩ := dull hH hp hb n (add W K (some b, pick go (pays H (some i)) K n (some b))) (clean_add hK (by simpa [way] using hb))
    refine ⟨?_, ?_, ?_⟩
    · rw [pay]; simp only [go]; rw [h1]; simp [pays, way, hb]
    · rw [after, after]; simp only [go]; rw [h2, h0]
    · rw [after]; simpa only [go] using h3

/-- The way that is chosen in trip `j` where nothing pays. -/
noncomputable def chosen (W : News (Option (Fin (k + 1)) × Fin (k + 1))) (P : List (Option (Fin (k + 1)) × Fin (k + 1)) → ℕ → Option (Fin (k + 1)) → Fin (k + 1)) (n j : ℕ) : Fin (k + 1) := P (rec_ W P go (n + 1) (fun _ => none) [] j) n none

/-- Till way `i` is chosen nothing is paid in world `i`. -/
lemma unpaid (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) {i : Fin (k + 1)} (n : ℕ) : ∀ j : ℕ, (∀ t ≤ j, chosen W (pick go (pays H none)) n t ≠ i) →
    pay W (pick go (pays H (some i))) go (pays H (some i)) (n + 1) (rec_ W (pick go (pays H (some i))) go (n + 1) (fun _ => none) [] j) none = 0 := by
  have trip : ∀ K, Clean i K → pick go (pays H none) K n none ≠ i → pay W (pick go (pays H (some i))) go (pays H (some i)) (n + 1) K none = 0 ∧ after W (pick go (pays H (some i))) go (n + 1) K none = after W (pick go (pays H none)) go (n + 1) K none ∧ Clean i (after W (pick go (pays H (some i))) go (n + 1) K none) := fun K hK ha => by
    have h0 := same hH hp hK
    have ha' : pick go (pays H (some i)) K n none ≠ i := by rwa [h0]
    obtain ⟨h1, h2, h3⟩ := dull (W := W) hH hp ha' n (add W K (none, pick go (pays H (some i)) K n none)) (clean_add hK ha')
    refine ⟨?_, ?_, ?_⟩
    · rw [pay]; simp only [go]; rw [h1]; simp [pays, way, ha']
    · rw [after, after]; simp only [go]; rw [h2, h0]
    · rw [after]; simpa only [go] using h3
  have recs : ∀ j : ℕ, (∀ t < j, chosen W (pick go (pays H none)) n t ≠ i) → rec_ W (pick go (pays H (some i))) go (n + 1) (fun _ => none) [] j = rec_ W (pick go (pays H none)) go (n + 1) (fun _ => none) [] j ∧ Clean i (rec_ W (pick go (pays H none)) go (n + 1) (fun _ => none) [] j) := fun j => by
    induction j with
    | zero => exact fun _ => ⟨rfl, fun e he => by simp [rec_] at he⟩
    | succ j ih =>
      intro h
      obtain ⟨a1, a2⟩ := ih fun t ht => h t (ht.trans (Nat.lt_succ_self j))
      obtain ⟨-, b2, b3⟩ := trip _ a2 (h j (Nat.lt_succ_self j))
      rw [rec_, rec_, a1]
      exact ⟨b2, b2 ▸ b3⟩
  intro j h
  obtain ⟨a1, a2⟩ := recs j fun t ht => h t ht.le
  rw [a1]; exact (trip _ a2 (h j le_rfl)).1

lemma best_way (i : Fin (k + 1)) (n : ℕ) : ((n + 1 : ℕ) : ℝ) * H ≤ best go (pays H (some i)) (n + 1) none := by
  have h1 : ∀ n : ℕ, (n : ℝ) * H ≤ best go (pays H (some i)) n (some i) := fun n => by
    induction n with
    | zero => simp [best]
    | succ n ih =>
      have := best_act (f := go) (r := pays H (some i)) n (some i) i
      simp only [pays, way, go, ite_true] at this ⊢
      push_cast; linarith
  have h2 := best_act (f := go) (r := pays H (some i)) n none i
  have h3 := h1 n
  simp only [pays, way, go, ite_true] at h2 h3 ⊢
  push_cast; linarith

lemma pay_le (i : Option (Fin (k + 1))) (hH : 0 ≤ H) (P : List (Option (Fin (k + 1)) × Fin (k + 1)) → ℕ → Option (Fin (k + 1)) → Fin (k + 1)) : ∀ (n : ℕ) K s, pay W P go (pays H i) n K s ≤ n * H
  | 0, _, _ => by simp [pay]
  | n + 1, K, s => by
    have h1 := pay_le i hH P n (add W K (s, P K n s)) (go s (P K n s))
    have h2 := (in_class hH i).le s (P K n s)
    rw [pay]; push_cast; linarith

/-- What trip `j` lacks in world `i`. -/
noncomputable def lack (W : News (Option (Fin (k + 1)) × Fin (k + 1))) (pick : (Option (Fin (k + 1)) → Fin (k + 1) → Option (Fin (k + 1))) → (Option (Fin (k + 1)) → Fin (k + 1) → ℝ) → List (Option (Fin (k + 1)) × Fin (k + 1)) → ℕ → Option (Fin (k + 1)) → Fin (k + 1)) (H : ℝ) (T : ℕ) (i : Fin (k + 1)) (j : ℕ) : ℝ :=
  best go (pays H (some i)) T none - pay W (pick go (pays H (some i))) go (pays H (some i)) T (rec_ W (pick go (pays H (some i))) go T (fun _ => none) [] j) none

lemma lack_ge (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) (n : ℕ) (i : Fin (k + 1)) (j : ℕ) :
    (if i ∈ (Finset.range (j + 1)).image (chosen W (pick go (pays H none)) n) then 0 else ((n + 1 : ℕ) : ℝ) * H) ≤ lack W pick H (n + 1) i j := by
  have h1 := best_way (H := H) i n
  split_ifs with h
  · have := pay_le (W := W) (some i) hH (pick go (pays H (some i))) (n + 1) (rec_ W (pick go (pays H (some i))) go (n + 1) (fun _ => none) [] j) none
    rw [lack]; linarith
  · have h2 := unpaid (W := W) hH hp n j fun t ht e => h (Finset.mem_image.2 ⟨t, Finset.mem_range.2 (by omega), e⟩)
    rw [lack, h2]; linarith

/-- **The floor in the class of `linear_life_fair`.** `k + 1` worlds linear in the same `k + 1` features. Whatever a fair rule writes (`W`), over these worlds together it lacks at least `(k + 1) k / 2` whole trips. -/
theorem class_floor (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) (n : ℕ) {E : ℕ} (hE : k + 1 ≤ E) :
    ((n + 1 : ℕ) : ℝ) * H * ((k + 1) * k / 2) ≤ ∑ i : Fin (k + 1), ∑ j ∈ Finset.range E, lack W pick H (n + 1) i j := by
  have hc : 0 ≤ ((n + 1 : ℕ) : ℝ) * H := by positivity
  have h0 : ∀ i j, 0 ≤ lack W pick H (n + 1) i j := fun i j => le_trans (by split_ifs; exacts [le_rfl, hc]) (lack_ge hH hp n i j)
  have h1 : ∀ j, ((n + 1 : ℕ) : ℝ) * H * ((k : ℝ) - j) ≤ ∑ i, lack W pick H (n + 1) i j := fun j => by
    set X := (Finset.range (j + 1)).image (chosen W (pick go (pays H none)) n)
    have h5 : X.card ≤ j + 1 := Finset.card_image_le.trans (Finset.card_range _).le
    have h6 : ((Finset.univ \ X).card : ℝ) = (k + 1 : ℕ) - X.card := by
      rw [Finset.card_sdiff_of_subset (Finset.subset_univ _), Nat.cast_sub (Finset.card_le_card (Finset.subset_univ _)), Finset.card_univ, Fintype.card_fin]
    have h7 : (X.card : ℝ) ≤ j + 1 := by exact_mod_cast h5
    calc _ ≤ ((n + 1 : ℕ) : ℝ) * H * ((Finset.univ \ X).card : ℝ) := mul_le_mul_of_nonneg_left (by rw [h6]; push_cast; linarith) hc
      _ = ∑ i ∈ Finset.univ \ X, ((n + 1 : ℕ) : ℝ) * H := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
      _ ≤ ∑ i ∈ Finset.univ \ X, lack W pick H (n + 1) i j := Finset.sum_le_sum fun i hi => by
        have h3 := lack_ge (W := W) hH hp n i j
        rwa [ite_eq_right (Finset.mem_sdiff.1 hi).2] at h3
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg Finset.sdiff_subset fun i _ _ => h0 i j
  have h2 : ∀ m : ℕ, ∑ j ∈ Finset.range m, ((k : ℝ) - j) = m * k - m * (m - 1) / 2 := fun m => by
    induction m with
    | zero => simp
    | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  rw [Finset.sum_comm]
  calc _ = ∑ j ∈ Finset.range (k + 1), ((n + 1 : ℕ) : ℝ) * H * ((k : ℝ) - j) := by rw [← Finset.mul_sum, h2]; push_cast; ring
    _ ≤ ∑ j ∈ Finset.range (k + 1), ∑ i, lack W pick H (n + 1) i j := Finset.sum_le_sum fun j _ => h1 j
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hE) fun j _ _ => Finset.sum_nonneg fun i _ => h0 i j

/-- **In one of them a rule that doesn't draw lacks `k` whole trips**, one less than `linear_life_fair` allows. -/
theorem class_worst (hH : 0 ≤ H) (hp : Fair ways spot (fun _ _ => H) (fun s a => {go s a}) pick) (n : ℕ) {E : ℕ} (hE : k ≤ E) :
    ∃ i : Fin (k + 1), ((n + 1 : ℕ) : ℝ) * H * k ≤ ∑ j ∈ Finset.range E, lack W pick H (n + 1) i j := by
  have hc : 0 ≤ ((n + 1 : ℕ) : ℝ) * H := by positivity
  obtain ⟨i, hi⟩ : ∃ i, i ∉ (Finset.range k).image (chosen W (pick go (pays H none)) n) := by
    by_contra h
    push Not at h
    have h1 := Finset.card_le_card (fun i _ => h i : (Finset.univ : Finset (Fin (k + 1))) ⊆ _)
    have h2 := Finset.card_image_le (s := Finset.range k) (f := chosen W (pick go (pays H none)) n)
    rw [Finset.card_univ, Fintype.card_fin] at h1; rw [Finset.card_range] at h2; omega
  refine ⟨i, ?_⟩
  calc _ = ∑ j ∈ Finset.range k, ((n + 1 : ℕ) : ℝ) * H := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ j ∈ Finset.range k, lack W pick H (n + 1) i j := Finset.sum_le_sum fun j hj => by
      have h3 := lack_ge (W := W) hH hp n i j
      rwa [ite_eq_right fun h => hi (Finset.image_subset_image (Finset.range_subset_range.2 (by have := Finset.mem_range.1 hj; omega)) h)] at h3
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hE) fun j _ _ => le_trans (by split_ifs; exacts [le_rfl, hc]) (lack_ge hH hp n i j)

/-- With an empty record the count of `linear_life_fair` is all `k + 1` features in each of these worlds. So between `k` and `k + 1` trips are lost in the worst of them, without drawing. -/
theorem class_count (hH : 0 ≤ H) (i : Fin (k + 1)) (n : ℕ) :
    Module.finrank ℝ (Submodule.span ℝ (ways '' ({e | e ∈ ([] : List (Option (Fin (k + 1)) × Fin (k + 1)))} ∪ {e | ∃ _j : ℕ, e ∈ Worth (left_ ways (fun _ _ => H) (fun s a => {go s a}) go (pays H (some i)) (in_class hH (some i)).le (fun _ _ => le_rfl) (in_class hH (some i)).mem []) 0 (n + 1) 0 none}))) - Module.finrank ℝ (reach (ways (k := k)) []) = k + 1 := by
  set c := left_ ways (fun _ _ => H) (fun s a => {go s a}) go (pays H (some i)) (in_class hH (some i)).le (fun _ _ => le_rfl) (in_class hH (some i)).mem [] with hc
  have h0 : reach (ways (k := k)) [] = ⊥ := by simp [reach]
  have hn : ∀ s a, (outside (ways (k := k))).new [] (s, a) := fun s a h => by
    rw [h0, Submodule.mem_bot] at h
    have := congrFun h (way (s, a)); simp [ways] at this
  have h1 : ∀ (m : ℕ) s, (m : ℝ) * H ≤ hope c m s := fun m => by
    induction m with
    | zero => intro s; simp [hope]
    | succ m ih =>
      intro s
      have a1 : by_ c m s 0 ≤ hope c (m + 1) s := by_le c m s 0
      have a2 : go s 0 ∈ c.dest s 0 := c.mem s 0
      have a3 : c.p s 0 = H := by simp only [hc, left_, ite_eq_left (hn s 0)]
      have a4 := (ih (go s 0)).trans (Finset.le_sup' (hope c m) a2)
      rw [by_, a3] at a1; push_cast; linarith
  have h2 : ∀ a, (none, a) ∈ Worth c 0 (n + 1) 0 (none : Option (Fin (k + 1))) := fun a => by
    refine ⟨[], n, by simp, Nat.zero_le _, rfl, ?_⟩
    have a1 : best go (pays H (some i)) (n + 1) none ≤ ((n + 1 : ℕ) : ℝ) * H := by rw [best_eq (in_class hH (some i)).le]; exact hope_le _ hH _ _
    have a3 : c.p none a = H := by simp only [hc, left_, ite_eq_left (hn none a)]
    have a4 := (h1 n (go none a)).trans (Finset.le_sup' (hope c n) (c.mem none a))
    rw [by_, a3]; simp only [along, List.length_nil, Nat.cast_zero, zero_mul]; push_cast at a1; linarith
  have h3 : Submodule.span ℝ (ways '' ({e | e ∈ ([] : List (Option (Fin (k + 1)) × Fin (k + 1)))} ∪ {e | ∃ _j : ℕ, e ∈ Worth c 0 (n + 1) 0 none})) = ⊤ := by
    rw [eq_top_iff, ← (Pi.basisFun ℝ (Fin (k + 1))).span_eq]
    refine Submodule.span_mono ?_
    rintro _ ⟨a, rfl⟩
    exact ⟨(none, a), Or.inr ⟨0, h2 a⟩, by simp [ways, way]⟩
  rw [h3, h0]; simp

/-- **Rules that draw.** One of finitely many fair rules is drawn, `o` with chance `p o`. Over the worlds together it lacks as much in the mean. -/
theorem drawn {Ω : Type*} [Fintype Ω] {p : Ω → ℝ} (h0 : ∀ o, 0 ≤ p o) (h1 : ∑ o, p o = 1) (hH : 0 ≤ H) (W : News (Option (Fin (k + 1)) × Fin (k + 1))) {q : Ω → (Option (Fin (k + 1)) → Fin (k + 1) → Option (Fin (k + 1))) → (Option (Fin (k + 1)) → Fin (k + 1) → ℝ) → List (Option (Fin (k + 1)) × Fin (k + 1)) → ℕ → Option (Fin (k + 1)) → Fin (k + 1)}
    (hp : ∀ o, Fair ways spot (fun _ _ => H) (fun s a => {go s a}) (q o)) (n : ℕ) {E : ℕ} (hE : k + 1 ≤ E) :
    ((n + 1 : ℕ) : ℝ) * H * ((k + 1) * k / 2) ≤ ∑ i : Fin (k + 1), ∑ o, p o * ∑ j ∈ Finset.range E, lack W (q o) H (n + 1) i j := by
  rw [Finset.sum_comm]
  calc _ = ∑ o, p o * (((n + 1 : ℕ) : ℝ) * H * ((k + 1) * k / 2)) := by rw [← Finset.sum_mul, h1, one_mul]
    _ ≤ _ := Finset.sum_le_sum fun o _ => by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (class_floor hH (hp o) n hE) (h0 o)
end Floor

/-! ### No finite number of features -/

/-- **A threshold at an unknown place.** `w c` reads "is `x` at least `c`" out of the features of `x`. No finite dimension does it for all `c`. -/
theorem no_dims {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V] (φ : ℝ → V) (w : ℝ → V →ₗ[ℝ] ℝ) (h : ∀ c x, w c (φ x) = if c ≤ x then 1 else 0) : False := by
  have h1 : ∀ n : ℕ, ∃ l : List ℝ, l.length = n ∧ (∀ x ∈ l, x < n) ∧ Fresh (outside φ) [] l := fun n => by
    induction n with
    | zero => exact ⟨[], rfl, by simp, trivial⟩
    | succ n ih =>
      obtain ⟨l, a1, a2, a3⟩ := ih
      refine ⟨(n : ℝ) :: l, by simp [a1], fun x hx => ?_, fun hn => ?_, a3⟩
      · push_cast
        rcases List.mem_cons.1 hx with rfl | hx
        · linarith
        · linarith [a2 x hx]
      · have h2 : reach φ (l ++ []) ≤ LinearMap.ker (w n) := Submodule.span_le.2 (by
          rintro _ ⟨x, hx, rfl⟩
          have h3 : x ∈ l := by simpa using hx
          simp [h, not_le.2 (a2 x h3)])
        have h4 := h2 hn
        rw [LinearMap.mem_ker, h, ite_eq_left le_rfl] at h4
        exact one_ne_zero h4
  obtain ⟨l, a1, -, a3⟩ := h1 (Module.finrank ℝ V + 1)
  have h2 := dims φ [] Set.univ l (by simp) a3
  have h3 := Submodule.finrank_le (Submodule.span ℝ (φ '' ({e | e ∈ ([] : List ℝ)} ∪ Set.univ)))
  omega

end TripsChecks
end Bamdp

#print axioms Bamdp.TripsChecks.says_nothing
#print axioms Bamdp.TripsChecks.worth_sub
#print axioms Bamdp.TripsChecks.trips_from
#print axioms Bamdp.TripsChecks.linear_life_fair
#print axioms Bamdp.TripsChecks.all_new
#print axioms Bamdp.TripsChecks.all_dims
#print axioms Bamdp.TripsChecks.in_class
#print axioms Bamdp.TripsChecks.class_floor
#print axioms Bamdp.TripsChecks.class_worst
#print axioms Bamdp.TripsChecks.class_count
#print axioms Bamdp.TripsChecks.drawn
#print axioms Bamdp.TripsChecks.no_dims
