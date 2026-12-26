import BamdpSlowActs

/-!
# Reading `BamdpSlowActs`

* `swift`, `one_state_swift`: where every way the agent comes to have finds ONE home `b` in `T` acts, no size is asked of the step. The part `R (1 + T) √(N (1/2 + T) log |A|)` goes; `log |A| / η + R (4 + 10 T)` is left, for any `η > 0`. So `T^1.5 √N` is the price of the small step and not of learning on the way. Why (`rise`): with a true critic a turn is nowhere for the worse, so what it wins is won once, in the leads and the mean pay, and those have an end.
* `swift_met`: what a critic must get right is the best way's acts at the places the BEST way meets, and only that it doesn't tell too little of them. Elsewhere it may tell anything of a bounded spread; that costs as a turn does.
* `swift_off`: a critic wrong by `δ` costs `(2 + (1 + 2 T) min(2, η κ / 2)) δ` an act. A small step is worth having for this alone.
* `everyway`, `kicked`, `coins_state`: a condition on the body alone for `T`, and an instance with chance and a pay not known.
* `homing`: `T` made: sent home by a chance `γ` an act, every way settles in `1 / γ + D`. What the sending costs isn't proved here.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SlowActs
namespace Checks
open Ladder LossyMemory Account HeldPlan

section Home
variable {G A X : Type*} [Fintype X] [Fintype A] {Q : Map G A X} {π : G → A → ℝ} {T : ℝ} {b : G}

/-- The way comes to `b`, from any place, in `T` acts at most in the mean. -/
def HomeAt (Q : Map G A X) (π : G → A → ℝ) (b : G) (T : ℝ) : Prop := ∃ t : G → ℝ, (∀ g, 0 ≤ t g ∧ t g ≤ T) ∧ ∀ g, 1 + push Q π (off b t) g ≤ t g

lemma HomeAt.home (h : HomeAt Q π b T) : Home Q π T := ⟨b, h⟩

/-- **A thing of the body alone**: if no act, anywhere, keeps it from `b` for longer than `t` says, every way comes to `b`. -/
theorem everyway {t : G → ℝ} (ht : ∀ g, 0 ≤ t g ∧ t g ≤ T) (h : ∀ g a, 1 + ahead Q (off b t) g a ≤ t g) (hπ : IsWay π) : HomeAt Q π b T :=
  ⟨t, ht, fun g => by
    have h1 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h g a) (hπ.nn g a)
    simp only [mul_add, mul_one, sum_add_distrib, ← sum_mul, hπ.one, one_mul] at h1
    exact h1⟩

/-- Any act may land it at `b`, by a chance `q`: then `T = 1 / q`, for every way. -/
theorem kicked {q : ℝ} (hq : 0 < q) (h : ∀ g a, ahead Q (off b fun _ => 1) g a ≤ 1 - q) (hπ : IsWay π) : HomeAt Q π b (1 / q) :=
  everyway (t := fun _ => 1 / q) (fun _ => ⟨by positivity, le_rfl⟩) (fun g a => by
    have e : off b (fun _ : G => 1 / q) = fun g => 1 / q * off b (fun _ => 1) g := by rw [← off_mul]; simp
    rw [e, ahead_mul]
    have := mul_le_mul_of_nonneg_left (h g a) (by positivity : 0 ≤ 1 / q)
    have e2 : 1 / q * (1 - q) = 1 / q - 1 := by field_simp
    linarith) hπ

/-- What falls by `Δ` an act at most, but for what it will be, and is nought at home, is nowhere below `-Δ T`. -/
lemma dip (hπ : IsWay π) (hH : HomeAt Q π b T) {D : G → ℝ} {M Δ : ℝ} (hM : ∀ g, |D g| ≤ M) (hb : D b = 0) (h : ∀ g, -Δ + push Q π D g ≤ D g) : 0 ≤ Δ ∧ ∀ g, -(Δ * T) ≤ D g := by
  obtain ⟨t, ht, hs⟩ := hH
  have h0 : 0 ≤ Δ := by
    by_contra hc; push Not at hc
    have h2 : ∀ g, -1 * D g ≤ 0 := quiet hπ ht hs (M := M) (fun g => by linarith [(abs_le.1 (hM g)).1]) fun g => by rw [off_mul, off_self hb, push_mul]; linarith [h g]
    have h3 := push_mono (Q := Q) hπ h2 b
    rw [push_mul, push_const hπ] at h3
    linarith [h b]
  refine ⟨h0, fun g => ?_⟩
  have := quiet hπ ht hs (w := fun g => -1 * D g + -Δ * t g) (M := M) (fun g => by
    have := mul_nonneg h0 (ht g).1; linarith [(abs_le.1 (hM g)).1]) (fun g => by
      rw [off_add, off_mul, off_self hb, off_mul, push_add, push_mul, push_mul]
      have := mul_le_mul_of_nonneg_left (hs g) h0; linarith [h g]) g
  have := mul_le_mul_of_nonneg_left (ht g).2 h0
  linarith
end Home

section Rise
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {π π' u u' : G → A → ℝ} {T lo R s e : ℝ} {b : G}

/-- The mean pay of a way, read at home. -/
noncomputable def gain (Q : Map G A X) (b : G) (π u : G → A → ℝ) : ℝ := ∑ a, π b a * u b a + push Q π (lead Q b π u) b

lemma lead_home (hπ : IsWay π) (hH : HomeAt Q π b T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) :
    (∃ M, ∀ g, |lead Q b π u g| ≤ M) ∧ lead Q b π u b = 0 ∧ (∀ g, lead Q b π u g + gain Q b π u = ∑ a, π g a * u g a + push Q π (lead Q b π u) g) ∧ (∀ g g', lead Q b π u g - lead Q b π u g' ≤ R * T) ∧ lo ≤ gain Q b π u ∧ gain Q b π u ≤ lo + R := by
  obtain ⟨⟨M, a1⟩, a2, ⟨c, a3⟩, a4⟩ := lead_spec (g₀ := b) hπ (hH.home.settles hπ) h1 h2
  have ec : gain Q b π u = c := by have := a3 b; rw [a2] at this; rw [gain]; linarith
  rw [ec]
  refine ⟨⟨M, a1⟩, a2, a3, a4, ?_, ?_⟩
  · have := (dip hπ hH (D := lead Q b π u) (Δ := c - lo) a1 a2 fun g => by linarith [a3 g, (mean_mem hπ h1 h2 g).1]).1
    linarith
  · have := (dip hπ hH (D := fun g => -1 * lead Q b π u g) (Δ := lo + R - c) (M := M) (fun g => by rw [abs_mul]; simpa using a1 g) (by rw [a2, mul_zero]) fun g => by
      rw [push_mul]; linarith [a3 g, (mean_mem hπ h1 h2 g).2]).1
    linarith

/-- **A turn that is nowhere for the worse**: what it wins at a place is won in the lead of that place or in the mean pay, and no lead falls by more than `T` times the rise of the mean. However large the turn. -/
lemma rise (hπ : IsWay π) (hπ' : IsWay π') (hH : HomeAt Q π b T) (hH' : HomeAt Q π' b T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) (h1' : ∀ g a, lo ≤ u' g a) (h2' : ∀ g a, u' g a ≤ lo + R)
    (hs : ∀ g a, |u' g a - u g a| ≤ s) (he : ∀ g, -e ≤ ∑ a, (π' g a - π g a) * worth Q b π u g a) (g : G) :
    lead Q b π u g ≤ lead Q b π' u' g + T * (s + e + (gain Q b π' u' - gain Q b π u)) ∧
    ∑ a, (π' g a - π g a) * worth Q b π u g a ≤ lead Q b π' u' g - lead Q b π u g + (gain Q b π' u' - gain Q b π u) + s + T * (s + e + (gain Q b π' u' - gain Q b π u)) := by
  obtain ⟨⟨M, a1⟩, a2, a3, -⟩ := lead_home hπ hH h1 h2
  obtain ⟨⟨M', b1⟩, b2, b3, -⟩ := lead_home hπ' hH' h1' h2'
  set f := lead Q b π u with hf
  set f' := lead Q b π' u' with hf'
  set ρ := gain Q b π u
  set ρ' := gain Q b π' u'
  have w1 : ∀ g, ∑ a, (π' g a - π g a) * worth Q b π u g a = (∑ a, π' g a * u g a + push Q π' f g) - (f g + ρ) := fun g => by
    rw [a3]; simp only [push, worth, ← sum_add_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
  have w2 : ∀ g, |∑ a, π' g a * u' g a - ∑ a, π' g a * u g a| ≤ s := fun g => by
    rw [← sum_sub_distrib]
    calc _ ≤ ∑ a, |π' g a * u' g a - π' g a * u g a| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ a, π' g a * s := sum_le_sum fun a _ => by rw [← mul_sub, abs_mul, abs_of_nonneg (hπ'.nn g a)]; exact mul_le_mul_of_nonneg_left (hs g a) (hπ'.nn g a)
      _ = s := by rw [← sum_mul, hπ'.one, one_mul]
  have p : ∀ g, push Q π' (fun g => f' g + -1 * f g) g = push Q π' f' g - push Q π' f g := fun g => by rw [push_add, push_mul]; ring
  obtain ⟨d0, d1⟩ := dip hπ' hH' (D := fun g => f' g + -1 * f g) (Δ := s + e + (ρ' - ρ)) (M := M' + M)
    (fun g => (abs_add_le _ _).trans (add_le_add (b1 g) (by rw [abs_mul, abs_neg, abs_one, one_mul]; exact a1 g))) (by rw [a2, b2]; ring)
    fun g => by rw [p]; linarith [b3 g, w1 g, he g, (abs_le.1 (w2 g)).1]
  have d2 : -(T * (s + e + (ρ' - ρ))) ≤ push Q π' (fun g => f' g + -1 * f g) g := by
    rw [← push_const (Q := Q) hπ' (-(T * _)) g]; exact push_mono hπ' (fun g => by linarith [d1 g]) g
  rw [p] at d2
  exact ⟨by linarith [d1 g], by rw [w1]; linarith [b3 g, (abs_le.1 (w2 g)).1]⟩

/-- The crest rises by no more than what the way will read of what was told. -/
lemma crest_new {η : ℝ} (hη : 0 < η) (z q : A → ℝ) : crest η (fun a => z a + q a) ≤ crest η z + ∑ a, soft η (fun a => z a + q a) a * q a := by
  set z' := fun a => z a + q a with hz'
  set m := ∑ a, soft η z' a * q a with hm
  have h1 := soft_ratio (η := η) z' fun a => -q a
  have e : ∀ b, z' b + -q b = z b := fun b => by simp [hz']
  simp only [e] at h1
  have h2 : Real.exp (-(η * m)) ≤ ∑ b, soft η z' b * Real.exp (η * -q b) := by
    have h3 : ∑ b, soft η z' b * (Real.exp (-(η * m)) * (1 + (η * m - η * q b))) ≤ ∑ b, soft η z' b * Real.exp (η * -q b) := sum_le_sum fun b _ => by
      refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
      have := Real.add_one_le_exp (η * m - η * q b)
      calc _ ≤ Real.exp (-(η * m)) * Real.exp (η * m - η * q b) := mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos _).le
        _ = _ := by rw [← Real.exp_add]; congr 1; ring
    refine le_trans (le_of_eq ?_) h3
    have : ∀ b, soft η z' b * (Real.exp (-(η * m)) * (1 + (η * m - η * q b))) = Real.exp (-(η * m)) * ((1 + η * m) * soft η z' b - η * (soft η z' b * q b)) := fun b => by ring
    simp only [this, ← mul_sum, sum_sub_distrib, soft_one, ← hm]; ring
  rw [h1] at h2
  have h4 := Real.log_le_log (Real.exp_pos _) h2
  rw [Real.log_exp, Real.log_div (soft_mass z).ne' (soft_mass z').ne'] at h4
  have h5 : Real.log (∑ b, Real.exp (η * z' b)) ≤ Real.log (∑ b, Real.exp (η * z b)) + η * m := by linarith
  have := div_le_div_of_nonneg_right h5 hη.le
  rw [add_div, mul_div_cancel_left₀ _ hη.ne'] at this
  exact this
end Rise

section Swift
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}
variable {W : World Q O} {I : Mind G A M} {tell : Critic G A} {η T lo R : ℝ} {N : ℕ} {g₀ b₀ : G} {μ₀ : M} {ex low stir e : ℕ → Rec G A M → ℝ} {short : ℕ → Rec G A M → G → A → ℝ}

/-- **No size is asked of the step.** `short`: by how much the critic tells less of an act, against the way's own mean, than it is worth; it is read at the OTHER's places and acts only. `e`: how much of what a turn wins by the critic isn't won by the worth. -/
theorem swift (hη : 0 < η) (hN : 0 < N) (hT0 : 0 ≤ T)
    (hH : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → HomeAt Q (force η h.2.2) b₀ T)
    (hlo : ∀ μ g a, lo ≤ I.hope μ g a) (hhi : ∀ μ g a, I.hope μ g a ≤ lo + R)
    (hshort : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a ≤
      tell (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * tell (force η h.2.2) (I.hope h.2.1) g a + short n h g a)
    (he : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g, |∑ a, (force η (fun g a => h.2.2 g a + tell (force η h.2.2) (I.hope h.2.1) g a) g a - force η h.2.2 g a) * (tell (force η h.2.2) (I.hope h.2.1) g a - worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a)| ≤ e n h)
    (hlow : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → Rec G A M → A → ℝ} (hs : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ s n h a)
    (hstir : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W I tell η) (fun _ _ => ()) N (g₀, μ₀, 0) ≤
      toll (life W I tell η) (fun _ _ => ()) (fun n h => ex n h + low n h + (1 + 2 * T) * (stir n h + e n h) + sums L b σ N x₀ (short n h) / N) N (g₀, μ₀, 0) + Real.log (Fintype.card A) / η + R * (1 + 8 * T) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set l := life W I tell η with hl
  set cost := fun n h => ex n h + low n h + (1 + 2 * T) * (stir n h + e n h) + sums L b σ N x₀ (short n h) / N with hcost
  set K := earn L σ N x₀ / N with hK
  set Ψ : (G → A → ℝ) → ℝ := fun θ => sums L b σ N x₀ (fun g a => crest η (θ g) + -1 * θ g a) / N with hΨ
  have Ψ0 : ∀ θ, 0 ≤ Ψ θ := fun θ => by
    have h1 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) (F := fun _ _ => 0) (F' := fun g a => crest η (θ g) + -1 * θ g a) fun g a => by linarith [le_crest hη (θ g) a]
    rw [sums_const, mul_zero] at h1; exact div_nonneg h1 hN'.le
  -- the leads, read over the other's places
  set Λ : (G → ℝ) → ℝ := fun f => sums L b σ N x₀ (fun g _ => f g) / N with hΛ
  have Λ_le : ∀ {f : G → ℝ} {c}, (∀ g, f g ≤ c) → Λ f ≤ c := fun {f c} h => by
    have h1 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) (F := fun g _ => f g) (F' := fun _ _ => c) fun g _ => h g
    rw [sums_const] at h1; simp only [hΛ]; rwa [div_le_iff₀ hN', mul_comm]
  have le_Λ : ∀ {f : G → ℝ} {c}, (∀ g, c ≤ f g) → c ≤ Λ f := fun {f c} h => by
    have h1 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) (F := fun _ _ => c) (F' := fun g _ => f g) fun g _ => h g
    rw [sums_const] at h1; simp only [hΛ]; rwa [le_div_iff₀ hN', mul_comm]
  have key : ∀ n h, Some l N (g₀, μ₀, 0) n h → n * K - earn l (fun _ _ => ()) n h ≤
      Ψ h.2.2 - lead Q b₀ (force η h.2.2) (I.hope h.2.1) h.1 - Λ (lead Q b₀ (force η h.2.2) (I.hope h.2.1)) - (1 + 2 * T) * gain Q b₀ (force η h.2.2) (I.hope h.2.1)
        + toll l (fun _ _ => ()) cost n h + n * (2 * (R * T) / N) + (2 * (R * T) + (1 + 2 * T) * (lo + R)) := by
    intro n
    induction n with
    | zero =>
      intro h hh
      obtain ⟨-, a2, -, a4, -, a6⟩ := lead_home (force_way η h.2.2) (hH _ h hh) (hlo h.2.1) (hhi h.2.1)
      have b1 : ∀ g, lead Q b₀ (force η h.2.2) (I.hope h.2.1) g ≤ R * T := fun g => by have := a4 g b₀; rw [a2] at this; linarith
      have b2 := mul_le_mul_of_nonneg_left a6 (by linarith : 0 ≤ 1 + 2 * T)
      simp only [earn, toll]; have := Ψ0 h.2.2; push_cast; linarith [b1 h.1, Λ_le b1]
    | succ n ih =>
      intro h hh
      set π := force η h.2.2 with hπd
      set u := I.hope h.2.1 with hu
      set q := worth Q b₀ π u with hq
      set tl := tell π u with htl
      have hπ : IsWay π := force_way η h.2.2
      obtain ⟨-, a2, a3, a4, -, -⟩ := lead_home hπ (hH _ h hh) (hlo h.2.1) (hhi h.2.1)
      set f := lead Q b₀ π u with hf
      set ρ := gain Q b₀ π u with hρ
      have mean : ∀ g, ∑ a, π g a * q g a = f g + ρ := fun g => by
        rw [a3]; simp only [push, ← sum_add_distrib, hq, worth]; exact sum_congr rfl fun a _ => by ring
      set adv := sums L b σ N x₀ (fun g a => tl g a + -1 * ∑ a, π g a * tl g a) / N with hadv
      have h1 : ∀ g a, W.r g a ≤ (ρ + low n h) + ((tl g a + -1 * ∑ a, π g a * tl g a) + (short n h g a + (f g + -1 * ahead Q f g a))) := fun g a => by
        have b1 := hlow n h hh g a
        have b3 := hshort n h hh g a
        have b4 : q g a = u g a + ahead Q f g a := rfl
        rw [mean] at b3
        linarith
      have h3 : sums L b σ N x₀ (fun g a => f g + -1 * ahead Q f g a) / N ≤ 2 * (R * T) / N := by
        refine div_le_div_of_nonneg_right ?_ hN'.le
        have := sums_lead C (f := f) (l := -(R * T)) (σ := σ) (fun g => by have := a4 b₀ g; rw [a2] at this; linarith) N x₀
        have h9 := a4 (b x₀) b₀; rw [a2] at h9; linarith
      have h2 : K ≤ ρ + low n h + adv + sums L b σ N x₀ (short n h) / N + 2 * (R * T) / N := by
        have := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) h1
        rw [sums_pay C, sums_add, sums_const, sums_add (fun g a => tl g a + -1 * ∑ a, π g a * tl g a), sums_add (short n h)] at this
        have := div_le_div_of_nonneg_right this hN'.le
        rw [add_div, add_div, add_div, mul_div_cancel_left₀ _ hN'.ne'] at this
        linarith
      set θ' : G → A → ℝ := fun g a => h.2.2 g a + tl g a with hθ
      -- one turn, for each outcome
      have h5 : ∀ a o, 0 < W.p h.1 a o → ∀ n' : ℝ,
          Ψ θ' - lead Q b₀ (force η θ') (I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o))) (W.come h.1 a o) - Λ (lead Q b₀ (force η θ') (I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)))) - (1 + 2 * T) * gain Q b₀ (force η θ') (I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o))) + n' ≤
          Ψ h.2.2 - Λ f - (1 + 2 * T) * ρ - adv + (1 + 2 * T) * e n h + n' + (1 + 2 * T) * s n h a + -1 * f (W.come h.1 a o) := fun a o ho n' => by
        have hs' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have k1 : HomeAt Q (force η θ') b₀ T := by have := hH _ _ hs'; rwa [next_told] at this
        set u' := I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) with hu'
        set f' := lead Q b₀ (force η θ') u'
        set ρ' := gain Q b₀ (force η θ') u'
        have t0 := fun g => abs_le.1 (he n h hh g)
        have t1 : ∀ g, ∑ a, (force η θ' g a - π g a) * (tl g a - q g a) = ∑ a, (force η θ' g a - π g a) * tl g a - ∑ a, (force η θ' g a - π g a) * q g a := fun g => by
          rw [← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
        have t2 : ∀ g, 0 ≤ ∑ a, (force η θ' g a - π g a) * tl g a := fun g => by
          have h1 := turn_up (q := tl g) (hπ.nn g) (hπ.one g) hη.le
          have e1 : ∀ a, force η θ' g a = tilt (π g) (tl g) η a := fun a => soft_tilt (h.2.2 g) (tl g) a
          simp only [e1, sub_mul, sum_sub_distrib]; linarith
        have t3 : ∀ g, -e n h ≤ ∑ a, (force η θ' g a - π g a) * q g a := fun g => by
          have h1 : ∑ a, (force η θ' g a - π g a) * (tl g a - q g a) ≤ e n h := (t0 g).2
          rw [t1] at h1; linarith [t2 g]
        have r := rise hπ (force_way η θ') (hH _ h hh) k1 (hlo _) (hhi _) (hlo _) (hhi _) (hs n h hh a o ho) t3
        have t4 : ∀ g a', (tl g a' + -1 * ∑ a, π g a * tl g a) + (crest η (θ' g) + -1 * θ' g a') ≤ (crest η (h.2.2 g) + -1 * h.2.2 g a') + (f' g + (-1 * f g + ((ρ' - ρ) + s n h a + T * (s n h a + e n h + (ρ' - ρ)) + e n h))) := fun g a' => by
          have c1 : crest η (θ' g) ≤ crest η (h.2.2 g) + ∑ a, force η θ' g a * tl g a := crest_new hη (h.2.2 g) (tl g)
          have c2 : ∑ a, (force η θ' g a - π g a) * (tl g a - q g a) ≤ e n h := (t0 g).2
          have c3 := (r g).2
          have c4 : ∑ a, (force η θ' g a - π g a) * tl g a = ∑ a, force η θ' g a * tl g a - ∑ a, π g a * tl g a := by simp only [sub_mul, sum_sub_distrib]
          rw [t1] at c2
          have c5 : θ' g a' = h.2.2 g a' + tl g a' := rfl
          rw [c5]; linarith
        have t5 : adv + Ψ θ' ≤ Ψ h.2.2 + (Λ f' + (-1 * Λ f + ((ρ' - ρ) + s n h a + T * (s n h a + e n h + (ρ' - ρ)) + e n h))) := by
          have := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) t4
          rw [sums_add (fun g a => tl g a + -1 * ∑ a, π g a * tl g a) (fun g a => crest η (θ' g) + -1 * θ' g a), sums_add (fun g a => crest η (h.2.2 g) + -1 * h.2.2 g a), sums_add (fun g _ => f' g), sums_add (fun g _ => -1 * f g), sums_mul (-1) (fun g _ => f g), sums_const] at this
          have := div_le_div_of_nonneg_right this hN'.le
          rw [add_div, add_div, add_div, add_div, mul_div_cancel_left₀ _ hN'.ne', mul_div_assoc] at this
          exact this
        have t6 := (r (W.come h.1 a o)).1
        linarith
      have h6 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * f (W.come h.1 a o) = push Q π f h.1 := by
        simp only [W.moves]; rfl
      set c₀ := n * (2 * (R * T) / N) + (2 * (R * T) + (1 + 2 * T) * (lo + R)) with hc₀
      set Z := Ψ h.2.2 - Λ f - (1 + 2 * T) * ρ - adv + (1 + 2 * T) * e n h + c₀ with hZ
      have h7 : ∑ z, l.p h () z * ((n * K - earn l (fun _ _ => ()) n (l.next h () z)) - toll l (fun _ _ => ()) cost n (l.next h () z)) ≤
          ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Z + (1 + 2 * T) * s n h a) + -1 * f (W.come h.1 a o)) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        rw [mul_sum]
        refine sum_le_sum fun o _ => ?_
        change π h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (hπ.nn _ _)
        rcases (W.nn h.1 a o).eq_or_lt with e' | e'
        · rw [← e', zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e'.le
          have b1 := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e'))
          have b2 := h5 a o e' c₀
          have e1 : (l.next h () (a, o)).2.2 = θ' := next_told h a o
          have e2 : (l.next h () (a, o)).1 = W.come h.1 a o := next_place h a o
          have e3 : (l.next h () (a, o)).2.1 = I.write h.2.1 h.1 a (W.pay h.1 a o) := next_mem h a o
          rw [e1, e2, e3] at b1
          linarith
      have h8 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Z + (1 + 2 * T) * s n h a) + -1 * f (W.come h.1 a o)) = Z + (1 + 2 * T) * ∑ a, π h.1 a * s n h a - push Q π f h.1 := by
        rw [← h6]
        have : (1 + 2 * T) * ∑ a, π h.1 a * s n h a = ∑ a, π h.1 a * ((1 + 2 * T) * s n h a) := by rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
        rw [this]
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, hπ.one, one_mul, mul_left_comm _ (-1 : ℝ), ← mul_sum]
        ring
      have e1 : earn l (fun _ _ => ()) (n + 1) h = ∑ a, π h.1 a * W.r h.1 a + ∑ z, l.p h () z * earn l (fun _ _ => ()) n (l.next h () z) := by
        simp only [earn, mul_add, sum_add_distrib]; congr 1
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun a _ => ?_
        rw [World.r, mul_sum]; exact sum_congr rfl fun o _ => mul_assoc _ _ _
      have e2 : ∑ z, l.p h () z * ((n * K - earn l (fun _ _ => ()) n (l.next h () z)) - toll l (fun _ _ => ()) cost n (l.next h () z)) = n * K - ∑ z, l.p h () z * earn l (fun _ _ => ()) n (l.next h () z) - ∑ z, l.p h () z * toll l (fun _ _ => ()) cost n (l.next h () z) := by
        simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, l.one, one_mul]
      have h9 := hex n h hh
      have h10 : ∑ a, π h.1 a * (u h.1 a - W.r h.1 a) = f h.1 + ρ - push Q π f h.1 - ∑ a, π h.1 a * W.r h.1 a := by
        rw [a3]; simp only [mul_sub, sum_sub_distrib]; ring
      have h11 := mul_le_mul_of_nonneg_left (hstir n h hh) (by linarith : 0 ≤ 1 + 2 * T)
      rw [h10] at h9
      rw [e2, h8] at h7
      have e3 : toll l (fun _ _ => ()) cost (n + 1) h = cost n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) cost n (l.next h () z) := rfl
      have e4 : cost n h = ex n h + low n h + (1 + 2 * T) * (stir n h + e n h) + sums L b σ N x₀ (short n h) / N := rfl
      rw [e1, e3, e4]; push_cast; linarith
  have h1 := key N _ .start
  have h2 : Ψ 0 = Real.log (Fintype.card A) / η := by
    have : (fun (g : G) (a : A) => crest η ((0 : G → A → ℝ) g) + -1 * (0 : G → A → ℝ) g a) = fun _ _ => Real.log (Fintype.card A) / η := by
      funext g a
      have e : crest η ((0 : G → A → ℝ) g) = Real.log (Fintype.card A) / η := crest_zero
      rw [e, Pi.zero_apply, Pi.zero_apply]; ring
    simp only [hΨ]; rw [this, sums_const, mul_div_cancel_left₀ _ hN'.ne']
  have hs0 : HomeAt Q (force η (0 : G → A → ℝ)) b₀ T := hH N (g₀, μ₀, 0) .start
  obtain ⟨-, a2, -, a4, a5, -⟩ := lead_home (force_way η 0) hs0 (hlo μ₀) (hhi μ₀)
  have b1 : ∀ g, -(R * T) ≤ lead Q b₀ (force η 0) (I.hope μ₀) g := fun g => by have := a4 b₀ g; rw [a2] at this; linarith
  have b2 := mul_le_mul_of_nonneg_left a5 (by linarith : 0 ≤ 1 + 2 * T)
  have b3 := le_Λ b1
  have e1 : (N : ℝ) * K = earn L σ N x₀ := by rw [hK]; field_simp
  have e2 : (N : ℝ) * (2 * (R * T) / N) = 2 * (R * T) := by field_simp
  simp only [h2, e1, e2] at h1
  linarith [b1 g₀]
end Swift

section Critic
variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}
variable {W : World Q O} {I : Mind G A M} {tell : Critic G A} {η T lo R κ : ℝ} {N : ℕ} {g₀ b₀ : G} {μ₀ : M} {ex low stir : ℕ → Rec G A M → ℝ}

/-- **A critic that may tell anything where the best way all but never is.** `P`: places at which it tells no less of any act, against the way's own mean, than it is worth. Off them it is bound by its spread `κ` alone. Acts the OTHER takes off `P` cost `κ + R (1 + T)` each; all else costs as a turn does, and goes with the step. -/
theorem swift_met (hη : 0 < η) (hN : 0 < N) (hT0 : 0 ≤ T) (P : G → Prop) [DecidablePred P]
    (hH : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → HomeAt Q (force η h.2.2) b₀ T)
    (hlo : ∀ μ g a, lo ≤ I.hope μ g a) (hhi : ∀ μ g a, I.hope μ g a ≤ lo + R)
    (hκ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) (I.hope h.2.1) g a - tell (force η h.2.2) (I.hope h.2.1) g a' ≤ κ)
    (hP : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g, P g → ∀ a, worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a ≤
      tell (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * tell (force η h.2.2) (I.hope h.2.1) g a)
    (hlow : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → Rec G A M → A → ℝ} (hs : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ s n h a)
    (hstir : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W I tell η) (fun _ _ => ()) N (g₀, μ₀, 0) ≤
      toll (life W I tell η) (fun _ _ => ()) (fun n h => ex n h + low n h + (1 + 2 * T) * stir n h) N (g₀, μ₀, 0) + (κ + R * (1 + T)) * sums L b σ N x₀ (fun g _ => if P g then 0 else 1)
        + (Real.log (Fintype.card A) / η + N * ((1 + 2 * T) * (η * κ * (κ + R * (1 + T)) / 4))) + R * (1 + 8 * T) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have gap : ∀ {p f : A → ℝ} {r : ℝ}, (∀ a, 0 ≤ p a) → ∑ a, p a = 1 → (∀ a a', f a - f a' ≤ r) → ∀ a, f a - ∑ a, p a * f a ≤ r ∧ -r ≤ f a - ∑ a, p a * f a := fun {p f r} p0 p1 hf a => by
    have e : f a = ∑ a', p a' * f a := by rw [← sum_mul, p1, one_mul]
    constructor
    · rw [e, ← sum_sub_distrib]
      calc _ ≤ ∑ a', p a' * r := sum_le_sum fun a' _ => by rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (hf a a') (p0 a')
        _ = r := by rw [← sum_mul, p1, one_mul]
    · rw [e, ← sum_sub_distrib]
      calc -r = ∑ a', p a' * -r := by rw [← sum_mul, p1, one_mul]
        _ ≤ _ := sum_le_sum fun a' _ => by rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (by linarith [hf a' a]) (p0 a')
  have ws : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a a', worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a - worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a' ≤ R * (1 + T) := fun n h hh g a a' =>
    worth_spread (force_way _ _) ((hH _ h hh).home.settles (force_way _ _)) (hlo _) (hhi _) g a a'
  have h := swift (e := fun _ _ => η * κ * (κ + R * (1 + T)) / 4) (short := fun _ _ g _ => (κ + R * (1 + T)) * if P g then 0 else 1) hη hN hT0 hH hlo hhi
    (fun n h hh g a => by
      by_cases hp : P g
      · simp only [ite_eq_left hp, mul_zero, add_zero]; exact hP n h hh g hp a
      · simp only [ite_eq_right hp, mul_one]
        have a1 := (gap ((force_way η h.2.2).nn g) ((force_way η h.2.2).one g) (ws n h hh g) a).1
        have a2 := (gap ((force_way η h.2.2).nn g) ((force_way η h.2.2).one g) (hκ n h hh g) a).2
        linarith)
    (fun n h hh g => by
      have t := turn (p := force η h.2.2 g) (q := tell (force η h.2.2) (I.hope h.2.1) g) (f := fun a => tell (force η h.2.2) (I.hope h.2.1) g a - worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a) (r := κ + R * (1 + T)) (κ := κ) (η := η)
        ((force_way η h.2.2).nn g) ((force_way η h.2.2).one g) (fun a a' => by linarith [hκ n h hh g a a', ws n h hh g a' a]) (hκ n h hh g) hη.le
      have e1 : ∀ a, force η (fun g a => h.2.2 g a + tell (force η h.2.2) (I.hope h.2.1) g a) g a = tilt (force η h.2.2 g) (tell (force η h.2.2) (I.hope h.2.1) g) η a := fun a => soft_tilt (h.2.2 g) _ a
      simp only [sub_mul, sum_sub_distrib, e1]
      exact t.trans (le_of_eq (by ring))) hlow hex hs hstir C σ (x₀ := x₀)
  refine h.trans ?_
  simp only [sums_mul (κ + R * (1 + T)) fun g _ => if P g then (0 : ℝ) else 1]
  have e : (fun (n : ℕ) (h : Rec G A M) => ex n h + low n h + (1 + 2 * T) * (stir n h + η * κ * (κ + R * (1 + T)) / 4) + (κ + R * (1 + T)) * sums L b σ N x₀ (fun g _ => if P g then 0 else 1) / N) =
      fun n h => (ex n h + low n h + (1 + 2 * T) * stir n h) + ((1 + 2 * T) * (η * κ * (κ + R * (1 + T)) / 4) + (κ + R * (1 + T)) * sums L b σ N x₀ (fun g _ => if P g then 0 else 1) / N) := by funext n h; ring
  rw [e, toll_add, toll_const, mul_add (N : ℝ), mul_div_cancel₀ _ hN'.ne']
  exact le_of_eq (by ring)
/-- **A critic wrong by `δ`**, up to a number at each place. With a small step it costs about `2 δ` an act; with a large one `(4 + 4 T) δ` at most. This is what a small step buys. -/
theorem swift_off (hη : 0 < η) (hN : 0 < N) (hT0 : 0 ≤ T) {δ : ℕ → Rec G A M → ℝ}
    (hH : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → HomeAt Q (force η h.2.2) b₀ T)
    (hlo : ∀ μ g a, lo ≤ I.hope μ g a) (hhi : ∀ μ g a, I.hope μ g a ≤ lo + R)
    (hκ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) (I.hope h.2.1) g a - tell (force η h.2.2) (I.hope h.2.1) g a' ≤ κ)
    (hδ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) (I.hope h.2.1) g a - worth Q b₀ (force η h.2.2) (I.hope h.2.1) g a - b| ≤ δ n h)
    (hlow : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → Rec G A M → A → ℝ} (hs : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ s n h a)
    (hstir : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W I tell η) (fun _ _ => ()) N (g₀, μ₀, 0) ≤
      toll (life W I tell η) (fun _ _ => ()) (fun n h => ex n h + low n h + (1 + 2 * T) * stir n h + (2 + (1 + 2 * T) * min 2 (η * κ / 2)) * δ n h) N (g₀, μ₀, 0) + Real.log (Fintype.card A) / η + R * (1 + 8 * T) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have h := swift (e := fun n h => min 2 (η * κ / 2) * δ n h) (short := fun n h _ _ => 2 * δ n h) hη hN hT0 hH hlo hhi
    (fun n h hh g a => by
      obtain ⟨c, hc⟩ := hδ n h hh g
      have h1 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (abs_le.1 (hc a)).2 ((force_way η h.2.2).nn g a)
      simp only [mul_sub, sum_sub_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul] at h1
      linarith [(abs_le.1 (hc a)).1])
    (fun n h hh g => by
      obtain ⟨c, hc⟩ := hδ n h hh g
      have δ0 : 0 ≤ δ n h := (abs_nonneg _).trans (hc (Classical.arbitrary A))
      set π := force η h.2.2 with hπ
      set tl := tell π (I.hope h.2.1) with htl
      set q := worth Q b₀ π (I.hope h.2.1) with hq
      set π' := force η (fun g a => h.2.2 g a + tl g a) with hπ'
      have w := force_way η h.2.2
      have w' := force_way η fun g a => h.2.2 g a + tl g a
      have e0 : ∑ a, (π' g a - π g a) * (tl g a - q g a) = ∑ a, π' g a * (tl g a - q g a - c) - ∑ a, π g a * (tl g a - q g a - c) := by
        have : ∀ p : A → ℝ, ∑ a, p a * (tl g a - q g a - c) = ∑ a, p a * (tl g a - q g a) - (∑ a, p a) * c := fun p => by rw [sum_mul, ← sum_sub_distrib]; exact sum_congr rfl fun a _ => by ring
        rw [this, this, w.one, w'.one]; simp only [sub_mul, sum_sub_distrib]; ring
      have bd : ∀ {p : A → ℝ}, (∀ a, 0 ≤ p a) → ∑ a, p a = 1 → |∑ a, p a * (tl g a - q g a - c)| ≤ δ n h := fun {p} p0 p1 => by
        calc _ ≤ ∑ a, |p a * (tl g a - q g a - c)| := abs_sum_le_sum_abs _ _
          _ ≤ ∑ a, p a * δ n h := sum_le_sum fun a _ => by rw [abs_mul, abs_of_nonneg (p0 a)]; exact mul_le_mul_of_nonneg_left (hc a) (p0 a)
          _ = _ := by rw [← sum_mul, p1, one_mul]
      rw [e0, min_mul_of_nonneg _ _ δ0]
      refine le_min ?_ ?_
      · exact (abs_sub _ _).trans (by linarith [bd (w.nn g) (w.one g), bd (w'.nn g) (w'.one g)])
      · have t := turn (p := π g) (q := tl g) (f := fun a => tl g a - q g a - c) (r := 2 * δ n h) (κ := κ) (η := η) (w.nn g) (w.one g) (fun a a' => by linarith [(abs_le.1 (hc a)).2, (abs_le.1 (hc a')).1]) (hκ n h hh g) hη.le
        have e1 : ∀ a, π' g a = tilt (π g) (tl g) η a := fun a => soft_tilt (h.2.2 g) _ a
        simp only [e1]; exact t.trans (le_of_eq (by ring))) hlow hex hs hstir C σ (x₀ := x₀)
  refine h.trans (le_of_eq ?_)
  congr 4
  funext n h
  rw [sums_const, mul_div_cancel_left₀ _ hN'.ne']; ring
end Critic

section Filter
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E η T : ℝ} {N : ℕ} {g₀ b₀ : G}

/-- **The filter's agent, for any step at all.** Nothing grows with `√N` but the doubt and the hope's moving; `N`, `T` and `R` needn't be told to the step. -/
theorem one_state_swift [Nonempty k] (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hT0 : 0 ≤ T) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hH : ∀ n h, Some (life W (filter φ v ζ E lo R) (worth Q b₀) η) N (g₀, (1, 0), 0) n h → HomeAt Q (force η h.2.2) b₀ T)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W (filter φ v ζ E lo R) (worth Q b₀) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (R * (nats k B v N / Real.log 2) + 2 * √(N * (v * E * (nats k B v N / Real.log 2))) + 2 * N * ζ) + (1 + 2 * T) * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + 3 / 2 * (√E * √B) * nats k B v N)
      + Real.log (Fintype.card A) / η + R * (4 + 10 * T) := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  set J := nats k B v N with hJd
  set I := filter φ v ζ E lo R with hI
  set l := life W I (worth Q b₀) η with hl
  set x₁ : FRec G A k := (g₀, (1, 0), 0) with hx₁
  set L' := acts W I (worth Q b₀) η with hL'
  have toL : ∀ {n h}, Some l N x₁ n h → Some L' N x₁ n h := fun hh => drawn_some hh
  -- the filter's own account, whatever act is taken
  have Mm : Memory L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price L' (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : FRec G A k) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : FRec G A k → Prop := fun h => Belief.energy h.2.1.1 h.2.1.2 w ≤ E with hF
  set bad : ℕ → FRec G A k → ℝ := fun n h => 1 / N * Real.exp (st (n + 1) h) with hbad
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have pos : ∀ {n h}, Some l N x₁ n h → h.2.1.1.PosDef := fun hh => Mm.pos hv (toL hh)
  have bad1 : ∀ n h, Some l N x₁ (n + 1) h → ¬F h → 1 ≤ bad n h := fun n h hh hn => by
    have h1 := not_le.1 hn
    have h2 := Mm.nats_le hv hB0 Rd.key (toL hh)
    have h3 : 4 * Y ^ 2 / v * st (n + 1) h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1 : ℕ)) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * (n + 1 : ℕ) := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * J + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st (n + 1) h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st (n + 1) h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have badsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) bad n h ≤ n * (1 / N * Real.exp (st n h)) := by
    intro n
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) ≤ n * (1 / N * Real.exp (st (n + 1) h)) := by
        calc _ ≤ ∑ a, force η h.2.2 h.1 a * ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) := by
              rw [Fintype.sum_prod_type]
              refine sum_le_sum fun a _ => ?_
              rw [mul_sum]
              refine sum_le_sum fun o _ => ?_
              change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
              rw [mul_assoc]
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · refine mul_le_mul_of_nonneg_left ?_ e.le
                have := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
                rw [mul_assoc]; exact this
          _ ≤ ∑ a, force η h.2.2 h.1 a * (n * (1 / N) * Real.exp (st (n + 1) h)) := sum_le_sum fun a _ => by
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              have h2 := stake_step Mm hv hY hζ Rd (toL hh) a
              have e : ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) = n * (1 / N) * ∑ o, W.p h.1 a o * Real.exp (st n (L'.next h a o)) := by
                rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
              rw [e]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
          _ = _ := by rw [← sum_mul, (force_way η h.2.2).one, one_mul]; ring
      have e : toll l (fun _ _ => ()) bad (n + 1) h = bad n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) := rfl
      rw [e]; simp only [hbad] at h1 ⊢; push_cast; linarith
  have badall : toll l (fun _ _ => ()) bad N x₁ ≤ 1 := by
    refine (badsum N _ .start).trans ?_
    rw [← mul_assoc, mul_one_div_cancel hN'.ne', one_mul]
    refine Real.exp_le_one_iff.2 ?_
    simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)
  -- the nats
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v h a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (pos hh) _) hv.le))
  have told0 : ∀ {n h}, Some l N x₁ n h → ∀ m, 0 ≤ told φ v η m h := fun hh m => sum_nonneg fun a _ => mul_nonneg (soft_pos _ _).le (nat0 hh a)
  have toldsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) (told φ v η) n h ≤ Gaussian.room v B n h.2.1.1 := by
    intro n
    induction n with
    | zero => intro h hh; exact Gaussian.room_nonneg hv hB0 (pos hh) 0
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) ≤ ∑ a, force η h.2.2 h.1 a * (Gaussian.room v B (n + 1) h.2.1.1 - nat φ v h a) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        have h2 := Gaussian.room_step hv (hB h.1 a) (pos hh) n
        rw [← one_mul (_ - _), ← W.one h.1 a, sum_mul, mul_sum]
        refine sum_le_sum fun o _ => ?_
        change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have h3 : toll l (fun _ _ => ()) (told φ v η) n (l.next h () (a, o)) ≤ Gaussian.room v B n (Belief.stepP v (φ h.1 a) h.2.1.1) := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
          rw [nat]; linarith
      simp only [mul_sub, sum_sub_distrib] at h1
      rw [← sum_mul, (force_way η h.2.2).one, one_mul] at h1
      have e : toll l (fun _ _ => ()) (told φ v η) (n + 1) h = told φ v η n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) := rfl
      rw [e, told]; linarith
  have toldall : toll l (fun _ _ => ()) (told φ v η) N x₁ ≤ J := by
    have h1 := toldsum N _ .start
    have h2 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h2
    exact h1.trans h2
  have rootall := toll_root (L := l) (π := fun _ _ => ()) (N := N) (h₀ := x₁) (g := told φ v η) (fun n h hh => told0 (some_way hh) n) toldall hJ
  -- one record
  have wide : ∀ {n h}, Some l N x₁ n h → ∀ g a, φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ≤ B := fun hh g a => (Mm.form_le hv _ (toL hh)).trans (hB g a)
  have two : ∀ {n h}, Some l N x₁ n h → F h → ∀ g a, |φ g a ⬝ᵥ (h.2.1.2 - w)| ≤ √E * √(φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a) := fun hh hF g a =>
    (LifeList.off_le (pos hh) _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _))
  have cutlo : ∀ μ g a, lo ≤ I.hope μ g a := fun _ _ _ => cut_low _ _ _
  have cuthi : ∀ μ g a, I.hope μ g a ≤ lo + R := fun _ _ _ => cut_top hR0 _
  have hs0 := swift (Q := Q) (W := W) (I := I) (tell := worth Q b₀) (η := η) (T := T) (b₀ := b₀) (e := fun _ _ => 0) (short := fun _ _ _ _ => 0) (lo := lo) (R := R) (N := N) (g₀ := g₀) (μ₀ := ((1 : Matrix k k ℝ), (0 : k → ℝ)))
    (ex := fun n h => (R / Real.log 2 * told φ v η n h + 2 * √(v * E / Real.log 2) * √(told φ v η n h) + 2 * ζ) + R * bad n h) (low := fun n h => R * bad n h)
    (stir := fun n h => √B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + 3 / 2 * (√E * √B) * told φ v η n h + R * bad n h)
    (s := fun n h a => √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) + 3 / 2 * (√E * √B) * nat φ v h a + R * bad n h)
    hη hN hT0 hH cutlo cuthi (fun _ _ _ _ _ => by simp) (fun _ _ _ _ => by simp)
    (fun n h hh g a => by
      by_cases hF : F h
      · have h1 := (abs_le.1 (two hh hF g a)).1
        have h2 := (abs_le.1 (hr' g a)).2
        rw [dotProduct_sub] at h1
        have h3 : W.r g a ≤ I.hope h.2.1 g a := le_cut (hhi g a) (by linarith)
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        linarith [hhi g a, cutlo h.2.1 g a])
    (fun n h hh => by
      have h1 : ∀ a, I.hope h.2.1 h.1 a - W.r h.1 a ≤ (R / Real.log 2 * nat φ v h a + 2 * √(v * E / Real.log 2) * √(nat φ v h a) + 2 * ζ) + R * bad n h := fun a => by
        have n0 := nat0 hh a
        have c1 : 0 ≤ R / Real.log 2 * nat φ v h a := by positivity
        have c2 : 0 ≤ 2 * √(v * E / Real.log 2) * √(nat φ v h a) := by positivity
        have c3 := mul_nonneg hR0 (bad0 n h)
        by_cases hF : F h
        · set z := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hz
          have hz0 : 0 ≤ z := Gaussian.form_nonneg (pos hh) _
          have hlz : nat φ v h a = Real.log (1 + z / v) := rfl
          rcases le_or_gt z v with hzv | hzv
          · have hch : z ≤ v * nat φ v h a / Real.log 2 := by
              have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos) (Set.mem_Ioi.2 two_pos) (sub_nonneg.2 ((div_le_one hv).2 hzv)) (div_nonneg hz0 hv.le) (by ring)
              simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add] at h1
              rw [show (1 - z / v) * 1 + z / v * 2 = 1 + z / v by ring, ← hlz] at h1
              rw [le_div_iff₀ hl2]
              calc z * Real.log 2 = v * (z / v * Real.log 2) := by field_simp
                _ ≤ _ := mul_le_mul_of_nonneg_left h1 hv.le
            have h1 := (abs_le.1 (two hh hF h.1 a)).2
            have h2 := (abs_le.1 (hr' h.1 a)).1
            have h3 : √E * √z ≤ √(v * E / Real.log 2) * √(nat φ v h a) := by
              rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by positivity)]
              refine Real.sqrt_le_sqrt ((mul_le_mul_of_nonneg_left hch hE0).trans (le_of_eq (by ring)))
            rw [dotProduct_sub] at h1
            have h4 : I.hope h.2.1 h.1 a - W.r h.1 a ≤ 2 * √(v * E / Real.log 2) * √(nat φ v h a) + 2 * ζ := cut_sub (hlo _ _) (by linarith) (by positivity)
            linarith
          · have h1 : Real.log 2 ≤ nat φ v h a := Real.log_le_log two_pos (by have := (one_lt_div hv).2 hzv; linarith)
            have h2 : R ≤ R / Real.log 2 * nat φ v h a := by
              rw [div_mul_eq_mul_div, le_div_iff₀ hl2]; exact mul_le_mul_of_nonneg_left h1 hR0
            linarith [cuthi h.2.1 h.1 a, hlo h.1 a]
        · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
          linarith [cuthi h.2.1 h.1 a, hlo h.1 a]
      have h2 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h1 a) ((force_way η h.2.2).nn h.1 a)
      have h3 := root_mean ((force_way η h.2.2).nn h.1) ((force_way η h.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 2 * √(v * E / Real.log 2))
      refine h2.trans ?_
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ (R / Real.log 2), mul_left_comm _ (2 * √(v * E / Real.log 2)), ← mul_sum]
      simp only [told]; linarith)
    (fun n h hh a o ho g a' => by
      by_cases hF : F h
      · have hy : |W.pay h.1 a o - φ h.1 a ⬝ᵥ w| ≤ Y + ζ := by
          rw [show W.pay h.1 a o - φ h.1 a ⬝ᵥ w = (W.pay h.1 a o - W.r h.1 a) + (W.r h.1 a - φ h.1 a ⬝ᵥ w) by ring]
          exact (abs_add_le _ _).trans (add_le_add (hc _ _ _ ho) (hr' _ _))
        have h1 := hope_moves (pos hh) hv hF hy (wide hh g a') lo R ζ
        have e : √(nat φ v h a / v) = √(1 / v) * √(nat φ v h a) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
        have h2 : |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ √B * (Y + ζ) * √(nat φ v h a / v) + 3 / 2 * (√E * √B) * nat φ v h a := h1
        rw [e] at h2
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have n0 := nat0 hh a
        have c1 : 0 ≤ √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) := by positivity
        have c2 : 0 ≤ 3 / 2 * (√E * √B) * nat φ v h a := by positivity
        have := cuthi h.2.1 g a'; have := cutlo h.2.1 g a'
        have := cuthi (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a'; have := cutlo (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a'
        rw [abs_le]; constructor <;> linarith)
    (fun n h hh => by
      have h3 := root_mean ((force_way η h.2.2).nn h.1) ((force_way η h.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ √B * (Y + ζ) * √(1 / v))
      generalize √B * (Y + ζ) * √(1 / v) = c₁ at h4 ⊢
      generalize 3 / 2 * (√E * √B) = c₂
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ c₁, mul_left_comm _ c₂, ← mul_sum]
      simp only [told]; linarith) C σ (x₀ := x₀)
  refine hs0.trans ?_
  have z : sums L b σ N x₀ (fun _ _ => 0) = 0 := by rw [sums_const, mul_zero]
  have e : (fun (n : ℕ) (h : FRec G A k) => (R / Real.log 2 * told φ v η n h + 2 * √(v * E / Real.log 2) * √(told φ v η n h) + 2 * ζ) + R * bad n h + R * bad n h + (1 + 2 * T) * ((√B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + 3 / 2 * (√E * √B) * told φ v η n h + R * bad n h) + 0) + sums L b σ N x₀ (fun _ _ => 0) / N) =
      fun n h => ((R / Real.log 2 + (1 + 2 * T) * (3 / 2 * (√E * √B))) * told φ v η n h + (2 * √(v * E / Real.log 2) + (1 + 2 * T) * (√B * (Y + ζ) * √(1 / v))) * √(told φ v η n h)) + ((2 * R + (1 + 2 * T) * R) * bad n h + 2 * ζ) := by
    funext n h; rw [z]; ring
  rw [e, toll_add, toll_add, toll_mul (R / Real.log 2 + _), toll_mul (2 * √_ + _), toll_add, toll_mul (2 * R + _), toll_const]
  have a1 := mul_le_mul_of_nonneg_left toldall (by positivity : 0 ≤ R / Real.log 2 + (1 + 2 * T) * (3 / 2 * (√E * √B)))
  have a2 := mul_le_mul_of_nonneg_left rootall (by positivity : 0 ≤ 2 * √(v * E / Real.log 2) + (1 + 2 * T) * (√B * (Y + ζ) * √(1 / v)))
  have a3 := mul_le_mul_of_nonneg_left badall (by positivity : 0 ≤ 2 * R + (1 + 2 * T) * R)
  have e1 : √(v * E / Real.log 2) * √(N * J) = √(N * (v * E * (J / Real.log 2))) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  have e2 : √(1 / v) * √(N * J) = √(N * (J / v)) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  rw [← e1, ← e2]
  have e3 : R * (J / Real.log 2) = R / Real.log 2 * J := by ring
  rw [e3]
  have e4 : (2 * √(v * E / Real.log 2) + (1 + 2 * T) * (√B * (Y + ζ) * √(1 / v))) * √(N * J) = 2 * (√(v * E / Real.log 2) * √(N * J)) + (1 + 2 * T) * (√B * (Y + ζ) * (√(1 / v) * √(N * J))) := by ring
  rw [e4] at a2
  linarith
end Filter

/-! ### A body with chance, a pay not known, and every way settles -/

section Coins
/-- Two places; an act goes where it points by `3 / 4`. The second coin is the pay's. -/
noncomputable def coin : Map Bool Bool Bool := ⟨fun _ _ x => if x then 3 / 4 else 1 / 4, fun _ a x => if x then a else !a, fun _ _ x => by cases x <;> norm_num, fun _ _ => by rw [Fintype.sum_bool]; norm_num⟩
/-- Paid the weight of the act at the place, give or take 1. -/
noncomputable def coins (w : Bool × Bool → ℝ) : World coin (Bool × Bool) where
  p _ _ o := (if o.1 then 3 / 4 else 1 / 4) * (1 / 2)
  pay g a o := w (g, a) + if o.2 then 1 else -1
  come _ a o := if o.1 then a else !a
  nn _ _ o := by split_ifs <;> norm_num
  one _ _ := by rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool]; norm_num
  moves _ _ f := by rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool, coin]; norm_num; ring

/-- **The class isn't empty**: whatever the four pays in `[0, 1]`, for any step, any number of acts, from any place, `T = 4`. -/
theorem coins_state {w : Bool × Bool → ℝ} (h0 : ∀ z, 0 ≤ w z) (h1 : ∀ z, w z ≤ 1) {N : ℕ} (hN : 0 < N) {η v : ℝ} (hη : 0 < η) (hv : 0 < v) (g₀ : Bool) {H : Type*} {L : Life H Bool (Bool × Bool)} {b : H → Bool} (C : Over (coins w) L b) (σ : ℕ → H → Bool) {x₀ : H} :
    earn L σ N x₀ - earn (life (coins w) (filter (fun g a => Pi.single (g, a) 1) v 0 (reach (Bool × Bool) 0 1 2 1 v N) 0 1) (worth coin false) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (1 * (nats (Bool × Bool) 1 v N / Real.log 2) + 2 * √(N * (v * reach (Bool × Bool) 0 1 2 1 v N * (nats (Bool × Bool) 1 v N / Real.log 2))) + 2 * N * 0) + (1 + 2 * (1 / (1 / 4))) * (√1 * (1 + 0) * √(N * (nats (Bool × Bool) 1 v N / v)) + 3 / 2 * (√(reach (Bool × Bool) 0 1 2 1 v N) * √1) * nats (Bool × Bool) 1 v N)
      + Real.log (Fintype.card Bool) / η + 1 * (4 + 10 * (1 / (1 / 4))) := by
  have r : ∀ g a, (coins w).r g a = w (g, a) := fun g a => by
    simp only [World.r, coins]; rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool]; norm_num; ring
  refine one_state_swift (w := w) hη hN hv one_pos (by norm_num) (fun g a => ?_) (fun g a o _ => ?_) ?_ (fun g a => ?_) rfl (fun g a => ?_) (fun g a => ?_) (fun n h _ => ?_) C σ
  · rw [r]; simp
  · rw [r]; simp only [coins, add_sub_cancel_left]; split_ifs <;> norm_num
  · have : w ⬝ᵥ w ≤ ∑ _z : Bool × Bool, (1 : ℝ) := sum_le_sum fun z _ => by nlinarith [h0 z, h1 z]
    refine this.trans ?_; simp; norm_num
  · simp
  · rw [r]; exact h0 _
  · rw [r]; linarith [h1 (g, a)]
  · refine kicked (by norm_num) (fun g a => ?_) (force_way _ _)
    simp only [ahead, coin, off, Fintype.sum_bool]
    cases a <;> norm_num
end Coins

/-! ### Settling, made -/

section Homing
variable {G A X : Type*} [Fintype X] [Fintype A] [DecidableEq G] {Q : Map G A X} {b : G} {β : G → A} {γ : ℝ}

/-- The body, and one bit. At every act, by a chance `γ`, it is sent home; then it goes by `β`, whatever the way says, until it is there. -/
def sent (Q : Map G A X) (b : G) (β : G → A) (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ ≤ 1) : Map (G × Bool) A (X × Bool) where
  c g a x := Q.c g.1 (if g.2 then β g.1 else a) x.1 * if x.2 then γ else 1 - γ
  go g a x := (Q.go g.1 (if g.2 then β g.1 else a) x.1, if g.2 then !decide (Q.go g.1 (β g.1) x.1 = b) else x.2)
  nn g a x := mul_nonneg (Q.nn _ _ _) (by split_ifs <;> linarith)
  one g a := by rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false, ← mul_add, add_sub_cancel, mul_one, Q.one]

/-- **Every way settles there**, on any body that knows one way home: `T = 1 / γ + D`, for a way home of `D` acts. -/
theorem homing {D : ℝ} {t : G → ℝ} (h0 : 0 < γ) (h1 : γ ≤ 1) (ht : ∀ g, 0 ≤ t g ∧ t g ≤ D) (hβ : ∀ g, 1 + ahead Q (off b t) g (β g) ≤ t g) {π : G × Bool → A → ℝ} (hπ : IsWay π) : HomeAt (sent Q b β γ h0.le h1) π (b, false) (1 / γ + D) := by
  have hD : ∀ _ : G, 0 ≤ D := fun g => (ht g).1.trans (ht g).2
  have hg : 0 < 1 / γ := by positivity
  refine everyway (t := fun g => if g.2 then t g.1 else 1 / γ + D) (fun g => ?_) (fun g a => ?_) hπ
  · have := ht g.1; have := hD g.1
    split_ifs <;> constructor <;> linarith
  · obtain ⟨g, m⟩ := g
    cases m
    · have h2 : ahead (sent Q b β γ h0.le h1) (off (b, false) fun g => if g.2 then t g.1 else 1 / γ + D) (g, false) a ≤ ∑ x, Q.c g a x * (γ * D + (1 - γ) * (1 / γ + D)) := by
        simp only [ahead]
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun x _ => ?_
        simp only [Fintype.sum_bool, sent, Bool.false_eq_true, ite_false, ite_true, off, Prod.mk.injEq]
        rw [mul_assoc, mul_assoc, ← mul_add]
        refine mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left (by have := (ht (Q.go g a x)).2; split_ifs <;> first | exact hD g | exact this) h0.le) (mul_le_mul_of_nonneg_left ?_ (by linarith))) (Q.nn _ _ _)
        have := hD g
        split_ifs <;> linarith
      rw [← sum_mul, Q.one, one_mul] at h2
      have e : γ * D + (1 - γ) * (1 / γ + D) = 1 / γ + D - 1 := by field_simp; ring
      simp only [Bool.false_eq_true, ite_false]
      linarith
    · have h2 : ahead (sent Q b β γ h0.le h1) (off (b, false) fun g => if g.2 then t g.1 else 1 / γ + D) (g, true) a = ahead Q (off b t) g (β g) := by
        simp only [ahead]
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun x _ => ?_
        simp only [Fintype.sum_bool, sent, ite_true, off, Prod.mk.injEq, Bool.false_eq_true, ite_false]
        by_cases hx : Q.go g (β g) x = b <;> simp [hx] <;> ring
      rw [h2]; simpa using hβ g
end Homing
end Checks
end SlowActs
end Bamdp

#print axioms Bamdp.SlowActs.Checks.everyway
#print axioms Bamdp.SlowActs.Checks.kicked
#print axioms Bamdp.SlowActs.Checks.rise
#print axioms Bamdp.SlowActs.Checks.swift
#print axioms Bamdp.SlowActs.Checks.swift_met
#print axioms Bamdp.SlowActs.Checks.swift_off
#print axioms Bamdp.SlowActs.Checks.one_state_swift
#print axioms Bamdp.SlowActs.Checks.coins_state
#print axioms Bamdp.SlowActs.Checks.homing
