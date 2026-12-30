import SketchLoss

/-!
# The deterministic cost of a sketch of width ℓ for a read of rank r

See SketchWidth.md for the tradeoff. The proof uses two different
pieces of the projection error. The resulting sharp upper constant
is independent of ambient dimension. The lower examples in the note
use increasing ambient dimension.
-/

namespace SketchLoss.Width
open Matrix Finset Real
open scoped MatrixOrder
noncomputable section

variable {ι : Type*} [Fintype ι]
variable {r ℓ : ℕ} {P R A S D : Mat ι} {δ : ℝ}

def pair (A B : Mat ι) : ℝ := (Aᴴ * B).trace

theorem symm (A B : Mat ι) : pair A B = pair B A := by
  have h := trace_conjTranspose (Aᴴ * B)
  rw [conjTranspose_mul, conjTranspose_conjTranspose, star_trivial] at h
  exact h.symm

theorem pair_self (A : Mat ι) : pair A A = sq A := rfl

theorem pair_smul (z : ℝ) (A B : Mat ι) : pair (z • A) B = z * pair A B := by
  rw [pair, pair, conjTranspose_smul, star_trivial, smul_mul_assoc, trace_smul, smul_eq_mul]

theorem pair_sub (A B C : Mat ι) : pair (A-B) C = pair A C - pair B C := by
  simp only [pair, conjTranspose_sub, sub_mul, trace_sub]

theorem pair_add (A B C : Mat ι) : pair (A+B) C = pair A C + pair B C := by
  simp only [pair, conjTranspose_add, add_mul, trace_add]

theorem pair_neg (A B : Mat ι) : pair (-A) B = -pair A B := by
  simp only [pair, conjTranspose_neg, neg_mul, trace_neg]

theorem pair_smul' (z : ℝ) (A B : Mat ι) : pair A (z • B) = z * pair A B := by
  rw [symm, pair_smul, symm]

theorem pair_sub' (A B C : Mat ι) : pair A (B-C) = pair A B - pair A C := by
  rw [symm, pair_sub, symm B A, symm C A]

theorem pair_add' (A B C : Mat ι) : pair A (B+C) = pair A B + pair A C := by
  rw [symm, pair_add, symm B A, symm C A]

theorem cauchy (A B : Mat ι) : pair A B ^ 2 ≤ sq A * sq B := by
  rcases (sq_nn B).eq_or_lt with hb | hb
  · have eq : B = 0 := trace_conjTranspose_mul_self_eq_zero_iff.mp hb.symm
    simp [eq, pair, sq]
  have h := sq_nn (sq B • A - pair A B • B)
  rw [← pair_self, pair_sub, pair_sub', pair_sub'] at h
  simp only [pair_smul, pair_smul'] at h
  rw [symm B A, pair_self, pair_self] at h
  apply le_of_mul_le_mul_left _ hb
  linarith

variable [DecidableEq ι]

/-- Error in the comparator columns and in their complement. -/
def lost (P R : Mat ι) := -((1-R)*P)
def added (P R : Mat ι) := R*(1-P)

theorem pieces (P R : Mat ι) : lost P R + added P R = R-P := by
  simp only [lost, added, sub_mul, mul_sub, mul_one, one_mul]
  abel

omit [DecidableEq ι] in
theorem x_eq (hP : Frame P r) (hR : Frame R r) :
    outside P R = outside R P := by
  rw [outside, outside, hP.size, hR.size, trace_mul_comm P R]

theorem lost_terms (hP : Frame P r) (hR : Frame R r) :
    sq (lost P R) = outside P R ∧
    pair (lost P R) P = -outside P R ∧
    pair (lost P R) 1 = -outside P R := by
  have h : (1-R)*(1-R)=(1-R) := by
    rw [sub_mul, one_mul, mul_sub, mul_one, hR.idem, sub_self, sub_zero]
  have m : (P*(1-R)*P).trace = outside P R := by
    rw [trace_mul_cycle, hP.idem, mul_sub, mul_one, trace_sub, hP.size, outside, hR.size]
  unfold lost
  rw [sq, conjTranspose_neg, neg_mul_neg, conjTranspose_mul, conjTranspose_sub,
    conjTranspose_one, hR.herm.eq, hP.herm.eq, Matrix.mul_assoc P,
    ← Matrix.mul_assoc (1-R), h, ← Matrix.mul_assoc, m]
  refine ⟨rfl, ?_, ?_⟩
  · rw [pair_neg, pair, conjTranspose_mul, conjTranspose_sub, conjTranspose_one,
      hP.herm.eq, hR.herm.eq, m]
  · rw [pair_neg, pair, conjTranspose_mul, conjTranspose_sub, conjTranspose_one,
      hP.herm.eq, hR.herm.eq, mul_one, mul_sub, mul_one, trace_sub,
      outside, hP.size, hR.size]

theorem added_terms (hP : Frame P r) (hR : Frame R r) :
    sq (added P R) = outside P R ∧
    pair (added P R) P = 0 ∧ pair (lost P R) (added P R) = 0 := by
  have q : (1-P)*(1-P)=(1-P) := by
    rw [sub_mul, one_mul, mul_sub, mul_one, hP.idem, sub_self, sub_zero]
  refine ⟨?_, ?_, ?_⟩
  · unfold added
    rw [sq, conjTranspose_mul, conjTranspose_sub, conjTranspose_one,
      hP.herm.eq, hR.herm.eq, ← Matrix.mul_assoc, Matrix.mul_assoc (1-P),
      hR.idem, trace_mul_cycle, q, sub_mul, one_mul, trace_sub]
    rfl
  · rw [pair, added, conjTranspose_mul, conjTranspose_sub,
      conjTranspose_one, hP.herm.eq, hR.herm.eq, trace_mul_cycle, mul_sub,
      mul_one, hP.idem, sub_self, zero_mul, trace_zero]
  · rw [lost, added, pair_neg, pair, conjTranspose_mul, conjTranspose_sub, conjTranspose_one,
      hP.herm.eq, hR.herm.eq, Matrix.mul_assoc P, ← Matrix.mul_assoc (1-R),
      sub_mul, one_mul, hR.idem, sub_self, zero_mul, mul_zero, trace_zero, neg_zero]

/-- A compression that removes at most δ in every direction. -/
theorem centered_cap (hD : Paid ℓ D δ) (hP : Frame P r) :
    sq ((D - (δ/2) • (1 : Mat ι))*P) ≤ (δ/2)^2 * r := by
  have hc : Commute D (δ • (1 : Mat ι) - D) :=
    ((Commute.one_right D).smul_right δ).sub_right (Commute.refl _)
  have p := nonneg_iff_posSemidef.mp (hc.mul_nonneg hD.nonneg.nonneg hD.cap.nonneg)
  have h := tr_pos hP.psd p
  let K := D - (δ/2) • (1 : Mat ι)
  have kh : Kᴴ = K := by
    simp only [K, conjTranspose_sub, hD.nonneg.isHermitian.eq, conjTranspose_smul,
      conjTranspose_one, star_trivial]
  have keq : K * K =
      (δ/2)^2 • (1 : Mat ι) - D * (δ • (1 : Mat ι) - D) := by
    simp only [K, sub_mul, mul_sub, smul_mul_assoc, mul_smul_comm, mul_one, one_mul]
    module
  change sq (K*P) ≤ _
  rw [sq, conjTranspose_mul, kh, hP.herm.eq, Matrix.mul_assoc P,
      ← Matrix.mul_assoc K, keq, ← Matrix.mul_assoc, trace_mul_cycle, hP.idem,
      mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, smul_eq_mul, hP.size]
  exact sub_le_self _ h

/-- Centering D also controls the score associated with just one column block. -/
theorem lost_charge (hD : Paid ℓ D δ) (hP : Frame P r) (hR : Frame R r)
    (hδ : 0 ≤ δ) :
    |pair (lost P R) D + δ/2 * outside P R| ≤ δ/2 * √(r * outside P R) := by
  let K := D - (δ/2) • (1 : Mat ι)
  have eq : pair (lost P R) (K*P) = pair (lost P R) D + δ/2 * outside P R := by
    have same : pair (lost P R) (K*P) = pair (lost P R) K := by
      have own : lost P R * P = lost P R := by
        rw [lost, neg_mul, Matrix.mul_assoc, hP.idem]
      have hm : P * (lost P R)ᴴ = (lost P R)ᴴ := by
        simpa only [conjTranspose_mul, hP.herm.eq] using congrArg conjTranspose own
      rw [pair, pair, ← Matrix.mul_assoc, trace_mul_cycle, hm]
    rw [same]
    dsimp [K]
    rw [pair_sub', pair_smul', (lost_terms hP hR).2.2]
    ring
  have hx := hP.outside_nn hR.psd
  rw [← eq]
  apply le_of_sq_le_sq _ (by positivity)
  rw [sq_abs, mul_pow, sq_sqrt (by positivity)]
  refine (cauchy _ _).trans ?_
  rw [(lost_terms hP hR).1]
  have ht := mul_le_mul_of_nonneg_left (centered_cap hD hP) hx
  change outside P R * sq (K*P) ≤ _
  linarith

/-- Two rank-r projectors have equal trace. Centering cancels for
their difference. -/
theorem narrow_charge (hD : Paid ℓ D δ) (hP : Frame P r) (hR : Frame R r)
    (hδ : 0 ≤ δ) :
    -pair (R-P) D ≤ δ * √(r * outside P R) ∧
    -pair (lost P R) D ≤ δ * √(r * outside P R) := by
  have rp : pair (R-P) D = pair (lost P R) D - pair (lost R P) D := by
    have id : pair (P*R) D = pair (R*P) D := by
      have eq := trace_conjTranspose (P*R*D)
      rw [conjTranspose_mul, conjTranspose_mul, hR.herm.eq, hP.herm.eq,
        hD.nonneg.isHermitian.eq, star_trivial, trace_mul_comm D] at eq
      rw [pair, pair, conjTranspose_mul, conjTranspose_mul, hP.herm.eq, hR.herm.eq, eq]
    rw [lost, lost, sub_mul, one_mul, sub_mul, one_mul, pair_neg, pair_neg, pair_sub,
      pair_sub, pair_sub, id]
    ring
  have hx := hP.outside_nn hR.psd
  have hy : outside P R ≤ r := by
    rw [outside, hR.size]
    exact sub_le_self _ (tr_pos hP.psd hR.psd)
  have lower := (abs_le.mp (lost_charge hD hP hR hδ)).1
  have upper := (abs_le.mp (lost_charge hD hR hP hδ)).2
  rw [x_eq hR hP] at upper
  have hy' : outside P R ≤ √(r * outside P R) :=
    le_sqrt_of_sq_le (by rw [pow_two]; exact mul_le_mul_of_nonneg_right hy hx)
  rw [rp]
  constructor
  · linarith
  · linarith [mul_le_mul_of_nonneg_left hy' hδ]

/-- The variational property of a leading read. -/
structure Leading (S R : Mat ι) (r : ℕ) : Prop where
  frame : Frame R r
  comm : R * S = S * R
  best : ∀ P : Mat ι, Frame P r → (P*S).trace ≤ (R*S).trace

theorem sketch_terms (hP : Frame P r) (hR : Leading S R r) (hS : S.PosSemidef) :
    -pair (R-P) S ≤ 0 ∧ -pair (lost P R) S ≤ outside P S := by
  have h := hR.best P hP
  constructor
  · rw [pair_sub, pair, pair, hP.herm.eq, hR.frame.herm.eq]
    linarith
  have hM : (S - R*S).PosSemidef := by
    have h' := hS.mul_mul_conjTranspose_same (1-R)
    rw [conjTranspose_sub, conjTranspose_one, hR.frame.herm.eq] at h'
    have eq : (1-R)*S = S*(1-R) := by
      rw [sub_mul, one_mul, mul_sub, mul_one, hR.comm]
    rw [eq, Matrix.mul_assoc, sub_mul (1 : Mat ι) R, one_mul, mul_sub R,
      mul_one, hR.frame.idem, sub_self, sub_zero, ← eq, sub_mul, one_mul] at h'
    exact h'
  have k := hP.outside_nn hM
  unfold outside at k ⊢
  rw [trace_sub, mul_sub, trace_sub] at k
  rw [lost, pair_neg, neg_neg, pair, conjTranspose_mul, hP.herm.eq, conjTranspose_sub,
    conjTranspose_one, hR.frame.herm.eq, mul_sub, mul_one, sub_mul, trace_sub,
    Matrix.mul_assoc P R]
  linarith

theorem spending (hP : Frame P r) (hD : Paid ℓ (A-S) δ) (s : ℝ)
    (width : (ℓ:ℝ)+1=r+s) :
    outside P S + s * δ ≤ outside P A := by
  have h := tr_pos hP.psd hD.cap
  rw [mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, hP.size, smul_eq_mul,
    mul_sub, trace_sub] at h
  have g := hD.tr
  rw [trace_sub, width] at g
  unfold outside
  linarith

theorem two_prices (hP : Frame P r) (hR : Leading S R r) (hS : S.PosSemidef)
    (hδ : 0 ≤ δ) (hD : Paid ℓ (A-S) δ) (n : ℝ) :
    n * outside P R ≤ pair (R-P) (A-n • P) + δ * √(r * outside P R) ∧
    n * outside P R ≤ pair (lost P R) (A-n • P) + outside P S + δ * √(r * outside P R) := by
  obtain ⟨d₁,d₂⟩ := narrow_charge hD hP hR.frame hδ
  obtain ⟨s₁,s₂⟩ := sketch_terms hP hR hS
  rw [pair_sub'] at d₁ d₂
  have he : pair (R-P) P = -outside P R := by
    rw [← pieces, pair_add, (lost_terms hP hR.frame).2.1, (added_terms hP hR.frame).2.1,
      add_zero]
  rw [pair_sub', pair_smul', he, pair_sub' (lost P R),
    pair_smul', (lost_terms hP hR.frame).2.1]
  constructor <;> linarith

def coeff (P R : Mat ι) (t : ℝ) : Mat ι :=
  lost P R + (1-min 1 t) • added P R - t • P

theorem interpolate (hP : Frame P r) (hR : Leading S R r) (hS : S.PosSemidef)
    (hδ : 0 ≤ δ) (hD : Paid ℓ (A-S) δ) (n s t : ℝ)
    (width : (ℓ:ℝ)+1=r+s) (total : A.trace = n*r) (ht : 0 ≤ t) (hts : t*s = √(r * outside P R)) :
    n * outside P R ≤ pair (coeff P R t) (A-n • P) := by
  let w := min 1 t
  have hw : 0 ≤ w := le_min zero_le_one ht
  have hw' : 0 ≤ 1 - w := sub_nonneg.mpr (min_le_left _ _)
  obtain ⟨h1,h2⟩ := two_prices hP hR hS hδ hD n
  rw [← pieces, pair_add] at h1
  have b1 := mul_le_mul_of_nonneg_left h1 hw'
  have b2 := mul_le_mul_of_nonneg_left h2 hw
  have b3 := mul_le_mul_of_nonneg_left (spending hP hD s width) ht
  have b4 := mul_le_mul_of_nonneg_right (show w ≤ t from min_le_right _ _)
    (hP.outside_nn hS)
  have offset : pair P (A-n • P) = -outside P A := by
    rw [pair_sub', pair_smul', pair, pair, hP.herm.eq, hP.idem, hP.size, outside]
    linarith
  rw [coeff, pair_sub, pair_add, pair_smul, pair_smul, offset]
  change n * outside P R ≤ pair (lost P R) (A-n • P) +
    (1-w) * pair (added P R) (A-n • P) - t * -outside P A
  rw [← hts] at b1 b2
  linarith only [b1,b2,b3,b4]

/-- Squared coefficient size before replacing t by q. -/
theorem coeff_sq (hP : Frame P r) (hR : Frame R r) (t : ℝ) :
    sq (coeff P R t) =
    (1 + (1-min 1 t)^2 + 2*t) * outside P R + t^2 * r := by
  have hp : pair P P = r := by rw [pair, hP.herm.eq, hP.idem, hP.size]
  obtain ⟨bl,bp,_⟩ := lost_terms hP hR
  obtain ⟨ca,cp,bc⟩ := added_terms hP hR
  rw [← pair_self, coeff]
  simp only [pair_sub, pair_add, pair_smul, pair_sub', pair_add', pair_smul']
  rw [symm P (lost P R), symm P (added P R), symm (added P R) (lost P R),
    hp, bc, cp, bp, pair_self, pair_self, bl, ca]
  ring

def factor (q : ℝ) : ℝ := if q ≤ 1 then 4*(1+q^2) else 2*(1+q)^2

omit [DecidableEq ι] in
theorem increasing {t q : ℝ} (ht : 0 ≤ t) (htq : t ≤ q) :
    2 * (1 + (1-min 1 t)^2 + 2*t + q^2) ≤ factor q := by
  have h2 := pow_le_pow_left₀ ht htq 2
  unfold factor
  split
  next h =>
    rw [min_eq_right (htq.trans h)]
    linarith
  next h =>
    rcases le_total t 1 with a | a
    · rw [min_eq_right a]
      nlinarith
    · rw [min_eq_left a]
      linarith

theorem coeff_bound (hP : Frame P r) (hR : Frame R r) {s : ℝ} (hs : 0 < s) :
    2 * sq (coeff P R (√(r * outside P R)/s)) ≤
      factor (r/s) * outside P R := by
  have hx := hP.outside_nn hR.psd
  have h0 : 0 ≤ (r:ℝ) := by positivity
  have xr : outside P R ≤ r := by
    rw [outside, hR.size]
    exact sub_le_self _ (tr_pos hP.psd hR.psd)
  have lo : 0 ≤ √(r * outside P R)/s := by positivity
  have up : √(r * outside P R)/s ≤ r/s := by
    apply div_le_div_of_nonneg_right _ hs.le
    exact (sqrt_le_iff).mpr ⟨h0, by rw [pow_two]; exact mul_le_mul_of_nonneg_left xr h0⟩
  have m := mul_le_mul_of_nonneg_right (increasing lo up) hx
  rw [coeff_sq hP hR, div_pow, sq_sqrt (by positivity)]
  rw [div_pow] at m
  convert m using 1
  ring

theorem width (hP : Frame P r) (hR : Leading S R r) (hS : S.PosSemidef)
    (hδ : 0 ≤ δ) (hD : Paid ℓ (A-S) δ) (n s : ℝ) (hn : 0 ≤ n) (hs : 0 < s)
    (room : (ℓ:ℝ)+1=r+s) (total : A.trace = n*r) :
    n^2 * sq (R-P) ≤ factor (r/s) * sq (A-n • P) := by
  have hx := hP.outside_nn hR.frame.psd
  rcases hx.eq_or_lt with he|hp
  · rw [hP.distance hR.frame, ← he, mul_zero, mul_zero]
    have hnn : 0 ≤ factor (r/s) := by unfold factor; split <;> positivity
    exact mul_nonneg hnn (sq_nn _)
  let t := √(r * outside P R)/s
  have mix := interpolate hP hR hS hδ hD n s t room total (by unfold t; positivity)
    (div_mul_cancel₀ _ hs.ne')
  have sqmix := pow_le_pow_left₀ (mul_nonneg hn hx) mix 2
  have a := sqmix.trans (cauchy _ _)
  have b := mul_le_mul_of_nonneg_right (coeff_bound hP hR.frame hs) (sq_nn (A-n • P))
  rw [hP.distance hR.frame]
  apply le_of_mul_le_mul_right _ hp
  unfold t at a
  linarith

/-- A top cut can also *read* S without a simplicity assumption on the
eigenvalues. It suffices to prove the complementary slackness identity
on the displayed diagonal. -/
theorem top_read {m : ℕ} (j : Fin m) (σ : ι ≃ Fin m)
    (U : unitary (Mat ι)) (d : Fin m → ℝ)
    (hd : Antitone d) (hn : ∀ i, 0 ≤ d i) :
    Leading (rot U (fun i => d (σ i)))
      (rot U (fun i => if σ i < j then 1 else 0)) j.val := by
  have h := rot_cut j σ U d hd hn
  refine ⟨h.frame, ?_, ?_⟩
  · rw [rot_mul, rot_mul]
    congr 1
    funext i
    exact mul_comm _ _
  intro P hP
  let R := rot U (fun i => if σ i < j then 1 else 0)
  let A := rot U (fun i => d (σ i))
  let B := rot U (fun i => trim (d (σ i)) (d j))
  have hr : R * A = B + d j • R := by
    have eq : R * (A - d j • (1 : Mat ι)) = B := by
      dsimp [R,A,B]
      rw [← rot_const U (d j), rot_sub, rot_mul]
      congr 1
      funext i
      by_cases less : σ i < j
      · rw [ite_eq_left less, one_mul, trim, max_eq_left (sub_nonneg.mpr (hd less.le))]
      · rw [ite_eq_right less, zero_mul, trim,
          max_eq_right (sub_nonpos.mpr (hd (le_of_not_gt less)))]
    rw [mul_sub, mul_smul_comm, mul_one] at eq
    exact sub_eq_iff_eq_add.mp eq
  have hp := tr_pos hP.psd h.paid.cap
  change 0 ≤ (P * (d j • (1:Mat ι) - (A-B))).trace at hp
  rw [mul_sub, mul_smul_comm, mul_one, mul_sub, trace_sub, trace_sub, trace_smul,
    smul_eq_mul, hP.size] at hp
  have bk := hP.outside_nn h.psd
  change 0 ≤ B.trace - (P*B).trace at bk
  change (P*A).trace ≤ (R*A).trace
  rw [hr, trace_add, trace_smul, smul_eq_mul, h.frame.size]
  linarith

theorem read_spec (hr : r < Fintype.card ι) (hS : S.PosSemidef) :
    Leading S (update hr S).read r := by
  let σ : ι ≃ Fin (Fintype.card ι) := (Fintype.equivOfCardEq (Fintype.card_fin _)).symm
  let h := hS.isHermitian
  have hn : ∀ j, 0 ≤ h.eigenvalues₀ j := by
    intro j
    obtain ⟨i, rfl⟩ := σ.surjective j
    exact hS.eigenvalues_nonneg i
  have heq : S = rot h.eigenvectorUnitary (fun i => h.eigenvalues₀ (σ i)) := by
    simpa only [rot, IsHermitian.eigenvalues, Function.comp_def, RCLike.ofReal_real_eq_id,
      id_eq, σ] using h.spectral_theorem
  have h' := top_read ⟨r, hr⟩ σ h.eigenvectorUnitary h.eigenvalues₀ h.eigenvalues₀_antitone hn
  rw [← heq] at h'
  simpa only [update, dite_eq_left hS] using h'

/-- The sketch and proposal ranks may differ. -/
theorem stream_cut (hℓ : ℓ < Fintype.card ι) (p : ℕ → Mat ι) (hp : ∀ n, Frame (p n) r)
    (n : ℕ) :
    Cut ℓ ((run hℓ p n).keep + p n) (run hℓ p (n+1)).keep
      (run hℓ p (n+1)).read (run hℓ p (n+1)).spent := by
  induction n with
  | zero => exact update_spec hℓ (PosSemidef.zero.add (hp 0).psd)
  | succ n ih => exact update_spec hℓ (ih.psd.add (hp _).psd)

/-- No uncompressed covariance, stochastic assumptions or spectral gap.
All prefixes of the same update have this guarantee. -/
theorem width_one_pass (hℓ : ℓ < Fintype.card ι) (hr : r ≤ ℓ) (p : ℕ → Mat ι)
    (hp : ∀ n, Frame (p n) r) (hP : Frame P r) (T : ℕ) :
    let S := (run hℓ p T).keep
    let U := (update (hr.trans_lt hℓ) S).read
    S.rank ≤ ℓ ∧ Leading S U r ∧
    (T:ℝ)^2 * sq (U-P) ≤ factor ((r:ℝ)/(ℓ+1-r:ℝ)) * sq (∑ n ∈ range T, (p n-P)) := by
  have hh : (run hℓ p T).keep.PosSemidef ∧ (run hℓ p T).keep.rank ≤ ℓ := by
    cases T with
    | zero => simpa only [run, rank_zero] using
        And.intro (PosSemidef.zero (n := ι) (R := ℝ)) (Nat.zero_le ℓ)
    | succ n =>
      have h := stream_cut hℓ p hp n
      exact ⟨h.psd,h.rank⟩
  have acc := pay_prefix p (fun i => (run hℓ p i).keep)
    (fun i => (run hℓ p (i+1)).spent) rfl (fun i => (stream_cut hℓ p hp i).paid) T
  have nn := sum_nonneg (s:=range T) fun i _ => (stream_cut hℓ p hp i).delta
  have lead := read_spec (hr.trans_lt hℓ) hh.1
  have tr : (∑ n ∈ range T, p n).trace = (T:ℝ)*r := by
    rw [Matrix.trace_sum]
    simp [fun i => (hp i).size]
  have hs : 0 < (ℓ+1-r:ℝ) := by
    have h : (r:ℝ) ≤ ℓ := by exact_mod_cast hr
    linarith
  refine ⟨hh.2, lead, ?_⟩
  simpa only [sum_sub_distrib, sum_const, card_range, Nat.cast_smul_eq_nsmul] using
    width hP lead hh.1 nn acc T _ (by positivity) hs (by ring) tr

/-- At width 2r-1 the factor in squared error is at most eight. -/
theorem double_width (hr : 0 < r) (h : ℓ+1 = 2*r) :
    factor ((r:ℝ)/(ℓ+1-r:ℝ)) = 8 := by
  have eq : (ℓ+1:ℝ)=2*r := by exact_mod_cast h
  have pos : 0 < (r:ℝ) := by exact_mod_cast hr
  rw [show (ℓ+1-r:ℝ) = r by linarith, div_self pos.ne']
  norm_num [factor]

end
end SketchLoss.Width

#print axioms SketchLoss.Width.cauchy
#print axioms SketchLoss.Width.lost_terms
#print axioms SketchLoss.Width.added_terms
#print axioms SketchLoss.Width.centered_cap
#print axioms SketchLoss.Width.narrow_charge
#print axioms SketchLoss.Width.sketch_terms
#print axioms SketchLoss.Width.two_prices
#print axioms SketchLoss.Width.interpolate
#print axioms SketchLoss.Width.coeff_sq
#print axioms SketchLoss.Width.width
#print axioms SketchLoss.Width.top_read
#print axioms SketchLoss.Width.read_spec
#print axioms SketchLoss.Width.width_one_pass
#print axioms SketchLoss.Width.double_width
