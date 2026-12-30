import Mathlib.Tactic
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.Spectrum

/-!
# Compressing a stream of projectors

At a write, add a rank-r proposed projector to the retained sum.
Subtract the next eigenvalue from all eigenvalues and floor at zero.
AveragedDirections.md §3 uses this for its second frame. All estimates
here are deterministic on the actual sequence of proposals.
-/

namespace SketchLoss
open Matrix Finset
open scoped MatrixOrder
noncomputable section

abbrev Mat (ι : Type*) := Matrix ι ι ℝ

variable {ι : Type*} [Fintype ι]
variable {r : ℕ} {P R A S D : Mat ι} {δ : ℝ}

structure Frame (P : Mat ι) (r : ℕ) : Prop where
  herm : P.IsHermitian
  idem : P * P = P
  size : P.trace = r

def sq (A : Mat ι) := (Aᴴ * A).trace
def outside (P A : Mat ι) := A.trace - (P * A).trace

theorem sq_nn (A : Mat ι) : 0 ≤ sq A :=
  (posSemidef_conjTranspose_mul_self A).trace_nonneg

theorem Frame.psd (hP : Frame P r) : P.PosSemidef := by
  simpa only [hP.herm.eq, hP.idem] using posSemidef_conjTranspose_mul_self P

variable [DecidableEq ι]

theorem Frame.complement (hP : Frame P r) : (1 - P).PosSemidef := by
  have hx : (1-P)ᴴ * (1-P) = 1-P := by
    rw [conjTranspose_sub, conjTranspose_one, hP.herm.eq,
      sub_mul, one_mul, mul_sub, mul_one, hP.idem, sub_self, sub_zero]
  exact hx ▸ posSemidef_conjTranspose_mul_self (1-P)

theorem tr_pos (hA : A.PosSemidef) (hS : S.PosSemidef) :
    0 ≤ (A * S).trace := by
  have h := (hS.mul_mul_conjTranspose_same (CFC.sqrt A)).trace_nonneg
  have h' := (nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg A)).isHermitian.eq
  rwa [h', trace_mul_cycle, CFC.sqrt_mul_sqrt_self A hA.nonneg] at h

theorem Frame.outside_nn (hP : Frame P r) (hA : A.PosSemidef) :
    0 ≤ outside P A := by
  simpa only [sub_mul, one_mul, trace_sub, outside] using tr_pos hP.complement hA

omit [DecidableEq ι] in
theorem Frame.distance (hP : Frame P r) (hR : Frame R r) :
    sq (R-P) = 2 * outside P R := by
  unfold sq outside
  rw [conjTranspose_sub, hR.herm.eq, hP.herm.eq, sub_mul, mul_sub, mul_sub,
      hP.idem, hR.idem, trace_sub, trace_sub, trace_sub, trace_mul_comm R P, hR.size, hP.size]
  ring

/-- Conditions on the discarded part of one write. -/
structure Paid (r : ℕ) (D : Mat ι) (δ : ℝ) : Prop where
  nonneg : D.PosSemidef
  cap : (δ • (1 : Mat ι) - D).PosSemidef
  tr : ((r:ℝ)+1) * δ ≤ D.trace

/-- A comparator can shelter at most r copies of the lost eigenvalue. -/
theorem Paid.cost (hD : Paid r D δ) (hP : Frame P r) :
    δ ≤ outside P D := by
  have h := tr_pos hP.psd hD.cap
  rw [mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, hP.size, smul_eq_mul] at h
  unfold outside
  nlinarith [hD.tr]

theorem Paid.zero (r : ℕ) : Paid r (0 : Mat ι) 0 := by
  constructor
  · exact PosSemidef.zero
  · simp [PosSemidef.zero]
  · simp

theorem Paid.add {E : Mat ι} {ε : ℝ} (hD : Paid r D δ) (hE : Paid r E ε) :
    Paid r (D+E) (δ+ε) := by
  refine ⟨hD.nonneg.add hE.nonneg, ?_, ?_⟩
  · rw [add_smul]
    convert hD.cap.add hE.cap using 1
    abel
  · rw [mul_add, trace_add]
    exact add_le_add hD.tr hE.tr

section Spectrum

variable (U : unitary (Mat ι)) (d e : ι → ℝ)

def rot (U : unitary (Mat ι)) (d : ι → ℝ) : Mat ι :=
  Unitary.conjStarAlgAut ℝ (Mat ι) U (diagonal d)

theorem rot_psd (hd : ∀ i, 0 ≤ d i) : (rot U d).PosSemidef := by
  unfold rot
  rw [Unitary.conjStarAlgAut_apply]
  exact (posSemidef_diagonal_iff.mpr hd).mul_mul_conjTranspose_same _

theorem rot_mul : rot U d * rot U e = rot U (fun i => d i * e i) := by
  unfold rot
  rw [← map_mul, diagonal_mul_diagonal]

theorem rot_sub : rot U d - rot U e = rot U (fun i => d i - e i) := by
  unfold rot
  rw [← map_sub, diagonal_sub]

theorem rot_const (t : ℝ) : rot U (fun _ => t) = t • (1 : Mat ι) := by
  have h : diagonal (fun _ : ι => t) = t • (1 : Mat ι) := by
    simpa only [Pi.smul_def, smul_eq_mul, mul_one, diagonal_one] using
      diagonal_smul t (fun _ : ι => (1 : ℝ))
  unfold rot
  rw [h, map_smul, map_one]

theorem rot_tr : (rot U d).trace = ∑ i, d i := by
  unfold rot
  rw [Unitary.conjStarAlgAut_apply, trace_mul_cycle, Unitary.coe_star_mul_self, one_mul,
      trace_diagonal]

theorem rot_rank : (rot U d).rank ≤ Fintype.card {i // d i ≠ 0} := by
  classical
  unfold rot
  rw [Unitary.conjStarAlgAut_apply, ← rank_diagonal]
  exact (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)

end Spectrum

/-- One output of the spectral update, including a read of the same size.
When some retained eigenvalues vanish, R completes the frame. -/
structure Cut (r : ℕ) (A S R : Mat ι) (δ : ℝ) : Prop where
  delta : 0 ≤ δ
  paid : Paid r (A-S) δ
  psd : S.PosSemidef
  rank : S.rank ≤ r
  frame : Frame R r
  cover : R*S = S

def trim (d δ : ℝ) := max (d-δ) 0

theorem rot_cut {m : ℕ} (j : Fin m) (σ : ι ≃ Fin m)
    (U : unitary (Mat ι)) (d : Fin m → ℝ)
    (hd : Antitone d) (hn : ∀ i, 0 ≤ d i) :
    Cut j.val (rot U (fun i => d (σ i)))
      (rot U (fun i => trim (d (σ i)) (d j)))
      (rot U (fun i => if σ i < j then 1 else 0)) (d j) := by
  classical
  have pos : ∀ i, 0 ≤ d i - trim (d i) (d j) := by
    intro i
    exact sub_nonneg.mpr (max_le (sub_le_self _ (hn j)) (hn i))
  have tail : ∀ i, j ≤ σ i → trim (d (σ i)) (d j) = 0 := by
    intro i h
    exact max_eq_right (sub_nonpos.mpr (hd h))
  have hr : (rot U (fun i => if σ i < j then 1 else 0)).PosSemidef := by
    refine rot_psd _ _ fun i => ?_
    split <;> norm_num
  refine ⟨hn _, ?_, rot_psd _ _ (fun _ => le_max_right _ _), ?_, ⟨hr.isHermitian, ?_, ?_⟩, ?_⟩
  · rw [rot_sub]
    refine ⟨rot_psd _ _ (fun i => pos (σ i)), ?_, ?_⟩
    · rw [← rot_const U (d j), rot_sub]
      refine rot_psd _ _ fun i => ?_
      unfold trim
      linarith [le_max_left (d (σ i) - d j) (0:ℝ)]
    · rw [rot_tr, σ.sum_comp (fun i => d i - trim (d i) (d j))]
      have hsum : (∑ i ∈ Iic j, (d i - trim (d i) (d j))) = (j.val + 1 : ℝ) * d j := by
        calc
          _ = ∑ _i ∈ Iic j, d j := by
            refine sum_congr rfl fun i hi => ?_
            have hh := hd (mem_Iic.mp hi)
            rw [trim, max_eq_left (sub_nonneg.mpr hh)]
            ring
          _ = _ := by simp [Fin.card_Iic]
      rw [← hsum]
      exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => pos i)
  · refine (rot_rank _ _).trans ?_
    let inject : {i // trim (d (σ i)) (d j) ≠ 0} → ↥(Iio j) :=
      fun i => ⟨σ i.1, mem_Iio.mpr (lt_of_not_ge fun h => i.2 (tail i.1 h))⟩
    have hi : Function.Injective inject := by
      intro a b hab
      exact Subtype.ext (σ.injective (congrArg Subtype.val hab))
    simpa only [Fintype.card_coe, Fin.card_Iio] using Fintype.card_le_of_injective _ hi
  · rw [rot_mul]
    congr 1
    funext i
    split <;> simp
  · rw [rot_tr, σ.sum_comp (fun i => if i < j then (1:ℝ) else 0), ← sum_filter]
    have s : univ.filter (fun i => i < j) = Iio j := by ext; simp
    rw [s]
    simp [Fin.card_Iio]
  · rw [rot_mul]
    congr 1
    funext i
    by_cases h : σ i < j
    · simp [h]
    · simp [h, tail i (not_lt.mp h)]

/-- The whole discarded matrix costs at most r+1 times the square of
the comparator's outside mass. The cap is what bounds *all* directions
with no factor depending on the ambient dimension. -/
theorem discarded (hP : Frame P r) (hS : S.PosSemidef)
    (hδ : 0 ≤ δ) (hD : Paid r (A-S) δ) :
    δ ≤ outside P A ∧ sq (A-S) ≤ ((r:ℝ)+1) * outside P A ^ 2 := by
  have cap := hD.cost hP
  unfold outside at cap
  rw [mul_sub, trace_sub, trace_sub] at cap
  have extra := hP.outside_nn hS
  unfold outside at extra
  have h : δ ≤ outside P A := by unfold outside; linarith
  have tr_cap := tr_pos hP.psd hD.cap
  rw [mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, hP.size, smul_eq_mul,
    mul_sub, trace_sub] at tr_cap
  have tr_le : (A-S).trace ≤ ((r:ℝ)+1) * outside P A := by
    rw [trace_sub]
    have hh := mul_le_mul_of_nonneg_left h (Nat.cast_nonneg (α:=ℝ) r)
    unfold outside at hh ⊢
    linarith
  have tr_sq := tr_pos hD.nonneg hD.cap
  rw [mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, smul_eq_mul] at tr_sq
  refine ⟨h, ?_⟩
  rw [sq, hD.nonneg.isHermitian.eq]
  calc
    _ ≤ δ * (A-S).trace := sub_nonneg.mp tr_sq
    _ ≤ outside P A * (((r:ℝ)+1) * outside P A) :=
      mul_le_mul h tr_le hD.nonneg.trace_nonneg (hδ.trans h)
    _ = _ := by ring

omit [DecidableEq ι] in
theorem sq_diff (A B : Mat ι) : sq (A-B) ≤ 2*(sq A+sq B) := by
  have h := sq_nn (A+B)
  unfold sq at h ⊢
  simp only [conjTranspose_add, conjTranspose_sub, add_mul, sub_mul, mul_add,
    mul_sub, trace_add, trace_sub] at h ⊢
  linarith

/-- The retained matrix is supported inside R. Looking orthogonally to R
bounds the error of the actual r-dimensional read. -/
theorem cover_bound (hP : Frame P r) (hR : Frame R r)
    (h : R*S=S) (n : ℝ) :
    n^2 * sq (R-P) ≤ 2 * sq (S - n • P) := by
  let E := S - n • P
  have hm : (1-R)*E = -(n • ((1-R)*P)) := by
    dsimp [E]
    rw [mul_sub, mul_smul_comm, sub_mul, one_mul, h, sub_self, zero_sub]
  have split : sq ((1-R)*E) ≤ sq E := by
    have q : (1-R)ᴴ*(1-R)=(1-R) := by
      rw [conjTranspose_sub, conjTranspose_one, hR.herm.eq, sub_mul, one_mul,
        mul_sub, mul_one, hR.idem, sub_self, sub_zero]
    have p := (hR.psd.conjTranspose_mul_mul_same E).trace_nonneg
    rw [sq, conjTranspose_mul, Matrix.mul_assoc Eᴴ, ← Matrix.mul_assoc (1-R)ᴴ, q,
        sub_mul, one_mul, mul_sub, trace_sub, sq]
    rw [Matrix.mul_assoc] at p
    exact sub_le_self _ p
  have eval : sq ((1-R)*P) = outside P R := by
    rw [sq, conjTranspose_mul, conjTranspose_sub, conjTranspose_one, hR.herm.eq, hP.herm.eq]
    have q : (1-R)*(1-R)=(1-R) := by
      rw [sub_mul, one_mul, mul_sub, mul_one, hR.idem, sub_self, sub_zero]
    rw [Matrix.mul_assoc P, ← Matrix.mul_assoc (1-R), q, sub_mul, one_mul,
        mul_sub, hP.idem, ← Matrix.mul_assoc, trace_sub, trace_mul_cycle, hP.idem]
    unfold outside
    rw [hP.size, hR.size]
  rw [hm, sq, conjTranspose_neg, neg_mul_neg, conjTranspose_smul, star_trivial,
      smul_mul_assoc, mul_smul_comm, trace_smul, trace_smul, smul_eq_mul, smul_eq_mul] at split
  change n * (n * sq ((1-R)*P)) ≤ sq (S - n • P) at split
  rw [eval] at split
  rw [hP.distance hR]
  linarith

theorem sketch_loss (hP : Frame P r) (hR : Frame R r) (h : R*S=S)
    (hS : S.PosSemidef) (hδ : 0 ≤ δ) (hD : Paid r (A-S) δ) (n : ℝ) :
    n^2 * sq (R-P) ≤
      4 * (sq (A - n • P) + ((r:ℝ)+1) * outside P A ^ 2) := by
  have sub := sq_diff (A-n • P) (A-S)
  rw [show A-n • P-(A-S) = S-n • P by abel] at sub
  linarith [(discarded hP hS hδ hD).2, cover_bound hP hR h n]

/-- Accumulate the one-write inequalities along any trajectory.
No future proposals enter a write. -/
theorem pay_prefix (p s : ℕ → Mat ι) (d : ℕ → ℝ) (hs : s 0 = 0)
    (step : ∀ n, Paid r (s n + p n - s (n+1)) (d n)) (T : ℕ) :
    Paid r ((∑ n ∈ range T, p n) - s T) (∑ n ∈ range T, d n) := by
  induction T with
  | zero => simpa [hs] using Paid.zero (ι := ι) r
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    convert ih.add (step n) using 1
    abel

/-- Deterministic bound for all prefixes and any comparison frame.
The signed error is squared *after* adding. The other cost is the
square of the total discarded mass outside the comparison frame. -/
theorem averaged_frame (p s u : ℕ → Mat ι) (d : ℕ → ℝ)
    (hs : s 0 = 0) (hp : ∀ n, Frame (p n) r)
    (step : ∀ n, Cut r (s n + p n) (s (n+1)) (u (n+1)) (d n))
    (hP : Frame P r) (T : ℕ) (ht : 0 < T) :
    (T:ℝ)^2 * sq (u T - P) ≤
      4 * sq (∑ n ∈ range T, (p n - P)) +
      ((r:ℝ)+1) * (∑ n ∈ range T, sq (p n - P))^2 := by
  have acc := pay_prefix p s d hs (fun n => (step n).paid) T
  have nn := sum_nonneg (s:=range T) fun i _ => (step i).delta
  have ht' : Frame (u T) r ∧ u T * s T = s T ∧ (s T).PosSemidef := by
    cases T with
    | zero => omega
    | succ k => exact ⟨(step k).frame, (step k).cover, (step k).psd⟩
  have outside_sum : ∑ i ∈ range T, sq (p i - P) =
      2 * outside P (∑ i ∈ range T, p i) := by
    simp_rw [fun i => hP.distance (hp i)]
    rw [← mul_sum]
    simp only [outside, Matrix.trace_sum, Finset.mul_sum, sum_sub_distrib]
  have offset : (∑ n ∈ range T, (p n - P)) = (∑ n ∈ range T, p n) - (T:ℝ) • P := by
    rw [sum_sub_distrib, sum_const, card_range, Nat.cast_smul_eq_nsmul]
  rw [offset, outside_sum]
  linarith [sketch_loss hP ht'.1 ht'.2.1 ht'.2.2 nn acc (T:ℝ)]

/-- A fixed update receives only today's positive semidefinite matrix
and may keep an arbitrary choice of basis within a tie. -/
structure Update (ι : Type*) where
  keep : Mat ι
  read : Mat ι
  spent : ℝ

def update (hr : r < Fintype.card ι) (A : Mat ι) : Update ι := by
  classical
  by_cases hA : A.PosSemidef
  · let j : Fin (Fintype.card ι) := ⟨r, hr⟩
    let σ : ι ≃ Fin (Fintype.card ι) := (Fintype.equivOfCardEq (Fintype.card_fin _)).symm
    let U := hA.isHermitian.eigenvectorUnitary
    let d := hA.isHermitian.eigenvalues₀
    exact ⟨rot U (fun i => trim (d (σ i)) (d j)),
      rot U (fun i => if σ i < j then 1 else 0), d j⟩
  · exact ⟨0,0,0⟩

theorem update_spec (hr : r < Fintype.card ι) (hA : A.PosSemidef) :
    Cut r A (update hr A).keep (update hr A).read (update hr A).spent := by
  let σ : ι ≃ Fin (Fintype.card ι) := (Fintype.equivOfCardEq (Fintype.card_fin _)).symm
  let h := hA.isHermitian
  have hn : ∀ j, 0 ≤ h.eigenvalues₀ j := by
    intro j
    obtain ⟨i, rfl⟩ := σ.surjective j
    exact hA.eigenvalues_nonneg i
  have heq : A = rot h.eigenvectorUnitary (fun i => h.eigenvalues₀ (σ i)) := by
    simpa only [rot, IsHermitian.eigenvalues, Function.comp_def, RCLike.ofReal_real_eq_id,
      id_eq, σ] using h.spectral_theorem
  have hh := rot_cut ⟨r, hr⟩ σ h.eigenvectorUnitary h.eigenvalues₀ h.eigenvalues₀_antitone hn
  rw [← heq] at hh
  simpa only [update, dite_eq_left hA] using hh

/-- The update is available for every positive semidefinite input,
including ties, without a generic-position or a gap assumption. -/
theorem cut_exists (hr : r < Fintype.card ι) (hA : A.PosSemidef) :
    ∃ S R δ, Cut r A S R δ :=
  ⟨_, _, _, update_spec hr hA⟩

def run (hr : r < Fintype.card ι) (p : ℕ → Mat ι) : ℕ → Update ι
  | 0 => ⟨0,0,0⟩
  | n+1 => update hr ((run hr p n).keep + p n)

theorem run_cut (hr : r < Fintype.card ι) (p : ℕ → Mat ι) (hp : ∀ n, Frame (p n) r)
    (n : ℕ) :
    Cut r ((run hr p n).keep + p n) (run hr p (n+1)).keep
      (run hr p (n+1)).read (run hr p (n+1)).spent := by
  induction n with
  | zero => exact update_spec hr (PosSemidef.zero.add (hp 0).psd)
  | succ n ih => exact update_spec hr (ih.psd.add (hp _).psd)

/-- In particular the specified recurrence always realizes the bound. -/
theorem one_pass (hr : r < Fintype.card ι) (p : ℕ → Mat ι) (hp : ∀ n, Frame (p n) r)
    (hP : Frame P r) (T : ℕ) (ht : 0 < T) :
    (run hr p T).keep.rank ≤ r ∧
    (T:ℝ)^2 * sq ((run hr p T).read - P) ≤
      4 * sq (∑ n ∈ range T, (p n - P)) +
      ((r:ℝ)+1) * (∑ n ∈ range T, sq (p n - P))^2 := by
  refine ⟨?_, averaged_frame p (fun i => (run hr p i).keep)
    (fun i => (run hr p i).read) (fun i => (run hr p (i+1)).spent)
    rfl hp (run_cut hr p hp) hP T ht⟩
  cases T with
  | zero => omega
  | succ n => exact (run_cut hr p hp n).rank

/-- Removing the uniform attenuation inside P leaves an error whose
Frobenius norm is bounded by outside mass without a factor in r. -/
theorem centered_loss (hP : Frame P r) (hD : Paid r D δ)
    (hδ : 0 ≤ δ) :
    sq (D - δ • P) ≤ outside P D ^ 2 := by
  have h := tr_pos hD.nonneg hD.cap
  rw [mul_sub, mul_smul_comm, mul_one, trace_sub, trace_smul, smul_eq_mul] at h
  have mul := mul_le_mul_of_nonneg_left hD.tr hδ
  rw [sq, conjTranspose_sub, hD.nonneg.isHermitian.eq, conjTranspose_smul, star_trivial]
  simp only [sub_mul, mul_sub, smul_mul_assoc, mul_smul_comm, trace_sub,
    trace_smul, smul_eq_mul, hP.idem, hP.size, hP.herm.eq, trace_mul_comm D P]
  unfold outside
  linarith [sq_nonneg (D.trace - (P*D).trace - δ)]

theorem centered_read (hP : Frame P r) (hR : Frame R r) (h : R*S=S)
    (hS : S.PosSemidef) (hδ : 0 ≤ δ) (hD : Paid r (A-S) δ) (n : ℝ) :
    (n-δ)^2 * sq (R-P) ≤ 4 * (sq (A - n • P) + outside P A ^ 2) := by
  have sub := sq_diff (A-n • P) (A-S-δ • P)
  rw [show A-n • P-(A-S-δ • P) = S-(n-δ) • P by rw [sub_smul]; abel] at sub
  have mono : outside P (A-S) ≤ outside P A := by
    have nn := hP.outside_nn hS
    unfold outside at nn ⊢
    rw [mul_sub, trace_sub, trace_sub]
    linarith
  have e := pow_le_pow_left₀ (hP.outside_nn hD.nonneg) mono 2
  linarith [centered_loss hP hD hδ, cover_bound hP hR h (n-δ)]

/-- Read in units of surviving turns. If cumulative outside mass is
below the number of turns then the denominator is strictly positive. -/
theorem surviving_evidence (hr : r < Fintype.card ι)
    (p : ℕ → Mat ι) (hp : ∀ n, Frame (p n) r)
    (hP : Frame P r) (T : ℕ) (ht : 0 < T) :
    let L := outside P (∑ i ∈ range T, p i)
    let spent := ∑ i ∈ range T, (run hr p (i+1)).spent
    0 ≤ spent ∧ spent ≤ L ∧
    ((T:ℝ)-spent)^2 * sq ((run hr p T).read - P) ≤
      4 * (sq ((∑ i ∈ range T, p i) - (T:ℝ) • P) + L^2) := by
  have ht' : Frame (run hr p T).read r ∧
      (run hr p T).read * (run hr p T).keep = (run hr p T).keep ∧
      (run hr p T).keep.PosSemidef := by
    cases T with
    | zero => omega
    | succ n =>
      have h := run_cut hr p hp n
      exact ⟨h.frame, h.cover, h.psd⟩
  have acc := pay_prefix p (fun i => (run hr p i).keep)
    (fun i => (run hr p (i+1)).spent) rfl (fun i => (run_cut hr p hp i).paid) T
  have nn := sum_nonneg (s:=range T) fun i _ => (run_cut hr p hp i).delta
  exact ⟨nn, (discarded hP ht'.2.2 nn acc).1,
    centered_read hP ht'.1 ht'.2.1 ht'.2.2 nn acc (T:ℝ)⟩

end
end SketchLoss

#print axioms SketchLoss.Frame.distance
#print axioms SketchLoss.Paid.cost
#print axioms SketchLoss.rot_cut
#print axioms SketchLoss.cut_exists
#print axioms SketchLoss.discarded
#print axioms SketchLoss.cover_bound
#print axioms SketchLoss.sketch_loss
#print axioms SketchLoss.pay_prefix
#print axioms SketchLoss.averaged_frame
#print axioms SketchLoss.update_spec
#print axioms SketchLoss.one_pass
#print axioms SketchLoss.centered_loss
#print axioms SketchLoss.centered_read
#print axioms SketchLoss.surviving_evidence
