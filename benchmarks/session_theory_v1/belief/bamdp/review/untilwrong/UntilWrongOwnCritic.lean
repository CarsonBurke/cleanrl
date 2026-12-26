import BamdpOwnCritic

/-!
# A reading of `BamdpOwnCritic`

In short: the equation `Own` holds, and has ONE solution. That solution is, but for a factor `3`, what the best agent loses in `m + 1` more episodes: the horizon is set by the part `(m + 1) cert`, and only when to stop is left to the record. A critic that is wrong by up to a part of `cert` at each record will do; one that is too low by more than `cert` can fail for good.

* `settles`, `own_one`: used again and again, the equation leads from ANY critic to one and the same, at each record; so it has one solution. Finitely many ways, and `cert` finite. (To live by the mean from late on costs nothing in the end: `still` falls and has a sum, so `n` times it goes to `0`: `open_ends`.) Nothing is said on how fast.
* `no_end`: without the part `(m + 1) cert` the critic that says `⊤` solves the equation, and EVERY agent goes by it.
* `own_between`: `ahead (m + 1) 0 ≤ W m ≤ 3 ahead (m + 1) 0`.
* `near_own`: errors of any sign at each record, too low by `a cert` at most and too high by `b cert` at most, and a slack `e` of the agent. With `(1 + e) (3 a + b) + s ≤ 1` the agent is within `3 (3 + b) exp (2 + 3 e) / s * (log₂ N + 3)` of any other. With `a = b = 0`, `s = 1` this is `own_near` for an agent with a slack.
* `short_stays`, `short_fails`: the one critic less `κ cert` at every record, `κ > 1`: in every `dare` that starts from `z ≥ 1/2`, with little noise, each agent that goes by it stays for ever, and loses in the end more than any power of the log times what another does.

Not here: errors between `cert / 3` and `cert`; whether the log is needed (computed only, in a model without chance); infinitely many ways.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory Filter
open scoped ENNReal NNReal Topology
namespace Bamdp
namespace OwnCritic
namespace Checks
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine

/-! ### How many solutions -/

section One
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {V W : ℕ → H → ℝ≥0∞} {act : ℕ → H → U}

variable (B M top) in
/-- The equation used `n` times on any critic `X`. -/
noncomputable def use (X : ℕ → H → ℝ≥0∞) : ℕ → ℕ → H → ℝ≥0∞
  | 0 => X
  | n + 1 => fun m h => min ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top (use X n) m h u)

open Classical in
variable (B M top) in
/-- What isn't known `n` episodes on, in the mean, where the agent of `V` hasn't yet come to a record at which `V` is living by the mean. -/
noncomputable def still (V : ℕ → H → ℝ≥0∞) (act : ℕ → H → U) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, h => cert B M top h
  | n + 1, m, h => if V m h = (m + 1 : ℕ) * cert B M top h then 0 else next B M (still V act n (m + 1)) h (act m h)

lemma still_meas (hc : Measurable (cert B M top)) (hV : ∀ m, Measurable (V m)) (ha : ∀ m, Measurable (act m)) (n) : ∀ m, Measurable (still B M top V act n m) := by
  classical
  induction n with
  | zero => exact fun _ => hc
  | succ n ih => exact fun m => Measurable.ite (measurableSet_eq_fun (hV m) (hc.const_mul _)) measurable_const (next_meas_by (ih (m + 1)) (ha m))

/-- Where `V` isn't living by the mean, it is what its agent does. -/
lemma goes_on (hO : Own B M top V) (hf : Follows B M top V 0 act) {m h} (g : V m h ≠ (m + 1 : ℕ) * cert B M top h) : V m h = now B M top V m h (act m h) := by
  have h1 : V m h = ⨅ u, now B M top V m h u := by
    rcases min_choice ((m + 1 : ℕ) * cert B M top h) (⨅ u, now B M top V m h u) with e | e
    · exact absurd ((hO m h).trans e) g
    · exact (hO m h).trans e
  have h2 := hf m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul] at h2
  exact h1.trans (le_antisymm (iInf_le _ _) h2)

/-- No critic says more, once the equation has been used on it, than a solution and what is still open then. -/
lemma use_le (hO : Own B M top V) (hV : ∀ m, Measurable (V m)) (hf : Follows B M top V 0 act) (X) (n) : ∀ m h, use B M top X (n + 1) m h ≤ V m h + (m + n + 1 : ℕ) * still B M top V act n m h := by
  classical
  induction n with
  | zero => exact fun m h => (min_le_left _ _).trans le_add_self
  | succ n ih =>
    intro m h
    by_cases g : V m h = (m + 1 : ℕ) * cert B M top h
    · exact (min_le_left _ _).trans (g.ge.trans le_self_add)
    · refine (min_le_right _ _).trans ((iInf_le _ (act m h)).trans ?_)
      rw [still, ite_eq_right g, goes_on hO hf g, now, now, add_assoc]
      refine add_le_add le_rfl ((next_mono B M (ih (m + 1)) h _).trans (le_of_eq ?_))
      rw [next_add B M (hV _), next_mul B M (ENNReal.natCast_ne_top _), show m + 1 + n + 1 = m + (n + 1) + 1 by ring]

lemma still_sum (hY : 0 < Y) (hO : Own B M top V) (hf : Follows B M top V 0 act) (hs : ∀ n m, Measurable (still B M top V act n m)) (n) : ∀ m h, ∑ j ∈ range n, still B M top V act j m h ≤ V m h := by
  classical
  induction n with
  | zero => simp
  | succ n ih =>
    intro m h
    rw [sum_range_succ']
    by_cases g : V m h = (m + 1 : ℕ) * cert B M top h
    · simp only [still, ite_eq_left g, sum_const_zero, zero_add]
      rw [g]; exact le_mul_of_one_le_left' (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))
    · simp only [still, ite_eq_right g]
      rw [← next_sum B M _ (fun j => hs j (m + 1)) hY, goes_on hO hf g, now, add_comm]
      exact add_le_add (iInf_le _ _) (next_mono B M (ih (m + 1)) h _)

lemma still_down (hY : 0 < Y) (ht : Measurable top) (n) : ∀ m h, still B M top V act (n + 1) m h ≤ still B M top V act n m h := by
  classical
  induction n with
  | zero => intro m h; simp only [still]; split_ifs; exacts [zero_le, cert_next hY ht h _]
  | succ n ih => intro m h; rw [still, still]; split_ifs; exacts [le_rfl, next_mono B M (ih (m + 1)) h _]

/-- **Living by the mean from late on costs nothing in the end.** What falls and has a sum falls faster than `1 / n`. -/
lemma open_ends {f : ℕ → ℝ≥0∞} (down : Antitone f) (hf : ∑' n, f n ≠ ⊤) (m : ℕ) {ε : ℝ≥0∞} (hε : ε ≠ 0) : ∃ n₀, ∀ n ≥ n₀, (m + n + 1 : ℕ) * f n ≤ ε := by
  have h1 := ENNReal.tendsto_sum_nat_add f hf
  have e0 : 0 < ε / 4 := ENNReal.div_pos hε (by norm_num)
  obtain ⟨a, ha⟩ := eventually_atTop.1 (h1.eventually_lt_const e0)
  refine ⟨2 * (a + m + 1), fun n hn => ?_⟩
  set k := n / 2 with hk
  have h2 : (k : ℝ≥0∞) * f n ≤ ε / 4 := by
    calc _ = ∑ i ∈ range k, f n := by simp
      _ ≤ ∑ i ∈ range k, f (i + k) := sum_le_sum fun i hi => down (by have := mem_range.1 hi; omega)
      _ ≤ ∑' i, f (i + k) := sum_le_tsum _
      _ ≤ _ := (ha k (by omega)).le
  calc _ ≤ ((4 * k : ℕ) : ℝ≥0∞) * f n := by gcongr; omega
    _ = 4 * (k * f n) := by push_cast; ring
    _ ≤ 4 * (ε / 4) := by gcongr
    _ = ε := ENNReal.mul_div_cancel (by norm_num) (by norm_num)

/-- **Used again and again, the equation leads from any critic to one and the same**: whatever `X` says at first, at each record. -/
theorem settles [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) :
    ∃ V, Own B M top V ∧ (∀ m, Measurable (V m)) ∧ (∀ m, Flat M (V m)) ∧ ∀ X m h, Tendsto (fun n => use B M top X n m h) atTop (𝓝 (V m h)) := by
  obtain ⟨V, hO, hV, eV⟩ := own_is (B := B) (M := M) (top := top) ht
  obtain ⟨act, ha, hf⟩ := goes_by (B := B) (M := M) (top := top) ht hV
  have hc : Measurable (cert B M top) := cert_meas_of ht
  have hs := fun n => still_meas (B := B) (M := M) hc hV ha n
  refine ⟨V, hO, hV, fun m h h' s => by rw [eV]; exact iSup_congr fun d => used_flat d m h h' s, fun X m h => ?_⟩
  have low : ∀ d m h, used B M top d m h ≤ use B M top X d m h := fun d => by
    induction d with
    | zero => exact fun _ _ => zero_le
    | succ d ih => exact fun m h => min_le_min le_rfl (iInf_mono fun u => add_le_add le_rfl (next_mono B M (ih (m + 1)) h u))
  have Vt : V m h ≠ ⊤ := ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (fin h)) ((hO m h).trans_le (min_le_left _ _))
  have t1 : Tendsto (fun d => used B M top d m h) atTop (𝓝 (V m h)) := by rw [eV]; exact tendsto_atTop_iSup fun d d' hd => used_mono m hd h
  have ts : ∑' n, still B M top V act n m h ≠ ⊤ := ne_top_of_le_ne_top Vt (ENNReal.tsum_le_of_sum_range_le fun n => still_sum hY hO hf hs n m h)
  have t2 : Tendsto (fun n : ℕ => (m + n + 1 : ℕ) * still B M top V act n m h) atTop (𝓝 0) := by
    refine ENNReal.tendsto_nhds_zero.2 fun ε hε => eventually_atTop.2 ?_
    exact open_ends (antitone_nat_of_succ_le fun n => still_down hY ht n m h) ts m hε.ne'
  have t3 := t2.const_add (V m h)
  rw [add_zero] at t3
  exact (tendsto_add_atTop_iff_nat 1).1 (tendsto_of_tendsto_of_tendsto_of_le_of_le ((tendsto_add_atTop_iff_nat 1).2 t1) t3 (fun n => low (n + 1) m h) fun n => use_le hO hV hf X n m h)

lemma use_own (hO : Own B M top W) (n) : use B M top W n = W := by
  induction n with
  | zero => rfl
  | succ n ih => funext m h; rw [use, ih]; exact (hO m h).symm

/-- **The equation has one solution**, not more. -/
theorem own_one [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (fin : ∀ h, cert B M top h ≠ ⊤) (hO : Own B M top W) (hO' : Own B M top V) : W = V := by
  obtain ⟨Z, -, -, -, hZ⟩ := settles (B := B) (M := M) (top := top) hY ht fin
  funext m h
  have h1 := hZ W m h
  have h2 := hZ V m h
  simp only [use_own hO, use_own hO', tendsto_const_nhds_iff] at h1 h2
  exact h1.trans h2.symm

/-- **Without living by the mean as an end the equation says nothing**: the critic that says all is lost solves it, and every agent goes by that. -/
theorem no_end (hY : 0 < Y) : (∀ m h, (⊤ : ℝ≥0∞) = ⨅ u, now B M top (fun _ _ => ⊤) m h u) ∧ ∀ act : ℕ → H → U, Follows B M top (fun _ _ => ⊤) 0 act := by
  have e : ∀ m h u, now B M top (fun _ _ => ⊤) m h u = ⊤ := fun m h u => by rw [now, next_const B M hY, add_top]
  refine ⟨fun m h => by simp [e], fun act m h => ?_⟩
  simp [e]

/-! ### What it says -/

lemma own_least (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (n) : ∀ m, n ≤ m + 1 → ∀ h, ahead B M top n 0 h ≤ W m h := by
  induction n with
  | zero => intro m _ h; rw [ahead_none]; exact zero_le
  | succ n ih =>
    intro m hn h
    rw [hO m h]
    refine le_min ?_ (iInf_mono fun u => add_le_add le_rfl (next_mono B M (ih (m + 1) (by omega)) h u))
    refine (ahead_far hY ht 0 (n + 1) ENNReal.zero_ne_top h |> fun k => (by rwa [zero_add, zero_add] at k : ahead B M top (n + 1) 0 h ≤ (n + 1 : ℕ) * cert B M top h)).trans ?_
    gcongr

/-- **The own critic is what the best agent loses in `m + 1` more episodes**, but for a factor `3`. -/
theorem own_between (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (m h) : ahead B M top (m + 1) 0 h ≤ W m h ∧ W m h ≤ 3 * ahead B M top (m + 1) 0 h := by
  refine ⟨own_least hY ht hO (m + 1) m le_rfl h, ?_⟩
  have := own_sees hY ht hO m m le_rfl h
  rwa [zero_mul, add_zero] at this

/-! ### Errors at every record, of any sign -/

/-- **The own critic with errors**: at each record too low by `a` times what isn't known there at most, or too high by `b` times, as may be. -/
theorem near_own (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top W) (hc : Measurable (cert B M top)) (fin : ∀ h, cert B M top h ≠ ⊤) (hA : ∀ d, Measurable (ahead B M top d 0)) {a b e s : ℝ≥0}
    (low : ∀ m h, W m h ≤ V m h + a * cert B M top h) (high : ∀ m h, V m h ≤ W m h + b * cert B M top h) (s0 : 0 < s) (h1 : (1 + e) * (3 * a + b) + s ≤ 1)
    (ha : ∀ m, Measurable (act m)) (hf : Follows B M top V e act) {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 3 * (ENNReal.ofReal (Real.exp (2 + e + 2 * e : ℝ≥0)) * (3 + b) * (s : ℝ≥0∞)⁻¹) * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have hs : Sound B M top V 2 (3 * a + b) := fun m h => by
    have h2 := own_sound hY ht hO m h
    rw [ENNReal.coe_zero, zero_mul, add_zero] at h2
    set i := ((m + 1 : ℕ) : ℝ≥0∞)⁻¹
    have i1 : i ≤ 1 := part_le m
    set c := cert B M top h with hcd
    calc _ ≤ ⨅ u, (now B M top W m h u + b * c) := iInf_mono fun u => by
          rw [now, now, add_assoc]
          refine add_le_add le_rfl ((next_mono B M (fun h => (high (m + 1) h).trans_eq (add_comm _ _)) h u).trans ?_)
          rw [next_add B M (hc.const_mul _), next_mul B M ENNReal.coe_ne_top, add_comm]
          exact add_le_add le_rfl (mul_le_mul_right (cert_next hY ht h u) _)
      _ = (⨅ u, now B M top W m h u) + b * c := ENNReal.iInf_add.symm
      _ ≤ (1 + (2 : ℝ≥0) * i) * (V m h + a * c) + b * c := by gcongr; exact h2.trans (mul_le_mul_right (low m h) _)
      _ = (1 + (2 : ℝ≥0) * i) * V m h + ((1 + (2 : ℝ≥0) * i) * a * c + b * c) := by ring
      _ ≤ (1 + (2 : ℝ≥0) * i) * V m h + ((1 + (2 : ℝ≥0) * 1) * a * c + b * c) := by gcongr
      _ = _ := by push_cast; ring
  refine near_by_critic hY ht hA ha (δ := 0) (by finiteness) (le_add_right (by norm_num)) s0 ?_ (by simp) (falls fin hf hs h1) hN (fun m _ h => ?_) hσ' h
  · exact le_trans le_add_self h1
  · rw [zero_mul, add_zero, add_mul]
    refine (high m h).trans (add_le_add (own_between hY ht hO m h).2 (mul_le_mul_right ?_ _))
    rw [← ahead_one (B := B) (M := M) (top := top) hY h]; exact ahead_grow (by omega) h
end One

/-! ### Too low by more than what isn't known -/

section Short
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool} {z : ℝ}

/-- **A critic too low by more than `cert` never goes**, whatever going seems to lose, if the noise is small. -/
lemma short_stays (hY : 0 < Y) (hz : 0 < z) {W : ℕ → H → ℝ≥0∞} (hO : Own dare M better W) (hW : ∀ m, Measurable (W m)) (flat : ∀ m, Flat M (W m)) (later : ∀ m h a, next dare M (W m) h a ≤ W m h)
    (grows : ∀ m h, W (m + 1) h ≤ W m h + cert dare M better h) {κ : ℝ≥0} (hf : Follows dare M better (fun m h => W m h - κ * cert dare M better h) 0 act)
    (hN : slight z + (1 + κ) * ENNReal.ofReal Y < κ * slight z) (m : ℕ) (h : H) (f : Far M z h) : act m h = false := by
  by_contra g
  rw [Bool.not_eq_false] at g
  have h0 := hf m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, g] at h0
  have hc : Measurable (cert dare M better) := cert_meas_of better_meas
  set G := next dare M (W (m + 1)) h true with hG
  set G' := next dare M (fun h => W (m + 1) h - κ * cert dare M better h) h true with hG'
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f)
  have Gt : G ≠ ⊤ := by
    refine ne_top_of_le_ne_top (b := (m + 1 + 1 : ℕ) * cert dare M better h) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (by rw [far_cert hY hz.le f]; exact ct)) ?_
    exact (later _ _ _).trans ((hO _ _).trans_le (min_le_left _ _))
  have Gt' : G' ≠ ⊤ := ne_top_of_le_ne_top Gt (next_mono dare M (fun h => tsub_le_self) h true)
  have cY : next dare M (cert dare M better) h true ≤ ENNReal.ofReal Y := by
    refine (next_goes dare M (g := fun _ => ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const dare M hY _ _ _).le
    cases o; exact went_cert hY g
  have h2 : W (m + 1) h ≤ slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y) := by
    refine ((hO _ _).trans_le (min_le_right _ _)).trans ((iInf_le _ true).trans ?_)
    rw [now, far_go hY hz.le f]
    refine add_le_add le_rfl ((next_mono dare M (grows (m + 1)) h true).trans ?_)
    rw [next_add dare M (hW _)]
    exact add_le_add le_rfl cY
  have h3 : G ≤ κ * ENNReal.ofReal Y + G' := by
    refine (next_mono dare M (g := fun h => κ * cert dare M better h + (W (m + 1) h - κ * cert dare M better h)) (fun h => le_add_tsub) h true).trans ?_
    rw [next_add dare M (hc.const_mul _), next_mul dare M ENNReal.coe_ne_top]
    exact add_le_add (mul_le_mul_right cY _) le_rfl
  have h4 : now dare M better (fun m h => W m h - κ * cert dare M better h) m h false = slight z + (W (m + 1) h - κ * slight z) := by
    rw [now, far_stay f, next_stay M hY (c := W (m + 1) h - κ * slight z) fun h' s => by rw [← flat (m + 1) h h' s, ← cert_flat h h' s, far_cert hY hz.le f]]
  have h5 : slight z + (ENNReal.ofReal z + G') ≤ slight z + (W (m + 1) h - κ * slight z) := by
    calc _ = now dare M better (fun m h => W m h - κ * cert dare M better h) m h true := by rw [now, far_go hY hz.le f, add_assoc]
      _ ≤ _ := h0.trans (iInf_le _ false)
      _ = _ := h4
  have h6 := (ENNReal.add_le_add_iff_left ct).1 h5
  have h7 : κ * slight z ≤ W (m + 1) h := by
    by_contra k
    rw [tsub_eq_zero_of_le (not_le.1 k).le] at h6
    exact absurd (le_self_add.trans h6) (not_le.2 (ENNReal.ofReal_pos.2 hz))
  have h8 := add_le_of_le_tsub_right_of_le h7 h6
  have h9 : (ENNReal.ofReal z + G') + κ * slight z ≤ (ENNReal.ofReal z + G') + (slight z + (1 + κ) * ENNReal.ofReal Y) := by
    refine h8.trans (h2.trans ?_)
    calc _ ≤ slight z + ENNReal.ofReal z + (κ * ENNReal.ofReal Y + G' + ENNReal.ofReal Y) := by gcongr
      _ = _ := by ring
  exact absurd ((ENNReal.add_le_add_iff_left (by finiteness)).1 h9) (not_le.2 hN)

/-- Who stays for ever loses in the end more than any power of the log times what another does. -/
lemma staying (hY : 0 < Y) (Y1 : Y ≤ 1) (hz : 1 / 2 ≤ z) (ha : ∀ m, Measurable (act m)) (hs : ∀ m h, Far M z h → act m h = false) {h : H} (f : Far M z h) {K : ℝ} (hK : 0 ≤ K) (p : ℕ) :
    ∃ (N : ℕ) (σ' : ℕ → H → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
      ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, M.bel h w * dare.lose M better σ' N w h < ∫⁻ w, M.bel h w * dare.lose M better (run act N) N w h := by
  have z0 : 0 ≤ z := by linarith
  have c1 : slight z ≤ 1 := (slight_le f).trans (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.exp_le_one_iff.2 (by linarith)))
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top c1
  have cp := ENNReal.toReal_pos (slight_pos z).ne' ct
  set c := (slight z).toReal with hc
  have ec : slight z = ENNReal.ofReal c := (ENNReal.ofReal_toReal ct).symm
  obtain ⟨t, tp, ht⟩ := beats_logs (a := c / ((K + 1) * 3 ^ p * (2 * (z + 2)))) (by positivity) p
  have t0' : (0 : ℝ) < t := by exact_mod_cast tp
  have t1' : (1 : ℝ) ≤ t := by exact_mod_cast tp
  refine ⟨t ^ 3, run (bold M (t ^ 2)) (t ^ 3), pow_pos tp 3, fun n => bold_meas _ _, ?_⟩
  rw [lost_is hY better_meas (fun m => bold_meas _ m) _ _ le_rfl, lost_is hY better_meas ha _ _ le_rfl, Nat.sub_self, stay_loses hY _ 0 _ f fun m _ _ h f => hs m h f]
  have h1 : lost dare M better (bold M (t ^ 2)) (t ^ 3) 0 h ≤ ENNReal.ofReal (t ^ 2 * (z + 2)) := by
    have e : t ^ 3 = t ^ 2 + (t ^ 3 - t ^ 2) := (Nat.add_sub_cancel' (Nat.pow_le_pow_right tp (by norm_num))).symm
    rw [e]
    refine (bold_before hY (s := Y / t) (by positivity) _ _ 0 (zero_add _) h ?_).trans ?_
    · rw [f.1]
      have : 1 / (Y / (t : ℝ)) ^ 2 = (t : ℝ) ^ 2 * (Y ^ 2)⁻¹ := by field_simp
      rw [this]; push_cast; simp
    · rw [far_go hY z0 f]
      have h2 : ((t ^ 3 - t ^ 2 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (Y / t) ≤ (t ^ 2 : ℕ) := by
        rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
        refine ENNReal.ofReal_le_ofReal ?_
        calc _ ≤ ((t ^ 3 : ℕ) : ℝ) * (1 / t) := by gcongr; exact Nat.sub_le _ _
          _ = _ := by push_cast; field_simp
      calc _ ≤ ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z) + (t ^ 2 : ℕ) := by gcongr
        _ = ((t ^ 2 : ℕ) : ℝ≥0∞) * (1 + ENNReal.ofReal z + 1) := by ring
        _ = _ := by rw [← ENNReal.ofReal_natCast, show z + 2 = 1 + z + 1 by ring, ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_add one_pos.le z0, ENNReal.ofReal_one]; push_cast; rfl
  refine (mul_le_mul_right h1 _).trans_lt ?_
  have l0 : 0 ≤ Real.log t := Real.log_natCast_nonneg t
  have l3 : Real.log ((t ^ 3 : ℕ) : ℝ) = 3 * Real.log t := by push_cast; rw [Real.log_pow]; norm_num
  rw [ec, ← ENNReal.ofReal_natCast, l3, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_lt_ofReal_iff (by positivity)]
  have h2 : (1 + 3 * Real.log t) ^ p ≤ 3 ^ p * (1 + Real.log t) ^ p := by rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) (by linarith) p
  have h3 : (1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2))) ≤ c * t := by
    calc _ ≤ c / ((K + 1) * 3 ^ p * (2 * (z + 2))) * t * ((K + 1) * 3 ^ p * (2 * (z + 2))) := by gcongr
      _ = _ := by field_simp
  set Q := 3 ^ p * (1 + Real.log t) ^ p * (z + 2) with hQ
  have Q0 : 0 < Q := by positivity
  calc _ ≤ K * (3 ^ p * (1 + Real.log t) ^ p) * (t ^ 2 * (z + 2)) := by gcongr
    _ = t ^ 2 * (K * Q) := by rw [hQ]; ring
    _ < t ^ 2 * ((K + 1) * Q * 2) := mul_lt_mul_of_pos_left (by linarith [mul_nonneg hK Q0.le]) (by positivity)
    _ = t ^ 2 * ((1 + Real.log t) ^ p * ((K + 1) * 3 ^ p * (2 * (z + 2)))) := by rw [hQ]; ring
    _ ≤ t ^ 2 * (c * t) := by gcongr
    _ = _ := by push_cast; ring

/-- **Too low by `κ > 1` times what isn't known, at every record: it never goes.** In every `dare` that starts from `z ≥ 1/2`, with little noise. -/
theorem short_fails {κ : ℝ≥0} (hκ : 1 < κ) (hz : 1 / 2 ≤ z) : ∃ Y₀ : ℝ, 0 < Y₀ ∧ ∀ (Y : ℝ) (hY : 0 < Y), Y ≤ Y₀ → ∀ W, Own dare (plain hY) better W →
    (∃ act, (∀ m, Measurable (act m)) ∧ Follows dare (plain hY) better (fun m h => W m h - κ * cert dare (plain hY) better h) 0 act) ∧ (∃ h, Far (plain hY) z h) ∧
    ∀ act, (∀ m, Measurable (act m)) → Follows dare (plain hY) better (fun m h => W m h - κ * cert dare (plain hY) better h) 0 act → ∀ h, Far (plain hY) z h → ∀ K : ℝ, 0 ≤ K → ∀ p : ℕ,
      ∃ (N : ℕ) (σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
        ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  have z0 : 0 < z := by linarith
  have ex : ∀ {Y : ℝ} (hY : 0 < Y), Far (plain hY) z (⟨1, PosDef.one⟩, fun _ => -z) := fun hY => ⟨rfl, rfl⟩
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le (ex one_pos))
  have cp := ENNReal.toReal_pos (slight_pos z).ne' ct
  set c := (slight z).toReal with hc
  have ec : slight z = ENNReal.ofReal c := (ENNReal.ofReal_toReal ct).symm
  have k1 : (1 : ℝ) < κ := by exact_mod_cast hκ
  have k0 : (0 : ℝ) < κ := by linarith
  refine ⟨min 1 ((κ - 1) * c / (2 * (1 + κ))), lt_min one_pos (div_pos (mul_pos (by linarith) cp) (by positivity)), fun Y hY hY0 W hO => ?_⟩
  have fin : ∀ h, cert dare (plain hY) better h ≠ ⊤ := fun h => by
    refine ne_top_of_le_ne_top ENNReal.ofReal_ne_top ((iInf_le _ _).trans (near_mean hY h (s := |(plain hY).C h () ()| + 1) (by positivity) ?_))
    nlinarith [le_abs_self ((plain hY).C h () ()), abs_nonneg ((plain hY).C h () ())]
  obtain ⟨V, hV, mV, later, grows, -⟩ := least_own (B := dare) (M := plain hY) hY better_meas
  obtain ⟨V', hV', -, flat, -⟩ := settles (B := dare) (M := plain hY) (top := better) hY better_meas fin
  obtain rfl := own_one hY better_meas fin hO hV
  obtain rfl := own_one hY better_meas fin hO hV'
  have hc' : Measurable (cert dare (plain hY) better) := cert_meas_of better_meas
  have key : slight z + (1 + κ) * ENNReal.ofReal Y < κ * slight z := by
    have e : (1 : ℝ≥0∞) + κ = ENNReal.ofReal (1 + κ) := by rw [ENNReal.ofReal_add zero_le_one k0.le, ENNReal.ofReal_one, ENNReal.ofReal_coe_nnreal]
    rw [ec, e, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add cp.le (by positivity), ← ENNReal.ofReal_coe_nnreal (p := κ), ← ENNReal.ofReal_mul k0.le, ENNReal.ofReal_lt_ofReal_iff (by positivity)]
    have := (le_div_iff₀ (by positivity)).1 (hY0.trans (min_le_right _ _))
    have : 0 < (κ - 1) * c := mul_pos (by linarith) cp
    linarith
  exact ⟨goes_by better_meas fun m => (mV m).sub (hc'.const_mul _), ⟨_, ex hY⟩, fun act ha hf h f K hK p =>
    staying hY (hY0.trans (min_le_left _ _)) hz ha (fun m h f => short_stays hY z0 hO mV flat later grows hf key m h f) f hK p⟩
end Short
end Checks
end OwnCritic
end Bamdp

#print axioms Bamdp.OwnCritic.Checks.settles
#print axioms Bamdp.OwnCritic.Checks.own_one
#print axioms Bamdp.OwnCritic.Checks.no_end
#print axioms Bamdp.OwnCritic.Checks.own_between
#print axioms Bamdp.OwnCritic.Checks.near_own
#print axioms Bamdp.OwnCritic.Checks.short_stays
#print axioms Bamdp.OwnCritic.Checks.short_fails
