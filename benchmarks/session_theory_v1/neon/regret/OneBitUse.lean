import Mathlib.Tactic

/-!
# When the same bit must remember the datum and its use

Two fresh independent fair signs arrive. A fixed unknown world says which
one matters. The encoder sees the incoming bit and both signs. Only its
one output bit R survives. A fair index J is then exposed. The signed
outcome Y has conditional mean ρ times the requested sign if J is the
useful index and zero otherwise. The reader earns aY, |a| ≤ 1. The final
update may see (R,J,Y), even if the pay did not reveal Y.

The program may vary with time. All persistent private state is counted in
the bit. In particular, no separate evidence counter survives a question.
The two probabilities p,q below describe the incoming bit under the two
worlds. The common prior on the worlds is fair. A reader told the world can
store the right sign, earning ρ/2 each turn. Its comparator advantage here
is extra knowledge of the world, not a different memory budget.
-/

open Finset

namespace OneBitUse
noncomputable section

/-- Conditional moments of the retained signed bit, for one input bit value. -/
structure Code where
  m : ℝ
  x : ℝ
  y : ℝ
  hm : |m| ≤ 1
  hxy : |x| + |y| ≤ 1
  hmx : |m| + |x| ≤ 1
  hmy : |m| + |y| ≤ 1

private theorem diamond {u v r : ℝ} (h : |u + v| ≤ r) (k : |u - v| ≤ r) :
    |u| + |v| ≤ r := by
  rw [abs_le] at h k
  rcases le_total 0 u with a|a <;> rcases le_total 0 v with b|b <;>
    simp only [abs_of_nonneg, abs_of_nonpos, a, b] <;> linarith

/-- Every stochastic one-bit encoding is covered. The four arguments give
the conditional means of R in sign order ++, +−, −+, −−. -/
def fromTable (a b c d : ℝ) (ha : |a| ≤ 1) (hb : |b| ≤ 1) (hc : |c| ≤ 1)
    (hd : |d| ≤ 1) : Code where
  m := (a+b+c+d)/4
  x := (a+b-c-d)/4
  y := (a-b+c-d)/4
  hm := by
    rw [abs_le] at *
    constructor <;> linarith
  hxy := by
    rw [abs_le] at ha hb hc hd
    apply diamond <;> rw [abs_le] <;> constructor <;> linarith
  hmx := by
    rw [abs_le] at ha hb hc hd
    apply diamond <;> rw [abs_le] <;> constructor <;> linarith
  hmy := by
    rw [abs_le] at ha hb hc hd
    apply diamond <;> rw [abs_le] <;> constructor <;> linarith

def mix (p a b : ℝ) := p*a + (1-p)*b

theorem mix_abs {p : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1) (a b : ℝ) :
    |mix p a b| ≤ mix p |a| |b| := by
  unfold mix
  apply le_trans (abs_add_le _ _)
  rw [abs_mul, abs_mul, abs_of_nonneg hp.1, abs_of_nonneg (sub_nonneg.mpr hp.2)]

private theorem mix_diamond {a b c d p : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1)
    (hab : |a| + |b| ≤ 1) (hcd : |c| + |d| ≤ 1) :
    |mix p a c| + |mix p b d| ≤ 1 := by
  refine (add_le_add (mix_abs hp _ _) (mix_abs hp _ _)).trans ?_
  unfold mix
  nlinarith [mul_le_mul_of_nonneg_left hab hp.1,
    mul_le_mul_of_nonneg_left hcd (sub_nonneg.mpr hp.2)]

def mixCode (p : ℝ) (hp : p ∈ Set.Icc (0 : ℝ) 1) (b c : Code) : Code where
  m := mix p b.m c.m
  x := mix p b.x c.x
  y := mix p b.y c.y
  hm := by
    refine (mix_abs hp _ _).trans ?_
    unfold mix
    nlinarith [mul_le_mul_of_nonneg_left b.hm hp.1,
      mul_le_mul_of_nonneg_left c.hm (sub_nonneg.mpr hp.2)]
  hxy := mix_diamond hp b.hxy c.hxy
  hmx := mix_diamond hp b.hmx c.hmx
  hmy := mix_diamond hp b.hmy c.hmy

theorem mixed_credit {p q : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1)
    (hq : q ∈ Set.Icc (0 : ℝ) 1) (b c : Code) :
    |(mixCode p hp b c).x| + |(mixCode q hq b c).y| ≤ 1 + |p-q| := by
  change |mix p _ _| + |mix q _ _| ≤ _
  refine (add_le_add (mix_abs hp _ _) (mix_abs hq _ _)).trans ?_
  have h1 := mul_le_mul_of_nonneg_left b.hxy
    (show 0 ≤ max p q from hp.1.trans (le_max_left _ _))
  have h2 := mul_le_mul_of_nonneg_left c.hxy
    (show 0 ≤ max (1-p) (1-q) from (sub_nonneg.mpr hp.2).trans (le_max_left _ _))
  unfold mix
  rcases le_total p q with h | h
  · rw [max_eq_right h] at h1
    rw [max_eq_left (by linarith : 1-q ≤ 1-p)] at h2
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (abs_nonneg b.x),
      mul_nonneg (sub_nonneg.mpr h) (abs_nonneg c.y)]
  · rw [max_eq_left h] at h1
    rw [max_eq_right (by linarith : 1-p ≤ 1-q)] at h2
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (abs_nonneg b.y),
      mul_nonneg (sub_nonneg.mpr h) (abs_nonneg c.x)]

/-- After the index is given, a channel maps the pair (R,Y) to a bit.
Only its probability differences across R at each Y enter separation.
Both are in [-1,1], including for stochastic reads of the signed pay. -/
structure Channel where
  plus : ℝ
  minus : ℝ
  hp : |plus| ≤ 1
  hm : |minus| ≤ 1

/-- With mean difference s in R, zero difference in Y and difference t
in E[RY], the four signed probability differences are ±(s ± t)/4. -/
def gap (k : Channel) (s t : ℝ) := ((s+t)*k.plus + (s-t)*k.minus)/4

theorem gap_eq (k : Channel) (s t a b c d : ℝ) (h₁ : k.plus = a - b)
    (h₂ : k.minus = c - d) :
    gap k s t =
      (s+t)/4*a + (-s-t)/4*b + (s-t)/4*c + (-s+t)/4*d := by
  rw [gap, h₁, h₂]
  ring

theorem gap_le (k : Channel) {s t ρ : ℝ} (hs : |s| ≤ 2*ρ) (ht : |t| ≤ 2*ρ) :
    |gap k s t| ≤ ρ := by
  have hb : |s+t| + |s-t| ≤ 4*ρ := by
    apply diamond
    · rw [show s+t+(s-t) = 2*s by ring, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
      linarith
    · rw [show s+t-(s-t) = 2*t by ring, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
      linarith
  rw [gap, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 4)]
  refine (div_le_iff₀ (by norm_num : (0:ℝ) < 4)).mpr ?_
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  nlinarith [mul_le_mul_of_nonneg_left k.hp (abs_nonneg (s+t)),
    mul_le_mul_of_nonneg_left k.hm (abs_nonneg (s-t))]

/-- The entering bit's probabilities of being positive in the two worlds. -/
structure Laws where
  p : ℝ
  q : ℝ
  hp : p ∈ Set.Icc (0 : ℝ) 1
  hq : q ∈ Set.Icc (0 : ℝ) 1

structure Trial where
  pos : Code
  neg : Code
  left : Channel
  right : Channel
  /-- Half the difference between mean actions conditional on R=+ and R=−. -/
  bx : ℝ
  by' : ℝ
  hx : |bx| ≤ 1
  hy : |by'| ≤ 1

variable (w : Laws) (d : Trial)

def lawA := mixCode w.p w.hp d.pos d.neg
def lawB := mixCode w.q w.hq d.pos d.neg

/-- Fair average of the two actual expected pays. The level of the
reader drops out because the two input signs are fair. -/
def earn (ρ : ℝ) := ρ/4 * ((lawA w d).x * d.bx + (lawB w d).y * d.by')

def sep := |w.p - w.q|

/-- The equation every update of a single persistent bit must satisfy.
The first index has correlation only in A, the second only in B. -/
def legal (ρ : ℝ) (w' : Laws) : Prop :=
  let s := (lawA w d).m - (lawB w d).m
  w'.p - w'.q = (gap d.left s (ρ*(lawA w d).x) +
                  gap d.right s (-ρ*(lawB w d).y))/2

theorem channel_contracts {ρ : ℝ} (hρ : 0 ≤ ρ) {w' : Laws} (hw : legal w d ρ w') :
    sep w' ≤ max (sep w) (ρ/2) := by
  let u := max (sep w) (ρ/2)
  have hs : |(lawA w d).m - (lawB w d).m| ≤ 2*u := by
    change |mix w.p d.pos.m d.neg.m - mix w.q d.pos.m d.neg.m| ≤ _
    rw [show mix w.p d.pos.m d.neg.m - mix w.q d.pos.m d.neg.m =
          (w.p-w.q)*(d.pos.m-d.neg.m) by unfold mix; ring, abs_mul]
    have h : |d.pos.m-d.neg.m| ≤ 2 := by
      linarith [abs_sub d.pos.m d.neg.m, d.pos.hm, d.neg.hm]
    have hl : |w.p-w.q| ≤ u := le_max_left _ _
    nlinarith [mul_le_mul_of_nonneg_left h (abs_nonneg (w.p-w.q))]
  have h₀ : ρ/2 ≤ u := le_max_right _ _
  have hx : |ρ*(lawA w d).x| ≤ 2*u := by
    rw [abs_mul, abs_of_nonneg hρ]
    have h : |(lawA w d).x| ≤ 1 := by
      linarith [(lawA w d).hxy, abs_nonneg (lawA w d).y]
    nlinarith
  have hy : |-ρ*(lawB w d).y| ≤ 2*u := by
    rw [abs_mul, abs_neg, abs_of_nonneg hρ]
    have h : |(lawB w d).y| ≤ 1 := by
      linarith [(lawB w d).hxy, abs_nonneg (lawB w d).x]
    nlinarith
  unfold legal at hw
  dsimp only at hw
  unfold sep
  rw [hw, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
  refine (div_le_iff₀ (by norm_num : (0:ℝ) < 2)).mpr ?_
  refine (abs_add_le _ _).trans ?_
  change _ ≤ u * 2
  linarith [gap_le d.left hs hx, gap_le d.right hs hy]

theorem one_pay {ρ : ℝ} (hρ : 0 ≤ ρ) : earn w d ρ ≤ ρ/4*(1+sep w) := by
  apply mul_le_mul_of_nonneg_left _ (by positivity : 0 ≤ ρ/4)
  refine le_trans (b := |(lawA w d).x| + |(lawB w d).y|) ?_
    (mixed_credit w.hp w.hq d.pos d.neg)
  apply add_le_add
  · refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) d.hx
  · refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) d.hy

/-- The first use cannot benefit even from the partial identification
available on later turns. No stationarity or single shared kernel is needed. -/
theorem lifetime (p : ℕ → Laws) (f : ℕ → Trial) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) ρ (p (t+1))) :
    (T : ℝ) * (ρ*(1-ρ/2)/4) ≤
      ∑ t ∈ range T, (ρ/2 - earn (p t) (f t) ρ) := by
  have hsep : ∀ t ≤ T, sep (p t) ≤ ρ/2 := by
    intro t
    induction t with
    | zero => intro; simp only [sep, start, sub_self, abs_zero]; positivity
    | succ t ih =>
      intro ht
      exact (channel_contracts (p t) (f t) hρ (transition t ht)).trans
        (max_le (ih (by omega)) le_rfl)
  calc
    _ = ∑ _t ∈ range T, ρ*(1-ρ/2)/4 := by simp
    _ ≤ _ := by
      refine sum_le_sum fun t ht => ?_
      have h := hsep t (mem_range.mp ht).le
      nlinarith [one_pay (p t) (f t) hρ]

/-- At unit reliability the told-memory comparator earns one half and
the average compulsory loss is at least one eighth, even with a clock. -/
theorem reliable (p : ℕ → Laws) (f : ℕ → Trial) (start : (p 0).p = (p 0).q)
    (T : ℕ) (transition : ∀ t < T, legal (p t) (f t) 1 (p (t+1))) :
    (T : ℝ) / 8 ≤ ∑ t ∈ range T, (1/2 - earn (p t) (f t) 1) := by
  convert lifetime p f (by norm_num : (0 : ℝ) ≤ 1) start T transition using 1
  ring

/-- A more biased output bit has less room to correlate with a fresh
sign. This constraint ties information about use to information about data. -/
private theorem old_new {p u v m n : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1)
    (hm : |m| + |u| ≤ 1) (hn : |n| + |v| ≤ 1) :
    |m-n| + |mix p u v| ≤ 2 := by
  have s : |m-n| ≤ |m| + |n| := abs_sub _ _
  have su : |m-n| + |u| ≤ 2 := by linarith [abs_nonneg v]
  have sv : |m-n| + |v| ≤ 2 := by linarith [abs_nonneg u]
  refine (add_le_add le_rfl (mix_abs hp u v)).trans ?_
  unfold mix
  nlinarith [mul_le_mul_of_nonneg_left su hp.1,
    mul_le_mul_of_nonneg_left sv (sub_nonneg.mpr hp.2)]

private theorem gap_sharp (k : Channel) (u v : ℝ) :
    |gap k u v| ≤ max |u| |v| / 2 := by
  apply gap_le <;> linarith [le_max_left |u| |v|, le_max_right |u| |v|]

private theorem combine {s m d x y ρ : ℝ} (hs : |s| = d*m) (hm : m ≤ 2)
    (hd : 0 ≤ d) (h : d ≤ ρ/3) (hρ : ρ ≤ 1)
    (hx : |x| ≤ 1) (hy : |y| ≤ 1) (hxy : |x| + |y| ≤ 1 + d)
    (hu : m + |x| ≤ 2) (hv : m + |y| ≤ 2) :
    max |s| |ρ*x| + max |s| |-ρ*y| ≤ ρ + d := by
  have h₀ : 0 ≤ ρ := by linarith
  rw [abs_mul, abs_mul, abs_neg, abs_of_nonneg h₀, hs]
  have h₁ : d*m + d*m ≤ ρ+d := by nlinarith
  have h₂ : d*m + ρ*|y| ≤ ρ+d := by nlinarith
  have h₃ : ρ*|x| + d*m ≤ ρ+d := by nlinarith
  have h₄ : ρ*|x| + ρ*|y| ≤ ρ+d := by nlinarith
  rw [← max_add_add_right, ← max_add_add_left, ← max_add_add_left]
  exact max_le (max_le h₁ h₂) (max_le h₃ h₄)

theorem sharp_step {ρ : ℝ} (hρ : ρ ≤ 1) (hs : sep w ≤ ρ/3)
    {w' : Laws} (hw : legal w d ρ w') :
    sep w' ≤ (ρ + sep w)/4 := by
  let s := (lawA w d).m - (lawB w d).m
  have he : |s| = sep w * |d.pos.m - d.neg.m| := by
    change |mix w.p d.pos.m d.neg.m - mix w.q d.pos.m d.neg.m| = _
    rw [show mix w.p d.pos.m d.neg.m - mix w.q d.pos.m d.neg.m =
          (w.p-w.q)*(d.pos.m-d.neg.m) by unfold mix; ring, abs_mul]
    rfl
  have hc := combine (x := (lawA w d).x) (y := (lawB w d).y)
    he (by linarith [abs_sub d.pos.m d.neg.m, d.pos.hm, d.neg.hm])
    (abs_nonneg _) hs hρ
    (by linarith [(lawA w d).hmx, abs_nonneg (lawA w d).m])
    (by linarith [(lawB w d).hmy, abs_nonneg (lawB w d).m])
    (mixed_credit w.hp w.hq d.pos d.neg)
    (old_new w.hp d.pos.hmx d.neg.hmx) (old_new w.hq d.pos.hmy d.neg.hmy)
  unfold legal at hw
  dsimp only at hw
  change |w'.p - w'.q| ≤ _
  rw [hw, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
  refine (div_le_iff₀ (by norm_num : (0:ℝ) < 2)).mpr ?_
  refine (abs_add_le _ _).trans ?_
  linarith [gap_sharp d.left s (ρ*(lawA w d).x),
    gap_sharp d.right s (-ρ*(lawB w d).y)]

def bound (ρ : ℝ) (t : ℕ) := ρ / 3 * (1 - (1/4 : ℝ)^t)

theorem bound_range {ρ : ℝ} (hρ : 0 ≤ ρ) (t : ℕ) :
    0 ≤ bound ρ t ∧ bound ρ t ≤ ρ / 3 := by
  have h₁ : (1/4 : ℝ)^t ≤ 1 :=
    pow_le_one₀ (by norm_num) (by norm_num)
  have h₀ : 0 ≤ (1/4 : ℝ)^t := by positivity
  unfold bound
  constructor <;> nlinarith

theorem bound_next (ρ : ℝ) (t : ℕ) : bound ρ (t+1) = (ρ + bound ρ t)/4 := by
  unfold bound
  rw [pow_succ]
  ring

def bill (ρ : ℝ) (T : ℕ) :=
  (T : ℝ)*ρ*(1-ρ/3)/4 + ρ^2/9*(1 - (1/4 : ℝ)^T)

theorem bill_sum (ρ : ℝ) (T : ℕ) :
    bill ρ T = ∑ t ∈ range T, (ρ/2 - ρ/4*(1 + bound ρ t)) := by
  induction T with
  | zero => simp [bill]
  | succ T ih =>
    rw [sum_range_succ, ← ih]
    unfold bill bound
    rw [Nat.cast_succ, pow_succ]
    ring

/-- In the binary case keeping one bit for both tasks costs at least
ρ(1−ρ/3)/4 per turn plus a precise initial charge. -/
theorem strong_lifetime (p : ℕ → Laws) (f : ℕ → Trial) {ρ : ℝ}
    (hρ : ρ ∈ Set.Icc (0 : ℝ) 1)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) ρ (p (t+1))) :
    bill ρ T ≤ ∑ t ∈ range T, (ρ/2 - earn (p t) (f t) ρ) := by
  have hsep : ∀ t ≤ T, sep (p t) ≤ bound ρ t := by
    intro t
    induction t with
    | zero => intro; simp [sep, start, bound]
    | succ t ih =>
      intro ht
      have h := ih (by omega)
      refine (sharp_step (p t) (f t) hρ.2
        (h.trans (bound_range hρ.1 t).2) (transition t ht)).trans ?_
      rw [bound_next]
      linarith
  rw [bill_sum]
  refine sum_le_sum fun t ht => sub_le_sub_left ((one_pay (p t) (f t) hρ.1).trans ?_) _
  exact mul_le_mul_of_nonneg_left (by linarith [hsep t (mem_range.mp ht).le])
    (div_nonneg hρ.1 (by norm_num))

/-- At unit reliability the sharper result is attained by a fixed shared
write. The incoming bit names a coordinate. Copy that sign into the bit,
read it for either query, then retain a positive bit on agreement for
the left query or disagreement for the right. -/
def pass : Trial where
  pos := fromTable 1 1 (-1) (-1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  neg := fromTable 1 (-1) 1 (-1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  left := ⟨1, -1, by norm_num, by norm_num⟩
  right := ⟨-1, 1, by norm_num, by norm_num⟩
  bx := 1
  by' := 1
  hx := by norm_num
  hy := by norm_num

def attained (t : ℕ) : Laws where
  p := (1 + bound 1 t)/2
  q := (1 - bound 1 t)/2
  hp := by
    obtain ⟨a,b⟩ := bound_range (by norm_num : (0 : ℝ) ≤ 1) t
    constructor <;> linarith
  hq := by
    obtain ⟨a,b⟩ := bound_range (by norm_num : (0 : ℝ) ≤ 1) t
    constructor <;> linarith

theorem attained_start : (attained 0).p = (attained 0).q := by
  simp [attained, bound]

/-- These are the actual probabilities of retaining the left name,
computed separately in the two worlds, not just their difference. -/
theorem attained_transition (t : ℕ) :
    (attained (t+1)).p = 1/2 + (attained t).p/4 ∧
    (attained (t+1)).q = 1/2 - (1-(attained t).q)/4 ∧
    legal (attained t) pass 1 (attained (t+1)) := by
  simp only [legal, lawA, lawB, mixCode, pass, fromTable, gap, mix, attained, bound_next]
  constructor
  · ring
  constructor <;> ring

theorem attained_lifetime (T : ℕ) :
    ∑ t ∈ range T, (1/2 - earn (attained t) pass 1) = bill 1 T := by
  rw [bill_sum]
  refine sum_congr rfl fun t _ => ?_
  simp only [earn, lawA, lawB, mixCode, pass, fromTable, mix, attained]
  ring

/-- At unit reliability a one-bit program with a free clock cannot earn
more than this same time-independent write and read. -/
theorem optimal (p : ℕ → Laws) (f : ℕ → Trial)
    (start : (p 0).p = (p 0).q) (T : ℕ)
    (transition : ∀ t < T, legal (p t) (f t) 1 (p (t+1))) :
    ∑ t ∈ range T, earn (p t) (f t) 1 ≤ ∑ t ∈ range T, earn (attained t) pass 1 := by
  have h := strong_lifetime p f (by constructor <;> norm_num :
    (1 : ℝ) ∈ Set.Icc (0 : ℝ) 1) start T transition
  rw [← attained_lifetime, sum_sub_distrib, sum_sub_distrib] at h
  exact (sub_le_sub_iff_left _).mp h

end
end OneBitUse

#print axioms OneBitUse.fromTable
#print axioms OneBitUse.channel_contracts
#print axioms OneBitUse.one_pay
#print axioms OneBitUse.lifetime
#print axioms OneBitUse.reliable

#print axioms OneBitUse.strong_lifetime
#print axioms OneBitUse.attained_transition
#print axioms OneBitUse.attained_lifetime
#print axioms OneBitUse.optimal
