import BamdpIncumbent

/-!
# Practice when its progress is seen

Each skill has a course: what its practice number `k` shows. A class `𝒞 i` says which courses are thought possible for skill `i`. `tested c M` counts the practices after which some course of the class that agrees with `c` so far still pays by number `M`; it is at
most `M + 1`. All statements are about each single world.

**The price is `∑ tested` instead of `K M`.**
* `optimism_finds`: practise the skill that may pay earliest by its class. If skill `g` pays at number `M` and its course is in its class, something pays within `∑ tested` practices, `M + 1` of them for `g`. Nothing is asked of the other skills' courses.
* `tested_needed`: where nothing pays, any agent with fewer than `∑ tested` practices leaves a skill that, for all it has seen, has a course in its class that pays by number `M`. So an assumption helps just as far as failing skills break it early.
* `find_pays`, `course_price`: the same in pay, beside an earner, with the allowance of `BamdpIncumbent`.

**Classes.**
* Pay from a known level `Z`, courses that rise by less and less: `slowing_alive` (a skill is out when the line through its last two practices misses `Z` at `M`), `half_way`, and `slowing_worst`: alone this does not beat `K M`.
* Pay from an unknown level: `unknown_alive`, a skill that still rises is never out, whatever is assumed about movement; `unknown_still`, one that stands still is.
* `thrown_out`: a skill that stands still at first and then breaks through gets at most two practices, ever, from the rule that expects slowing. `hedge`: half the practice in turn limits that to `2 K (M + 1)`, and costs a factor 2 otherwise.
* A prior on who has room: `weights_find` (share `w` of practice finds within `M / w + K`), and `prior_price`: factors `a` for the favoured skills and `b` for the others need `1 / a + 1 / b ≤ 1`.

What it does not say.
* Skills move by their own practice only, courses are seen without noise, the agents have no lots.
* `tested_needed` is about worlds where nothing pays. Against `optimism_finds` it leaves a gap of at most `M + 1`, what `g` itself needs.
* `prior_price` lets the agent see only whether a practice paid, and is about factors for all `M` at once.
* Optimism needs a class. Where it comes from is not said, and only the paying skill's course has to be in it, but then for certain.
No claim that anything here is new.
-/

open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Course
variable {I O : Type*}

/-- A world gives each skill its course: what practice number `k` shows. -/
def tape (i : I) (k : ℕ) (ω : I → ℕ → O) : O := ω i k

/-- The skill and the count of practice number `s`. -/
noncomputable def at_ (R : List (I × O) → I) (ω : I → ℕ → O) (s : ℕ) : I × ℕ := (R (hist tape R ω s), tries (R (hist tape R ω s)) (hist tape R ω s))

/-- Practice number `s` pays. -/
def Hit (good : O → Prop) (R : List (I × O) → I) (ω : I → ℕ → O) (s : ℕ) : Prop := good (ω (at_ R ω s).1 (at_ R ω s).2)

/-- After `k` practices that went as `c`, some course of the class still pays by practice number `M`. -/
def Alive (𝒞 : Set (ℕ → O)) (good : O → Prop) (c : ℕ → O) (k M : ℕ) : Prop := ∃ c' ∈ 𝒞, (∀ j < k, c' j = c j) ∧ ∃ j ≤ M, good (c' j)

/-- How many practices it takes until the class rules out that course `c` pays by number `M`; `M + 1` if it never does. -/
noncomputable def tested (𝒞 : Set (ℕ → O)) (good : O → Prop) (c : ℕ → O) (M : ℕ) : ℕ := ((Finset.range (M + 1)).filter fun k => Alive 𝒞 good c k M).card

/-- Course `c` agrees with what `H` shows of skill `i`. -/
def shows (c : ℕ → O) (i : I) : List (I × O) → Prop
  | [] => True
  | e :: H => shows c i H ∧ (e.1 = i → c (tries i H) = e.2)

/-- Skill `i` may still pay by its practice number `M`, for all that `H` shows. -/
def Open (𝒞 : I → Set (ℕ → O)) (good : O → Prop) (i : I) (H : List (I × O)) (M : ℕ) : Prop := ∃ c ∈ 𝒞 i, shows c i H ∧ ∃ j ≤ M, good (c j)

/-- **Optimism on courses.** Practise the skill that may pay earliest, counted in its own practices from the first. -/
def Hopes (𝒞 : I → Set (ℕ → O)) (good : O → Prop) (r : I) (H : List (I × O)) : Prop := ∀ j M, Open 𝒞 good j H M → Open 𝒞 good r H M

variable {𝒞 : I → Set (ℕ → O)} {good : O → Prop} {R : List (I × O) → I} {ω : I → ℕ → O} {M : ℕ}

theorem hopes_exists [Nonempty I] (𝒞 : I → Set (ℕ → O)) (good : O → Prop) (H : List (I × O)) : ∃ r, Hopes 𝒞 good r H := by
  by_cases h : ∃ M j, Open 𝒞 good j H M
  · obtain ⟨j, hj⟩ := Nat.find_spec h
    refine ⟨j, fun j' M hM => ?_⟩
    obtain ⟨c, h1, h2, k, h3, h4⟩ := hj
    exact ⟨c, h1, h2, k, h3.trans (Nat.find_min' h ⟨j', hM⟩), h4⟩
  · obtain ⟨r⟩ := ‹Nonempty I›
    exact ⟨r, fun j M hM => absurd ⟨M, j, hM⟩ h⟩

lemma shows_iff {c : ℕ → O} {i : I} : ∀ {H : List (I × O)}, fits tape ω H → (shows c i H ↔ ∀ j < tries i H, c j = ω i j)
  | [], _ => by simp [shows, tries]
  | e :: H, h => by
    rw [shows, shows_iff h.1, tries]
    by_cases h1 : e.1 = i
    · subst h1
      have h2 : ω e.1 (tries e.1 H) = e.2 := h.2
      simp only [ite_true, forall_const, Nat.lt_succ_iff_lt_or_eq, ← h2]
      exact ⟨fun h3 j hj => hj.elim (h3.1 j) fun h4 => h4 ▸ h3.2, fun h3 => ⟨fun j hj => h3 j (Or.inl hj), h3 _ (Or.inr rfl)⟩⟩
    · simp [h1]

lemma alive_mono {𝒞 : Set (ℕ → O)} {c : ℕ → O} {k k' : ℕ} (h : k ≤ k') (ha : Alive 𝒞 good c k' M) : Alive 𝒞 good c k M := by
  obtain ⟨c', h1, h2, h3⟩ := ha; exact ⟨c', h1, fun j hj => h2 j (hj.trans_le h), h3⟩

lemma tested_le {𝒞 : Set (ℕ → O)} {c : ℕ → O} {k : ℕ} (h : ¬ Alive 𝒞 good c k M) : tested 𝒞 good c M ≤ k := by
  refine (Finset.card_le_card fun j hj => ?_).trans (Finset.card_range k).le
  rw [Finset.mem_range]; by_contra h1
  exact h (alive_mono (not_lt.1 h1) (Finset.mem_filter.1 hj).2)

lemma tested_all {𝒞 : Set (ℕ → O)} {c : ℕ → O} (h : Alive 𝒞 good c M M) : tested 𝒞 good c M = M + 1 := by
  rw [tested, Finset.filter_true_of_mem, Finset.card_range]
  exact fun k hk => alive_mono (Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)) h

lemma tested_le_all (𝒞 : Set (ℕ → O)) (c : ℕ → O) : tested 𝒞 good c M ≤ M + 1 := (Finset.card_filter_le _ _).trans (Finset.card_range _).le

/-- No skill is practised twice at the same count. -/
lemma at_inj {s t : ℕ} (h : at_ R ω s = at_ R ω t) : s = t := by
  have key : ∀ {s t : ℕ}, s < t → at_ R ω s ≠ at_ R ω t := by
    intro s t hst h
    have h1 : R (hist tape R ω s) = R (hist tape R ω t) := congrArg Prod.fst h
    have h2 := congrArg Prod.snd h
    simp only [at_] at h2
    have h3 := tries_step (y := tape) (σ := R) (ω := ω) (R (hist tape R ω s)) s
    rw [ite_eq_left rfl] at h3
    have h4 := tries_mono (y := tape) (σ := R) (ω := ω) (R (hist tape R ω s)) (show s + 1 ≤ t from hst)
    simp only at h4
    rw [← h1] at h2; omega
  rcases lt_trichotomy s t with h1 | h1 | h1
  exacts [absurd h (key h1), h1, absurd h.symm (key h1)]

variable [Fintype I]

/-- Practices of a kind are at most as many as the skills and counts of that kind. -/
lemma kinds {S : Finset ℕ} {P : I → Finset ℕ} (h : ∀ s ∈ S, (at_ R ω s).2 ∈ P (at_ R ω s).1) : S.card ≤ ∑ i, (P i).card := by
  rw [← Finset.card_sigma]
  refine Finset.card_le_card_of_injOn (fun s => ⟨(at_ R ω s).1, (at_ R ω s).2⟩) (fun s hs => by simpa using h s hs) fun s _ t _ hst => at_inj (R := R) (ω := ω) ?_
  simp only [Sigma.mk.injEq, heq_eq_eq] at hst; exact Prod.ext hst.1 hst.2

/-- While `g` has not paid, it has had at most `M` practices. -/
lemma short {g : I} (hg : good (ω g M)) {T : ℕ} (hno : ∀ s < T, ¬ Hit good R ω s) : tries g (hist tape R ω T) ≤ M := by
  by_contra h
  obtain ⟨s, hs, h1, h2⟩ := visit_of_lt (not_le.1 h)
  exact hno s hs (by rw [Hit, at_]; simp only [h1, h2]; exact hg)

/-- An optimistic practice before anything has paid goes to a skill that the class has not ruled out. -/
lemma hopeful {g : I} (hC : ω g ∈ 𝒞 g) (hg : good (ω g M)) {s : ℕ} (hno : ∀ t < s, ¬ Hit good R ω t) (hR : Hopes 𝒞 good (R (hist tape R ω s)) (hist tape R ω s)) :
    (at_ R ω s).2 ∈ (Finset.range (M + 1)).filter fun k => Alive (𝒞 (at_ R ω s).1) good (ω (at_ R ω s).1) k M := by
  have hfit := fits_hist (y := tape) (σ := R) (ω := ω) s
  obtain ⟨c, h1, h2, j, h3, h4⟩ := hR g M ⟨ω g, hC, (shows_iff hfit).2 fun _ _ => rfl, M, le_rfl, hg⟩
  rw [shows_iff hfit] at h2
  rw [Finset.mem_filter, Finset.mem_range]
  refine ⟨?_, c, h1, h2, j, h3, h4⟩
  by_contra h5
  have h6 : j < tries (R (hist tape R ω s)) (hist tape R ω s) := by simp only [at_] at h5; omega
  obtain ⟨t, ht, h7, h8⟩ := visit_of_lt h6
  exact hno t ht (by rw [Hit, at_]; simp only [h7, h8]; rw [← h2 j h6]; exact h4)

/-- **Optimism finds.** Let the course of `g` be in its class and pay at practice number `M`. Then something pays within `∑ tested` practices, `M + 1` of them for `g` and for any other skill as many as the class takes to rule it out.
Nothing is asked of the courses of the other skills. The rule knows neither `g` nor `M`. -/
theorem optimism_finds (hR : ∀ H, Hopes 𝒞 good (R H) H) {g : I} (hC : ω g ∈ 𝒞 g) (hg : good (ω g M)) : ∃ s < ∑ i, tested (𝒞 i) good (ω i) M, Hit good R ω s := by
  by_contra hno
  push Not at hno
  set T := ∑ i, tested (𝒞 i) good (ω i) M with hT
  have h1 : ∀ i, tries i (hist tape R ω T) ≤ tested (𝒞 i) good (ω i) M := by
    intro i
    rw [tested, ← Finset.card_range (tries i (hist tape R ω T))]
    refine Finset.card_le_card fun k hk => ?_
    obtain ⟨s, hs, h2, h3⟩ := visit_of_lt (Finset.mem_range.1 hk)
    have h4 := hopeful hC hg (fun t ht => hno t (ht.trans hs)) (hR (hist tape R ω s))
    simp only [at_, h2, h3] at h4; exact h4
  have h2 := short hg hno
  have h3 : tested (𝒞 g) good (ω g) M = M + 1 := tested_all ⟨ω g, hC, fun _ _ => rfl, M, le_rfl, hg⟩
  have h4 := Finset.sum_lt_sum (fun i _ => h1 i) ⟨g, Finset.mem_univ g, by omega⟩
  rw [sum_tries, hist_length] at h4; omega

lemma hist_prefix {Ω : Type*} {y : I → ℕ → Ω → O} {ω ω' : Ω} {T : ℕ} (h : hist y R ω' T = hist y R ω T) : ∀ t ≤ T, hist y R ω' t = hist y R ω t := by
  induction T with
  | zero => intro t ht; obtain rfl := Nat.le_zero.1 ht; rfl
  | succ T ih =>
    intro t ht
    rcases Nat.le_succ_iff.1 ht with h1 | rfl
    · exact ih (List.cons.inj h).2 t h1
    · exact h

/-- **No agent does better in a world where nothing pays.** After fewer than `∑ tested` practices there, for any way of choosing, some skill has a course in its class that pays by practice number `M` and would have shown the same so far.
In that world nothing has paid yet either. -/
theorem tested_needed (R : List (I × O) → I) (ω : I → ℕ → O) (hbad : ∀ i k, ¬ good (ω i k)) {T : ℕ} (hT : T < ∑ i, tested (𝒞 i) good (ω i) M) :
    ∃ i, ∃ c ∈ 𝒞 i, (∃ j ≤ M, good (c j)) ∧ hist tape R (Function.update ω i c) T = hist tape R ω T ∧ ∀ s < T, ¬ Hit good R (Function.update ω i c) s := by
  obtain ⟨i, -, hi⟩ : ∃ i ∈ Finset.univ, tries i (hist tape R ω T) < tested (𝒞 i) good (ω i) M := by
    apply Finset.exists_lt_of_sum_lt; rw [sum_tries, hist_length]; exact hT
  obtain ⟨c, h1, h2, h3⟩ : Alive (𝒞 i) good (ω i) (tries i (hist tape R ω T)) M := by
    by_contra h; exact absurd (tested_le h) (not_le.2 hi)
  have hval : ∀ s < T, Function.update ω i c (at_ R ω s).1 (at_ R ω s).2 = ω (at_ R ω s).1 (at_ R ω s).2 := by
    intro s hs
    by_cases h4 : (at_ R ω s).1 = i
    · have h6 := tries_step (y := tape) (σ := R) (ω := ω) i s
      rw [ite_eq_left (show R (hist tape R ω s) = i from h4)] at h6
      have h7 := tries_mono (y := tape) (σ := R) (ω := ω) i (show s + 1 ≤ T from hs)
      have h8 : (at_ R ω s).2 = tries i (hist tape R ω s) := by rw [← h4]; rfl
      simp only at h7
      rw [h4, Function.update_self, h8]; exact h2 _ (by omega)
    · rw [Function.update_of_ne h4]
  have key : ∀ t ≤ T, hist tape R (Function.update ω i c) t = hist tape R ω t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      rw [hist, hist, ih (by omega)]
      exact congrArg (· :: _) (Prod.ext rfl (hval t ht))
  refine ⟨i, c, h1, h3, key T le_rfl, fun s hs => ?_⟩
  have h4 : at_ R (Function.update ω i c) s = at_ R ω s := by rw [at_, at_, key s hs.le]
  rw [Hit, h4, hval s hs]; exact hbad _ _

/-- **A hedge.** Practise by turns: optimistically after an even number of practices, a least practised skill after an odd one. Something pays within `2 ∑ tested` practices if the course of `g` is in its class, and within `2 K (M + 1)` anyway. -/
theorem hedge {g : I} (h0 : ∀ H, Even H.length → Hopes 𝒞 good (R H) H) (h1 : ∀ H, ¬ Even H.length → ∀ j, tries (R H) H ≤ tries j H) (hg : good (ω g M)) :
    (∃ s < 2 * (Fintype.card I * (M + 1)), Hit good R ω s) ∧ (ω g ∈ 𝒞 g → ∃ s < 2 * ∑ i, tested (𝒞 i) good (ω i) M + 1, Hit good R ω s) := by
  have hhalf : ∀ n, n ≤ ((Finset.range (2 * n)).filter fun s => ¬ Even s).card ∧ n ≤ ((Finset.range (2 * n)).filter fun s => Even s).card := by
    intro n
    constructor
    · refine (Finset.card_range n).symm.le.trans ?_
      refine Finset.card_le_card_of_injOn (fun j => 2 * j + 1) (fun j hj => ?_) fun a _ b _ h => by simp only at h; omega
      simp only [Finset.coe_range, Set.mem_Iio, Finset.coe_filter, Finset.mem_range, Set.mem_ofPred_eq, Nat.not_even_iff_odd] at hj ⊢
      exact ⟨by omega, ⟨j, rfl⟩⟩
    · refine (Finset.card_range n).symm.le.trans ?_
      refine Finset.card_le_card_of_injOn (fun j => 2 * j) (fun j hj => ?_) fun a _ b _ h => by simp only at h; omega
      simp only [Finset.coe_range, Set.mem_Iio, Finset.coe_filter, Finset.mem_range, Set.mem_ofPred_eq] at hj ⊢
      exact ⟨by omega, even_two_mul j⟩
  constructor
  · by_contra hno
    push Not at hno
    have h2 := kinds (R := R) (ω := ω) (S := (Finset.range (2 * (Fintype.card I * (M + 1)))).filter fun s => ¬ Even s) (P := fun i => (Finset.range (M + 1)).filter fun k => ¬ (i = g ∧ k = M)) (by
      intro s hs
      rw [Finset.mem_filter, Finset.mem_range] at hs
      have h3 := h1 (hist tape R ω s) (by rw [hist_length]; exact hs.2) g
      have h4 := short hg fun t ht => hno t (ht.trans hs.1)
      rw [Finset.mem_filter, Finset.mem_range]
      refine ⟨Nat.lt_succ_of_le (h3.trans h4), fun h5 => hno s hs.1 ?_⟩
      rw [Hit, h5.1, h5.2]; exact hg)
    have h3 : ∑ i : I, ((Finset.range (M + 1)).filter fun k => ¬ (i = g ∧ k = M)).card < ∑ _i : I, (M + 1) := by
      refine Finset.sum_lt_sum (fun i _ => (Finset.card_filter_le _ _).trans (Finset.card_range _).le) ⟨g, Finset.mem_univ g, ?_⟩
      refine (Finset.card_lt_card (Finset.filter_ssubset.2 ⟨M, by simp, by simp⟩)).trans_le (Finset.card_range _).le
    have h4 := (hhalf (Fintype.card I * (M + 1))).1
    simp only [Finset.sum_const, Finset.card_univ, smul_eq_mul] at h3; omega
  · intro hC
    by_contra hno
    push Not at hno
    set n := ∑ i, tested (𝒞 i) good (ω i) M with hn
    have h2 := kinds (R := R) (ω := ω) (S := (Finset.range (2 * n + 1)).filter fun s => Even s) (P := fun i => (Finset.range (M + 1)).filter fun k => Alive (𝒞 i) good (ω i) k M) (by
      intro s hs
      rw [Finset.mem_filter, Finset.mem_range] at hs
      exact hopeful hC hg (fun t ht => hno t (ht.trans hs.1)) (h0 _ (by rw [hist_length]; exact hs.2)))
    have h3 : ((Finset.range (2 * n + 1)).filter fun s => Even s) = insert (2 * n) ((Finset.range (2 * n)).filter fun s => Even s) := by
      rw [Finset.range_add_one, Finset.filter_insert, ite_eq_left (even_two_mul n)]
    rw [h3, Finset.card_insert_of_notMem (by simp)] at h2
    have := (hhalf n).2
    simp only [tested] at h2 hn; omega

/-! ### What the assumption buys -/

section Classes

/-- Courses that never fall and rise by less and less. -/
def Slowing : Set (ℕ → ℝ) := {x | Monotone x ∧ Antitone fun k => x (k + 1) - x k}

variable {Z : ℝ} {x : ℕ → ℝ}

lemma slowing_line {x : ℕ → ℝ} (hx : x ∈ Slowing) (n : ℕ) : ∀ j, x (n + 1 + j) ≤ x (n + 1) + j * (x (n + 1) - x n)
  | 0 => by simp
  | j + 1 => by
    have h1 := slowing_line hx n j
    have h2 := hx.2 (show n ≤ n + 1 + j by omega)
    simp only at h2; rw [← add_assoc]; push_cast; linarith

/-- **Pay known, courses that slow down.** After `n + 2` practices a skill can still pay by practice number `M` just if the line through its last two practices reaches the pay level `Z` by then. -/
theorem slowing_alive (hx : x ∈ Slowing) {n : ℕ} (hn : n + 1 ≤ M) : Alive Slowing (fun v => Z ≤ v) x (n + 2) M ↔ Z ≤ x (n + 1) + (M - (n + 1)) * (x (n + 1) - x n) := by
  have hd : 0 ≤ x (n + 1) - x n := sub_nonneg.2 (hx.1 (Nat.le_succ n))
  constructor
  · rintro ⟨c, h1, h2, j, h3, h4⟩
    refine h4.trans ?_
    have e1 : c (n + 1) = x (n + 1) := h2 _ (by omega)
    have e0 : c n = x n := h2 _ (by omega)
    have h5 : c j ≤ c M := h1.1 h3
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hn
    have h6 := slowing_line h1 n m
    rw [e1, e0] at h6; push_cast; linarith
  · intro h
    refine ⟨fun j => x (min j (n + 1)) + (j - (n + 1) : ℕ) * (x (n + 1) - x n), ⟨?_, ?_⟩, fun j hj => ?_, M, le_rfl, ?_⟩
    · refine monotone_nat_of_le_succ fun j => add_le_add (hx.1 (by omega)) (mul_le_mul_of_nonneg_right (Nat.cast_le.2 (by omega)) hd)
    · have hinc : ∀ j, x (min (j + 1) (n + 1)) + (j + 1 - (n + 1) : ℕ) * (x (n + 1) - x n) - (x (min j (n + 1)) + (j - (n + 1) : ℕ) * (x (n + 1) - x n)) = x (min j n + 1) - x (min j n) := by
        intro j
        rcases le_or_gt j n with h1 | h1
        · rw [min_eq_left (by omega : j + 1 ≤ n + 1), min_eq_left (by omega : j ≤ n + 1), min_eq_left h1, show j + 1 - (n + 1) = 0 by omega, show j - (n + 1) = 0 by omega]; ring
        · rw [min_eq_right (by omega : n + 1 ≤ j + 1), min_eq_right (by omega : n + 1 ≤ j), min_eq_right h1.le, show j + 1 - (n + 1) = (j - (n + 1)) + 1 by omega]; push_cast; ring
      intro a b hab
      simp only [hinc]; exact hx.2 (show min a n ≤ min b n by omega)
    · simp only; rw [min_eq_left (by omega), show j - (n + 1) = 0 by omega]; simp
    · simp only; rw [min_eq_right hn, Nat.cast_sub hn]; push_cast; exact h

/-- A skill that is at most half way to the pay and moves at under half the pace needed is ruled out. -/
theorem half_way (hx : x ∈ Slowing) {n : ℕ} (hn : n + 1 ≤ M) (h1 : x (n + 1) ≤ Z / 2) (h2 : M * (x (n + 1) - x n) < Z / 2) : tested Slowing (fun v => Z ≤ v) x M ≤ n + 2 := by
  refine tested_le fun h => ?_
  rw [slowing_alive hx hn] at h
  have hd : 0 ≤ x (n + 1) - x n := sub_nonneg.2 (hx.1 (Nat.le_succ n))
  have := mul_nonneg (by positivity : (0 : ℝ) ≤ n + 1) hd
  linarith

/-- **Slowing alone does not beat `K`.** A course that rises evenly and stops one step below the pay, just before practice number `M`, is only ruled out by `M + 1` practices. -/
theorem slowing_worst (M : ℕ) (hM : 0 < M) : (fun k : ℕ => ((min k (M - 1) : ℕ) : ℝ)) ∈ Slowing ∧ (∀ k : ℕ, ¬ ((M : ℝ) ≤ ((min k (M - 1) : ℕ) : ℝ))) ∧ tested Slowing (fun v => (M : ℝ) ≤ v) (fun k : ℕ => ((min k (M - 1) : ℕ) : ℝ)) M = M + 1 := by
  refine ⟨⟨fun a b h => Nat.cast_le.2 (by omega), fun a b h => ?_⟩, fun k h => ?_, tested_all ⟨fun k => (k : ℝ), ⟨Nat.mono_cast, fun a b _ => by simp⟩, fun j hj => ?_, M, le_rfl, le_rfl⟩⟩
  · have h1 : min (b + 1) (M - 1) + min a (M - 1) ≤ min (a + 1) (M - 1) + min b (M - 1) := by omega
    have h2 := (Nat.cast_le (α := ℝ)).2 h1; push_cast at h2 ⊢; linarith
  · have := Nat.cast_le.1 h; omega
  · simp only; rw [min_eq_left (by omega)]

/-- The class of courses that move by a law in `𝒳` and pay from an unknown level on; seen are movement and pay. -/
def Unknown (𝒳 : Set (ℕ → ℝ)) : Set (ℕ → ℝ × Bool) := {c | ∃ x ∈ 𝒳, ∃ Z : ℝ, ∀ k, c k = (x k, decide (Z ≤ x k))}

/-- **Pay unknown.** Whatever is assumed about movement, a skill that has not paid and still rises is never ruled out: its next step may be the one that pays. -/
theorem unknown_alive {𝒳 : Set (ℕ → ℝ)} (hx : x ∈ 𝒳) (hs : StrictMono x) (M : ℕ) : tested (Unknown 𝒳) (fun o => o.2 = true) (fun k => (x k, false)) M = M + 1 := by
  refine tested_all ⟨fun k => (x k, decide (x M ≤ x k)), ⟨x, hx, x M, fun _ => rfl⟩, fun j hj => ?_, M, le_rfl, by simp⟩
  simp only [Prod.mk.injEq, true_and, decide_eq_false_iff_not, not_le]; exact hs hj

/-- Only a skill that stands still is: one practice without movement ends it, if courses slow down. -/
theorem unknown_still {n : ℕ} (h : x (n + 1) = x n) : tested (Unknown Slowing) (fun o => o.2 = true) (fun k => (x k, false)) M ≤ n + 2 := by
  refine tested_le ?_
  rintro ⟨c, ⟨x', hx', Z, hc⟩, h2, j, h3, h4⟩
  have e1 := h2 (n + 1) (by omega)
  have e0 := h2 n (by omega)
  rw [hc] at e1 e0 h4
  simp only [Prod.mk.injEq, decide_eq_false_iff_not, not_le, decide_eq_true_eq] at e1 e0 h4
  have h5 : x' j ≤ x' (n + 1) := by
    rcases le_total j (n + 1) with h6 | h6
    · exact hx'.1 h6
    · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h6
      have := slowing_line hx' n m
      rw [e1.1, e0.1, h, sub_self, mul_zero, add_zero] at this; rw [e1.1, h]; exact this
  linarith [e1.2]

end Classes

/-- **A late break is thrown out.** Skill `g` stands still for its first `m` practices, `m ≥ 2`, and pays from the next one on. Another skill `d` creeps, `δ` per practice. The rule that expects courses to slow down practises `g` at most twice, ever,
though `m + 1` practices of it would pay. -/
theorem thrown_out {g d : I} (hgd : d ≠ g) {R : List (I × ℝ) → I} {Z δ : ℝ} (hZ : 0 < Z) (hδ : 0 < δ) (hR : ∀ H, Hopes (fun _ => Slowing) (fun v => Z ≤ v) (R H) H) {ω : I → ℕ → ℝ} {m : ℕ} (hm : 2 ≤ m)
    (hg : ∀ k, ω g k = if k < m then 0 else Z) (hd : ∀ k, ω d k = δ * k) : ∀ t, tries g (hist tape R ω t) ≤ 2
  | 0 => Nat.zero_le _
  | t + 1 => by
    have ih := thrown_out hgd hZ hδ hR hm hg hd t
    rw [tries_step]
    split_ifs with h
    · by_contra h1
      have h2 : tries g (hist tape R ω t) = 2 := by omega
      have hfit := fits_hist (y := tape) (σ := R) (ω := ω) t
      obtain ⟨n, hn⟩ := exists_nat_ge (Z / δ)
      have hline : (fun k : ℕ => δ * (k : ℝ)) ∈ Slowing := ⟨fun a b hab => mul_le_mul_of_nonneg_left (Nat.cast_le.2 hab) hδ.le, fun a b _ => by simp only; push_cast; linarith⟩
      obtain ⟨c, h3, h4, j, h5, h6⟩ := hR (hist tape R ω t) d n ⟨_, hline, (shows_iff hfit).2 fun j _ => (hd j).symm, n, le_rfl, by rw [div_le_iff₀ hδ] at hn; linarith⟩
      rw [h, shows_iff hfit, h2] at h4
      have e0 := h4 0 (by omega); have e1 := h4 1 (by omega)
      rw [hg, ite_eq_left (by omega)] at e0 e1
      have h7 : c j ≤ 0 := by
        rcases le_total j 1 with h8 | h8
        · exact (h3.1 h8).trans e1.le
        · obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le h8
          have := slowing_line h3 0 l
          rw [zero_add, e1, e0] at this; simpa using this
      linarith
    · omega

/-! ### A prior on who has room -/

/-- Practise the skill that is furthest below its share: least practices over weight. -/
def Weighted (w : I → ℝ) (R : List (I × O) → I) : Prop := ∀ H j, tries (R H) H / w (R H) ≤ tries j H / w j

/-- **Shares by a prior.** Skill `g` with share `w g` of the practice pays within `M / w g + K` practices, if it pays at number `M`. Nothing else is asked. -/
theorem weights_find {w : I → ℝ} (hw : ∀ i, 0 < w i) (hw1 : ∑ i, w i ≤ 1) (hR : Weighted w R) {g : I} (hg : good (ω g M)) {T : ℕ} (hT : M / w g + Fintype.card I ≤ T) : ∃ s < T, Hit good R ω s := by
  by_contra hno
  push Not at hno
  have h0 : ∀ i, 0 ≤ w i * (M / w g) := fun i => mul_nonneg (hw i).le (div_nonneg M.cast_nonneg (hw g).le)
  have h1 := kinds (R := R) (ω := ω) (S := Finset.range T) (P := fun i => (Finset.range (⌊w i * (M / w g)⌋₊ + 1)).filter fun k => ¬ (i = g ∧ k = M)) (by
    intro s hs
    rw [Finset.mem_range] at hs
    have h2 := short hg fun t ht => hno t (ht.trans hs)
    rw [Finset.mem_filter, Finset.mem_range, Nat.lt_succ_iff]
    refine ⟨Nat.le_floor ?_, fun h5 => hno s hs ?_⟩
    · have h3 := hR (hist tape R ω s) g
      have h4 : (tries g (hist tape R ω s) : ℝ) / w g ≤ M / w g := div_le_div_of_nonneg_right (by exact_mod_cast h2) (hw g).le
      have h5 := (div_le_iff₀ (hw _)).1 (h3.trans h4)
      simp only [at_]; linarith
    · rw [Hit, h5.1, h5.2]; exact hg)
  have h2 : ∑ i : I, ((Finset.range (⌊w i * (M / w g)⌋₊ + 1)).filter fun k => ¬ (i = g ∧ k = M)).card < ∑ i : I, (⌊w i * (M / w g)⌋₊ + 1) := by
    refine Finset.sum_lt_sum (fun i _ => (Finset.card_filter_le _ _).trans (Finset.card_range _).le) ⟨g, Finset.mem_univ g, ?_⟩
    have h3 : ⌊w g * (M / w g)⌋₊ = M := by rw [mul_div_cancel₀ _ (hw g).ne', Nat.floor_natCast]
    rw [h3]
    exact (Finset.card_lt_card (Finset.filter_ssubset.2 ⟨M, by simp, by simp⟩)).trans_le (Finset.card_range _).le
  rw [Finset.card_range] at h1
  have h3 : (T : ℝ) < ∑ i : I, (w i * (M / w g) + 1) := by
    refine lt_of_lt_of_le (Nat.cast_lt.2 (h1.trans_lt h2)) ?_
    rw [Nat.cast_sum]; refine Finset.sum_le_sum fun i _ => ?_
    push_cast; exact add_le_add_left (Nat.floor_le (h0 i)) _
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at h3
  have h4 := mul_le_mul_of_nonneg_right hw1 (div_nonneg (M.cast_nonneg : (0 : ℝ) ≤ M) (hw g).le)
  simp at h3; linarith

/-- The world where only `g` pays, from practice number `M` on, and nothing else is to be seen. `none`: nothing ever pays. -/
noncomputable def only (g : Option (I × ℕ)) (i : I) (k : ℕ) : Bool := decide (∃ M, g = some (i, M) ∧ M ≤ k)

/-- **The price of a prior.** `F` of the skills are favoured, `L` are not. If an agent finds a payer among the favoured within `a F` practices per practice it needs, and among the others within `b L`, each up to a constant, then `1 / a + 1 / b ≤ 1`.
Shares `1 / a` and `1 / b` reach every such pair by `weights_find`. -/
theorem prior_price (S : Finset I) (hS : S.Nonempty) (hS' : Sᶜ.Nonempty) (R : List (I × Bool) → I) {a b A : ℝ} (ha : 0 < a) (hb : 0 < b)
    (h1 : ∀ i ∈ S, ∀ M T : ℕ, a * S.card * M + A ≤ T → ∃ s < T, Hit (fun o => o = true) R (only (some (i, M))) s)
    (h2 : ∀ i ∉ S, ∀ M T : ℕ, b * Sᶜ.card * M + A ≤ T → ∃ s < T, Hit (fun o => o = true) R (only (some (i, M))) s) : 1 / a + 1 / b ≤ 1 := by
  -- a find needs that many practices in the empty world
  have key : ∀ i (M T : ℕ), (∃ s < T, Hit (fun o => o = true) R (only (some (i, M))) s) → M ≤ tries i (hist tape R (only none) T) := by
    intro i M T hs
    by_contra h
    push Not at h
    have hrun : ∀ t ≤ T, hist tape R (only (some (i, M))) t = hist tape R (only none) t := by
      intro t
      induction t with
      | zero => intro _; rfl
      | succ t ih =>
        intro ht
        have ih := ih (by omega)
        rw [hist, hist, ih]
        refine congrArg (· :: _) (Prod.ext rfl ?_)
        simp only [tape, only, reduceCtorEq, false_and, exists_false, decide_false, decide_eq_false_iff_not, not_exists, not_and, Option.some.injEq, Prod.mk.injEq]
        rintro M' ⟨h3, rfl⟩
        have := tries_mono (y := tape) (σ := R) (ω := only none) i (show t ≤ T by omega)
        rw [← h3]; simp only at this; omega
    obtain ⟨s, hs, h3⟩ := hs
    rw [Hit, at_, hrun s hs.le] at h3
    simp only [only, decide_eq_true_eq, Option.some.injEq, Prod.mk.injEq] at h3
    obtain ⟨M', ⟨h4, rfl⟩, h5⟩ := h3
    have := tries_mono (y := tape) (σ := R) (ω := only none) i hs.le
    rw [← h4] at h5; simp only at this; omega
  have hF : (0 : ℝ) < S.card := by exact_mod_cast hS.card_pos
  have hL : (0 : ℝ) < Sᶜ.card := by exact_mod_cast hS'.card_pos
  have part : ∀ (U : Finset I) (c : ℝ), 0 < c → (0 : ℝ) < U.card → (∀ i ∈ U, ∀ M T : ℕ, c * U.card * M + A ≤ T → ∃ s < T, Hit (fun o => o = true) R (only (some (i, M))) s) →
      ∀ T : ℕ, |A| ≤ T → (T - |A|) / c - U.card ≤ ∑ i ∈ U, (tries i (hist tape R (only none) T) : ℝ) := by
    intro U c hc hU h T hT
    set M := ⌊(T - |A|) / (c * U.card)⌋₊ with hM
    have h3 : 0 ≤ (T - |A|) / (c * U.card) := div_nonneg (by linarith) (by positivity)
    have h4 : (M : ℝ) * (c * U.card) ≤ T - |A| := (le_div_iff₀ (by positivity)).1 (Nat.floor_le h3)
    have h5 : ∀ i ∈ U, (M : ℝ) ≤ tries i (hist tape R (only none) T) := fun i hi => by exact_mod_cast key i M T (h i hi M T (by linarith [le_abs_self A]))
    have h6 := Finset.card_nsmul_le_sum U _ _ h5
    rw [nsmul_eq_mul] at h6
    refine le_trans ?_ h6
    have h7 : (T - |A|) / (c * U.card) ≤ M + 1 := (Nat.lt_floor_add_one _).le
    have h8 := mul_le_mul_of_nonneg_left h7 hU.le
    have h9 : (U.card : ℝ) * ((T - |A|) / (c * U.card)) = (T - |A|) / c := by field_simp
    linarith
  by_contra hno
  push Not at hno
  obtain ⟨T, hT⟩ := exists_nat_gt (max |A| ((|A| * (1 / a + 1 / b) + (S.card + Sᶜ.card)) / (1 / a + 1 / b - 1)))
  have hTA := ((le_max_left _ _).trans_lt hT).le
  have h3 := part S a ha hF h1 T hTA
  have h4 := part Sᶜ b hb hL (fun i hi => h2 i (Finset.mem_compl.1 hi)) T hTA
  have h5 : ∑ i ∈ S, (tries i (hist tape R (only none) T) : ℝ) + ∑ i ∈ Sᶜ, (tries i (hist tape R (only none) T) : ℝ) = T := by
    rw [Finset.sum_add_sum_compl]; exact_mod_cast (sum_tries (H := hist tape R (only none) T)).trans (hist_length T)
  have h6 := (div_lt_iff₀ (by linarith)).1 ((le_max_right _ _).trans_lt hT)
  rw [div_eq_mul_one_div] at h3 h4
  linarith

/-! ### In pay, beside an earner -/

section Pay
open Incumbent
variable {E : Earner} {val : O → ℝ} {N : ℕ} {α C : ℝ}

omit [Fintype I] in
lemma alone_tape (ω : I → ℕ → O) (t : ℕ) (H : List (I × O)) (i : I) : alone tape ω t H i = ω i (tries i H) := rfl

omit [Fintype I] in
/-- **A find in pay.** `BamdpIncumbent`'s rule with any choice of skills `R`: if one of the first `n` practices pays `G`, and the allowance reaches for `n`, then `G` in every later episode is at most `(1 + α)` times what the rule makes, plus `C`. -/
theorem find_pays (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) {h : ℝ} (hh : 1 ≤ h) (hB : ∀ k, E.hi k ≤ h * E.lo 0) {G : ℝ} (hG : E.hi 0 ≤ G) {n : ℕ}
    (hf : ∃ s < n, Hit (fun o => G ≤ val o) R ω s) (hN : n * (h + α) ≤ α * N) :
    G * (N - n) ≤ (1 + α) * (life E val (alone tape ω) (rule E val N α C (fun _ => True) R) N).got + C := by
  obtain ⟨h1, h2⟩ := practises (w := alone tape ω) hE hv hα hC hh hB R n hN
  have hnN : n ≤ N := by
    have : (n : ℝ) * (h + α) ≤ N * (h + α) := hN.trans (by nlinarith [(N.cast_nonneg : (0 : ℝ) ≤ N)])
    exact_mod_cast le_of_mul_le_mul_right this (by linarith)
  refine taken_up hE hv hα hC (rule_careful _ R) hnN ?_ (by rw [h2]; exact hG)
  have hrR : ∀ t s i, rule E val N α C (fun _ => True) R t s = some i → i = R s.seen := by
    intro t s i hi; rw [rule] at hi; split_ifs at hi; exact (Option.some.inj hi).symm
  rw [life_hist (y := tape) (ω := ω) hrR n, h1]
  obtain ⟨s, hs, h3⟩ := hf
  exact best_hist hs h3

/-- **The price of care, by course.** Take any agent whose choice of skill follows from its practices, in a world where no skill pays. If it is never much worse there than never practising, and its allowance does not reach for `∑ tested` practices,
then some skill has a course in its class that pays by practice number `M`, and in that world the agent makes no more than the earner. -/
theorem course_price {a : ℝ} (ha : 0 < a) (hα : 0 ≤ α) {act : ℕ → State I O → Option I} (hR : ∀ t s i, act t s = some i → i = R s.seen) (h0 : ∀ i k, val (ω i k) = 0) (hbad : ∀ i k, ¬ good (ω i k))
    (hc : a * N ≤ (1 + α) * (life (Incumbent.flat a) val (alone tape ω) act N).got + C) (hW : α * a * N + C < (∑ i, tested (𝒞 i) good (ω i) M : ℕ) * (a * (1 + α))) :
    ∃ i, ∃ c ∈ 𝒞 i, (∃ j ≤ M, good (c j)) ∧ (life (Incumbent.flat a) val (alone tape (Function.update ω i c)) act N).got ≤ a * N := by
  set L := life (Incumbent.flat a) val (alone tape ω) act with hL
  have hgot := (null_got (act := act) (val := val) (w := alone tape ω) ha.le N fun s _ i => Or.inl (h0 i _)).2
  have hlen : (L N).seen.length < ∑ i, tested (𝒞 i) good (ω i) M := by
    rw [hgot] at hc
    have h3 : ((L N).seen.length : ℝ) * (a * (1 + α)) < (∑ i, tested (𝒞 i) good (ω i) M : ℕ) * (a * (1 + α)) := by linarith
    exact_mod_cast lt_of_mul_lt_mul_right h3 (by positivity)
  obtain ⟨i, c, h1, h2, h3, -⟩ := tested_needed R ω hbad hlen
  refine ⟨i, c, h1, h2, ?_⟩
  have hmono : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => by
    rw [hL, life]; cases act t (life (Incumbent.flat a) val (alone tape ω) act t) with
    | none => rw [step]; split_ifs <;> exact le_rfl
    | some i => simp [step]
  have key : ∀ t ≤ N, life (Incumbent.flat a) val (alone tape (Function.update ω i c)) act t = L t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have ih := ih (by omega)
      have hl : (L (t + 1)).seen.length ≤ (L N).seen.length := hmono ht
      have hs := life_hist (E := Incumbent.flat a) (val := val) (y := tape) (ω := ω) hR t
      rw [hL, life] at hl
      rw [hL, life, life, ih, ← hL]
      rw [← hL] at hl hs
      cases hc : act t (L t) with
      | none => rfl
      | some r =>
        obtain rfl := hR _ _ _ hc
        rw [hc] at hl
        simp only [step, List.length_cons] at hl
        have h5 := hist_prefix h3 _ hl
        rw [hist, hist, hist_prefix h3 _ (by omega), ← hs] at h5
        have h6 := congrArg Prod.snd (List.cons.inj h5).1
        simp only [step]
        rw [show alone tape (Function.update ω i c) t (L t).seen (R (L t).seen) = alone tape ω t (L t).seen (R (L t).seen) from h6]
  rw [key N le_rfl, hgot]
  exact mul_le_mul_of_nonneg_left (by linarith [((L N).seen.length.cast_nonneg : (0 : ℝ) ≤ _)]) ha.le

end Pay

end Course
end Practice
end Bamdp

#print axioms Bamdp.Practice.Course.hopes_exists
#print axioms Bamdp.Practice.Course.optimism_finds
#print axioms Bamdp.Practice.Course.tested_needed
#print axioms Bamdp.Practice.Course.hedge
#print axioms Bamdp.Practice.Course.slowing_alive
#print axioms Bamdp.Practice.Course.half_way
#print axioms Bamdp.Practice.Course.slowing_worst
#print axioms Bamdp.Practice.Course.unknown_alive
#print axioms Bamdp.Practice.Course.unknown_still
#print axioms Bamdp.Practice.Course.thrown_out
#print axioms Bamdp.Practice.Course.weights_find
#print axioms Bamdp.Practice.Course.prior_price
#print axioms Bamdp.Practice.Course.find_pays
#print axioms Bamdp.Practice.Course.course_price
