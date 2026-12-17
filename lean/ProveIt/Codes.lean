import ProveIt.Kernel
/-!
# The microscope is a code

Every redundant measurement in the FusionScope is a check bit. Three of them, stated and proved exactly.
-/
namespace ProveIt

/-! ## 1. The four BSD quadrants are a [4,3] single-parity code

The shading model says each quadrant sees the composition signal `c` plus the surface slope seen from its corner:
NE = c + gx + gy, NW = c − gx + gy, SE = c + gx − gy, SW = c − gx − gy. Four numbers carry three unknowns, so one
combination is a parity check: P = NE + SW − NW − SE. -/

structure Quad where
  ne : Int
  nw : Int
  se : Int
  sw : Int
  deriving Repr

def Quad.sum (q : Quad) : Int := q.ne + q.nw + q.se + q.sw
def Quad.x (q : Quad) : Int := q.ne + q.se - q.nw - q.sw
def Quad.y (q : Quad) : Int := q.ne + q.nw - q.se - q.sw
def Quad.parity (q : Quad) : Int := q.ne + q.sw - q.nw - q.se

/-- The shading model as an encoder: (composition, x-slope, y-slope) -> four detector readings. -/
def encode (c gx gy : Int) : Quad := ⟨c + gx + gy, c - gx + gy, c + gx - gy, c - gx - gy⟩

/-- Every image the shading model can produce is a codeword: its syndrome is zero. -/
theorem shading_is_codeword (c gx gy : Int) : (encode c gx gy).parity = 0 := by
  simp [encode, Quad.parity]; omega

/-- So a nonzero syndrome at a pixel proves the shading model is violated there (shadowing, edges, charging,
detector drift): that pixel's shape-from-shading cannot be trusted, whatever the slopes are. -/
theorem syndrome_detects (q : Quad) (h : q.parity ≠ 0) : ∀ c gx gy, q ≠ encode c gx gy := by
  intro c gx gy heq
  apply h
  rw [heq]
  exact shading_is_codeword c gx gy

/-- Decoding is exact: the sum and the two slope signals recover composition and slopes (times 4). -/
theorem decode_codeword (c gx gy : Int) :
    (encode c gx gy).sum = 4 * c ∧ (encode c gx gy).x = 4 * gx ∧ (encode c gx gy).y = 4 * gy := by
  simp [encode, Quad.sum, Quad.x, Quad.y]; omega

/-- The transform is invertible: the four quadrants come back from (sum, x, y, parity). Nothing is lost. -/
theorem hadamard_invertible (q : Quad) :
    4 * q.ne = q.sum + q.x + q.y + q.parity ∧ 4 * q.sw = q.sum - q.x - q.y + q.parity := by
  simp [Quad.sum, Quad.x, Quad.y, Quad.parity]; omega

/-! ## 2. Three copies of the height correct one bad copy

AFM trace, AFM retrace and the BSD-derived height are three independent measurements of one surface. The median of
three is correct whenever any two agree, so a single corrupted copy (a tip streak in one scan direction, a shadow in
the BSD) is corrected, not just detected. -/

def median3 (a b c : Int) : Int := max (min a b) (min (max a b) c)

theorem median3_corrects_one (v e : Int) :
    median3 v v e = v ∧ median3 v e v = v ∧ median3 e v v = v := by
  simp [median3]; omega

/-- With two copies (trace and retrace alone) a disagreement is only detected: whatever any decoder outputs, it is
wrong in one of the two possible worlds (the first copy was corrupted, or the second was). -/
theorem two_copies_cannot_correct (f : Int → Int → Int) (a b : Int) (h : a ≠ b) : f a b ≠ a ∨ f a b ≠ b := by
  by_cases hfa : f a b = a
  · right; rw [hfa]; exact h
  · left; exact hfa

/-! ## 3. Errors smaller than the guard band never flip a verdict

The verdict kernel's gray zone (2 to 3 sigma) is the erasure region of the decoder. An error in the evidence smaller
than 1 sigma (100 in hundredths) can turn a definite answer into "measure again" but can never turn yes into no. -/

theorem no_flip_yes_to_no (t : Bool) (z z' : Nat) (hz : state t z = .yes) (h : z < z' + 100) : state t z' ≠ .no := by
  have ⟨ht, h3⟩ := state_yes hz
  subst ht
  intro hn
  have := (state_no hn).2
  omega

theorem no_flip_no_to_yes (t : Bool) (z z' : Nat) (hz : state t z = .no) (h : z' < z + 100) : state t z' ≠ .yes := by
  have ⟨ht, h2⟩ := state_no hz
  subst ht
  intro hy
  have := (state_yes hy).2
  omega

/-- A verdict with margin m above the threshold survives any error smaller than m. -/
theorem margin_keeps_yes (z z' m : Nat) (hm : 300 + m ≤ z) (h : z < z' + m) : state true z' = .yes := by
  unfold state
  simp
  omega

/-! ## 4. Detect, then repeat: the dose bill of hybrid ARQ

Survey everything at 1/R of the dwell, re-measure only the flagged fraction b (in percent) with extra dose q (percent
of a full dwell). Time is in percent of a full dwell; integer arithmetic keeps it exact. -/

def harqCost (R b q : Nat) : Nat := 100 / R + b * q / 100

theorem harq_cheaper (R b q : Nat) (hR : 2 ≤ R) (hbq : b * q ≤ 2000) :
    harqCost R b q < 100 := by
  unfold harqCost
  have h1 : 100 / R ≤ 50 := Nat.div_le_of_le_mul (by omega)
  have h2 : b * q / 100 ≤ 20 := Nat.div_le_of_le_mul (by omega)
  omega

end ProveIt
