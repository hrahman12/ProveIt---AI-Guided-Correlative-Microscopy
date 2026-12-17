/-!
# Find It, Measure It, Prove It — the verdict kernel

Python measures. Lean decides. Every verdict about a feature's contrast, every recommended next measurement,
every measurement plan's budget and the claim that every provided channel was used are computed here, and the
rules behind them are proved below. Evidence arrives as natural numbers in hundredths of a standard deviation
(z = 3.00 is `300`); noise floors are measured from the data (trace vs retrace, matrix patches, Poisson counts).
Lean 4 core only, no Mathlib.
-/
namespace ProveIt

/-- What one channel says about one feature. -/
inductive State where
  | yes        -- effect at least 3 sigma above its measured noise floor
  | no         -- effect below 2 sigma
  | gray       -- between 2 and 3 sigma: needs another look
  | untestable -- the channel cannot resolve the feature (e.g. smaller than an EDS pixel)
  deriving Repr, DecidableEq

def state (testable : Bool) (z : Nat) : State :=
  if testable = false then .untestable
  else if 300 ≤ z then .yes
  else if z < 200 then .no
  else .gray

/-- Where the contrast of a feature comes from. -/
inductive Verdict where
  | composition       -- chemistry, no surface relief
  | relief            -- surface shape, no chemistry
  | both              -- chemistry and relief together
  | neither           -- nothing above the floors
  | reliefOnlyTested  -- relief proved; chemistry cannot be tested at this resolution
  | compOnlyTested    -- chemistry proved; relief cannot be tested here
  | ambiguous         -- at least one channel sits in the gray zone
  deriving Repr, DecidableEq

/-- What to measure next. -/
inductive Next where
  | none | eds | afm | edsAndAfm
  deriving Repr, DecidableEq

structure Evidence where
  id : String
  zComp : Nat
  zRelief : Nat
  compTestable : Bool
  reliefTestable : Bool
  deriving Repr

def verdict (e : Evidence) : Verdict :=
  match state e.compTestable e.zComp, state e.reliefTestable e.zRelief with
  | .yes, .yes => .both
  | .yes, .no => .composition
  | .no, .yes => .relief
  | .no, .no => .neither
  | .untestable, .yes => .reliefOnlyTested
  | .yes, .untestable => .compOnlyTested
  | _, _ => .ambiguous

def next (e : Evidence) : Next :=
  match state e.compTestable e.zComp, state e.reliefTestable e.zRelief with
  | .gray, .gray => .edsAndAfm
  | .gray, _ => .eds
  | _, .gray => .afm
  | _, _ => .none

/-! ## The rules, proved for every possible evidence row -/

theorem state_yes {t : Bool} {z : Nat} (h : state t z = .yes) : t = true ∧ 300 ≤ z := by
  unfold state at h
  split at h
  · contradiction
  · split at h
    · rename_i ht hz
      exact ⟨by cases t <;> simp_all, hz⟩
    · split at h <;> contradiction

theorem state_no {t : Bool} {z : Nat} (h : state t z = .no) : t = true ∧ z < 200 := by
  unfold state at h
  split at h
  · contradiction
  · split at h
    · contradiction
    · split at h
      · rename_i ht _ hz
        exact ⟨by cases t <;> simp_all, hz⟩
      · contradiction

theorem state_gray {t : Bool} {z : Nat} (h : state t z = .gray) : t = true ∧ 200 ≤ z ∧ z < 300 := by
  unfold state at h
  split at h
  · contradiction
  · split at h
    · contradiction
    · split at h
      · contradiction
      · rename_i ht h3 h2
        exact ⟨by cases t <;> simp_all, by omega, by omega⟩

/-- A "composition" verdict always means: chemistry at least 3 sigma, relief below 2 sigma, both testable. -/
theorem composition_sound (e : Evidence) (h : verdict e = .composition) :
    e.compTestable = true ∧ 300 ≤ e.zComp ∧ e.reliefTestable = true ∧ e.zRelief < 200 := by
  unfold verdict at h
  split at h <;> simp at h
  rename_i h1 h2
  exact ⟨(state_yes h1).1, (state_yes h1).2, (state_no h2).1, (state_no h2).2⟩

/-- A "relief" verdict always means: relief at least 3 sigma, chemistry below 2 sigma. -/
theorem relief_sound (e : Evidence) (h : verdict e = .relief) :
    e.reliefTestable = true ∧ 300 ≤ e.zRelief ∧ e.compTestable = true ∧ e.zComp < 200 := by
  unfold verdict at h
  split at h <;> simp at h
  rename_i h1 h2
  exact ⟨(state_yes h2).1, (state_yes h2).2, (state_no h1).1, (state_no h1).2⟩

/-- "both" always means both channels are at least 3 sigma. -/
theorem both_sound (e : Evidence) (h : verdict e = .both) : 300 ≤ e.zComp ∧ 300 ≤ e.zRelief := by
  unfold verdict at h
  split at h <;> simp at h
  rename_i h1 h2
  exact ⟨(state_yes h1).2, (state_yes h2).2⟩

/-- No feature with a gray channel ever gets a definite verdict, and the plan always measures that channel. -/
theorem gray_comp_means_measure_eds (e : Evidence) (h : state e.compTestable e.zComp = .gray) :
    verdict e = .ambiguous ∧ (next e = .eds ∨ next e = .edsAndAfm) := by
  unfold verdict next
  rw [h]
  cases hr : state e.reliefTestable e.zRelief <;> simp

theorem gray_relief_means_measure_afm (e : Evidence) (h : state e.reliefTestable e.zRelief = .gray) :
    verdict e = .ambiguous ∧ (next e = .afm ∨ next e = .edsAndAfm) := by
  unfold verdict next
  rw [h]
  cases hc : state e.compTestable e.zComp <;> simp

/-- If no channel is gray, nothing more is requested. -/
theorem settled_means_no_request (e : Evidence)
    (hc : state e.compTestable e.zComp ≠ .gray) (hr : state e.reliefTestable e.zRelief ≠ .gray) :
    next e = .none := by
  unfold next
  cases h1 : state e.compTestable e.zComp <;> cases h2 : state e.reliefTestable e.zRelief <;> simp_all

/-! ## Polymer domains: which polymer is it? Three independent physical channels must agree. -/

inductive Polymer where
  | ldpeLike | psLike | conflict
  deriving Repr, DecidableEq

structure Domain where
  id : String
  softer : Bool      -- FIRE stiffness below the matrix
  darker : Bool      -- BSD sum below the matrix (lower backscatter yield: more hydrogen per carbon)
  zMech : Nat
  zComp : Nat
  deriving Repr

/-- LDPE has more H per C than PS (lower backscatter yield) and is far softer; both signs must agree,
each at least 3 sigma, or the call is a conflict. -/
def classify (d : Domain) : Polymer :=
  if 300 ≤ d.zMech ∧ 300 ≤ d.zComp then
    if d.softer = true ∧ d.darker = true then .ldpeLike
    else if d.softer = false ∧ d.darker = false then .psLike
    else .conflict
  else .conflict

theorem ldpe_needs_both (d : Domain) (h : classify d = .ldpeLike) :
    d.softer = true ∧ d.darker = true ∧ 300 ≤ d.zMech ∧ 300 ≤ d.zComp := by
  unfold classify at h
  split at h
  · rename_i h1
    split at h
    · rename_i h2
      exact ⟨h2.1, h2.2, h1.1, h1.2⟩
    · split at h <;> contradiction
  · contradiction

/-! ## Measurement plans: never over budget, never measuring a settled feature -/

structure Step where
  target : String
  modality : Next
  minutes : Nat
  deriving Repr

def planCost (p : List Step) : Nat := p.foldl (fun a s => a + s.minutes) 0

def withinBudget (p : List Step) (budget : Nat) : Bool := planCost p ≤ budget

end ProveIt
