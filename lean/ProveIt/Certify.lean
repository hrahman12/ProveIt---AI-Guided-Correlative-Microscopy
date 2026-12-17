import ProveIt.Kernel
/-!
# Speed-up certificates

A certificate records one measured quantity at one speed-up R (1/R of the lines or of the dwell): the decoder's error
against an independent replica, and the instrument's own repeatability for the same quantity (the band). Errors are
rounded up and bands rounded down when they are written as integers, so every rounding works against the claim.
Lean decides which speed-ups give the same result, and the certified speed-up is the largest R such that every tested
R' ≤ R passed: one failure at a smaller R caps the claim.
-/
namespace ProveIt

structure Cert where
  quantity : String
  speedup : Nat
  err : Nat
  band : Nat
  deriving Repr

def Cert.same (c : Cert) : Bool := decide (c.err ≤ c.band)

theorem same_sound (c : Cert) (h : c.same = true) : c.err ≤ c.band := by
  simpa [Cert.same] using h

/-- Tested speed-ups for one quantity, in increasing order. -/
def series (cs : List Cert) (q : String) : List Cert :=
  (cs.filter (fun c => c.quantity == q)).mergeSort (fun a b => a.speedup ≤ b.speedup)

/-- Walk up the speed-ups; stop at the first failure. 1 means nothing beyond the full measurement is certified. -/
def certifiedFrom : List Cert → Nat → Nat
  | [], best => best
  | c :: rest, best => if c.same then certifiedFrom rest c.speedup else best

def certified (cs : List Cert) (q : String) : Nat := certifiedFrom (series cs q) 1

/-- Soundness of the walk: the certified value is either 1 or the speed-up of a certificate that passed. -/
theorem certifiedFrom_sound (l : List Cert) (b : Nat) :
    certifiedFrom l b = b ∨ ∃ c ∈ l, c.same = true ∧ certifiedFrom l b = c.speedup := by
  induction l generalizing b with
  | nil => left; rfl
  | cons c rest ih =>
    simp only [certifiedFrom]
    split
    · rename_i hc
      rcases ih c.speedup with h | ⟨c', hc', hs, he⟩
      · right; exact ⟨c, by simp, hc, h⟩
      · right; exact ⟨c', by simp [hc'], hs, he⟩
    · left; rfl

end ProveIt
