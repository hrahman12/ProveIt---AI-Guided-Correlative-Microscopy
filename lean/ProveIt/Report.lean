import ProveIt.Data
open ProveIt

def vstr : Verdict → String
  | .composition => "composition" | .relief => "relief" | .both => "both"
  | .neither => "neither" | .reliefOnlyTested => "relief (composition untestable)"
  | .compOnlyTested => "composition (relief untestable)" | .ambiguous => "ambiguous"
def nstr : Next → String
  | .none => "none" | .eds => "EDS" | .afm => "AFM" | .edsAndAfm => "EDS+AFM"
def pstr : Polymer → String
  | .ldpeLike => "LDPE-like" | .psLike => "PS-like" | .conflict => "conflict"

def report : IO Unit := do
  for e in evidence do
    IO.println s!"VERDICT|{e.id}|{vstr (verdict e)}|{nstr (next e)}"
  for d in domains do
    IO.println s!"POLYMER|{d.id}|{pstr (classify d)}"
  for c in certs do
    IO.println s!"CERT|{c.quantity}|{c.speedup}|{c.err}|{c.band}|{c.same}"
  for q in ["brass AFM (decoder): five roughest tiles, % missed", "brass AFM (decoder): height per pixel, RMSE nm x10", "brass AFM (decoder): pit depth, nm x10", "brass AFM (decoder): roughness Sq of 2 um tiles, rel. error x1e3", "brass AFM (lines only): five roughest tiles, % missed", "brass AFM (lines only): height per pixel, RMSE nm x10", "brass AFM (lines only): pit depth, nm x10", "brass AFM (lines only): roughness Sq of 2 um tiles, rel. error x1e3", "brass EDS: per-phase Zn fractions, resolved (5 sigma) and equal to full dwell (2 sigma), ratio x1e3", "brass EDS: pixel-exact phase map vs smoothed full dwell (x1e-4)", "brass EDS: wrong-phase pixels vs default per-pixel processing (x1e-4)", "brass task 3 (Cu-rich + relief): top-5 measurement plan, % of the full answer missed", "polymer FIRE topography (decoder): height per pixel, RMSE nm x10", "polymer FIRE topography (decoder): soft-domain height, nm x100", "polymer FIRE topography (lines only): height per pixel, RMSE nm x10", "polymer FIRE topography (lines only): soft-domain height, nm x100"] do
    IO.println s!"CERTIFIED|{q}|{certified certs q}"

#eval report
