#!/usr/bin/env bash
# Full reproduction, in order. Needs the organizers' data unpacked under data/raw (or LEANSCOPE_DATA) and Lean 4 (elan).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work results
python3 -m leanscope.ledger                     # read and cross-check every file in the package
python3 experiments/run_brass.py                # brass: registration, geometry, EDS, features
python3 experiments/run_wire.py                 # wire: AFM location, filaments, bundles, bridging, flux quanta
python3 experiments/run_wire_sup.py             # wire EDS supplement cubes
python3 experiments/run_poly.py                 # polymer: placement, domains, mechanics
python3 experiments/run_evidence.py             # z-scores against measured noise floors
python3 scripts/apply_corrections.py            # apply the seven package corrections locally, re-check each one
python3 experiments/prep_eds_brass.py
python3 experiments/run_eds_brass.py            # EDS: 1/R dwell, exact binomial thinning
python3 experiments/run_eds_harq.py             # detect, then repeat
python3 experiments/run_afm_brass.py            # AFM: 1/R lines, decoded, scored on withheld lines
python3 experiments/run_afm_polymer.py          # transfer to the polymer
python3 experiments/run_eds_wire.py             # transfer to the wire
python3 experiments/run_task3.py               # the official task-3 request, answered from a faster survey
python3 experiments/run_syndrome.py             # does the BSD parity syndrome find the decoder's errors?
python3 -m leanscope.to_lean                    # Lean decides verdicts and speed-ups; checked against a Python mirror
python3 experiments/make_maps.py && python3 experiments/make_figures.py
python3 experiments/run_thrml_check.py          # the Ising decode on THRML vs NumPy
python3 scripts/make_banner.py
python3 scripts/make_video.py                  # the 2-minute video from the figures
