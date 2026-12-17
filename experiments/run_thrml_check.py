"""Run the EDS Ising decode on THRML (Extropic's block-Gibbs p-bit simulator) and compare with the NumPy decoder.
Same energy E(s) = -sum h_i s_i - J sum_<ij> s_i s_j, same two-colour (checkerboard) blocks, annealed."""
import sys, json, pickle, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import ecc
import jax, jax.numpy as jnp
from thrml import Block, SpinNode, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

d = pickle.load(open(f"{ROOT}/work/eds_brass.pkl", "rb")); Wn = d["Wn"]
rng = np.random.default_rng(0)
A, B = ecc.split(Wn, 1 / 30, rng)
dec = ecc.phase_decode(A, rng, J=0.35, pool="auto", mrf=True)
h, J = dec["h"], 0.35
H, W = h.shape
nodes = [[SpinNode() for _ in range(W)] for _ in range(H)]
flat = [n for row in nodes for n in row]
edges = [(nodes[i][j], nodes[i][j + 1]) for i in range(H) for j in range(W - 1)] + [(nodes[i][j], nodes[i + 1][j]) for i in range(H - 1) for j in range(W)]
blocks = [Block([nodes[i][j] for i in range(H) for j in range(W) if (i + j) % 2 == c]) for c in (0, 1)]
biases = jnp.asarray(h.ravel(), dtype=jnp.float32)          # THRML energy is -beta (b.s + J s s): same sign convention
weights = jnp.full((len(edges),), J, dtype=jnp.float32)
t0 = time.time()
key = jax.random.key(0)
state, chains = None, 8
for beta in np.geomspace(0.15, 6.0, 10):
    model = IsingEBM(flat, edges, biases, weights, jnp.array(beta, dtype=jnp.float32))
    prog = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=8, n_samples=1, steps_per_sample=1)
    key, ki, ks = jax.random.split(key, 3)
    init = hinton_init(ki, model, blocks, (chains,)) if state is None else state
    run = jax.vmap(lambda ini, k: sample_states(k, prog, sched, ini, [], blocks + [Block(flat)]))
    out = run(init, jax.random.split(ks, chains))
    state = [o[:, -1, :] for o in out[:2]]
    spins = np.asarray(out[2][:, -1, :])
s_thrml = spins.reshape(chains, H, W)
E = lambda s: float(-(h * s).sum() - J * ((s[:, 1:] * s[:, :-1]).sum() + (s[1:, :] * s[:-1, :]).sum()))
sp = [np.where(c, 1.0, -1.0) for c in s_thrml]
best = min(sp, key=E)
s_np = np.where(dec["labels"], 1.0, -1.0)
res = dict(agreement=float(np.mean(best == s_np)), energy_thrml=E(best), energy_numpy=E(s_np), chains=chains, seconds=time.time() - t0,
           ref_disagree_thrml=float(np.mean((best > 0) != ecc.phase_decode(B, rng, J=0.0, pool=1.0, mrf=False)["labels"])))
print(json.dumps(res, indent=1))
json.dump(res, open(f"{ROOT}/results/thrml_check.json", "w"), indent=1)
