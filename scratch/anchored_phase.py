# Anchored phase, reduced: births of LYS2 D-loops measured in harness E (koff2 = kdext = 0),
# deaths / extensions from the fate formulas. Compared with the full visits of harness A (same pinned bin).

import json
from os.path import basename, join

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sherpa.classic.classes.filament import n_triplets

matplotlib.use("Agg")


def first_dloop(root, label):
    # A: first LYS2 D-loop time of each visit (min, from an empty filament). Same law as in E, since
    # koff2 and kdext do not act before it, but A runs 60 min where E runs 30.
    d = join(root, f"A_{label}")
    with open(join(d, "meta.json")) as fh:
        m = json.load(fh)
    dt, nv = m["params"]["dt_minutes"], m["params"]["n_visits"]
    v, tc, don = (np.load(join(d, f"dloop_{c}.npy")) for c in ("visit", "t_creation", "donor"))
    first = np.full(nv, np.inf)
    for i, t in zip(v[don >= 0], tc[don >= 0]):
        first[i] = min(first[i], t * dt)
    return first


def births(root, label, n_max=30):
    # E: b_n (1/min), rate of the (n+1)-th LYS2 D-loop with n already there and none ever leaving
    d = join(root, f"E_{label}")
    with open(join(d, "meta.json")) as fh:
        m = json.load(fh)
    dt, nv = m["params"]["dt_minutes"], m["params"]["n_visits"]
    n_steps = np.load(join(d, "state.npy"), mmap_mode="r").shape[1]
    v, tc, don = (np.load(join(d, f"dloop_{c}.npy")) for c in ("visit", "t_creation", "donor"))
    births, time_in = np.zeros(n_max + 1), np.zeros(n_max + 1)
    for i in range(nv):
        t = np.sort(tc[(v == i) & (don >= 0)])
        edges = np.concatenate([[0], t + 1, [n_steps]])
        for n in range(1, min(len(edges) - 1, n_max + 1)):
            time_in[n] += (edges[n + 1] - edges[n]) * dt
            births[n] += n < len(t)
    b = np.where(births >= 20, births / np.maximum(time_in, 1e-12), np.nan)
    last = np.flatnonzero(~np.isnan(b))
    b[last[-1] + 1:] = b[last[-1]]          # past what E saw, keep the last rate
    b[0] = b[1]                              # back to 0 after a koff2: the filament is not empty, plateau rate
    return b


def dloop_sizes(root, label):
    # A: sizes of the LYS2 D-loops (all of them, not only the first)
    d = join(root, f"A_{label}")
    don, size = np.load(join(d, "dloop_donor.npy")), np.load(join(d, "dloop_size.npy"))
    return size[don >= 0]


def koff2_of(size, p):
    # Filament._set_fate_probs, clean joint (LY has no mismatch)
    n = n_triplets(int(size), 8)
    n_ref = n_triplets(int(p["koff2_ref_nt"]), 8)
    return p["r_off2"] * 2.0 ** (-3.0 * (n - n_ref) / p["l_half"])


def visit(rng, first, b, sizes, p, n_minutes, dt):
    # Gillespie on the list of nascent D-loops [koff2, stage]. Extension -> restart, empty filament.
    a = p["n_dext"] * p["r_dext"]           # rate of one extension step
    grid = np.arange(0, n_minutes, dt)
    n_t = np.zeros(len(grid), dtype=np.int32)
    t, fresh, loops, t_ext = 0.0, True, [], np.inf

    def fill(t0, t1, n):
        n_t[(grid >= t0) & (grid < t1)] = n

    while t < n_minutes:
        if not loops and fresh:
            t_next = t + rng.choice(first)
            fill(t, t_next, 0)
            if t_next >= n_minutes:
                break
            t, fresh = t_next, False
            loops.append([koff2_of(rng.choice(sizes), p), 0])
            continue
        n = len(loops)
        k_off = np.array([l[0] for l in loops])
        rates = np.concatenate([[b[min(n, len(b) - 1)]], k_off, np.full(n, a)])
        tot = rates.sum()
        t_next = t + rng.exponential(1 / tot)
        fill(t, min(t_next, n_minutes), n)
        if t_next >= n_minutes:
            break
        t = t_next
        e = rng.choice(len(rates), p=rates / tot)
        if e == 0:
            loops.append([koff2_of(rng.choice(sizes), p), 0])
        elif e <= n:
            loops.pop(e - 1)
        else:
            j = e - 1 - n
            loops[j][1] += 1
            if loops[j][1] == p["n_dext"]:
                t_ext = min(t_ext, t)
                loops, fresh = [], True
    return n_t, t_ext


def full_visits(root, label):
    # A: mean LYS2 D-loops along the visit, and first extension time of each visit
    d = join(root, f"A_{label}")
    with open(join(d, "meta.json")) as fh:
        m = json.load(fh)
    dt, nv = m["params"]["dt_minutes"], m["params"]["n_visits"]
    st = np.load(join(d, "state.npy"))
    col = m["stats"]["state_cols"].index("n_dloop_hom")
    v, te = np.load(join(d, "dloop_visit.npy")), np.load(join(d, "dloop_t_extension.npy"))
    t_ext = np.full(nv, np.inf)
    for i, t in zip(v[te >= 0], te[te >= 0]):
        t_ext[i] = min(t_ext[i], t * dt)
    return st[:, :, col].mean(axis=0), t_ext, dt


def main(root, yaml_path, labels, n_visits=2000, n_minutes=60):
    with open(yaml_path) as fh:
        p = yaml.safe_load(fh)["parameters"]
    with open(join(root, "bins.json")) as fh:
        q = json.load(fh)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, len(labels), figsize=(4.2 * len(labels), 7.5), squeeze=False)
    rows = []
    for j, lab in enumerate(labels):
        first, b = first_dloop(root, lab), births(root, lab)
        sizes = dloop_sizes(root, lab)
        n_full, ext_full, dt = full_visits(root, lab)
        sims = [visit(rng, first, b, sizes, p, n_minutes, dt) for _ in range(n_visits)]
        n_red = np.mean([s[0] for s in sims], axis=0)
        ext_red = np.array([s[1] for s in sims])
        tau = np.arange(len(n_full)) * dt

        a = ax[0, j]
        a.plot(tau, n_full, color="k", label="classic visit (A)")
        a.plot(tau[:len(n_red)], n_red, color="#d81e5b", label="births (E) + fate")
        a.set(title=f"Nascent D-loops with LYS2, q {q[lab]:.2g}", xlabel="visit age (min)", ylabel="mean per visit")
        a.legend(fontsize=8, frameon=False)
        a = ax[1, j]
        for x, c, l in ((ext_full, "k", "classic visit (A)"), (ext_red, "#d81e5b", "births (E) + fate")):
            a.plot(tau, (x[:, None] <= tau).mean(axis=0), color=c, label=l)
        a.set(title=f"First D-loop extension, q {q[lab]:.2g}", xlabel="visit age (min)", ylabel="fraction of visits",
              xscale="log")
        late = tau >= 10
        rows.append((lab, q[lab], n_full[late].mean(), n_red[:len(tau)][late].mean(),
                     np.median(ext_full), np.median(ext_red), np.isfinite(ext_full).mean(), np.isfinite(ext_red).mean()))
    fig.tight_layout()
    fig.savefig(join(root, "anchored_phase_E_vs_A.png"), dpi=130)
    fig.savefig(join(root, "anchored_phase_E_vs_A.pdf"))
    print(f"{'bin':>8} {'q':>7} {'n A':>6} {'n red':>6} {'T_ext A':>8} {'T_ext red':>9} {'P_ext A':>8} {'P_ext red':>9}")
    for r in rows:
        print(f"{r[0]:>8} {r[1]:7.2g} {r[2]:6.2f} {r[3]:6.2f} {r[4]:8.2f} {r[5]:9.2f} {r[6]:8.3f} {r[7]:9.3f}")


if __name__ == "__main__":
    ROOT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/visit_harness/Lys2_LY"
    main(ROOT, "yaml/Lys2_LY.yaml", labels=["q0.001", "q0.01", "q0.1", "donor"])
