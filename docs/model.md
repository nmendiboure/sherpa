# The model

One cell, one broken chromosome, one Rad51 filament looking for its donor. Each step below gives
its rule and its formula. Values and units: [parameters.md](parameters.md).

| Step | What happens |
|---|---|
| 1. Onset | HO cuts, resection exposes the filament |
| 2. Mobility | the filament leaves the DSB bin and comes back |
| 3. Pairing | an 8-nt site pairs with a genomic copy |
| 4. Growth | the fragment grows until it meets a wall |
| 5. Fragment fate | it dissociates, or becomes a D-loop |
| 6. D-loop size | Rad54 opens the donor up to a roadblock |
| 7. D-loop fate | it reverses, or it is extended |
| 8. End | the search stops after the first extension |

## Time

Time advances by steps of `dt`. An event of rate $k$ happens during one step with probability

$$
p = 1 - e^{-k \, \Delta t}
$$

An object does at most one thing per step. A warning appears when $k \, \Delta t > 0.1$: `dt` is
then too long.

## 1. Onset

The cut time is random, with mean $\tau_{\mathrm{cut}}$:

$$
t_{\mathrm{cut}} \sim \mathrm{Exp}(\tau_{\mathrm{cut}})
$$

Resection then exposes the filament from its 3′ end. The exposed length is

$$
\ell(t) = v_{\mathrm{resec}} \, (t - t_{\mathrm{cut}})
$$

LY (2,069 nt) is fully exposed after 32 min.

## 2. Mobility

The filament starts in the Hi-C bin of the DSB. It jumps to any bin of the genome at rate

$$
k_{\mathrm{jump1}}(x) = k_{\mathrm{jump1,max}} \, \frac{x^2}{\tau_{\mathrm{open}}^2 + x^2},
\qquad x = t - t_{\mathrm{cut}}
$$

It comes back to the DSB bin at the constant rate $k_{\mathrm{jump2}}$.

## 3. Pairing

Each free site of 8 nt pairs at rate $k_{\mathrm{on}}$. The partner is a genomic copy of the same
8 nt. With the filament in bin $v$, a copy in bin $b$ has the weight of their Hi-C contact:

$$
w(b) = H_{v,b}
$$

Copies in the same bin share its weight. Pairing on a donor is **on-target**, anywhere else it is
**off-target**.

## 4. Growth

The fragment grows at once toward the 3′ end of the filament, until it meets one of these walls:

- two mismatches closer than `mm_gap_rad51`;
- an Rdh54 roadblock;
- another fragment or D-loop;
- the end of the filament.

An isolated mismatch is tolerated.

## 5. Fragment fate

A fragment dissociates more slowly as it grows, by steps of 3 nt:

$$
k_{\mathrm{off1}}(n) = k_{\mathrm{off1}}^{\mathrm{ref}} \cdot \alpha^{\min(n,\, n_{\mathrm{commit}})}
$$

- $k_{\mathrm{off1}}^{\mathrm{ref}}$: `k_off1`, the rate of an 8-nt fragment;
- $n$: number of 3-nt steps matched beyond the first 8 nt;
- $\alpha$: `koff1_adj`;
- $n_{\mathrm{commit}}$: value of $n$ at `l_commit`.

| Matched length | Dissociation |
|---|---|
| 8 nt | 0.70 min⁻¹ |
| 20 nt and more | 0.17 min⁻¹ |

From `l_commit` on, the fragment can also become a D-loop, at rate $k_{\mathrm{dloop}}$.

## 6. D-loop size

Rad54 opens the donor from the 3′ end of the fragment toward 5′. It stops at an Rdh54 roadblock,
another D-loop, the end of the homology, or two close mismatches. Roadblocks are placed at random
in each cell, one every 200 nt on average.

## 7. D-loop fate

**Reversal** slows down with length and speeds up with mismatches:

$$
k_{\mathrm{off2}}(L, m) = k_{\mathrm{off2}}^{\mathrm{ref}}
\cdot 2^{-(L - L_{\mathrm{ref}}) / \lambda_{\mathrm{off2}}}
\cdot S^{m}
$$

| Symbol | Key | Meaning |
|---|---|---|
| $k_{\mathrm{off2}}^{\mathrm{ref}}$ | `k_off2` | reversal rate at 100 nt, without mismatch |
| $L$ | – | matched length, mismatches excluded |
| $L_{\mathrm{ref}}$ | `l_ref` | reference length, 100 nt, fixed |
| $\lambda_{\mathrm{off2}}$ | `l_half` | extra length that halves reversal |
| $S$ | `s_mm` | factor per mismatch |
| $m$ | – | number of mismatches |

**Extension** has a constant rate $k_{\mathrm{dext}}$. The probability that a D-loop is extended
before it reverses is

$$
P_{\mathrm{ext}} = \frac{k_{\mathrm{dext}}}{k_{\mathrm{dext}} + k_{\mathrm{off2}}(L, m)}
$$

| Matched length | Reversal | $P_{\mathrm{ext}}$ |
|---|---|---|
| 50 nt | 0.66 min⁻¹ | 23 % |
| 100 nt | 0.165 min⁻¹ | 55 % |
| 200 nt | 0.010 min⁻¹ | 95 % |

**Internal D-loops.** If `l_flap` nt or more of the filament, 3′ of the D-loop, cannot pair with this
donor, Rad1-Rad10 must cut this flap first, at rate $k_{\mathrm{clip}}$. Then the D-loop can be extended.
A D-loop stopped by an Rdh54 or by another joint has no such flap: it extends as if it were terminal.

An extended D-loop leaves the filament, and the rest of the filament keeps searching.

## 8. End

After the first extension, on or off target, the search stops at rate $k_{\mathrm{stop}}$. The joints left
vanish with it: such a cell no longer counts in the DLC.

## What is measured

**DLC**, D-loop capture. A cell with $B$ bp of D-loop on the donor is captured with probability

$$
P_{\mathrm{capture}} = 1 - e^{-B / x_c}
$$

where $x_c$ is the mean distance between two crosslinks (`crosslinkers`). The DLC is the mean over
the cells.

**DLE**, D-loop extension. Fraction of cells that already extended a D-loop on the donor.

**4C**. Contacts of the filament with each bin of the genome, at fixed times.

The papers behind each step: [references.md](references.md).
