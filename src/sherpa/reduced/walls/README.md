# walls

For every (filament site, locus) pair, how far pairing goes with nothing else in the way.
Permanent stops only: 3' MISMATCH / FILAMENT_END / DONOR_END, 5' filament start / donor start /
mismatch pair. Rdh54, obstacles and resection stay in the simulation.

`python -m sherpa.reduced.walls.build -K KMERUS -n LY -s SEQUENCES.yaml -o CACHES`
-> `walls/<filament>__<kmerus>__mm<gap>/`

Dense, one row per pair, sorted by site then genome order (no bins, see qmap).
Every uint16 below becomes uint32 if the filament is longer than 65535 nt.

| column | dtype | |
|---|---|---|
| site | uint16 | seed start on the filament |
| chrom, strand | uint8 | locus chr id, strand |
| pos | uint32 | seed start, strand-local |
| w3 | uint16 | nt added on the 3' side before the wall |
| stop3 | uint8 | `EdgeReason`: 2 DONOR_END, 3 FILAMENT_END, 4 MISMATCH |
| n_mm3 | uint16 | tolerated mismatches in those w3 nt |

Detail, only pairs with `k + w3 - n_mm3 >= l_min_detail`:

| column | dtype | |
|---|---|---|
| detail_idx | int64 | row in the dense part (sorted) |
| w5 | uint16 | D-loop starts at `site - w5` |
| stop5 | uint8 | 0 filament start, 1 donor start, 2 mismatch pair |
| mm_ptr | int64 | mismatches of detail row r are `mm_pos[mm_ptr[r]:mm_ptr[r+1]]` |
| mm_pos | uint16 | filament positions of the mismatches, 5' wall to 3' wall |

LY, mm_gap 4, l_min_detail 12: 1.3 M pairs, 28 k detailed, 17 MB, 1.3 s.
