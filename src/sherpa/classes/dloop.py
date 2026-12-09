class Dloop(object):
    """A D-loop on the filament: the heteroduplex span [start, end] and its donor."""

    __slots__ = (
        'uid',
        'creation_time',
        'size',
        'start',
        'end',
        'roadblock',
        'n_mismatches',
        'donor_chr',
        'donor_strand',
        'donor_start',
        'donor_end',
        'donor_bin',
        'donor_bin_idx',
        'donor_id',
        'is_ontarget',
        # 3' non-homologous tail (nt): filament 3' of the joint that cannot pair
        # with this donor in register (Filament._tail_3p). 0 = terminal joint.
        'tail_3p',
        # True while an internal joint (tail_3p >= TAIL_CLIP_NT) still carries
        # its 3' flap: it must be clipped (kclip, Rad1-Rad10) before kdext.
        'needs_clip',
        # Per-step fate probabilities, set by Filament._set_fate_probs at
        # creation and again after a clip: u < p_off -> koff2, p_off <= u <
        # p_any -> kclip if needs_clip, else kdext.
        'p_off',
        'p_any',
    )

    def __init__(
            self,
            start: int          = 0,
            end: int            = 0,
            roadblock: str      = "",
            n_mismatches: int   = 0,
            creation_time: int  = 0,
            donor_chr: int      = 0,
            donor_strand: int   = 0,
            donor_start: int    = 0,
            donor_end: int      = 0,
            donor_bin: int      = 0,
            donor_bin_idx: int  = -1,
            donor_id: int       = -1,
    ):

        self.uid: int               = int(end) + creation_time
        self.creation_time: int     = creation_time
        self.size: int              = end - start + 1
        self.start: int             = start
        self.end: int               = end
        self.roadblock: str         = roadblock
        # Tolerated (interspersed) mismatches inside the heteroduplex span; each
        # one raises koff2 (see Filament._set_fate_probs).
        self.n_mismatches: int      = int(n_mismatches)

        self.donor_chr: int         = donor_chr
        self.donor_strand: int      = donor_strand
        self.donor_start: int       = donor_start
        self.donor_end: int         = donor_end
        self.donor_bin: int         = donor_bin
        # donor_id: -1 = off-target "H", >= 0 = on-target, index into Tracker.donors.
        self.donor_id: int          = donor_id

        self.donor_bin_idx: int     = donor_bin_idx
        self.is_ontarget: bool    = donor_id >= 0

        self.tail_3p: int           = 0
        self.needs_clip: bool       = False

        self.p_off: float           = 0.0
        self.p_any: float           = 0.0

    def __repr__(self) -> str:
        return (
            f"Dloop(uid={self.uid}, start={self.start}, end={self.end}, "
            f"size={self.size}, roadblock={self.roadblock})"
        )