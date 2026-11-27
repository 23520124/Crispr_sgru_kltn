"""Biophysical feature extractor v3 for CRISPR-Cas9 off-target prediction.

Combines the verified v2 sequence-derived mismatch/region/PAM/GC/indel features
with peer-reviewed biophysical and empirical Cas9 specificity priors derived
strictly from the aligned (sgRNA, off_target) pair (zero external assay data):

1. RNA:DNA hybrid nearest-neighbor free energy dG37 (kcal/mol):
   Sugimoto et al. (1995), Biochemistry 34(35): 11211-11216.
2. DNA:DNA duplex opening free energy dG37 (kcal/mol):
   SantaLucia (1998), PNAS 95(4): 1460-1465.
3. Net R-loop binding & 3'->5' directional zipping free energy trajectory:
   Alkan et al. (2018), Genome Biology (CRISPRoff energy model).
4. Empirical positional mismatch weights & clustering penalty (MIT score):
   Hsu et al. (2013), Nature Biotechnology 31: 827-832.
5. Non-canonical PAM relative cleavage activity (CFD PAM weights) & wobble
   (rG:dT, rU:dG) vs purine-purine steric clash geometry:
   Doench et al. (2016), Nature Biotechnology 34: 184-191.

Outputs:
- Global vector: 64 dims (44 v2 features + 20 biophysical features)
- Position-wise matrix: (24, 26) (21 v2 channels + 5 continuous biophysical channels)
"""

from typing import List
import numpy as np

from biological_features import BiologicalFeatureExtractor, extract_position_features


# ---------------------------------------------------------------------------
# Peer-reviewed biophysical constants
# ---------------------------------------------------------------------------

# Hsu et al. (2013), Nat. Biotechnol. 31: 827-832 (positions 1..20, 5'->3')
W_HSU_20 = np.array([
    0.000, 0.000, 0.014, 0.000, 0.000,
    0.395, 0.317, 0.000, 0.389, 0.079,
    0.445, 0.508, 0.613, 0.851, 0.732,
    0.828, 0.615, 0.804, 0.685, 0.583,
], dtype=np.float32)

# Doench et al. (2016), Nat. Biotechnol. 34: 184-191 (CFD pam_scores on last 2 PAM bases)
CFD_PAM_WEIGHTS = {
    "GG": 1.000000000,
    "AG": 0.259259259,
    "CG": 0.107142857,
    "GA": 0.069444444,
    "TG": 0.038961039,
    "GC": 0.022222222,
    "GT": 0.016129032,
}

# Sugimoto et al. (1995), Biochemistry 34(35): 11211-11216
# RNA(5'->3')/DNA(3'->5') hybrid nearest-neighbor dG37 (kcal/mol); T represents rU
DG_RNADNA_37 = {
    "AA": -1.0, "AC": -2.1, "AG": -1.8, "AT": -0.9,
    "CA": -0.9, "CC": -2.1, "CG": -1.7, "CT": -1.3,
    "GA": -1.5, "GC": -2.7, "GG": -2.9, "GT": -1.6,
    "TA": -0.6, "TC": -1.5, "TG": -1.6, "TT": -0.2,
}

# SantaLucia (1998), PNAS 95(4): 1460-1465
# Unified DNA/DNA duplex nearest-neighbor dG37 (kcal/mol)
DG_DNADNA_37 = {
    "AA": -1.00, "TT": -1.00, "AT": -0.88, "TA": -0.58,
    "CA": -1.45, "TG": -1.45, "GT": -1.44, "AC": -1.44,
    "CT": -1.28, "AG": -1.28, "GA": -1.30, "TC": -1.30,
    "CG": -2.17, "GC": -2.24, "GG": -1.84, "CC": -1.84,
}

# Default energies for gap/ambiguous dinucleotide steps
_DEFAULT_DNA_DG = -1.30
_DEFAULT_RNADNA_DG = -1.45

# Mismatch/bulge destabilization penalties (kcal/mol) in RNA:DNA R-loop step:
# Remember: both sgRNA and off_target are written in 5'->3' sense (non-target strand).
# Thus sg='G', off='A' => guide rG pairs with target-strand comp('A') = dT (wobble rG:dT).
# sg='T', off='C' => guide rU pairs with target-strand comp('C') = dG (wobble rU:dG).
# Purine-purine clash: rA:dG (sg='A',off='C'), rG:dA (sg='G',off='T'),
#                      rA:dA (sg='A',off='T'), rG:dG (sg='G',off='C').
_PURINES = {"A", "G"}
_PYRIMIDINES = {"C", "T"}


def _pair_geometry_code(a: str, b: str) -> float:
    """Return steric/H-bond tolerance score for aligned protospacer pair (sg=a, off_NTS=b).

    +1.0 : wobble rG:dT (sg='G', off='A') — highest Cas9 mismatch tolerance
    +0.5 : wobble rU:dG (sg='T', off='C') — moderate wobble tolerance
    -1.0 : purine-purine steric clash (rA:dG, rG:dA, rA:dA, rG:dG) — lowest tolerance
    -0.5 : other base mismatch (Py:Py or non-wobble Pu:Py)
    -0.8 : indel/bulge gap against a nucleotide
     0.0 : Watson-Crick match or double gap/padding
    """
    if a == b:
        return 0.0
    if a in "_-" or b in "_-":
        return -0.8
    if a == "G" and b == "A":
        return 1.0
    if a == "T" and b == "C":
        return 0.5
    # Target strand base is complement(b): b in CT => target strand is purine (G/A)
    if a in _PURINES and b in _PYRIMIDINES:
        return -1.0
    return -0.5


def _dinuc_rnadna_bind_energy(sg0: str, sg1: str, off0: str, off1: str) -> float:
    """Approximate local RNA:DNA hybridization free energy (kcal/mol) for step (i, i+1).

    Negative values indicate energetically favorable hybridization; positive values
    indicate destabilization from mismatches or bulges.
    """
    m0 = (sg0 == off0) and (sg0 in "ACGT")
    m1 = (sg1 == off1) and (sg1 in "ACGT")
    if m0 and m1:
        return DG_RNADNA_37.get(sg0 + sg1, _DEFAULT_RNADNA_DG)

    # Compute mismatch/bulge penalty for each non-matching position in the doublet
    penalty = 0.0
    for a, b in ((sg0, off0), (sg1, off1)):
        if a == b and a in "ACGT":
            continue
        if a in "_-" and b in "_-":
            continue
        if a in "_-" or b in "_-":
            penalty += 2.20  # bulge loop destabilization
        elif a == "G" and b == "A":
            penalty += 0.35  # wobble rG:dT mild penalty
        elif a == "T" and b == "C":
            penalty += 0.75  # wobble rU:dG moderate penalty
        elif a in _PURINES and b in _PYRIMIDINES:
            penalty += 2.10  # purine-purine steric clash
        else:
            penalty += 1.45  # pyrimidine-pyrimidine / other mismatch
    # Partial stacking retention when one of the two bases still matches
    base_stack = 0.45 * DG_RNADNA_37.get(sg0 + sg1, _DEFAULT_RNADNA_DG) if (m0 or m1) else 0.0
    return base_stack + penalty


def _compute_biophysical_pair(sgrna: str, offtarget: str):
    """Compute both 20 global biophysical features and (24, 5) position biophysical channels."""
    sg_clean = BiologicalFeatureExtractor._clean(sgrna)
    off_clean = BiologicalFeatureExtractor._clean(offtarget)

    # Pad to 24 nt left-aligned to terminal 3-nt PAM (identical to Encoder_sgRNA_off)
    sg24 = "-" * max(0, 24 - len(sg_clean)) + sg_clean[-24:]
    off24 = "-" * max(0, 24 - len(off_clean)) + off_clean[-24:]

    # Terminal 2-nt PAM of off-target (positions 22-23 of 24-nt sequence)
    pam2 = off24[-2:]
    pam_cfd = float(CFD_PAM_WEIGHTS.get(pam2, 0.0))
    pam_is_ngg = 1.0 if pam2 == "GG" else 0.0
    pam_is_nag_nga = 1.0 if pam2 in ("AG", "GA") else 0.0
    pam_log_cfd = float(np.log(pam_cfd + 1e-3))

    # Align the 20-nt canonical protospacer immediately upstream of 3-nt PAM:
    # In 24-nt padded coordinates: pos 0 may hold an indel extension; pos 1..20 are
    # canonical 1..20 (5'->3'); pos 21..23 are the 3-nt PAM.
    pos_ch = np.zeros((24, 5), dtype=np.float32)

    mm_positions_20 = []
    hsu_t1 = 1.0
    wobble_rg_dt = 0
    wobble_ru_dg = 0
    clash_pu_pu = 0

    for pos in range(21):
        a = sg24[pos]
        b = off24[pos]
        geom = _pair_geometry_code(a, b)
        pos_ch[pos, 1] = geom

        is_mm = (a != b) and not (a == "-" and b == "-")
        if is_mm:
            if a == "G" and b == "A":
                wobble_rg_dt += 1
            elif a == "T" and b == "C":
                wobble_ru_dg += 1
            elif a in _PURINES and b in _PYRIMIDINES:
                clash_pu_pu += 1

            # Map pos 1..20 -> Hsu index 0..19 (pos 0 extension maps to distal idx 0)
            hsu_idx = 0 if pos == 0 else (pos - 1)
            w = float(W_HSU_20[hsu_idx])
            pos_ch[pos, 0] = w
            hsu_t1 *= (1.0 - w)
            mm_positions_20.append(hsu_idx)

    # Encode PAM CFD weight on PAM positions 22..23 in ch 0
    pos_ch[22, 0] = pam_cfd
    pos_ch[23, 0] = pam_cfd

    n_mm = len(mm_positions_20)
    if n_mm == 0:
        hsu_t2 = 1.0
        hsu_mit = 1.0
    else:
        if n_mm > 1:
            d_mean = float(np.mean(np.diff(mm_positions_20)))
            hsu_t2 = 1.0 / (((19.0 - d_mean) / 19.0) * 4.0 + 1.0)
        else:
            hsu_t2 = 1.0
        hsu_t3 = 1.0 / float(n_mm * n_mm)
        hsu_mit = float(hsu_t1 * hsu_t2 * hsu_t3)

    hsu_log_t1 = float(np.log(hsu_t1 + 1e-4))
    hsu_mit_x_pam_log = float(np.log(hsu_mit * pam_cfd + 1e-5))
    wobble_ratio = float(wobble_rg_dt + wobble_ru_dg) / float(max(n_mm, 1))

    # Nearest-neighbor DNA:DNA opening & RNA:DNA hybridization over protospacer steps 0..19
    dg_open_total = 0.0
    dg_bind_total = 0.0
    ddg_steps = np.zeros(21, dtype=np.float32)

    for pos in range(20):
        sg0, sg1 = sg24[pos], sg24[pos + 1]
        off0, off1 = off24[pos], off24[pos + 1]
        # Skip pure left-padding step
        if sg0 == "-" and off0 == "-" and pos == 0:
            continue
        e_open = -DG_DNADNA_37.get(off0 + off1, _DEFAULT_DNA_DG)
        e_bind = _dinuc_rnadna_bind_energy(sg0, sg1, off0, off1)
        ddg = e_bind + e_open

        dg_open_total += e_open
        dg_bind_total += e_bind
        ddg_steps[pos] = ddg

        pos_ch[pos, 2] = e_open / 2.5
        pos_ch[pos, 3] = ddg / 4.0

    # Directional 3'->5' cumulative R-loop trajectory (zipping from PAM pos 20 -> pos 0)
    cum_3to5 = 0.0
    min_cum_3to5 = 0.0
    max_barrier = 0.0
    for pos in range(19, -1, -1):
        cum_3to5 += float(ddg_steps[pos])
        pos_ch[pos, 4] = cum_3to5 / 25.0
        if cum_3to5 < min_cum_3to5:
            min_cum_3to5 = cum_3to5
        barrier = cum_3to5 - min_cum_3to5
        if barrier > max_barrier:
            max_barrier = barrier

    ddg_total = float(dg_bind_total + dg_open_total)
    ddg_seed = float(np.sum(ddg_steps[12:20]))
    ddg_distal = float(np.sum(ddg_steps[0:12]))

    global_20 = np.array([
        pam_cfd,
        pam_is_ngg,
        pam_is_nag_nga,
        pam_log_cfd,
        float(hsu_t1),
        hsu_log_t1,
        float(hsu_t2),
        hsu_mit,
        hsu_mit_x_pam_log,
        float(wobble_rg_dt),
        float(wobble_ru_dg),
        float(clash_pu_pu),
        wobble_ratio,
        float(dg_open_total),
        float(dg_bind_total),
        ddg_total,
        ddg_seed,
        ddg_distal,
        float(min_cum_3to5),
        float(max_barrier),
    ], dtype=np.float32)

    return global_20, pos_ch


class BiophysicalFeatureExtractorV3:
    """Unified 64-dim global + (24, 26) position biophysical feature extractor."""

    BIOPHYS_GLOBAL_NAMES = [
        "offtarget_pam_cfd_weight",
        "offtarget_pam_is_NGG",
        "offtarget_pam_is_NAG_or_NGA",
        "offtarget_pam_log_cfd",
        "hsu_t1_prod",
        "hsu_log_t1",
        "hsu_t2_clustering",
        "hsu_mit_score",
        "hsu_mit_x_pam_log",
        "wobble_rG_dT_count",
        "wobble_rU_dG_count",
        "clash_purine_purine_count",
        "wobble_ratio",
        "dg_dna_open_total",
        "dg_rnadna_bind_total",
        "ddg_rloop_total",
        "ddg_rloop_seed",
        "ddg_rloop_distal",
        "rloop_min_cum_ddg",
        "rloop_max_barrier",
    ]

    POSITION_FEATURE_DIM = 26

    def __init__(self, indel_mode: str = "gap-base", pam_mode: str = "first", include_gc: bool = True):
        self.base_extractor = BiologicalFeatureExtractor(
            feature_set="enhanced",
            indel_mode=indel_mode,
            pam_mode=pam_mode,
            include_gc=include_gc,
        )

    def get_feature_names(self) -> List[str]:
        return self.base_extractor.get_feature_names() + list(self.BIOPHYS_GLOBAL_NAMES)

    def get_feature_dim(self) -> int:
        return len(self.get_feature_names())

    def extract_pair(self, sgrna: str, offtarget: str):
        """Return (global_64, pos_24x26) for one (sgRNA, off_target) pair."""
        base_44 = self.base_extractor.extract(sgrna, offtarget)
        bio_20, pos_5 = _compute_biophysical_pair(sgrna, offtarget)
        pos_21 = extract_position_features(sgrna, offtarget)
        global_64 = np.concatenate([base_44, bio_20], axis=0)
        pos_26 = np.concatenate([pos_21, pos_5], axis=1)
        return global_64, pos_26

    def extract_batch(self, data_tuples):
        """Extract (N, 64) float32 global and (N, 24, 26) float32 position arrays."""
        n = len(data_tuples)
        g_dim = self.get_feature_dim()
        if n == 0:
            return (
                np.empty((0, g_dim), dtype=np.float32),
                np.empty((0, 24, self.POSITION_FEATURE_DIM), dtype=np.float32),
            )
        global_out = np.empty((n, g_dim), dtype=np.float32)
        pos_out = np.empty((n, 24, self.POSITION_FEATURE_DIM), dtype=np.float32)

        base_ext = self.base_extractor.extract
        for i, row in enumerate(data_tuples):
            sg, off = row[0], row[1]
            global_out[i, :44] = base_ext(sg, off)
            bio_20, pos_5 = _compute_biophysical_pair(sg, off)
            global_out[i, 44:] = bio_20
            pos_out[i, :, :21] = extract_position_features(sg, off)
            pos_out[i, :, 21:] = pos_5

        if not np.isfinite(global_out).all() or not np.isfinite(pos_out).all():
            raise ValueError("NaN or Inf detected in v3 biophysical features")
        return global_out, pos_out


# ---------------------------------------------------------------------------
# Fast vectorized batch encoder (exact parity with scalar reference)
# ---------------------------------------------------------------------------

_CHAR_TO_IDX = None
_GEOM_LUT = None
_DNA_OPEN_LUT = None
_RNADNA_BIND_LUT = None
_PAM_CFD_LUT = None
_PAM_NGG_LUT = None
_PAM_NAG_NGA_LUT = None


def _ensure_v3_luts():
    """Build compact lookup tables once for vectorized biophysical encoding."""
    global _CHAR_TO_IDX, _GEOM_LUT, _DNA_OPEN_LUT, _RNADNA_BIND_LUT
    global _PAM_CFD_LUT, _PAM_NGG_LUT, _PAM_NAG_NGA_LUT
    if _CHAR_TO_IDX is not None:
        return
    # Map ASCII bytes -> 0..6: 0='-', 1='_', 2='A', 3='C', 4='G', 5='T', 6='N'/other
    c2i = np.full(128, 6, dtype=np.int32)
    chars = ["-", "_", "A", "C", "G", "T", "N"]
    for idx, ch in enumerate(chars):
        c2i[ord(ch)] = idx
        c2i[ord(ch.lower())] = idx

    geom = np.zeros((7, 7), dtype=np.float32)
    for i, a in enumerate(chars):
        for j, b in enumerate(chars):
            geom[i, j] = _pair_geometry_code(a, b)

    dna_open = np.zeros((7, 7), dtype=np.float32)
    for i, a in enumerate(chars):
        for j, b in enumerate(chars):
            dna_open[i, j] = -DG_DNADNA_37.get(a + b, _DEFAULT_DNA_DG)

    rnadna_bind = np.zeros((7, 7, 7, 7), dtype=np.float32)
    for i0, sg0 in enumerate(chars):
        for i1, sg1 in enumerate(chars):
            for j0, off0 in enumerate(chars):
                for j1, off1 in enumerate(chars):
                    rnadna_bind[i0, i1, j0, j1] = _dinuc_rnadna_bind_energy(sg0, sg1, off0, off1)

    pam_cfd = np.zeros((7, 7), dtype=np.float32)
    pam_ngg = np.zeros((7, 7), dtype=np.float32)
    pam_nag = np.zeros((7, 7), dtype=np.float32)
    for i, a in enumerate(chars):
        for j, b in enumerate(chars):
            pair = a + b
            pam_cfd[i, j] = float(CFD_PAM_WEIGHTS.get(pair, 0.0))
            pam_ngg[i, j] = 1.0 if pair == "GG" else 0.0
            pam_nag[i, j] = 1.0 if pair in ("AG", "GA") else 0.0

    _CHAR_TO_IDX = c2i
    _GEOM_LUT = geom
    _DNA_OPEN_LUT = dna_open
    _RNADNA_BIND_LUT = rnadna_bind
    _PAM_CFD_LUT = pam_cfd
    _PAM_NGG_LUT = pam_ngg
    _PAM_NAG_NGA_LUT = pam_nag


def encode_biophysical_v3_fast(data, chunk_size: int = 50000):
    """Vectorized extraction of (global_20_f32, pos_5_f16) matching _compute_biophysical_pair.

    Args:
        data: DataFrame, ndarray, or list of tuples where col 0=sgRNA, col 1=off_target.
        chunk_size: chunk rows processed at a time to bound peak memory.

    Returns:
        global_20: (N, 20) float32 array of the 20 new biophysical global features.
        pos_5: (N, 24, 5) float16 array of the 5 continuous position-wise biophysical channels.
    """
    _ensure_v3_luts()
    if hasattr(data, "iloc"):
        pairs = list(zip(data.iloc[:, 0].tolist(), data.iloc[:, 1].tolist())) if len(data) else []
    else:
        pairs = [(row[0], row[1]) for row in data]
    n = len(pairs)
    if n == 0:
        return np.empty((0, 20), dtype=np.float32), np.empty((0, 24, 5), dtype=np.float16)

    global_20 = np.empty((n, 20), dtype=np.float32)
    pos_5 = np.empty((n, 24, 5), dtype=np.float16)

    # Map protospacer pos 0..20 -> Hsu index 0..19 (pos 0 -> 0, pos 1..20 -> 0..19)
    hsu_map = np.concatenate([[W_HSU_20[0]], W_HSU_20]).astype(np.float32)  # shape (21,)
    hsu_idx_map = np.array([0] + list(range(20)), dtype=np.float32)  # shape (21,)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = pairs[start:end]
        m = end - start

        sg_pad = []
        off_pad = []
        for s_raw, o_raw in chunk:
            s = str(s_raw).strip().upper()
            o = str(o_raw).strip().upper()
            sg_pad.append("-" * max(0, 24 - len(s)) + s[-24:])
            off_pad.append("-" * max(0, 24 - len(o)) + o[-24:])

        sg_b = np.frombuffer("".join(sg_pad).encode("ascii"), dtype=np.uint8).reshape(m, 24)
        off_b = np.frombuffer("".join(off_pad).encode("ascii"), dtype=np.uint8).reshape(m, 24)
        sg_i = _CHAR_TO_IDX[sg_b]    # (m, 24) in 0..6
        off_i = _CHAR_TO_IDX[off_b]  # (m, 24) in 0..6

        # PAM features (positions 22, 23)
        pam_cfd = _PAM_CFD_LUT[off_i[:, 22], off_i[:, 23]]
        pam_ngg = _PAM_NGG_LUT[off_i[:, 22], off_i[:, 23]]
        pam_nag = _PAM_NAG_NGA_LUT[off_i[:, 22], off_i[:, 23]]
        pam_log_cfd = np.log(pam_cfd + 1e-3).astype(np.float32)

        # Protospacer 0..20
        sg_p = sg_i[:, :21]
        off_p = off_i[:, :21]
        geom = _GEOM_LUT[sg_p, off_p]  # (m, 21)
        is_mm = (sg_p != off_p) & ~((sg_p == 0) & (off_p == 0))  # (m, 21)

        # Hsu positional weight ch0 and T1 product
        w_pos = np.where(is_mm, hsu_map[None, :], 0.0).astype(np.float32)
        hsu_t1 = np.prod(1.0 - w_pos.astype(np.float64), axis=1).astype(np.float32)
        hsu_log_t1 = np.log(hsu_t1 + 1e-4).astype(np.float32)

        # T2 clustering & T3 count: mean(diff(mm_positions)) == (max_pos - min_pos) / (n_mm - 1)!
        # Exact mathematical identity: sum of adjacent diffs of sorted positions = last - first!
        n_mm = np.sum(is_mm, axis=1).astype(np.int32)
        pos_grid = np.broadcast_to(hsu_idx_map[None, :], (m, 21))
        min_pos = np.where(is_mm, pos_grid, 100.0).min(axis=1)
        max_pos = np.where(is_mm, pos_grid, -1.0).max(axis=1)
        d_mean = np.where(n_mm > 1, (max_pos - min_pos) / np.maximum(n_mm - 1, 1), 19.0)
        hsu_t2 = np.where(n_mm > 1, 1.0 / (((19.0 - d_mean) / 19.0) * 4.0 + 1.0), 1.0).astype(np.float32)
        hsu_t3 = np.where(n_mm > 0, 1.0 / np.maximum(n_mm * n_mm, 1), 1.0).astype(np.float32)
        hsu_mit = np.where(n_mm > 0, hsu_t1 * hsu_t2 * hsu_t3, 1.0).astype(np.float32)
        hsu_mit_x_pam_log = np.log(hsu_mit.astype(np.float64) * pam_cfd.astype(np.float64) + 1e-5).astype(np.float32)

        # Wobble & steric counts (2='A', 3='C', 4='G', 5='T')
        wobble_rg_dt = np.sum(is_mm & (sg_p == 4) & (off_p == 2), axis=1).astype(np.float32)
        wobble_ru_dg = np.sum(is_mm & (sg_p == 5) & (off_p == 3), axis=1).astype(np.float32)
        clash_pu_pu = np.sum(
            is_mm & ((sg_p == 2) | (sg_p == 4)) & ((off_p == 3) | (off_p == 5)),
            axis=1,
        ).astype(np.float32)
        wobble_ratio = (wobble_rg_dt + wobble_ru_dg) / np.maximum(n_mm.astype(np.float32), 1.0)

        # Nearest-neighbor steps pos 0..19 (dinucleotides (pos, pos+1))
        e_open = _DNA_OPEN_LUT[off_i[:, :20], off_i[:, 1:21]]  # (m, 20)
        e_bind = _RNADNA_BIND_LUT[sg_i[:, :20], sg_i[:, 1:21], off_i[:, :20], off_i[:, 1:21]]
        # Mask pure left-padding step at pos == 0
        pad0 = (sg_i[:, 0] == 0) & (off_i[:, 0] == 0)
        e_open[pad0, 0] = 0.0
        e_bind[pad0, 0] = 0.0
        ddg_steps = e_bind + e_open  # (m, 20)

        dg_open_total = np.sum(e_open, axis=1, dtype=np.float32)
        dg_bind_total = np.sum(e_bind, axis=1, dtype=np.float32)
        ddg_total = dg_bind_total + dg_open_total
        ddg_seed = np.sum(ddg_steps[:, 12:20], axis=1, dtype=np.float32)
        ddg_distal = np.sum(ddg_steps[:, 0:12], axis=1, dtype=np.float32)

        # 3'->5' cumulative R-loop free energy trajectory (reverse cumsum from pos 19 -> 0)
        cum_rev = np.cumsum(ddg_steps[:, ::-1].astype(np.float64), axis=1)  # idx 0 is pos 19
        running_min = np.minimum(0.0, np.minimum.accumulate(cum_rev, axis=1))
        min_cum_3to5 = running_min[:, -1].astype(np.float32)
        max_barrier = np.max(np.maximum(0.0, cum_rev - running_min), axis=1).astype(np.float32)
        cum_3to5_pos = cum_rev[:, ::-1].astype(np.float32)  # back to pos 0..19

        # Assemble (m, 24, 5)
        p5 = np.zeros((m, 24, 5), dtype=np.float32)
        p5[:, :21, 0] = w_pos
        p5[:, 22, 0] = pam_cfd
        p5[:, 23, 0] = pam_cfd
        p5[:, :21, 1] = geom
        p5[:, :20, 2] = e_open / 2.5
        p5[:, :20, 3] = ddg_steps / 4.0
        p5[:, :20, 4] = cum_3to5_pos / 25.0
        pos_5[start:end] = p5.astype(np.float16)

        global_20[start:end] = np.column_stack([
            pam_cfd, pam_ngg, pam_nag, pam_log_cfd,
            hsu_t1, hsu_log_t1, hsu_t2, hsu_mit, hsu_mit_x_pam_log,
            wobble_rg_dt, wobble_ru_dg, clash_pu_pu, wobble_ratio,
            dg_open_total, dg_bind_total, ddg_total, ddg_seed, ddg_distal,
            min_cum_3to5, max_barrier,
        ]).astype(np.float32)

    return global_20, pos_5

