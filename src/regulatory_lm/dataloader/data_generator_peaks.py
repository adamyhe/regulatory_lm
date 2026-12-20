from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
import random

import numpy as np
import pandas as pd
import pyfaidx
import torch
from torch.utils.data import Dataset


# 4-bit soft-mask-aware nibble encoding (2 bases per uint8 byte):
#   bits [2:0] -> base code: 0=A, 1=C, 2=G, 3=T, 4=N/other
#   bit  [3]   -> soft-mask repeat flag: 0=uppercase, 1=lowercase
# Even positions occupy the high nibble (byte >> 4); odd positions occupy the low nibble (byte & 0x0F).
def _build_ascii_to_nibble_lut():
    lut = np.full(256, 4, dtype=np.uint8)  # default: unknown (4), non-repeat (0)
    # Mark all lowercase ASCII letters as repeat (bit 3 = 1) with unknown base (4) -> 12
    lut[ord("a") : ord("z") + 1] = 12
    for ch, code in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
        lut[ord(ch)] = code
        lut[ord(ch.lower())] = code | 8
    return lut


_ASCII_TO_NIBBLE = _build_ascii_to_nibble_lut()

# 16-entry nibble reverse-complement LUT: complements base (A<->T, C<->G, N->N)
# while preserving the soft-mask repeat bit (bit 3).
_NIBBLE_RC_LUT = torch.tensor(
    [3, 2, 1, 0, 4, 4, 4, 4, 11, 10, 9, 8, 12, 12, 12, 12], dtype=torch.uint8
)


def pack_nibbles_np(nibbles):
    """Pack 2D uint8 array of nibbles (N, width) into (N, ceil(width / 2)) uint8 bytes."""
    n_rows, width = nibbles.shape
    out = np.empty((n_rows, (width + 1) // 2), dtype=np.uint8)
    even_pairs = width // 2
    if even_pairs > 0:
        out[:, :even_pairs] = (
            (nibbles[:, 0 : 2 * even_pairs : 2] << 4)
            | nibbles[:, 1 : 2 * even_pairs : 2]
        )
    if width % 2 == 1:
        out[:, -1] = nibbles[:, -1] << 4
    return out


def unpack_nibble_batch(packed_bytes, width):
    """Unpack uint8 tensor of shape (..., ceil(width / 2)) into (..., width) uint8 nibbles.

    Works on both CPU and CUDA tensors without auxiliary metadata.
    Extract base codes with `nibbles & 0x07` and repeat flags with `nibbles >> 3`.
    """
    hi = packed_bytes >> 4
    lo = packed_bytes & 0x0F
    nibbles = torch.stack((hi, lo), dim=-1).flatten(-2)
    return nibbles[..., :width]


def _read_regions_table(peak_file, chrom_list):
    """Read BED/narrowPeak file and filter to chromosomes in chrom_list."""
    chrom_set = {str(c) for c in chrom_list}
    peak_data = pd.read_csv(peak_file, sep="\t", header=None, comment="#")
    peak_data[0] = peak_data[0].astype(str)
    peak_data = peak_data.loc[peak_data[0].isin(chrom_set)].reset_index(drop=True)
    return peak_data


def _compute_midpoints(peak_data, is_narrowpeak):
    """Compute center coordinate for each peak interval."""
    starts = peak_data[1].astype(np.int64).to_numpy()
    if is_narrowpeak:
        summits = peak_data[9].astype(np.int64).to_numpy()
        return starts + summits
    ends = peak_data[2].astype(np.int64).to_numpy()
    return starts + (ends - starts) // 2


def _extract_nibble_packed(
    genome_fa, chroms, starts, width, n_jobs=4, chunk_size=16384
):
    """Single-pass FASTA extraction into 4-bit soft-mask-aware nibble bytes.

    Reads each needed chromosome's byte span once sequentially into RAM via the
    .fai index (avoiding random mmap page faults on network/Lustre filesystems),
    then gathers and nibble-packs all loci on that chromosome in RAM. Falls back
    to pyfaidx slicing for bgzipped or non-standard FASTA files.
    """
    n_loci = len(starts)
    packed = np.empty((n_loci, (width + 1) // 2), dtype=np.uint8)
    if n_loci == 0:
        return packed

    fasta = pyfaidx.Fasta(os.fspath(genome_fa), one_based_attributes=False)
    try:
        faidx = fasta.faidx
        used_fast = False
        if not getattr(faidx, "_bgzf", False) and (starts >= 0).all():
            codes, unique_chroms = pd.factorize(np.asarray(chroms, dtype=object))
            pos_offsets = np.arange(width, dtype=np.int64)[None, :]
            workers = (
                max(1, int(n_jobs)) if n_jobs != -1 else (os.cpu_count() or 1)
            )
            file_size = os.path.getsize(os.fspath(genome_fa))

            with open(os.fspath(genome_fa), "rb") as fh:
                fast_ok = True
                for chrom_code, chrom_name in enumerate(unique_chroms):
                    r = faidx.index[str(chrom_name)]
                    if r.offset < 0 or r.lenc < 1 or r.lenb < r.lenc:
                        fast_ok = False
                        break

                    locus_idx = np.flatnonzero(codes == chrom_code)
                    if len(locus_idx) == 0:
                        continue
                    c_starts = starts[locus_idx]
                    min_base = int(c_starts.min())
                    max_base = int(c_starts.max()) + width - 1
                    start_byte = (min_base // r.lenc) * r.lenb + (min_base % r.lenc)
                    end_byte = (max_base // r.lenc) * r.lenb + (max_base % r.lenc) + 1
                    abs_start = r.offset + start_byte
                    n_read = end_byte - start_byte
                    if abs_start + n_read > file_size:
                        fast_ok = False
                        break

                    fh.seek(abs_start)
                    chrom_buf = np.frombuffer(fh.read(n_read), dtype=np.uint8)
                    if len(chrom_buf) < n_read:
                        fast_ok = False
                        break

                    ranges = [
                        (c, min(c + chunk_size, len(locus_idx)))
                        for c in range(0, len(locus_idx), chunk_size)
                    ]

                    def _pack_chunk(bounds):
                        c0, c1 = bounds
                        idx_sub = locus_idx[c0:c1]
                        b = c_starts[c0:c1, None] + pos_offsets
                        rel_pos = (
                            (b // r.lenc) * r.lenb + (b % r.lenc) - start_byte
                        )
                        raw = chrom_buf[rel_pos]
                        nibbles = _ASCII_TO_NIBBLE[raw]
                        packed[idx_sub] = pack_nibbles_np(nibbles)

                    if workers > 1 and len(ranges) > 1:
                        with ThreadPoolExecutor(
                            max_workers=min(workers, len(ranges))
                        ) as pool:
                            list(pool.map(_pack_chunk, ranges))
                    else:
                        for rng in ranges:
                            _pack_chunk(rng)

                    del chrom_buf

                used_fast = fast_ok

        if not used_fast:
            for i in range(n_loci):
                seq_str = fasta[str(chroms[i])][int(starts[i]) : int(starts[i]) + width].seq
                raw = np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)
                nibbles = _ASCII_TO_NIBBLE[raw][None, :]
                packed[i] = pack_nibbles_np(nibbles)[0]
    finally:
        fasta.close()

    return packed


def _stretch_repeat_mask_1d(raw_repeats, min_stretch):
    """Flag contiguous repeat stretches strictly longer than min_stretch."""
    if min_stretch <= 0:
        return raw_repeats
    if int(raw_repeats.sum()) <= min_stretch:
        return np.zeros_like(raw_repeats)

    final_repeats = np.zeros_like(raw_repeats)
    padded = np.empty(len(raw_repeats) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = raw_repeats
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    for s, e in zip(starts, ends):
        if (e - s) > min_stretch:
            final_repeats[s:e] = 1
    return final_repeats


def _cache_subdir(
    cache_dir, peak_file, genome_fa, chrom_list, seq_len, max_jitter, is_narrowpeak
):
    """Build a deterministic cache subdirectory keyed on input files and parameters."""
    peak_abs = os.path.abspath(os.fspath(peak_file))
    genome_abs = os.path.abspath(os.fspath(genome_fa))
    peak_stat = os.stat(peak_abs)
    genome_stat = os.stat(genome_abs)
    payload = {
        "format": "nibble_v1",
        "peak_file": peak_abs,
        "peak_size": peak_stat.st_size,
        "peak_mtime_ns": peak_stat.st_mtime_ns,
        "genome_fa": genome_abs,
        "genome_size": genome_stat.st_size,
        "genome_mtime_ns": genome_stat.st_mtime_ns,
        "chrom_list": [str(c) for c in chrom_list],
        "seq_len": int(seq_len),
        "max_jitter": int(max_jitter),
        "is_narrowpeak": bool(is_narrowpeak),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return os.path.join(cache_dir, f"nibble_{digest}"), payload


def _load_or_build_nibble_packed(
    peak_file,
    genome_fa,
    chrom_list,
    seq_len,
    max_jitter,
    is_narrowpeak,
    n_jobs=4,
    cache_dir=None,
    mmap_cache=True,
):
    """Extract loci into 4-bit soft-mask-aware nibble bytes (optionally cached & mmapped)."""
    cache_path = None
    cache_meta = None
    if cache_dir is not None:
        cache_path, cache_meta = _cache_subdir(
            cache_dir, peak_file, genome_fa, chrom_list, seq_len, max_jitter, is_narrowpeak
        )
        meta_file = os.path.join(cache_path, "cache_meta.json")
        packed_file = os.path.join(cache_path, "packed.npy")
        if os.path.exists(meta_file) and os.path.exists(packed_file):
            packed = np.load(packed_file, mmap_mode="r" if mmap_cache else None)
            return packed, None

    peak_data = _read_regions_table(peak_file, chrom_list)
    if len(peak_data) == 0:
        raise ValueError(
            f"No loci found in {peak_file} on chromosomes {list(chrom_list)}."
        )

    fasta = pyfaidx.Fasta(os.fspath(genome_fa), one_based_attributes=False)
    try:
        chrom_lengths = {str(k): len(v) for k, v in fasta.items()}
    finally:
        fasta.close()

    chroms = peak_data[0].to_numpy()
    missing = sorted(set(chroms) - set(chrom_lengths))
    if missing:
        raise ValueError(
            f"Loci are on chromosomes absent from {genome_fa}: {', '.join(missing)}"
        )

    width = seq_len + 2 * max_jitter
    mids = _compute_midpoints(peak_data, is_narrowpeak=is_narrowpeak)
    win_starts = mids - (seq_len // 2) - max_jitter
    win_ends = win_starts + width
    max_lens = np.array([chrom_lengths[c] for c in chroms], dtype=np.int64)
    kept_mask = (win_starts >= 0) & (win_ends <= max_lens)

    if not kept_mask.any():
        raise ValueError(
            "No loci remain after chromosome-boundary filtering for "
            f"seq_len={seq_len}, max_jitter={max_jitter}."
        )

    packed = _extract_nibble_packed(
        genome_fa=genome_fa,
        chroms=chroms[kept_mask],
        starts=win_starts[kept_mask],
        width=width,
        n_jobs=n_jobs,
    )

    if cache_path is not None:
        os.makedirs(cache_path, exist_ok=True)
        packed_tmp = os.path.join(cache_path, f"packed.{os.getpid()}.tmp.npy")
        np.save(packed_tmp, packed)
        os.replace(packed_tmp, os.path.join(cache_path, "packed.npy"))
        meta_tmp = os.path.join(cache_path, f"cache_meta.{os.getpid()}.tmp.json")
        with open(meta_tmp, "w") as f:
            json.dump(cache_meta, f, indent=2)
        os.replace(meta_tmp, os.path.join(cache_path, "cache_meta.json"))
        if mmap_cache:
            packed = np.load(os.path.join(cache_path, "packed.npy"), mmap_mode="r")

    return packed, (peak_data, kept_mask)


class _NibblePackedPeakDataset(Dataset):
    """Base Dataset backed by 4-bit soft-mask-aware nibble packing (2 bp/byte).

    Each base stores 3-bit token identity (A=0, C=1, G=2, T=3, N=4) and 1-bit
    soft-mask repeat flag (uppercase=0, lowercase=1) in a single contiguous uint8 array.
    """

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        min_stretch=0,
        is_narrowpeak=False,
        with_repeats=False,
        n_jobs=4,
        cache_dir=None,
        mmap_cache=True,
        verbose=False,
    ):
        self.seq_len = int(seq_len)
        self.peak_file = peak_file
        self.genome_fa = genome_fa
        self.mode = mode
        self._rev_comp_prob = float(rev_comp_prob)
        self._jitter = int(jitter)
        self._max_jitter = self._jitter if mode == "train" else 0
        self._width = self.seq_len + 2 * self._max_jitter
        self.chrom_list = list(chrom_list)
        self.min_stretch = int(min_stretch)
        self._with_repeats = bool(with_repeats)

        self.packed, _ = _load_or_build_nibble_packed(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=self.chrom_list,
            seq_len=self.seq_len,
            max_jitter=self._max_jitter,
            is_narrowpeak=is_narrowpeak,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
        )

    def __len__(self):
        return len(self.packed)

    def _decode_batch(self, indices):
        batch_size = len(indices)
        packed_batch = torch.from_numpy(np.asarray(self.packed[indices]))
        nibbles = unpack_nibble_batch(packed_batch, self._width)

        if self.mode == "train" and self._max_jitter > 0:
            offsets = torch.randint(0, 2 * self._max_jitter + 1, (batch_size,))
            pos = offsets[:, None] + torch.arange(self.seq_len, dtype=torch.long)[None, :]
            nibbles = nibbles.gather(1, pos)
        else:
            nibbles = nibbles[:, : self.seq_len]

        if self.mode == "train" and self._rev_comp_prob > 0.0:
            rc_mask = torch.rand(batch_size) < self._rev_comp_prob
            if rc_mask.any():
                nibbles[rc_mask] = _NIBBLE_RC_LUT[nibbles[rc_mask].long()].flip(1)

        seqs = (nibbles & 0x07).to(torch.long)
        if not self._with_repeats:
            return seqs

        raw_rep = (nibbles >> 3).numpy()
        if self.min_stretch > 0:
            rep_arr = np.zeros_like(raw_rep)
            candidate_rows = np.flatnonzero(raw_rep.sum(axis=1) > self.min_stretch)
            for r in candidate_rows:
                rep_arr[r] = _stretch_repeat_mask_1d(raw_rep[r], self.min_stretch)
            repeats = torch.from_numpy(rep_arr).to(torch.long)
        else:
            repeats = torch.from_numpy(raw_rep.copy()).to(torch.long)

        return seqs, repeats

    def __getitems__(self, indices):
        if self._with_repeats:
            seqs, repeats = self._decode_batch(indices)
            return list(zip(seqs.unbind(0), repeats.unbind(0)))
        seqs = self._decode_batch(indices)
        return list(seqs.unbind(0))

    def __getitem__(self, idx):
        if self._with_repeats:
            seqs, repeats = self._decode_batch([int(idx)])
            return seqs[0], repeats[0]
        seqs = self._decode_batch([int(idx)])
        return seqs[0]


class NarrowpeakDataset(_NibblePackedPeakDataset):
    """Dataset class for narrowPeak (10-column) data backed by 4-bit nibble packing."""

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        n_jobs=4,
        cache_dir=None,
        mmap_cache=True,
        verbose=False,
    ):
        super().__init__(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=chrom_list,
            mode=mode,
            seq_len=seq_len,
            rev_comp_prob=rev_comp_prob,
            jitter=jitter,
            min_stretch=0,
            is_narrowpeak=True,
            with_repeats=False,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
            verbose=verbose,
        )


class BedDataset(_NibblePackedPeakDataset):
    """Dataset class for BED (3-column) data backed by 4-bit nibble packing."""

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        n_jobs=4,
        cache_dir=None,
        mmap_cache=True,
        verbose=False,
    ):
        super().__init__(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=chrom_list,
            mode=mode,
            seq_len=seq_len,
            rev_comp_prob=rev_comp_prob,
            jitter=jitter,
            min_stretch=0,
            is_narrowpeak=False,
            with_repeats=False,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
            verbose=verbose,
        )


class NarrowpeakDatasetWithRepeatMasking(_NibblePackedPeakDataset):
    """narrowPeak Dataset with soft-masked repeat tracking backed by 4-bit nibble packing."""

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        min_stretch=0,
        n_jobs=4,
        cache_dir=None,
        mmap_cache=True,
        verbose=False,
    ):
        super().__init__(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=chrom_list,
            mode=mode,
            seq_len=seq_len,
            rev_comp_prob=rev_comp_prob,
            jitter=jitter,
            min_stretch=min_stretch,
            is_narrowpeak=True,
            with_repeats=True,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
            verbose=verbose,
        )


class BedDatasetWithRepeatMasking(_NibblePackedPeakDataset):
    """BED Dataset with soft-masked repeat tracking backed by 4-bit nibble packing."""

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        min_stretch=0,
        n_jobs=4,
        cache_dir=None,
        mmap_cache=True,
        verbose=False,
    ):
        super().__init__(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=chrom_list,
            mode=mode,
            seq_len=seq_len,
            rev_comp_prob=rev_comp_prob,
            jitter=jitter,
            min_stretch=min_stretch,
            is_narrowpeak=False,
            with_repeats=True,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
            verbose=verbose,
        )


class BedDatasetWithComponents(Dataset):
    """Component-grouped BED Dataset backed by 4-bit nibble packing."""

    def __init__(
        self,
        peak_file,
        genome_fa,
        chrom_list,
        mode="train",
        seq_len=350,
        rev_comp_prob=0.5,
        jitter=50,
        n_jobs=4,
        verbose=False,
    ):
        self.seq_len = int(seq_len)
        self.peak_file = peak_file
        self.mode = mode
        self._rev_comp_prob = float(rev_comp_prob)
        self._jitter = int(jitter)
        self._max_jitter = self._jitter if mode == "train" else 0
        self._width = self.seq_len + 2 * self._max_jitter
        self.chrom_list = list(chrom_list)

        self.packed, meta = _load_or_build_nibble_packed(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=self.chrom_list,
            seq_len=self.seq_len,
            max_jitter=self._max_jitter,
            is_narrowpeak=False,
            n_jobs=n_jobs,
            cache_dir=None,
            mmap_cache=False,
        )
        peak_data, kept_mask = meta
        kept_df = peak_data.loc[kept_mask].reset_index(drop=True)
        component_col = kept_df.columns[-1]
        self.assignments = {}
        for seq_idx, comp in enumerate(kept_df[component_col].values):
            self.assignments.setdefault(comp, []).append(seq_idx)
        self.component_list = list(self.assignments.keys())

    def __len__(self):
        return len(self.component_list)

    def _decode_indices(self, seq_indices):
        batch_size = len(seq_indices)
        packed_batch = torch.from_numpy(np.asarray(self.packed[seq_indices]))
        nibbles = unpack_nibble_batch(packed_batch, self._width)

        if self.mode == "train" and self._max_jitter > 0:
            offsets = torch.randint(0, 2 * self._max_jitter + 1, (batch_size,))
            pos = offsets[:, None] + torch.arange(self.seq_len, dtype=torch.long)[None, :]
            nibbles = nibbles.gather(1, pos)
        else:
            nibbles = nibbles[:, : self.seq_len]

        if self.mode == "train" and self._rev_comp_prob > 0.0:
            rc_mask = torch.rand(batch_size) < self._rev_comp_prob
            if rc_mask.any():
                nibbles[rc_mask] = _NIBBLE_RC_LUT[nibbles[rc_mask].long()].flip(1)

        return (nibbles & 0x07).to(torch.long)

    def __getitems__(self, indices):
        seq_indices = [
            random.choice(self.assignments[self.component_list[int(i)]])
            for i in indices
        ]
        return list(self._decode_indices(seq_indices).unbind(0))

    def __getitem__(self, idx):
        comp = self.component_list[int(idx)]
        seq_idx = random.choice(self.assignments[comp])
        return self._decode_indices([seq_idx])[0]
