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

try:
    from tangermeme.io import extract_loci
    from tangermeme.utils import PackedSequence
except ImportError as exc:
    raise ImportError(
        "tangermeme>=1.6.0 (with PackedSequence support) is required for "
        "fast packed sequence loading. Install with `pip install 'tangermeme>=1.6.0'`."
    ) from exc


_ALPHABET = ("A", "C", "G", "T")
# Map all standard IUPAC ambiguity codes to unknown token index 4 in PackedSequence.to_codes()
_IGNORE_IUPAC = ["N", "R", "Y", "S", "W", "K", "M", "B", "D", "H", "V"]
# Complement lookup table for codes: A(0)<->T(3), C(1)<->G(2), N(4)->N(4)
_RC_LUT = torch.tensor([3, 2, 1, 0, 4], dtype=torch.long)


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


def _extract_repeat_bits(genome_fa, chroms, starts, width, chunk_size=16384):
    """Extract lowercase repeat mask from a soft-masked FASTA, packed at 1 bit/base.

    Uses memory-mapped FASTA reads via the .fai index when possible, falling back
    to pyfaidx slicing for compressed or non-mappable FASTA files.
    """
    n_loci = len(starts)
    n_bytes = (width + 7) // 8
    repeat_bits = np.empty((n_loci, n_bytes), dtype=np.uint8)
    if n_loci == 0:
        return repeat_bits

    fasta = pyfaidx.Fasta(os.fspath(genome_fa), one_based_attributes=False)
    try:
        faidx = fasta.faidx
        used_mmap = False
        if not getattr(faidx, "_bgzf", False):
            codes, unique_chroms = pd.factorize(np.asarray(chroms, dtype=object))
            records = [faidx.index[str(name)] for name in unique_chroms]
            offsets = np.array([r.offset for r in records], dtype=np.int64)[codes]
            line_bases = np.array([r.lenc for r in records], dtype=np.int64)[codes]
            line_bytes = np.array([r.lenb for r in records], dtype=np.int64)[codes]

            if (
                (starts >= 0).all()
                and (offsets >= 0).all()
                and (line_bases >= 1).all()
                and (line_bytes >= line_bases).all()
            ):
                try:
                    fasta_map = mmap.mmap(
                        faidx.file.fileno(), 0, access=mmap.ACCESS_READ
                    )
                except (AttributeError, OSError, ValueError):
                    fasta_map = None

                if fasta_map is not None:
                    try:
                        fasta_buf = np.frombuffer(fasta_map, dtype=np.uint8)
                        buf_len = len(fasta_buf)
                        pos_offsets = np.arange(width, dtype=np.int64)[None, :]
                        mmap_ok = True
                        for c in range(0, n_loci, chunk_size):
                            end_c = min(c + chunk_size, n_loci)
                            s = starts[c:end_c, None]
                            lenc = line_bases[c:end_c, None]
                            lenb = line_bytes[c:end_c, None]
                            off = offsets[c:end_c, None]
                            b = s + pos_offsets
                            pos = off + (b // lenc) * lenb + (b % lenc)
                            if pos.max() >= buf_len:
                                mmap_ok = False
                                break
                            raw = fasta_buf[pos]
                            is_lower = (raw >= 97) & (raw <= 122)
                            repeat_bits[c:end_c] = np.packbits(is_lower, axis=1)
                        del fasta_buf
                        used_mmap = mmap_ok
                    finally:
                        fasta_map.close()

        if not used_mmap:
            for i in range(n_loci):
                seq_str = fasta[str(chroms[i])][int(starts[i]) : int(starts[i]) + width].seq
                raw = np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)
                is_lower = (raw >= 97) & (raw <= 122)
                repeat_bits[i] = np.packbits(is_lower)
    finally:
        fasta.close()

    return repeat_bits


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
    cache_dir,
    peak_file,
    genome_fa,
    chrom_list,
    seq_len,
    max_jitter,
    is_narrowpeak,
    with_repeats,
):
    """Build a deterministic cache subdirectory keyed on input files and parameters."""
    peak_abs = os.path.abspath(os.fspath(peak_file))
    genome_abs = os.path.abspath(os.fspath(genome_fa))
    peak_stat = os.stat(peak_abs)
    genome_stat = os.stat(genome_abs)
    payload = {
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
        "with_repeats": bool(with_repeats),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return os.path.join(cache_dir, f"packed_{digest}"), payload


def _load_or_build_packed(
    peak_file,
    genome_fa,
    chrom_list,
    seq_len,
    max_jitter,
    is_narrowpeak,
    with_repeats,
    n_jobs=4,
    cache_dir=None,
    mmap_cache=True,
    verbose=False,
):
    """Extract loci into a tangermeme PackedSequence (+ optional 1-bit repeat mask)."""
    cache_path = None
    cache_meta = None
    if cache_dir is not None:
        cache_path, cache_meta = _cache_subdir(
            cache_dir,
            peak_file,
            genome_fa,
            chrom_list,
            seq_len,
            max_jitter,
            is_narrowpeak,
            with_repeats,
        )
        meta_file = os.path.join(cache_path, "cache_meta.json")
        seqs_dir = os.path.join(cache_path, "seqs")
        rep_file = os.path.join(cache_path, "repeat_bits.npy")
        if os.path.exists(meta_file) and os.path.exists(os.path.join(seqs_dir, "meta.json")):
            if (not with_repeats) or os.path.exists(rep_file):
                seqs = PackedSequence.load(seqs_dir, mmap=mmap_cache)
                repeat_bits = (
                    np.load(rep_file, mmap_mode="r" if mmap_cache else None)
                    if with_repeats
                    else None
                )
                return seqs, repeat_bits, None

    peak_data = _read_regions_table(peak_file, chrom_list)
    mids = _compute_midpoints(peak_data, is_narrowpeak=is_narrowpeak)
    loci_df = pd.DataFrame(
        {
            "chrom": peak_data[0].to_numpy(),
            "start": mids,
            "end": mids,
        }
    )

    seqs, kept_mask = extract_loci(
        loci=loci_df,
        sequences=genome_fa,
        in_window=seq_len,
        max_jitter=max_jitter,
        summits=False,
        alphabet=_ALPHABET,
        ignore=_IGNORE_IUPAC,
        return_mask=True,
        return_packed=True,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    kept_np = kept_mask.numpy()
    repeat_bits = None
    if with_repeats:
        width = seq_len + 2 * max_jitter
        kept_chroms = loci_df["chrom"].to_numpy()[kept_np]
        kept_starts = mids[kept_np] - (seq_len // 2) - max_jitter
        repeat_bits = _extract_repeat_bits(genome_fa, kept_chroms, kept_starts, width)

    if cache_path is not None:
        os.makedirs(cache_path, exist_ok=True)
        seqs.save(os.path.join(cache_path, "seqs"))
        if with_repeats:
            rep_tmp = os.path.join(cache_path, f"repeat_bits.{os.getpid()}.tmp.npy")
            np.save(rep_tmp, repeat_bits)
            os.replace(rep_tmp, os.path.join(cache_path, "repeat_bits.npy"))
        meta_tmp = os.path.join(cache_path, f"cache_meta.{os.getpid()}.tmp.json")
        with open(meta_tmp, "w") as f:
            json.dump(cache_meta, f, indent=2)
        os.replace(meta_tmp, os.path.join(cache_path, "cache_meta.json"))
        if mmap_cache:
            seqs = PackedSequence.load(os.path.join(cache_path, "seqs"), mmap=True)
            if with_repeats:
                repeat_bits = np.load(
                    os.path.join(cache_path, "repeat_bits.npy"), mmap_mode="r"
                )

    return seqs, repeat_bits, (peak_data, kept_np)


class _PackedPeakDataset(Dataset):
    """Base Dataset backed by tangermeme.utils.PackedSequence (2 bits/base)."""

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

        self.seqs, self.repeat_bits, _ = _load_or_build_packed(
            peak_file=peak_file,
            genome_fa=genome_fa,
            chrom_list=self.chrom_list,
            seq_len=self.seq_len,
            max_jitter=self._max_jitter,
            is_narrowpeak=is_narrowpeak,
            with_repeats=self._with_repeats,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            mmap_cache=mmap_cache,
            verbose=verbose,
        )

    def __len__(self):
        return len(self.seqs)

    def _decode_batch(self, indices):
        batch_size = len(indices)
        # Single vectorized Numba unpack for the entire batch
        codes = self.seqs[indices].to_codes().to(torch.long)

        if self.mode == "train" and self._max_jitter > 0:
            offsets = torch.randint(0, 2 * self._max_jitter + 1, (batch_size,))
            pos = offsets[:, None] + torch.arange(self.seq_len, dtype=torch.long)[None, :]
            seqs = codes.gather(1, pos)
        else:
            pos = None
            seqs = codes[:, : self.seq_len]

        repeats = None
        if self._with_repeats:
            bits = np.asarray(self.repeat_bits[indices])
            unpacked = np.unpackbits(bits, axis=1)[:, : self._width]
            if pos is not None:
                raw_rep = unpacked[np.arange(batch_size)[:, None], pos.numpy()]
            else:
                raw_rep = unpacked[:, : self.seq_len]

            if self.min_stretch > 0:
                rep_arr = np.zeros_like(raw_rep)
                # Fast-path: only scan rows that can possibly contain a stretch > min_stretch
                candidate_rows = np.flatnonzero(raw_rep.sum(axis=1) > self.min_stretch)
                for r in candidate_rows:
                    rep_arr[r] = _stretch_repeat_mask_1d(raw_rep[r], self.min_stretch)
            else:
                rep_arr = raw_rep.copy()

            repeats = torch.from_numpy(rep_arr).to(torch.long)

        if self.mode == "train" and self._rev_comp_prob > 0.0:
            rc_mask = torch.rand(batch_size) < self._rev_comp_prob
            if rc_mask.any():
                seqs[rc_mask] = _RC_LUT[seqs[rc_mask]].flip(1)
                if repeats is not None:
                    repeats[rc_mask] = repeats[rc_mask].flip(1)

        if self._with_repeats:
            return seqs, repeats
        return seqs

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


class NarrowpeakDataset(_PackedPeakDataset):
    """Dataset class for narrowPeak (10-column) data backed by tangermeme PackedSequence."""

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


class BedDataset(_PackedPeakDataset):
    """Dataset class for BED (3-column) data backed by tangermeme PackedSequence."""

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


class NarrowpeakDatasetWithRepeatMasking(_PackedPeakDataset):
    """narrowPeak Dataset with soft-masked repeat tracking backed by tangermeme PackedSequence."""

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


class BedDatasetWithRepeatMasking(_PackedPeakDataset):
    """BED Dataset with soft-masked repeat tracking backed by tangermeme PackedSequence."""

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
    """Component-grouped BED Dataset backed by tangermeme PackedSequence."""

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
        self.chrom_list = list(chrom_list)

        peak_data = _read_regions_table(peak_file, self.chrom_list)
        mids = _compute_midpoints(peak_data, is_narrowpeak=False)
        loci_df = pd.DataFrame(
            {"chrom": peak_data[0].to_numpy(), "start": mids, "end": mids}
        )
        self.seqs, kept_mask = extract_loci(
            loci=loci_df,
            sequences=genome_fa,
            in_window=self.seq_len,
            max_jitter=self._max_jitter,
            summits=False,
            alphabet=_ALPHABET,
            ignore=_IGNORE_IUPAC,
            return_mask=True,
            return_packed=True,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        kept_df = peak_data.loc[kept_mask.numpy()].reset_index(drop=True)
        component_col = kept_df.columns[-1]
        self.assignments = {}
        for seq_idx, comp in enumerate(kept_df[component_col].values):
            self.assignments.setdefault(comp, []).append(seq_idx)
        self.component_list = list(self.assignments.keys())

    def __len__(self):
        return len(self.component_list)

    def _decode_indices(self, seq_indices):
        batch_size = len(seq_indices)
        codes = self.seqs[seq_indices].to_codes().to(torch.long)
        if self.mode == "train" and self._max_jitter > 0:
            offsets = torch.randint(0, 2 * self._max_jitter + 1, (batch_size,))
            pos = offsets[:, None] + torch.arange(self.seq_len, dtype=torch.long)[None, :]
            seqs = codes.gather(1, pos)
        else:
            seqs = codes[:, : self.seq_len]

        if self.mode == "train" and self._rev_comp_prob > 0.0:
            rc_mask = torch.rand(batch_size) < self._rev_comp_prob
            if rc_mask.any():
                seqs[rc_mask] = _RC_LUT[seqs[rc_mask]].flip(1)
        return seqs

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
