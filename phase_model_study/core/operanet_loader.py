"""
Loader for OPERAnet WiFi CSI files (wificsi1_expXXX.mat, MATLAB v7.3 'table').

Reads WITHOUT MATLAB:
  * the 270 complex CSI columns  tx{1..3}rx{1..3}_sub{1..30}   -> csi[N, link, subcarrier]
  * the text columns (timestamp, activity, exp_no, person_id, room_no, ...), which MATLAB stores
    as 'string' objects inside #subsystem#/MCOS. Their serialised layout (uint64 words) is:
        [version, ndims, dim_1 .. dim_ndims, len_1 .. len_n, UTF-16 code units packed 4 per word]
    (verified on exp002: e.g. exp_no -> 7 chars/row, person_id 'One' -> 3, room_no -> 1).

Usage:
    from core.operanet_loader import load_operanet
    d = load_operanet("wificsi1_exp002.mat")              # all 9 tx-rx links
    d = load_operanet("wificsi1_exp003.mat", links=["tx1rx1", "tx1rx2", "tx1rx3"])
    d["csi"].shape   -> (N, n_links, 30) complex64
    d["activity"]    -> (N,) array of str
"""

import re
from collections import Counter

import h5py
import numpy as np

KNOWN_ACTIVITIES = {"background", "walk", "sit", "stand", "liedown", "standfromlie",
                    "standff", "bodyrotate", "noactivity"}
_CSI_RE = re.compile(r"^(tx\d)(rx\d)_sub(\d+)$")
_TIME_RE = re.compile(r"^\s*\d{1,2}:\d{2}:\d{2}")


# ----------------------------------------------------------------------------- helpers
def _text(ds):
    return "".join(chr(c) for c in np.asarray(ds[()]).ravel())


def decode_matlab_string_array(words):
    """Decode a MATLAB 'string' array serialised as uint64 words. Returns np.array of str or None."""
    w = np.asarray(words).ravel().astype(np.uint64)
    if w.size < 4:
        return None
    nd = int(w[1])
    if nd < 1 or nd > 8 or w.size < 2 + nd:
        return None
    dims = [int(x) for x in w[2:2 + nd]]
    n = int(np.prod(dims))
    if n <= 0 or w.size < 2 + nd + n:
        return None
    lens = w[2 + nd:2 + nd + n]
    missing = lens > np.uint64(1 << 40)              # MATLAB <missing> uses a huge sentinel
    lens = np.where(missing, 0, lens).astype(np.int64)
    total = int(lens.sum())
    codes = w[2 + nd + n:].astype("<u8").view("<u2")
    if codes.size < total:
        return None
    text = codes[:total].tobytes().decode("utf-16-le", errors="replace")
    ends = np.cumsum(lens)
    starts = ends - lens
    out = np.array([text[s:e] for s, e in zip(starts, ends)], dtype=object)
    out[missing] = None
    return out


def _find_table_cells(h):
    """Locate the table's column-name cell and column-data cell inside #subsystem#/MCOS."""
    mcos = h["#subsystem#/MCOS"][()].ravel()
    names_ref = data_ref = None
    for ref in mcos:
        obj = h[ref]
        if not isinstance(obj, h5py.Dataset) or obj.dtype != object:
            continue
        cells = obj[()].ravel()
        if len(cells) < 10:
            continue
        first = h[cells[0]]
        last = h[cells[-1]]
        if isinstance(first, h5py.Dataset) and first.dtype == np.uint16:
            names_ref = ref                                   # cell of column names (char)
        elif isinstance(last, h5py.Dataset) and last.dtype.names == ("real", "imag"):
            data_ref = ref                                    # cell of column data
    if names_ref is None or data_ref is None:
        raise RuntimeError("could not find the table's column-name / column-data cells")
    names = [_text(h[r]) for r in h[names_ref][()].ravel()]
    data_cells = h[data_ref][()].ravel()
    if len(names) != len(data_cells):
        raise RuntimeError(f"{len(names)} column names but {len(data_cells)} data columns")
    return mcos, names, data_cells


def _decode_text_columns(h, mcos, names, data_cells, n_rows):
    """Text columns are MCOS object handles; their values sit in the FileWrapper cell."""
    text_cols = [i for i, r in enumerate(data_cells)
                 if h[r].dtype == np.uint32 and h[r].size == 6]
    # candidate string arrays in the FileWrapper (skip metadata entries 0 and 1)
    decoded = {}
    for k in range(2, len(mcos)):
        obj = h[mcos[k]]
        if isinstance(obj, h5py.Dataset) and obj.dtype == np.uint64 and obj.size > 4:
            arr = decode_matlab_string_array(obj[()])
            if arr is not None and len(arr) == n_rows:
                decoded[k] = arr

    def is_time(v):
        return v is not None and bool(_TIME_RE.match(str(v[0])))

    def plausible(res):
        act = res.get("activity")
        if "activity" in res and not set(Counter(act[:200000])).issubset(KNOWN_ACTIVITIES | {None}):
            return False
        exp = res.get("exp_no")
        if exp is not None and not str(exp[0]).lower().startswith("exp"):
            return False
        if "timestamp" in res and not is_time(res["timestamp"]):
            return False
        return True

    # 1st choice: object id inside the uint32 handle -> FileWrapper index (id + 1)
    by_id = {}
    for i in text_cols:
        handle = np.asarray(h[data_cells[i]][()]).ravel()
        k = int(handle[4]) + 1
        if k in decoded:
            by_id[names[i]] = decoded[k]
    if len(by_id) == len(text_cols) and plausible(by_id):
        return by_id
    # 2nd choice: assign in order of appearance in the FileWrapper
    ordered = [decoded[k] for k in sorted(decoded)]
    by_order = {names[i]: ordered[j] for j, i in enumerate(text_cols) if j < len(ordered)}
    if plausible(by_order):
        return by_order
    # 3rd choice: recognise the columns by their content
    by_content = {}
    for arr in decoded.values():
        if is_time(arr):
            by_content["timestamp"] = arr
        elif str(arr[0]).lower().startswith("exp"):
            by_content["exp_no"] = arr
        elif set(Counter(arr[:200000])).issubset(KNOWN_ACTIVITIES | {None}):
            by_content["activity"] = arr
    if by_content and plausible(by_content):
        return {**(by_id or by_order), **by_content}
    # last resort: return whatever the id mapping found; caller falls back on content
    return by_id or by_order


# ----------------------------------------------------------------------------- main API
def load_operanet(path, links=None, dtype=np.complex64, verbose=True):
    """
    links: e.g. ["tx1rx1", "tx1rx2"]; None = all links found.
    Returns dict: csi (N, L, 30), link_names, subcarriers, activity, timestamp_raw, person_id,
                  room_no, exp_no, text_columns (dict of every decoded text column), n_rows.
    """
    with h5py.File(path, "r") as h:
        mcos, names, data_cells = _find_table_cells(h)

        csi_cols = {}
        for i, nm in enumerate(names):
            m = _CSI_RE.match(nm)
            if m:
                csi_cols[(m.group(1) + m.group(2), int(m.group(3)))] = i
        all_links = sorted({k[0] for k in csi_cols})
        use_links = all_links if links is None else [l for l in links if l in all_links]
        subs = sorted({k[1] for k in csi_cols})
        if not use_links:
            raise ValueError(f"none of {links} found; available links: {all_links}")

        n_rows = int(np.prod(h[data_cells[csi_cols[(use_links[0], subs[0])]]].shape))
        csi = np.empty((n_rows, len(use_links), len(subs)), dtype=dtype)
        for li, link in enumerate(use_links):
            for si, s in enumerate(subs):
                raw = h[data_cells[csi_cols[(link, s)]]][()].ravel()
                csi[:, li, si] = raw["real"] + 1j * raw["imag"]
            if verbose:
                print(f"  loaded {link} ({li + 1}/{len(use_links)})", flush=True)

        text = _decode_text_columns(h, mcos, names, data_cells, n_rows)

    activity = text.get("activity")
    if activity is None:  # content-based fallback
        for v in text.values():
            if set(Counter(v)).issubset(KNOWN_ACTIVITIES | {None}):
                activity = v
                break
    if activity is None:
        if "person_id" not in text:
            # Background recordings (empty room: exp001, exp019, exp034, exp055) carry only
            # timestamp and exp_no columns. Every row is then labelled "background".
            activity = ["background"] * n_rows
        else:
            raise RuntimeError(f"could not identify the activity column; decoded: {list(text)}")

    out = dict(
        csi=csi, link_names=use_links, subcarriers=subs, n_rows=n_rows,
        activity=np.asarray(activity, dtype=object),
        timestamp_raw=text.get("timestamp"),
        person_id=text.get("person_id"), room_no=text.get("room_no"), exp_no=text.get("exp_no"),
        text_columns=text,
    )
    if verbose:
        c = Counter(out["activity"])
        print(f"  rows: {n_rows}, links: {use_links}, subcarriers: {len(subs)}")
        print(f"  activity labels: {dict(c)}")
        for k in ("exp_no", "person_id", "room_no", "timestamp"):
            v = text.get(k)
            if v is not None:
                print(f"  {k}: first={v[0]!r} last={v[-1]!r} unique={len(set(v[:50000]))}")
    return out


def estimate_sampling_rate(timestamp_raw, default=1600.0):
    """Packets per second from the timestamp column (numeric ms, or HH:MM:SS(.fff)). Falls back."""
    if timestamp_raw is None:
        return default, "default (no timestamp column)"
    ts = timestamp_raw
    try:
        t = np.array([float(x) for x in ts[:20000]])
        dt = np.median(np.diff(t))
        scale = 1e-3 if dt > 1e-2 or t[0] > 1e9 else 1.0      # ms timestamps
        fs = 1.0 / (dt * scale) if dt > 0 else default
        if 50 < fs < 20000:
            return float(fs), "from numeric timestamps"
    except (TypeError, ValueError):
        pass
    try:
        def secs(s):
            hh, mm, ss = s.strip().split(":")[-3:]
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
        t = np.array([secs(x) for x in ts[:20000]])
        span = t[-1] - t[0]
        if span > 0:
            fs = (len(t) - 1) / span
            if 50 < fs < 20000:
                return float(fs), "from clock-time timestamps"
    except Exception:
        pass
    return default, "default (timestamps not parseable)"
