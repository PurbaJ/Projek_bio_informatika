#!/usr/bin/env python3
"""
spike_nw.py
Penjajaran global gen Spike SARS-CoV-2 antar-varian dengan algoritma
Needleman-Wunsch (versi affine gap / Gotoh) dan identifikasi mutasi.

Konvensi skor (SEMUA penalti ditulis POSITIF di command line):
  - match            : skor +match
  - mismatch         : skor -mismatch
  - gap sepanjang k  : biaya = gap_open + (k-1) * gap_extend
    (gap_open >= gap_extend; jika sama -> linear gap Needleman-Wunsch klasik)
  - karakter di luar alfabet (mis. N pada DNA, X pada protein) diberi skor 0.

Contoh:
  python spike_nw.py --ref data/wuhan.fasta \
      --query data/alpha.fasta data/delta.fasta data/omicron.fasta \
      --outdir hasil
"""
import argparse
import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

NEG = -10 ** 8                       # "minus tak hingga" yang aman untuk int32
DNA = "ACGT"
PROT = "ACDEFGHIKLMNPQRSTVWY"

# Tabel kodon standar (urutan basis T, C, A, G)
CODON_TABLE = dict(zip(
    (a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"))


# --------------------------------------------------------------------------
# 1. Input
# --------------------------------------------------------------------------
def read_fasta(path):
    """Baca rekaman FASTA pertama. Kembalikan (nama, sekuens huruf besar)."""
    name, seq = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    break
                name = line[1:].split()[0]
            else:
                seq.append(line)
    if name is None:
        raise ValueError(f"{path}: bukan berkas FASTA")
    s = "".join(seq).upper().replace("U", "T").replace("-", "").replace(" ", "")
    return name, s


def translate(nt):
    """Translasi nukleotida -> protein ('X' bila kodon mengandung basis ambigu)."""
    aa = []
    for i in range(0, len(nt) - len(nt) % 3, 3):
        aa.append(CODON_TABLE.get(nt[i:i + 3], "X"))
    return "".join(aa)


# --------------------------------------------------------------------------
# 2. Needleman-Wunsch dengan affine gap (Gotoh): tiga matriks H, E, F
#    H[i][j] : skor terbaik penjajaran a[:i] vs b[:j]
#    E[i][j] : skor terbaik yang berakhir dengan gap di b (menghabiskan a[i-1])
#    F[i][j] : skor terbaik yang berakhir dengan gap di a (menghabiskan b[j-1])
# --------------------------------------------------------------------------
def _scorer(match, mismatch, alphabet):
    valid = set(alphabet)

    def s(x, y):
        if x not in valid or y not in valid:
            return 0
        return match if x == y else -mismatch
    return s


def fill_python(a, b, match, mismatch, gap_open, gap_extend, alphabet):
    """Versi murni Python: mudah dibaca, dipakai sebagai referensi/validasi."""
    n, m = len(a), len(b)
    s = _scorer(match, mismatch, alphabet)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    E = [[NEG] * (m + 1) for _ in range(n + 1)]
    F = [[NEG] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        H[i][0] = E[i][0] = -(gap_open + (i - 1) * gap_extend)
    for j in range(1, m + 1):
        H[0][j] = F[0][j] = -(gap_open + (j - 1) * gap_extend)
    for i in range(1, n + 1):
        ai, Hi, Hp, Ei, Ep, Fi = a[i - 1], H[i], H[i - 1], E[i], E[i - 1], F[i]
        for j in range(1, m + 1):
            e = max(Ep[j] - gap_extend, Hp[j] - gap_open)
            f = max(Fi[j - 1] - gap_extend, Hi[j - 1] - gap_open)
            d = Hp[j - 1] + s(ai, b[j - 1])
            Ei[j], Fi[j], Hi[j] = e, f, max(d, e, f)
    return H, E, F


def fill_numpy(a, b, match, mismatch, gap_open, gap_extend, alphabet):
    """Versi NumPy: satu baris per iterasi (vektorisasi). Hasil identik dg fill_python.
    Gap horizontal (F) dihitung dengan prefix-maximum (np.maximum.accumulate)."""
    n, m = len(a), len(b)
    lut = np.full(256, 255, np.uint8)
    for k, ch in enumerate(alphabet):
        lut[ord(ch)] = k
    A = lut[np.frombuffer(a.encode("ascii"), np.uint8)]
    B = lut[np.frombuffer(b.encode("ascii"), np.uint8)]
    b_invalid = B == 255

    H = np.empty((n + 1, m + 1), np.int32)
    E = np.full((n + 1, m + 1), NEG, np.int32)
    F = np.full((n + 1, m + 1), NEG, np.int32)
    j = np.arange(m + 1, dtype=np.int32)
    ext_j = j * np.int32(gap_extend)
    H[0, :] = -(gap_open + (j - 1) * gap_extend)
    H[0, 0] = 0
    F[0, 1:] = H[0, 1:]

    for i in range(1, n + 1):
        Hp, Ep = H[i - 1], E[i - 1]
        Ei = np.maximum(Ep - gap_extend, Hp - gap_open)
        if A[i - 1] == 255:
            sc = np.zeros(m, np.int32)
        else:
            sc = np.where(B == A[i - 1], match, -mismatch).astype(np.int32)
            sc[b_invalid] = 0
        T = np.empty(m + 1, np.int32)
        T[0] = -(gap_open + (i - 1) * gap_extend)
        T[1:] = np.maximum(Hp[:-1] + sc, Ei[1:])
        Ei[0] = T[0]
        G = np.maximum.accumulate(T + ext_j)             # T[k] + k*ext
        Fi = np.full(m + 1, NEG, np.int32)
        Fi[1:] = G[:-1] - gap_open - (j[1:] - 1) * gap_extend
        H[i] = np.maximum(T, Fi)
        E[i], F[i] = Ei, Fi
    return H, E, F


def traceback(a, b, H, E, F, match, mismatch, gap_open, gap_extend, alphabet):
    """Telusur balik. Prioritas diagonal -> gap tergeser ke KIRI (left-aligned)."""
    s = _scorer(match, mismatch, alphabet)
    i, j, state = len(a), len(b), "H"
    ra, rb = [], []
    while i > 0 or j > 0:
        if i == 0:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
        elif j == 0:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        elif state == "H":
            h = int(H[i][j])
            if h == int(H[i - 1][j - 1]) + s(a[i - 1], b[j - 1]):
                ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
            elif h == int(E[i][j]):
                state = "E"
            else:
                state = "F"
        elif state == "E":                       # gap di b, makan a[i-1]
            ra.append(a[i - 1]); rb.append("-")
            if int(E[i][j]) != int(E[i - 1][j]) - gap_extend:
                state = "H"
            i -= 1
        else:                                    # state F: gap di a, makan b[j-1]
            ra.append("-"); rb.append(b[j - 1])
            if int(F[i][j]) != int(F[i][j - 1]) - gap_extend:
                state = "H"
            j -= 1
    return "".join(reversed(ra)), "".join(reversed(rb))


def score_alignment(ra, rb, match, mismatch, gap_open, gap_extend, alphabet):
    """Hitung ulang skor dari hasil penjajaran (untuk verifikasi independen)."""
    s = _scorer(match, mismatch, alphabet)
    total, run = 0, None
    for x, y in zip(ra, rb):
        if x == "-" or y == "-":
            kind = "a" if x == "-" else "b"
            total -= gap_extend if run == kind else gap_open
            run = kind
        else:
            run = None
            total += s(x, y)
    return total


def align(a, b, match=2, mismatch=3, gap_open=7, gap_extend=2,
          alphabet=DNA, engine="numpy"):
    if gap_open < gap_extend:
        raise ValueError("gap_open harus >= gap_extend")
    fill = fill_numpy if engine == "numpy" else fill_python
    H, E, F = fill(a, b, match, mismatch, gap_open, gap_extend, alphabet)
    ra, rb = traceback(a, b, H, E, F, match, mismatch, gap_open, gap_extend, alphabet)
    return {"ref_aln": ra, "qry_aln": rb, "score": int(H[len(a)][len(b)])}


# --------------------------------------------------------------------------
# 3. Identifikasi mutasi dari hasil penjajaran
# --------------------------------------------------------------------------
def call_events(ref_aln, qry_aln, alphabet):
    """Substitusi / delesi / insersi relatif terhadap referensi (posisi 1-based
    pada sekuens referensi TANPA gap). Posisi dengan karakter ambigu dilewati."""
    ev, rp, i, L, ambiguous = [], 0, 0, len(ref_aln), 0
    valid = set(alphabet)
    while i < L:
        r, q = ref_aln[i], qry_aln[i]
        if r != "-" and q != "-":
            rp += 1
            if r != q:
                if r in valid and q in valid:
                    ev.append({"type": "SUB", "pos": rp, "ref": r, "alt": q})
                else:
                    ambiguous += 1
            i += 1
        elif q == "-":
            start, seq = rp + 1, []
            while i < L and qry_aln[i] == "-" and ref_aln[i] != "-":
                rp += 1; seq.append(ref_aln[i]); i += 1
            ev.append({"type": "DEL", "pos": start, "end": rp,
                       "seq": "".join(seq), "length": len(seq)})
        else:
            seq = []
            while i < L and ref_aln[i] == "-" and qry_aln[i] != "-":
                seq.append(qry_aln[i]); i += 1
            ev.append({"type": "INS", "pos": rp, "seq": "".join(seq),
                       "length": len(seq)})            # disisipkan SETELAH pos
    return ev, ambiguous


def codon_effects(ref_nt, ref_aln, qry_aln):
    """Efek tiap kodon referensi yang berubah (tanpa indel): silent/missense/nonsense.
    Memakai kodon utuh, sehingga >1 substitusi dalam satu kodon ditangani benar."""
    qmap, ins_in = [], set()
    for r, q in zip(ref_aln, qry_aln):
        if r != "-":
            qmap.append(q)
        else:
            ins_in.add(len(qmap))
    out = {}
    for c in range(len(ref_nt) // 3):
        p = 3 * c
        rc, qc = ref_nt[p:p + 3], "".join(qmap[p:p + 3])
        if rc == qc or "-" in qc or (p + 1 in ins_in) or (p + 2 in ins_in):
            continue
        if any(x not in DNA for x in rc + qc):
            continue
        ra, qa = CODON_TABLE[rc], CODON_TABLE[qc]
        effect = "silent" if ra == qa else ("nonsense" if qa == "*" else "missense")
        out[c + 1] = {"ref_codon": rc, "alt_codon": qc, "ref_aa": ra,
                      "alt_aa": qa, "effect": effect, "label": f"{ra}{c + 1}{qa}"}
    return out


def annotate_nt(events, effects, offset):
    rows = []
    for e in events:
        if e["type"] == "SUB":
            c = (e["pos"] - 1) // 3 + 1
            eff = effects.get(c)
            rows.append({
                "type": "SUB", "ref_pos": e["pos"], "genome_pos": e["pos"] + offset,
                "change": f"{e['ref']}{e['pos'] + offset}{e['alt']}",
                "aa_change": eff["label"] if eff else "",
                "effect": eff["effect"] if eff else "dalam/dekat indel atau ambigu",
                "note": ""})
        elif e["type"] == "DEL":
            s, t, n = e["pos"], e["end"], e["length"]
            frame = "in-frame" if n % 3 == 0 else "frameshift"
            aligned = (s - 1) % 3 == 0
            aa = ""
            if n % 3 == 0 and aligned:
                a1, a2 = (s - 1) // 3 + 1, t // 3
                aa = f"del{a1}" if a1 == a2 else f"del{a1}-{a2}"
            rows.append({
                "type": "DEL", "ref_pos": f"{s}-{t}",
                "genome_pos": f"{s + offset}-{t + offset}",
                "change": f"del {n} nt ({e['seq'] if n <= 12 else e['seq'][:12] + '...'})",
                "aa_change": aa, "effect": frame,
                "note": "" if aligned or n % 3 else "tidak sejajar kodon: lihat hasil tingkat protein"})
        else:
            p, n = e["pos"], e["length"]
            frame = "in-frame" if n % 3 == 0 else "frameshift"
            aa = ""
            if n % 3 == 0 and p % 3 == 0:
                aa = f"ins{p // 3}_{p // 3 + 1}{translate(e['seq'])}"
            rows.append({
                "type": "INS", "ref_pos": f"setelah {p}",
                "genome_pos": f"setelah {p + offset}",
                "change": f"ins {n} nt ({e['seq'] if n <= 12 else e['seq'][:12] + '...'})",
                "aa_change": aa, "effect": frame,
                "note": "" if p % 3 == 0 or n % 3 else "tidak sejajar kodon: lihat hasil tingkat protein"})
    return rows


def aa_label(e):
    if e["type"] == "SUB":
        return f"{e['ref']}{e['pos']}{e['alt']}"
    if e["type"] == "DEL":
        return f"del{e['pos']}" if e["pos"] == e["end"] else f"del{e['pos']}-{e['end']}"
    return f"ins{e['pos']}_{e['pos'] + 1}{e['seq']}"


# --------------------------------------------------------------------------
# 4. Statistik dan keluaran
# --------------------------------------------------------------------------
def stats(ra, rb):
    L = len(ra)
    matches = sum(1 for x, y in zip(ra, rb) if x == y and x != "-")
    mism = sum(1 for x, y in zip(ra, rb) if "-" not in (x, y) and x != y)
    gap_cols = sum(1 for x, y in zip(ra, rb) if "-" in (x, y))
    opens, prev = 0, None
    for x, y in zip(ra, rb):
        kind = "a" if x == "-" else ("b" if y == "-" else None)
        if kind and kind != prev:
            opens += 1
        prev = kind
    return {"aln_length": L, "matches": matches, "mismatches": mism,
            "gap_columns": gap_cols, "gap_opens": opens,
            "identity_pct": round(100 * matches / L, 3)}


def format_alignment(ra, rb, width=60):
    lines, rp, qp = [], 0, 0
    for s in range(0, len(ra), width):
        a, b = ra[s:s + width], rb[s:s + width]
        mid = "".join("|" if x == y and x != "-" else (" " if "-" in (x, y) else "." )
                      for x, y in zip(a, b))
        r0, q0 = rp + 1, qp + 1
        rp += sum(c != "-" for c in a)
        qp += sum(c != "-" for c in b)
        lines += [f"Ref {r0:>6} {a} {rp}", f"           {mid}", f"Qry {q0:>6} {b} {qp}", ""]
    return "\n".join(lines)


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def process_variant(label, ref_nt, qry_nt, args, outdir):
    res = {"variant": label}
    params = dict(match=args.match, mismatch=args.mismatch,
                  gap_open=args.gap_open, gap_extend=args.gap_extend,
                  engine=args.engine)
    if args.trace_memory:
        tracemalloc.start()

    # ---- tingkat nukleotida ----
    t0 = time.perf_counter()
    r = align(ref_nt, qry_nt, alphabet=DNA, **params)
    res["nt_seconds"] = round(time.perf_counter() - t0, 3)
    if args.trace_memory:
        res["nt_peak_MB"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 1)
        tracemalloc.stop()
    ra, rb = r["ref_aln"], r["qry_aln"]
    check = score_alignment(ra, rb, args.match, args.mismatch, args.gap_open,
                            args.gap_extend, DNA)
    assert check == r["score"], "skor penjajaran tidak konsisten dengan matriks DP"
    res.update({"nt_score": r["score"], "ref_len_nt": len(ref_nt), "qry_len_nt": len(qry_nt)})
    res.update({f"nt_{k}": v for k, v in stats(ra, rb).items()})
    ev, amb = call_events(ra, rb, DNA)
    rows = annotate_nt(ev, codon_effects(ref_nt, ra, rb), args.offset)
    res["nt_ambiguous_positions"] = amb
    res["nt_n_sub"] = sum(e["type"] == "SUB" for e in ev)
    res["nt_n_indel"] = sum(e["type"] != "SUB" for e in ev)
    res["nt_n_missense"] = sum(x["effect"] == "missense" for x in rows)
    res["nt_n_silent"] = sum(x["effect"] == "silent" for x in rows)
    (outdir / f"{label}_nt_alignment.txt").write_text(format_alignment(ra, rb))
    write_csv(outdir / f"{label}_nt_mutations.csv", rows,
              ["type", "ref_pos", "genome_pos", "change", "aa_change", "effect", "note"])

    # ---- tingkat protein ----
    ref_aa, qry_aa = translate(ref_nt).rstrip("*"), translate(qry_nt).rstrip("*")
    t0 = time.perf_counter()
    r2 = align(ref_aa, qry_aa, alphabet=PROT, **params)
    res["aa_seconds"] = round(time.perf_counter() - t0, 3)
    ra2, rb2 = r2["ref_aln"], r2["qry_aln"]
    res.update({"aa_score": r2["score"], "ref_len_aa": len(ref_aa), "qry_len_aa": len(qry_aa)})
    res.update({f"aa_{k}": v for k, v in stats(ra2, rb2).items()})
    ev2, _ = call_events(ra2, rb2, PROT)
    aa_rows = [{"type": e["type"], "pos": e["pos"], "label": aa_label(e)} for e in ev2]
    (outdir / f"{label}_aa_alignment.txt").write_text(format_alignment(ra2, rb2))
    write_csv(outdir / f"{label}_aa_mutations.csv", aa_rows, ["type", "pos", "label"])
    res["aa_n_sub"] = sum(e["type"] == "SUB" for e in ev2)
    res["aa_n_indel"] = sum(e["type"] != "SUB" for e in ev2)
    return res, {(e["pos"], aa_label(e)) for e in ev2}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="FASTA CDS gen S referensi (Wuhan-Hu-1)")
    p.add_argument("--query", required=True, nargs="+", help="FASTA CDS gen S varian uji")
    p.add_argument("--labels", nargs="+", help="label varian (default: nama berkas)")
    p.add_argument("--outdir", default="hasil")
    p.add_argument("--match", type=int, default=2)
    p.add_argument("--mismatch", type=int, default=3, help="penalti (positif)")
    p.add_argument("--gap-open", type=int, default=7, help="penalti gap residu pertama")
    p.add_argument("--gap-extend", type=int, default=2, help="penalti residu gap berikutnya")
    p.add_argument("--engine", choices=["numpy", "python"], default="numpy")
    p.add_argument("--offset", type=int, default=21562,
                   help="offset koordinat genom (Wuhan-Hu-1 NC_045512.2: gen S mulai 21563)")
    p.add_argument("--trace-memory", action="store_true")
    args = p.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ref_name, ref_nt = read_fasta(args.ref)
    if len(ref_nt) % 3:
        print(f"PERINGATAN: panjang referensi ({len(ref_nt)}) bukan kelipatan 3", file=sys.stderr)
    labels = args.labels or [Path(q).stem for q in args.query]
    if len(labels) != len(args.query):
        p.error("jumlah --labels harus sama dengan jumlah --query")

    summaries, aa_sets = [], {}
    for lab, q in zip(labels, args.query):
        qname, qry_nt = read_fasta(q)
        print(f"[{lab}] {qname}: {len(qry_nt)} nt vs referensi {ref_name}: {len(ref_nt)} nt ...",
              flush=True)
        res, aa_set = process_variant(lab, ref_nt, qry_nt, args, outdir)
        res["query_id"] = qname
        summaries.append(res)
        aa_sets[lab] = aa_set
        print(f"    skor={res['nt_score']}  identitas={res['nt_identity_pct']}%  "
              f"SNV={res['nt_n_sub']}  indel={res['nt_n_indel']}  "
              f"waktu={res['nt_seconds']} s  | protein: {res['aa_n_sub']} substitusi, "
              f"{res['aa_n_indel']} indel")

    fields = sorted({k for s in summaries for k in s}, key=lambda k: (k not in ("variant", "query_id"), k))
    write_csv(outdir / "ringkasan.csv", summaries, fields)
    (outdir / "ringkasan.json").write_text(json.dumps(
        {"ref": ref_name, "parameter": vars(args), "hasil": summaries}, indent=2, default=str))

    # tabel perbandingan mutasi protein antar-varian
    allm = sorted({m for s in aa_sets.values() for m in s})
    rows = [{"posisi": pos, "mutasi": lab,
             **{v: ("ya" if (pos, lab) in aa_sets[v] else "") for v in labels},
             "jumlah_varian": sum((pos, lab) in aa_sets[v] for v in labels)}
            for pos, lab in allm]
    write_csv(outdir / "perbandingan_varian_aa.csv", rows,
              ["posisi", "mutasi", *labels, "jumlah_varian"])
    print(f"\nSelesai. Keluaran ada di: {outdir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())