#!/usr/bin/env python3
"""Where the GPU time goes in an nsys capture of the Inkling-2-Small engine: per kernel family and per kernel.

Reads the sqlite that `nsys export --type sqlite` writes (it does not run nsys and needs no CUDA). For every device in
the capture it prints:
  - the capture window, the GPU busy time (the union of kernel intervals, so overlapping side-stream kernels count once)
    and the idle share (launch gaps, host waits, link waits outside kernels);
  - a table of kernel families (tf_ink2 attention, 8-bit projections, mixes, EXL3 experts, DSpark drafter, RoCE
    gathers/all-reduces, NCCL, cuBLASLt, ...): launches, total ms, share of kernel time, and per-round figures when
    --rounds is given (take it from the engine_rounds_total / decode_rounds_total delta of the same window);
  - the --top heaviest kernels by name.
Memcpy/memset time is listed separately when the export has those tables.

    nsys export --type sqlite -o x1-r0.sqlite x1-r0.nsys-rep
    python3 -I tools/nsys_kernels.py x1-r0.sqlite --rounds 160 --top 25

Families are matched by name prefix/substring (first match wins); anything unmatched lands in "other" and shows in the
--top table by its own name, so a new kernel is never hidden. Groups follow the kernel names the inkling2 family loads
(zig/src/families/inkling2/*.zig, zig/src/cuda/roce.zig) at TensorFold 29b5f93 + patches 0001-0089 + 0100-0101.
Exit codes: 0 ok; 1 the export is unusable (missing tables, no kernel rows); 2 usage error.
"""
import argparse
import sqlite3
import sys

# (substrings, family). First match wins.
GROUPS = [
    (("tf_ink2s_", "tf_ink2tc_"), "DSpark drafter (tf_ink2s_*)"),
    (("tf_exl3_prompt", "tf_exl3_gateup", "tf_exl3_down", "tf_exl3_slots", "tf_exl3_plan", "tf_exl3_rot",
      "tf_exl3_quant", "tf_exl3_unpack", "tf_exl3_codebook"), "EXL3 experts: prompt tiles / plan / combine"),
    (("tf_exl3_grouped", "tf_exl3_experts", "tf_exl3_group"), "EXL3 experts: grouped decode"),
    (("tf_exl3_",), "EXL3 other (dense / linear)"),
    (("tf_ink2moe_",), "ModelOpt experts"),
    (("tf_ink2_attn", "tf_ink2_prep", "tf_ink2_rel", "tf_ink2_merge", "tf_ink2_prompt", "tf_ink2_expand",
      "tf_ink2_fp8", "tf_ink2_softcap"), "attention (prep / attn / rel / merge)"),
    (("tf_ink2_q8", "tf_ink2_rowdot", "tf_ink2_bf16"), "8-bit / row-dot projections (q8, rowdot)"),
    (("tf_ink2_mix",), "residual mix"),
    (("tf_ink2_route", "tf_ink2_topk"), "router / top-k"),
    (("tf_ink2_conv", "tf_ink2_loop"), "short conv / loop math"),
    (("tf_ink2_top1", "tf_draw"), "head pick / sampling"),
    (("tf_ink2_l2",), "L2 prefetch / stage"),
    (("tf_ink2v_",), "vision tower"),
    (("tf_ink2_",), "tf_ink2 other (embed / sum / split / join / put / casts)"),
    (("roce_",), "RoCE gather / all-reduce"),
    (("nccl",), "NCCL"),
    (("gemm", "gemv", "sm90_", "sm100_", "sm120_", "cutlass", "xmma", "cublas", "Kernel2"), "cuBLAS / cuBLASLt"),
]
OTHER = "other"


def family(name):
    for pats, fam in GROUPS:
        if any(p in name for p in pats):
            return fam
    return OTHER


def union_ns(spans):
    """Total length of the union of [start, end) intervals (sorted by start)."""
    total, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sqlite")
    ap.add_argument("--rounds", type=float, default=0, help="engine rounds in the window: adds per-round columns")
    ap.add_argument("--top", type=int, default=20, help="heaviest kernels listed by name (default 20; 0: none)")
    ap.add_argument("--device", type=int, default=None, help="only this deviceId (default: every device, each apart)")
    ap.add_argument("--graphs-only", action="store_true", help="only kernels launched from CUDA graphs")
    a = ap.parse_args()

    try:
        con = sqlite3.connect(f"file:{a.sqlite}?mode=ro", uri=True)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.Error as e:
        print(f"nsys_kernels: cannot open {a.sqlite}: {e}", file=sys.stderr)
        return 1
    for t in ("StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"):
        if t not in tables:
            print(f"nsys_kernels: {a.sqlite} has no {t} table (is it an `nsys export --type sqlite`?)", file=sys.stderr)
            return 1
    cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_col = "demangledName" if "demangledName" in cols else "shortName"
    where = []
    if a.graphs_only:
        if "graphNodeId" not in cols:
            print("nsys_kernels: --graphs-only: the export has no graphNodeId column", file=sys.stderr)
            return 1
        where.append("k.graphNodeId IS NOT NULL")
    sql = (f"SELECT k.deviceId, s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
           f"JOIN StringIds s ON s.id = k.{name_col}" + (" WHERE " + " AND ".join(where) if where else "") +
           " ORDER BY k.start")
    rows = con.execute(sql).fetchall()
    copies = {}
    for t, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if t in tables:
            for dev, n, ns in con.execute(f"SELECT deviceId, count(*), sum(end - start) FROM {t} GROUP BY deviceId"):
                copies.setdefault(dev, []).append((label, n, ns or 0))
    con.close()
    if not rows:
        print("nsys_kernels: no kernel rows", file=sys.stderr)
        return 1

    devices = sorted({r[0] for r in rows}) if a.device is None else [a.device]
    for dev in devices:
        ks = [(n.split("(")[0], s, e) for d, n, s, e in rows if d == dev]
        if not ks:
            continue
        lo, hi = ks[0][1], max(e for _, _, e in ks)
        window = hi - lo
        busy = union_ns(sorted((s, e) for _, s, e in ks))
        ksum = sum(e - s for _, s, e in ks)
        per_round = a.rounds > 0
        print(f"# {a.sqlite} device {dev}")
        print(f"window {window / 1e6:.1f} ms (first kernel start to last kernel end), GPU busy {busy / 1e6:.1f} ms "
              f"({100 * busy / window:.1f}%), idle {100 * (window - busy) / window:.1f}%; kernel time {ksum / 1e6:.1f} ms "
              f"(over busy: {ksum / max(busy, 1):.2f}x concurrency); {len(ks)} launches"
              + (f"; {a.rounds:g} rounds: {window / a.rounds / 1e6:.2f} ms window, {busy / a.rounds / 1e6:.2f} ms busy "
                 f"a round" if per_round else ""))
        fams = {}
        names = {}
        for n, s, e in ks:
            f = fams.setdefault(family(n), [0, 0])
            f[0] += 1
            f[1] += e - s
            m = names.setdefault(n, [0, 0])
            m[0] += 1
            m[1] += e - s
        print()
        print("| family | launches | ms | share |" + (" launches/round | us/round |" if per_round else ""))
        print("| --- | ---: | ---: | ---: |" + (" ---: | ---: |" if per_round else ""))
        for fam, (cnt, ns) in sorted(fams.items(), key=lambda kv: -kv[1][1]):
            line = f"| {fam} | {cnt} | {ns / 1e6:.2f} | {100 * ns / ksum:.1f}% |"
            if per_round:
                line += f" {cnt / a.rounds:.1f} | {ns / a.rounds / 1e3:.1f} |"
            print(line)
        for label, cnt, ns in copies.get(dev, []):
            print(f"| ({label}, not in the shares) | {cnt} | {ns / 1e6:.2f} | |" + (" | |" if per_round else ""))
        if a.top:
            print()
            print("| kernel | family | launches | ms | share | mean us |")
            print("| --- | --- | ---: | ---: | ---: | ---: |")
            for n, (cnt, ns) in sorted(names.items(), key=lambda kv: -kv[1][1])[:a.top]:
                print(f"| {n[:90]} | {family(n)} | {cnt} | {ns / 1e6:.2f} | {100 * ns / ksum:.1f}% | {ns / cnt / 1e3:.1f} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
