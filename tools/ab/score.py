#!/usr/bin/env python3
"""Score tools/ab/run.sh's output: one row per arm, each test arm against the mean of its group's controls.

    python3 -I tools/ab/score.py work/ab/out          # ARMS_FILE=... if run.sh used another arms file

Decode arms: x1 decode tok/s (median of 5) and, from the /metrics deltas around the x1 cell (0101's counters),
ms a round in the round loop / in verify / in the drafter, tokens a round and the drafter's acceptance; x2/x4 aggregate
tok/s. Prefill arms: 8K and 32K cold prefill tok/s (median of 3) and prefill_busy seconds.
"noise" is the spread between the group's controls (max - min over their mean). A test arm's delta counts only past
that spread, and, for the knobs that claim the same bits, only with token shas equal to the controls' ("sha" column:
k/n: of the n x1 reps, k produced a token sha some control produced at the same rep). That is evidence, not a gate:
greedy x1 output at TP=2 with drafts is not restart-deterministic (one fixed salt, same image and flags, six
restarts: rep 1 identical every time, reps 0 and 2 in two or three variants each), so controls can disagree with each
other and a same-bits arm can show k < n. "rounds" (x1 cell) shows how far trajectories moved. Stdlib only.
"""
import json
import os
import re
import statistics
import sys

COUNTERS = ("engine_rounds_total", "engine_step_seconds_sum", "engine_verify_seconds_sum", "engine_draft_seconds_sum",
            "decode_rounds_total", "generation_tokens_total", "mtp_accepted_total", "mtp_drafted_total",
            "prefill_busy_seconds_total")


def scrape(path):
    out = {}
    try:
        text = open(path).read()
    except OSError:
        return out
    for line in text.splitlines():
        m = re.match(r"^(?:tensorfold:)?([a-z_]+)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$", line.strip())
        if m and m.group(1) in COUNTERS:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def delta(a, b, k):
    return b[k] - a[k] if k in a and k in b else None


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def arm_row(d, prompt=None):
    r = {}
    if prompt:   # another bench.py --decode-prompt's x1 cell: decode-<p>.json between m0-<p> and m1-<p>
        dec, mul, pre = load(f"{d}/decode-{prompt}.json"), None, None
        m0, m1, m2 = scrape(f"{d}/m0-{prompt}.txt"), scrape(f"{d}/m1-{prompt}.txt"), {}
    else:
        dec, mul, pre = load(f"{d}/decode.json"), load(f"{d}/multi.json"), load(f"{d}/prefill.json")
        m0, m1, m2 = scrape(f"{d}/m0.txt"), scrape(f"{d}/m1.txt"), scrape(f"{d}/m2.txt")
    if dec:
        runs = [x for x in dec["runs"] if x.get("suite") == "decode"]
        rates = [x["decode_tok_s"] for x in runs if x.get("decode_tok_s")]
        r["x1"] = statistics.median(rates) if rates else None
        r["shas"] = tuple((x.get("server") or {}).get("token_sha256") for x in runs)
        r["rates"] = tuple(x.get("decode_tok_s") for x in runs)
        rounds = delta(m0, m1, "engine_rounds_total") or delta(m0, m1, "decode_rounds_total")
        if rounds:
            r["rounds"] = rounds
            for k, name in (("step", "engine_step_seconds_sum"), ("verify", "engine_verify_seconds_sum"),
                            ("draft", "engine_draft_seconds_sum")):
                v = delta(m0, m1, name)
                r[k] = 1000 * v / rounds if v is not None else None
            toks = delta(m0, m1, "generation_tokens_total")
            r["tok_round"] = toks / rounds if toks else None
        acc, dr = delta(m0, m1, "mtp_accepted_total"), delta(m0, m1, "mtp_drafted_total")
        r["accept"] = acc / dr if acc is not None and dr else None
    if mul:
        s = mul.get("summary", {})
        r["x2"], r["x4"] = s.get("multi.2.aggregate_tok_s"), s.get("multi.4.aggregate_tok_s")
        mr = delta(m1, m2, "engine_rounds_total")
        mv = delta(m1, m2, "engine_verify_seconds_sum")
        r["x24_verify"] = 1000 * mv / mr if mr and mv is not None else None
        r["shas_multi"] = tuple((x.get("server") or {}).get("token_sha256") for x in mul["runs"] if x.get("server"))
    if pre:
        s = pre.get("summary", {})
        r["p8k"], r["p32k"] = s.get("prefill.8192.tok_s"), s.get("prefill.32768.tok_s")
        r["busy"] = delta(m0, m1, "prefill_busy_seconds_total")
        r["shas"] = tuple((x.get("server") or {}).get("token_sha256") for x in pre["runs"])
    try:
        ex = open(f"{d}/exact.txt").read()
        r["exact"] = (re.findall(r"rc=(\d+)", ex) or ["?"])[-1]
    except OSError:
        r["exact"] = "-"
    return r


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "work", "ab", "out")
    arms_txt = os.environ.get("ARMS_FILE") or os.path.join(here, "arms.txt")
    order = []
    for line in open(arms_txt):
        f = line.split()
        if f and not f[0].startswith("#") and len(f) >= 2:
            order.append((f[0], f[1], " ".join(f[2:])))
    present = [a for a, _, _ in order if os.path.isdir(os.path.join(out, a))]
    if not present:
        print(f"no arm directories under {out}")
        return 1
    prompts = sorted({f[len("decode-"):-len(".json")] for a in present for f in os.listdir(os.path.join(out, a))
                      if f.startswith("decode-") and f.endswith(".json")})
    dec_cols = ("x1", "rounds", "step", "verify", "draft", "tok_round", "accept", "x2", "x4", "x24_verify")
    x1_cols = ("x1", "rounds", "step", "verify", "draft", "tok_round", "accept")
    groups = list(dict.fromkeys(g for _, g, _ in order))
    tables = [(g, None, ("p8k", "p32k", "busy") if g == "prefill" else dec_cols) for g in groups]
    tables += [(g, p, x1_cols) for p in prompts for g in groups if g != "prefill"]
    for group, prompt, cols in tables:
        rows = {a: arm_row(os.path.join(out, a), prompt) for a in present}
        if prompt and not any(rows[a].get("x1") for a, g, _ in order if g == group and a in rows):
            continue
        arms = [(a, fl) for a, g, fl in order if g == group and a in rows]
        if not arms:
            continue
        ctl = [a for a, _ in arms if a.startswith("ctl")]
        base, noise = {}, {}
        for c in cols:
            vals = [rows[a].get(c) for a in ctl if rows[a].get(c) is not None]
            if vals:
                base[c] = statistics.fmean(vals)
                noise[c] = (max(vals) - min(vals)) / base[c] * 100 if base[c] and len(vals) > 1 else None
        ctl_reps = {}   # rep index -> the shas the controls produced there
        ctl_rate = {}   # (rep index, sha) -> the controls' x1 tok/s for that exact token trajectory
        for a in ctl:
            for i, h in enumerate(rows[a].get("shas") or ()):
                if h:
                    ctl_reps.setdefault(i, set()).add(h)
                    v = (rows[a].get("rates") or ())[i] if i < len(rows[a].get("rates") or ()) else None
                    if v:
                        ctl_rate.setdefault((i, h), []).append(v)
        # Same-trajectory x1: a rep counts only where a control produced the same tokens, so restart-to-restart
        # trajectory changes (different round counts) drop out. Its floor is the controls' own same-sha spread.
        same_noise = [(max(v) - min(v)) / statistics.fmean(v) * 100 for v in ctl_rate.values() if len(v) > 1]
        for a, _ in arms:
            sh, rt = rows[a].get("shas") or (), rows[a].get("rates") or ()
            d = [rt[i] / statistics.fmean(ctl_rate[(i, h)]) - 1 for i, h in enumerate(sh)
                 if h and i < len(rt) and rt[i] and (i, h) in ctl_rate]
            rows[a]["x1_same"] = (100 * statistics.fmean(d), len(d)) if d else None
        print(f"## {group}{' [' + prompt + ' prompt]' if prompt else ''}: controls {', '.join(ctl) or '(none)'}")
        print("noise (control spread): " + ", ".join(f"{c} {fmt(noise.get(c), 1)}%" for c in cols))
        if same_noise:
            print(f"same-trajectory x1 noise (controls, same rep and sha): max {max(same_noise):.2f}%")
        print()
        print("| arm | flags | " + " | ".join(cols) + " | x1 same-traj | sha | exact rc |")
        print("| --- | --- |" + " ---: |" * len(cols) + " ---: | --- | --- |")
        for a, fl in arms:
            r = rows[a]
            cells = []
            for c in cols:
                v = r.get(c)
                cell = fmt(v, 3 if c == "accept" else 0 if c == "rounds" else 2)
                if v is not None and not a.startswith("ctl") and base.get(c):
                    pct = (v - base[c]) / base[c] * 100
                    flag = "" if noise.get(c) is None or abs(pct) <= noise[c] else " *"
                    cell += f" ({pct:+.1f}%{flag})"
                cells.append(cell)
            hs = [h for h in (r.get("shas") or ()) if h]
            if not hs or not ctl_reps:
                sha = "n/a"
            elif a.startswith("ctl"):
                sha = "ctl: " + "/".join(str(len(ctl_reps.get(i, ()))) for i in range(len(hs))) + " variants"
            else:
                sha = f"{sum(h in ctl_reps.get(i, ()) for i, h in enumerate(r['shas']) if h)}/{len(hs)}"
            xs = r.get("x1_same")
            same = "-" if a.startswith("ctl") or not xs else f"{xs[0]:+.2f}% ({xs[1]} reps)"
            print(f"| {a} | {fl or '-'} | " + " | ".join(cells) + f" | {same} | {sha} | {r.get('exact', '-')} |")
        print()
    print("x1 same-traj = mean x1 tok/s change over the reps whose token sha a control also produced at that rep, "
          "against those controls (the cleanest decode signal: no trajectory change).")
    print("* = past the control spread. step/verify/draft are ms a round over the x1 cell; x24_verify is verify ms a "
          "round over the x2+x4 cells; busy is prefill_busy seconds over the prefill cell.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
