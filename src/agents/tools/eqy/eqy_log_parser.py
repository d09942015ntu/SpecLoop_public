#!/usr/bin/env python3
"""
Analyze eqy `eq_log` and extract two error types:

1) Syntax error in rtl_reconstruct (i.e., DUT read/parse failures in read_gate)
2) Signal-level mismatches between gold and gate (when eqy produced a counterexample / failing step)

Usage:
  python analyze_eqy_log_errors.py out2.jsonl
  python analyze_eqy_log_errors.py out2.jsonl --only-rr0
  python analyze_eqy_log_errors.py out2.jsonl --print-mismatches --max-mismatches 20
"""

from __future__ import annotations


import os
from pathlib import Path
from typing import Any

import argparse
import json
import re
from dataclasses import dataclass, field
from typing import Any


# ---------- regexes ----------
RE_ERR = re.compile(r".*ERROR: (.+)$")
RE_SYNTAX_ERR = re.compile(r"syntax error", re.IGNORECASE)
RE_CANT_RESOLVE = re.compile(r"Can't resolve", re.IGNORECASE)


@dataclass
class GoldenIssue:
    message: str

@dataclass
class SyntaxIssue:
    message: str

@dataclass
class OtherIssue:
    message: str


@dataclass
class PISignal:
    timestep: int
    signal: str  # e.g. "addr", "Clk"
    value: str   # binary value

@dataclass
class Mismatch:
    timestep: int
    signal: str  # e.g. "q" or "__po_q"
    rtl_reconstruct: str
    rtl_original: str
    pi_signals: list[PISignal] = field(default_factory=list)  # PI inputs at this timestep


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                line = line.split(".jsonl:")[-1]
                yield line_no, json.loads(line)
            except json.JSONDecodeError:
                continue


def extract_error_issues(eq_log: str) -> tuple[list[GoldenIssue], list[SyntaxIssue], list[OtherIssue]]:
    """
    Treat any read_gate error mentioning 'syntax error' (or obvious parse errors)
    as an rtl_reconstruct syntax issue.
    """

    golden_issue: list[GoldenIssue] = []
    syntax_issues: list[SyntaxIssue] = []
    other_issues: list[OtherIssue] = []
    for raw_line in eq_log.splitlines():
        m = RE_ERR.search(raw_line)
        if not m:
            continue

        #raw_line = raw_line.replace('read_gold','read_original')
        raw_line = raw_line.replace('read_gate','read_reconstruct')
        raw_line = raw_line.replace('file_dut.v','rtl_reconstruct.v')
        raw_line = raw_line.replace('gold and gate','original and recoustruct RTL')
        raw_line = raw_line.replace('gate module','recoustruct RTL module')
        raw_line = raw_line.split("[temp_script]")[-1]

        # Narrow to "rtl_reconstruct syntax/parse" problems
        if 'read_gold' in raw_line:
            golden_issue.append(GoldenIssue(message=raw_line.strip()))
        elif RE_SYNTAX_ERR.search(raw_line) or RE_CANT_RESOLVE.search(raw_line):
            syntax_issues.append(SyntaxIssue(message=raw_line.strip()))
        else:
            other_issues.append(OtherIssue(message=raw_line.strip()))

    return golden_issue, syntax_issues, other_issues


def extract_mismatches(eq_log: str) -> list[Mismatch]:
    """
    Parse gate vs gold mismatches from VCD JSON blocks embedded in the eq_log.

    Blocks are delimited by:
      ========[Solver VCD JSON ITEM [i] START]========
      { ... JSON ... }
      ========[Solver VCD JSON ITEM [i] END]========

    For each JSON block, the waveforms dict maps str(timestep) -> {signal_name: value}.
    Signal name conventions (backslash-prefixed in VCD, preserved in JSON keys):
      \\__pi_<name>            — primary input
      \\__po_<name>__gate      — output port from gate (reconstruct)
      \\__po_<name>__gold      — output port from gold (original)
      \\gate.<sig>             — internal gate signal
      \\gold.<sig>             — internal gold signal

    Steps per block:
      3.1  Find mismatched pairs at each timestep:
             __po_<name>__gate != __po_<name>__gold
             gate.<sig>        != gold.<sig>   (only if not already reported via __po_)
      3.2  For the mismatch timestep t, collect all __pi_ signals from t=0..t as the
             input trace that induced the mismatch.
      3.3  Emit one Mismatch per differing signal.
    """
    mismatches: list[Mismatch] = []

    block_re = re.compile(
        r"={8}\[Solver VCD JSON ITEM \[\d+\] START\]={8}\n(.*?)\n={8}\[Solver VCD JSON ITEM \[\d+\] END\]={8}",
        re.DOTALL,
    )

    for blk in block_re.finditer(eq_log):
        try:
            vcd = json.loads(blk.group(1))
        except json.JSONDecodeError:
            continue

        waveforms: dict[str, dict[str, str]] = vcd.get("waveforms", {})
        timesteps = sorted(waveforms.keys(), key=lambda x: int(x))

        def pi_trace_up_to(t_max: int) -> list[PISignal]:
            """Return all __pi_ signals at timesteps 0..t_max."""
            result = []
            for ts in timesteps:
                if int(ts) > t_max:
                    break
                for name, value in waveforms[ts].items():
                    clean = name.lstrip("\\")
                    if clean.startswith("__pi_"):
                        result.append(PISignal(
                            timestep=int(ts),
                            signal=clean[len("__pi_"):],
                            value=value,
                        ))
            return result

        for ts in timesteps:
            t = int(ts)
            signals = waveforms[ts]

            # Bucket signals by kind
            po_gate: dict[str, str] = {}   # base_name -> value
            po_gold: dict[str, str] = {}
            gate_sigs: dict[str, str] = {}  # sig_name -> value
            gold_sigs: dict[str, str] = {}

            for name, value in signals.items():
                clean = name.lstrip("\\")
                m = re.match(r"__po_(.+)__gate$", clean)
                if m:
                    po_gate[m.group(1)] = value
                    continue
                m = re.match(r"__po_(.+)__gold$", clean)
                if m:
                    po_gold[m.group(1)] = value
                    continue
                if clean.startswith("gate."):
                    sig = clean[len("gate."):]
                    # skip __po_/__pi_ copies — already handled by dedicated checks
                    if not sig.startswith("__po_") and not sig.startswith("__pi_"):
                        gate_sigs[sig] = value
                elif clean.startswith("gold."):
                    sig = clean[len("gold."):]
                    if not sig.startswith("__po_") and not sig.startswith("__pi_"):
                        gold_sigs[sig] = value

            # 3.1a — __po_<name>__gate vs __po_<name>__gold
            reported: set[str] = set()
            for base, gate_v in sorted(po_gate.items()):
                gold_v = po_gold.get(base)
                if gold_v is not None and gate_v != gold_v:
                    mismatches.append(Mismatch(
                        timestep=t,
                        signal=f"__po_{base}",
                        rtl_reconstruct=gate_v,
                        rtl_original=gold_v,
                        pi_signals=pi_trace_up_to(t),
                    ))
                    reported.add(base)

            # 3.1b — gate.<sig> vs gold.<sig> (skip already-reported via __po_)
            for sig, gate_v in sorted(gate_sigs.items()):
                if sig in reported:
                    continue
                gold_v = gold_sigs.get(sig)
                if gold_v is not None and gate_v != gold_v:
                    mismatches.append(Mismatch(
                        timestep=t,
                        signal=sig,
                        rtl_reconstruct=gate_v,
                        rtl_original=gold_v,
                        pi_signals=pi_trace_up_to(t),
                    ))

    return mismatches



def dump_task_artifacts(obj: dict[str, Any], line_no:int, out_root: str | Path = ".") -> Path:
    """
    Save obj['rtl'], obj['rtl_reconstruct'], obj['eq_log'] into:
      <out_root>/<task_id>/rtl.v
      <out_root>/<task_id>/rtl_reconstruct.v
      <out_root>/<task_id>/eq_log.txt

    Returns the created task directory Path.
    """
    task_id = obj.get("task_id")
    if not task_id:
        raise ValueError("obj['task_id'] is missing or empty")

    rtl = obj.get("rtl")
    rtl_reconstruct = obj.get("rtl_reconstruct")
    eq_log = obj.get("eq_log")

    # Be strict so you catch data issues early.
    if not isinstance(rtl, str):
        raise TypeError("obj['rtl'] must be a string")
    if not isinstance(rtl_reconstruct, str):
        raise TypeError("obj['rtl_reconstruct'] must be a string")
    if not isinstance(eq_log, str):
        raise TypeError("obj['eq_log'] must be a string")

    out_root = Path(out_root)
    task_dir = out_root / f"{line_no}_{task_id}"
    task_dir.mkdir(parents=True, exist_ok=True)

    (task_dir / "rtl.v").write_text(rtl, encoding="utf-8")
    (task_dir / "rtl_reconstruct.v").write_text(rtl_reconstruct, encoding="utf-8")
    (task_dir / "eq_log.txt").write_text(eq_log, encoding="utf-8")

    eq_script="""
[gold]
read_verilog -sv rtl.v
prep -top TopModule
memory_map

[gate]
read_verilog -sv rtl_reconstruct.v
prep -top TopModule
memory_map

[strategy simple]
use sat
depth 10
"""

    (task_dir / "eq_script.eqy").write_text(eq_script, encoding="utf-8")

    return task_dir


def eqy_log_parser(eq_log, max_mismatch=5):
    golden_error, syntax_errors, other_errors = extract_error_issues(eq_log)
    mismatches = extract_mismatches(eq_log)

    errors = {"golden_errors": [], "syntax_errors": [], "other_errors": [], "mismatches": []}
    reconstruct_parsed = ""
    for s in golden_error:
        reconstruct_parsed += (f"Error of Invalid/unsupported original RTL:\n")
        reconstruct_parsed += (f"{s.message}\n")
        errors["golden_errors"].append(s.message)
    for s in syntax_errors:
        reconstruct_parsed += (f"Error of Non-compilable reconstructed RTL:\n")
        reconstruct_parsed += (f"{s.message}\n")
        errors["syntax_errors"].append(s.message)
    for s in other_errors:
        reconstruct_parsed += (f"Error of Inconclusive failures (from YOSYS EQY log):\n")
        reconstruct_parsed += (f"{s.message}\n")
        errors["other_errors"].append(s.message)
    for m in mismatches[:max_mismatch]:
        reconstruct_msg = ""
        reconstruct_msg += (f"- t={m.timestep} sig={m.signal}\n")
        reconstruct_msg += (f"- rtl_reconstruct: {m.rtl_reconstruct[:120]}{'...' if len(m.rtl_reconstruct) > 120 else ''}\n")
        reconstruct_msg += (f"- rtl_original: {m.rtl_original[:120]}{'...' if len(m.rtl_original) > 120 else ''}\n")
        if m.pi_signals:
            grouped: dict[int, list] = {}
            for p in m.pi_signals:
                grouped.setdefault(p.timestep, []).append(f"{p.signal}={p.value}")
            pi_str = ", ".join(
                f"(t={t}: {', '.join(sigs)})" for t, sigs in sorted(grouped.items())
            )
            reconstruct_msg += (f"- primary input sequence: {pi_str}\n")
        reconstruct_parsed += (f"Mismatched Signal:\n")
        reconstruct_parsed += reconstruct_msg
        errors["mismatches"].append(reconstruct_msg)

    return errors, reconstruct_parsed

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_path", help="Path to out2.jsonl")
    ap.add_argument("--only-rr0", action="store_true", help="Only analyze entries with stats.rr_score == 0")
    ap.add_argument("--print-syntax", default=1, type=int, help="Print detected syntax issues")
    ap.add_argument("--print-mismatches", default=1, type=int, help="Print detected mismatching signals")
    ap.add_argument("--max-mismatches", type=int, default=30, help="Cap printed mismatches per entry")
    args = ap.parse_args()

    summary: list[dict[str, Any]] = []
    out_root = os.path.dirname(args.jsonl_path)

    for line_no, obj in iter_jsonl(args.jsonl_path):
        rr_score = (obj.get("stats") or {}).get("rr_score")
        if args.only_rr0 and rr_score != 0:
            continue

        eq_log = obj.get("eq_log")
        if not isinstance(eq_log, str) or not eq_log.strip():
            continue

        task_id = obj.get("task_id", "<no task_id>")

        #selected = ["9_Prob049_m2014_q4b", "14_Prob028_m2014_q4a", "17_Prob030_popcount255", "19_Prob022_mux2to1"]
        #if f"{line_no}_{task_id}" not in selected:
        #    continue

        golden_errors, syntax_errors, other_errors = extract_error_issues(eq_log)
        errors = golden_errors + syntax_errors + other_errors
        mismatches = extract_mismatches(eq_log)

        entry = {
            "line": line_no,
            "task_id": task_id,
            "rr_score": rr_score,
            "errors": [{"message": s.message} for s in errors],
            "mismatched_signals": [
                {"timestep": m.timestep, "signal": m.signal, "gate": m.rtl_reconstruct, "gold": m.rtl_original}
                for m in mismatches
            ],
        }
        summary.append(entry)
        #if len(entry['errors']) == 0 and len(entry['mismatched_signals']) == 0:
        dump_task_artifacts(obj, line_no, out_root=out_root)

        if args.print_syntax and errors:
            print(f"\n=== {task_id} (line {line_no}) : errors ===")
            for s in errors:
                print(f"- {s.message}")

        if args.print_mismatches and mismatches:
            print(f"\n=== {task_id} (line {line_no}) : mismatched signals (first {args.max_mismatches}) ===")
            for m in mismatches[: args.max_mismatches]:
                print(f"- t={m.timestep} sig={m.signal}")
                print(f"  rtl_reconstruct: {m.rtl_reconstruct[:120]}{'...' if len(m.rtl_reconstruct) > 120 else ''}")
                print(f"  rtl_original: {m.rtl_original[:120]}{'...' if len(m.rtl_original) > 120 else ''}")

    # Always print a compact roll-up at the end
    print("\n" + "=" * 80)
    print("Summary (per task):")
    for e in summary:
        #if len(e['errors']) == 0 and len(e['mismatched_signals']) == 0:
        print(
            f"- {e['line']}_{e['task_id']}: "
            f"errors={len(e['errors'])}, "
            f"mismatched_signals={len(e['mismatched_signals'])}"
        )



if __name__ == "__main__":
    main()