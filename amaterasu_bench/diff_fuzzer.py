#!/usr/bin/env python3
"""
7950X3D CPU-parallel Differential Fuzzer & Counterexample Shrinker (AMATERASU #5).

Given a problem statement + candidate Python solution:
  1. Asks the LLM (1 lightweight call) for a small-input brute-force oracle and
     an edge-case + random test generator.
  2. Verifies the brute-force oracle against all public samples first (guards
     against faulty oracles).
  3. Runs candidate vs. oracle in parallel on CPU threads across 30-80 cases
     (boundaries, all-equal, sorted/reversed, duplicates, min-size, random).
  4. Returns the smallest counterexample (input, expected, got) for targeted repair.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

@dataclasses.dataclass
class CounterexampleResult:
    found: bool
    input_text: str = ""
    expected_out: str = ""
    got_out: str = ""
    cases_tested: int = 0
    oracle_verified: bool = False
    reason: str = ""

def _extract_tagged_py(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\s*(?:```(?:python|py)?\s*)?(.*?)(?:```)?\s*</{tag}>", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return ""

def build_fuzz_prompt(question: str, testtype: str, func_name: str = "") -> str:
    if testtype == "functional" and func_name:
        iface = (
            f"The problem uses functional interface `{func_name}` (either top-level `def {func_name}(...)` "
            f"or `class Solution: def {func_name}(self, ...)`).\n"
            "Inside `<oracle>...</oracle>`, write a SIMPLE, obviously-correct brute-force Python 3 solution "
            f"for small inputs (N <= 8) with the exact same signature `{func_name}`.\n"
            "Inside `<generator>...</generator>`, write a Python 3 script that defines `def gen_cases() -> list[str]:` "
            "returning 40 JSON-serialized input argument strings (each case is a newline-separated list of JSON values, "
            "one per parameter, matching the problem's functional test format). Cover minimum size, boundaries, "
            "all-equal, strictly increasing/decreasing, duplicates, negative/zero if allowed, and small random cases (N <= 8)."
        )
    else:
        iface = (
            "The problem uses standard input (stdin) and standard output (stdout).\n"
            "Inside `<oracle>...</oracle>`, write a SIMPLE, obviously-correct brute-force Python 3 solution "
            "for small inputs (N <= 8) that reads from stdin and prints to stdout.\n"
            "Inside `<generator>...</generator>`, write a Python 3 script that defines `def gen_cases() -> list[str]:` "
            "returning 40 valid stdin test strings for small inputs (N <= 8). Cover minimum size, boundaries, "
            "all-equal, strictly increasing/decreasing, duplicates, and small random cases (N <= 8)."
        )
    return (
        "You are writing a differential stress-test oracle and small-input test generator to catch edge-case bugs.\n"
        f"{iface}\n"
        "Keep both scripts self-contained using only Python standard library (`random`, `itertools`, `math`, `json`, etc.) "
        "with a fixed `random.seed(42)`. Output ONLY `<oracle>...</oracle>` and `<generator>...</generator>`.\n\n"
        f"Problem:\n{question[:4500]}"
    )

def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in (s or "").strip().splitlines()).strip()

def _run_stdin_prog(script_path: Path, inp: str, timeout_s: float) -> Tuple[bool, str]:
    try:
        pr = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            input=inp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        if pr.returncode != 0:
            err = (pr.stderr or pr.stdout or "").strip().splitlines()
            return False, f"RE(rc={pr.returncode}): {err[-1][:100] if err else ''}"
        return True, _norm_stdout(pr.stdout)
    except subprocess.TimeoutExpired:
        return False, "TLE"
    except Exception as e:
        return False, f"ERR: {type(e).__name__}: {e}"[:100]

def _make_func_wrapper(code: str, func_name: str) -> str:
    return (
        "import json, sys\n"
        f"{code}\n"
        "_raw = sys.stdin.read()\n"
        "_lines = [ln for ln in _raw.splitlines() if ln.strip() != '']\n"
        "_args = [json.loads(ln) for ln in _lines]\n"
        f"if 'Solution' in globals() and hasattr(Solution, {func_name!r}):\n"
        f"    _res = getattr(Solution(), {func_name!r})(*_args)\n"
        "else:\n"
        f"    _res = globals()[{func_name!r}](*_args)\n"
        "print(json.dumps(_res, sort_keys=True))\n"
    )

def _generate_cases(gen_code: str, max_cases: int = 64, timeout_s: float = 4.0) -> List[str]:
    wrapper = (
        "import json\n"
        f"{gen_code}\n"
        "_cases = gen_cases()\n"
        "if not isinstance(_cases, list): _cases = list(_cases)\n"
        f"_out = [str(c) for c in _cases[:{int(max_cases)}]]\n"
        "print(json.dumps(_out, ensure_ascii=False))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "gen.py"
        gp.write_text(wrapper, encoding="utf-8")
        try:
            pr = subprocess.run(
                [sys.executable, "-I", str(gp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
            if pr.returncode != 0:
                return []
            arr = json.loads(pr.stdout)
            return [c for c in arr if isinstance(c, str) and c.strip()]
        except Exception:
            return []

def run_differential_fuzz(
    candidate_code: str,
    oracle_code: str,
    gen_code: str,
    testtype: str = "stdin",
    func_name: str = "",
    public_samples: Optional[List[dict]] = None,
    max_cases: int = 50,
    timeout_per_case: float = 1.5,
    max_workers: Optional[int] = None,
) -> CounterexampleResult:
    """Verify oracle on public samples, then diff-fuzz candidate vs. oracle in parallel."""
    for name, src in (("candidate", candidate_code), ("oracle", oracle_code), ("generator", gen_code)):
        try:
            compile(src, f"{name}.py", "exec")
        except Exception as e:
            return CounterexampleResult(False, reason=f"{name}_compile_err: {type(e).__name__}")

    cand_src = _make_func_wrapper(candidate_code, func_name) if (testtype == "functional" and func_name) else candidate_code
    orac_src = _make_func_wrapper(oracle_code, func_name) if (testtype == "functional" and func_name) else oracle_code

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cand_p = tdp / "cand.py"
        orac_p = tdp / "oracle.py"
        cand_p.write_text(cand_src, encoding="utf-8")
        orac_p.write_text(orac_src, encoding="utf-8")

        if public_samples:
            for s in public_samples:
                s_in = str(s.get("input", ""))
                s_exp = _norm_stdout(str(s.get("output", "")))
                ok_o, got_o = _run_stdin_prog(orac_p, s_in, timeout_s=max(2.5, timeout_per_case))
                if not ok_o:
                    return CounterexampleResult(False, oracle_verified=False, reason=f"oracle_sample_err:{got_o}")
                if testtype == "functional":
                    try:
                        if json.loads(got_o) != json.loads(s_exp):
                            return CounterexampleResult(False, oracle_verified=False, reason="oracle_sample_wa")
                    except Exception:
                        if got_o != s_exp:
                            return CounterexampleResult(False, oracle_verified=False, reason="oracle_sample_wa")
                elif got_o != s_exp:
                    return CounterexampleResult(False, oracle_verified=False, reason="oracle_sample_wa")

        cases = _generate_cases(gen_code, max_cases=max_cases)
        if not cases:
            return CounterexampleResult(False, oracle_verified=True, reason="no_cases_generated")

        seen = set()
        uniq_cases: List[str] = []
        for c in cases:
            if c not in seen:
                seen.add(c)
                uniq_cases.append(c)

        workers = max_workers or min(8, max(2, (os.cpu_count() or 4) // 2))
        mismatches: List[Tuple[int, str, str, str]] = []

        def _check_one(inp: str) -> Optional[Tuple[int, str, str, str]]:
            ok_o, out_o = _run_stdin_prog(orac_p, inp, timeout_per_case)
            if not ok_o:
                return None  # Oracle timed out or failed on this case -> skip safely
            ok_c, out_c = _run_stdin_prog(cand_p, inp, timeout_per_case)
            if not ok_c:
                return (len(inp), inp, out_o, out_c)
            if testtype == "functional":
                try:
                    if json.loads(out_c) == json.loads(out_o):
                        return None
                except Exception:
                    if out_c == out_o:
                        return None
            elif out_c == out_o:
                return None
            return (len(inp), inp, out_o, out_c)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_check_one, c) for c in uniq_cases]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    mismatches.append(res)

        if not mismatches:
            return CounterexampleResult(
                found=False,
                cases_tested=len(uniq_cases),
                oracle_verified=True,
                reason="all_matched",
            )

        mismatches.sort(key=lambda x: x[0])
        _, min_in, exp_o, got_c = mismatches[0]
        return CounterexampleResult(
            found=True,
            input_text=min_in[:1500],
            expected_out=exp_o[:600],
            got_out=got_c[:600],
            cases_tested=len(uniq_cases),
            oracle_verified=True,
            reason=f"mismatch ({len(mismatches)}/{len(uniq_cases)} cases)",
        )

def find_counterexample_with_llm(
    question: str,
    candidate_code: str,
    llm_call: Callable[[str], str],
    testtype: str = "stdin",
    func_name: str = "",
    public_samples: Optional[List[dict]] = None,
    max_cases: int = 50,
) -> CounterexampleResult:
    """High-level entry point: ask LLM for oracle+generator, then run CPU diff-fuzz."""
    prompt = build_fuzz_prompt(question, testtype, func_name)
    raw = llm_call(prompt)
    oracle_code = _extract_tagged_py(raw, "oracle")
    gen_code = _extract_tagged_py(raw, "generator")
    if not oracle_code or not gen_code:
        return CounterexampleResult(False, reason="missing_oracle_or_generator")
    return run_differential_fuzz(
        candidate_code=candidate_code,
        oracle_code=oracle_code,
        gen_code=gen_code,
        testtype=testtype,
        func_name=func_name,
        public_samples=public_samples,
        max_cases=max_cases,
    )
