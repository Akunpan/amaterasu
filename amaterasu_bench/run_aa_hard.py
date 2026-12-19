import argparse
import base64
import concurrent.futures
import copy
import html
import json
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
try:
    from amaterasu_bench.diff_fuzzer import find_counterexample_with_llm
except Exception:
    try:
        from diff_fuzzer import find_counterexample_with_llm
    except Exception:
        find_counterexample_with_llm = None
import time
import urllib.parse
import urllib.request
import zlib
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CACHE_DIR = BASE_DIR / "datasets" / "aa_hard_cache"
USERDATA_DIR = PROJECT_ROOT / "workspace" / "userdata" / "bench_reports"
OUT_DIR = USERDATA_DIR if USERDATA_DIR.exists() else (BASE_DIR / "reports")
RES_DIR = OUT_DIR / "aa_hard"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UA = {"User-Agent": "amaterasu-bench/1.0"}

from _bench_client import _urlopen, _download_bytes, _http_get_json, _hf_fetch_rows, _split_think, stream_chat, fork_chat, _majority_vote, batch_chat
def _decode_lcb_tests(raw: str) -> List[dict]:
    if not raw:
        return []
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, list) else []
    except Exception:
        pass
    dec = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
    if isinstance(dec, str):
        dec = json.loads(dec)
    return dec if isinstance(dec, list) else []

def _evenly_spaced(items: List[dict], n: int) -> List[dict]:
    if n <= 0:
        return []
    if n >= len(items):
        return list(items)
    step = len(items) / float(n)
    return [items[int(i * step)] for i in range(n)]

def load_or_fetch_aa_datasets(
    n_gpqa: int = 25,
    n_supergpqa: int = 20,
    n_aime: int = 25,
    n_lcb: int = 20,
) -> Dict[str, List[dict]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[dict]] = {}

    p_gpqa = CACHE_DIR / "gpqa_diamond_pool.json"
    if p_gpqa.exists():
        gpool = json.loads(p_gpqa.read_text(encoding="utf-8"))
    else:
        print("[FETCH] fingertap/GPQA-Diamond (198 rows)...", flush=True)
        rows = []
        for off in (0, 100):
            rows.extend(_hf_fetch_rows("fingertap/GPQA-Diamond", "default", "test", off, 100))
        gpool = [
            {
                "id": f"gpqa_{i}",
                "question": r["question"],
                "answer": str(r["answer"]).strip().upper(),
            }
            for i, r in enumerate(rows)
            if str(r.get("answer", "")).strip().upper() in ("A", "B", "C", "D") and str(r.get("question", "")).strip()
        ]
        p_gpqa.write_text(json.dumps(gpool, ensure_ascii=False), encoding="utf-8")
    out["gpqa_diamond"] = _evenly_spaced(gpool, n_gpqa)

    p_sg = CACHE_DIR / "supergpqa_hard_pool.json"
    if p_sg.exists():
        spool = json.loads(p_sg.read_text(encoding="utf-8"))
    else:
        print("[FETCH] m-a-p/SuperGPQA (hard slices)...", flush=True)
        raw_rows = []
        for off in (0, 4000, 8000, 12000, 16000, 20000):
            raw_rows.extend(_hf_fetch_rows("m-a-p/SuperGPQA", "default", "train", off, 100))
        spool = []
        for r in raw_rows:
            ans_let = str(r.get("answer_letter") or "").strip().upper()
            opts = list(r.get("options") or [])
            if (
                r.get("difficulty") == "hard"
                and ans_let in "ABCDEFGHIJ"
                and len(opts) >= 4
                and "ABCDEFGHIJ".index(ans_let) < min(10, len(opts))
            ):
                spool.append({
                    "id": str(r.get("uuid") or len(spool))[:12],
                    "question": r["question"],
                    "options": opts[:10],
                    "answer": ans_let,
                    "discipline": r.get("discipline", "other"),
                    "field": r.get("field", ""),
                })
        p_sg.write_text(json.dumps(spool, ensure_ascii=False), encoding="utf-8")

    if n_supergpqa <= 0:
        out["supergpqa_hard"] = []
    elif n_supergpqa >= len(spool):
        out["supergpqa_hard"] = list(spool)
    else:
        by_disc: Dict[str, List[dict]] = {}
        for row in spool:
            by_disc.setdefault(row.get("discipline", "other"), []).append(row)
        discs = sorted(by_disc.keys())
        spicked: List[dict] = []
        idx = 0
        while len(spicked) < n_supergpqa:
            progressed = False
            for d in discs:
                if idx < len(by_disc[d]) and len(spicked) < n_supergpqa:
                    spicked.append(by_disc[d][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        out["supergpqa_hard"] = spicked

    p_aime = CACHE_DIR / "aime_2526_pool.json"
    if p_aime.exists():
        apool = json.loads(p_aime.read_text(encoding="utf-8"))
    else:
        print("[FETCH] MathArena/aime_2025 & aime_2026 (60 rows)...", flush=True)
        apool = []
        for yr, ds in ((2025, "MathArena/aime_2025"), (2026, "MathArena/aime_2026")):
            for r in _hf_fetch_rows(ds, "default", "train", 0, 40):
                apool.append({
                    "id": f"aime{yr}_{int(r['problem_idx']):02d}",
                    "year": yr,
                    "problem_idx": int(r["problem_idx"]),
                    "problem": r["problem"],
                    "answer": int(r["answer"]),
                })
        p_aime.write_text(json.dumps(apool, ensure_ascii=False), encoding="utf-8")

    by_yp = {(row["year"], int(row["problem_idx"])): row for row in apool}
    core = [by_yp[(yr, idx)] for idx in range(1, 16) for yr in (2025, 2026) if (yr, idx) in by_yp]
    tail = [by_yp[(yr, idx)] for idx in range(16, 31) for yr in (2025, 2026) if (yr, idx) in by_yp]
    if n_aime <= 0:
        out["aime"] = []
    elif n_aime <= len(core):
        out["aime"] = _evenly_spaced(core, n_aime)
    else:
        out["aime"] = (core + tail)[:n_aime]

    p_lcb = CACHE_DIR / "lcb_v6_pool.json"
    if p_lcb.exists():
        lpool = json.loads(p_lcb.read_text(encoding="utf-8"))
    else:
        print("[FETCH] livecodebench/code_generation_lite test6.jsonl...", flush=True)
        url = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
        raw = _download_bytes(url, timeout=180, retries=3).decode("utf-8")
        exclude_phrases = (
            "any of them",
            "any valid",
            "print any",
            "return any",
            "if there are multiple",
            "absolute or relative error",
        )
        lpool = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            diff = o.get("difficulty")
            if diff not in ("medium", "hard"):
                continue
            q = o.get("question_content") or ""
            ql = q.lower()
            st = o.get("starter_code") or ""
            plat = o.get("platform") or ""
            meta = json.loads(o.get("metadata") or "{}")
            if "interactive" in ql or any(p in ql for p in exclude_phrases):
                continue
            if any(c in st for c in ("TreeNode", "ListNode", "class Node")):
                continue
            if plat == "leetcode" and not meta.get("func_name"):
                continue
            if len(q) > 5000:
                continue

            pub = _decode_lcb_tests(o.get("public_test_cases") or "")
            priv = _decode_lcb_tests(o.get("private_test_cases") or "")
            pub_ok = [tc for tc in pub if len(str(tc.get("input", ""))) + len(str(tc.get("output", ""))) <= 100_000]
            priv_ok = [tc for tc in priv if len(str(tc.get("input", ""))) + len(str(tc.get("output", ""))) <= 100_000]
            priv_keep = priv_ok if len(priv_ok) <= 14 else [priv_ok[int(i * len(priv_ok) / 14)] for i in range(14)]
            raw_keep = pub_ok[:6] + priv_keep
            if not raw_keep:
                continue
            tt = str(raw_keep[0].get("testtype") or ("functional" if plat == "leetcode" else "stdin"))
            compact_tests = [
                {
                    "input": str(tc.get("input", "")),
                    "output": str(tc.get("output", "")),
                    "testtype": str(tc.get("testtype") or tt),
                }
                for tc in raw_keep
            ]
            if plat == "leetcode":
                valid_json = True
                for tc in compact_tests:
                    try:
                        for ln in tc["input"].splitlines():
                            if ln.strip():
                                json.loads(ln)
                        json.loads(tc["output"])
                    except Exception:
                        valid_json = False
                        break
                if not valid_json:
                    continue

            lpool.append({
                "id": f"lcb_{o['question_id']}",
                "question_id": str(o["question_id"]),
                "title": o.get("question_title", ""),
                "platform": plat,
                "difficulty": diff,
                "question": q,
                "starter_code": st,
                "func_name": str(meta.get("func_name") or ""),
                "testtype": tt,
                "tests": compact_tests,
            })
        p_lcb.write_text(json.dumps(lpool, ensure_ascii=False), encoding="utf-8")

    if n_lcb <= 0:
        out["lcb_v6"] = []
    elif n_lcb >= len(lpool):
        out["lcb_v6"] = list(lpool)
    else:
        bucket_keys = [
            ("atcoder", "medium"),
            ("leetcode", "medium"),
            ("atcoder", "hard"),
            ("leetcode", "hard"),
        ]
        buckets = []
        for bi, bk in enumerate(bucket_keys):
            items = sorted([x for x in lpool if (x["platform"], x["difficulty"]) == bk], key=lambda x: x["question_id"])
            want = n_lcb // 4 + (1 if bi < (n_lcb % 4) else 0)
            buckets.append(_evenly_spaced(items, want))
        lpicked: List[dict] = []
        used_ids = set()
        idx = 0
        while len(lpicked) < n_lcb:
            progressed = False
            for b in buckets:
                if idx < len(b) and len(lpicked) < n_lcb:
                    lpicked.append(b[idx])
                    used_ids.add(b[idx]["id"])
                    progressed = True
            if not progressed:
                break
            idx += 1
        if len(lpicked) < n_lcb:
            for item in sorted(lpool, key=lambda x: x["question_id"]):
                if item["id"] not in used_ids and len(lpicked) < n_lcb:
                    lpicked.append(item)
                    used_ids.add(item["id"])
        out["lcb_v6"] = lpicked

    return out

def grade_mcq(ans: str, gold_letter: str, max_letter: str = "D") -> Tuple[bool, str]:
    ans_s = ans.strip()
    pats = [
        (r"FINAL\s*[:=]\s*\*{0,2}\(?([A-__M__])\)?\*{0,2}".replace("__M__", max_letter), re.IGNORECASE),
        (r"\\boxed\{\s*(?:\\text\{)?\(?([A-__M__])\)?\}?\s*\}".replace("__M__", max_letter), re.IGNORECASE),
        (r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)\s*\*{0,2}\(?([A-__M__])\)?\*{0,2}".replace("__M__", max_letter), re.IGNORECASE),
        (r"\*{0,2}\(([A-__M__])\)\*{0,2}\s*\.?\s*$".replace("__M__", max_letter), re.IGNORECASE),
        (r"(?:^|\s)\*{0,2}([A-__M__])\*{0,2}\s*\.?\s*$".replace("__M__", max_letter), re.IGNORECASE),
    ]
    for pat, flags in pats:
        ms = re.findall(pat, ans_s, flags)
        if ms:
            got = ms[-1].upper()
            return (got == gold_letter.upper()), got
    return False, "NONE"

def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip()

def grade_aime(ans: str, gold_int: int) -> Tuple[bool, str]:
    cand = _extract_last_boxed(ans)
    if cand is None:
        ms = re.findall(r"FINAL\s*[:=]\s*([^\n]+)", ans, re.IGNORECASE)
        if ms:
            cand = ms[-1].strip()
    if cand is None:
        ms = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\*{0,2}([-+]?\d+)\*{0,2}", ans, re.IGNORECASE)
        if ms:
            cand = ms[-1].strip()
    if not cand:
        return False, "NONE"
    s = cand.strip().replace("$", "").replace(",", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    val: Optional[int] = None
    try:
        val = int(s)
    except Exception:
        try:
            fr = Fraction(s)
            if fr.denominator == 1:
                val = int(fr.numerator)
        except Exception:
            try:
                fv = float(s)
                if abs(fv - round(fv)) < 1e-6:
                    val = int(round(fv))
            except Exception:
                val = None
    if val is None:
        return False, cand[:40]
    return (val == int(gold_int)), str(val)

def _extract_python_code(ans: str) -> str:
    blks = re.findall(r"```(?:python|py)?\s*(.*?)```", ans, re.DOTALL | re.IGNORECASE)
    if not blks:
        return ans
    code_markers = ("def ", "class ", "input(", "sys.stdin", "print(")
    matched = [b for b in blks if any(m in b for m in code_markers)]
    return matched[-1] if matched else max(blks, key=len)

_LCB_RUNNER_SRC = r'''import copy
import io
import json
import sys
from pathlib import Path

def _norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (tuple, list)):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_val(val) for k, val in v.items()}
    return v

def _eq_val(a, b):
    a = _norm_val(a)
    b = _norm_val(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) <= 1e-5 * max(1.0, abs(float(b)))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq_val(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq_val(a[k], b[k]) for k in a)
    return a == b

def _match_stdout(got_s: str, exp_s: str) -> bool:
    gl = [ln.strip() for ln in got_s.strip().splitlines() if ln.strip()]
    el = [ln.strip() for ln in exp_s.strip().splitlines() if ln.strip()]
    if gl == el:
        return True
    gt = got_s.split()
    et = exp_s.split()
    if len(gt) != len(et) or not gt:
        return False
    for g, e in zip(gt, et):
        if g == e:
            continue
        try:
            fg, fe = float(g), float(e)
            if abs(fg - fe) > 1e-5 * max(1.0, abs(fe)):
                return False
        except Exception:
            return False
    return True

def main():
    meta = json.loads(Path("tests.json").read_text(encoding="utf-8"))
    sol_src = Path("solution.py").read_text(encoding="utf-8")
    res_path = Path("result.json")
    mode = meta["mode"]
    tests = meta["tests"]
    sys.setrecursionlimit(300000)

    def write_res(ok: bool, msg: str):
        res_path.write_text(json.dumps({"ok": ok, "msg": msg}), encoding="utf-8")

    orig_stdin, orig_stdout = sys.stdin, sys.stdout
    try:
        if mode == "stdin":
            try:
                code_obj = compile(sol_src, "solution.py", "exec")
            except Exception as e:
                write_res(False, f"CE: {type(e).__name__}: {e}"[:80])
                return
            for i, tc in enumerate(tests, 1):
                inp = tc["input"]
                exp = tc["output"]
                out_buf = io.StringIO()
                sys.stdin = io.TextIOWrapper(io.BytesIO(inp.encode("utf-8")), encoding="utf-8")
                sys.stdout = out_buf
                try:
                    exec(code_obj, {"__name__": "__main__", "__file__": "solution.py"})
                except SystemExit as se:
                    if se.code not in (None, 0):
                        sys.stdin, sys.stdout = orig_stdin, orig_stdout
                        write_res(False, f"RE@{i}: SystemExit({se.code})"[:80])
                        return
                except Exception as e:
                    sys.stdin, sys.stdout = orig_stdin, orig_stdout
                    write_res(False, f"RE@{i}: {type(e).__name__}: {e}"[:80])
                    return
                finally:
                    sys.stdin, sys.stdout = orig_stdin, orig_stdout
                got_s = out_buf.getvalue()
                if not _match_stdout(got_s, exp):
                    write_res(False, f"WA@{i} (got={got_s.strip()[:28]!r} exp={exp.strip()[:28]!r})")
                    return
            write_res(True, "PASS")
            return

        prelude = (
            "from typing import *\n"
            "import math, collections, heapq, bisect, itertools, functools, string, re, sys\n"
            "from collections import Counter, defaultdict, deque\n"
            "from functools import lru_cache, cache\n"
            "from math import inf, gcd, lcm, comb, perm, sqrt, ceil, floor, log2\n"
        )
        ns = {}
        try:
            code_obj = compile(prelude + "\n" + sol_src, "solution.py", "exec")
            sys.stdout = io.StringIO()
            exec(code_obj, ns)
        except Exception as e:
            sys.stdout = orig_stdout
            write_res(False, f"CE/RE: {type(e).__name__}: {e}"[:80])
            return
        finally:
            sys.stdout = orig_stdout

        fn_name = meta["func_name"]
        sol_cls = ns.get("Solution")
        for i, tc in enumerate(tests, 1):
            args = [json.loads(ln) for ln in tc["input"].splitlines() if ln.strip()]
            exp = json.loads(tc["output"])
            sys.stdout = io.StringIO()
            try:
                if sol_cls is not None and hasattr(sol_cls, fn_name):
                    got = getattr(sol_cls(), fn_name)(*copy.deepcopy(args))
                elif fn_name in ns and callable(ns[fn_name]):
                    got = ns[fn_name](*copy.deepcopy(args))
                else:
                    sys.stdout = orig_stdout
                    write_res(False, f"Missing func {fn_name}")
                    return
            except Exception as e:
                sys.stdout = orig_stdout
                write_res(False, f"RE@{i}: {type(e).__name__}: {e}"[:80])
                return
            finally:
                sys.stdout = orig_stdout
            if not _eq_val(got, exp):
                write_res(False, f"WA@{i} (got={repr(got)[:28]} exp={repr(exp)[:28]})")
                return
        write_res(True, "PASS")
    except Exception as e:
        sys.stdin, sys.stdout = orig_stdin, orig_stdout
        write_res(False, f"RUNNER: {type(e).__name__}: {e}"[:80])

if __name__ == "__main__":
    main()
'''

def grade_lcb(ans: str, item: dict, timeout_s: int = 12) -> Tuple[bool, str]:
    code = _extract_python_code(ans)
    mode = "functional" if item.get("testtype") == "functional" else "stdin"
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        (tdp / "tests.json").write_text(
            json.dumps({"mode": mode, "func_name": item.get("func_name", ""), "tests": item["tests"]}),
            encoding="utf-8",
        )
        runner = tdp / "runner.py"
        runner.write_text(_LCB_RUNNER_SRC, encoding="utf-8")
        try:
            pr = subprocess.run(
                [sys.executable, "-I", str(runner)],
                cwd=str(tdp),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        res_file = tdp / "result.json"
        if res_file.exists():
            obj = json.loads(res_file.read_text(encoding="utf-8"))
            return bool(obj.get("ok")), str(obj.get("msg", ""))[:60]
        err = (pr.stderr or pr.stdout).strip().splitlines()
        return False, (err[-1][:60] if err else f"rc={pr.returncode}")

def _extract_public_samples(question: str, testtype: str) -> List[dict]:
    """Parse sample cases strictly from public problem text (never private tests)."""
    q = question.replace("\r\n", "\n").replace("\r", "\n")
    out: List[dict] = []
    if testtype != "functional":
        pat = re.compile(
            r"Sample Input\s+(\d+)\s*\n+(.*?)\n+\s*Sample Output\s+\1\s*\n+(.*?)(?=\n+\s*(?:Sample Input\s+\d+|Note\b|Explanation\b|---)|$)",
            re.S | re.I,
        )
        for m in pat.finditer(q):
            inp = m.group(2).strip()
            blk = re.split(r"\n\s*\n", m.group(3).strip())[0].strip()
            if inp and blk:
                out.append({"input": inp + "\n", "output": blk + "\n", "testtype": "stdin"})
        return out

    dec = json.JSONDecoder()
    blk_pat = re.compile(
        r"Example\s*\d*\s*:?\s*\n+(.*?)(?=\n\s*(?:Example\s*\d*\s*:|Constraints\s*:|Note\s*:|Follow[- ]up\s*:|$))",
        re.S | re.I,
    )
    for m in blk_pat.finditer(q):
        mi = re.search(r"Input\s*:\s*(.*?)\n\s*Output\s*:\s*(.*)", m.group(1), re.S)
        if not mi:
            continue
        inp_s, out_rest = mi.group(1).strip(), mi.group(2).strip()
        try:
            ov, _ = dec.raw_decode(out_rest.lstrip())
            out_json = json.dumps(ov)
        except Exception:
            continue
        args_lines: List[str] = []
        pos = 0
        ok_args = True
        while pos < len(inp_s):
            while pos < len(inp_s) and inp_s[pos] in " \t\n,":
                pos += 1
            if pos >= len(inp_s):
                break
            eq = inp_s.find("=", pos)
            if eq < 0:
                ok_args = False
                break
            pos = eq + 1
            while pos < len(inp_s) and inp_s[pos] in " \t":
                pos += 1
            try:
                val, end_pos = dec.raw_decode(inp_s, pos)
                args_lines.append(json.dumps(val))
                pos = end_pos
            except Exception:
                ok_args = False
                break
        if ok_args and args_lines:
            out.append({"input": "\n".join(args_lines), "output": out_json, "testtype": "functional"})
    return out

def _run_public_sample_check(ans: str, samples: List[dict], testtype: str, func_name: str) -> Tuple[bool, str]:
    code = _extract_python_code(ans)
    try:
        compile(code, "solution.py", "exec")
    except Exception as e:
        return False, f"CE: {type(e).__name__}: {e}"[:120]
    if not samples:
        return True, "OK"
    return grade_lcb(ans, {"testtype": testtype, "func_name": func_name, "tests": samples}, timeout_s=6)

def _run_python_snippet(code: str, timeout_s: int = 5) -> str:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "verify.py"
        sp.write_text(code, encoding="utf-8")
        try:
            pr = subprocess.run([sys.executable, "-I", str(sp)], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
            return (pr.stdout or "").strip()[:800] or f"(exit {pr.returncode}, no stdout)"
        except subprocess.TimeoutExpired:
            return "(timeout)"

def _fuzz_and_refine_lcb(
    cur_ans: str,
    cur_br: dict,
    samples: List[dict],
    row: dict,
    sys_msg: str,
    orig_prompt: str,
    url: str,
    model: str,
    api_key: str,
    timeout: int,
    reasoning_effort: str,
    enable_thinking: bool,
    rp: float,
    post_think_temp: float,
    fuzz_stats: Optional[dict] = None,
) -> Tuple[str, dict]:
    if find_counterexample_with_llm is None:
        return cur_ans, cur_br
    cand_code = _extract_python_code(cur_ans)
    def _llm_fuzz_call(f_prompt: str) -> str:
        r = stream_chat(
            url, model, "You are an expert competitive programming test engineer.", f_prompt, 2048,
            api_key, timeout, reasoning_effort="low" if reasoning_effort != "off" else "off",
            enable_thinking=enable_thinking, rp=rp, post_think_temp=post_think_temp,
        )
        return r["answer"] or r["reasoning"]
    ce = find_counterexample_with_llm(
        question=row["question"], candidate_code=cand_code, llm_call=_llm_fuzz_call,
        testtype=row["testtype"], func_name=row["func_name"], public_samples=samples, max_cases=50,
    )
    if not ce.found:
        return cur_ans, cur_br
    if fuzz_stats is not None:
        fuzz_stats["fuzz_hits"] = fuzz_stats.get("fuzz_hits", 0) + 1
    code_snip = cand_code[-4000:] if len(cand_code) > 4000 else cand_code
    ce_prompt = (
        f"{orig_prompt}\n\n"
        f"---\nYour solution passed public samples, but a differential stress-test against a verified brute-force oracle "
        f"found a minimal counterexample ({ce.reason}):\n"
        f"Input:\n```\n{ce.input_text}\n```\n"
        f"Expected output:\n```\n{ce.expected_out}\n```\n"
        f"Your output:\n```\n{ce.got_out}\n```\n\n"
        f"Previous candidate:\n```python\n{code_snip}\n```\n\n"
        "Fix the edge-case bug and output a complete Python 3 solution inside a single ```python``` code block."
    )
    rep_res = stream_chat(
        url, model, sys_msg, ce_prompt, 8192, api_key, timeout,
        reasoning_effort="low" if reasoning_effort != "off" else "off",
        enable_thinking=enable_thinking, rp=rp, post_think_temp=post_think_temp,
    )
    new_ans = rep_res["answer"] or rep_res["reasoning"]
    samples_plus = list(samples) + [{"input": ce.input_text, "output": ce.expected_out}]
    ok_new, _ = _run_public_sample_check(new_ans, samples_plus, row["testtype"], row["func_name"])
    if ok_new:
        if fuzz_stats is not None:
            fuzz_stats["fuzz_fixed"] = fuzz_stats.get("fuzz_fixed", 0) + 1
        return new_ans, rep_res
    return cur_ans, cur_br

def _repair_lcb_solution(
    branches: List[dict],
    row: dict,
    sys_msg: str,
    orig_prompt: str,
    url: str,
    model: str,
    api_key: str,
    timeout: int,
    reasoning_effort: str,
    enable_thinking: bool,
    rp: float,
    post_think_temp: float,
    max_repair: int,
    enable_fuzz: bool = False,
    fuzz_stats: Optional[dict] = None,
) -> Tuple[str, dict, bool]:
    samples = _extract_public_samples(row["question"], row["testtype"])
    first_err = "Failed public sample check"
    for br in branches:
        ans_b = br["answer"] or br["reasoning"]
        ok_p, msg_p = _run_public_sample_check(ans_b, samples, row["testtype"], row["func_name"])
        if ok_p:
            if enable_fuzz:
                ans_b, br = _fuzz_and_refine_lcb(ans_b, br, samples, row, sys_msg, orig_prompt, url, model, api_key, timeout, reasoning_effort, enable_thinking, rp, post_think_temp, fuzz_stats)
            return ans_b, br, True
        if first_err == "Failed public sample check":
            first_err = msg_p

    cur_br = branches[0]
    cur_ans = cur_br["answer"] or cur_br["reasoning"]
    cur_err = first_err
    passed_pub = False
    for rnd in range(max_repair):
        prev_code = _extract_python_code(cur_ans)
        code_snip = prev_code[-4000:] if len(prev_code) > 4000 else prev_code
        rep_prompt = (
            f"{orig_prompt}\n\n"
            f"---\nPrevious candidate solution failed public sample check ({cur_err}):\n"
            f"```python\n{code_snip}\n```\n\n"
            "Diagnose the bug concisely and output a complete, fixed Python 3 solution inside a single ```python``` code block."
        )
        rep_res = stream_chat(
            url, model, sys_msg, rep_prompt, 8192, api_key, timeout,
            reasoning_effort="low" if reasoning_effort != "off" else "off",
            enable_thinking=enable_thinking, rp=rp, post_think_temp=post_think_temp,
        )
        cur_ans = rep_res["answer"] or rep_res["reasoning"]
        cur_br = rep_res
        ok_p, cur_err = _run_public_sample_check(cur_ans, samples, row["testtype"], row["func_name"])
        if ok_p:
            passed_pub = True
            break
    if passed_pub and enable_fuzz:
        cur_ans, cur_br = _fuzz_and_refine_lcb(cur_ans, cur_br, samples, row, sys_msg, orig_prompt, url, model, api_key, timeout, reasoning_effort, enable_thinking, rp, post_think_temp, fuzz_stats)
    return cur_ans, cur_br, passed_pub

def _critique_split_vote(
    branches: List[dict],
    br_graded: List[Tuple[bool, str, dict]],
    suite: str,
    sys_msg: str,
    prompt: str,
    grader,
    key_fn,
    url: str,
    model: str,
    api_key: str,
    timeout: int,
    enable_thinking: bool,
    rp: float,
    post_think_temp: float,
) -> Optional[Tuple[bool, str]]:
    cand_groups: Dict[str, List[Tuple[bool, str, dict]]] = {}
    for ok_b, got_b, br in br_graded:
        valid, key = key_fn(got_b)
        if valid:
            cand_groups.setdefault(key, []).append((ok_b, got_b, br))
    if len(cand_groups) < 2:
        return None
    cand_lines = []
    for k, grp in sorted(cand_groups.items(), key=lambda kv: -len(kv[1])):
        ex_br = grp[0][2]
        ex_txt = (ex_br["answer"] or ex_br["reasoning"])[-900:]
        cand_lines.append(f"- Candidate `{k}` (votes={len(grp)}): ...{ex_txt}")
    fmt_hint = "Put ONLY the final integer inside \\boxed{...} on the last line." if suite == "aime" else "Put ONLY the single capital letter on the last line as `FINAL: X`."
    crit_prompt = (
        f"{prompt}\n\n---\nMultiple independent attempts disagreed:\n" + "\n".join(cand_lines) +
        "\n\nVerify the reasoning, equations, and edge cases to decide which answer (or a corrected value) is right. "
        "If helpful for math/counting, include a short Python verification script inside ```python```.\n" + fmt_hint
    )
    cr = stream_chat(url, model, sys_msg, crit_prompt, 4096, api_key, timeout, "low", enable_thinking, rp, post_think_temp)
    c_ans = cr["answer"] or cr["reasoning"]
    m_py = re.search(r"```(?:python|py)\s*(.*?)```", c_ans, re.S | re.I)
    if m_py:
        py_out = _run_python_snippet(m_py.group(1), timeout_s=5)
        ok_pre, got_pre = grader(c_ans)
        if not key_fn(got_pre)[0] or suite == "aime":
            cr2 = stream_chat(
                url, model, sys_msg,
                f"{crit_prompt}\n\nVerification script output:\n```\n{py_out}\n```\nNow confirm the final answer.\n{fmt_hint}",
                1024, api_key, timeout, "low", enable_thinking, rp, post_think_temp,
            )
            c_ans = cr2["answer"] or cr2["reasoning"]
    ok_c, got_c = grader(c_ans)
    if key_fn(got_c)[0]:
        return ok_c, got_c
    return None

_SUITES = ("gpqa_diamond", "supergpqa_hard", "aime", "lcb_v6")

def load_all_results() -> List[dict]:
    if not RES_DIR.exists():
        return []
    out = []
    for p in sorted(RES_DIR.glob("aa_hard_*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return out

def print_leaderboard(rows: List[dict], baseline_tag: str = ""):
    base = next((r for r in reversed(rows) if r.get("tag") == baseline_tag), None) if baseline_tag else None
    print("\n=== Artificial Analysis-Style Hard Benchmark Leaderboard (GPQA-D / SuperGPQA-Hard / AIME25-26 / LCB-v6) ===")
    hdr = f"{'TAG (ENGINE)':<30} {'GPQA-D':>8} {'SuperGPQA':>10} {'AIME25/26':>10} {'LCB-v6':>8} {'OVERALL':>8} {'RETENT':>8} {'AVG tok/s':>10} {'TRUNC':>6} {'TIME':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        lbl = f"{r['tag']} ({r['engine']})"[:30]
        sc = r.get("scores", {})
        ov = r.get("overall_pct", 0.0)
        ret = f"{ov / base['overall_pct'] * 100.0:.1f}%" if (base and base.get("overall_pct")) else "-"
        print(
            f"{lbl:<30} {sc.get('gpqa_diamond', 0):>7.1f}% {sc.get('supergpqa_hard', 0):>9.1f}% "
            f"{sc.get('aime', 0):>9.1f}% {sc.get('lcb_v6', 0):>7.1f}% {ov:>7.1f}% {ret:>8} "
            f"{r.get('avg_tok_s', 0):>10.1f} {r.get('truncated', 0):>6} {r.get('elapsed_min', 0):>6.1f}m"
        )

def write_html(rows: List[dict], out_path: Path):
    trs = []
    for r in rows:
        sc = r.get("scores", {})
        ov = r.get("overall_pct", 0.0)
        tag_e = html.escape(r["tag"])
        eng_e = html.escape(r["engine"])
        mod_e = html.escape(r["model"])
        trs.append(
            f"<tr><td><b>{tag_e}</b><br><small class='m'>{eng_e} / {mod_e}</small></td>"
            f"<td><b>{sc.get('gpqa_diamond', 0):.1f}%</b></td>"
            f"<td><b>{sc.get('supergpqa_hard', 0):.1f}%</b></td>"
            f"<td><b>{sc.get('aime', 0):.1f}%</b></td>"
            f"<td><b>{sc.get('lcb_v6', 0):.1f}%</b></td>"
            f"<td><div class='bw'><div class='b' style='width:{min(100, ov):.1f}%'></div><span class='bv'>{ov:.1f}%</span></div></td>"
            f"<td>{r.get('avg_tok_s', 0):.1f} tok/s</td>"
            f"<td>{r.get('truncated', 0)}</td>"
            f"<td>{r.get('elapsed_min', 0):.1f} min</td></tr>"
        )
    doc = (
        "<!doctype html><html lang='ja'><head><meta charset='utf-8'><title>AMATERASU AA-Hard 90q Benchmark</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0b1120;color:#e2e8f0;padding:28px;margin:0}"
        "table{width:100%;border-collapse:collapse;background:#111827;border-radius:10px;overflow:hidden}"
        "th,td{padding:11px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:13px}"
        "th{background:#1e293b}.m{color:#94a3b8}"
        ".bw{position:relative;background:#1e293b;border-radius:6px;height:22px;min-width:150px;overflow:hidden}"
        ".b{height:100%;background:#38bdf8;opacity:.85}.bv{position:absolute;left:8px;top:2px;font-size:12px;font-weight:700;color:#fff}</style></head><body>"
        "<h2>AMATERASU Artificial Analysis-Grade Hard Benchmark (90q: GPQA-Diamond / SuperGPQA-Hard / AIME 2025-26 / LiveCodeBench v6)</h2>"
        "<table><thead><tr><th>Tag / Engine</th><th>GPQA-Diamond</th><th>SuperGPQA-Hard</th><th>AIME 25/26</th><th>LiveCodeBench v6</th><th>Overall Avg</th><th>Avg Speed</th><th>Truncated</th><th>Duration</th></tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></body></html>"
    )
    out_path.write_text(doc, encoding="utf-8")

def main():
    p = argparse.ArgumentParser(description="AA-Hard 90-Question Frontier Benchmark (GPQA-Diamond / SuperGPQA-Hard / AIME 25-26 / LCB v6)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fetch", help="Download and cache all 4 datasets locally")
    pf.add_argument("--n-gpqa", type=int, default=25)
    pf.add_argument("--n-supergpqa", type=int, default=20)
    pf.add_argument("--n-aime", type=int, default=25)
    pf.add_argument("--n-lcb", type=int, default=20)

    pr = sub.add_parser("run", help="Run the 4-pillar AA-Hard benchmark against a live OpenAI-compatible server")
    pr.add_argument("--url", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--engine", default="amaterasu-v6.0")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--api-key", default="EMPTY")
    pr.add_argument("--n-gpqa", type=int, default=25)
    pr.add_argument("--n-supergpqa", type=int, default=20)
    pr.add_argument("--n-aime", type=int, default=25)
    pr.add_argument("--n-lcb", type=int, default=20)
    pr.add_argument("--max-tokens", type=int, default=4096)
    pr.add_argument("--timeout", type=int, default=900)
    pr.add_argument("--reasoning-effort", default="", choices=["", "off", "none", "low", "medium", "high", "xhigh"])
    pr.add_argument("--fork", type=int, default=1)
    pr.add_argument("--fork-temps", default="0.0,0.35,0.65,0.95")
    pr.add_argument("--enable-thinking", action="store_true")
    pr.add_argument("--batch", type=int, default=4)
    pr.add_argument("--workers", type=int, default=1)
    pr.add_argument("--rp", type=float, default=-1.0, help="Repetition penalty (-1=auto: 1.0 when thinking else 1.05)")
    pr.add_argument("--post-think-temp", type=float, default=-1.0, help="Override temperature after </think> (-1=off)")
    pr.add_argument("--stop-mode", type=int, default=0, choices=[0, 1, 2], help="Fork stop_mode (0=all, 1=race, 2=early-consensus)")
    pr.add_argument("--lcb-repair", type=int, default=0, help="Max public-sample self-repair rounds for LCB-v6")
    pr.add_argument("--fork-critique", action="store_true", help="Run 1-turn Python-verified critique on split-vote fork answers")
    pr.add_argument("--adaptive-fork", action="store_true", help="Task-adaptive Fork: single-shot first, escalate to Fork only on failure/truncation/low-confidence")
    pr.add_argument("--lcb-fuzz", action="store_true", help="Run CPU-parallel differential fuzzing against a verified brute-force oracle for LCB-v6")

    pc = sub.add_parser("compare", help="Compare saved AA-Hard runs")
    pc.add_argument("--baseline", default="")

    args = p.parse_args()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "aa_hard_dashboard.html"

    if args.cmd == "fetch":
        ds = load_or_fetch_aa_datasets(args.n_gpqa, args.n_supergpqa, args.n_aime, args.n_lcb)
        for k in _SUITES:
            print(f"[CACHE] {k}: selected={len(ds[k])}")
        for fn in sorted(CACHE_DIR.glob("*.json")):
            sz_mb = fn.stat().st_size / (1024 * 1024)
            cnt = len(json.loads(fn.read_text(encoding="utf-8")))
            print(f"  {fn.name:<28} pool={cnt:>4}  size={sz_mb:.2f} MB")
        return

    if args.cmd == "compare":
        rows = load_all_results()
        print_leaderboard(rows, args.baseline)
        write_html(rows, html_path)
        print(f"\n[AA-HARD HTML DASHBOARD] {html_path}")
        return

    fork_k = max(1, min(4, int(args.fork)))
    batch_k = 1 if fork_k > 1 else max(1, min(8, int(args.batch)))
    workers_n = 1 if (fork_k > 1 or batch_k > 1) else max(1, min(16, int(args.workers)))
    fork_temps = [float(x.strip()) for x in str(args.fork_temps).split(",") if x.strip()] or [0.0, 0.35, 0.65, 0.95]

    ds = load_or_fetch_aa_datasets(args.n_gpqa, args.n_supergpqa, args.n_aime, args.n_lcb)
    total_q = sum(len(ds[s]) for s in _SUITES)
    mode_lbl = f"fork={fork_k} temps={fork_temps[:fork_k]}" if fork_k > 1 else (f"batch={batch_k}" if batch_k > 1 else (f"workers={workers_n}" if workers_n > 1 else "single"))
    print(
        f"[AA-HARD] Start ({mode_lbl}): GPQA-Diamond={len(ds['gpqa_diamond'])}, "
        f"SuperGPQA-Hard={len(ds['supergpqa_hard'])}, AIME25/26={len(ds['aime'])}, "
        f"LCB-v6={len(ds['lcb_v6'])} (total={total_q}, max_tokens={args.max_tokens})"
    )

    t_start = time.perf_counter()
    done = 0
    truncated = 0
    all_speeds: List[float] = []
    all_fork_ms: List[float] = []
    adaptive_fork = bool(args.adaptive_fork) and fork_k > 1
    adaptive_stats = {"enabled": adaptive_fork, "single_pass": 0, "escalated_fork": 0, "fuzz_hits": 0, "fuzz_fixed": 0}
    all_prefill_ms: List[float] = []
    batch_tot_toks = 0
    batch_tot_s = 0.0
    misses: List[dict] = []
    b0_counts = {s: [0, 0] for s in _SUITES}
    maj_counts = {s: [0, 0] for s in _SUITES}
    passk_counts = {s: [0, 0] for s in _SUITES}

    def _score_dict(cnt_map: Dict[str, List[int]]) -> dict:
        sc = {k: round((v[0] / v[1] * 100.0) if v[1] else 0.0, 1) for k, v in cnt_map.items()}
        active = [sc[k] for k in _SUITES if cnt_map[k][1] > 0]
        sc["overall_pct"] = round(sum(active) / len(active), 1) if active else 0.0
        return sc

    def _is_trunc_res(r: dict, max_t: int) -> bool:
        return (r["finish_reason"] == "length") or (r["out_tokens"] >= max_t - 4) or (r["out_tokens"] in (1024, 2048) and not r["answer"].strip().endswith((".", "}", "`")))

    mt_aime = max(1024, int(args.max_tokens))
    mt_lcb = max(1024, int(args.max_tokens * 0.875))
    mt_gpqa = max(1024, int(args.max_tokens * 0.75))
    mt_sg = max(1024, int(args.max_tokens * 0.625))

    gpqa_jobs = []
    for row in ds["gpqa_diamond"]:
        prompt = (
            "Answer the following PhD-level science multiple-choice question. "
            "Reason concisely and directly, then put ONLY the single capital letter (A, B, C, or D) on the last line as `FINAL: X`.\n\n"
            f"{row['question']}"
        )
        gpqa_jobs.append((
            row["id"],
            row["answer"],
            "You are an expert research scientist.",
            prompt,
            mt_gpqa,
            lambda a, gold=row["answer"]: grade_mcq(a, gold, "D"),
            lambda g: (g != "NONE", g),
        ))

    letters = "ABCDEFGHIJ"
    sg_jobs = []
    for row in ds["supergpqa_hard"]:
        opts = row["options"][:10]
        max_l = letters[len(opts) - 1]
        opts_txt = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts))
        prompt = (
            f"Answer the following expert-level multiple-choice question ({row.get('discipline','')}: {row.get('field','')}). "
            f"Reason concisely and directly, then put ONLY the single capital letter (A-{max_l}) on the last line as `FINAL: X`.\n\n"
            f"Question: {row['question']}\n\nOptions:\n{opts_txt}"
        )
        sg_jobs.append((
            row["id"],
            row["answer"],
            "You are an expert problem solver across academic disciplines.",
            prompt,
            mt_sg,
            lambda a, gold=row["answer"], ml=max_l: grade_mcq(a, gold, ml),
            lambda g: (g != "NONE", g),
        ))

    aime_jobs = []
    for row in ds["aime"]:
        prompt = (
            "Solve the following AIME competition math problem concisely step by step. "
            "The answer is an exact integer from 0 to 999. "
            "Put ONLY the final integer inside \\boxed{...} on the last line.\n\n"
            f"Problem: {row['problem']}"
        )
        aime_jobs.append((
            row["id"],
            str(row["answer"]),
            "You are a mathematical Olympiad expert.",
            prompt,
            mt_aime,
            lambda a, gold=row["answer"]: grade_aime(a, gold),
            lambda g: (g != "NONE", g),
        ))

    lcb_jobs = []
    lcb_meta_map: Dict[str, dict] = {}
    for row in ds["lcb_v6"]:
        lcb_meta_map[row["id"]] = row
        if row["testtype"] == "functional" and row["starter_code"].strip():
            prompt = (
                f"Briefly analyze the algorithm in under 15 lines, then output the complete valid Python 3 `class Solution` implementing `{row['func_name']}` "
                "inside a single ```python``` code block (do not put scratchpad comments inside the code block).\n\n"
                f"Problem:\n{row['question']}\n\nStarter Code:\n```python\n{row['starter_code']}\n```"
            )
        else:
            prompt = (
                "Briefly analyze the algorithm in under 15 lines, then output a complete runnable Python 3 script reading from `stdin` and printing to `stdout` "
                "inside a single ```python``` code block (do not put scratchpad comments inside the code block).\n\n"
                f"Problem:\n{row['question']}"
            )
        lcb_jobs.append((
            row["id"],
            "PASS",
            "You are an expert competitive programmer.",
            prompt,
            mt_lcb,
            lambda a, it=row: grade_lcb(a, it),
            None,
        ))

    def _record_and_print(suite: str, qid: str, gold: str, got: str, ok: bool, br: dict, j_max_t: int, eff_spd: float):
        nonlocal done, truncated
        done += 1
        b0_counts[suite][0] += int(ok)
        b0_counts[suite][1] += 1
        maj_counts[suite][0] += int(ok)
        maj_counts[suite][1] += 1
        passk_counts[suite][0] += int(ok)
        passk_counts[suite][1] += 1
        is_tr = _is_trunc_res(br, j_max_t)
        if is_tr:
            truncated += 1
        ans = br["answer"] or br["reasoning"]
        if not ok:
            misses.append({
                "suite": suite,
                "id": qid,
                "gold": gold,
                "got": got,
                "finish": br["finish_reason"],
                "out_tokens": br["out_tokens"],
                "tail": ans[-120:].replace("\n", " "),
            })
        el = time.perf_counter() - t_start
        eta = (el / done) * (total_q - done)
        cur_acc = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
        det = f"got={got[:10]}/exp={gold[:10]}" if gold != "PASS" else got
        flag = f" [TRUNC! {br['out_tokens']}t]" if is_tr else ""
        print(
            f"[{done:>3}/{total_q}] {suite:<14} {'PASS' if ok else 'FAIL':<4} ({det:<22}) | "
            f"{eff_spd:>5.1f} eff tok/s | {suite}={cur_acc:>5.1f}% | ETA {eta/60:>4.1f}m{flag}"
        )

    def run_suite_seq(suite: str, jobs: list):
        nonlocal done, truncated, batch_tot_toks, batch_tot_s
        if not jobs:
            return
        if batch_k > 1 and fork_k <= 1:
            step_n = min(256, len(jobs))
            for start in range(0, len(jobs), step_n):
                chunk = jobs[start : start + step_n]
                max_t = max(j[4] for j in chunk)
                bres = batch_chat(args.url, args.model, [(j[2], j[3]) for j in chunk], max_t, args.api_key, args.timeout, args.enable_thinking, max_parallel=batch_k, rp=args.rp, reasoning_effort=args.reasoning_effort)
                all_speeds.append(bres["eff_tok_s"])
                all_prefill_ms.append(bres.get("prefill_ms", 0.0))
                btok = int(bres.get("total_tokens") or 0)
                batch_tot_toks += btok
                batch_tot_s += (btok / bres["eff_tok_s"]) if (btok > 0 and bres["eff_tok_s"] > 0) else float(bres.get("e2e_s") or 0.0)
                for (qid, gold, _sys, _prm, j_max_t, grader, _kf), br in zip(chunk, bres["items"]):
                    ans = br["answer"] or br["reasoning"]
                    ok, got = grader(ans)
                    _record_and_print(suite, qid, gold, got, ok, br, j_max_t, bres["eff_tok_s"])
            return

        if fork_k <= 1 and workers_n > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers_n) as ex:
                job_futs = [
                    (j, ex.submit(stream_chat, args.url, args.model, j[2], j[3], j[4], args.api_key, args.timeout, args.reasoning_effort, args.enable_thinking, args.rp, args.post_think_temp))
                    for j in jobs
                ]
                res_items = [(j, fut.result()) for j, fut in job_futs]
        else:
            res_items = []
            for j in jobs:
                qid, gold, sys_msg, prompt, max_t, grader, key_fn = j
                if adaptive_fork:
                    res = stream_chat(args.url, args.model, sys_msg, prompt, max_t, args.api_key, args.timeout, args.reasoning_effort, args.enable_thinking, args.rp, args.post_think_temp)
                    escalate = _is_trunc_res(res, max_t)
                    if not escalate and suite == "lcb_v6" and qid in lcb_meta_map:
                        rep_ans0, rep_br0, passed0 = _repair_lcb_solution(
                            [res], lcb_meta_map[qid], sys_msg, prompt, args.url, args.model, args.api_key,
                            args.timeout, args.reasoning_effort, args.enable_thinking, args.rp, args.post_think_temp,
                            max_repair=max(0, args.lcb_repair), enable_fuzz=bool(args.lcb_fuzz), fuzz_stats=adaptive_stats,
                        )
                        if passed0:
                            res = dict(rep_br0, _pre_repaired_ans=rep_ans0, _used_fork=False)
                        else:
                            escalate = True
                    elif not escalate and key_fn is not None:
                        ans0 = res["answer"] or res["reasoning"]
                        _, g0 = grader(ans0)
                        if not key_fn(g0)[0]:
                            escalate = True
                    if escalate:
                        adaptive_stats["escalated_fork"] += 1
                        res = fork_chat(args.url, args.model, sys_msg, prompt, max_t, fork_k, fork_temps, args.api_key, args.timeout, args.enable_thinking, args.reasoning_effort, args.rp, args.stop_mode, args.post_think_temp)
                        res["_used_fork"] = True
                    else:
                        adaptive_stats["single_pass"] += 1
                        res["_used_fork"] = False
                elif fork_k > 1:
                    res = fork_chat(args.url, args.model, sys_msg, prompt, max_t, fork_k, fork_temps, args.api_key, args.timeout, args.enable_thinking, args.reasoning_effort, args.rp, args.stop_mode, args.post_think_temp)
                    res["_used_fork"] = True
                else:
                    res = stream_chat(args.url, args.model, sys_msg, prompt, max_t, args.api_key, args.timeout, args.reasoning_effort, args.enable_thinking, args.rp, args.post_think_temp)
                    res["_used_fork"] = False
                res_items.append((j, res))

        for (qid, gold, sys_msg, prompt, max_t, grader, key_fn), res in res_items:
            used_fork = bool(res.get("_used_fork", fork_k > 1 and "branches" in res))
            branches = res["branches"] if used_fork else [res]
            if used_fork:
                all_fork_ms.append(res.get("fork_ms", 0.0))
            if suite == "lcb_v6" and "_pre_repaired_ans" in res:
                ok_r, got_r = grader(res["_pre_repaired_ans"])
                b0_ok, b0_got, maj_ok, maj_got, passk_ok = ok_r, got_r, ok_r, got_r, ok_r
            elif suite == "lcb_v6" and (args.lcb_repair > 0 or args.lcb_fuzz) and qid in lcb_meta_map:
                rep_ans, rep_br, _ = _repair_lcb_solution(
                    branches, lcb_meta_map[qid], sys_msg, prompt, args.url, args.model, args.api_key,
                    args.timeout, args.reasoning_effort, args.enable_thinking, args.rp, args.post_think_temp,
                    args.lcb_repair, enable_fuzz=bool(args.lcb_fuzz), fuzz_stats=adaptive_stats,
                )
                ok_r, got_r = grader(rep_ans)
                b0_ok, b0_got, maj_ok, maj_got, passk_ok = ok_r, got_r, ok_r, got_r, ok_r
            else:
                br_graded = []
                for br in branches:
                    ans_b = br["answer"] or br["reasoning"]
                    ok_b, got_b = grader(ans_b)
                    br_graded.append((ok_b, got_b, br))
                b0_ok, b0_got, _ = br_graded[0]
                passk_ok = any(x[0] for x in br_graded)
                if len(br_graded) == 1:
                    maj_ok, maj_got = b0_ok, b0_got
                elif key_fn is None:
                    maj_ok, maj_got = passk_ok, ("PASS" if passk_ok else b0_got)
                else:
                    crit_res = (
                        _critique_split_vote(
                            branches, br_graded, suite, sys_msg, prompt, grader, key_fn,
                            args.url, args.model, args.api_key, args.timeout,
                            args.enable_thinking, args.rp, args.post_think_temp,
                        )
                        if args.fork_critique
                        else None
                    )
                    if crit_res is not None:
                        maj_ok, maj_got = crit_res
                    else:
                        vote_items = [(valid, key, ok_b, got_b) for ok_b, got_b, _ in br_graded for valid, key in [key_fn(got_b)]]
                        maj_ok, maj_got = _majority_vote(vote_items)
            done += 1
            b0_counts[suite][0] += int(b0_ok)
            b0_counts[suite][1] += 1
            maj_counts[suite][0] += int(maj_ok)
            maj_counts[suite][1] += 1
            passk_counts[suite][0] += int(passk_ok)
            passk_counts[suite][1] += 1
            all_speeds.append(res["tok_s"])
            if _is_trunc_res(res, max_t):
                truncated += 1
            if not maj_ok:
                ans0 = res["answer"] or res["reasoning"]
                misses.append({"suite": suite, "id": qid, "gold": gold, "got": maj_got, "b0": b0_got, "finish": res["finish_reason"], "out_tokens": res["out_tokens"], "tail": ans0[-120:].replace("\n", " ")})
            el = time.perf_counter() - t_start
            eta = (el / done) * (total_q - done)
            cur_acc = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
            det = f"got={maj_got[:10]}/exp={gold[:10]}" if gold != "PASS" else maj_got
            print(f"[{done:>3}/{total_q}] {suite:<14} {'PASS' if maj_ok else 'FAIL':<4} ({det:<22}) | {res['tok_s']:>5.1f} tok/s | {suite}={cur_acc:>5.1f}% | ETA {eta/60:>4.1f}m")

    run_suite_seq("aime", aime_jobs)
    run_suite_seq("lcb_v6", lcb_jobs)
    run_suite_seq("gpqa_diamond", gpqa_jobs)
    run_suite_seq("supergpqa_hard", sg_jobs)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    maj_full = _score_dict(maj_counts)
    overall = maj_full["overall_pct"]
    scores = {k: maj_full[k] for k in _SUITES}
    now = datetime.now()
    avg_spd = round(batch_tot_toks / batch_tot_s, 2) if (batch_k > 1 and batch_tot_toks > 0 and batch_tot_s > 0) else (round(statistics.mean(all_speeds), 2) if all_speeds else 0.0)
    rec = {
        "run_id": now.strftime("aa_hard_%Y%m%d_%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "engine": args.engine,
        "model": args.model,
        "tag": args.tag,
        "counts": maj_counts,
        "scores": scores,
        "overall_pct": overall,
        "avg_tok_s": avg_spd,
        "truncated": truncated,
        "elapsed_min": round(elapsed_min, 2),
        "sample_misses": misses,
        "adaptive_fork": adaptive_stats,
    }
    if batch_k > 1:
        rec["batch"] = {
            "k": batch_k,
            "avg_eff_tok_s": rec["avg_tok_s"],
            "avg_prefill_ms": round(statistics.mean(all_prefill_ms), 2) if all_prefill_ms else 0.0,
        }
        print(
            f"\n=== AA-Hard Batch-{batch_k} Summary: avg={rec['avg_tok_s']:.1f} eff tok/s | "
            f"avg_prefill={rec['batch']['avg_prefill_ms']:.2f} ms | Overall={overall:.1f}% ({elapsed_min:.2f} min) ==="
        )

    jp = RES_DIR / f"{rec['run_id']}_{args.tag}.json"
    jp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    if misses:
        print("\n--- Miss Diagnostics (First 8) ---")
        for m in misses[:8]:
            print(f"  [{m['suite']}:{m['id']}] gold={m['gold']} | got={m['got']} | finish={m['finish']} ({m.get('out_tokens',0)}t) | tail=...{m['tail']}")

    rows = load_all_results()
    print_leaderboard(rows)
    write_html(rows, html_path)
    print(f"\n[SAVED] {jp}\n[AA-HARD HTML DASHBOARD] {html_path}")

if __name__ == "__main__":
    main()
