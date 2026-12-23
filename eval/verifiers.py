"""Programmatic verifiers for coding, math reasoning, tool calling, and loop detection."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_LAST_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def strip_thinking(text: str) -> Tuple[str, str]:
    """Split model output into ``(thinking, final_answer)``.

    Handles multiple or unclosed ``<think>`` blocks cleanly.
    """
    if not text:
        return "", ""

    matches = _THINK_PAIR_RE.findall(text)
    if matches:
        thinking = "\n\n".join(m.strip() for m in matches if m.strip())
        final = _THINK_PAIR_RE.sub("", text).strip()
        return thinking, final

    lower = text.lower()
    if "<think>" in lower and "</think>" not in lower:
        idx = lower.index("<think>")
        return text[idx + len("<think>") :].strip(), ""

    if "</think>" in lower:
        idx = lower.rindex("</think>")
        return text[:idx].replace("<think>", "").strip(), text[idx + len("</think>") :].strip()

    return "", text.strip()


def detect_repetition_loop(text: str) -> bool:
    """Detect degenerate repetition loops or unclosed empty-answer thinking traces."""
    if not text or not text.strip():
        return True

    thinking, final = strip_thinking(text)
    lower = text.lower()
    if "<think>" in lower and "</think>" not in lower and not final:
        return True

    words = re.findall(r"\S+", text.lower())
    if len(words) >= 48:
        window_size = 12
        windows = Counter(
            " ".join(words[i : i + window_size])
            for i in range(len(words) - window_size + 1)
        )
        if windows and windows.most_common(1)[0][1] >= 4:
            return True

    if len(text) >= 300:
        stride = 20
        chunk_len = 60
        chunks = Counter(
            text[i : i + chunk_len].strip()
            for i in range(0, len(text) - chunk_len + 1, stride)
            if len(text[i : i + chunk_len].strip()) >= 40
        )
        if chunks and chunks.most_common(1)[0][1] >= 5:
            return True

    # Detect pathological single-line repetition inside thinking
    if thinking:
        lines = [ln.strip() for ln in thinking.splitlines() if len(ln.strip()) >= 25]
        if lines:
            lc = Counter(lines)
            if lc.most_common(1)[0][1] >= 5:
                return True

    return False


def extract_python_code(text: str) -> str:
    """Extract the most likely final Python code snippet from model output."""
    _, final = strip_thinking(text)
    source = final if final else text
    blocks = _CODE_BLOCK_RE.findall(source)
    if blocks:
        # Prefer the last non-empty block that defines a function/class or has substantive code.
        for block in reversed(blocks):
            cleaned = block.strip()
            if cleaned and ("def " in cleaned or "class " in cleaned or "return " in cleaned):
                return cleaned
        return blocks[-1].strip()
    return source.strip()


def verify_python_code(
    code: str,
    tests: str,
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """Execute ``code`` + ``tests`` in an isolated subprocess with a hard timeout."""
    if not code or not code.strip():
        return False, "empty_code"
    if not tests or not tests.strip():
        return False, "empty_tests"

    script = f"{code.rstrip()}\n\n{tests.rstrip()}\n"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            encoding="utf-8",
            delete=False,
        ) as f:
            f.write(script)
            tmp_path = f.name

        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"}
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return False, err[:500]
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout:.1f}s"
    except Exception as exc:
        return False, f"exec_error:{exc}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content inside the last ``\\boxed{...}`` with balanced nested braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        marker = "\\fbox{"
        idx = text.rfind(marker)
    if idx == -1:
        return None

    pos = idx + len(marker)
    depth = 1
    out: List[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        pos += 1

    if depth != 0:
        return None
    return "".join(out).strip()


def extract_math_answer(text: str) -> str:
    """Extract final math answer from ``\\boxed{...}``, ``#### ...``, or trailing number."""
    if not text:
        return ""
    _, final = strip_thinking(text)
    source = final if final else text

    boxed = _extract_last_boxed(source)
    if boxed is not None:
        return boxed

    hash_matches = _GSM8K_HASH_RE.findall(source)
    if hash_matches:
        return hash_matches[-1].strip().rstrip(".")

    # Fallback: last line matching "answer is X" or trailing numeric literal.
    ans_line = re.search(
        r"(?:final answer|the answer)\s*(?:is|:)\s*([^\n]+)",
        source,
        flags=re.IGNORECASE,
    )
    if ans_line:
        candidate = ans_line.group(1).strip().strip("$").rstrip(".")
        boxed_inner = _extract_last_boxed(candidate)
        return boxed_inner if boxed_inner is not None else candidate

    nums = _LAST_NUMBER_RE.findall(source.replace("\\$", ""))
    if nums:
        return nums[-1].replace(",", "")

    return source.strip().splitlines()[-1].strip() if source.strip() else ""


def _strip_math_wrappers(expr: str) -> str:
    """Strip common LaTeX wrappers, escaped currency, units, LHS assignments, and approx tails."""
    s = (expr or "").strip()
    # Remove escaped dollars and raw dollars BEFORE stripping whitespace/symbols.
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%").replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", " ")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("−", "-")
    # Strip trailing approximate decimal suffix like "\approx 7.14" or "≈ 7.14"
    s = re.sub(r"(?:\\approx|≈).*$", "", s)
    # Strip trailing text units like "\text{ cm}" or "\text{dollars}"
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\mathrm\{[^}]*\}", "", s)
    # Normalize braceless \sqrt2 -> \sqrt{2} and \frac12 -> \frac{1}{2}
    s = re.sub(r"\\sqrt([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = s.replace("\\quad", "").replace("\\qquad", "")
    s = re.sub(r"\s+", "", s).rstrip(".")
    # Drop trailing unit words when gold is numeric/symbolic (handled safely by caller too)
    return s


def _normalize_math_str(expr: str) -> str:
    return _strip_math_wrappers(expr)


def _strip_lhs_assignment(s: str) -> str:
    """Drop leading single-identifier assignment like 'w=6-5i' or 'DE=\\sqrt{51}'."""
    if "=" in s:
        parts = s.split("=")
        if len(parts) == 2 and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_']{0,8}", parts[0]):
            return parts[1]
    return s


def _to_sympy_expr(expr: str) -> Any:
    """Convert a simple LaTeX or plain math string to a SymPy expression."""
    import sympy as sp

    s = _strip_lhs_assignment(_normalize_math_str(expr))
    if not s:
        raise ValueError("empty")

    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    # Handle implicit multiplication like 11sqrt(2) or 2pi
    s = re.sub(r"(\d)(sqrt|pi|[a-zA-Z])", r"\1*\2", s)
    s = s.replace("^", "**")
    s = s.replace("\\pi", "pi")
    s = s.replace("i", "I") if re.search(r"(?<![a-zA-Z])i(?![a-zA-Z])", s) else s
    if s.endswith("%"):
        return sp.sympify(s[:-1]) / 100
    if re.search(r"[^0-9a-zA-Z_+\-*/().]", s):
        raise ValueError("unsupported chars")
    return sp.sympify(s)


def _try_float(expr: str) -> Optional[float]:
    s = _strip_lhs_assignment(_normalize_math_str(expr))
    if not s:
        return None
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0
        except ValueError:
            return None
    frac_match = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac_match:
        sign = -1.0 if frac_match.group(1) == "-" else 1.0
        den_f = float(frac_match.group(3))
        if den_f != 0:
            return sign * float(frac_match.group(2)) / den_f
    if re.fullmatch(r"-?\d+/\d+", s):
        num, den = s.split("/")
        den_f = float(den)
        if den_f != 0:
            return float(num) / den_f
    try:
        return float(s)
    except ValueError:
        return None


def verify_math_answer(
    prediction: str,
    gold: str,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> bool:
    """Verify mathematical equivalence using math_verify, SymPy, and numeric tolerance."""
    pred_ans = extract_math_answer(prediction)
    gold_ans = extract_math_answer(gold) if "\\boxed" in gold or "####" in gold else gold.strip()

    norm_pred = _normalize_math_str(pred_ans)
    norm_gold = _normalize_math_str(gold_ans)
    if not norm_pred or not norm_gold:
        return False

    pred_candidates = [norm_pred]
    stripped_pred = _strip_lhs_assignment(norm_pred)
    if stripped_pred != norm_pred:
        pred_candidates.append(stripped_pred)

    gold_candidates = [norm_gold]
    stripped_gold = _strip_lhs_assignment(norm_gold)
    if stripped_gold != norm_gold:
        gold_candidates.append(stripped_gold)

    for pc in pred_candidates:
        for gc in gold_candidates:
            if pc.lower() == gc.lower():
                return True

    # 1. Try math_verify if installed (try normalized + raw candidates)
    try:
        from math_verify import parse, verify as mv_verify

        for pc in [pred_ans] + pred_candidates:
            for gc in [gold_ans] + gold_candidates:
                try:
                    if mv_verify(parse(gc), parse(pc)):
                        return True
                except Exception:
                    continue
    except Exception:
        pass

    # 2. Numeric tolerance check
    for pc in pred_candidates:
        pf = _try_float(pc)
        if pf is None or not math.isfinite(pf):
            continue
        for gc in gold_candidates:
            gf = _try_float(gc)
            if gf is not None and math.isfinite(gf):
                if math.isclose(pf, gf, rel_tol=rtol, abs_tol=atol):
                    return True

    # 3. SymPy symbolic equivalence check
    try:
        import sympy as sp

        for pc in pred_candidates:
            for gc in gold_candidates:
                try:
                    pe = _to_sympy_expr(pc)
                    ge = _to_sympy_expr(gc)
                    if sp.simplify(pe - ge) == 0:
                        return True
                    pval = complex(pe.evalf())
                    gval = complex(ge.evalf())
                    if abs(pval - gval) <= max(atol, rtol * max(abs(pval), abs(gval))):
                        return True
                except Exception:
                    continue
    except Exception:
        pass

    return False


def _normalize_arg_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, list):
        return [_normalize_arg_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize_arg_value(v) for k, v in sorted(value.items())}
    return value


def _arg_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k, v in expected.items():
            if k not in actual or not _arg_matches(actual[k], v):
                return False
        return True
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_arg_matches(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-4, abs_tol=1e-6)
    return _normalize_arg_value(actual) == _normalize_arg_value(expected)


def parse_tool_calls(
    text: str,
    api_tool_calls: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract normalized ``[{"name": ..., "arguments": {...}}]`` tool calls."""
    calls: List[Dict[str, Any]] = []

    if api_tool_calls:
        for tc in api_tool_calls:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                continue
            if name:
                calls.append({"name": name, "arguments": args})
        if calls:
            return calls

    _, final = strip_thinking(text or "")
    source = final if final else (text or "")
    for raw_block in _TOOL_CALL_RE.findall(source):
        raw_block = raw_block.strip()
        try:
            obj = json.loads(raw_block)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        continue
                if isinstance(args, dict):
                    calls.append({"name": str(obj["name"]), "arguments": args})
            continue
        except json.JSONDecodeError:
            pass

        # Fallback: Qwen3.5 native XML format: <function=name><parameter=k>v</parameter></function>
        for fn_name, fn_body in re.findall(r"<function=([^>\s]+)>([\s\S]*?)</function>", raw_block, flags=re.IGNORECASE):
            args_dict: Dict[str, Any] = {}
            for pk, pv in re.findall(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>", fn_body, flags=re.IGNORECASE):
                val_str = pv.strip()
                try:
                    val: Any = json.loads(val_str)
                except json.JSONDecodeError:
                    val = val_str
                args_dict[pk.strip()] = val
            calls.append({"name": fn_name.strip(), "arguments": args_dict})
    return calls


def verify_tool_eval(
    prediction: str,
    expected: Dict[str, Any],
    api_tool_calls: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, str]:
    """Verify tool-calling behavior against an eval spec from ``tool_eval_50.jsonl``."""
    calls = parse_tool_calls(prediction, api_tool_calls=api_tool_calls)
    _, final = strip_thinking(prediction or "")

    expect_no_tool = bool(expected.get("expect_no_tool", False))
    expected_calls = expected.get("expected_calls") or []
    expected_substrings = expected.get("expected_substrings") or []

    if expect_no_tool:
        if calls:
            return False, f"unexpected_tool_call:{[c['name'] for c in calls]}"
        lower_final = final.lower()
        for sub in expected_substrings:
            if sub.lower() not in lower_final:
                return False, f"missing_substring:{sub}"
        return True, ""

    if not expected_calls:
        if calls:
            return False, "unexpected_tool_call_when_final_expected"
        lower_final = final.lower()
        for sub in expected_substrings:
            if sub.lower() not in lower_final:
                return False, f"missing_substring:{sub}"
        return True, ""

    if len(calls) < len(expected_calls):
        return False, f"too_few_calls:{len(calls)}<{len(expected_calls)}"

    allow_extra = bool(expected.get("allow_extra_calls", False))
    if not allow_extra and len(calls) != len(expected_calls):
        return False, f"call_count_mismatch:{len(calls)}!={len(expected_calls)}"

    used = set()
    for exp in expected_calls:
        exp_name = exp["name"]
        exp_args = exp.get("required_args") or {}
        matched_idx = None
        for idx, act in enumerate(calls):
            if idx in used or act["name"] != exp_name:
                continue
            if _arg_matches(act["arguments"], exp_args):
                matched_idx = idx
                break
        if matched_idx is None:
            return False, f"missing_or_mismatched_call:{exp_name}"
        used.add(matched_idx)

    return True, ""
