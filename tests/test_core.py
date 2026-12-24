"""Fast CPU unit tests for tool_eval_50, dedup, programmatic verifiers, and .gitignore safety."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dedup import Deduplicator, exact_hash, normalize_text
from eval.verifiers import (
    detect_repetition_loop,
    extract_math_answer,
    extract_python_code,
    parse_tool_calls,
    strip_thinking,
    verify_math_answer,
    verify_python_code,
    verify_tool_eval,
)
from train.iterate_controller import identify_weakest_domains, should_promote_checkpoint


class TestToolEval50(unittest.TestCase):
    def test_schema_and_counts(self) -> None:
        path = ROOT / "eval" / "tool_eval_50.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 50)

        ids = [r["id"] for r in rows]
        self.assertEqual(len(set(ids)), 50, "Duplicate IDs found in tool_eval_50.jsonl")

        user_prompts = [
            " ".join(m["content"] for m in r["messages"] if m["role"] == "user")
            for r in rows
        ]
        self.assertEqual(len(set(user_prompts)), 50, "Duplicate user prompts found in tool_eval_50.jsonl")

        cats = Counter(r["category"] for r in rows)
        self.assertEqual(cats["single_call"], 15)
        self.assertEqual(cats["nested_schema"], 10)
        self.assertEqual(cats["parallel_calls"], 10)
        self.assertEqual(cats["multi_turn_recovery"], 8)
        self.assertEqual(cats["abstention"], 7)

        for row in rows:
            self.assertIn("tools", row)
            self.assertIsInstance(row["tools"], list)
            self.assertGreaterEqual(len(row["tools"]), 1)
            for tool in row["tools"]:
                self.assertEqual(tool["type"], "function")
                self.assertIn("name", tool["function"])
                self.assertEqual(tool["function"]["parameters"]["type"], "object")
            self.assertIn("expected", row)


class TestDeduplicator(unittest.TestCase):
    def test_exact_and_ngram_overlap(self) -> None:
        ref = "Write a Python function that finds the longest palindromic substring inside a given string efficiently."
        dedup = Deduplicator(ngram_size=8, max_containment=0.25, max_consecutive_ngram_hits=3)
        dedup.add_texts([ref])

        # Exact normalized match
        self.assertEqual(normalize_text("Hello,  WORLD!!"), "hello world")
        self.assertEqual(exact_hash(ref), exact_hash(ref.upper() + "!!!"))
        res_exact = dedup.check(ref.upper().replace(".", "!"))
        self.assertTrue(res_exact.is_duplicate)
        self.assertEqual(res_exact.reason, "exact_match")

        # 8-gram overlap match
        paraphrase = "Please help me now: write a Python function that finds the longest palindromic substring inside a given string efficiently and add docstrings."
        res_ng = dedup.check(paraphrase)
        self.assertTrue(res_ng.is_duplicate)

        # Completely unrelated prompt passes
        unrelated = "Calculate the determinant of a three by three skew symmetric matrix with integer entries."
        res_ok = dedup.check(unrelated)
        self.assertFalse(res_ok.is_duplicate)


class TestVerifiers(unittest.TestCase):
    def test_strip_thinking_and_loop_detection(self) -> None:
        thinking, final = strip_thinking("<think>\nLet's compute 2+2.\n</think>\n\\boxed{4}")
        self.assertIn("2+2", thinking)
        self.assertEqual(final, "\\boxed{4}")
        self.assertFalse(detect_repetition_loop("<think>Quick check.</think>\n4"))

        loop_text = "<think>" + ("Wait let me double check this exact same calculation step again now. " * 10) + "</think>42"
        self.assertTrue(detect_repetition_loop(loop_text))
        self.assertTrue(detect_repetition_loop("<think>stuck thinking forever without closing tag"))

    def test_python_code_verification_and_timeout(self) -> None:
        output = "<think>Easy sum.</think>\n```python\ndef add(a, b):\n    return a + b\n```"
        code = extract_python_code(output)
        ok, err = verify_python_code(code, "assert add(2, 3) == 5\nassert add(-1, 1) == 0")
        self.assertTrue(ok, err)

        bad_ok, _ = verify_python_code(code, "assert add(2, 2) == 5")
        self.assertFalse(bad_ok)

        timeout_ok, timeout_err = verify_python_code("import time\ntime.sleep(5)", "assert True", timeout=0.5)
        self.assertFalse(timeout_ok)
        self.assertIn("timeout", timeout_err)

    def test_math_verification(self) -> None:
        self.assertEqual(extract_math_answer("Result is \\boxed{\\frac{1}{2}}."), "\\frac{1}{2}")
        self.assertTrue(verify_math_answer("<think>0.5</think>\n\\boxed{\\frac{1}{2}}", "0.5"))
        self.assertTrue(verify_math_answer("#### 42", "42"))
        self.assertFalse(verify_math_answer("\\boxed{41}", "42"))
        # Regressions from real Qwen4-35B-A3B MATH-500 audit:
        self.assertTrue(verify_math_answer("$$\\boxed{5 \\text{ cm}}$$", "5"))
        self.assertTrue(verify_math_answer("$$\\boxed{DE=\\sqrt{51}\\approx 7.14}$$", "\\sqrt{51}"))
        self.assertTrue(verify_math_answer("$$\\boxed{w = 6 - 5i}$$", "6 - 5i"))
        self.assertTrue(verify_math_answer("$$\\boxed{\\$78}$$", "78"))
        self.assertTrue(verify_math_answer("$$\\boxed{11\\sqrt{2}}$$", "11\\sqrt2"))

    def test_tool_verification(self) -> None:
        single_out = '<think>Need weather.</think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Sapporo", "units": "celsius"}}</tool_call>'
        self.assertEqual(len(parse_tool_calls(single_out)), 1)
        ok, err = verify_tool_eval(single_out, {"expect_no_tool": False, "expected_calls": [{"name": "get_weather", "required_args": {"city": "Sapporo", "units": "celsius"}}]})
        self.assertTrue(ok, err)

        bad_ok, _ = verify_tool_eval(single_out, {"expect_no_tool": False, "expected_calls": [{"name": "get_weather", "required_args": {"city": "Tokyo"}}]})
        self.assertFalse(bad_ok)

        parallel_out = (
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Osaka"}}</tool_call>\n'
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Helsinki"}}</tool_call>'
        )
        ok_p, err_p = verify_tool_eval(
            parallel_out,
            {"expect_no_tool": False, "expected_calls": [{"name": "get_weather", "required_args": {"city": "Osaka"}}, {"name": "get_weather", "required_args": {"city": "Helsinki"}}]},
        )
        self.assertTrue(ok_p, err_p)

        abs_ok, _ = verify_tool_eval("17 multiplied by 24 is 408.", {"expect_no_tool": True, "expected_substrings": ["408"]})
        self.assertTrue(abs_ok)
        abs_bad, _ = verify_tool_eval(single_out, {"expect_no_tool": True, "expected_substrings": ["408"]})
        self.assertFalse(abs_bad)

        # Qwen3.5 native XML tool-call format
        xml_single = (
            "<think>\nCheck weather.\n</think>\n\n"
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=tags>\n[\"rain\", \"wind\"]\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        parsed_xml = parse_tool_calls(xml_single)
        self.assertEqual(len(parsed_xml), 1)
        self.assertEqual(parsed_xml[0]["name"], "get_weather")
        self.assertEqual(parsed_xml[0]["arguments"], {"city": "Tokyo", "days": 3, "tags": ["rain", "wind"]})
        ok_xml, err_xml = verify_tool_eval(
            xml_single,
            {"expect_no_tool": False, "expected_calls": [{"name": "get_weather", "required_args": {"city": "Tokyo", "days": 3, "tags": ["rain", "wind"]}}]},
        )
        self.assertTrue(ok_xml, err_xml)

        xml_parallel = (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nHelsinki\n</parameter>\n</function>\n</tool_call>"
        )
        ok_xp, err_xp = verify_tool_eval(
            xml_parallel,
            {"expect_no_tool": False, "expected_calls": [{"name": "get_weather", "required_args": {"city": "Osaka"}}, {"name": "get_weather", "required_args": {"city": "Helsinki"}}]},
        )
        self.assertTrue(ok_xp, err_xp)


class TestIterationController(unittest.TestCase):
    def test_promotion_and_weakest_domains(self) -> None:
        base = {"macro_avg_pct": 60.0, "benchmarks": {"humaneval_plus": {"score_pct": 70.0}, "math500": {"score_pct": 50.0}}}
        better = {"macro_avg_pct": 65.0, "benchmarks": {"humaneval_plus": {"score_pct": 71.0}, "math500": {"score_pct": 59.0}}}
        regressed = {"macro_avg_pct": 66.0, "benchmarks": {"humaneval_plus": {"score_pct": 65.0}, "math500": {"score_pct": 67.0}}}

        self.assertTrue(should_promote_checkpoint(better, base, max_regression_pts=2.0)[0])
        self.assertFalse(should_promote_checkpoint(regressed, base, max_regression_pts=2.0)[0])
        self.assertEqual(identify_weakest_domains(base)[0], "math")


class TestGitIgnoreSafety(unittest.TestCase):
    def test_sensitive_and_large_paths_ignored(self) -> None:
        for sample in [".env", "token.json", "adc.json", "checkpoints/test.pt", "models/test.gguf", "weights.safetensors"]:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", sample],
                cwd=str(ROOT),
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, f"Expected {sample} to be ignored by .gitignore")


class TestOfflineGRPO(unittest.TestCase):
    def test_build_messages_prepends_system_for_tool_use(self) -> None:
        from train.rl_posttrain import _build_messages

        item = {
            "system": "Use tools carefully.",
            "messages": [{"role": "user", "content": "What is the weather?"}],
        }
        msgs = _build_messages(item)
        self.assertEqual(msgs[0], {"role": "system", "content": "Use tools carefully."})
        self.assertEqual(msgs[1], {"role": "user", "content": "What is the weather?"})
        # Should not mutate original item["messages"]
        self.assertEqual(len(item["messages"]), 1)

        with_sys = {"system": "Fallback", "messages": [{"role": "system", "content": "Custom"}, {"role": "user", "content": "Hi"}]}
        self.assertEqual(_build_messages(with_sys)[0]["content"], "Custom")

    def test_truncated_and_domain_concise_rewards(self) -> None:
        from train.rl_posttrain import compute_verifiable_reward

        math_item = {"domain": "math", "gold_answer": "42"}
        r_trunc, ok_trunc = compute_verifiable_reward(
            math_item,
            "<think>partial work</think>wrong",
            truncated=True,
            loop_penalty=-0.5,
        )
        self.assertFalse(ok_trunc)
        self.assertEqual(r_trunc, -0.5)

        dom_cfg = {"coding": 500, "math": 700, "tool_use": 250}
        concise_math = "<think>" + " ".join(f"w{i}" for i in range(450)) + "</think>\n\\boxed{42}"  # ~585 approx tokens > 500, <= 700
        r_m, ok_m = compute_verifiable_reward(
            math_item,
            concise_math,
            concise_think_tokens=500,
            concise_bonus=0.15,
            domain_concise_tokens=dom_cfg,
        )
        self.assertTrue(ok_m)
        self.assertAlmostEqual(r_m, 1.15, places=4)

        code_item = {"domain": "coding", "tests": "assert add(1, 2) == 3"}
        long_code = "<think>" + " ".join(f"c{i}" for i in range(450)) + "</think>\n```python\ndef add(a, b):\n    return a + b\n```"
        r_c, ok_c = compute_verifiable_reward(
            code_item,
            long_code,
            concise_think_tokens=500,
            concise_bonus=0.15,
            domain_concise_tokens=dom_cfg,
        )
        self.assertTrue(ok_c)
        self.assertAlmostEqual(r_c, 1.0, places=4)

    def test_select_informative_groups_filters_prioritizes_and_interleaves(self) -> None:
        from train.rl_posttrain import select_informative_groups

        rows = [
            {"id": "c_zero", "domain": "coding", "std_reward": 0.0, "pass_rate": 0.0, "has_pass_contrast": False, "rollouts": [{"comp_ids": [1], "passed": False}, {"comp_ids": [2], "passed": False}]},
            {"id": "c_poison", "domain": "coding", "std_reward": 0.25, "pass_rate": 0.0, "has_pass_contrast": False, "rollouts": [{"comp_ids": [1], "passed": False}, {"comp_ids": [2], "passed": False}]},
            {"id": "c_concise", "domain": "coding", "std_reward": 0.1, "pass_rate": 1.0, "has_pass_contrast": False, "rollouts": [{"comp_ids": [1], "passed": True}, {"comp_ids": [2], "passed": True}]},
            {"id": "c_contrast", "domain": "coding", "std_reward": 0.5, "pass_rate": 0.5, "has_pass_contrast": True, "rollouts": [{"comp_ids": [1], "passed": True}, {"comp_ids": [2], "passed": False}]},
            {"id": "m_contrast", "domain": "math", "std_reward": 0.5, "pass_rate": 0.5, "has_pass_contrast": True, "rollouts": [{"comp_ids": [1], "passed": True}, {"comp_ids": [2], "passed": False}]},
            {"id": "t_contrast", "domain": "tool_use", "std_reward": 0.5, "pass_rate": 0.5, "has_pass_contrast": True, "rollouts": [{"comp_ids": [1], "passed": True}, {"comp_ids": [2], "passed": False}]},
        ]
        picked = select_informative_groups(rows, max_train_groups=4, require_any_pass=True)
        ids = [r["id"] for r in picked]
        self.assertNotIn("c_zero", ids)
        self.assertNotIn("c_poison", ids)
        self.assertEqual(len(picked), 4)
        # First round picks contrast group from each domain before concise-only
        self.assertEqual(set(ids[:3]), {"c_contrast", "m_contrast", "t_contrast"})
        self.assertEqual(ids[3], "c_concise")

    def test_clipped_grpo_loss(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local environment")

        from train.rl_posttrain import compute_clipped_grpo_loss

        ref = torch.tensor([[-1.0, -2.0, -0.5]])
        loss_eq, kl_eq = compute_clipped_grpo_loss(ref.clone(), ref, adv=1.0, kl_coef=0.04, clip_eps=0.2)
        self.assertTrue(torch.isfinite(loss_eq))
        self.assertAlmostEqual(float(kl_eq), 0.0, places=6)
        self.assertAlmostEqual(float(loss_eq), -1.0, places=5)

        # When pol_lp >> ref_lp and adv > 0, PPO clip caps surrogate at 1 + clip_eps = 1.2
        pol_hi = ref + 2.0
        loss_hi, kl_hi = compute_clipped_grpo_loss(pol_hi, ref, adv=1.0, kl_coef=0.0, clip_eps=0.2)
        self.assertAlmostEqual(float(loss_hi), -1.2, places=5)
        self.assertGreater(float(kl_hi), 0.0)


if __name__ == "__main__":
    unittest.main()
