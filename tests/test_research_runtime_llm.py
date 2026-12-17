"""LLM and batching wrapper contracts with fake vLLM, pydantic and accelerate modules."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types
from typing import Any
import unittest
from unittest import mock

try:
    from lib import research_runtime
    from lib.research_runtime import batching, llm
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "research" / "runtime"))
    import research_runtime
    from research_runtime import batching, llm


class FakeValidationError(ValueError):
    """Mimics pydantic.ValidationError: ``errors()`` returns typed entries."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        super().__init__("; ".join(entry["msg"] for entry in entries))
        self._entries = entries

    def errors(self) -> list[dict[str, Any]]:
        return self._entries


class FakeAnswer:
    """Pydantic-v2-like model with one required string field ``label``."""

    calls: list[dict[str, Any]] = []

    def __init__(self, label: str) -> None:
        self.label = label

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}

    @classmethod
    def model_validate_json(cls, text: str, *, strict: bool = False) -> "FakeAnswer":
        cls.calls.append({"strict": strict})
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise FakeValidationError([{"type": "json_invalid", "msg": f"Invalid JSON: {error}"}]) from None
        if not isinstance(data, dict) or not isinstance(data.get("label"), str):
            raise FakeValidationError([{"type": "missing", "msg": "Field required"}])
        return cls(data["label"])

    def model_dump(self) -> dict[str, Any]:
        return {"label": self.label}


class FakeStructuredOutputsParams:
    def __init__(self, *, json: Any = None) -> None:
        self.json = json


class FakeOOM(RuntimeError):
    pass


def fake_find_executable_batch_size(function: Any, starting_batch_size: int = 128) -> Any:
    """Mimics accelerate: retry on OOM with a reduced size, re-raise anything else."""

    def wrapper() -> Any:
        size = starting_batch_size
        while True:
            if size == 0:
                raise RuntimeError("No executable batch size found, reached zero.")
            try:
                return function(size)
            except FakeOOM:
                size //= 2

    return wrapper



def fake_pydantic() -> dict[str, types.ModuleType]:
    module = types.ModuleType("pydantic")
    module.ValidationError = FakeValidationError
    return {"pydantic": module}


def fake_vllm() -> dict[str, types.ModuleType]:
    root = types.ModuleType("vllm")
    sampling = types.ModuleType("vllm.sampling_params")
    sampling.StructuredOutputsParams = FakeStructuredOutputsParams
    root.sampling_params = sampling
    return {"vllm": root, "vllm.sampling_params": sampling}


def fake_accelerate() -> dict[str, types.ModuleType]:
    root = types.ModuleType("accelerate")
    utils = types.ModuleType("accelerate.utils")
    utils.find_executable_batch_size = fake_find_executable_batch_size
    root.utils = utils
    return {"accelerate": root, "accelerate.utils": utils}


def output(prompt: str, text: str, *, finish: str = "stop", completions: int = 1) -> Any:
    completion = types.SimpleNamespace(text=text, finish_reason=finish, token_ids=list(range(len(text))))
    return types.SimpleNamespace(prompt=prompt, prompt_token_ids=[0] * len(prompt),
                                 outputs=[completion] * completions)


class FakeLLM:
    def __init__(self, *, drop: bool = False) -> None:
        self.calls: list[tuple[list[str], Any]] = []
        self.drop = drop

    def generate(self, prompts: list[str], sampling_params: Any) -> list[Any]:
        self.calls.append((list(prompts), sampling_params))
        results = [output(prompt, prompt.upper()) for prompt in prompts]
        return results[:-1] if self.drop else results


class Ticker:
    def __init__(self, *values: float) -> None:
        self.values = list(values)

    def __call__(self) -> float:
        return self.values.pop(0)


class AsyncGenerationTest(unittest.IsolatedAsyncioTestCase):
    async def test_fast_answer_is_saved_before_slow_one_and_resume_skips_it(self):
        saved = {}
        store = mock.Mock()
        store.load.side_effect = saved.get
        store.save.side_effect = saved.__setitem__
        unblock = asyncio.Event()
        started = []
        order = []

        async def generate(prompt, params, request_id):
            started.append(prompt)
            partial = output(prompt, "partial")
            partial.request_id, partial.finished = request_id, False
            yield partial
            if prompt == "slow":
                await unblock.wait()
            result = output(prompt, prompt.upper())
            result.request_id, result.finished = request_id, True
            yield result

        def progress(record, value):
            self.assertEqual(saved[record["item_id"]], value)
            order.append(record["item_id"])
            if order == ["b"]:
                self.assertEqual(started, ["slow", "fast"])
                unblock.set()

        engine = types.SimpleNamespace(generate=generate, abort=mock.AsyncMock())
        items = [("a", "slow"), ("b", "fast"), ("c", "third")]
        options = dict(run=store, build_prompt=str, sampling_params=types.SimpleNamespace(n=1),
                       max_in_flight=2, validate=lambda row: row["text"], on_saved=progress)
        result = await asyncio.wait_for(llm.generate_async(engine, items, **options), 3)
        self.assertEqual(saved, dict(a="SLOW", b="FAST", c="THIRD"))
        self.assertEqual(order[0], "b")
        self.assertEqual(result["items"], 3)
        result = await llm.generate_async(engine, items, **options)
        self.assertEqual((result["items"], result["reused"], len(started)), (0, 3, 3))
        engine.abort.assert_not_awaited()

    async def test_save_error_aborts_pending_and_does_not_report_progress(self):
        pending = asyncio.Event()

        async def generate(prompt, params, request_id):
            if prompt == "slow":
                pending.set()
                await asyncio.Event().wait()
            await pending.wait()
            result = output(prompt, "final")
            result.request_id, result.finished = request_id, True
            yield result

        engine = types.SimpleNamespace(generate=generate, abort=mock.AsyncMock())
        run, progress = mock.Mock(), mock.Mock()
        run.load.return_value = None
        run.save.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            await asyncio.wait_for(llm.generate_async(engine, [("a", "slow"), ("b", "fast")], run=run,
                build_prompt=str, sampling_params=types.SimpleNamespace(n=1), max_in_flight=2,
                validate=lambda row: row, on_saved=progress), 3)
        engine.abort.assert_awaited_once()
        progress.assert_not_called()

    async def test_refuse_wrong_request_partial_and_unsafe_settings(self):
        async def generate(prompt, params, request_id):
            result = output(prompt, "text")
            result.request_id = request_id if prompt == "partial" else "other"
            result.finished = prompt != "partial"
            yield result

        run = mock.Mock()
        run.load.return_value = None
        engine = types.SimpleNamespace(generate=generate, abort=mock.AsyncMock())
        for text in ("partial", "wrong"):
            with self.assertRaises(RuntimeError):
                await llm.generate_async(engine, [("a", text)], run=run, build_prompt=str,
                                         sampling_params=types.SimpleNamespace(n=1), max_in_flight=1, validate=dict)
        for params, limit in [({"n": 2}, 2), ({"output_kind": "DELTA"}, 1), ({}, 0)]:
            with self.assertRaises(ValueError):
                await llm.generate_async(engine, [], run=run, build_prompt=str,
                                         sampling_params=types.SimpleNamespace(**params), max_in_flight=limit, validate=dict)
        run.save.assert_not_called()


class GenerateBatchedTest(unittest.TestCase):
    def test_chunks_map_ids_by_position_and_summarize_throughput(self):
        fake = FakeLLM()
        params = types.SimpleNamespace(n=1, seed=7)
        records: list[dict[str, Any]] = []
        items = [(f"id{i}", f"p{i}") for i in range(5)]
        summary = llm.generate_batched(fake, items, build_prompt=lambda payload: f"q-{payload}",
                                       sampling_params=params, chunk_size=2, on_result=records.append,
                                       clock=Ticker(10.0, 20.0))
        self.assertEqual([len(prompts) for prompts, _ in fake.calls], [2, 2, 1])
        self.assertTrue(all(passed is params for _, passed in fake.calls))
        self.assertEqual(params.seed, 7)
        self.assertEqual([record["item_id"] for record in records], [item for item, _ in items])
        self.assertEqual(records[3], {"item_id": "id3", "text": "Q-P3", "finish_reason": "stop",
                                      "prompt_tokens": 4, "output_tokens": 4})
        self.assertEqual(summary, {"items": 5, "chunks": 3, "prompt_tokens": 20, "output_tokens": 20,
                                   "seconds": 10.0, "answers_per_hour": 1800.0, "output_tokens_per_second": 2.0})

    def test_count_mismatch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "1 outputs for 2 prompts"):
            llm.generate_batched(FakeLLM(drop=True), [("a", "x"), ("b", "y")], build_prompt=str,
                                 sampling_params=types.SimpleNamespace(n=1), chunk_size=4)

    def test_duplicate_ids_raise_before_generation(self):
        fake = FakeLLM()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            llm.generate_batched(fake, [("a", "x"), ("a", "y")], build_prompt=str,
                                 sampling_params=types.SimpleNamespace(n=1), chunk_size=4)
        self.assertEqual(fake.calls, [])

    def test_rejects_multiple_completions_and_bad_arguments(self):
        for kwargs in ({"sampling_params": types.SimpleNamespace(n=2), "chunk_size": 2},
                       {"sampling_params": [types.SimpleNamespace(n=1)], "chunk_size": 2},
                       {"sampling_params": types.SimpleNamespace(n=1), "chunk_size": 0},
                       {"sampling_params": types.SimpleNamespace(n=1), "chunk_size": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                llm.generate_batched(FakeLLM(), [("a", "x")], build_prompt=str, **kwargs)

        class TwoCompletions(FakeLLM):
            def generate(self, prompts, sampling_params):
                return [output(prompt, "t", completions=2) for prompt in prompts]

        with self.assertRaisesRegex(RuntimeError, "one completion"):
            llm.generate_batched(TwoCompletions(), [("a", "x")], build_prompt=str,
                                 sampling_params=types.SimpleNamespace(n=1), chunk_size=1)

    def test_empty_input_has_no_rates(self):
        summary = llm.generate_batched(FakeLLM(), [], build_prompt=str, sampling_params=types.SimpleNamespace(n=1),
                                       chunk_size=3, clock=Ticker(1.0, 1.0))
        self.assertEqual((summary["items"], summary["answers_per_hour"]), (0, None))


class ParseStructuredTest(unittest.TestCase):
    def parse(self, text: str, finish: str | None = "stop") -> dict[str, Any]:
        with mock.patch.dict(sys.modules, fake_pydantic()):
            return llm.parse_structured(text, FakeAnswer, finish_reason=finish)

    def test_statuses_are_distinct_and_raw_is_kept(self):
        FakeAnswer.calls.clear()
        self.assertEqual(self.parse('{"label": "yes"}'),
                         {"status": "ok", "value": {"label": "yes"}, "error": None, "raw": '{"label": "yes"}'})
        self.assertEqual(FakeAnswer.calls, [{"strict": True}])
        truncated = self.parse('{"label": "ye', finish="length")
        self.assertEqual((truncated["status"], truncated["value"], truncated["raw"]),
                         ("truncated", None, '{"label": "ye'))
        self.assertEqual(self.parse('{"label": "ye')["status"], "invalid_json")
        schema = self.parse('{"other": 1}')
        self.assertEqual((schema["status"], schema["value"]), ("schema_error", None))
        self.assertIn("Field required", schema["error"])

    def test_missing_pydantic_is_explicit(self):
        with mock.patch.dict(sys.modules, {"pydantic": None}), self.assertRaisesRegex(ModuleNotFoundError,
                                                                                      "pydantic"):
            llm.parse_structured("{}", FakeAnswer)


class StructuredParamsTest(unittest.TestCase):
    def test_builds_params_from_schema(self):
        with mock.patch.dict(sys.modules, fake_vllm()):
            params = llm.structured_output_params(FakeAnswer)
        self.assertIsInstance(params, FakeStructuredOutputsParams)
        self.assertEqual(params.json, FakeAnswer.model_json_schema())

    def test_missing_vllm_is_explicit(self):
        with mock.patch.dict(sys.modules, {"vllm": None, "vllm.sampling_params": None}), \
                self.assertRaisesRegex(ModuleNotFoundError, "vllm"):
            llm.structured_output_params(FakeAnswer)

    def test_backend_must_be_explicit(self):
        self.assertEqual(llm.structured_outputs_config("xgrammar"), {"backend": "xgrammar"})
        for backend in ("auto", "", None):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                llm.structured_outputs_config(backend)


class OomBackoffTest(unittest.TestCase):
    def test_records_attempts_after_oom(self):
        def work(size: int) -> str:
            if size > 16:
                raise FakeOOM("CUDA out of memory")
            return f"ran {size}"

        with mock.patch.dict(sys.modules, fake_accelerate()):
            result, record = batching.run_with_oom_backoff(work, starting_batch_size=64)
        self.assertEqual(result, "ran 16")
        self.assertEqual(record, {"starting_batch_size": 64, "final_batch_size": 16,
                                  "attempted_batch_sizes": [64, 32, 16]})

    def test_minimum_floor_and_non_oom_errors_propagate(self):
        def always_oom(size: int) -> None:
            raise FakeOOM("CUDA out of memory")

        with mock.patch.dict(sys.modules, fake_accelerate()):
            with self.assertRaisesRegex(batching.BatchSizeFloorError, "below the minimum 8"):
                batching.run_with_oom_backoff(always_oom, starting_batch_size=32, minimum_batch_size=8)
            with self.assertRaisesRegex(KeyError, "boom"):
                batching.run_with_oom_backoff(lambda size: {}["boom"], starting_batch_size=4)
        with self.assertRaises(ValueError):
            batching.run_with_oom_backoff(always_oom, starting_batch_size=4, minimum_batch_size=8)

    def test_missing_accelerate_is_explicit(self):
        with mock.patch.dict(sys.modules, {"accelerate": None, "accelerate.utils": None}), \
                self.assertRaisesRegex(ModuleNotFoundError, "accelerate"):
            batching.run_with_oom_backoff(lambda size: size, starting_batch_size=2)


class ImportContractTest(unittest.TestCase):
    def test_public_names_exported_without_optional_dependencies(self):
        for name in ("generate_batched", "parse_structured", "structured_output_params",
                     "structured_outputs_config", "run_with_oom_backoff", "BatchSizeFloorError"):
            self.assertIn(name, research_runtime.__all__)
            self.assertTrue(hasattr(research_runtime, name))
        for module in ("vllm", "pydantic", "accelerate", "torch"):
            self.assertNotIn(module, sys.modules)


if __name__ == "__main__":
    unittest.main()
