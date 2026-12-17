"""Thin provenance wrappers around vLLM batched generation and pydantic validation.

Imports only the standard library at module import time. vLLM and pydantic are
imported lazily inside the functions that need them. These helpers never change
sampling settings, seeds or prompts and never repair output.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import asyncio
import importlib
import time
import uuid
from typing import Any

STRUCTURED_OUTPUT_BACKENDS = ("xgrammar", "guidance", "outlines")
PARSE_STATUSES = ("ok", "truncated", "invalid_json", "schema_error")
_ERROR_CHARS = 500


def _require(module: str, purpose: str) -> Any:
    """Import an optional dependency or fail with an actionable message."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{purpose} needs the optional package '{module.split('.')[0]}' in the experiment environment; "
            "add it to the experiment's dependencies (this runtime does not install packages)") from error


def structured_outputs_config(backend: str) -> dict[str, str]:
    """Return the engine-level structured-output config with an explicit backend.

    In current vLLM the backend is chosen per engine, not per request
    (``StructuredOutputsParams`` has no public backend field). Pass the result as
    ``LLM(..., structured_outputs_config=structured_outputs_config("xgrammar"))``
    and record it with the run settings.

    Args:
        backend: One of ``STRUCTURED_OUTPUT_BACKENDS``. ``"auto"`` is refused
            because vLLM may change its choice between releases.

    Returns:
        A dict ``{"backend": backend}``.

    Raises:
        ValueError: If the backend is not an explicit supported name.
    """
    if backend not in STRUCTURED_OUTPUT_BACKENDS:
        raise ValueError(f"backend must be one of {STRUCTURED_OUTPUT_BACKENDS}; 'auto' is not reproducible")
    return {"backend": backend}


def structured_output_params(schema_model: Any) -> Any:
    """Build vLLM ``StructuredOutputsParams`` constraining output to a pydantic model's JSON schema.

    Args:
        schema_model: A pydantic v2 model class (uses ``model_json_schema()``).

    Returns:
        ``vllm.sampling_params.StructuredOutputsParams(json=<schema>)``. Pass it as
        ``SamplingParams(structured_outputs=...)``. The backend is set on the
        engine with :func:`structured_outputs_config`.

    Raises:
        ModuleNotFoundError: If vLLM is not installed.
        TypeError: If ``schema_model`` has no ``model_json_schema``.
    """
    if not callable(getattr(schema_model, "model_json_schema", None)):
        raise TypeError("schema_model must be a pydantic v2 model class")
    sampling = _require("vllm.sampling_params", "structured_output_params")
    return sampling.StructuredOutputsParams(json=schema_model.model_json_schema())


def parse_structured(text: str, schema_model: Any, *, finish_reason: str | None = None) -> dict[str, Any]:
    """Strictly validate one generated JSON text against a pydantic v2 model.

    Nothing is repaired. Truncated, syntactically invalid and schema-violating
    outputs keep distinct statuses so they are never counted as valid answers.

    Args:
        text: Raw generated text.
        schema_model: A pydantic v2 model class.
        finish_reason: vLLM finish reason; ``"length"`` marks the item truncated
            without attempting validation.

    Returns:
        ``{"status", "value", "error", "raw"}`` where status is one of
        ``PARSE_STATUSES`` and value is ``model_dump()`` only when status is ``"ok"``.

    Raises:
        TypeError: If ``text`` is not a string.
        ModuleNotFoundError: If pydantic is not installed.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if finish_reason == "length":
        return {"status": "truncated", "value": None, "error": "generation stopped at max_tokens", "raw": text}
    pydantic = _require("pydantic", "parse_structured")
    try:
        instance = schema_model.model_validate_json(text, strict=True)
    except pydantic.ValidationError as error:
        details = error.errors()
        status = "invalid_json" if any(item.get("type") == "json_invalid" for item in details) else "schema_error"
        return {"status": status, "value": None, "error": str(error)[:_ERROR_CHARS], "raw": text}
    return {"status": "ok", "value": instance.model_dump(), "error": None, "raw": text}


def _record(item_id: Any, prompt: Any, output: Any) -> dict[str, Any]:
    """Convert one vLLM ``RequestOutput`` into a plain record, checking its shape."""
    if isinstance(prompt, str) and getattr(output, "prompt", None) not in (None, prompt):
        raise RuntimeError(f"vLLM output for item {item_id!r} belongs to a different prompt")
    completions = output.outputs
    if len(completions) != 1:
        raise RuntimeError(f"expected one completion for item {item_id!r}, got {len(completions)}")
    completion = completions[0]
    if output.prompt_token_ids is None or completion.token_ids is None:
        raise RuntimeError(f"vLLM output for item {item_id!r} has no token ids")
    if (isinstance(prompt, Mapping) and "prompt_token_ids" in prompt
            and list(prompt["prompt_token_ids"]) != list(output.prompt_token_ids)):
        raise RuntimeError(f"vLLM prompt token mismatch for item {item_id!r}")
    return {"item_id": item_id, "text": completion.text, "finish_reason": completion.finish_reason,
            "prompt_tokens": len(output.prompt_token_ids), "output_tokens": len(completion.token_ids)}


async def generate_async(engine, items, *, run, build_prompt, sampling_params, max_in_flight,
                         validate, on_saved=None, clock=time.monotonic):
    """Generate concurrently, serializing each final answer to an owned RunStore.

    Use vLLM FINAL_ONLY or CUMULATIVE. validate(record) returns the JSON value
    to persist. on_saved(record, value) runs after persistence on the event loop.
    The caller owns the engine and finalizes the run after reconciliation.
    """
    if type(max_in_flight) is not int or max_in_flight < 1:
        raise ValueError("max_in_flight must be positive")
    kind = getattr(sampling_params, "output_kind", None)
    if getattr(sampling_params, "n", 1) != 1 or getattr(kind, "name", kind) == "DELTA":
        raise ValueError("require one complete answer per request")
    iterator = iter(items)
    seen = set()
    writer = asyncio.Lock()
    totals = dict(items=0, reused=0, prompt_tokens=0, output_tokens=0)
    started = clock()
    stopped = False

    async def persist(record):
        value = validate(record)
        async with writer:
            if stopped:
                return
            # Cancellation must not let the caller close the store during a write.
            write = asyncio.create_task(asyncio.to_thread(run.save, record["item_id"], value))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                await write
                raise
            totals["items"] += 1
            for key in ("prompt_tokens", "output_tokens"):
                totals[key] += record[key]
            if on_saved is not None:
                on_saved(record, value)

    async def worker():
        nonlocal stopped
        try:
            while not stopped:
                async with writer:
                    if stopped:
                        return
                    run.check()
                    entry = next(iterator, sentinel)
                    if entry is sentinel:
                        return
                    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                        raise ValueError("expected an (item_id, payload) pair")
                    key, payload = entry
                    if not isinstance(key, str) or not key or key in seen:
                        raise ValueError("require unique nonempty string IDs")
                    seen.add(key)
                    if run.load(key) is not None:
                        totals["reused"] += 1
                        continue
                prompt = build_prompt(payload)
                request = uuid.uuid4().hex
                finished = False
                try:
                    async for output in engine.generate(prompt, sampling_params, request_id=request):
                        if output.request_id != request:
                            raise RuntimeError("vLLM request ID mismatch")
                        if output.finished:
                            finished = True
                            await persist(_record(key, prompt, output))
                            break
                    if not finished:
                        raise RuntimeError("vLLM ended without a final answer")
                finally:
                    if not finished:
                        await engine.abort(request)
        except BaseException:
            stopped = True
            raise

    sentinel = object()
    workers = [asyncio.create_task(worker()) for _ in range(max_in_flight)]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    seconds = clock() - started
    if seconds < 0:
        raise RuntimeError("clock moved backwards")
    return {**totals, "seconds": seconds,
            "answers_per_hour": totals["items"] * 3600 / seconds if seconds else None,
            "output_tokens_per_second": totals["output_tokens"] / seconds if seconds else None}


def generate_batched(llm: Any, items: Iterable[tuple[Any, Any]], *, build_prompt: Callable[[Any], Any],
                     sampling_params: Any, chunk_size: int,
                     on_result: Callable[[dict[str, Any]], None] | None = None,
                     clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Generate one completion per item, sending each chunk as one ``llm.generate`` call.

    vLLM batches the requests of a chunk internally. Outputs are mapped back to
    item IDs by position after checking that the count matches. The helper writes
    no files: save each record in ``on_result`` (for example with ``RunStore``)
    and store the returned summary in the run metadata.

    Args:
        llm: A ``vllm.LLM`` (or object with the same ``generate`` contract).
        items: Iterable of ``(item_id, payload)``; IDs must be unique and hashable.
        build_prompt: Maps a payload to the prompt passed unchanged to vLLM.
        sampling_params: One ``SamplingParams`` shared by all requests, with ``n == 1``.
        chunk_size: Positive number of requests per ``generate`` call.
        on_result: Called with each record ``{"item_id", "text", "finish_reason",
            "prompt_tokens", "output_tokens"}`` in item order.
        clock: Monotonic clock in seconds, injectable for tests.

    Returns:
        ``{"items", "chunks", "prompt_tokens", "output_tokens", "seconds",
        "answers_per_hour", "output_tokens_per_second"}``; rates are ``None``
        when no time elapsed.

    Raises:
        ValueError: On invalid arguments, malformed items or duplicate IDs.
        RuntimeError: When vLLM returns a different number or shape of outputs.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not callable(build_prompt):
        raise ValueError("build_prompt must be callable")
    if on_result is not None and not callable(on_result):
        raise ValueError("on_result must be callable")
    if isinstance(sampling_params, (list, tuple, Mapping)) or sampling_params is None:
        raise ValueError("pass one SamplingParams object shared by every request")
    if getattr(sampling_params, "n", 1) != 1:
        raise ValueError("generate_batched accepts exactly one completion per request (n == 1)")
    seen: set[Any] = set()
    totals = {"items": 0, "chunks": 0, "prompt_tokens": 0, "output_tokens": 0}
    started = clock()

    def run_chunk(chunk: list[tuple[Any, Any]]) -> None:
        prompts = [build_prompt(payload) for _, payload in chunk]
        outputs = list(llm.generate(prompts, sampling_params))
        if len(outputs) != len(chunk):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(chunk)} prompts")
        totals["chunks"] += 1
        for (item_id, _), prompt, output in zip(chunk, prompts, outputs):
            record = _record(item_id, prompt, output)
            totals["items"] += 1
            totals["prompt_tokens"] += record["prompt_tokens"]
            totals["output_tokens"] += record["output_tokens"]
            if on_result is not None:
                on_result(record)

    chunk: list[tuple[Any, Any]] = []
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("each item must be an (item_id, payload) tuple")
        if entry[0] in seen:
            raise ValueError(f"duplicate item_id {entry[0]!r}")
        seen.add(entry[0])
        chunk.append(entry)
        if len(chunk) == chunk_size:
            run_chunk(chunk)
            chunk = []
    if chunk:
        run_chunk(chunk)
    seconds = clock() - started
    if seconds < 0:
        raise RuntimeError("clock moved backwards")
    return {**totals, "seconds": seconds,
            "answers_per_hour": totals["items"] * 3600 / seconds if seconds else None,
            "output_tokens_per_second": totals["output_tokens"] / seconds if seconds else None}
