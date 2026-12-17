"""vLLM の非同期生成で回答ごとに保存する。一括生成にも対応"""
from lib.research_runtime import (generate_batched, parse_structured, structured_output_params,
                                  structured_outputs_config)


def generate(run, prompts, schema, *, snapshot, backend, batch, context, sampling, record_metrics):
    """Pass a strict Pydantic model, owned RunStore and approved sampling options."""
    from vllm import LLM, SamplingParams

    engine = LLM(model=str(snapshot), max_num_seqs=batch, max_model_len=context,
                 structured_outputs_config=structured_outputs_config(backend))
    params = SamplingParams(structured_outputs=structured_output_params(schema), **sampling)

    def persist(row):
        parsed = parse_structured(row["text"], schema, finish_reason=row["finish_reason"])
        run.save(row["item_id"], dict(parsed, finish_reason=row["finish_reason"]))

    pending = ((key, text) for key, text in prompts if run.load(key) is None)
    metrics = generate_batched(engine, pending, build_prompt=str, sampling_params=params,
                               chunk_size=batch, on_result=persist)
    record_metrics(metrics)
    return metrics


def make_async_engine(*, snapshot, backend, context, max_in_flight):
    """Create once in the event loop. Call engine.shutdown() in the caller's finally block."""
    from vllm.config import StructuredOutputsConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    args = AsyncEngineArgs(model=str(snapshot), max_model_len=context, max_num_seqs=max_in_flight,
                           structured_outputs_config=StructuredOutputsConfig(**structured_outputs_config(backend)))
    return AsyncLLM.from_engine_args(args)


async def generate_streaming(run, engine, prompts, schema, *, context, max_in_flight, sampling, record_metrics):
    """Use an owned RunStore and a local AsyncLLM configured with the approved schema backend.

    Supply (stable_id, complete_prompt_token_ids) including chat template tokens.
    The caller owns engine shutdown and checks all expected IDs before finalization.
    """
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if type(sampling.get("max_tokens")) is not int or sampling["max_tokens"] <= 0:
        raise ValueError("provide the approved maximum output length")
    params = SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY,
                            structured_outputs=structured_output_params(schema), **sampling)

    def prompt(ids):
        if not ids or len(ids) + params.max_tokens > context:
            raise ValueError("complete request exceeds the approved context or is empty")
        return {"prompt_token_ids": list(ids)}

    def validate(row):
        parsed = parse_structured(row["text"], schema, finish_reason=row["finish_reason"])
        return dict(parsed, finish_reason=row["finish_reason"], prompt_tokens=row["prompt_tokens"],
                    output_tokens=row["output_tokens"])

    metrics = await run.generate_async(engine, prompts, build_prompt=prompt, sampling_params=params,
                                       max_in_flight=max_in_flight, validate=validate)
    record_metrics(metrics)
    return metrics
