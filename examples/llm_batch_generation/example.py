"""vLLM でまとめて生成し、形式・終了理由・速度を記録する"""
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
