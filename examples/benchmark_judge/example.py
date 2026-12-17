"""標準ベンチマークと独自の LLM 判定を承認済みの設定で行う"""
def benchmark(tasks, model_args, settings):
    from lm_eval import simple_evaluate

    return simple_evaluate(model="vllm", model_args=model_args, tasks=tasks, **settings)


def judge(task, model, settings):
    """Only use a local model with an approved request budget and validated inputs."""
    from inspect_ai import eval as evaluate

    return evaluate(task, model=model, **settings)
