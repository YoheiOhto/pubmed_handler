"""CPU とスレッド数を割り当て、JSONL を並列処理して進捗を残す"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from lib.research_runtime import Progress, apply_thread_environment, bounded_map, plan_workers


def rows(stream, run):
    import orjson

    for line in stream:
        item = orjson.loads(line)
        if run.load(item["id"]) is None:
            yield item


def process(stream, run, transform, workers, remaining):
    plan = plan_workers(approved_workers=workers)
    apply_thread_environment(plan, override=True)
    with Progress(run, total=remaining) as progress, ProcessPoolExecutor(
            plan["workers"], mp_context=get_context("spawn")) as pool:
        for item, value in bounded_map(pool, transform, rows(stream, run), max_pending=2 * plan["workers"]):
            run.save(item["id"], value)
            progress.advance()
    return plan
