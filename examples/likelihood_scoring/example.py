"""HF の因果言語モデルで対数尤度を計算し、OOM 時に batch を縮める"""
from lib.research_runtime import run_with_oom_backoff


def score(snapshot, texts, *, batch, device, context):
    """Score tokens after the first token. Supply a bounded chunk of complete texts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None or tokenizer.padding_side != "right":
        raise ValueError("requires fast tokenizer with approved right padding")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def attempt(size):
        scores = []
        for i in range(0, len(texts), size):
            x = tokenizer(texts[i:i+size], padding=True, truncation=False, return_tensors="pt").to(device)
            if x.input_ids.size(1) > context or (x.attention_mask.sum(1) < 2).any():
                raise ValueError("invalid token count")
            logits = model(**x, use_cache=False).logits[:, :-1].float()
            logp = logits.log_softmax(-1).gather(-1, x.input_ids[:, 1:, None]).squeeze(-1)
            scores.extend(logp.masked_fill(~x.attention_mask[:, 1:].bool(), 0).sum(1).tolist())
        return scores

    return run_with_oom_backoff(attempt, starting_batch_size=batch)
