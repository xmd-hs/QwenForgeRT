from dataclasses import dataclass
import numpy as np
import threading

@dataclass
class GenerationConfig:
    max_new_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int = 0
    request_id: str = ""
    stop: tuple = ()
    eos_id: int = 257

class Generator:
    includes_prompt = True
    def __init__(self, model, tokenizer): self.model, self.tokenizer = model, tokenizer; self._usage = threading.local()

    def generate(self, prompt, config=None):
        config = config or GenerationConfig(eos_id=self.tokenizer.eos_id)
        ids = self.tokenizer.encode(prompt)
        prompt_tokens = len(ids)
        finish_reason = "length"
        for _ in range(config.max_new_tokens):
            logits = self.model.next_logits(ids)
            logits = np.asarray(logits, dtype=np.float64)
            counts = np.bincount(ids, minlength=len(logits))[:len(logits)]
            seen = counts > 0
            if config.repetition_penalty != 1.0:
                logits[seen] = np.where(logits[seen] > 0, logits[seen] / config.repetition_penalty,
                                        logits[seen] * config.repetition_penalty)
            logits -= config.frequency_penalty * counts
            logits[seen] -= config.presence_penalty
            if config.temperature > 0:
                logits /= config.temperature
                if config.top_k > 0:
                    size = min(config.top_k, len(logits)); keep = np.argpartition(logits, -size)[-size:]
                else: keep = np.arange(len(logits))
                keep = keep[np.argsort(logits[keep], kind="stable")[::-1]]
                probs = np.exp(logits[keep] - np.max(logits[keep])); probs /= probs.sum()
                nucleus = int(np.searchsorted(np.cumsum(probs), config.top_p, side="left")) + 1
                keep, probs = keep[:nucleus], probs[:nucleus]; probs /= probs.sum()
                token = int(np.random.default_rng(config.seed + len(ids) - prompt_tokens).choice(keep, p=probs))
            else:
                token = int(np.argmax(logits))
            ids.append(token)
            if token == config.eos_id: finish_reason = "stop"; break
        self._usage.value = {"prompt_tokens":prompt_tokens,"completion_tokens":len(ids)-prompt_tokens,"total_tokens":len(ids)}
        self._usage.finish_reason = finish_reason
        return self.tokenizer.decode(ids)

    def usage(self):
        return getattr(self._usage, "value", {"prompt_tokens":0,"completion_tokens":0,"total_tokens":0})

    def finish_reason(self):
        return getattr(self._usage, "finish_reason", "length")
