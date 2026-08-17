import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


_PROMPT_TOKENS = re.compile(r"\bprompt_tokens=(\d+)\b")
_GENERATED_TOKENS = re.compile(r"\btokens=([0-9 ]*)(?:\r?\n|$)")


@dataclass(frozen=True)
class GenerationResult:
    prompt_tokens: int
    tokens: tuple[int, ...]
    text: str


def parse_generation_output(output: str) -> GenerationResult:
    prompt_match = _PROMPT_TOKENS.search(output)
    token_match = _GENERATED_TOKENS.search(output)
    text_marker = "text="
    text_offset = output.find(text_marker)
    if prompt_match is None or token_match is None or text_offset < 0:
        raise ValueError(f"unrecognized generation output: {output!r}")
    tokens = tuple(int(value) for value in token_match.group(1).split())
    return GenerationResult(
        prompt_tokens=int(prompt_match.group(1)),
        tokens=tokens,
        text=output[text_offset + len(text_marker):].rstrip("\r\n"),
    )


def run_generation(executable: Path, model_dir: Path, max_new_tokens: int,
                   prompt: str, timeout: float) -> GenerationResult:
    command = [str(executable), str(model_dir), str(max_new_tokens), prompt, "0", "0", "0"]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout)
    return parse_generation_output(completed.stdout)


def compare_results(fp32: GenerationResult, fp16: GenerationResult) -> None:
    differences = []
    if fp32.prompt_tokens != fp16.prompt_tokens:
        differences.append(f"prompt tokens: FP32={fp32.prompt_tokens}, FP16={fp16.prompt_tokens}")
    if fp32.tokens != fp16.tokens:
        differences.append(f"generated tokens: FP32={fp32.tokens}, FP16={fp16.tokens}")
    if fp32.text != fp16.text:
        differences.append(f"decoded text: FP32={fp32.text!r}, FP16={fp16.text!r}")
    if differences:
        raise AssertionError("; ".join(differences))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare real Qwen FP32 and FP16 greedy generation")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fp32-exe", type=Path, required=True)
    parser.add_argument("--fp16-exe", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--prompt", default=(
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    ))
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    fp32 = run_generation(args.fp32_exe, args.model_dir, args.max_new_tokens, args.prompt, args.timeout)
    fp16 = run_generation(args.fp16_exe, args.model_dir, args.max_new_tokens, args.prompt, args.timeout)
    compare_results(fp32, fp16)
    print(
        "qwen_precision_regression=OK "
        f"prompt_tokens={fp32.prompt_tokens} tokens={' '.join(map(str, fp32.tokens))} text={fp32.text}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
