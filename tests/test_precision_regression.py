import pytest

from aicraft.precision_regression import GenerationResult, compare_results, parse_generation_output


def test_parse_generation_output_handles_multiline_cli_contract():
    output = (
        "qwen_generation=OK prompt_tokens=17 temperature=0 top_k=0 tokens=14661 42\n"
        "layers=24 max_new_tokens=2 text=agem!\n"
    )
    assert parse_generation_output(output) == GenerationResult(17, (14661, 42), "agem!")


def test_compare_results_reports_token_divergence():
    fp32 = GenerationResult(17, (14661,), "agem")
    fp16 = GenerationResult(17, (3739,), " dam")
    with pytest.raises(AssertionError, match="generated tokens"):
        compare_results(fp32, fp16)


def test_compare_results_accepts_exact_match():
    result = GenerationResult(17, (14661,), "agem")
    compare_results(result, result)
