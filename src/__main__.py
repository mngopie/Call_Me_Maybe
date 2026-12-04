import argparse
from src.json_loader import load_function_definition, load_prompts
from src.constrained_decoding import build_system_prompt, load_vocabulary, build_json_valid_ids
from llm_sdk.llm_sdk import Small_LLM_Model


def parse_args():
    parse = argparse.ArgumentParser(
        description="Translate natural language prompts into function calls..."
    )

    parse.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json"
    )

    parse.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="input file for prompts"
    )

    parse.add_argument(
        "--output",
        type=str,
        default="data/output/functions_results.json"
    )

    parse.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B"
    )

    return parse.parse_args()


def main():
    print("Starting function and prompts...")
    args = parse_args()
    print("Loading functions and prompts")
    functions = load_function_definition(args.functions_definition)
    if not functions:
        raise RuntimeError("No function definition found.")
    prompts = load_prompts(args.input)
    if not prompts:
        raise RuntimeError("No prompts found in input file.")
    print("Building system prompt")
    system = build_system_prompt(functions)
    print(f"Loading model: {args.model}")
    try:
        model = Small_LLM_Model(model_name=args.model)
    except OSError:
        raise RuntimeError (
            f"Model {args.model} not found or fialed to download"
        )
    vocab = load_vocabulary(model)
    valid_ids = build_json_valid_ids(vocab)
    print(len(vocab))
    print(len(valid_ids))
    # for k, v in vocab.items():
    #     print(f"{k}: {v}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"Error: {e}")
