import argparse
from src.json_loader import load_function_definition, load_prompts
from src.constrained_decoding import build_system_prompt, load_vocabulary, build_json_valid_ids, get_best_valid_token
from llm_sdk.llm_sdk import Small_LLM_Model
import time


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
    print("Building valid token IDs...")
    vocab = load_vocabulary(model)
    valid_ids = build_json_valid_ids(vocab)
    # print(len(vocab))
    # print(len(valid_ids))
    # for k, v in vocab.items():
    #     print(f"{k}: {v}")

    all_results = []
    start_time = time.time()

    print("Processing prompts...\n")
    for p in prompts:
        prompt = p.prompt
        print(f"Processing prompt: {prompt}")
        full_prompt = f"{system}\n\nUser: prompt: {prompt}\nAssistant:"
        # full_prompt = f"\n\nUser: prompt: {prompt}\nAssistant:"
        # print(full_prompt)
        input_ids = model.encode(full_prompt)
        generated_ids = input_ids[0].tolist()
        # print(type(generated_id))

        all_generated = []

        for _ in range(50):
            logits = model.get_logits_from_input_ids(generated_ids + all_generated)
            # print(logits)
            next_id = get_best_valid_token(logits, valid_ids)
            all_generated.append(next_id)

            text = model.decode(all_generated)
            print(text)
        # break


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        print(f"Error: {e}")
