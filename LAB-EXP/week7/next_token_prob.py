
import csv
import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

CSV_FILENAME = "gpt2_next_token_results.csv"


def load_engine(model_name="openai-community/gpt2"):
    print(f"Loading {model_name}... Please wait.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    model.eval()

    print("Model loaded successfully!")
    return tokenizer, model


def save_to_csv(rows, filename=CSV_FILENAME):
    file_exists = os.path.isfile(filename)

    with open(filename, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "Prompt", "Temperature", "Rank",
                "Token ID", "Candidate Token",
                "Raw Logit", "Scaled Logit",
                "Probability (%)"
            ])

        writer.writerows(rows)


def analyze_prompt(tokenizer, model, prompt, top_k, temperature):

    print("\n" + "=" * 80)
    print("PROMPT:", prompt)
    print("TOP-K:", top_k)
    print("TEMPERATURE:", temperature)
    print("=" * 80)

    # Stage 1: Tokenization
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"][0]

    print("\n[STAGE 1] INPUT TOKENIZATION")

    for pos, tid in enumerate(input_ids):
        print(
            f"Position {pos} | ID: {tid.item()} | "
            f"Token: {repr(tokenizer.decode([tid]))}"
        )

    # Stage 2: Get logits
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]

    vocab_size = logits.shape[0]

    print("\n[STAGE 2] RAW MODEL SCORES (LOGITS)")
    print("Vocabulary size:", vocab_size)
    print("Minimum logit:", logits.min().item())
    print("Maximum logit:", logits.max().item())

    # Stage 3: Temperature and Softmax
    scaled_logits = logits / temperature
    probs = F.softmax(scaled_logits, dim=-1)

    # Stage 4: Top-K
    top_probs, top_ids = torch.topk(probs, top_k)

    print(f"\n[STAGE 3] TOP-{top_k} NEXT TOKEN CANDIDATES")

    print(
        f"{'Rank':<6} {'ID':<8} {'Candidate':<18} "
        f"{'Raw Logit':<12} {'Scaled':<12} {'Probability'}"
    )

    cumulative_probability = 0.0
    csv_rows = []

    for rank in range(top_k):

        tid = top_ids[rank].item()
        token = repr(tokenizer.decode([tid]))

        raw_logit = logits[tid].item()
        scaled_logit = scaled_logits[tid].item()
        probability = top_probs[rank].item()

        cumulative_probability += probability

        bar = "#" * int(probability * 30)

        print(
            f"{rank + 1:<6} {tid:<8} {token:<18} "
            f"{raw_logit:<12.4f} {scaled_logit:<12.4f} "
            f"{probability * 100:.2f}% {bar}"
        )

        csv_rows.append([
            prompt,
            temperature,
            rank + 1,
            tid,
            token,
            round(raw_logit, 4),
            round(scaled_logit, 4),
            round(probability * 100, 2)
        ])

    save_to_csv(csv_rows)

    print("\nCumulative probability:",
          round(cumulative_probability * 100, 2), "%")

    print("Remaining probability:",
          round((1 - cumulative_probability) * 100, 2), "%")

    print("Results saved to:", CSV_FILENAME)
    print("=" * 80)


def main():

    tokenizer, model = load_engine()

    while True:

        prompt = input(
            "\nEnter prompt (or type exit to quit): "
        ).strip()

        if prompt.lower() in ("exit", "quit", "q"):
            print("Experiment completed!")
            break

        if not prompt:
            print("Please enter a valid prompt.")
            continue

        try:
            k_input = input(
                "Enter Top-K candidates [default = 6]: "
            ).strip()

            top_k = int(k_input) if k_input else 6

            if not 1 <= top_k <= 50:
                print("Top-K must be between 1 and 50.")
                continue

            t_input = input(
                "Enter temperature [default = 1.0]: "
            ).strip()

            temperature = float(t_input) if t_input else 1.0

            if temperature <= 0:
                print("Temperature must be greater than zero.")
                continue

            analyze_prompt(
                tokenizer,
                model,
                prompt,
                top_k,
                temperature
            )

        except ValueError:
            print("Invalid input. Please enter valid numbers.")

        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()
