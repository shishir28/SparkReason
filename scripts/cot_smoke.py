from spark_reason.device import get_device
from spark_reason.evaluation import extract_final_answer, render_prompt
from spark_reason.generation import (
    generate_text_stream_concat_flex,
)
from spark_reason.model import load_model_and_tokenizer
from spark_reason.sampling import generate_text_top_p_stream_cache

RAW_PROMPT = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"
PROMPT = render_prompt(RAW_PROMPT)  # book 4.2; expected answer: 83
PROMPT_COT = PROMPT + " \n\nExplain step by step."
MAX_NEW_TOKENS = 2048


def main():
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(
        "base", device=device, use_compile=False
    )

    for name, prompt in [("plain", PROMPT), ("cot", PROMPT_COT)]:
        response = generate_text_stream_concat_flex(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=MAX_NEW_TOKENS,
            generate_func=generate_text_top_p_stream_cache,
            temperature=0.8,
            top_p=0.9,
        )
        # print(response)
        final_answer = extract_final_answer(response)
        text_length = len(tokenizer.encode(response))
        print(f"{name}: {final_answer!r} ({text_length} tokens)")


if __name__ == "__main__":
    main()
