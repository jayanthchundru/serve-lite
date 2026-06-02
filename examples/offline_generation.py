from servelite.engine.engine import LLMEngine

def main():
    engine = LLMEngine(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        temperature=0.0,
    )

    prompt = "Explain KV cache in simple terms."

    output = engine.generate(
        prompt=prompt,
        max_new_tokens=80,
    )

    print(output)


if __name__ == "__main__":
    main()