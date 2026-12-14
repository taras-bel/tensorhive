import argparse
import sys

try:
    import openvino_genai as og
except Exception as exc:  # pragma: no cover - reported to the caller
    sys.stderr.write(f"openvino_genai import failed: {exc}\n")
    sys.exit(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="NPU")
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-file", default="")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-prompt-len", type=int, default=512)
    p.add_argument("--min-response-len", type=int, default=128)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as fh:
            prompt = fh.read()

    config = {}
    if args.device.upper() == "NPU":
        # The NPU plugin needs static shapes; these two bounds define them.
        config["MAX_PROMPT_LEN"] = args.max_prompt_len
        config["MIN_RESPONSE_LEN"] = args.min_response_len

    pipe = og.LLMPipeline(args.model, args.device, **config)
    gen = {"max_new_tokens": args.max_tokens}
    if args.temp > 0:
        gen.update(temperature=args.temp, top_p=args.top_p, do_sample=True)
    gcfg = og.GenerationConfig(**gen) if hasattr(og, "GenerationConfig") else None

    if args.quiet:
        out = pipe.generate(prompt, gcfg) if gcfg is not None else pipe.generate(prompt, **gen)
        sys.stdout.write(str(out))
    else:
        state = {"first": True}

        def stream(text):
            if state["first"]:
                text = text.lstrip("\n")
                state["first"] = False
            sys.stdout.write(text)
            sys.stdout.flush()
            return False

        if gcfg is not None:
            pipe.generate(prompt, gcfg, streamer=stream)
        else:
            pipe.generate(prompt, streamer=stream, **gen)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
