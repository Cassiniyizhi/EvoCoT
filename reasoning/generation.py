def tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


class Generator:
    def __init__(self, model, tokenizer, max_new_tokens, context_limit=None, *, trim_output=True):
        self.trim_output = trim_output
        self.model, self.tokenizer, self.max_new_tokens = model, tokenizer, max_new_tokens
        model_limit = getattr(model.config, "max_position_embeddings", 32768)
        self.context_limit = min(context_limit or model_limit, model_limit)

    def __call__(self, messages, count=1, sample=True):
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        inputs = {
            k: v.to(self.model.device)
            for k, v in inputs.items()
            if k in ("input_ids", "attention_mask")
        }
        available = self.context_limit - inputs["input_ids"].shape[1]
        if available <= 0:
            raise ValueError("Prompt exceeds the context limit")
        outputs = []
        for _ in range(count):
            eos = self.model.generation_config.eos_token_id
            stop_ids = [eos] if isinstance(eos, int) else (eos or [self.tokenizer.eos_token_id])
            options = {
                "max_new_tokens": min(self.max_new_tokens, available),
                "do_sample": sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": stop_ids,
            }
            if sample:
                options.update(temperature=0.7, top_p=0.95, top_k=40)
            self.model.eval()
            with torch.no_grad():
                generated = self.model.generate(**inputs, **options)[0, inputs["input_ids"].shape[1] :]
            stopped = bool(len(generated) and generated[-1].item() in stop_ids)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if self.trim_output:
                text = text.strip()
            outputs.append((text, "stop" if stopped else "length"))
        return outputs


def load_model(base, revision, cpu=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = {
        "revision": revision,
        "torch_dtype": torch.float32 if cpu else torch.bfloat16,
        "attn_implementation": "eager",
    }
    options["device_map"] = "cpu" if cpu else "auto"
    model = AutoModelForCausalLM.from_pretrained(base, **options)
    return model, tokenizer
