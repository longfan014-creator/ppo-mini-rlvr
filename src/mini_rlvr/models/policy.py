from dataclasses import dataclass

from peft import LoraConfig, PeftModel, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .tokens import response_mask, token_logprobs


def load_policy(cfg, adapter=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A bf16-capable CUDA GPU is required")
    kwargs = dict(revision=cfg.revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, padding_side="left", **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, **kwargs
    ).to("cuda")
    if adapter is None:
        lora = LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0,
                          target_modules=cfg.lora_target_modules, task_type="CAUSAL_LM")
        model = get_peft_model(base, lora)
    else:
        model = PeftModel.from_pretrained(base, adapter)
    return model, tokenizer


@dataclass
class Rollout:
    ids: torch.Tensor
    attention: torch.Tensor
    mask: torch.Tensor  # [batch, generated width], includes EOS
    text: list[str]


@torch.no_grad()
def generate(model, tokenizer, problems, max_tokens, sample, rollout_batch_size=None):
    chunk_size = len(problems) if rollout_batch_size is None else rollout_batch_size
    if chunk_size < 1 or not problems:
        raise ValueError("Expected a nonempty rollout and a positive rollout_batch_size")
    model.eval()
    model.activation_checkpointing_disable()
    model.config.use_cache = True
    prompts = [tokenizer.apply_chat_template(p.messages(), tokenize=False,
               add_generation_prompt=True) for p in problems]
    batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    # Sample from the exact policy distribution that is scored in the loss.
    generation = GenerationConfig(max_new_tokens=max_tokens, do_sample=sample, top_k=0 if sample else 50,
                    top_p=1.0, temperature=1.0, repetition_penalty=1.0,
                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    # Left-pad prompts together. Different chunks can finish at different lengths.
    prompt_width = batch.input_ids.size(1)
    chunks = []
    for start in range(0, len(problems), chunk_size):
        rows = slice(start, start + chunk_size)
        sequences = model.generate(input_ids=batch.input_ids[rows], attention_mask=batch.attention_mask[rows],
                                   generation_config=generation)
        chunks.append(sequences[:, prompt_width:])
    width = max(chunk.size(1) for chunk in chunks)
    response = batch.input_ids.new_full((len(problems), width), tokenizer.pad_token_id)
    mask = torch.zeros_like(response, dtype=torch.bool)
    for start, chunk in zip(range(0, len(problems), chunk_size), chunks):
        rows = slice(start, start + chunk.size(0))
        response[rows, :chunk.size(1)] = chunk
        mask[rows, :chunk.size(1)] = response_mask(chunk, eos)
    ids = torch.cat((batch.input_ids, response), dim=1)
    attention = torch.cat((batch.attention_mask, mask.long()), dim=1)
    text = tokenizer.batch_decode(response, skip_special_tokens=True)
    return Rollout(ids, attention, mask, text)


def action_stats(model, rollout, rows, critic=None, detach_critic_backbone=True):
    # Drop the last input. Its logit predicts beyond the observed trajectory.
    # The last R remaining states now predict exactly the R response targets.
    inputs = rollout.ids[rows, :-1]
    attention = rollout.attention[rows, :-1]
    width = rollout.mask.size(1)
    positions = (attention.long().cumsum(-1) - 1).clamp_min(0)
    # Restrict the decoder shortcut to architectures with a plain LM head.
    base = model.get_base_model()
    kwargs = dict(input_ids=inputs, attention_mask=attention, position_ids=positions, use_cache=False,
                  return_dict=True)
    if (base.config.model_type in {"qwen2", "llama"}
            and not getattr(base.config, "final_logit_softcapping", None)):
        out = base.model(**kwargs, output_hidden_states=False)
        hidden = out.last_hidden_state[:, -width:]
        logits = base.lm_head(hidden)
    else:
        # Preserve model-specific logit transforms and decoder naming conventions.
        out = model(**kwargs, output_hidden_states=critic is not None)
        logits = out.logits[:, -width:]
        if critic is not None:
            hidden = out.hidden_states[-1][:, -width:]
    logp = token_logprobs(logits, rollout.ids[rows, -width:])
    values = None
    if critic is not None:
        if detach_critic_backbone:
            hidden = hidden.detach()
        values = critic(hidden.float()).squeeze(-1)
    return logp, values
