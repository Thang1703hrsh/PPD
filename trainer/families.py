"""What differs between the student architectures: GPT-2, OPT and the Llama family (TinyLlama, Mistral, Qwen2)."""
import math

import torch
from transformers import DynamicCache


def core(model):
    """The causal language model inside an optional LoRA wrapper."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def fuse_gelu(model):
    """transformers computes the GELU of GPT-2 in eight steps. This is the same function in one kernel."""
    if model.config.model_type == "gpt2":
        for block in core(model).transformer.h:
            block.mlp.act = torch.nn.GELU(approximate="tanh")


def embedding_modules(model):
    """Token embeddings and learned positions. GPT-2 and OPT tie the output layer to the first of them."""
    net, kind = core(model), model.config.model_type
    if kind == "gpt2":
        return [net.transformer.wte, net.transformer.wpe]
    if kind == "opt":
        return [net.model.decoder.embed_tokens, net.model.decoder.embed_positions]
    return [net.get_input_embeddings()]


def no_decay(name):
    """Biases and normalization layers are not decayed."""
    return name.endswith("bias") or "norm" in name or "ln_" in name


def packed_states(model, ids, position, owner):
    """Hidden states of a packed batch as `output_hidden_states` returns them.

    Several sequences share a row. `position` restarts at 0 for each of them, and `owner` is the
    sequence of every position (-1 for padding). A token sees the earlier tokens of its own
    sequence. The models only accept padding masks, so this calls their blocks directly.
    """
    net, kind, extra = core(model), model.config.model_type, {}
    visible = owner[:, None, :, None].eq(owner[:, None, None, :]).tril()
    if kind == "gpt2":
        body = net.transformer
        first, blocks, norm = body.drop(body.wte(ids) + body.wpe(position)), body.h, body.ln_f
    elif kind == "opt":
        body = net.model.decoder
        if body.project_in is not None or body.final_layer_norm is None:
            raise NotImplementedError("OPT models with projected embeddings or without a final normalization")
        first = body.embed_tokens(ids) + body.embed_positions(None, 0, position_ids=position)
        blocks, norm = body.layers, body.final_layer_norm
    elif kind in ("llama", "mistral", "qwen2"):
        body = net.model
        first, blocks, norm = body.embed_tokens(ids), body.layers, body.norm
        extra["position_embeddings"] = body.rotary_emb(first, position)
    else:
        raise NotImplementedError(f"no packed forward pass for {kind}")
    states = [first]
    for block in blocks:
        states.append(block(states[-1], attention_mask=visible, **extra)[0])
    states[-1] = norm(states[-1])
    return states


class BufferedCache(DynamicCache):
    """Keys and values of any model in one preallocated block of memory.

    DynamicCache copies everything it holds at every step. The prompts are read once, and the
    first update repeats their states for the `copies` responses of each prompt.
    """

    def __init__(self, config, buffer, rows, copies, length):
        super().__init__()
        shape = self.shape(config, rows * copies, length)
        self.store = buffer[:math.prod(shape)].view(shape)
        self.copies, self.filled = copies, [0] * shape[0]

    @staticmethod
    def shape(config, rows, length):
        heads = config.num_attention_heads
        size = getattr(config, "head_dim", None) or config.hidden_size // heads
        return config.num_hidden_layers, 2, rows, getattr(config, "num_key_value_heads", None) or heads, length, size

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        start = self.filled[layer_idx]
        end = self.filled[layer_idx] = start + key_states.size(-2)
        for part, value in zip(self.store[layer_idx], (key_states, value_states)):
            part[:, :, start:end] = value if start else value.repeat_interleave(self.copies, 0)
        if not start:
            return key_states, value_states
        return self.store[layer_idx, 0, :, :, :end], self.store[layer_idx, 1, :, :, :end]

    def get_seq_length(self, layer_idx=0):
        return self.filled[layer_idx]

    def __len__(self):
        return sum(n > 0 for n in self.filled)

    def select(self, keep):
        for layer in self.store:  # one layer at a time, inside the same buffer
            layer[:, :keep.numel()] = layer[:, keep]
        self.store = self.store[:, :, :keep.numel()]
