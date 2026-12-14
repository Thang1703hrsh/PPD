"""Tiny random models with trained or real tokenizers. They make the tests run on a CPU."""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    AutoTokenizer, GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, OPTConfig,
    OPTForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM,
)


def make_model(path, texts, width, size, layers):
    """GPT-2 with a byte-level tokenizer that is trained on `texts`."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=size, special_tokens=["<eos>"], show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    ))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", pad_token="<eos>",
                                   model_input_names=["input_ids", "attention_mask"])
    fast.save_pretrained(path)
    config = GPT2Config(vocab_size=len(fast), n_layer=layers, n_head=4, n_embd=width,
                        n_positions=96, eos_token_id=0, bos_token_id=0)
    GPT2LMHeadModel(config).save_pretrained(path)


def network(kind, vocab, width=24, layers=2, length=96):
    """A random model of one family with the structure of the real one."""
    if kind == "gpt2":
        return GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_layer=layers, n_head=4, n_embd=width, n_positions=length))
    if kind == "opt":
        return OPTForCausalLM(OPTConfig(vocab_size=vocab, hidden_size=width, word_embed_proj_dim=width, ffn_dim=2 * width,
                                        num_hidden_layers=layers, num_attention_heads=4, max_position_embeddings=length))
    shape = dict(vocab_size=vocab, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=layers,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=length)
    if kind == "llama":
        return LlamaForCausalLM(LlamaConfig(**shape, tie_word_embeddings=False))
    if kind == "mistral":
        return MistralForCausalLM(MistralConfig(**shape, sliding_window=length, tie_word_embeddings=False))
    return Qwen2ForCausalLM(Qwen2Config(**shape, tie_word_embeddings=False))


def with_real_tokenizer(path, source, kind, width, layers):
    """A random model for the tokenizer of a prepared one."""
    tok = AutoTokenizer.from_pretrained(source)
    tok.save_pretrained(path)
    network(kind, len(tok), width, layers).save_pretrained(path)
