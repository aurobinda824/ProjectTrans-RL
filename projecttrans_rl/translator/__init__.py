"""Translation providers, prompts and structured output (Stage 7).

* :mod:`.prompts` - versioned prompt template and context conditions A/B/C.
* :mod:`.output` - output format, parsing and validation.
* :mod:`.provider` - provider protocol, mock and prompt-counting providers.
* :mod:`.hf_qwen` - Qwen3-8B 4-bit provider (lazy ML imports; Kaggle GPU).
* :mod:`.tokenizer` - optional exact Qwen3 tokenizer (Stage 6).

Importing this package never imports torch/transformers.
"""
