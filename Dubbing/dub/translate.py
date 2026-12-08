"""Stage 4 - Machine translation (IndicTrans2).

Paper Step 4: translate the transcribed content into the target language with MT
models tailored to the language group, preserving speaker alignment (we
translate each Utterance in place, so timing/speaker labels are untouched).

The correct IndicTrans2 checkpoint is picked by direction:
    en  -> xx   : indictrans2-en-indic
    xx  -> en   : indictrans2-indic-en
    xx  -> yy   : indictrans2-indic-indic

Reference: Gala, Chitale et al., "IndicTrans2" (TMLR 2023).
"""
from __future__ import annotations

import config
from dub.schema import Utterance

_CACHE: dict[str, tuple] = {}


def _select_repo(src: str, tgt: str) -> str:
    if src == "en" and tgt != "en":
        return config.IT2_EN_INDIC
    if src != "en" and tgt == "en":
        return config.IT2_INDIC_EN
    return config.IT2_INDIC_INDIC


def _get(repo: str):
    """Lazily load (tokenizer, model, processor) for a checkpoint, cached."""
    if repo not in _CACHE:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        # transformers >= 5 removed the PreTrainedTokenizerBase re-export from
        # transformers.tokenization_utils (it now lives in tokenization_utils_base).
        # IndicTransToolkit 1.1.1 still imports the old path, so re-register it.
        import transformers.tokenization_utils as _tu
        if not hasattr(_tu, "PreTrainedTokenizerBase"):
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _PTB
            _tu.PreTrainedTokenizerBase = _PTB

        try:
            from IndicTransToolkit.processor import IndicProcessor
        except ImportError:  # older package layout
            from IndicTransToolkit import IndicProcessor

        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(repo, trust_remote_code=True)
        model = model.to(config.DEVICE)
        if config.DEVICE == "cuda":
            model = model.half()
        model.eval()
        processor = IndicProcessor(inference=True)
        _CACHE[repo] = (tok, model, processor, torch)
    return _CACHE[repo]


def translate_texts(texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
    """Translate a list of strings from short code ``src`` to ``tgt``."""
    if src == tgt:
        return list(texts)

    repo = _select_repo(src, tgt)
    tok, model, processor, torch = _get(repo)
    src_tag, tgt_tag = config.flores_tag(src), config.flores_tag(tgt)

    out: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        prepped = processor.preprocess_batch(batch, src_lang=src_tag, tgt_lang=tgt_tag)
        enc = tok(
            prepped, truncation=True, padding="longest",
            return_tensors="pt", return_attention_mask=True,
        ).to(config.DEVICE)

        with torch.no_grad():
            generated = model.generate(
                **enc, use_cache=True, min_length=0, max_length=512,
                num_beams=5, num_return_sequences=1,
            )

        decoded = tok.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )
        out.extend(processor.postprocess_batch(decoded, lang=tgt_tag))
    return out


def translate(utterances: list[Utterance], src: str, tgt: str) -> list[Utterance]:
    """Fill ``target_text`` on each utterance (in place) and return the list."""
    texts = [u.source_text for u in utterances]
    translated = translate_texts(texts, src, tgt)
    for u, t in zip(utterances, translated):
        u.target_text = t
        u.source_lang = src
        u.target_lang = tgt
    return utterances
