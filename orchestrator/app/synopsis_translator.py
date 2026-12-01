"""Offline English-to-Russian catalog translation on CPU."""

from pathlib import Path

import ctranslate2
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from sentencepiece import SentencePieceProcessor


class CatalogTranslator:
    """Load pinned OPUS weights once and keep each input a separate translation."""

    def __init__(self, cache_dir: str) -> None:
        options = {
            "repo_id": "NothingSoftware/opus-mt-tc-big-en-zle-ct2-int8",
            "revision": "60e35c8d683875ff7ead041d6b9c2ef69237e4e7",
            "cache_dir": cache_dir,
            "token": False,
        }
        files = [
            "model.bin",
            "config.json",
            "shared_vocabulary.json",
            "source.spm",
            "target.spm",
        ]
        try:
            path = Path(snapshot_download(**options, local_files_only=True))
        except LocalEntryNotFoundError:
            path = None
        if path is None or not all((path / name).is_file() for name in files):
            path = Path(snapshot_download(**options, allow_patterns=files))
        self._source = SentencePieceProcessor(model_file=str(path / "source.spm"))
        self._target = SentencePieceProcessor(model_file=str(path / "target.spm"))
        self._model = ctranslate2.Translator(
            str(path), device="cpu", compute_type="int8", intra_threads=2
        )

    def translate(self, sources: list[str]) -> list[str]:
        """Translate a batch of independent sentences, preserving movie order."""
        tokens = [
            [">>rus<<", *self._source.Encode(text, out_type=str), "</s>"]
            for text in sources
        ]
        results = self._model.translate_batch(
            tokens, beam_size=4, max_decoding_length=128
        )
        return [self._target.Decode(result.hypotheses[0]) for result in results]
