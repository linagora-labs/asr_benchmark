"""Backends for Transformers speech models that are not served by the generic pipeline:

- TranscriptionRequestModel ("transformers-transcription-request"): models whose processor has
  apply_transcription_request() and that generate with AutoModelForMultimodalLM, e.g.
  hf-audio/omniasr-llm-*-v2 (Meta Omnilingual ASR, language hint) and
  salesforce-sovereign-intelligence/SOV-Transcribe-1 (remote code, instruction prompt).
- GraniteSpeechNarModel ("granite-speech-nar"): ibm-granite/granite-speech-4.1-2b-nar, a
  non-autoregressive model with its own transcribe() method (remote code).

Both follow the usage code of the model cards (2026-11-28); they were not run yet.
"""
import logging

import torch

from asr_benchmark.utils.benchmark import load_audio
from asr_benchmark.benchmark.interfaces import Model

logger = logging.getLogger(__name__)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "auto": "auto"}


class TranscriptionRequestModel(Model):
    """AutoModelForMultimodalLM + processor.apply_transcription_request(audio, ...).

    Options: `language` (passed as `language=` when set, e.g. "fr" for omniasr, which also
    accepts its own codes such as "fra_Latn"; null for none), `prompt` (passed as `prompt=`
    when set, e.g. the instruction of SOV-Transcribe-1), `trust_remote_code`."""

    def load(self) -> None:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        remote = bool(self.config["trust_remote_code"])
        self.processor = AutoProcessor.from_pretrained(self.config["model"], trust_remote_code=remote)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.config["model"], trust_remote_code=remote, device_map=self.config["device"],
            dtype=_DTYPES.get(self.config["dtype"], torch.bfloat16),
        ).eval()

    def load_audio(self, audio: str, start=0.0, duration=None):
        return load_audio(audio, return_format="librosa", start=start, duration=duration)

    def transcribe(self, audio) -> dict:
        kwargs = {}
        if self.config.get("language") and self.config["language_argument"]:
            kwargs["language"] = self.config["language"]
        if self.config.get("prompt"):
            kwargs["prompt"] = self.config["prompt"]
        inputs = self.processor.apply_transcription_request(audio=audio, **kwargs)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config["max_new_tokens"])
        text = self.processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)[0]
        return {"text": text.strip()}

    def cleanup(self):
        torch.cuda.empty_cache()

    def add_defaults_to_config(self, config):
        config["device"] = config.get("device", "cuda")
        config["dtype"] = config.get("dtype", "bfloat16")
        config["max_new_tokens"] = int(config.get("max_new_tokens", 448))
        config["language"] = config.get("language")
        # False for models whose apply_transcription_request takes no language (SOV-Transcribe-1)
        config["language_argument"] = bool(config.get("language_argument", True))
        config["prompt"] = config.get("prompt")
        config["trust_remote_code"] = bool(config.get("trust_remote_code", False))
        return super().add_defaults_to_config(config)

    def get_folder_name(self):
        c = self.config
        name = f"transformers_{c['model'].replace('/', '-')}{self.device_tag()}"
        name += "_rtf" if c.get("compute_rtf") else ""
        return name


class GraniteSpeechNarModel(Model):
    """ibm-granite/granite-speech-4.1-2b-nar: AutoModel (remote code), processor([waveform]),
    model.transcribe(**inputs), processor.batch_decode(output.preds). The model card requires
    flash_attention_2 (sequence packing, is_causal=False); `attn_implementation` can override it.
    No language option: the model has no prompt."""

    def load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(
            self.config["model"], trust_remote_code=True, attn_implementation=self.config["attn_implementation"],
            device_map=self.config["device"], dtype=_DTYPES.get(self.config["dtype"], torch.bfloat16),
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.config["model"], trust_remote_code=True)

    def load_audio(self, audio: str, start=0.0, duration=None):
        return torch.from_numpy(load_audio(audio, return_format="librosa", start=start, duration=duration))

    def transcribe(self, audio) -> dict:
        inputs = self.processor([audio], device=self.config["device"])
        with torch.no_grad():
            output = self.model.transcribe(**inputs)
        return {"text": self.processor.batch_decode(output.preds)[0].strip()}

    def cleanup(self):
        torch.cuda.empty_cache()

    def add_defaults_to_config(self, config):
        config["device"] = config.get("device", "cuda")
        config["dtype"] = config.get("dtype", "bfloat16")
        config["attn_implementation"] = config.get("attn_implementation", "flash_attention_2")
        config["language"] = config.get("language")
        return super().add_defaults_to_config(config)

    def get_folder_name(self):
        c = self.config
        name = f"transformers_{c['model'].replace('/', '-')}{self.device_tag()}"
        name += "_rtf" if c.get("compute_rtf") else ""
        return name
