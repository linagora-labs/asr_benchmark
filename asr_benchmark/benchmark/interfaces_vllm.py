import atexit
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from asr_benchmark.utils import log_path
from asr_benchmark.utils.benchmark import load_audio
from asr_benchmark.benchmark.interfaces import Model
from asr_benchmark.benchmark import contextual_biasing

logger = logging.getLogger(__name__)

# Strip bracketed timestamps ([0.48]) / speaker labels ([S01]) and <think> blocks
# from diarization-style output (e.g. MOSS). Harmless for plain-text models.
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Memory measurement (measure_memory): the KV cache is sized for one request of the maximum
# length (max_model_len) rather than as a fraction of the device memory, so that the measured
# memory does not depend on the device. A first start with a tiny KV cache makes vLLM report
# the size it needs ("... GiB KV cache is needed"), used for the measured start.
GIB = 1024 ** 3
PROBE_KV_CACHE_GB = 1 / 64
# Maximum length (tokens) of a request in the memory measurement, when the config gives none
# (--max-model-len in extra_args): enough for a segment of 30 s and its transcript, while the
# default of vLLM (the context of the model, up to tens of thousands of tokens) would make the
# KV cache of one request weigh more than the weights of a small model.
MEMORY_MAX_MODEL_LEN = 4096
_KV_NEEDED_RE = re.compile(r"\(?([\d.]+) GiB KV cache is needed")
# Version and precision of the server, read from its log
_VERSION_RE = re.compile(r"LLM engine \(v([^)\s]+)\)")
_MAX_LEN_RE = re.compile(r"max_seq_len=(\d+)")
_DTYPE_RE = re.compile(r"dtype=torch\.(\w+)")


class VllmTranscriptionModel(Model):
    """Backend for any model served by vLLM's OpenAI-compatible
    /v1/audio/transcriptions endpoint (Voxtral, MOSS, Whisper, ...).

    The vLLM engine runs as a separate server process, so this backend itself only
    needs `requests`. By default load() launches `vllm serve <model>` and cleanup()
    stops it; set launch=false to connect to a server you started yourself.

    Contextual biasing (config key contextual_biasing), how the terms are sent:
    - endpoint "transcriptions": in the request field `contextual_biasing_field`,
      "prompt" (default; used by Whisper as previous text and by Qwen3-ASR as system
      context) or "hotwords" (used by FunASR). Some models ignore both fields
      (Nemotron-3.5-Transcribe, Voxtral, Granite in vLLM 0.28): use the chat endpoint
      for them. Text built with contextual_biasing_template ({terms}, and {prompt} for
      the transcription_prompt of the config), default "{terms}".
    - endpoint "chat": the user message becomes contextual_biasing_template, which
      must be given (each model documents its own form), with {prompt} for the
      prompt of the config and {terms} for the terms. When the template holds the
      audio_placeholder (e.g. "{prompt}\n\nVocabulaire: {terms} <|audio|>": audio
      after the terms), {prompt} is the prompt without it.
    """
    SUPPORTS_CONTEXTUAL_BIASING = True

    def load(self) -> None:
        self.server_url = self._base_url()
        self._proc = None
        self._log = None
        if self.config["launch"]:
            self._launch_server()
        elif not self._healthcheck():
            raise ValueError(
                f"No vLLM server reachable at {self.server_url} (launch=false). "
                f"Start one with: vllm serve {self.config['model']} --port {self.config['port']}"
            )

    def _base_url(self) -> str:
        server = self.config["server"]
        if not server.startswith("http"):
            server = f"http://{server}"
        return f"{server}:{self.config['port']}"

    def _healthcheck(self) -> bool:
        try:
            return requests.get(f"{self.server_url}/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def _check_port_free(self) -> None:
        """Fail fast if something else already listens on the port.

        Otherwise vLLM starts, dies on bind with "OSError: [Errno 98] Address already
        in use", and the harness only reports "server exited early" -- the real cause
        is buried in the vllm log. (On the DGX Spark, 8003/8005/8008/8010 belong to the
        BeeGFS daemons.)
        """
        import socket

        port = int(self.config["port"])
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("0.0.0.0", port))
            except OSError as e:
                raise RuntimeError(
                    f"Port {port} is already in use ({e}); vLLM cannot start there. "
                    f"Pick a free port in the yaml, or set launch: false to reuse the "
                    f"server already on it. Find the owner with: "
                    f"sudo ss -lntp \"( sport = :{port} )\""
                ) from e

    def _launch_server(self) -> None:
        self.kv_cache_gb = None
        # Memory measurement: maximum length MEMORY_MAX_MODEL_LEN unless the model's is shorter,
        # and one sequence at a time when the KV cache of one request leaves too few Mamba
        # cache blocks for the default number of sequences (hybrid Mamba models)
        self._max_model_len_cap = True
        self._one_sequence = False
        if self.config.get("measure_memory") and self.config.get("compute_rtf"):
            self._start_server(PROBE_KV_CACHE_GB)
            self._terminate_server()
            log = Path(self.config["log_file"]).read_text(errors="replace")
            if "is greater than the derived max_model_len" in log:
                logger.info("The maximum length of the model is shorter than the cap: starting again without the cap")
                self._max_model_len_cap = False
                self._start_server(PROBE_KV_CACHE_GB)
                self._terminate_server()
                log = Path(self.config["log_file"]).read_text(errors="replace")
            needed = _KV_NEEDED_RE.findall(log)
            if not needed:
                raise RuntimeError(f"vLLM did not report the KV cache size it needs; see {self.config['log_file']}")
            # A margin for the rounding of the reported size
            self.kv_cache_gb = float(needed[-1]) * 1.02 + 0.02
            logger.info(f"vLLM needs {needed[-1]} GiB of KV cache for one request: starting again with {self.kv_cache_gb:.2f} GiB")
        try:
            self._start_server(self.kv_cache_gb, probe=False)
        except RuntimeError:
            if self.kv_cache_gb is None or "exceeds available Mamba cache blocks" not in Path(self.config["log_file"]).read_text(errors="replace"):
                raise
            logger.info("Too few Mamba cache blocks for the default number of sequences: starting again with one sequence")
            self._one_sequence = True
            self._start_server(self.kv_cache_gb, probe=False)
        log = Path(self.config["log_file"]).read_text(errors="replace")
        version, dtype, max_len = _VERSION_RE.findall(log), _DTYPE_RE.findall(log), _MAX_LEN_RE.findall(log)
        self.server_versions = {"vllm": version[0]} if version else {}
        self.server_dtype = dtype[0] if dtype else None
        self.server_max_model_len = int(max_len[0]) if max_len else None

    def _start_server(self, kv_cache_gb=None, probe=True) -> None:
        """Start the server and wait until it is ready. probe (with kv_cache_gb): a start
        expected to fail, its KV cache being too small; returns when the server has exited."""
        self._check_port_free()
        cmd = list(self.config["vllm_command"]) + [self.config["model"], "--port", str(self.config["port"])]
        if self.config["trust_remote_code"]:
            cmd.append("--trust-remote-code")
        if self.config["served_model_name"]:
            cmd += ["--served-model-name", self.config["served_model_name"]]
        if self.config["gpu_memory_utilization"] is not None:
            cmd += ["--gpu-memory-utilization", str(self.config["gpu_memory_utilization"])]
        cmd += list(self.config["extra_args"])
        if kv_cache_gb is not None:
            cmd += ["--kv-cache-memory-bytes", str(int(kv_cache_gb * GIB))]
            if self._max_model_len_cap and not any(str(a).startswith("--max-model-len") for a in self.config["extra_args"]):
                cmd += ["--max-model-len", str(MEMORY_MAX_MODEL_LEN)]
            if self._one_sequence:
                cmd += ["--max-num-seqs", "1"]

        self._log = open(self.config["log_file"], "w")
        self._log.write(" ".join(str(c) for c in cmd) + "\n")
        self._log.flush()
        logger.info(f"Launching vLLM server (logs -> {self.config['log_file']})")
        # start_new_session -> own process group, so cleanup() can kill the whole
        # tree (vLLM spawns worker processes that would otherwise hold the GPU/port).
        env = None
        if self.config["env"]:
            env = {**os.environ, **{k: str(v) for k, v in self.config["env"].items()}}
            self._log.write(f"# extra env: {self.config['env']}\n")
            self._log.flush()
        self._proc = subprocess.Popen(
            cmd, stdout=self._log, stderr=self._log, start_new_session=True, env=env
        )
        # Backstop: kill the server on interpreter exit too, so a crash anywhere *after*
        # load() (e.g. in the RTF loop) can't leave it orphaned on the GPU. Idempotent
        # with cleanup(): _terminate_server() no-ops once the process is gone.
        atexit.register(self._terminate_server)
        if probe and kv_cache_gb is not None:
            try:
                self._wait_until_ready()
            except RuntimeError:  # exited early, as expected
                return
            raise RuntimeError(f"vLLM started with a KV cache of {kv_cache_gb} GiB, expected to be too small; "
                               f"see {self.config['log_file']}")
        try:
            self._wait_until_ready()
        except BaseException:
            # Don't leave the server we started orphaned on the GPU if it never became
            # ready (or on Ctrl-C) -- cleanup() only runs on a model that loaded.
            self._terminate_server()
            raise

    def _wait_until_ready(self) -> None:
        total, interval, elapsed = self.config["startup_timeout"], 3, 0
        time.sleep(1)
        while elapsed < total:
            if self._healthcheck():
                logger.info(f"vLLM server ready at {self.server_url}")
                return
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM server exited early (code {self._proc.returncode}); see {self.config['log_file']}"
                )
            time.sleep(interval)
            elapsed += interval
            print(f"Waiting for vLLM server... ({elapsed}/{total}s)\r", end="")
        print()
        raise RuntimeError(f"vLLM server not ready after {total}s; see {self.config['log_file']}")

    def load_audio(self, audio: str, start=0.0, duration=None):
        return load_audio(audio, return_format="file", start=start, duration=duration)

    def _post(self, audio_path: str, terms=None) -> str:
        if self.config["endpoint"] == "chat":
            text = self._post_chat(audio_path, terms)
        else:
            text = self._post_transcription(audio_path, terms)
        if self.config["strip_diarization"]:
            text = self._strip_annotations(text)
        return text.strip()

    def _prompt_for_template(self) -> str:
        """{prompt} of contextual_biasing_template: the prompt of the config, without its
        audio placeholder when the template places the audio itself."""
        placeholder = self.config["audio_placeholder"]
        if placeholder and placeholder in (self.config.get("contextual_biasing_template") or ""):
            return self.config["prompt"].replace(placeholder, "").strip()
        return self.config["prompt"]

    def _post_chat(self, audio_path: str, terms=None) -> str:
        """POST one audio file with `prompt` to /v1/chat/completions, for audio LLMs that
        vLLM does not serve as transcription models (NeMo SALM / Luciole-Audio, ...)."""
        import base64

        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()
        prompt = self.format_biasing(terms, prompt=self._prompt_for_template()) or self.config["prompt"]
        data = {
            "model": self.config["request_model"],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            ]}],
            "max_tokens": self.config["max_tokens"],
        }
        if self.config["temperature"] is not None:
            data["temperature"] = self.config["temperature"]
        data.update(self.config["extra_body"])
        res = requests.post(
            f"{self.server_url}/v1/chat/completions", json=data, timeout=self.config["request_timeout"]
        )
        if res.status_code != 200:
            raise RuntimeError(f"vLLM chat completion failed (HTTP {res.status_code}): {res.text[:500]}")
        return res.json()["choices"][0]["message"]["content"] or ""

    def _post_transcription(self, audio_path: str, terms=None) -> str:
        """POST one audio file to /v1/audio/transcriptions and return the transcript."""
        data = {
            "model": self.config["request_model"],
            "response_format": "json",
        }
        if self.config["language"]:
            data["language"] = self.config["language"]
        if self.config["transcription_prompt"]:
            data["prompt"] = self.config["transcription_prompt"]
        if terms:
            data[self.config["contextual_biasing_field"]] = self.format_biasing(
                terms, prompt=self.config["transcription_prompt"] or ""
            )
        if self.config["max_tokens"]:
            data["max_completion_tokens"] = self.config["max_tokens"]
        if self.config["temperature"] is not None:
            data["temperature"] = self.config["temperature"]
        data.update(self.config["extra_body"])
        with open(audio_path, "rb") as f:
            res = requests.post(
                f"{self.server_url}/v1/audio/transcriptions",
                data=data,
                files={"file": (Path(audio_path).name, f, "audio/wav")},
                timeout=self.config["request_timeout"],
            )
        if res.status_code != 200:
            raise RuntimeError(f"vLLM transcription failed (HTTP {res.status_code}): {res.text[:500]}")
        parsed = res.json()
        return parsed["text"] if isinstance(parsed, dict) and "text" in parsed else str(parsed)

    def transcribe(self, audio: str) -> dict:
        # Serial per-file path (used when compute_rtf is True): latency-based RTF, with
        # hardware monitoring active in the harness.
        try:
            text = self._post(audio, self.biasing_terms)
        finally:
            Path(audio).unlink(missing_ok=True)
        return {"text": text}

    def transcribe_batch(self, data: list) -> list:
        """Concurrent throughput path (used when compute_rtf is False).

        Sends up to `concurrency` requests in flight at once -- the fair way to measure
        a batching server like vLLM. Each record keeps its real individual latency, and
        every record also carries `throughput_rtfx` = total_audio / wall_time, the
        aggregate real-time factor that reflects vLLM's batched throughput.
        """
        import soundfile as sf

        concurrency = self.config["concurrency"]
        tmpdir = tempfile.mkdtemp(prefix="vllm_bench_")
        try:
            # Materialize each (offset/duration-sliced) segment to its own temp wav so
            # concurrent requests never collide on the shared tmp.wav that load_audio uses.
            items = []
            for i, row in enumerate(data):
                arr = load_audio(
                    row["audio_filepath"], return_format="librosa",
                    start=row.get("offset", 0.0), duration=row.get("duration"),
                )
                path = os.path.join(tmpdir, f"{i}.wav")
                sf.write(path, arr, 16000)
                duration = row.get("duration") or (len(arr) / 16000.0)
                items.append((i, path, duration, self.terms_for_row(row)))

            results = [None] * len(items)

            n_failed = [0]

            def work(item):
                i, path, duration, terms = item
                t0 = time.time()
                # A single failed/timed-out request must NOT abort the whole batch (which
                # would lose the entire dataset, since results are saved only at the end).
                # Record an empty prediction for it and carry on.
                try:
                    text = self._post(path, terms)
                except Exception as e:
                    logger.error(f"vLLM request failed for item {i} ({Path(path).name}): {e}")
                    text = ""
                    n_failed[0] += 1
                latency = time.time() - t0
                return i, {
                    "text": text,
                    "prediction_duration": round(latency, 5),
                    "rtf": round(latency / duration, 5) if duration else None,
                }

            wall_start = time.time()
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                for i, out in pool.map(work, items):
                    results[i] = out
            wall = time.time() - wall_start

            total_audio = sum(item[2] for item in items)
            throughput = round(total_audio / wall, 3) if wall > 0 else None
            failed_note = f", {n_failed[0]} FAILED" if n_failed[0] else ""
            logger.info(
                f"vLLM concurrent throughput: {throughput}x realtime "
                f"(concurrency={concurrency}, {len(items)} files{failed_note}, "
                f"{total_audio:.0f}s audio in {wall:.1f}s)"
            )
            for out in results:
                out["throughput_rtfx"] = throughput
            return results
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @staticmethod
    def _strip_annotations(text: str) -> str:
        text = _THINK_RE.sub(" ", text)
        text = _BRACKET_RE.sub(" ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _terminate_server(self):
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if getattr(self, "_log", None) is not None:
            self._log.close()
            self._log = None

    def cleanup(self):
        self._terminate_server()

    def format_prompt(self, prompt):
        placeholder = self.config.get("audio_placeholder")
        return f"{prompt} {placeholder}" if placeholder and placeholder not in prompt else prompt

    def add_defaults_to_config(self, config):
        config["server"] = config.get("server", "http://localhost")
        config["port"] = int(config.get("port", 8000))
        # The vLLM engine runs as a separate server, but the harness still monitors a
        # device during the RTF run -- give it a string ("cuda"/"cpu"/"cuda:N") so the
        # hardware monitor watches the GPU the server uses (it inherits CUDA_VISIBLE_DEVICES).
        # Without this, config.get("device", 0) hands Monitoring the int 0 and it crashes.
        config["device"] = config.get("device", "cuda")
        config["launch"] = config.get("launch", True)
        vllm_command = config.get("vllm_command", ["vllm", "serve"])
        config["vllm_command"] = vllm_command.split() if isinstance(vllm_command, str) else list(vllm_command)
        config["trust_remote_code"] = config.get("trust_remote_code", False)
        config["served_model_name"] = config.get("served_model_name", None)
        # Model name sent in the requests: a LoRA adapter declared in extra_args
        # (--lora-modules name=path) to apply it, e.g. the audio LoRA of granite-speech.
        config["request_model"] = config.get("request_model") or config["served_model_name"] or config["model"]
        # Fraction of GPU memory vLLM reserves (weights + KV cache). Set None to use
        # vLLM's own default (0.9). Passed to `vllm serve --gpu-memory-utilization`.
        # 0.85 crashes the DGX Spark
        config["gpu_memory_utilization"] = config.get("gpu_memory_utilization", 0.6)
        extra_args = config.get("extra_args", [])
        config["extra_args"] = extra_args.split() if isinstance(extra_args, str) else list(extra_args)
        config["language"] = config.get("language", None)
        config["temperature"] = config.get("temperature", 0.0)
        # "transcriptions" (/v1/audio/transcriptions) or "chat" (/v1/chat/completions
        # with `prompt` + the audio, for models without vLLM's transcription interface).
        # `language` only applies to "transcriptions": with "chat", say it in the prompt.
        config["endpoint"] = config.get("endpoint", "transcriptions")
        if config["endpoint"] not in ("transcriptions", "chat"):
            raise ValueError(f"Invalid vLLM endpoint: {config['endpoint']} (transcriptions|chat)")
        # The audio goes where the prompt has the model's placeholder (<|audio|> for
        # NeMo SALM); without one, vLLM puts it before the text. `audio_placeholder`
        # appends it to the prompt (audio after the instruction), if not already there.
        config["prompt"] = config.get("prompt", "Transcris cet audio en français.")
        config["audio_placeholder"] = config.get("audio_placeholder", None)
        if config["audio_placeholder"] and config["audio_placeholder"] not in config["prompt"]:
            config["prompt"] = f"{config['prompt']} {config['audio_placeholder']}"
        config["transcription_prompt"] = config.get("transcription_prompt", None)
        if contextual_biasing.config_variant(config) is not None:
            config["contextual_biasing_field"] = config.get("contextual_biasing_field", "prompt")
            if config["contextual_biasing_field"] not in ("prompt", "hotwords"):
                raise ValueError(f"contextual_biasing_field must be prompt or hotwords, not {config['contextual_biasing_field']}")
            if config["endpoint"] == "chat" and not config.get("contextual_biasing_template"):
                raise ValueError(
                    "contextual_biasing with endpoint chat needs contextual_biasing_template "
                    "(the user message, with {prompt} and {terms} placeholders, in the form documented for the model)"
                )
        # Caps looping generations
        config["max_tokens"] = config.get("max_tokens", 256)
        config["max_tokens"] = int(config["max_tokens"]) if config["max_tokens"] else None
        config["extra_body"] = dict(config.get("extra_body", {}) or {})
        config["concurrency"] = int(config.get("concurrency", 1 if config.get("compute_rtf", True) else 64))
        # Strip [timestamp]/[speaker] tags for WER (needed for MOSS; a no-op otherwise).
        config["strip_diarization"] = config.get("strip_diarization", True)
        # Seconds to wait for `vllm serve` to become ready. Big models on slow hardware
        # are slow to start: a 24B model on a GB10 (ARM) takes ~19 min with torch.compile
        # + CUDA-graph capture, so 1200 s was too tight. Raise further for larger models,
        # or add extra_args: "--enforce-eager" to skip graph capture (faster start, but
        # it slows inference, so it skews RTF/throughput measurements).
        config["startup_timeout"] = int(config.get("startup_timeout", 2400))
        config["request_timeout"] = int(config.get("request_timeout", 600))
        # Extra environment variables for the `vllm serve` process, e.g.
        #   env: {MAX_JOBS: 4}
        # MoE models (Qwen3-Omni, ...) make vLLM JIT-compile FlashInfer's CUTLASS
        # fused-MoE kernel at startup. FlashInfer shells out to ninja with no -j, so
        # ninja defaults to nproc+2 (22 here) concurrent nvcc processes, each eating
        # several GiB -- on top of the model weights, which on the GB10's UNIFIED
        # memory come out of the same pool. That OOMs: an nvcc gets SIGKILLed
        # (ninja "FAILED: [code=137] ... Killed"), the build aborts and the server
        # dies with exit code -9. MAX_JOBS caps ninja's parallelism (flashinfer's
        # _get_num_workers reads it); the built kernel is then cached under
        # ~/.cache/flashinfer, so the cost is paid once.
        config["env"] = dict(config.get("env", {}) or {})
        config["log_file"] = config.get("log_file") or str(log_path(f"vllm_{config['served_model_name'] or config['model']}.log"))
        return super().add_defaults_to_config(config)

    def get_metadata(self):
        metadata = super().get_metadata()
        if metadata["endpoint"] != "chat":
            # The transcription endpoint builds the model's own prompt: ours is not used.
            for key in ("prompt", "audio_placeholder"):
                metadata.pop(key, None)
        if not metadata.get("extra_body"):
            metadata.pop("extra_body", None)
        if not metadata.get("transcription_prompt"):
            metadata.pop("transcription_prompt", None)
        # Measured by the server (memory measurement): its KV cache and precision
        if getattr(self, "kv_cache_gb", None) is not None:
            metadata["kv_cache_gb"] = round(self.kv_cache_gb, 3)
        if getattr(self, "server_dtype", None):
            metadata["dtype"] = self.server_dtype
        if getattr(self, "server_max_model_len", None):
            metadata["max_model_len"] = self.server_max_model_len
        if getattr(self, "_one_sequence", False):
            metadata["max_num_seqs"] = 1
        return metadata

    def biasing_folder_params(self):
        field = self.config.get("contextual_biasing_field", "prompt")
        return [field] if self.config["endpoint"] != "chat" and field != "prompt" else []

    def get_folder_name(self):
        c = self.config
        # served_model_name names local checkpoints (model is then a path)
        name = f"vllm_{(c['served_model_name'] or c['model']).replace('/', '-')}"
        if c["language"]:
            name += self.detail(f"_lang-{c['language']}")
        if c["concurrency"] > 1:
            name += self.detail(f"_conc{c['concurrency']}")
        name = name.replace("/", "-")
        name += "_rtf" if c.get("compute_rtf") else ""
        return name
