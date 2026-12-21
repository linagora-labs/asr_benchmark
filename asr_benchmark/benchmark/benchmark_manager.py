from pathlib import Path
import os
import re
import time
import json
import matplotlib
matplotlib.use("Agg")
import jiwer
import numpy as np
import torch
from tqdm import tqdm
from itertools import product

import asr_benchmark.utils.benchmark as utils
from asr_benchmark.benchmark import contextual_biasing
from asr_benchmark.benchmark.backend_to_model import get_model
from asr_benchmark.utils import logger
from asr_benchmark.utils.prediction_counts import OUTPUTS_KEY, output_counts
from ssak.utils.wer import compute_wer
from ssak.utils.monitoring import Monitoring
from asr_benchmark.utils import resource_monitor

PATH_TO_WARMUP_FILE = "examples/bonjour.wav"


def check_if_benched(output_folder, input_file, config, debug):
    data = dict()
    output_path = Path(output_folder)
    error_log = output_path / "error.log"
    if error_log.exists():
        with open(error_log, "r") as f:
            txt = f.read()
            if txt.startswith("CUDA out of memory"):
                logger.error(f"Skipping, CUDA out of memory error")
                return data
    all_data = utils.get_data(input_file, config['input_audios_paths'])
    benched = dict()
    compute_rtf = config.get("compute_rtf", True)
    # Memory measured with the speed (measure_memory): a run without its memory measurement
    # (older runs, or interrupted ones) is done again in full, so that its RTFx and its memory
    # come from the same run.
    memory = memory_of_run(output_path)
    remeasure = measures_memory(config) and (memory is None or not memory.get("valid"))
    if remeasure:
        logger.info(f"No valid memory measurement in {output_path}: all its segments are transcribed again")

    predictions_dir = output_path / "predictions"
    for dataset_file in predictions_dir.iterdir():
        dataset = dataset_file.stem
        with open(dataset_file, "r") as f:
            benched[dataset] = json.load(f)
    # `languages` (per entry): only the datasets of these languages, for the models that
    # do not support every language of a multilingual benchmark
    languages = config.get("languages")
    if languages:
        all_data = [row for row in all_data if row.get("language") in languages]
    if debug:
        # One segment (one per dataset in a multilingual benchmark)
        first = {}
        for row in all_data:
            first.setdefault(row["name"] if row.get("language") else None, row)
        all_data = list(first.values())
    for row in all_data:
        dataset, id = row['name'], row['id']
        if dataset not in data:
            data[dataset] = []
        if debug or remeasure or id not in benched.get(dataset, {}):
            data[dataset].append(row)
        elif compute_rtf and "rtf" not in benched[dataset][id]:
            data[dataset].append(row)
    data = {k: v for k, v in data.items() if v}
    for dataset in data:
        data[dataset] = sorted(data[dataset], key=lambda x: x['id'])
    return data, benched

# The host user's home too: in a docker container, HOME is not the host user's, who passes it
# as HOST_HOME
HOMES = sorted({h.rstrip("/") for h in (os.path.expanduser("~"), os.environ.get("HOST_HOME", "")) if h.rstrip("/")},
               key=len, reverse=True)


def hide_home(value):
    """Paths under the home folder written as ~/...: results are versioned and published (the
    user name must not appear in them). Recursive on lists and dicts."""
    if isinstance(value, str):
        for home in HOMES:
            if value == home or value.startswith(home + "/"):
                return "~" + value[len(home):]
        return value
    if isinstance(value, list):
        return [hide_home(v) for v in value]
    if isinstance(value, dict):
        return {k: hide_home(v) for k, v in value.items()}
    return value


def measures_memory(config):
    """Whether the run measures the memory (measure_memory, with compute_rtf), which needs a
    model run by the harness (not a server started apart, launch: false)."""
    return bool(config.get("measure_memory") and config.get("compute_rtf", True) and config.get("launch", True))


def memory_of_run(output_path):
    """Memory measurement of a finished run ("memory" of its metadata.json), None if there is none."""
    metadata_file = Path(output_path) / "metadata.json"
    if not metadata_file.exists():
        return None
    return json.loads(metadata_file.read_text(encoding="utf-8")).get("memory")


class MemoryMeasure:
    """Peak GPU memory and RAM of a run (see resource_monitor): while the model loads ("load"),
    then while it transcribes, warm-up included ("run"). The machine must be idle before
    (wait_idle: wait for it, else fail) and is checked again after: a measurement taken while
    other jobs ran is marked invalid. Thresholds: idle_thresholds (see
    resource_monitor.busy_reasons)."""

    def __init__(self, config):
        self.thresholds = resource_monitor.DEFAULT_IDLE_THRESHOLDS | (config.get("idle_thresholds") or {})
        self.wait = bool(config.get("wait_idle", False))

    def start(self):
        self.before = resource_monitor.wait_until_idle(self.thresholds, wait=self.wait)
        self.monitor = resource_monitor.MemoryMonitor().start()
        self.monitor.phase("load")

    def phase(self, name):
        self.monitor.phase(name)

    def stop(self):
        """The measurement, after the model is stopped (cleanup)."""
        peaks, matching, foreign = self.monitor.stop()
        if matching is None:  # no GPU process seen: the GPU memory is unknown
            for peak in peaks.values():
                peak["gpu_gb"] = peak["total_gb"] = None
        # Our own processes are left out, GPU memory and RAM (a model of this process stays loaded
        # after cleanup()). A server stopped by cleanup() can take a few seconds to release the GPU.
        import psutil
        own = psutil.Process()
        own_pids = [own.pid] + [p.pid for p in own.children(recursive=True)]
        for _ in range(6):
            after = resource_monitor.machine_activity(exclude_pids=own_pids)
            reasons = resource_monitor.busy_reasons(after, **self.thresholds)
            if not reasons:
                break
            time.sleep(10)
        if foreign:
            reasons.append(f"GPU processes of other jobs during the run: {foreign}")
        if reasons:
            logger.warning("Memory measurement marked invalid: " + "; ".join(reasons))
        return {
            "peaks": peaks,  # {"load": {"gpu_gb", "ram_gb", "total_gb"}, "run": {...}}
            "gpu_process_matching": matching,
            "devices": resource_monitor.device_info(),
            "machine_before": self.before,
            "machine_after": after,
            "valid": not reasons,
            "invalid_reasons": reasons,
        }


# Packages that run the models of a backend in this process (default: torch and transformers).
# The vLLM backend reports the version of its server (server_versions).
BACKEND_PACKAGES = {
    "nemo": ("torch", "nemo_toolkit"),
    "faster-whisper": ("faster_whisper", "ctranslate2"),
    "vllm": (),
}


def software_versions(model):
    """Versions of the packages that run the model: those of this process, and those the
    backend reports for a server (e.g. the vLLM of `vllm serve`)."""
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for package in BACKEND_PACKAGES.get(model.config.get("backend"), ("torch", "transformers")):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions | (getattr(model, "server_versions", None) or {})


def make_perf_file(row):
    if "name" in row:
        full_dataset = row["name"]
        dataset = full_dataset.replace("_max30","").replace("_nocasepunc","").replace("_test","").replace("_devtest","").replace("_dev","")
    elif "dataset" in row:
        dataset = row["dataset"]
        full_dataset = dataset
    perfs = {
        "audio_filepath": hide_home(row["audio_filepath"]),
        "id": row['id'],
        "audio_duration": round(row.get("duration") if row.get("duration") else utils.get_audio_duration(row["audio_filepath"]), 3),
        "audio_offset": round(row.get("offset", 0.0), 3),
        "dataset": dataset,
        "full_dataset": full_dataset,
        "text": row["text"],
    }
    if row.get("language"):
        perfs["language"] = row["language"]

    return perfs

def make_perf_dataset(data):
    row = data[0]
    perfs = {
        "full_dataset": row["name"],
        "dataset": row["name"].replace("_max30","").replace("_nocasepunc","").replace("_test","").replace("_devtest","").replace("_dev",""),
        "number_of_files": len(data),
    }
    return perfs

def transcribe_with_rtf(model, data, output_folder, config):
    progress_bar = tqdm(data, desc="Loading...".ljust(45))
    progress_bar.set_description(f"Warmup...".ljust(45))
    monitor = Monitoring(
        output_folder, device=config.get("device", 0), plot_monitoring=config.get("plot_monitoring", True)
    )
    monitor.start(
        steps=[
            Path(row['id']).stem
            for row in data
        ]
    )
    model.config['device_name'] = monitor.get_device_name()
    if model.config['device_name'] == 'cpu':
        torch.set_num_threads(model.config.get("num_threads", 4))
    for i, row in enumerate(progress_bar):
        perfs = make_perf_file(row)
        audio_file, dataset, audio_duration = row["audio_filepath"], perfs["dataset"], perfs["audio_duration"]
        basename = Path(audio_file).stem
        progress_bar.set_description(f"Transcribing {basename}".ljust(45))
        try:
            audio = model.load_audio(audio_file, start=row.get("offset", 0.0), duration=audio_duration)
            model.set_biasing_terms(model.terms_for_row(row))
            start = time.time()
            output = model.transcribe(audio)
        except Exception as e:
            logger.error(f"while transcribing {audio_file}")
            monitor.stop(error=True)
            raise e
        end = time.time()
        output['prediction_duration'] = round(end - start, 5)
        output['rtf'] = round(output['prediction_duration'] / audio_duration, 5)
        yield i, output, row
        monitor.next()
        progress_bar.set_description(f"Finished {model.get_full_folder_name()}".ljust(45))
    monitor.stop()

def transcribe_with_rtf_concurrent(model, data, output_folder, config):
    """RTF path for backends that process a batch concurrently (e.g. vLLM with
    concurrency>1). Hardware is monitored over the whole batch (so VRAM/RAM are captured
    -- device-wide, which includes a separate server process), and each file is given an
    amortized, throughput-consistent time: rtf = wall_time / total_audio for every file,
    so 1/mean(rtf) = total_audio/wall_time = the real concurrent throughput, and
    prediction_duration = rtf * audio_duration (these sum to the wall time). The true
    per-request latency (if the backend measured it) is kept as 'latency'.
    """
    monitor = Monitoring(
        output_folder, device=config.get("device", 0), plot_monitoring=config.get("plot_monitoring", True)
    )
    monitor.start(steps=[Path(row['id']).stem for row in data])
    model.config['device_name'] = monitor.get_device_name()
    if model.config['device_name'] == 'cpu':
        torch.set_num_threads(model.config.get("num_threads", 4))
    durations = [make_perf_file(row)["audio_duration"] for row in data]
    try:
        start = time.time()
        outputs = model.transcribe_batch(data)
        wall = time.time() - start
    except Exception as e:
        logger.error("while transcribing (concurrent batch)")
        monitor.stop(error=True)
        raise e
    monitor.stop()

    total_audio = sum(durations) or 1e-9
    rtf_const = wall / total_audio
    throughput_rtfx = round(1.0 / rtf_const, 3) if rtf_const > 0 else None
    logger.info(
        f"Concurrent RTF: throughput={throughput_rtfx}x realtime "
        f"({len(data)} files, {total_audio:.0f}s audio in {wall:.1f}s, "
        f"concurrency={config.get('concurrency', 1)})"
    )
    for i, (output, row, dur) in enumerate(zip(outputs, data, durations)):
        if "prediction_duration" in output:  # the real per-request latency, kept for reference
            output["latency"] = output["prediction_duration"]
        output["prediction_duration"] = round(rtf_const * dur, 5)
        output["rtf"] = round(rtf_const, 5)
        output["throughput_rtfx"] = throughput_rtfx
        yield i, output, row

def transcribe_fast(model, data, output_folder, config):
    outputs = model.transcribe_batch(data)
    for i, row in enumerate(data):
        yield i, outputs[i], row

def process_result(iterator, bench_result, output_folder, config, save_interval=None):
    output_path = Path(output_folder)
    def write_results(results, dataset_name):
        with open(
            output_path / "predictions" / (dataset_name + ".json"), "w", encoding="utf-8"
        ) as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    for i, output, row in iterator:
        output['prediction'] = output['text'].strip().encode('utf-8').decode('utf-8')
        output.pop('text')
        perfs = make_perf_file(row)
        perfs.update(output)
        id, dataset = row['id'], row["name"]
        if config.get("save_predictions", False):
            (output_path / "detailed_predictions" / dataset).mkdir(parents=True, exist_ok=True)
            with open(
                output_path / "detailed_predictions" / dataset / (id + ".txt"), "w", encoding="utf-8"
            ) as f:
                f.write(output['prediction'])
        bench_result[id] = perfs
        if save_interval and i%save_interval==0:
            write_results(bench_result, dataset)
    write_results(bench_result, dataset)

def character_measures(raw_alignment):
    """(substitutions, deletions, insertions, hits) in characters of each utterance, aligned
    one by one from the normalized words of compute_wer's word-level alignment. Not
    compute_wer(character_level=True), which aligns the whole corpus as one string: a
    prediction could match a neighbouring reference, so the score depended on the order."""
    measures = []
    for ref, hyp in zip(raw_alignment.references, raw_alignment.hypotheses):
        ref, hyp = " ".join(ref), " ".join(hyp)
        out = jiwer.process_characters(ref, hyp) if ref else None
        measures.append((out.substitutions, out.deletions, out.insertions, out.hits) if out else (0, 0, len(hyp), 0))
    return measures


def utterance_errors(raw_alignment):
    """(errors, reference length) in words of each utterance, from compute_wer's word-level alignment ("raw_alignement")."""
    counts = []
    for chunks in raw_alignment.alignments:
        errors = length = 0
        for chunk in chunks:
            if chunk.type == "insert":
                errors += chunk.hyp_end_idx - chunk.hyp_start_idx
            else:
                ref_len = chunk.ref_end_idx - chunk.ref_start_idx
                length += ref_len
                errors += ref_len if chunk.type != "equal" else 0
        counts.append((errors, length))
    return counts


def bootstrap_ci(counts, score, n_resamples=1000, level=0.95, seed=0):
    """Confidence interval (in %) of an error rate, by bootstrap over the utterances:
    each resample draws as many (errors, reference length) pairs as the test set,
    with replacement, and recomputes sum(errors) / sum(lengths).

    The interval is shifted onto `score`, the rate of the counts after the per-file
    cap is removed from the insertions only (a no-op shift when nothing is capped)."""
    counts = np.array(counts, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(counts), size=(n_resamples, len(counts)))
    sample = counts[idx].sum(axis=1)
    rates = 100 * sample[:, 0] / np.maximum(sample[:, 1], 1)
    total = counts.sum(axis=0)
    shift = score - 100 * total[0] / max(total[1], 1)
    tail = 100 * (1 - level) / 2
    return [round(float(v + shift), 3) for v in np.percentile(rates, [tail, 100 - tail])]


def has_case(references):
    """Whether the references have lower case and upper case (not only "THE CAT" or "the cat")."""
    return any(ref != ref.lower() for ref in references) and any(ref != ref.upper() for ref in references)


def score_dataset(data, language="fr", alignment_dir=None, dataset=None):
    """WER/CER of one dataset's predictions ({id: {"text", "prediction", ...}}), in
    every mode, each with its 95% confidence interval ("ci95"). Each file's errors are
    capped at its reference length (100% WER per file)."""
    predictions = [data[id]["prediction"] for id in data]
    references = [data[id]["text"] for id in data]
    results = dict(num_data=len(predictions), duration=sum([data[id]["audio_duration"] for id in data]))

    # - wer: with case and punctuation (when the references have punctuation)
    # - wer_nopunc: with case, without punctuation (when the references have both cases)
    # - wer_nocase: without case, with punctuation (when the references have punctuation)
    # - wer_nocasepunc: without case nor punctuation
    # The punctuation is separated or removed by the normalization, after the conversion of the numbers,
    # acronyms, ... ("1,5" -> "un virgule cinq", "S.N.C.F." -> "SNCF").
    options = {}
    has_punctuation = any(re.search(r"[^\w\s'-]", ref) for ref in references)
    if has_punctuation:
        options[""] = dict(case_sensitive=True, keep_punctuation=True)
    if has_case(references):
        options["_nopunc"] = dict(case_sensitive=True)
    if has_punctuation:
        options["_nocase"] = dict(keep_punctuation=True)
    options["_nocasepunc"] = dict()
    modes = [metric + suffix for suffix in options for metric in ("wer", "cer")]

    word_alignments = {}  # suffix of the mode -> word-level alignment, reused by the cer mode
    for key in modes:
        suffix = key[len("wer"):]
        if "cer" in key:
            measures = character_measures(word_alignments[suffix])
            sub, dele, ins, hits = map(sum, zip(*measures))
            count = sub + dele + hits
            pct = lambda x: 100 * x / max(count, 1)
            wer_score = {"del": pct(dele), "ins": pct(ins), "sub": pct(sub), "hits": pct(hits), "count": count, "wer": pct(sub + dele + ins)}
            counts = [(s + d + i, s + d + h) for s, d, i, h in measures]
        else:
            # The word-level alignment feeds the cer mode and the confidence intervals;
            # its text dump is only kept when asked (alignment_dir).
            alignment = os.devnull
            if alignment_dir:
                (Path(alignment_dir) / key).mkdir(parents=True, exist_ok=True)
                alignment = str(Path(alignment_dir) / key / (dataset + ".txt"))
            wer_score = compute_wer(
                references,
                predictions,
                language=language,
                remove_apostrophes_and_dashes=True,
                **options[suffix],
                use_percents=True,
                alignment=alignment,
            )
            word_alignments[suffix] = wer_score.pop("raw_alignement")
            del wer_score["alignment"]
            counts = utterance_errors(word_alignments[suffix])
        # Each file's errors are capped at its reference length (100% WER), so that one
        # hallucination loop does not dominate the dataset score. Only insertions can
        # exceed the reference length, so the excess is removed from them.
        capped = [(min(errors, max(length, 1)), length) for errors, length in counts]
        excess = 100 * sum(e - c for (e, _), (c, _) in zip(counts, capped)) / max(wer_score["count"], 1)
        wer_score["ins"] -= excess
        wer_score["wer"] -= excess
        wer_score["ci95"] = bootstrap_ci(capped, wer_score["wer"])
        results[key] = wer_score
    results[OUTPUTS_KEY] = output_counts(data)
    return results


def text_language(config, data=None):
    """Language of the texts (normalization) of a dataset's predictions ({id: row}): that of
    the rows (multilingual benchmarks), else the config's: wer_language when the model's
    language setting is not it (e.g. null for auto-detection), else language."""
    row = next(iter(data.values()), {}) if data else {}
    return row.get("language") or config.get("wer_language") or config.get("language") or "fr"


def process_wer(output_folder, config):
    output_path = Path(output_folder)
    predictions_dir = output_path / "predictions"
    for dataset_file in tqdm(list(predictions_dir.iterdir()), desc="Computing WER"):
        dataset = dataset_file.stem
        perf_file = output_path / "performances" / f"{dataset}.json"
        with open(dataset_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Rescored when predictions were added since (e.g. after a --debug run)
        if perf_file.exists() and json.load(open(perf_file)).get("num_data") == len(data):
            continue
        if not list(data.values())[0].get("text", False):
            logger.info(f"No reference for {dataset}, skipping WER computation")
            continue
        language = text_language(config, data)
        alignment_dir = output_path / "alignments" if config.get("save_alignments", True) else None
        results = score_dataset(data, language, alignment_dir, dataset)
        # Contextual biasing measures, when the manifest has biasing lists
        rows = contextual_biasing.manifest_rows(config.get("input_manifest"), config.get("input_audios_paths", ""))
        biasing = contextual_biasing.score_dataset(data, rows.get(dataset, {}), config, language)
        if biasing:
            results[contextual_biasing.MANIFEST_KEY] = biasing
        with open(perf_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

def bench_model(config, input_manifest, output_folder, debug=False):
    data, bench_results = check_if_benched(
        output_folder, input_manifest, config,  debug
    )
    # With a contextual biasing list, only the datasets that have this list
    for dataset in [d for d, rows in data.items() if not contextual_biasing.applies_to(rows[0], config)]:
        logger.info(f"Skipping {dataset}: no contextual biasing list '{config['contextual_biasing']}'")
        del data[dataset]
    if len(data)>0:
        memory = MemoryMeasure(config) if measures_memory(config) else None
        if memory:
            memory.start()
        model = get_model(config)
        model.load()
        n_params = model.count_parameters()
        if memory:
            memory.phase("run")
        # Some backends need a language for the warm-up (Canary without `language` in the config)
        model.set_language(next(iter(data.values()))[0].get("language"))
        audio = model.load_audio(PATH_TO_WARMUP_FILE)
        _ = model.transcribe(audio)
        transcription_time = {}
        for dataset in data:
            dataset_data = data[dataset]
            model.set_language(dataset_data[0].get("language"))
            bench_dataset_result = bench_results.get(dataset, dict())
            start = time.time()
            if config.get('compute_rtf', True):
                if int(config.get('concurrency', 1) or 1) > 1:
                    iterator = transcribe_with_rtf_concurrent(model, dataset_data, output_folder, config)
                else:
                    iterator = transcribe_with_rtf(model, dataset_data, output_folder, config)
            else:
                iterator = transcribe_fast(model, dataset_data, output_folder, config)
            process_result(iterator, bench_dataset_result, output_folder, config, save_interval=1 if config.get('compute_rtf', True) else None)
            # Wall-clock time of the transcriptions of this run (model loading and scoring
            # excluded): throughput (RTFx) = audio_seconds / seconds, even without compute_rtf
            transcription_time[dataset] = {
                "seconds": round(time.time() - start, 2),
                "audio_seconds": round(sum(bench_dataset_result.get(row["id"], {}).get("audio_duration", 0) for row in dataset_data), 2),
                "files": len(dataset_data),
            }
        model.cleanup()
        metadata = model.get_metadata()
        if memory:
            metadata["memory"] = memory.stop()
            metadata["software"] = software_versions(model)
        # model_info (license, size, languages: tools/fill_model_info.py, or edited by hand)
        # is not part of the config: keep it across reruns. The size is counted on the
        # loaded model when the API cannot give it (e.g. .nemo checkpoints, no safetensors).
        # transcription_time: kept for the datasets not transcribed again.
        metadata_file = Path(output_folder) / "metadata.json"
        previous = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
        model_info = previous.get("model_info") or {}
        if n_params and not model_info.get("params"):
            model_info["params"] = n_params
        if model_info:
            metadata["model_info"] = model_info
        metadata["transcription_time"] = (previous.get("transcription_time") or {}) | transcription_time
        with open(metadata_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(hide_home(metadata), indent=2, ensure_ascii=False))
    else:
        logger.info(f"Skipping transcriptions, it has already been transcribed")
    process_wer(output_folder, config)

def _bench_model_process(config, input_manifest, output_folder, debug, log_file):
    """Body of the process of bench_model_in_subprocess (logs appended to those of the parent)."""
    if log_file:
        from asr_benchmark.utils import setup_logging
        setup_logging(log_file)
    bench_model(config, input_manifest, output_folder, debug)


def bench_model_in_subprocess(config, input_manifest, output_folder, debug=False):
    """bench_model in a new process: the memory measured is that of this model only, not of the
    models loaded before it in the same process (their CUDA context and cached memory)."""
    import logging
    import multiprocessing
    log_file = next((h.baseFilename for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)), None)
    process = multiprocessing.get_context("spawn").Process(
        target=_bench_model_process, args=(config, input_manifest, output_folder, debug, log_file))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"The run of {output_folder} failed (exit code {process.exitcode}), see the log above")


# List values that are a setting, not a grid to expand (vllm_command: a command line, e.g. a
# `docker run` wrapped in `bash -c`)
NOT_EXPANDED = ("languages", "vllm_command")
# Keys of the precision of the backends. A list of precisions (e.g. precision: [float16,
# float32, int8]) gives one run per precision: the first one keeps the usual results folder,
# the others get the precision in their folder name (precision_tag, see Model.get_full_folder_name).
PRECISION_KEYS = ("precision", "dtype")


def make_configs(configs):
    main_config = {k: v for k, v in configs.items() if k != "benchmarks"}
    new_configs = []
    for config in configs["benchmarks"]:
        keys, values = zip(*config.items())
        for prod in product(*[v if isinstance(v, list) and k not in NOT_EXPANDED else [v] for k, v in zip(keys, values)]):
            new_config = main_config | dict(zip(keys, prod))
            for key in PRECISION_KEYS:
                if isinstance(config.get(key), list) and new_config[key] != config[key][0]:
                    new_config["precision_tag"] = new_config[key]
            new_configs.append(new_config)
    return new_configs


def launch_benchmark(
    configs,
    input_manifest,
    output_folder,
    compute_rtf=True,
    debug=False,
    skip_errors=False,
    save_predictions=False,
    save_alignments=False,
    compute_latency=False,
    input_audios_paths=""
):
    plot_monitoring = configs.pop("plot_monitoring", True)
    configs = make_configs(configs)
    progress_bar = tqdm(configs, desc="Backends and models...".ljust(45))
    logger.info(f"Starting benchmarking with {len(configs)} configurations")
    for config in progress_bar:
        # Read by get_model
        config['compute_rtf'] = config.get('compute_rtf', compute_rtf)
        try:
            model = get_model(config)
        except Exception as e:  # e.g. a backend that needs other package versions
            if not skip_errors:
                raise
            logger.error(f"while creating the model of {config.get('backend')} {config.get('model')}: {e}")
            logger.error("Skipping to next configuration")
            continue
        config['input_manifest'] = config.get('input_manifest', input_manifest)
        config['save_predictions'] = config.get('save_predictions', save_predictions)
        config['save_alignments'] = config.get('save_alignments', save_alignments)
        config['compute_latency'] = config.get('compute_latency', compute_latency)
        config['plot_monitoring'] = config.get('plot_monitoring', plot_monitoring)
        config['input_audios_paths'] = config.get('input_audios_paths', input_audios_paths)
        bench_id = model.get_full_folder_name()
        logger.info(
            f"Benching {bench_id} (progress {progress_bar.n}/{progress_bar.total})"
        )
        progress_bar.set_description(f"Using {bench_id}".ljust(45))
        config_output = Path(output_folder) / bench_id
        config_output.mkdir(parents=True, exist_ok=True)
        (config_output / "predictions").mkdir(parents=True, exist_ok=True)
        (config_output / "performances").mkdir(parents=True, exist_ok=True)
        try:
            start = time.time()
            if measures_memory(config):
                bench_model_in_subprocess(config, config["input_manifest"], str(config_output), debug)
            else:
                bench_model(
                    config, config["input_manifest"], str(config_output), debug
                )
            end = time.time()
            logger.info(f"Finished benching {bench_id} after {end-start:.0f}sec")
        except Exception as e:
            if skip_errors:
                end = time.time()
                logger.error(
                    f"while benching {bench_id} (failed after {start-end:.0f}sec):"
                )
                logger.error(f"{e}")
                if config.get("device", "cuda"):
                    import traceback
                    import torch

                    if debug or not isinstance(e, torch.cuda.OutOfMemoryError):
                        logger.info(traceback.format_exc())
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        with open(config_output / "error.log", "w") as f:
                            f.write(f"{e}")
                    torch.cuda.empty_cache()
                predictions_dir = config_output / "predictions"
                if len(list(predictions_dir.iterdir())) == 0 and not (config_output / "error.log").exists():
                    for folder in (predictions_dir, config_output / "performances", config_output / "wer", config_output):
                        if folder.exists():
                            folder.rmdir()
                    logger.error(f"Benched folder is empty, removing it")
                else:
                    logger.error(f"Benched folder is not empty")
                logger.error(f"Skipping to next configuration")
            else:
                raise e
