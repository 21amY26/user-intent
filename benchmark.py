from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os
import csv
import time
import json
import threading
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

try:
    import psutil
except ImportError:
    psutil = None


'''*************************************************************************************************************'''
# These models are intent classifiers over the 150-class CLINC150 ("clinc_oos") label space.
# Each example is (utterance, true_intent). The true_intent strings must exist in the model's
# label2id mapping (see each model's config.json).
def load_test_data(path="test_data.csv"):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        # skipinitialspace handles the space after the comma in `"text", "intent"`
        reader = csv.reader(f, skipinitialspace=True)
        next(reader, None)  # skip the header row
        for row in reader:
            if len(row) < 2:
                continue
            text = row[0].strip().strip('"').strip("'").strip()
            intent = row[1].strip().strip('"').strip("'").strip()
            if text and intent:
                rows.append((text, intent))
    return rows


test_data = load_test_data()

# Thread counts to sweep for edge-style CPU constraints.
THREAD_COUNTS = (1, 2, 4)
# Sequence lengths to profile latency-vs-length scaling.
SEQ_LENGTHS = (8, 32, 64, 128)
# Baseline process memory captured before any model is loaded.
BASELINE_RSS_MB = (psutil.Process().memory_info().rss / (1024 ** 2)) if psutil else None


'''----------------------------------------- measurement helpers -----------------------------------------'''
def summarize_latencies(times_ms):
    '''Turn a list of per-run latencies (ms) into a percentile summary.'''
    arr = np.array(times_ms, dtype=float)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
    }


def time_runs(run_fn, warmup, iters):
    '''Warm up, then time `iters` calls to run_fn individually (ms each).'''
    for _ in range(warmup):
        run_fn()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        run_fn()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    return times


def measure_peak_rss_mb(run_fn, iters=30):
    '''Sample process RSS in a background thread while running inference.'''
    if psutil is None:
        for _ in range(iters):
            run_fn()
        return None

    process = psutil.Process()
    peak = process.memory_info().rss
    stop = False

    def sampler():
        nonlocal peak
        while not stop:
            rss = process.memory_info().rss
            if rss > peak:
                peak = rss
            time.sleep(0.005)

    t = threading.Thread(target=sampler)
    t.start()
    try:
        for _ in range(iters):
            run_fn()
    finally:
        stop = True
        t.join()
    return peak / (1024 ** 2)


def make_inputs_of_length(tokenizer, length):
    '''Build a batch-1 input padded/truncated to exactly `length` tokens.'''
    text = "word " * (length * 2)
    return tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=length,
    )


'''----------------------------------------- model + inference -----------------------------------------'''
def load_model(model_name):
    '''Loads tokenizer + model and reports cold-start load time (seconds).'''
    model_path = f"./models/{model_name}"

    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    load_time_s = time.perf_counter() - start

    model.eval()
    return model, model_path, tokenizer, load_time_s


def id_to_label(model, pred_id):
    # config.id2label keys can be ints or strings depending on how the config was loaded.
    id2label = model.config.id2label
    if pred_id in id2label:
        return id2label[pred_id]
    return id2label[str(pred_id)]


def predict_intent(model, tokenizer, text):
    '''
    End-to-end single-utterance prediction: tokenize -> forward -> argmax ->
    convert predicted class id to its human-readable intent via id2label.
    '''
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_id = logits.argmax(-1).item()
    return id_to_label(model, pred_id)


def evaluate(model, tokenizer):
    '''Run the full intent test set and return preds, labels, and per-utterance rows.'''
    preds = []
    labels = []
    predictions = []
    for text, true_intent in test_data:
        predicted_intent = predict_intent(model, tokenizer, text)
        preds.append(predicted_intent)
        labels.append(true_intent)
        predictions.append({
            "text": text,
            "true_intent": true_intent,
            "predicted_intent": predicted_intent,
            "correct": predicted_intent == true_intent,
        })
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return accuracy, macro_f1, predictions


'''----------------------------------------- metric blocks -----------------------------------------'''
def static_metrics(model, model_path):
    '''Disk size and parameter count (storage/compute footprint).'''
    def get_model_size_mb(path):
        total = 0
        for root, _, files in os.walk(path):
            for f in files:
                total += os.path.getsize(os.path.join(root, f))
        return total / (1024 ** 2)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return get_model_size_mb(model_path), params_m


def cold_start_metrics(model, tokenizer, load_time_s):
    '''Model load time + first (un-warmed) inference latency.'''
    inputs = tokenizer(
        "i need to book a flight",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    start = time.perf_counter()
    with torch.no_grad():
        model(**inputs)
    first_inference_ms = (time.perf_counter() - start) * 1000
    return {
        "model_load_s": load_time_s,
        "first_inference_ms": first_inference_ms,
    }


def forward_latency(model, tokenizer, warmup=10, iters=100):
    '''Pure PyTorch forward-pass latency at the default thread count.'''
    inputs = tokenizer(
        "i will not be able to make it to the airport on time.",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    def run():
        with torch.no_grad():
            model(**inputs)

    return summarize_latencies(time_runs(run, warmup, iters))


def end_to_end_latency(model, tokenizer, warmup=5, iters=50):
    '''Full request path: tokenize + forward + argmax + id2label.'''
    text = "what is the weather going to be like today"

    def run():
        predict_intent(model, tokenizer, text)

    return summarize_latencies(time_runs(run, warmup, iters))


def latency_by_threads(model, tokenizer, warmup=5, iters=30):
    '''Forward latency under constrained CPU thread counts (edge-style).'''
    inputs = tokenizer(
        "i will not be able to make it to the airport on time.",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    def run():
        with torch.no_grad():
            model(**inputs)

    results = {}
    original = torch.get_num_threads()
    try:
        for n in THREAD_COUNTS:
            torch.set_num_threads(n)
            results[f"{n}_threads"] = summarize_latencies(time_runs(run, warmup, iters))
    finally:
        torch.set_num_threads(original)
    return results


def latency_vs_seqlen(model, tokenizer, warmup=3, iters=20):
    '''How forward latency scales with input sequence length.'''
    results = {}
    for length in SEQ_LENGTHS:
        inputs = make_inputs_of_length(tokenizer, length)

        def run(inputs=inputs):
            with torch.no_grad():
                model(**inputs)

        times = time_runs(run, warmup, iters)
        arr = np.array(times, dtype=float)
        results[str(length)] = {
            "mean_ms": float(arr.mean()),
            "p95_ms": float(np.percentile(arr, 95)),
        }
    return results


def memory_metrics(model, tokenizer, iters=30):
    '''Peak process RSS during a burst of inference (binding edge constraint).'''
    inputs = tokenizer(
        "i will not be able to make it to the airport on time.",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    def run():
        with torch.no_grad():
            model(**inputs)

    peak = measure_peak_rss_mb(run, iters=iters)
    return {
        "baseline_rss_mb": BASELINE_RSS_MB,
        "peak_rss_mb": peak,
        "available": psutil is not None,
    }


def estimate_int8_size_mb(fp32_model):
    '''
    Estimate the on-disk size after dynamic INT8 quantization without serializing
    (serializing trips a transformers lazy-import of torchvision). Linear weights
    drop to 1 byte (int8) + a small per-output-row fp32 scale; everything else
    (embeddings, biases, LayerNorm, etc.) stays fp32.
    '''
    total_bytes = 0
    for module in fp32_model.modules():
        if isinstance(module, torch.nn.Linear):
            total_bytes += module.weight.numel() * 1            # int8 weights
            total_bytes += module.weight.shape[0] * 4           # per-row fp32 scale
            if module.bias is not None:
                total_bytes += module.bias.numel() * 4          # bias stays fp32
        else:
            # count only params/buffers owned directly by this module (no recursion)
            for p in module.parameters(recurse=False):
                total_bytes += p.numel() * p.element_size()
            for b in module.buffers(recurse=False):
                total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024 ** 2)


def quantized_metrics(model, tokenizer):
    '''INT8 dynamic quantization: size, end-to-end latency, and accuracy impact.'''
    try:
        # quantize_dynamic deep-copies by default, so `model` stays fp32.
        qmodel = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    except Exception as exc:  # some architectures may not quantize cleanly
        return {"available": False, "error": str(exc)}

    qmodel.eval()

    size_mb = estimate_int8_size_mb(model)
    latency = end_to_end_latency(qmodel, tokenizer)
    accuracy, macro_f1, _ = evaluate(qmodel, tokenizer)

    return {
        "available": True,
        "size_mb_estimated": size_mb,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "latency_end_to_end": latency,
    }


def throughput(model, tokenizer, runs=50):
    inputs = tokenizer(
        ["hello"],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    with torch.no_grad():
        start = time.perf_counter()
        for _ in range(runs):
            model(**inputs)
        end = time.perf_counter()
    return runs / (end - start)


def metrics(model_name, model, model_path, tokenizer, load_time_s):
    size_mb, params_m = static_metrics(model, model_path)
    accuracy, macro_f1, predictions = evaluate(model, tokenizer)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "param_count_M": params_m,
        "size_mb": size_mb,
        "cold_start": cold_start_metrics(model, tokenizer, load_time_s),
        "memory": memory_metrics(model, tokenizer),
        "latency_forward_cpu": forward_latency(model, tokenizer),
        "latency_end_to_end": end_to_end_latency(model, tokenizer),
        "latency_by_threads": latency_by_threads(model, tokenizer),
        "latency_vs_seqlen": latency_vs_seqlen(model, tokenizer),
        "throughput_samples_sec": throughput(model, tokenizer),
        "quantized_int8": quantized_metrics(model, tokenizer),
        "predictions": predictions,
    }


def main():
    models = [
        'minilm',
        'distilbert',
        'modernbert',
    ]

    if psutil is None:
        print("NOTE: psutil not installed -> memory metrics will be null. "
              "Install with: pip install psutil")

    all_results = []
    for name in models:
        model, model_path, tokenizer, load_time_s = load_model(name)
        result = metrics(name, model, model_path, tokenizer, load_time_s)
        all_results.append(result)

        fwd = result["latency_forward_cpu"]
        t1 = result["latency_by_threads"]["1_threads"]
        print(
            f"Model {name}: "
            f"acc={result['accuracy']:.3f}, f1={result['macro_f1']:.3f}, "
            f"fwd_p95={fwd['p95_ms']:.1f}ms, "
            f"1thread_p95={t1['p95_ms']:.1f}ms, "
            f"peak_rss={result['memory']['peak_rss_mb']}"
        )

    with open("metrics.json", "w+") as f:
        json.dump(all_results, f, indent=4)
    print("All metrics saved to metrics.json")


if __name__ == "__main__":
    main()
