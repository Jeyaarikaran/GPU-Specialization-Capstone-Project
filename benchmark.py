"""Fair FP32 inference benchmark with identical weights, inputs and batch sizes."""
import copy
import statistics
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(model, inputs, device, warmup, repeats):
    model.eval()
    for _ in range(warmup):
        model(inputs)
    synchronize(device)
    timings = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        model(inputs)
        synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings), float(np.percentile(timings, 95))


@torch.inference_mode()
def benchmark_model(model, device, results, logger, seed, warmup=5, repeats=15, batches=(1, 32, 128, 256)):
    cpu = torch.device('cpu')
    cpu_model = copy.deepcopy(model).to(cpu).float().eval()
    gpu_model = model.float().eval() if device.type == 'cuda' else None
    rows = []
    generator = torch.Generator().manual_seed(seed + 1)
    # Disable TF32 for this comparison. Training settings are not changed permanently.
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        for batch_size in batches:
            cpu_inputs = torch.randn(batch_size, 3, 32, 32, generator=generator)
            cpu_ms, cpu_p95 = measure(cpu_model, cpu_inputs, cpu, warmup, repeats)
            row = dict(batch_size=batch_size, cpu_median_ms=cpu_ms, cpu_p95_ms=cpu_p95,
                       cpu_images_per_second=batch_size * 1000 / cpu_ms, gpu_median_ms=None,
                       gpu_p95_ms=None, gpu_images_per_second=None, speedup=None,
                       max_abs_logit_difference=None, prediction_agreement_pct=None)
            if gpu_model is not None:
                gpu_inputs = cpu_inputs.to(device)
                gpu_ms, gpu_p95 = measure(gpu_model, gpu_inputs, device, warmup, repeats)
                cpu_logits = cpu_model(cpu_inputs)
                gpu_logits = gpu_model(gpu_inputs).cpu()
                row.update(gpu_median_ms=gpu_ms, gpu_p95_ms=gpu_p95,
                           gpu_images_per_second=batch_size*1000/gpu_ms, speedup=cpu_ms/gpu_ms,
                           max_abs_logit_difference=(cpu_logits-gpu_logits).abs().max().item(),
                           prediction_agreement_pct=100*(cpu_logits.argmax(1)==gpu_logits.argmax(1)).float().mean().item())
            rows.append(row)
            logger.info('Benchmark batch=%d CPU %.4fms | GPU %s | speedup %s', batch_size, cpu_ms,
                        'N/A' if row['gpu_median_ms'] is None else f"{row['gpu_median_ms']:.4f}ms",
                        'N/A' if row['speedup'] is None else f"{row['speedup']:.2f}x")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    df = pd.DataFrame(rows)
    df.to_csv(results / 'performance_comparison.csv', index=False)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 5))
    if gpu_model is not None:
        ax.bar(x - .18, df.cpu_median_ms, .36, label='CPU')
        ax.bar(x + .18, df.gpu_median_ms, .36, label='CUDA GPU')
    else:
        ax.bar(x, df.cpu_median_ms, .36, label='CPU only (GPU unavailable)')
    ax.set(xticks=x, xticklabels=df.batch_size, xlabel='Batch size', ylabel='Median latency (ms)',
           title='FP32 inference latency (lower is better)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / 'cpu_gpu_comparison.png', dpi=160)
    plt.close(fig)
    return {'gpu_benchmark_performed': gpu_model is not None, 'benchmark_warmup': warmup,
            'benchmark_repeats': repeats, 'benchmark_scope': 'FP32 forward pass, device-resident inputs; excludes transfers and loading',
            'benchmark_cpu_threads': torch.get_num_threads(), 'benchmarks': rows}
