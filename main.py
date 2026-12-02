"""Run training, independent evaluation, benchmark, and evidence export."""
import argparse
import os
import sys
from pathlib import Path

import torch
from benchmark import benchmark_model
from evaluate import evaluate_model
from model import ImageClassifier, load_model
from train import train_model
from utils import hardware_information, make_loaders, seed_everything, setup_logging, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cpu-threads', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--allow-cpu', action='store_true', help='Allow real CPU-only run; not sufficient for CUDA submission')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=15)
    parser.add_argument('--smoke-test', action='store_true', help='Synthetic data; never use as assignment evidence')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.cpu_threads, args.repeats) < 1 or args.lr <= 0 or args.workers < 0 or args.warmup < 0:
        parser.error('Invalid training/benchmark parameters')
    args.results_dir = args.results_dir or Path('results/smoke' if args.smoke_test else 'results')
    args.model_path = args.model_path or Path('models/smoke_model.pth' if args.smoke_test else 'models/trained_model.pth')
    return args


def main():
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        sys.exit('CUDA is unavailable. Enable a GPU runtime and install CUDA-enabled PyTorch.')
    device = torch.device('cuda:0' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not (args.allow_cpu or args.smoke_test):
        sys.exit('No GPU selected. Enable CUDA, or use --allow-cpu for CPU-only development.')
    if args.smoke_test and (args.results_dir.resolve() == Path('results').resolve() or args.model_path.resolve() == Path('models/trained_model.pth').resolve()):
        sys.exit('Smoke test cannot write to the default real-run output paths.')
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    results = args.results_dir
    results.mkdir(parents=True, exist_ok=True)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    # Do not leave a previous successful summary behind if the new run fails.
    (results / 'results_summary.json').unlink(missing_ok=True)
    logger = setup_logging(results / 'execution_log.txt')
    try:
        info = hardware_information(device)
        write_json(results / 'hardware_information.json', info)
        (results / 'gpu_information.txt').write_text('\n'.join(f'{k}: {v}' for k, v in info.items()), encoding='utf-8')
        logger.info('Mode: %s | device: %s | GPU: %s', 'SYNTHETIC SMOKE TEST' if args.smoke_test else 'CIFAR-10', device, info.get('gpu_name', 'N/A'))
        if args.smoke_test:
            logger.warning('Synthetic data: results are not valid assignment evidence.')
        if device.type != 'cuda':
            logger.warning('CPU-only run: no GPU performance or CUDA evidence will be generated.')
        train_loader, val_loader, test_loader = make_loaders(args.data_dir, args.batch_size, args.workers, args.seed, device, args.smoke_test)
        logger.info('Dataset split: train=%d validation=%d test=%d', len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
        model = ImageClassifier().to(device)
        parameter_count = sum(p.numel() for p in model.parameters())
        logger.info('Trainable parameters: %d', parameter_count)
        training = train_model(model, train_loader, val_loader, device, args, results, args.model_path, logger)
        model, _ = load_model(args.model_path, device)
        evaluation = evaluate_model(model, test_loader, device, results, logger)
        benchmark = benchmark_model(model, device, results, logger, args.seed, args.warmup, args.repeats,
                                    batches=(1, 4) if args.smoke_test else (1, 32, 128, 256))
        status = 'SMOKE_TEST_ONLY' if args.smoke_test else ('CUDA_RUN_COMPLETED' if device.type == 'cuda' else 'CPU_ONLY_RUN')
        summary = {'status': status, 'dataset': 'synthetic_smoke' if args.smoke_test else 'CIFAR-10',
                   'device': str(device), 'gpu_name': info.get('gpu_name'), 'seed': args.seed,
                   'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.lr,
                   'training_images': len(train_loader.dataset), 'validation_images': len(val_loader.dataset),
                   'model_parameters': parameter_count, 'checkpoint': str(args.model_path),
                   **training, **evaluation, **benchmark}
        write_json(results / 'results_summary.json', summary)
        logger.info('Completed: %s | outputs: %s | model: %s', status, results, args.model_path)
    except Exception:
        logger.exception('Execution failed')
        raise


if __name__ == '__main__':
    main()
