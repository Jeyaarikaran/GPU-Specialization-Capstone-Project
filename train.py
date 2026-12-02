"""GPU training with AMP and validation-based checkpoint selection."""
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from utils import CLASSES, MEAN, STD


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    synchronize(device)
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(inputs)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach().item() * labels.size(0)
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    synchronize(device)
    elapsed = time.perf_counter() - started
    return total_loss / count, 100.0 * correct / count, elapsed


def train_model(model, train_loader, val_loader, device, args, results, model_path, logger):
    amp = device.type == 'cuda' and not args.no_amp
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best_accuracy = -1.0
    best_epoch = 0
    history = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    logger.info('Training device=%s | AMP=%s | epochs=%d', device, amp, args.epochs)
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc, train_sec = run_epoch(model, train_loader, device, criterion, optimizer, scaler, amp)
        val_loss, val_acc, val_sec = run_epoch(model, val_loader, device, criterion, amp=amp)
        scheduler.step()
        history.append(dict(epoch=epoch, learning_rate=lr, train_loss=train_loss,
                            train_accuracy_pct=train_acc, val_loss=val_loss,
                            val_accuracy_pct=val_acc, train_seconds=train_sec,
                            val_seconds=val_sec, train_images_per_second=len(train_loader.dataset)/train_sec))
        logger.info('Epoch %02d/%02d | train loss %.4f acc %.2f%% | val loss %.4f acc %.2f%% | train %.2fs',
                    epoch, args.epochs, train_loss, train_acc, val_loss, val_acc, train_sec)
        if val_acc > best_accuracy:
            best_accuracy, best_epoch = val_acc, epoch
            torch.save({'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'classes': CLASSES, 'mean': list(MEAN), 'std': list(STD),
                        'epoch': epoch, 'validation_accuracy_pct': val_acc,
                        'dataset': 'synthetic_smoke' if args.smoke_test else 'CIFAR-10'}, model_path)
        pd.DataFrame(history).to_csv(results / 'training_history.csv', index=False)
    df = pd.DataFrame(history)
    for metric, ylabel in [('accuracy_pct', 'Accuracy (%)'), ('loss', 'Cross-entropy loss')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(df.epoch, df[f'train_{metric}'], 'o-', label='Training')
        ax.plot(df.epoch, df[f'val_{metric}'], 's-', label='Validation')
        ax.set(xlabel='Epoch', ylabel=ylabel, title=f'Training and validation {ylabel.lower()}')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(results / ('training_accuracy.png' if metric == 'accuracy_pct' else 'training_loss.png'), dpi=160)
        plt.close(fig)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == 'cuda' else None
    return {'best_epoch': best_epoch, 'best_validation_accuracy_pct': best_accuracy,
            'total_training_seconds': float(df.train_seconds.sum()),
            'training_peak_gpu_allocated_mib': peak, 'mixed_precision': amp}
