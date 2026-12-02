"""Evaluate the selected checkpoint on the independent test set."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from utils import CLASSES, MEAN, STD


@torch.inference_mode()
def evaluate_model(model, loader, device, results, logger):
    model.eval()
    labels_all, predictions_all, confidences = [], [], []
    sample_images = []
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        probabilities = logits.softmax(dim=1)
        confidence, predictions = probabilities.max(dim=1)
        labels_all.extend(labels.tolist())
        predictions_all.extend(predictions.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
        if len(sample_images) < 16:
            sample_images.extend(images[:16-len(sample_images)].cpu().numpy())
    report = classification_report(labels_all, predictions_all, labels=list(range(10)),
                                   target_names=CLASSES, zero_division=0, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(results / 'classification_report.csv', index_label='class_or_metric')
    pd.DataFrame({'test_index': range(len(labels_all)),
                  'actual': [CLASSES[i] for i in labels_all],
                  'predicted': [CLASSES[i] for i in predictions_all],
                  'confidence': confidences}).to_csv(results / 'test_predictions.csv', index=False)
    matrix = confusion_matrix(labels_all, predictions_all, labels=list(range(10)))
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(results / 'confusion_matrix.csv', index_label='actual')
    fig, ax = plt.subplots(figsize=(9, 8))
    img = ax.imshow(matrix, cmap='Blues')
    fig.colorbar(img, ax=ax)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted class', ylabel='Actual class', title='Test confusion matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    threshold = matrix.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if matrix[i, j] > threshold else 'black')
    fig.tight_layout()
    fig.savefig(results / 'confusion_matrix.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 4, figsize=(11, 10))
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i >= len(sample_images):
            continue
        image = np.clip(sample_images[i] * np.array(STD)[:, None, None] + np.array(MEAN)[:, None, None], 0, 1)
        ax.imshow(image.transpose(1, 2, 0))
        ax.set_title(f'True: {CLASSES[labels_all[i]]}\nPred: {CLASSES[predictions_all[i]]} ({confidences[i]:.0%})',
                     fontsize=9, color='green' if labels_all[i] == predictions_all[i] else 'red')
    fig.tight_layout()
    fig.savefig(results / 'sample_predictions.png', dpi=160)
    plt.close(fig)
    accuracy = 100 * accuracy_score(labels_all, predictions_all)
    logger.info('Test accuracy %.2f%% | macro F1 %.4f | samples %d', accuracy, report['macro avg']['f1-score'], len(labels_all))
    return {'test_accuracy_pct': float(accuracy), 'macro_precision': report['macro avg']['precision'],
            'macro_recall': report['macro avg']['recall'], 'macro_f1': report['macro avg']['f1-score'],
            'test_images': len(labels_all)}
