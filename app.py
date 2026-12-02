"""Streamlit dashboard for trained CIFAR-10 checkpoint and execution reports."""
import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
from torchvision import transforms
from model import load_model

st.set_page_config(page_title='CUDA Vision | Capstone', page_icon='🖼️', layout='wide')
st.title('CUDA Vision — Image Classification')
st.caption('CIFAR-10 CNN | PyTorch & CUDA | Performance dashboard')
model_path = Path(os.environ.get('CAPSTONE_MODEL', 'models/trained_model.pth'))
results = Path(os.environ.get('CAPSTONE_RESULTS', 'results'))
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
st.sidebar.metric('Inference device', torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
if not model_path.is_file():
    st.error('Model checkpoint missing. Run main.py first.')
    st.stop()


@st.cache_resource
def cached_model(path, modified, selected_device):
    return load_model(path, torch.device(selected_device))


model, checkpoint = cached_model(str(model_path), model_path.stat().st_mtime_ns, str(device))
if checkpoint.get('dataset') != 'CIFAR-10':
    st.warning('This checkpoint was not trained on CIFAR-10. Predictions are not meaningful.')
classes = checkpoint['classes']
summary_path = results / 'results_summary.json'
summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
if summary:
    st.caption(f"Training run status: {summary['status']} | Training device: {summary['device']}")
    cols = st.columns(3)
    cols[0].metric('Test accuracy', f"{summary['test_accuracy_pct']:.2f}%")
    cols[1].metric('Macro F1', f"{summary['macro_f1']:.4f}")
    cols[2].metric('Best epoch', summary['best_epoch'])

prediction_tab, report_tab = st.tabs(['Image prediction', 'Training & benchmark reports'])
with prediction_tab:
    st.info('The model recognizes only the 10 CIFAR-10 categories. Softmax scores are not calibrated probabilities of correctness; unrelated images may be misclassified.')
    uploaded = st.file_uploader('Upload an image', type=['png', 'jpg', 'jpeg', 'webp'])
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert('RGB')
            if image.width * image.height > 25_000_000:
                raise ValueError('Image exceeds 25 megapixels')
            transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(),
                                            transforms.Normalize(checkpoint['mean'], checkpoint['std'])])
            left, right = st.columns(2)
            left.image(image, caption='Uploaded image', width=300)
            with torch.inference_mode():
                scores = model(transform(image).unsqueeze(0).to(device)).softmax(dim=1)[0].cpu()
            idx = int(scores.argmax())
            right.subheader(f'Prediction: {classes[idx].title()}')
            right.metric('Softmax score', f'{scores[idx].item():.2%}')
            data = pd.DataFrame({'class': classes, 'score': scores.numpy()}).set_index('class')
            st.bar_chart(data.sort_values('score', ascending=False))
        except (OSError, ValueError) as exc:
            st.error(f'Could not process image: {exc}')
with report_tab:
    if not summary:
        st.info('No complete run summary found. Run main.py to generate reports.')
    else:
        for names in [('training_accuracy.png', 'training_loss.png'), ('confusion_matrix.png', 'cpu_gpu_comparison.png')]:
            for col, name in zip(st.columns(2), names):
                if (results / name).is_file():
                    col.image(str(results / name), caption=name.replace('_', ' ').replace('.png', '').title())
        for name in ['performance_comparison.csv', 'classification_report.csv']:
            if (results / name).is_file():
                st.subheader(name.replace('_', ' ').replace('.csv', '').title())
                st.dataframe(pd.read_csv(results / name), use_container_width=True)
        if (results / 'sample_predictions.png').is_file():
            st.image(str(results / 'sample_predictions.png'), caption='Test predictions')
