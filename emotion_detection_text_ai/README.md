# Emotion Detection from Text Using AI

A Streamlit web application based on the uploaded project report's subject:
AI-based emotion detection from written text using NLP, preprocessing and classification.

## Features
- Single sentence/paragraph emotion analysis
- Seven grouped emotions: joy, sadness, anger, fear, surprise, disgust and neutral
- Confidence visualization
- Batch sentence analysis and CSV export
- Pre-trained Hugging Face transformer model

## Run locally
Use Python 3.10 or 3.11.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

Start the application:
```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

The first run downloads the model from Hugging Face and may take several minutes.
An internet connection is required for the initial model download.

## Model details
`SamLowe/roberta-base-go_emotions` is a multi-label emotion classifier. Its fine-grained
labels are grouped in this application into seven user-facing categories. The score
shown is a model score, not a calibrated probability of a person's actual emotional state.

## Suggested Antigravity workflow
1. Open this extracted folder in Antigravity.
2. Open the integrated terminal.
3. Create and activate a virtual environment.
4. Install `requirements.txt`.
5. Run `streamlit run app.py`.
6. Ask Antigravity to debug any environment-specific installation issue without changing
   the model or the seven emotion categories.

## Project structure
```
emotion_detection_text_ai/
├── app.py
├── requirements.txt
└── README.md
```

## Limitations
The current model is intended for English text. Sarcasm, cultural context, mixed emotions,
very long text and domain-specific language can affect results. This is an educational
prototype, not a mental-health diagnostic tool.
