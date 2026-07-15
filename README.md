# Emotion Detection & Personalized Learning Support Engine 🎓

An AI-powered, emotion-aware study companion designed to detect student learning emotions from natural language queries and generate dynamically tailored educational support using deep learning classification (PyTorch BiLSTM & BERT) and Google Gemini.

---

## 🌟 Key Features

* **Multi-Emotion Sequence Tracking**: Detects five critical student learning emotions in real-time:
  - **Confused** 💡 (Needs structural breakdown, clear analogies)
  - **Frustrated** 🧘 (Needs empathy, simplification, checkpoint steps)
  - **Curious** 🚀 (Needs deep-dives, architectural facts, advanced challenges)
  - **Confident** ⚡ (Needs edge cases, testing suites, masterclass concepts)
  - **Bored** 🎮 (Needs real-world application, gamification, project examples)
* **Custom PyTorch Deep Learning**: Modular PyTorch neural network architectures:
  - **BiLSTM Classifier**: A fast, lightweight bidirectional LSTM network with custom embeddings and early stopping.
  - **BERT Classifier**: A sequence classification wrapper fine-tuning pre-trained `bert-base-uncased` Transformers.
  - **Robust Offline Fallback**: Features a socket-based network validator that instantly activates local fallback classifiers and tokenizers when Hugging Face Hub is unreachable.
* **Empathetic AI Guidance**: Tailored prompts sending the inquiry, emotion label, and confidence score to Google Gemini API (supporting `gemini-1.5-flash`) for structural tutoring response generations.
* **Interactive History Logs**: Wires all submissions, model choices, confidence scores, and tutor responses to `data/logs/history.csv`. Contains full search, select, markdown review, clear, and CSV download capabilities.
* **Interactive Analytics Dashboard**: Live Plotly distribution donut charts, study time mappings, emotion timelines over time, model usage statistics, and classification confidence distributions.
* **Streamlit Cloud Ready**: Clean paths and robust dependencies optimized for seamless deployment.

---

## 📂 Project Structure

```text
Emotion-Learning-Support/
├── app/
│   ├── __init__.py           # Package initializer & metadata
│   ├── config.py             # dotenv loader, path builder, directory auto-creator
│   ├── ui.py                 # Custom HSL-aligned CSS, headers, footers & cards
│   ├── predictor.py          # Sequence loader and inference executor
│   ├── gemini_engine.py      # Google Gemini API connector & mock fallbacks
│   ├── analytics.py          # Plotly plots compiler & history.csv logs parser
│   ├── logger.py             # Rotating file logging framework (data/logs/app.log)
│   └── utils.py              # Cleaning, tokenizers, and CSV logging helpers
├── models/
│   ├── bilstm_model.py       # PyTorch BiLSTM sequence classifier
│   ├── bert_model.py         # FallbackTokenizer & FallbackBERTClassifier logic
│   ├── train_bilstm.py       # Custom PyTorch DataLoader & BiLSTM training loop
│   ├── train_bert.py         # Transformer fine-tuning and PyTorch training routines
│   ├── evaluate_models.py    # Metric compiler (Accuracy, F1, Loss plots generator)
│   └── saved_models/         # Checks and model weights folder
├── data/
│   ├── dataset/              # Split sets (train.csv, val.csv, test.csv)
│   ├── processed/            # Tokenized sequence saves
│   └── logs/                 # Active system app.log and history.csv files
├── assets/                   # Evaluation plots (confusion_matrix.png, curves)
├── streamlit_app.py          # Premium Streamlit user portal dashboard
├── requirements.txt          # Complete project dependencies
├── README.md                 # Production readme documentation
├── .env.example              # Environment variables template file
└── .gitignore                # Version control ignore lists
```

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.11+ is recommended.
- A virtual environment tool (`venv` or `conda`).

### 2. Clone and Initialize
Navigate to the project root:
```bash
cd C:/Users/user/.gemini/antigravity/scratch/Emotion-Learning-Support/
```

### 3. Install Dependencies
Initialize your virtual environment and install the required modules:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 4. Configuration
Create a `.env` file from the template:
```bash
cp .env.example .env
```
Open `.env` and fill in your Google Gemini API key:
```env
GEMINI_API_KEY=AIzaSy...
```

---

## 🚀 How to Run the Pipelines

### 1. Synthesize and Prepare Dataset
```bash
$env:PYTHONPATH="."; & venv\Scripts\python data/download_dataset.py
```
This downloads/synthesizes balanced dataset splits in `data/dataset/`.

### 2. Train Models
```bash
# Train PyTorch BiLSTM model
$env:PYTHONPATH="."; & venv\Scripts\python models/train_bilstm.py --epochs 30 --batch_size 16

# Train BERT Transformer (uses OFFLINE_MODE="1" fallback checks if offline)
$env:OFFLINE_MODE="1"; $env:PYTHONPATH="."; & venv\Scripts\python models/train_bert.py --epochs 3 --batch_size 32
```

### 3. Evaluate Models
```bash
$env:OFFLINE_MODE="1"; $env:PYTHONPATH="."; & venv\Scripts\python models/evaluate_models.py
```
Produces metrics table, curves, and confusion matrices inside `assets/`.

### 4. Run Streamlit Portal
```bash
streamlit run streamlit_app.py
```

---

## ☁️ Deployment to Streamlit Cloud

To host this application in Streamlit Cloud:
1. Push this folder to a GitHub repository.
2. Log in to [share.streamlit.io](https://share.streamlit.io/).
3. Deploy the repository pointing to `streamlit_app.py`.
4. In **Advanced Settings**, add the API Key as a secret:
   ```toml
   GEMINI_API_KEY = "your-api-key-here"
   ```

---

## 📸 Screenshots Placeholders
- **Dashboard Home**: Introduces platform capabilities and neural structures.
- **Emotion Detector & Tutor**: Text input, plotly distribution charts, and glassmorphic markdown study cards.
- **Engagement Analytics**: Cumulative emotion trends over time, word clouds, confidence score histograms, and model usage charts.
- **Interaction History Database**: Logs explorer showing selected past plan details and clearing/downloading buttons.

---

## 🔮 Future Scope
1. **Interactive Chat Integration**: Upgrade the interface to a multi-turn chat format using Streamlit's `st.chat_message` widgets.
2. **Cognitive Knowledge Graph Mapping**: Bind study inquiries to database topics and draw visual concept dependency graphs.
3. **Multi-Modal Support**: Expand input capabilities to audio files (student explaining struggles aloud) and image screenshots of source code compile errors.
