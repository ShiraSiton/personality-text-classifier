# Personality Text Classifier

A Natural Language Processing (NLP) project that uses a fine-tuned DistilBERT model to classify short text into one of four creative categories: **Scientist, Artist, Adventurer,** or **Dreamer**.

The project demonstrates a complete machine learning workflow, from dataset preparation and model fine-tuning to prediction and deployment through an interactive Streamlit application.

## Features

- Text classification into four categories.
- Fine-tuned DistilBERT transformer model.
- Confidence score for each prediction.
- Interactive web interface built with Streamlit.
- Separate training and prediction scripts.

## Application Demo

Here is a preview of the interactive Streamlit application:

![Personality Classifier App](images/app-demo.png)

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas & NumPy
- Scikit-learn
- Streamlit

## Model & Training

The model is based on `distilbert-base-uncased` and fine-tuned on a custom dataset containing 400 text examples across four categories.

The training process includes:
- Data preparation and label mapping.
- Tokenization using a DistilBERT tokenizer.
- Training and validation.
- Evaluation using Accuracy and Weighted F1-score.

The best validation accuracy achieved during the training run was **95%**.

## Project Structure

```text
personality-text-classifier/
├── data/
├── images/
├── personality_classifier.ipynb
├── train.py
├── predict.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/ShiraSiton/personality-text-classifier.git
cd personality-text-classifier
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

This step generates the trained model files in the `personality_model/` directory.

### 5. Run the application

```bash
streamlit run app.py
```

## Limitations

- The dataset is relatively small and synthetically created.
- The model's predictions may not generalize well to all types of text.
- Confidence scores represent the model's output and are not calibrated probabilities.
- This project is an experimental text-classification demonstration, not a scientific personality assessment.

---

**Created as a hands-on project to explore Natural Language Processing and transformer-based text classification.**