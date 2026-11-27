# signal-desk-nlp
Text classifier for arXiv abstracts across 5 subject areas, comparing TF-IDF, BiLSTM and fine-tuned DistilBERT, with a stress test on 2020 abstracts and a Gradio demo
The Signal Desk: arXiv Abstract Classifier

NLP Capstone (Advanced Track), Epoch Zero Bootcamp.

A system that reads a raw arXiv abstract, sorts it into a subject area, and reports how well it holds up when the data changes. Three models (classical, LSTM, fine-tuned Transformer) are trained on the same split, compared with macro-F1, and then stress-tested on abstracts from a different year.

Live demo (Hugging Face Space): <ADD LINK>
Model on the Hugging Face Hub: <ADD LINK>
1. What I built
Step	What it does
Data collection	Scraped arXiv abstracts with the arxiv Python package, labelled by primary category
Cleaning and split	Removed duplicates, showed class distribution, stratified 70/15/15 split (seed 42)
Three models	A: TF-IDF + Logistic Regression, B: BiLSTM (PyTorch), C: fine-tuned DistilBERT
Stress test	Evaluated all three on a second set of 2020 abstracts (distribution shift)
Error analysis	10 misclassified examples from the best model, with a guess for each failure
Live demo	Gradio app returning the top 3 predicted classes with confidence
2. Data
Sources

All texts are paper abstracts from arXiv, collected through the official arXiv API (arxiv Python package). The label is the paper's primary category, taken from arXiv itself, so no manual annotation was needed. Only abstracts, titles and arXiv IDs were collected; no personal data.

Thank you to arXiv for use of its open access interoperability. arXiv API: https://info.arxiv.org/help/api/index.html

Classes (5)

cs.CL (computation and language), cs.CV (computer vision), cs.RO (robotics), stat.ML (machine learning, statistics), q-fin.ST (statistical finance).

Main dataset
About 3,000 abstracts collected, about 600 per class, newest papers first (2026).
Only papers whose primary category equals the class were kept (cross-listed papers were skipped). Abstracts under 40 words were dropped.
Duplicates were removed on the raw text.
Split (stratified, random_state=42): train 2,100 / validation 450 / test 450.

<ADD: class distribution table or the class_distribution.png image>

Shifted dataset (stress test)
<N> abstracts from 2020 (same 5 classes, spread across all four quarters, about 80 per class), collected with the same method and primary-category rule.
Any text that also appears in the train, validation or test sets was excluded.
File: shifted.csv.
3. Models
Model	Input	Details
A	NLTK-cleaned text (word_tokenize, stopword removal, WordNet lemmatization)	TF-IDF (1-2 grams, min_df=2) + Logistic Regression; C tuned on the validation set
B	Raw text, simple lowercase word tokenization	BiLSTM in PyTorch (embedding 128, hidden 128, dropout 0.4); early stopping on validation macro-F1
C	Raw text	Fine-tuned distilbert-base-uncased (4 epochs, lr 3e-5, max length 256); best epoch chosen on validation macro-F1

Why different inputs: the NLTK cleaning suits TF-IDF (bag of words), while the LSTM and the pretrained Transformer rely on word order and the original vocabulary. All three use the same rows and the same split, and all choices (C value, epochs, early stopping) were made on the validation set only. The test set was used once for the final comparison.

4. Results
Original test set (n = 450)
Model	Test macro-F1	Test accuracy
A: TF-IDF + LogReg	<X.XXXX>	<X.XXXX>
B: BiLSTM	<X.XXXX>	<X.XXXX>
C: DistilBERT	<X.XXXX>	<X.XXXX>
Stress test: original test vs shifted test (2020 abstracts)
Model	Original macro-F1	Shifted macro-F1	Drop (abs)	Drop (%)
A: TF-IDF + LogReg	<X.XXXX>	<X.XXXX>	<X.XXXX>	<X.X>
B: BiLSTM	<X.XXXX>	<X.XXXX>	<X.XXXX>	<X.X>
C: DistilBERT	<X.XXXX>	<X.XXXX>	<X.XXXX>	<X.X>

Which model dropped the most, and why (fill in from stress_results.csv and stress_per_class_f1.csv):

<Model> dropped the most, from <X> to <X> macro-F1 (<X>%).
<Reason that matches the data, e.g. which words or topics changed between 2020 and 2026.>
<Which class was hurt most on the shifted set, from the per-class table.>
<Why the least-affected model held up better.>
5. Error analysis

Ten misclassified test examples from the best model (DistilBERT), each with a one-line guess, are in the notebook and in error_analysis.csv.

Main pattern: 6 of the 10 errors were predicted as cs.CV. Many recent papers are multimodal (vision-language models, vision-language agents, visuomotor control) and sit between fields, so these errors mostly reflect overlapping classes. arXiv's primary category is chosen by the authors, so some "errors" are arguably reasonable predictions. A few examples (for instance GNSS signal acquisition, rice-price forecasting) fall outside the typical content of their class.

6. Live demo

Type an abstract (or any short text) into the Gradio app and get the top 3 predicted classes with confidence.

Space: <ADD LINK>
Model on the Hub: <ADD LINK>
7. How to run

Python 3.10+ and a GPU (Colab or Kaggle free tier is enough) are recommended for Model C.

bash
pip install pandas scikit-learn matplotlib nltk torch transformers joblib arxiv

Run the notebooks in this order, in the same folder:

scrape_arxiv.py collects the main dataset (arxiv_abstracts.csv). The result depends on when it is run, so the collected data is included in the repo for reproducibility.
Cleaned_data.ipynb removes duplicates, shows the class distribution, and creates train.csv, val.csv and test.csv.
train.ipynb trains models A, B and C and saves model_a.joblib, model_b.pt, best_model/, results.csv and preds_test.csv.
stress_test.py builds shifted.csv once (then reuses it) and evaluates all three models on the original and shifted test sets.
The error-analysis cells produce error_analysis.csv.

All random seeds are fixed (42).

8. Repository contents
README.md
scrape_arxiv.py
Cleaned_data.ipynb
train.ipynb
stress_test.py
arxiv_abstracts.csv, train.csv, val.csv, test.csv, shifted.csv
results.csv, stress_results.csv, stress_per_class_f1.csv, error_analysis.csv

The fine-tuned model (best_model/, about 250 MB) is hosted on the Hugging Face Hub instead of GitHub because of file-size limits.

9. Limitations
Labels are arXiv primary categories, which authors choose themselves and which overlap across fields.
The shifted set covers one different year (2020); it tests time shift, not a shift to a different source.
Results come from a single split and a single training run per model.
10. Sources and credits
arXiv API and the arxiv Python package: https://github.com/lukasschwab/arxiv.py
DistilBERT (distilbert-base-uncased) from Hugging Face: https://huggingface.co/distilbert-base-uncased
NLTK, scikit-learn, PyTorch, Hugging Face Transformers, Gradio
