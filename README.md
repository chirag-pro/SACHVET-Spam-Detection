# Spam and Scam Message Checker

A Streamlit app that checks whether a message from SMS, WhatsApp, Telegram or email looks like a scam or a
normal message, explains the warning signs and tells the person what to do next. Nothing the user pastes is
saved. Set your product name in one place: `APP_NAME` at the top of `app.py`.

## Model

| Item | Value |
|---|---|
| Older data | UCI SMS Spam Collection (5,572 messages, 5,169 after removing duplicates) |
| Modern data | 248 hand-written messages (`assets/modern_messages.csv`): bank / KYC, electricity and parcel scams, job and task scams, "Hi Mum" scams, investment groups, loan apps, plus genuine bank alerts, OTPs, delivery updates, appointments and chat, some in Hinglish |
| Features | Word (1-2 grams) and character (2-5 grams) TF-IDF |
| Algorithm | Logistic Regression, modern messages weighted x6 during training |
| Combined test accuracy | 98.6% (1,096 held-out messages) |
| Older SMS test accuracy | 98.8% (previous model: 98.2%) |
| Modern test accuracy | 95.2% on 62 held-out modern messages (previous model: 67.7%) |

The modern test set is small and was written by the project author, so treat those numbers as a guide, not a
guarantee. Real-world accuracy will be lower on scam styles the model has not seen. The app shows a third
"Not sure" result when the model is undecided, instead of forcing a yes or no.

## Project structure

```
app.py                      Streamlit app (loads model.pkl, never retrains, never stores input)
train.py                    Load both datasets, train, evaluate, save model and metrics
model.pkl                   Trained scikit-learn pipeline (Joblib)
requirements.txt
NOTICE.md  LICENSE
.streamlit/config.toml      Dark theme
assets/
    SMSSpamCollection.tsv   Raw UCI data (lets train.py run offline)
    modern_messages.csv     Modern examples. Add more rows here and retrain
    clean_dataset.csv       Combined, de-duplicated data shown on the Insights page
    metrics.json            Saved evaluation results used by the app
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain after adding examples to `assets/modern_messages.csv` (columns `label,message`, label is `spam` or `ham`):

```bash
python train.py
```

Use the same scikit-learn version for training and serving, since pickled models are version-sensitive.

## Settings (top of `app.py`)

- `APP_NAME`: your product name (browser tab and every page).
- `FEEDBACK_URL`: paste a Google Form link to show the "Share a comment" and "Report a wrong result" buttons.
  Leave it empty to hide them. Ask people not to paste the message itself into the form.

## The app

- **Home**: choose where the message came from, paste it, and get a result (likely fake, not sure, or looks normal),
  the warning signs found, and next steps for that channel (for example Block and Report on WhatsApp, Sanchar Saathi,
  the 1930 cyber crime helpline if money is lost).
- **Dataset Insights**: class balance, message length, top spam words and sample messages.
- **Model Performance**: accuracy, old-versus-new comparison on modern messages, confusion matrix and report.

Coming soon: a company and sender checker, and a dedicated job message scanner.

## Privacy

The app writes nothing to disk or a database and makes no outside requests with user text. The optional feedback
form is a separate link and receives only what the person types there.

## Deploy

Push the folder to GitHub and deploy on Streamlit Community Cloud with `app.py` as the main file.

## Limitations

A prediction is not proof. Scam styles change quickly, the modern data is small, and Hindi / Hinglish coverage is
limited. Some genuine bank alerts can still be marked "Not sure". Keep adding real examples (with personal details
removed) to `assets/modern_messages.csv` and retrain.

## Credits

Older data: Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection, UCI Machine Learning Repository (CC BY 4.0).
See `NOTICE.md`.
