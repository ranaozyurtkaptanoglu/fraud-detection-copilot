# Fraud Detection & Financial Wellness Copilot

Capstone project, Track C: transaction analytics, anomaly detection and an AI personal-finance agent on the PaySim mobile money dataset.

## What is inside

| File | Content |
|---|---|
| `Fraud_Copilot_EN.ipynb` | Full pipeline: data collection, cleaning, PostgreSQL, EDA, hypothesis tests, classical ML, autoencoder, AI agent, dashboard |
| `dashboard.png` | 300 DPI multi-panel summary |
| `agent_logs.json` | Agent transcript log: questions, tool calls, retrieved sources, answers, groundedness check |
| `docker-compose.yml` | PostgreSQL 16 database used by the notebook |
| `requirements.txt` | Python packages |
| `DFF.csv`, `VIXCLS.csv` | FRED daily federal funds rate and VIX (Feb-Mar 2016) |

## Data sources

| Source | Link | Accessed |
|---|---|---|
| PaySim synthetic mobile money transactions (6.36M rows, 31 days) | https://www.kaggle.com/datasets/ealaxi/paysim1 | 21 Dec 2026 |
| FRED DFF, effective federal funds rate | https://fred.stlouisfed.org/series/DFF | 21 Dec 2026 |
| FRED VIXCLS, CBOE volatility index | https://fred.stlouisfed.org/series/VIXCLS | 21 Dec 2026 |
| Wikipedia articles for the RAG knowledge base | https://en.wikipedia.org | at run time |

PaySim has no calendar dates (hour 1 to 744), so the 31 simulated days are mapped to March 2016 to attach macro context.

## Reproduce

1. Download `PS_20174392719_1491204439457_log.csv` from Kaggle into this folder.
2. Start the database:
   ```
   docker compose up -d
   ```
3. Install packages:
   ```
   pip install -r requirements.txt
   ```
4. Put your OpenRouter key in a `.env` file (`OPENROUTER_API_KEY=...`) and update the `load_dotenv` path in the agent section.
5. Run the notebook top to bottom.

## Main results

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random Forest (SMOTE) | 0.989 | 1.000 | 0.994 | 1.000 |
| Gradient Boosting (SMOTE) | 0.861 | 1.000 | 0.926 | 0.996 |
| Logistic Regression (SMOTE) | 0.055 | 0.839 | 0.104 | 0.591 |
| Autoencoder, MinMax, 14 features (unsupervised) | 0.063 | 0.069 | 0.066 | 0.042 |
| Autoencoder, StandardScaler, 9 balance features (unsupervised) | 0.439 | 0.414 | 0.426 | 0.414 |

- Fraud appears only in TRANSFER and CASH_OUT transactions; 98% of fraud cases empty the sender's account.
- The existing rule (`isFlaggedFraud`) catches 16 of 8,213 fraud cases.
- A cost-based threshold (missed fraud = lost amount, false alarm = 1,000 units) selects 0.30.
- The unexplained balance difference of the sender is the strongest feature; macro variables add nothing in a 31-day simulation.
- Results are far better than what real banking data would allow, because PaySim fraud leaves clear balance traces.

## AI agent

Tool-calling agent (OpenRouter, OpenAI-compatible API) with four tools: recent transactions, fraud risk score with reasons, spending breakdown, and opening a case with the fraud team. A ChromaDB knowledge base built from Wikipedia articles (credit card fraud, phishing, chargeback, identity theft, money mule and others) provides general guidance. The agent keeps conversation memory across turns, asks clarifying questions when the customer or transaction is unclear, and every number in its answers is checked against tool outputs.

In 5 logged conversations (7 turns) the agent picked the right tools every time, kept context across turns, asked for the customer ID when it was missing, and escalated the disputed transaction to the fraud team. 81 of the 89 numbers in its answers (91%) match tool outputs exactly; the exceptions were one sum the model computed itself (off by 1 unit) and an unsupported phone number. See the notebook for the full evaluation.
