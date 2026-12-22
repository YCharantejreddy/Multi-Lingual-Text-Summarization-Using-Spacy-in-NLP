# Multilingual extractive summarization

A Flask application that ranks sentences by word frequency and returns a shorter version of the source text. The selected sentences come directly from the input, so you can trace each one back to the document.

[Research publications](./Research%20Publications/) · [Project report](./Project%20Report/) · [Example gallery](./Outputs/) · [Implementation](./final.py)

| Enter text and select a language | Compare the summary with the original |
| --- | --- |
| ![Input form](./Outputs/index.png) | ![Summary output](./Outputs/output1.png) |

## How a request moves through the application

```mermaid
flowchart LR
  A[Flask form] --> B[spaCy language pipeline]
  B --> C[Score sentences by word frequency]
  C --> D[Select top sentences]
  D --> E[Render summary and ROUGE scores]
```

The application targets 30% of the sentence count, rounded down. A ten-sentence passage gives a target of three sentences. Inputs with fewer than four sentences can produce an empty selection.

## Run locally

From the repository root on macOS or Linux, try English first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python final.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open the local URL printed by Flask. The entry point enables debug mode, so keep it local.

For additional languages, run `python -m spacy download MODEL` with the corresponding model name.

| Language selection | Model |
| --- | --- |
| Hindi, Kannada, Malayalam | xx_ent_wiki_sm |
| French, German | fr_core_news_sm, de_core_news_sm |
| Chinese, Korean | zh_core_web_sm, ko_core_news_sm |

## Check the result

Use a paragraph with ten sentences and one recurring topic. Check whether the chosen sentences preserve the main point and whether pronouns still have clear references. Compare with the [test examples](./Outputs/testcases1.png).

The app compares the summary with the original document using ROUGE. That measures lexical overlap with the source. It cannot establish factual accuracy or agreement with an independent human summary.
