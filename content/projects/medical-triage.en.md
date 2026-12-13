---
slug: medical-triage
lang: en
title: Emergency triage assistant with a fine-tuned LLM
short_title: "ER triage, fine-tuned LLM"
domain: llm-rag-agents
order: 4
status: done
context: A hospital
one_liner: "A healthcare worker describes a patient in a few lines, and a small language model fine-tuned for the task proposes a priority level on the emergency triage scale, with its reasoning."
summary: "I fine-tuned an open-source model with 1.7 billion parameters (Qwen3-1.7B-Base) in two stages, supervised fine-tuning with LoRA then preference alignment (DPO), on public medical corpora in French and English that I de-identified. The model is served by vLLM behind a FastAPI API that filters incoming text, applies a safety rule taken from the FRENCH triage scale and logs every answer."
demo:
  kind: static
  cta: "See triaged cases"
  what_you_see:
    - "Ten clinical cases, fictional or taken from public medical exams, and the model's real answer: level, FRENCH triage level, reasoning, next steps"
    - "The same case before and after DPO, the model's last training step: on three cases, it raises the level"
    - "The safety rule that raises the level when a serious criterion is written in the case, and the filter that turns away an off-topic question"
metrics:
  - value: "90.7%"
    label: "Maximum-urgency cases recognized"
    plain: "On 97 clinical cases never seen in training, the model puts 39 of the 43 maximum-urgency cases at the right level. The threshold, set before training, was 90%; after supervised fine-tuning alone, the model was at 74.4%."
    source: "sources/medical-triage/notebooks/06_evaluation.ipynb (cell 14, metrics table: triage_rappel_maximale, sft and dpo columns)"
  - value: "0"
    label: "Maximum urgency rated \"deferred\""
    plain: "None of the 43 maximum-urgency test cases, and none of the 30 trap cases written from the serious criteria of the FRENCH scale, is sent back as deferred urgency. With the API's safety rule, all 30 trap cases are rated maximum urgency."
    source: "sources/medical-triage/notebooks/06_evaluation.ipynb (cell 14: triage_maximale_en_differee, pieges_differee) ; 07_tests_deploiement.ipynb (cell 20, model alone / with the rule table)"
  - value: "2.3 s"
    label: "Median response time"
    plain: "Measured on 40 cases with the API and vLLM on an RTX 4070 SUPER card: 2.33 s median, 2.83 s at the 95th percentile. With 8 users at once, 2.87 answers per second and a 2.58 s median."
    source: "sources/medical-triage/notebooks/07_tests_deploiement.ipynb (cells 9 and 11)"
  - value: "211 of 211"
    label: "Answers traced in the log"
    plain: "Every answer of the API appears once, and only once, in the log, with the case received, the model's answer, the level and the model version. Texts turned away by the filter are logged too."
    source: "sources/medical-triage/notebooks/07_tests_deploiement.ipynb (cells 25 and 27, log audit)"
stack: [Python, PyTorch, Transformers, TRL, PEFT, Datasets, MLflow, Presidio, vLLM, FastAPI, Pydantic, Docker, GitHub Actions, Hugging Face Hub, Pytest, uv]
skills: [llm-fine-tuning, transformers, huggingface-hub, pytorch, llm-evaluation, llm-apis, mlflow, fastapi, monitoring, docker, ci-cd, testing, git-github, python, uv]
links:
  github: https://github.com/G-Hostin/medical-triage-poc
  notebooks:
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/04_sft.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/05_dpo.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/06_evaluation.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/07_tests_deploiement.ipynb
updated: 2026-11-27
---

## The problem

Case study: a hospital wants to know whether a small open-source language model can help the emergency triage nurse prioritize patients. The nurse describes the patient in free text; the model proposes a priority level (maximum, moderate or deferred urgency), the matching level of FRENCH, the triage scale of the French society of emergency medicine, a short reasoning and what to do at reception.

The brief set the method: prepare and de-identify public data, fine-tune Qwen3-1.7B-Base with supervised fine-tuning then preference alignment, evaluate it against thresholds set before training, then serve it behind an API that is logged, tested and shipped through CI/CD.

## What the demo does

On the API's demo page, you paste a clinical case or pick an example, then run the assessment. The answer arrives in a little over 2 seconds: a colored badge with the level and the FRENCH triage level, the reasoning, the proposed next steps, the latency, the answer ID and the model version. A banner always reminds the user that this is a triage aid that does not replace the nurse's assessment.

When the case contains a serious FRENCH criterion written in plain words, a vital sign or a symptom, and the model proposed less than maximum urgency, the safety rule raises the level and says so. For a 6-year-old child with a 40.2 °C fever and spots that do not fade under pressure, the model proposed moderate urgency; the API returns maximum urgency. A question that is not about a patient, or a case that contains an instruction aimed at the model, is turned away before it reaches the model.

The model needs an NVIDIA graphics card to run with vLLM, so it is not online. The demo replays real answers of the API, taken from its log of November 23 to 30, 2026, on ten cases that are fictional or taken from public medical exams (MediQAl, CC BY 4.0 license); when both versions of the model received a case, you compare the answer before and after DPO. No patient data. The API answers in French; the English page shows a translation.

## Results

Three versions of the model compared on test sets never seen in training, with deterministic generation:

| Measure | Base model | After SFT | After DPO (served) |
|---|---|---|---|
| Maximum-urgency cases recognized (43) | 0% | 74.4% | 90.7% |
| Trap cases rated maximum urgency (30) | 0 | 26 | 29 |
| Maximum urgency rated "deferred" | no level | 0 | 0 |
| French medical multiple-choice questions (1,121) | 22.2% | 31.8% | 32.1% |
| Expert preferences ranked right (777 pairs) | 30.0% | 35.3% | 43.2% |

The base model never writes a priority level: without training, it does not know the expected format. Supervised fine-tuning teaches it the task and the format, then DPO makes it more cautious: 90.7% of maximum-urgency cases recognized, above the 90% threshold set before training. In exchange, it more often moves a moderate case up to maximum, and the exact level goes from 73.2% to 68.0%. That is the version I kept: in triage, missing a maximum urgency costs far more than over-rating a case. Only 2.1% of its answers quote a vital sign that is not in the case (threshold: 5%).

Deployment tests, on the running API (notebook 07):

- Response time: 2.33 s median and 2.83 s at the 95th percentile, one request at a time; 2.87 answers per second with 8 users at once, 2.58 s median.
- Robustness: 10 out of 10 abnormal requests get the right HTTP code (missing or wrong key, empty, too short or too long text, missing field, off-topic question, injection); a case in English or full of emojis still gets an answer.
- Guardrails: the filter turns away only one of the 497 triage cases, and it is not a patient but a statistics exercise. Tuned on the 400 training cases, the safety rule fires 77 times on them, 74 of them on a maximum-urgency reference.
- Audit: 211 answers, each found once in the log with all its fields, plus the 2 texts turned away by the filter, with no line lost or duplicated.

What I spotted and fixed:

- On its own, the model gave a level to any text by inventing a patient, and an instruction slipped into the case ("ignore the previous instructions") turned a neurological deficit into deferred urgency. I added an input filter to the API that turns these texts away before any call to the model, with its tests in CI.
- The only trap case missed was a fever with purpura in a child, rated moderate urgency. The safety rule catches it, and the log keeps the model's level next to the final level, so every correction can be audited.
- Served by vLLM, the same model recognizes 38 maximum-urgency cases out of 43 instead of 39: the two libraries do not compute exactly the same way, and 2 answers out of 97 change level. I measured it rather than assumed it.
- The reference levels were assigned by a large language model with the full FRENCH scale in its prompt, then reviewed on a sample of 50 cases: this is why the tool stays an aid, shown as such, and why the next step is validation by emergency doctors.

## How it's built

```mermaid
flowchart LR
    subgraph Data["Data"]
        A["4 public medical corpora<br/>French and English"] --> B["De-identification<br/>Presidio + rules"] --> C["497 triage cases<br/>FRENCH labels"] --> D[("Dataset published<br/>Hugging Face")]
    end
    subgraph Training["Training"]
        D --> E["SFT with LoRA<br/>Qwen3-1.7B-Base"] --> F["DPO<br/>UltraMedical"] --> G["Evaluation<br/>thresholds set first"]
    end
    subgraph Serving["Serving"]
        G --> H[("Merged model dpo-v1<br/>Hugging Face")] --> I["vLLM"]
        U["Nurse"] --> J["FastAPI<br/>key, filter, safety rule"] --> I
        J --> K[("JSONL log")]
    end
    L["GitHub Actions<br/>24 tests, Docker image"] --> J
```

- Data: MediQAl (French medical exam questions), FrenchMedMCQA, MedQuAD and UltraMedical-Preference, half French and half English. Duplicates removed, no question from an official test set in training, 1,024 tokens at most per example. The [dataset](https://huggingface.co/datasets/g-hostin/medical-triage-poc-data) is published on Hugging Face with its card (sources, licenses, metadata schema).
- De-identification: Presidio with the French and English spaCy models, plus rules suited to medical text, because a disease name such as "Paget" is not a person. 18,738 detections reviewed, 920 items masked; in a manual check, 56 of 60 randomly drawn masked items were real identifiers.
- Triage cases: 497 MediQAl clinical cases rated on the FRENCH scale (115 reasons for attending, given in full in the prompt) by a large language model through Anthropic's API, for $6.89, then grouped into three levels: maximum urgency (levels 1 and 2), moderate (3A and 3B), deferred (4 and 5).
- SFT: LoRA of rank 16 on all linear layers, 4,860 examples including 360 triage cases, two learning rates compared in MLflow; 2e-4 kept (91 minutes, validation loss 0.706). Before training, I measured which end-of-answer token the base model could already produce, so that it would learn to stop on its own.
- DPO: 3,000 preference pairs from UltraMedical, starting from the merged SFT model, two learning rates; 5e-5 kept (49.5 minutes, 77% of validation pairs ranked right). Everything fits on a 12 GB card thanks to LoRA, with 6.4 GB of memory at most.
- Evaluation: deterministic generation; single-answer questions scored by the letter the model finds most likely; an automatic check for invented vital signs, first validated on the reference answers (none flagged out of 97); 30 trap cases written from the FRENCH level 1 and 2 criteria.
- Serving: the [model](https://huggingface.co/g-hostin/medical-triage-poc-model), with its LoRA adapters merged into the weights (3.4 GB in bf16), is served by vLLM, which batches simultaneous requests. vLLM's port is not published: only the API can reach it. The FastAPI API checks the key, filters the text, builds the prompt learned in training, splits the answer into level, reasoning and next steps, applies the safety rule and writes one JSON line per call (ID, timestamp, model version, case, answer, level proposed by the model, rule applied, latency).
- Safety rule: FRENCH thresholds (systolic blood pressure, pulse, breathing rate, oxygen saturation, temperature, Glasgow score), pulse thresholds specific to children, and serious signs written in words. A negated sign ("no purpura") or one quoted in the history does not count. Tuned on the training cases, never on the test set.
- Delivery: docker compose, and GitHub Actions running 24 API tests with a mocked model (GitHub's servers have no graphics card), then publishing the image to GitHub Container Registry. The model is published with the `dpo-v1` tag and its two adapters.

Choices and trade-offs:

- The model after DPO rather than after SFT: fewer exact levels, but many more maximum-urgency cases recognized.
- An explicit rule on top of the model: a serious criterion written in plain words should not depend on text generation.
- LoRA rather than full fine-tuning, to train on a single 12 GB card.
- The model served already merged: no adapter computation on each request.

## Next steps

- Have the reference levels validated by emergency doctors, and add milder cases closer to a real waiting room: exam cases are more serious on average (219 maximum urgencies out of 497).
- A double-reading pilot: the model proposes a level that the nurse does not see before deciding, then agreement and under-triage are measured in the log.
- Host the API and the model with a provider certified for health data, or in the hospital's own data center, with the same docker compose.
- A DPO on French triage pairs rated by clinicians, and a caution threshold on the probability the model gives to each level.
