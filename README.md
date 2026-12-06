# RelayTrace

RelayTrace is a reproducible Visual Task Factory for evaluating multimodal models on low-voltage industrial control schematics. It is a benchmark-generation and evaluation system, not a chatbot or a generic electrical assistant. It is not a certified electrical safety tool.

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app,test]"
```

Copy `.env.example` to `.env` only when connecting an official hackathon-provided, OpenAI-compatible vision API. Set `RELAYTRACE_API_URL`, `RELAYTRACE_API_KEY`, and `RELAYTRACE_MODEL` in the environment. Credentials are never stored in task packages or passed to the model as prompt content.

## One-command demo

```powershell
python -m relaytrace demo --output data/demo --seed 2407 --count 10 --layout ladder --symbol-style iec
python -m relaytrace verify data/demo
python -m relaytrace evaluate data/demo --adapter mock
```

Each package has `model_input/` (PNG image(s) and question only) and `private/` (answer, circuit specification, generation seed, solver reference, and validation reports). Package IDs and filenames are opaque and carry no answer labels. The command generates tasks only; it does not fabricate model benchmark results.

## Dashboard

```powershell
streamlit run app.py
```

The dashboard includes Task Factory, Visual Task Explorer, Model Arena, Evaluation Results, and Evidence Lab. Mock adapter output is explicitly marked as development-only and is not benchmark evidence. Real API predictions are only produced when the configured adapter is explicitly selected.

### Deploying the dashboard

The simplest hosted option is [Streamlit Community Cloud](https://share.streamlit.io/):

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and set the main file to `app.py`.
3. Deploy. The root `requirements.txt` installs the app and its rendering dependencies.
4. To use a real vision API, add these values under the app's **Secrets** settings. Replace the placeholders and never commit a real API key:

   ```toml
   RELAYTRACE_API_URL = "https://your-provider.example/v1/chat/completions"
   RELAYTRACE_API_KEY = "replace-with-your-secret"
   RELAYTRACE_MODEL = "your-vision-model"
   ```

5. For a public demo, run the **Load 10-task demo batch** button and select **Mock (local demo)** in Model Arena. The mock output is clearly marked as development-only.

Generated packages are written to `data/generated/`, which is ephemeral on many hosted Streamlit instances. Download or copy any packages you need to retain. The app can also run on a Python host that supports Streamlit by installing from `requirements.txt` and launching `streamlit run app.py`.

## Tests

```powershell
python -m pytest -q
```

The executable Pydantic circuit schema and deterministic graph solver provide reference answers without an LLM. Seeded generation covers connectivity, contact interpretation, circuit state, fault localization, and counterfactual paired tests. Layout variants preserve semantics; SVG/PNG rendering supports IEC/NEMA symbol styles, junction and crossing conventions, and seeded scan artifacts.

`data/sample_dataset/` contains a small, reproducible example task set. Reference answers and circuit metadata are kept out of its model-facing inputs.

## Scope and limitations

The initial scope is low-voltage control circuits. The reference solver models steady-state continuity, relay contacts, and open-circuit single faults; it does not simulate analog behavior, motor starting, protection coordination, or safety compliance. Results must not be interpreted as electrical design approval.
