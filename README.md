# Student Performance Insight Assistant (AI-01)

A beginner-friendly Streamlit mini-project for exploring a synthetic class marks sheet, comparing students, searching it with natural language, and generating supportive four-week study plans with Groq.

## Architecture

```text
CSV sample or upload
        |
        v
Python + pandas: validate -> clean -> totals, averages, ranks, weakest subjects
        |                                      |
        v                                      v
Streamlit dashboard, tables, charts     Verified student/subject facts
        |                                      |
        +-- Natural-language question -> Groq interprets JSON filters
        |                                      |
        |                       pandas executes filters and computes results
        |
        +-- Selected student facts -> Groq explanation + four-week JSON plan
                                               |
                                  schema/tone validation -> table/downloads
```

- **Python** coordinates data validation, UI behavior, prompt calls, and output validation.
- **Pandas** is the source of truth for all totals, averages, rankings, filters, comparisons, and weakest subjects.
- **Streamlit** provides CSV upload, preview, dashboard, charts, search, comparison, and downloadable plans.
- **Groq** interprets a question as a restricted JSON operation and drafts a study plan from only the selected student's computed facts. Groq never receives the full CSV and never performs filtering or calculations.
- Numeric marks in the plan explanation are prohibited; the verified figures are shown separately in the UI. Invalid study-plan output is regenerated once and then flagged rather than displayed.

## Features

- Upload/preview CSV; sample data loads by default.
- Validate required columns, numeric ranges, and the 60-row minimum. Remove exact duplicates and exclude rows with missing marks/attendance. Conflicting duplicate student-subject rows are rejected rather than silently chosen.
- Interactive dashboard with student/subject counts, class averages, a selectable subject metric, top/support leaderboards, and searchable student summaries.
- Natural-language search for marks thresholds, attendance, top students, highest subject marks, weakest subjects, and comparing two named students. Entering an exact student name (for example, `Arun`) returns that student's CSV records directly.
- Dedicated student comparison of internal, external, total marks, attendance, and subject-by-subject results.
- Filterable records explorer with subject, student, marks, and attendance controls, plus filtered CSV downloads.
- Groq-generated four-week study plan with JSON schema checks and CSV/TXT download.

## Project files

```text
student_performance_insight/
├── app.py                     # Streamlit app, pandas logic, Groq integration
├── requirements.txt            # Python dependencies
├── .env                       # Your private local key; never commit
├── .env.example               # Safe key placeholder
├── .gitignore                 # Ignores credentials and virtual environments
├── .streamlit/
│   └── config.toml            # App theme colors and typography
├── README.md                  # Setup, architecture, workflow, and submission steps
├── test_app.py                # Automated tests; no API call needed
├── test-log.md                # Manual cases and honest results to fill in
├── data/
│   └── student_marks.csv      # Local marks dataset loaded by default
└── prompts/
    └── ai_prompts.txt         # Search interpretation and study-plan prompts
```

## Requirements

- Python 3.10 or later (use a Python version supported by your installed Streamlit/pandas releases)
- VS Code with the Python extension
- A Groq API key for AI search and generated plans; dashboard and comparisons work without it

## Set up in VS Code (Windows PowerShell)

Open the project root folder in VS Code. In **Terminal → New Terminal**, run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once for the current terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Create your key at [Groq Console](https://console.groq.com/keys). In the project root, create the private `.env` file from the example and open it to replace the placeholder:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set its contents to:

```env
GROQ_API_KEY=your_actual_key
```

Do not add quotes unless required by your shell, do not paste the key into `app.py`, and never commit `.env`. For Streamlit Community Cloud, add `GROQ_API_KEY = "your_actual_key"` under **App → Settings → Secrets** instead of uploading `.env`.

Run the app and automated tests:

```powershell
python -m unittest -v
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Select the `.venv` interpreter in VS Code with **Ctrl+Shift+P → Python: Select Interpreter** if imports are not found.

## How to use

1. Start on **Dashboard**; the supplied synthetic CSV loads automatically.
2. To use your own sheet, upload it in the sidebar. It must have at least 60 valid records and the exact required columns: `student_id`, `name`, `subject`, `internal_marks`, `external_marks`, `attendance_pct`.
3. Use **AI search** to ask a question in everyday English. Groq returns only a constrained query description; pandas retrieves actual matching rows and displays their count.
4. Use **Compare students** for two students in the loaded dataset (not two separate CSV files).
5. Select a student under **Improvement plan**. Verify the pandas figures, request the four-week plan, and download CSV or TXT.

Missing numeric rows are excluded and reported. Exact duplicate rows are removed and reported. Conflicting records for the same student and subject, invalid numeric values, out-of-range values, wrong columns, empty files, and too-small cleaned datasets produce clear errors.

## AI workflow and security

- Model: `openai/gpt-oss-20b` through the Groq Python SDK. It is listed by Groq as a supported production model with JSON Object Mode.
- Search prompt: `prompts/ai_prompts.txt` → `QUERY_PARSER`. Only the user's question, valid subject labels, and names explicitly present in that question are sent. The dataset itself is not sent.
- Plan prompt: `prompts/ai_prompts.txt` → `STUDY_PLAN`. Only the selected student's per-subject marks, the corresponding pandas class averages, and pandas-identified lowest-mark subjects are sent.
- Search output is schema-validated and constrained to whitelisted Pandas operations. Names and subjects must match the loaded dataset. The LLM cannot return search results or calculate their values.
- Study-plan JSON is validated for exactly four ordered weeks, known subjects, non-empty tasks, positive language, and absence of unverified numbers in generated text. An invalid response is retried once, then clearly rejected.
- API errors are shown in the app. Keep keys in `.env` locally or Streamlit Secrets in deployment; `.gitignore` excludes both `.env` and `.streamlit/secrets.toml`.
- Use synthetic or public marks data only. Do not upload personal or confidential student information.

## Tests and responsible AI

Automated tests: `python -m unittest -v` (19 passed locally on Python 3.15.2; no Groq API calls). Streamlit `AppTest` completed with zero app exceptions; an exact-name search for `arun` returned four records.

The app's live Groq behavior, manual/API inputs, and three hand-checked plans have not been tested yet. Run and record them in [test-log.md](./test-log.md). The one prompt change was locally re-tested with the plan validator, but its effect on live Groq responses is inconclusive until you generate and review a plan. Do not report unrun checks as passing.

## Publish to GitHub

1. Create a **public** or instructor-approved private repository on GitHub. Do not initialize it with a README if you already have this one.
2. Confirm `.env` is ignored before staging:

   ```powershell
   git status --short --ignored
   git check-ignore .env
   ```

   If a real key was ever committed, deleting it from the latest files is not enough: revoke it in Groq Console, create a replacement, and follow GitHub's sensitive-data cleanup guidance.

3. From the project root, stage and commit the project:

   ```powershell
   git init
   git add app.py requirements.txt README.md .env.example .gitignore .streamlit data prompts test_app.py test-log.md
   git status
   git commit -m "Build student performance insight assistant"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   git push -u origin main
   ```

   Replace the remote URL with your repository URL. Make further meaningful commits as you implement, test, and improve the prompt; do not create fake history after the fact.

4. To deploy, open [Streamlit Community Cloud](https://share.streamlit.io/), deploy the GitHub repository with `app.py` as the entry point, then add `GROQ_API_KEY` in the app's Secrets settings. Test the live link with the sample CSV and record the URL and actual test results below.

## Submission checklist

- [ ] GitHub repo contains app, requirements, synthetic sample CSV, prompts, `.env.example`, README, tests, and completed test log.
- [ ] `.env` and API key are not in Git history or repository contents.
- [ ] At least ten required test inputs were actually run and recorded in `test-log.md`.
- [ ] Three generated plans were checked by hand against the CSV.
- [ ] One prompt change and its honest re-test result are documented.
- [ ] Streamlit deployment works end-to-end using App Secrets.
- [ ] Live app URL: add your deployed URL here.

## Test results and improvement record

Recorded project checks:

- Automated tests: 18 passed locally; see `test-log.md`.
- Manual/API tests: not run yet; see `test-log.md`.
- Prompt change and result: validator test passed; live effect inconclusive.
- Live app link: not deployed yet.
