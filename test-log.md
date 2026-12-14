# Test Log — Student Performance Insight Assistant

Do not mark a case as passed until you have run it yourself. Keep the notes honest and record the date, Python version, and whether a Groq key was configured.

## Local automated check record

- Date: 2026-12-14
- Python: 3.15.2
- Automated suite: **19 passed** (`python -m unittest -v`)
- Syntax compilation: passed
- Streamlit `AppTest`: 0 app exceptions
- Exact-name search in Streamlit `AppTest`: searching `arun` returned 4 matching records without errors
- Browser UI checks: a quick-search button populated the question field; the Data Explorer name filter showed 16 records for `Arun`
- Current CSV loaded by the UI: 1,000 valid records, 250 students, 4 subjects (source and privacy status should be confirmed by the project owner)
- Groq API request: not run; AI behavior still needs a manual check with a valid key

## Run automated checks

From the project folder, activate the virtual environment and run:

```powershell
python -m unittest -v
```

These automated tests cover data validation and local pandas operations. They do not call Groq.

## Required manual test inputs

Run the app with `streamlit run app.py` and record results below. Tests that require Groq also require a valid API key.

| # | Test input / action | Expected result | Result (Pass/Fail/Not run) | Notes |
|---|---|---|---|---|
| 1 | Upload a CSV missing `attendance_pct` | Clear message names the missing required column; no crash | Not run | |
| 2 | Upload an empty CSV | Clear empty/invalid CSV message | Not run | |
| 3 | Upload a row with blank `internal_marks` | Row excluded and an explanatory notice shown; remaining dataset loads if it still has at least 60 records | Not run | |
| 4 | Upload exact duplicate records | Exact duplicates removed and count reported | Not run | |
| 5 | Compare Ranjith with Arun | Subject-level internal, external, total, attendance and higher-total result shown | Not run | |
| 6 | Search: “Show all students whose internal mathematics marks are above 30” | Groq interprets question; pandas returns only matching Mathematics rows and count | Not run | |
| 7 | Search: “Show students who scored less than 20 in internal marks” | Results have internal marks below 20; no-match message if none | Not run | |
| 8 | Search: “Show students with attendance below 75%” | Results have attendance below 75; count and table match pandas | Not run | |
| 9 | Search: “Show the top 5 students” | Five (or fewer if the dataset is smaller) students ranked by pandas-computed mean total marks | Not run | |
| 10 | Use a nonsensical or unsupported search question | Safe interpretation error or unsupported-question message; no invented records | Not run | |
| 11 | Test invalid AI output (mock or intentionally malformed response) | Invalid JSON/schema is rejected; plan response is regenerated once and then safely flagged if still invalid | Not run | |
| 12 | Disable network or use an invalid Groq key, then search/generate plan | Clear Groq API error in the UI; app remains usable for pandas dashboard and comparisons | Not run | |
| 13 | Select a student and generate a plan | Four weeks, exact subjects from the student's CSV, encouraging language, valid JSON-backed table, CSV/TXT downloads | Not run | |
| 14 | Search for a student by exact name only, e.g. `arun` | Returns that student's actual subject rows and matching-record count without needing Groq | Not run | |

## Responsible AI checks

Record a manual comparison of the generated plan with the marks shown in the app for three different students. Do not upload real personal or confidential student data.

| Student | Lowest-mark subject matches pandas? | Plan is constructive and specific? | Checked by / date |
|---|---|---|---|
| 1 | Not checked | Not checked | |
| 2 | Not checked | Not checked | |
| 3 | Not checked | Not checked | |

## Prompt change and re-test

Make exactly one prompt wording change in `prompts/ai_prompts.txt`, re-run the relevant manual test(s), then record what changed and whether it helped. Do not claim improvement unless observed.

- Prompt change made: Each week's focus subject must be one of the Pandas-identified lowest-mark subjects, exactly as supplied.
- Test(s) repeated: Automated plan-focus validation test passed; live Groq generation was not called.
- Observed result: The local validator rejects a plan focused on a different subject. The effect on live model responses is untested.
- Did it help? Inconclusive until a live plan is generated and reviewed.
- Date: 2026-12-14
