from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_marks.csv"
PROMPTS_PATH = ROOT / "prompts" / "ai_prompts.txt"
REQUIRED_COLUMNS = [
    "student_id",
    "name",
    "subject",
    "internal_marks",
    "external_marks",
    "attendance_pct",
]
NUMERIC_COLUMNS = ["internal_marks", "external_marks", "attendance_pct"]
MARK_LIMITS = {"internal_marks": 40, "external_marks": 60}
METRICS = {
    "internal_marks": "Internal marks",
    "external_marks": "External marks",
    "total_marks": "Total marks",
    "attendance_pct": "Attendance percentage",
}
OPERATORS = {"gt", "gte", "lt", "lte", "eq"}
INTENTS = {"filter", "top", "highest", "weakest", "compare"}
MODEL_NAME = "openai/gpt-oss-20b"
MINIMUM_DATASET_ROWS = 60


class DatasetValidationError(ValueError):
    """Raised when an uploaded marks sheet cannot be safely analysed."""


class AIResponseError(ValueError):
    """Raised when the model response does not match the expected schema."""


def prepare_data(
    source: pd.DataFrame, minimum_rows: int = MINIMUM_DATASET_ROWS
) -> tuple[pd.DataFrame, list[str]]:
    """Validate the CSV and calculate row totals; missing-mark rows are excluded."""
    if source is None or source.empty:
        raise DatasetValidationError("The CSV is empty. Upload a file containing student records.")

    data = source.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise DatasetValidationError(
            "Required column(s) missing: " + ", ".join(missing_columns)
        )
    data = data[REQUIRED_COLUMNS].copy()

    for column in ("student_id", "name", "subject"):
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)
    if data[["student_id", "name", "subject"]].isna().any().any():
        raise DatasetValidationError(
            "Student ID, name, and subject cannot be blank. Correct these records and upload again."
        )

    for column in NUMERIC_COLUMNS:
        original = data[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_values = original.notna() & converted.isna()
        if invalid_values.any():
            raise DatasetValidationError(
                f"Column '{column}' contains non-numeric values. Use numbers or leave marks blank."
            )
        data[column] = converted

    duplicate_count = int(data.duplicated(subset=REQUIRED_COLUMNS).sum())
    if duplicate_count:
        data = data.drop_duplicates(subset=REQUIRED_COLUMNS, keep="first").copy()

    missing_mark_rows = int(data[NUMERIC_COLUMNS].isna().any(axis=1).sum())
    if missing_mark_rows:
        data = data.dropna(subset=NUMERIC_COLUMNS).copy()

    for column, maximum in MARK_LIMITS.items():
        invalid = ~data[column].between(0, maximum)
        if invalid.any():
            raise DatasetValidationError(
                f"'{column}' must be between 0 and {maximum}; found an out-of-range value."
            )
    if not data["attendance_pct"].between(0, 100).all():
        raise DatasetValidationError(
            "'attendance_pct' must be between 0 and 100; found an out-of-range value."
        )

    conflicts = data.duplicated(subset=["student_id", "subject"], keep=False)
    if conflicts.any():
        sample = data.loc[conflicts, ["student_id", "subject"]].iloc[0]
        raise DatasetValidationError(
            "More than one non-identical record exists for a student and subject "
            f"({sample['student_id']}, {sample['subject']}). Resolve the duplicate before uploading."
        )

    inconsistent_names = data.groupby("student_id")["name"].nunique().gt(1)
    if inconsistent_names.any():
        bad_id = str(inconsistent_names[inconsistent_names].index[0])
        raise DatasetValidationError(
            f"Student ID '{bad_id}' is associated with more than one name."
        )
    if len(data) < minimum_rows:
        raise DatasetValidationError(
            f"The cleaned dataset has {len(data)} rows; at least {minimum_rows} are required."
        )

    data["total_marks"] = data["internal_marks"] + data["external_marks"]
    data = data.sort_values(["student_id", "subject"]).reset_index(drop=True)
    messages = []
    if duplicate_count:
        messages.append(f"Removed {duplicate_count} exact duplicate record(s).")
    if missing_mark_rows:
        messages.append(
            f"Excluded {missing_mark_rows} record(s) with missing marks or attendance."
        )
    return data, messages


def subject_averages(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby("subject", as_index=False)
        .agg(
            average_internal=("internal_marks", "mean"),
            average_external=("external_marks", "mean"),
            average_total=("total_marks", "mean"),
        )
        .sort_values("subject")
    )


def student_summary(data: pd.DataFrame) -> pd.DataFrame:
    summary = (
        data.groupby(["student_id", "name"], as_index=False)
        .agg(
            average_internal=("internal_marks", "mean"),
            average_external=("external_marks", "mean"),
            average_total=("total_marks", "mean"),
            attendance_pct=("attendance_pct", "mean"),
            subject_count=("subject", "nunique"),
        )
        .sort_values(["average_total", "name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary.insert(0, "rank", range(1, len(summary) + 1))
    weak_subjects = (
        data.sort_values(["student_id", "total_marks", "subject"])
        .groupby("student_id", as_index=False)
        .first()[["student_id", "subject"]]
        .rename(columns={"subject": "weakest_subject"})
    )
    return summary.merge(weak_subjects, on="student_id", how="left")


def compare_students(data: pd.DataFrame, first_identifier: str, second_identifier: str) -> pd.DataFrame:
    def find_student(identifier: str) -> pd.DataFrame:
        if identifier in data["student_id"].astype(str).values:
            student = data.loc[data["student_id"].astype(str) == identifier]
        else:
            student = data.loc[data["name"].str.casefold() == identifier.casefold()]
        if student["student_id"].nunique() > 1:
            raise ValueError(
                f"The name '{identifier}' belongs to more than one student; use the comparison selector."
            )
        return student

    first = find_student(first_identifier)
    second = find_student(second_identifier)
    if first.empty or second.empty:
        raise ValueError("Both selected students must exist in the current dataset.")
    if first["student_id"].iloc[0] == second["student_id"].iloc[0]:
        raise ValueError("Choose two different students to compare.")
    first_label = str(first["name"].iloc[0])
    second_label = str(second["name"].iloc[0])
    if first_label.casefold() == second_label.casefold():
        first_label = f"{first_label} ({first['student_id'].iloc[0]})"
        second_label = f"{second_label} ({second['student_id'].iloc[0]})"
    left = first.set_index("subject")
    right = second.set_index("subject")
    common_subjects = sorted(set(left.index) | set(right.index))
    rows = []
    for subject in common_subjects:
        left_row = left.loc[subject] if subject in left.index else None
        right_row = right.loc[subject] if subject in right.index else None
        first_total = None if left_row is None else float(left_row["total_marks"])
        second_total = None if right_row is None else float(right_row["total_marks"])
        if first_total is None or second_total is None:
            better = "Not available"
        elif first_total == second_total:
            better = "Tie"
        else:
            better = first_label if first_total > second_total else second_label
        rows.append(
            {
                "subject": subject,
                f"{first_label} internal": None
                if left_row is None
                else float(left_row["internal_marks"]),
                f"{second_label} internal": None
                if right_row is None
                else float(right_row["internal_marks"]),
                f"{first_label} external": None
                if left_row is None
                else float(left_row["external_marks"]),
                f"{second_label} external": None
                if right_row is None
                else float(right_row["external_marks"]),
                f"{first_label} total": first_total,
                f"{second_label} total": second_total,
                f"{first_label} attendance": None
                if left_row is None
                else float(left_row["attendance_pct"]),
                f"{second_label} attendance": None
                if right_row is None
                else float(right_row["attendance_pct"]),
                "higher total in subject": better,
            }
        )
    return pd.DataFrame(rows)


def _decode_json(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise AIResponseError("The AI response was not valid JSON.") from error
    if not isinstance(decoded, dict):
        raise AIResponseError("The AI response must be a JSON object.")
    return decoded


def validate_search_intent(
    result: dict[str, Any], data: pd.DataFrame
) -> dict[str, Any]:
    intent = result.get("intent")
    if not isinstance(intent, str) or intent not in INTENTS:
        raise AIResponseError("Unsupported search intent.")
    normalized: dict[str, Any] = {"intent": intent}

    subject = result.get("subject")
    if subject is not None:
        matching = {
            str(value).casefold(): str(value) for value in data["subject"].drop_duplicates()
        }
        if not isinstance(subject, str) or subject.casefold() not in matching:
            raise AIResponseError("The AI selected a subject that is not in this dataset.")
        normalized["subject"] = matching[subject.casefold()]
    else:
        normalized["subject"] = None

    if intent == "filter":
        metric = result.get("metric")
        operator = result.get("operator")
        value = result.get("value")
        if (
            not isinstance(metric, str)
            or metric not in METRICS
            or not isinstance(operator, str)
            or operator not in OPERATORS
        ):
            raise AIResponseError("The requested filter is not supported.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AIResponseError("The AI did not provide a valid numeric filter value.")
        normalized.update(metric=metric, operator=operator, value=float(value))
    elif intent in {"top", "highest"}:
        metric = result.get("metric", "total_marks")
        if not isinstance(metric, str) or metric not in METRICS:
            raise AIResponseError("The requested ranking metric is not supported.")
        limit = result.get("limit", 5)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise AIResponseError("The requested result limit must be from 1 to 20.")
        normalized.update(metric=metric, limit=limit)
        if intent == "highest" and normalized["subject"] is None:
            raise AIResponseError("Specify a subject when asking for its highest score.")
    elif intent == "weakest" and normalized["subject"] is None:
        raise AIResponseError("Specify a subject for the improvement search.")
    elif intent == "compare":
        names = result.get("student_names")
        name_counts = data.groupby(data["name"].str.casefold())["student_id"].nunique()
        known_names = {
            str(name).casefold(): str(name)
            for name in data["name"].drop_duplicates()
            if name_counts.get(str(name).casefold(), 0) == 1
        }
        if (
            not isinstance(names, list)
            or len(names) != 2
            or any(not isinstance(name, str) or name.casefold() not in known_names for name in names)
        ):
            raise AIResponseError(
                "The comparison must identify two students whose names occur in the dataset."
            )
        if names[0].casefold() == names[1].casefold():
            raise AIResponseError("Choose two different students to compare.")
        normalized["student_names"] = [known_names[name.casefold()] for name in names]
    return normalized


def execute_search(data: pd.DataFrame, intent: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    kind = intent["intent"]
    if kind == "compare":
        left, right = intent["student_names"]
        result = compare_students(data, left, right)
        return result, f"Subject-by-subject comparison for {left} and {right}."

    if kind == "filter":
        filtered = data
        if intent.get("subject"):
            filtered = filtered.loc[filtered["subject"] == intent["subject"]]
        operation = {
            "gt": lambda series, value: series > value,
            "gte": lambda series, value: series >= value,
            "lt": lambda series, value: series < value,
            "lte": lambda series, value: series <= value,
            "eq": lambda series, value: series == value,
        }[intent["operator"]]
        filtered = filtered.loc[operation(filtered[intent["metric"]], intent["value"])]
        return filtered, f"Records matching {METRICS[intent['metric']].lower()} filter."

    if kind == "weakest":
        ranked = data.sort_values(["student_id", "total_marks", "subject"])
        selected = ranked.groupby("student_id", as_index=False).first()
        selected = selected.loc[selected["subject"] == intent["subject"]]
        return selected, f"Students whose lowest-mark subject is {intent['subject']}."

    if kind == "highest":
        result = data.loc[data["subject"] == intent["subject"]].nlargest(
            intent["limit"], intent["metric"]
        )
        return result, f"Highest {METRICS[intent['metric']].lower()} in {intent['subject']}."

    summary = student_summary(data).head(intent["limit"])
    return summary, f"Top {len(summary)} students ranked by mean marks per subject."


def exact_student_search(
    data: pd.DataFrame, query: str
) -> tuple[pd.DataFrame, str] | None:
    matches = data.loc[data["name"].str.casefold() == query.strip().casefold()]
    if matches.empty:
        return None
    return matches, f"Records for {matches['name'].iloc[0]}."


def _candidate_names(query: str, data: pd.DataFrame) -> list[str]:
    candidates = []
    for name in sorted(data["name"].drop_duplicates().astype(str), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query, flags=re.IGNORECASE):
            candidates.append(name)
    return candidates


def prompt_text(section: str) -> str:
    if not PROMPTS_PATH.is_file():
        raise FileNotFoundError(f"Required prompt file not found: {PROMPTS_PATH.name}")
    text = PROMPTS_PATH.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+", text)
    for item in sections:
        title, separator, content = item.partition("\n")
        if separator and title.strip() == section:
            return content.strip()
    raise ValueError(f"Prompt section '{section}' is missing from prompts/ai_prompts.txt.")


def parse_natural_language_query(
    client: Groq, query: str, data: pd.DataFrame
) -> dict[str, Any]:
    candidate_names = _candidate_names(query, data)
    user_payload = {
        "question": query,
        "available_subjects": sorted(data["subject"].astype(str).unique().tolist()),
        "student_names_mentioned_in_question": candidate_names,
        "required_json_shape": {
            "intent": "filter | top | highest | weakest | compare",
            "metric": "internal_marks | external_marks | total_marks | attendance_pct",
            "operator": "gt | gte | lt | lte | eq",
            "value": "number for filter, otherwise null",
            "subject": "available subject or null",
            "student_names": "two names from the provided candidates or []",
            "limit": "integer 1-20 for top/highest, default 5",
        },
    }
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": prompt_text("QUERY_PARSER")},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    )
    if not response.choices:
        raise AIResponseError("The AI returned no search interpretation.")
    content = response.choices[0].message.content
    if not content:
        raise AIResponseError("The AI returned an empty search interpretation.")
    return validate_search_intent(_decode_json(content), data)


def validate_study_response(
    response: dict[str, Any],
    subjects: list[str],
    allowed_focus_subjects: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    explanation = response.get("explanation")
    plan = response.get("study_plan")
    if not isinstance(explanation, str) or not explanation.strip():
        raise AIResponseError("The AI response did not include an explanation.")
    numerical_words = (
        r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
        r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
        r"hundred|thousand)\b"
    )
    if re.search(r"\d|" + numerical_words, explanation, re.IGNORECASE):
        raise AIResponseError(
            "The explanation included a number; explanations must not introduce unverified figures."
        )
    if re.search(r"\b(weak student|poor student|lazy|failure)\b", explanation, re.IGNORECASE):
        raise AIResponseError("The explanation used a negative label. Please regenerate the plan.")
    if not isinstance(plan, list) or len(plan) != 4:
        raise AIResponseError("The AI response must contain exactly four study-plan weeks.")

    validated = []
    for expected_week, item in enumerate(plan, start=1):
        if not isinstance(item, dict):
            raise AIResponseError("Each study-plan week must be a JSON object.")
        week = item.get("week")
        subject = item.get("focus_subject")
        tasks = item.get("tasks")
        if week != expected_week:
            raise AIResponseError("Study-plan weeks must be numbered 1 through 4 in order.")
        permitted_focus = allowed_focus_subjects or subjects
        if (
            not isinstance(subject, str)
            or subject not in subjects
            or subject not in permitted_focus
        ):
            raise AIResponseError("A study-plan focus subject is not present in the student's data.")
        if (
            not isinstance(tasks, list)
            or not tasks
            or len(tasks) > 5
            or any(not isinstance(task, str) or not task.strip() for task in tasks)
        ):
            raise AIResponseError("Each study-plan week must have one to five text tasks.")
        task_text = " ".join(tasks)
        if re.search(r"\d|" + numerical_words, task_text, re.IGNORECASE) or re.search(
            r"\b(weak student|poor student|lazy|failure)\b",
            task_text,
            re.IGNORECASE,
        ):
            raise AIResponseError("Plan tasks must avoid unsupported numbers and negative labels.")
        validated.append(
            {
                "week": expected_week,
                "focus_subject": subject,
                "tasks": [task.strip() for task in tasks],
            }
        )
    return explanation.strip(), validated


def generate_study_plan(
    client: Groq, student_data: pd.DataFrame, averages: pd.DataFrame
) -> tuple[str, list[dict[str, Any]]]:
    student_data = student_data.sort_values("subject")
    subject_details = []
    for _, row in student_data.iterrows():
        class_average = averages.loc[averages["subject"] == row["subject"], "average_total"]
        subject_details.append(
            {
                "subject": str(row["subject"]),
                "internal_marks": float(row["internal_marks"]),
                "external_marks": float(row["external_marks"]),
                "total_marks": float(row["total_marks"]),
                "class_average_total": float(class_average.iloc[0]),
            }
        )
    lowest = float(student_data["total_marks"].min())
    weak_subjects = student_data.loc[
        student_data["total_marks"] == lowest, "subject"
    ].astype(str).tolist()
    payload = {
        "student_subject_marks_and_class_averages": subject_details,
        "pandas_identified_lowest_mark_subjects": weak_subjects,
        "instructions": (
            "Use the supplied figures only to understand relative needs. Do not write any digits, "
            "marks, averages, percentages, or numerical claims in the explanation or task text. "
            "The UI displays verified figures separately."
        ),
    }
    system_prompt = prompt_text("STUDY_PLAN")
    last_error: AIResponseError | None = None
    for attempt in range(2):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        if attempt:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Regenerate the complete JSON. Previous output failed validation: "
                        + str(last_error)
                    ),
                }
            )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=messages,
        )
        if not response.choices:
            last_error = AIResponseError("The AI returned no study-plan response.")
            continue
        content = response.choices[0].message.content
        if not content:
            last_error = AIResponseError("The AI returned an empty study plan.")
            continue
        try:
            return validate_study_response(
                _decode_json(content),
                student_data["subject"].astype(str).tolist(),
                weak_subjects,
            )
        except AIResponseError as error:
            last_error = error
    raise AIResponseError(
        f"The AI response was invalid after one regeneration. It was not displayed: {last_error}"
    )


def get_groq_client() -> Groq | None:
    load_dotenv(ROOT / ".env")
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except (FileNotFoundError, RuntimeError):
        key = None
    if not key:
        import os

        key = os.getenv("GROQ_API_KEY")
    return Groq(api_key=key) if key else None


def load_csv(uploaded_file: Any) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    try:
        raw = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetValidationError(f"Could not read this CSV: {error}") from error
    cleaned, messages = prepare_data(raw)
    return raw, messages, cleaned


def display_number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def apply_app_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #17233c;
            --muted: #64748b;
            --accent: #3157d5;
            --accent-soft: #e9efff;
            --surface: #ffffff;
            --line: #e2e8f0;
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #f7f9ff 0%, #f5f7fb 320px, #f5f7fb 100%);
        }
        [data-testid="stHeader"] { background: transparent; }
        .block-container {
            max-width: 1440px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: #fbfcff;
            border-right: 1px solid var(--line);
        }
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            box-shadow: 0 5px 18px rgba(27, 48, 94, 0.045);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink);
            font-weight: 750;
            font-size: clamp(1.25rem, 2.1vw, 1.8rem);
        }
        [data-testid="stMetricValue"] > div {
            font-size: clamp(1.1rem, 2vw, 1.55rem) !important;
            line-height: 1.2;
            white-space: normal !important;
            overflow-wrap: anywhere;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--line);
        }
        [data-testid="stTabs"] [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding: 0.65rem 1rem;
            color: var(--muted);
            font-weight: 650;
        }
        [data-testid="stTabs"] [aria-selected="true"] {
            color: var(--accent);
            background: var(--accent-soft);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 650;
            transition: transform 120ms ease, box-shadow 120ms ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 5px 14px rgba(49, 87, 213, 0.15);
        }
        .stButton > button[kind="primary"] {
            background: var(--accent);
            border-color: var(--accent);
            color: white;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
        }
        .app-hero {
            padding: 1.6rem 1.8rem;
            margin: 0 0 1.35rem 0;
            color: white;
            border-radius: 20px;
            background:
                radial-gradient(circle at 88% 18%, rgba(255,255,255,.19), transparent 25%),
                linear-gradient(120deg, #203b84 0%, #3157d5 58%, #4778e8 100%);
            box-shadow: 0 14px 34px rgba(43, 76, 166, .2);
        }
        .app-hero .eyebrow {
            margin: 0 0 .45rem 0;
            color: #dbe6ff;
            font-size: .73rem;
            font-weight: 750;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        .app-hero h1 {
            margin: 0;
            color: white;
            font-size: clamp(1.7rem, 3vw, 2.45rem);
            letter-spacing: -.035em;
            line-height: 1.12;
        }
        .app-hero p {
            margin: .55rem 0 0 0;
            color: #e8eeff;
            font-size: 1rem;
        }
        .section-kicker {
            color: var(--accent);
            font-size: .72rem;
            font-weight: 750;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        @media (max-width: 700px) {
            .block-container { padding: 1rem 1rem 2rem 1rem; }
            .app-hero { padding: 1.25rem; border-radius: 15px; }
        }
        @media (max-width: 900px) {
            [data-testid="stHorizontalBlock"] {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                align-items: stretch;
                gap: .75rem;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 0 !important;
                flex: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero() -> None:
    st.markdown(
        """
        <div class="app-hero">
          <p class="eyebrow">AI-01 · Student success dashboard</p>
          <h1>Student Performance Insight Assistant</h1>
          <p>Turn class marks into clear, supportive actions for every learner.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(data: pd.DataFrame) -> None:
    summary = student_summary(data)
    averages = subject_averages(data)
    class_attendance = float(
        data.groupby("student_id")["attendance_pct"].mean().mean()
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Students", f"{data['student_id'].nunique():,}", help="Unique student IDs in the current dataset.")
    metric2.metric("Subjects", f"{data['subject'].nunique():,}", help="Unique subjects in the current dataset.")
    metric3.metric(
        "Class avg",
        display_number(float(data["total_marks"].mean())) + " / 100",
        help="Mean total marks across valid student-subject records.",
    )
    metric4.metric(
        "Attendance",
        display_number(class_attendance) + "%",
        help="Mean attendance, giving each student equal weight.",
    )

    st.markdown('<p class="section-kicker">Performance at a glance</p>', unsafe_allow_html=True)
    chart_col, leader_col = st.columns([1.15, 0.85], gap="large")
    metric_labels = {
        "Average total marks": ("average_total", "Average / 100"),
        "Average internal marks": ("average_internal", "Average / 40"),
        "Average external marks": ("average_external", "Average / 60"),
    }
    with chart_col, st.container(border=True):
        st.subheader("Subject performance")
        selected_metric = st.selectbox(
            "Chart metric",
            list(metric_labels),
            key="dashboard_chart_metric",
        )
        metric_column, axis_label = metric_labels[selected_metric]
        chart_data = averages.set_index("subject")[[metric_column]].rename(
            columns={metric_column: axis_label}
        )
        st.bar_chart(chart_data, color="#3157d5")
    with leader_col, st.container(border=True):
        st.subheader("Student leaderboard")
        view_mode = st.radio(
            "View",
            ["Top performers", "Students needing support"],
            horizontal=True,
            key="leaderboard_mode",
            label_visibility="collapsed",
        )
        max_rows = max(1, min(20, len(summary)))
        row_count = (
            st.slider("Students to show", 1, max_rows, min(8, max_rows), key="leaderboard_count")
            if max_rows > 1
            else 1
        )
        if view_mode == "Top performers":
            leaderboard = summary.head(row_count)
        else:
            leaderboard = summary.sort_values(
                ["average_total", "name"], ascending=[True, True]
            ).head(row_count)
        leaderboard_chart = leaderboard.set_index("name")[["average_total"]].rename(
            columns={"average_total": "Mean total / 100"}
        )
        st.bar_chart(leaderboard_chart, color="#15a88a")

    st.dataframe(
        averages.rename(
            columns={
                "subject": "Subject",
                "average_internal": "Average internal / 40",
                "average_external": "Average external / 60",
                "average_total": "Average total / 100",
            }
        ).round(2),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Explore the full student summary", expanded=False):
        name_filter = st.text_input(
            "Filter by student name or ID",
            placeholder="Type a name or student ID",
            key="dashboard_student_filter",
        ).strip()
        filtered_summary = summary
        if name_filter:
            matches = (
                summary["name"].str.contains(name_filter, case=False, regex=False, na=False)
                | summary["student_id"].str.contains(
                    name_filter, case=False, regex=False, na=False
                )
            )
            filtered_summary = summary.loc[matches]
        st.caption(f"{len(filtered_summary):,} student(s) shown")
        st.dataframe(
            filtered_summary.rename(
                columns={
                    "rank": "Rank",
                    "student_id": "Student ID",
                    "name": "Name",
                    "average_internal": "Mean internal",
                    "average_external": "Mean external",
                    "average_total": "Mean total",
                    "attendance_pct": "Mean attendance %",
                    "subject_count": "Subjects",
                    "weakest_subject": "Lowest-mark subject",
                }
            ).round(2),
            width="stretch",
            height=420,
            hide_index=True,
        )


def render_search(data: pd.DataFrame, client: Groq | None) -> None:
    st.subheader("Ask your marks sheet")
    st.caption(
        "Ask about marks, attendance, rankings, weakest subjects, or compare two students. "
        "The AI interprets your question; pandas computes and returns the records. "
        "Entering an exact student name also shows that student's records."
    )
    example_subject = str(data["subject"].iloc[0])
    suggestions = [
        ("Low attendance", "Show students with attendance below 75%"),
        ("Top students", "Show the top 5 students"),
        (
            f"{example_subject} marks",
            f"Show students with internal {example_subject} marks above 30",
        ),
    ]
    suggestion_columns = st.columns(len(suggestions))
    for column, (label, example) in zip(suggestion_columns, suggestions):
        if column.button(label, key=f"search_suggestion_{label}"):
            st.session_state["search_query"] = example
    with st.form("natural_language_search"):
        query = st.text_input(
            "Question",
            placeholder="e.g. Show students with internal Mathematics marks above 30",
            key="search_query",
        )
        submitted = st.form_submit_button("Search", type="primary")
    if not submitted:
        return
    if not query.strip():
        st.warning("Enter a question to search the current dataset.")
        return
    exact_match = exact_student_search(data, query)
    if exact_match is not None:
        results, description = exact_match
    else:
        if client is None:
            st.error("Groq API key not configured. Add GROQ_API_KEY to .env or Streamlit secrets.")
            return
        try:
            intent = parse_natural_language_query(client, query.strip(), data)
            results, description = execute_search(data, intent)
        except AIResponseError as error:
            st.error(f"Could not safely interpret the question: {error}")
            return
        except GroqError as error:
            st.error(f"Groq API request failed: {error}")
            return
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))
            return

    with st.container(border=True):
        result_heading, result_count = st.columns([3, 1])
        result_heading.markdown(f"**{description}**")
        result_count.metric("Matching records", f"{len(results):,}")
        if results.empty:
            st.info("No records match this question.")
            return
        columns_key = "search_visible_columns_" + str(abs(hash(tuple(results.columns))))
        visible_columns = st.multiselect(
            "Columns to display",
            options=results.columns.tolist(),
            default=results.columns.tolist(),
            key=columns_key,
        )
        if visible_columns:
            st.dataframe(
                results[visible_columns].round(2),
                width="stretch",
                hide_index=True,
            )
        st.download_button(
            "Download matching records",
            results.to_csv(index=False).encode("utf-8"),
            file_name="student_search_results.csv",
            mime="text/csv",
            key="search_results_download",
        )
    numeric = results.select_dtypes(include="number")
    chart_column = next(
        (column for column in ("total_marks", "average_total", "attendance_pct") if column in numeric),
        None,
    )
    label_column = next(
        (column for column in ("name", "student_id", "subject") if column in results),
        None,
    )
    if chart_column and label_column:
        st.bar_chart(
            results.set_index(label_column)[[chart_column]],
            color="#3157d5",
        )


def render_comparison(data: pd.DataFrame) -> None:
    st.subheader("Compare two students")
    st.caption("Compare Pandas-calculated averages and subject-level results from the loaded CSV.")
    students = data[["student_id", "name"]].drop_duplicates().sort_values("name")
    if len(students) < 2:
        st.info("At least two students are needed for a comparison.")
        return
    first, second = st.columns(2)
    student_ids = students["student_id"].astype(str).tolist()
    display_names = dict(
        zip(students["student_id"].astype(str), students["name"].astype(str))
    )
    first_id = first.selectbox(
        "Student 1",
        student_ids,
        format_func=lambda student_id: f"{display_names[student_id]} ({student_id})",
        key="compare_first",
    )
    second_id = second.selectbox(
        "Student 2",
        [student_id for student_id in student_ids if student_id != first_id],
        format_func=lambda student_id: f"{display_names[student_id]} ({student_id})",
        key="compare_second",
    )
    first_name = display_names[first_id]
    second_name = display_names[second_id]
    result = compare_students(data, first_id, second_id)
    averages = data.groupby("student_id")["total_marks"].mean()
    attendance = data.groupby("student_id")["attendance_pct"].mean()
    first_average = float(averages[first_id])
    second_average = float(averages[second_id])
    gap = first_average - second_average
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric(f"{first_name} · mean total", f"{display_number(first_average)} / 100")
    metric2.metric(f"{second_name} · mean total", f"{display_number(second_average)} / 100")
    metric3.metric(
        "Difference",
        f"{display_number(abs(gap))} pts",
        delta=f"{first_name} leads" if gap > 0 else f"{second_name} leads" if gap < 0 else "Even",
        delta_color="normal" if gap else "off",
    )
    metric4.metric(
        "Attendance",
        f"{display_number(float(attendance[first_id]))}% · "
        f"{display_number(float(attendance[second_id]))}%",
        help=f"{first_name} · {second_name}",
    )
    if first_average == second_average:
        summary = "Both students have the same mean total marks across their recorded subjects."
    else:
        ahead = first_name if first_average > second_average else second_name
        summary = (
            f"{ahead} has the higher mean total marks across recorded subjects "
            f"({display_number(max(first_average, second_average))} vs "
            f"{display_number(min(first_average, second_average))} out of 100)."
        )
    st.info(summary)
    measure = st.selectbox(
        "Chart comparison",
        ["Total marks", "Internal marks", "External marks", "Attendance"],
        key="comparison_chart_measure",
    )
    column_suffix = {
        "Total marks": "total",
        "Internal marks": "internal",
        "External marks": "external",
        "Attendance": "attendance",
    }[measure]
    st.bar_chart(
        result.set_index("subject")[
            [column for column in result.columns if column.endswith(f" {column_suffix}")]
        ],
        color=["#3157d5", "#15a88a"],
    )
    st.dataframe(result.round(2), width="stretch", hide_index=True)


def render_study_plan(data: pd.DataFrame, client: Groq | None) -> None:
    st.subheader("Personalised four-week improvement plan")
    students = data[["student_id", "name"]].drop_duplicates().sort_values("name")
    student_ids = students["student_id"].astype(str).tolist()
    display_names = dict(
        zip(students["student_id"].astype(str), students["name"].astype(str))
    )
    selected_id = st.selectbox(
        "Select a student",
        student_ids,
        format_func=lambda student_id: f"{display_names[student_id]} ({student_id})",
        key="plan_student",
    )
    selected_name = display_names[selected_id]
    student = data.loc[data["student_id"].astype(str) == selected_id].copy()
    weak = (
        student.sort_values(["total_marks", "subject"])
        .iloc[0]["subject"]
    )
    profile1, profile2, profile3 = st.columns(3)
    profile1.metric(
        "Mean total marks",
        f"{display_number(float(student['total_marks'].mean()))} / 100",
    )
    profile2.metric(
        "Attendance",
        f"{display_number(float(student['attendance_pct'].mean()))}%",
    )
    profile3.metric("Focus subject", str(weak))
    st.caption(
        f"Pandas identified {weak} as {selected_name}'s lowest-mark subject. "
        "The figures below are calculated from the CSV."
    )
    verified = student[
        ["subject", "internal_marks", "external_marks", "total_marks", "attendance_pct"]
    ].copy()
    st.caption("Verified figures calculated by pandas")
    st.dataframe(verified.round(2), width="stretch", hide_index=True)

    if client is None:
        st.warning("Configure GROQ_API_KEY to generate the AI explanation and study plan.")
        return
    if st.button("Generate study plan", type="primary"):
        try:
            explanation, plan = generate_study_plan(client, student, subject_averages(data))
        except AIResponseError as error:
            st.error(str(error))
            return
        except GroqError as error:
            st.error(f"Groq API request failed: {error}")
            return
        st.markdown("**Why these areas need attention**")
        st.write(explanation)
        plan_frame = pd.DataFrame(
            [
                {
                    "week": row["week"],
                    "focus_subject": row["focus_subject"],
                    "tasks": " | ".join(row["tasks"]),
                }
                for row in plan
            ]
        )
        st.dataframe(plan_frame, width="stretch", hide_index=True)
        st.download_button(
            "Download plan as CSV",
            plan_frame.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_name.lower().replace(' ', '_')}_study_plan.csv",
            mime="text/csv",
        )
        text_plan = "\n".join(
            f"Week {row['week']} — {row['focus_subject']}\n"
            + "\n".join(f"- {task}" for task in row["tasks"])
            for row in plan
        )
        st.download_button(
            "Download plan as TXT",
            text_plan,
            file_name=f"{selected_name.lower().replace(' ', '_')}_study_plan.txt",
            mime="text/plain",
        )


def render_records(data: pd.DataFrame) -> None:
    st.subheader("Explore the class records")
    st.caption("Use the filters to inspect a subset, then download the displayed records if needed.")
    filter1, filter2 = st.columns([1, 2])
    subject_options = ["All subjects"] + sorted(data["subject"].astype(str).unique())
    selected_subject = filter1.selectbox(
        "Subject",
        subject_options,
        key="records_subject_filter",
    )
    name_filter = filter2.text_input(
        "Student name or ID",
        placeholder="Search students",
        key="records_name_filter",
    ).strip()
    filter3, filter4 = st.columns(2)
    total_range = filter3.slider(
        "Total marks",
        min_value=0,
        max_value=100,
        value=(0, 100),
        key="records_total_range",
    )
    attendance_range = filter4.slider(
        "Attendance (%)",
        min_value=0,
        max_value=100,
        value=(0, 100),
        key="records_attendance_range",
    )

    filtered = data
    if selected_subject != "All subjects":
        filtered = filtered.loc[filtered["subject"] == selected_subject]
    if name_filter:
        name_matches = filtered["name"].str.contains(
            name_filter, case=False, regex=False, na=False
        )
        id_matches = filtered["student_id"].str.contains(
            name_filter, case=False, regex=False, na=False
        )
        filtered = filtered.loc[name_matches | id_matches]
    filtered = filtered.loc[
        filtered["total_marks"].between(total_range[0], total_range[1])
        & filtered["attendance_pct"].between(attendance_range[0], attendance_range[1])
    ]

    result_info, download = st.columns([3, 1])
    result_info.metric("Records shown", f"{len(filtered):,}")
    download.download_button(
        "Download filtered CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_student_marks.csv",
        mime="text/csv",
        key="filtered_records_download",
        disabled=filtered.empty,
    )
    if filtered.empty:
        st.info("No records match these filters. Try widening the ranges.")
        return
    st.dataframe(
        filtered,
        width="stretch",
        height=520,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Student Performance Insight Assistant",
        page_icon="📚",
        layout="wide",
    )
    apply_app_styles()
    render_page_hero()

    with st.sidebar:
        st.header("Marks sheet")
        uploaded_file = st.file_uploader("Upload student_marks.csv", type=["csv"])
        st.caption("Use synthetic or public data only. Do not upload confidential student information.")

    raw: pd.DataFrame
    notices: list[str]
    if uploaded_file is None:
        try:
            raw = pd.read_csv(DATA_PATH)
            data, notices = prepare_data(raw)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, DatasetValidationError) as error:
            st.error(f"Could not load the sample dataset: {error}")
            st.stop()
    else:
        try:
            raw, notices, data = load_csv(uploaded_file)
        except DatasetValidationError as error:
            st.error(str(error))
            st.stop()
        st.success(f"Loaded {len(data)} valid record(s) from the uploaded CSV.")

    for notice in notices:
        st.warning(notice)
    with st.sidebar:
        st.divider()
        st.caption("CURRENT DATASET")
        st.markdown("**Uploaded file**" if uploaded_file is not None else "**Project CSV**")
        st.metric("Valid records", f"{len(data):,}")
    if uploaded_file is not None:
        st.subheader("Uploaded CSV preview")
        st.dataframe(raw.head(10), width="stretch", hide_index=True)

    client = get_groq_client()

    dashboard_tab, search_tab, compare_tab, plan_tab, records_tab = st.tabs(
        ["Overview", "AI search", "Compare", "Study plan", "Data explorer"]
    )
    with dashboard_tab:
        render_dashboard(data)
    with search_tab:
        render_search(data, client)
    with compare_tab:
        render_comparison(data)
    with plan_tab:
        render_study_plan(data, client)
    with records_tab:
        render_records(data)
        with st.expander("How uploaded data is cleaned"):
            st.caption(
                "Exact duplicate rows are removed. Rows with missing numeric marks or attendance "
                "are excluded. Conflicting duplicate student-subject rows are rejected."
            )


if __name__ == "__main__":
    main()
