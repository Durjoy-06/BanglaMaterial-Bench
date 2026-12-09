from __future__ import annotations

import base64
import html
import json
import mimetypes
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / "data" / "images" / "raw" / "web"
SYNTHETIC_MARKER = "[SYNTHETIC DEMO]"
CORRECTNESS_LABELS = ["Correct", "Incorrect", "Unsupported", "Needs Review"]
MODEL_LABELS = ["ChatGPT", "Gemini"]
CATEGORIES = ["DOM", "TEX", "POT", "CRA", "ART"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ERROR_CATEGORY_ORDER = [
    "None",
    "Unsupported Cultural Claim",
    "Object Identification Error",
    "CMI",
    "FE",
    "VH",
]
ERROR_CATEGORY_ALIASES = {
    "": "None",
    "none": "None",
    "unsupported cultural claim": "Unsupported Cultural Claim",
    "object identification error": "Object Identification Error",
    "cmi": "CMI",
    "cultural misidentification": "CMI",
    "fe": "FE",
    "functional error": "FE",
    "vh": "VH",
    "visual hallucination": "VH",
}
CORRECTNESS_BADGE_COLORS = {
    "Correct": ("#e4f2e8", "#23613b"),
    "Incorrect": ("#fbe7e5", "#963f38"),
    "Unsupported": ("#fff0d4", "#805500"),
    "Needs Review": ("#e9edf6", "#435579"),
}
CHART_COLORS = ["#287565", "#D89C35", "#D86B5D", "#7C78A8", "#5B91A4", "#B56B83"]
CORRECTNESS_CHART_COLORS = {
    "Correct": "#287565",
    "Incorrect": "#D86B5D",
    "Unsupported": "#D89C35",
    "Needs Review": "#7C78A8",
}
SYNTHETIC_LANGUAGE = re.compile(
    r"synthetic|simulated|invented|demo label|pipeline-size testing",
    re.IGNORECASE,
)
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"

CSV_FILES = {
    "metadata": Path("metadata.csv"),
    "ground_truth": Path("annotations/ground_truth/cultural_ground_truth.csv"),
    "questions": Path("annotations/questions/question_bank.csv"),
    "inventory": Path("data/model_response_recovery_status.csv"),
    "annotations": Path("evaluation/response_annotations/response_annotations.csv"),
}

REQUIRED_COLUMNS = {
    "metadata": {"image_id", "category_id"},
    "ground_truth": {
        "image_id",
        "correct_object",
        "correct_function",
        "cultural_origin",
        "visual_features",
        "verified_source",
    },
    "questions": {"question_id", "category_id", "question_bn"},
    "inventory": {"response_id", "image_id", "model_name", "response", "URL"},
    "annotations": {
        "annotation_id",
        "image_id",
        "question_id",
        "model_name",
        "claim",
        "correctness",
        "error_category",
        "evidence_or_reason",
    },
}


class GeminiRequestError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def configured_gemini_keys() -> list[str]:
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if not secrets_path.is_file():
        return []

    gemini_config = st.secrets.get("gemini", {})
    configured = gemini_config.get("api_keys", [])
    if isinstance(configured, str):
        configured = [configured]
    if not isinstance(configured, (list, tuple)):
        raise ValueError(
            "Set gemini.api_keys in .streamlit/secrets.toml to a list of strings."
        )
    return [str(key).strip() for key in configured if str(key).strip()]


def request_gemini_response(
    image_path: Path, question: str, api_key: str
) -> str:
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError(f"Unsupported image type for Gemini: {image_path.suffix}")

    request_body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": question},
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64.b64encode(image_path.read_bytes()).decode(
                                "ascii"
                            ),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"maxOutputTokens": 512},
    }
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{quote(GEMINI_MODEL_ID, safe='')}:generateContent",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code == 429:
            raise GeminiRequestError(
                "Gemini rate limit or quota reached (HTTP 429). Wait for the quota "
                "to reset; the app will not switch keys to bypass the limit.",
                status_code=error.code,
            ) from error
        if error.code == 401:
            raise GeminiRequestError(
                "Gemini rejected this API key (HTTP 401).",
                status_code=error.code,
            ) from error
        raise GeminiRequestError(
            f"Gemini request failed (HTTP {error.code}). Check the API key, "
            "model access, and request settings.",
            status_code=error.code,
        ) from error
    except URLError as error:
        raise GeminiRequestError(
            f"Could not connect to Gemini: {error.reason}"
        ) from error
    except json.JSONDecodeError as error:
        raise GeminiRequestError("Gemini returned an invalid JSON response.") from error

    try:
        parts = payload["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as error:
        raise GeminiRequestError(
            "Gemini returned no text candidate. The prompt may have been blocked."
        ) from error
    answer = "\n".join(
        part["text"] for part in parts if isinstance(part, dict) and "text" in part
    ).strip()
    if not answer:
        raise GeminiRequestError(
            "Gemini returned an empty text response. Try the request again."
        )
    return answer


def call_gemini_with_auth_fallback(
    image_path: Path, question: str, api_keys: list[str]
) -> str:
    if not api_keys:
        raise GeminiRequestError("No Gemini API key is configured.")

    for index, api_key in enumerate(api_keys):
        try:
            return request_gemini_response(image_path, question, api_key)
        except GeminiRequestError as error:
            if error.status_code != 401 or index == len(api_keys) - 1:
                raise
    raise GeminiRequestError("Gemini authentication failed for all configured keys.")


def read_project_csv(relative_path: Path) -> pd.DataFrame:
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required project CSV not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def validate_columns(name: str, frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS[name] - set(frame.columns)
    if missing:
        raise ValueError(f"{CSV_FILES[name]} is missing required columns: {sorted(missing)}")


def contains_synthetic_marker(frame: pd.DataFrame) -> pd.Series:
    return frame.astype(str).apply(
        lambda column: column.str.contains(
            SYNTHETIC_MARKER, case=False, regex=False, na=False
        )
    ).any(axis=1)


def canonical_model(value: str) -> str:
    normalized = value.strip().casefold()
    if normalized == "chatgpt":
        return "ChatGPT"
    if normalized == "gemini":
        return "Gemini"
    return value.strip()


def load_project_data() -> dict[str, object]:
    frames = {name: read_project_csv(path) for name, path in CSV_FILES.items()}
    for name, frame in frames.items():
        validate_columns(name, frame)

    marker_rows_by_file: dict[str, int] = {}
    for name, frame in frames.items():
        marker_rows = contains_synthetic_marker(frame)
        marker_rows_by_file[name] = int(marker_rows.sum())
        frames[name] = frame.loc[~marker_rows].copy()

    metadata = frames["metadata"]
    ground_truth = frames["ground_truth"]
    questions = frames["questions"]
    inventory = frames["inventory"]
    annotations = frames["annotations"]

    metadata = metadata.loc[metadata["image_id"].str.strip().ne("")].copy()
    ground_truth = ground_truth.loc[
        ground_truth["image_id"].str.strip().ne("")
    ].copy()
    questions = questions.loc[
        questions["question_id"].str.strip().ne("")
        & questions["category_id"].str.strip().ne("")
    ].copy()
    inventory = inventory.loc[inventory["response_id"].str.strip().ne("")].copy()

    annotations["correctness"] = annotations["correctness"].str.strip()
    recognized = annotations["correctness"].isin(CORRECTNESS_LABELS)
    annotations = annotations.loc[recognized].copy()
    annotations["model_canonical"] = annotations["model_name"].map(canonical_model)
    annotations["error_category_canonical"] = (
        annotations["error_category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .map(ERROR_CATEGORY_ALIASES)
        .fillna(annotations["error_category"].astype(str).str.strip())
    )

    image_candidates: dict[str, list[str]] = {}
    if IMAGE_ROOT.is_dir():
        for path in sorted(IMAGE_ROOT.rglob("*")):
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
                image_candidates.setdefault(path.stem, []).append(str(path))
    image_index = {
        image_id: next(
            (
                path
                for path in paths
                if Path(path).parent.name == image_id.split("_", maxsplit=1)[0]
            ),
            paths[0],
        )
        for image_id, paths in image_candidates.items()
    }

    return {
        "metadata": metadata,
        "ground_truth": ground_truth,
        "questions": questions,
        "inventory": inventory,
        "annotations": annotations,
        "image_index": image_index,
        "image_candidates": image_candidates,
        "marker_rows_excluded_by_file": marker_rows_by_file,
        "marker_rows_excluded": marker_rows_by_file["annotations"],
        "inventory_marker_rows_excluded": marker_rows_by_file["inventory"],
        "unrecognized_annotation_rows": int((~recognized).sum()),
    }


def calculate_metrics(data: dict[str, object]) -> dict[str, object]:
    annotations = data["annotations"]
    counts = annotations["correctness"].value_counts().reindex(
        CORRECTNESS_LABELS, fill_value=0
    )
    correct = int(counts["Correct"])
    incorrect = int(counts["Incorrect"])
    unsupported = int(counts["Unsupported"])
    needs_review = int(counts["Needs Review"])
    determinate = correct + incorrect
    total = int(counts.sum())

    error_counts = annotations["error_category_canonical"].value_counts()
    for category in ERROR_CATEGORY_ORDER:
        if category not in error_counts:
            error_counts.loc[category] = 0
    error_counts = error_counts.reindex(
        ERROR_CATEGORY_ORDER
        + sorted(set(error_counts.index) - set(ERROR_CATEGORY_ORDER)),
        fill_value=0,
    )

    model_rows: list[dict[str, object]] = []
    for model in MODEL_LABELS:
        model_counts = (
            annotations.loc[annotations["model_canonical"].eq(model), "correctness"]
            .value_counts()
            .reindex(CORRECTNESS_LABELS, fill_value=0)
        )
        model_correct = int(model_counts["Correct"])
        model_incorrect = int(model_counts["Incorrect"])
        model_determinate = model_correct + model_incorrect
        model_rows.append(
            {
                "Model": model,
                "Correct": model_correct,
                "Incorrect": model_incorrect,
                "Unsupported": int(model_counts["Unsupported"]),
                "Needs Review": int(model_counts["Needs Review"]),
                "Determinate claims": model_determinate,
                "Accuracy": (
                    model_correct / model_determinate if model_determinate else None
                ),
            }
        )

    metadata = data["metadata"]
    inventory = data["inventory"]
    ground_truth = data["ground_truth"]
    image_index = data["image_index"]
    metadata_ids = set(metadata["image_id"].str.strip())
    inventory_ids = set(inventory["image_id"].str.strip())
    ground_truth_ids = set(ground_truth["image_id"].str.strip())
    local_ids = set(image_index)

    image_paths: dict[str, set[str]] = {}
    for image_id, paths in data["image_candidates"].items():
        image_paths[image_id] = {Path(path).parent.name for path in paths}
    category_correct_ids = {
        row.image_id.strip()
        for row in metadata.itertuples(index=False)
        if row.image_id.strip() in image_paths
        and row.category_id.strip() in image_paths[row.image_id.strip()]
    }

    synthetic_language_rows = int(
        annotations["evidence_or_reason"].str.contains(
            SYNTHETIC_LANGUAGE, na=False
        ).sum()
    )
    transcripts = int(inventory["response"].str.strip().ne("").sum())

    return {
        "correctness_counts": counts,
        "error_counts": error_counts,
        "models": pd.DataFrame(model_rows),
        "correct": correct,
        "incorrect": incorrect,
        "unsupported": unsupported,
        "needs_review": needs_review,
        "determinate": determinate,
        "total": total,
        "accuracy": correct / determinate if determinate else None,
        "error_rate": incorrect / determinate if determinate else None,
        "unsupported_rate": unsupported / total if total else None,
        "needs_review_rate": needs_review / total if total else None,
        "metadata_records": len(metadata),
        "matched_metadata_images": len(metadata_ids & local_ids),
        "category_correct_metadata_images": len(category_correct_ids),
        "inventory_records": len(inventory),
        "inventory_unique_images": len(inventory_ids),
        "pilot_images_with_local_files": len(inventory_ids & local_ids),
        "ground_truth_records": len(ground_truth),
        "ground_truth_images_with_local_files": len(ground_truth_ids & local_ids),
        "annotation_rows": len(data["annotations"]),
        "annotation_synthetic_language_rows": synthetic_language_rows,
        "inventory_transcripts": transcripts,
        "metadata_unique_ids": len(metadata_ids),
    }


def question_id_matches(source_question_id: str, selected_question_id: str) -> bool:
    source = source_question_id.strip()
    if not source:
        return False
    if source == selected_question_id:
        return True

    match = re.fullmatch(
        r"([A-Z]+)_Q(\d+)\s+to\s+([A-Z]+)_Q(\d+)", source, re.IGNORECASE
    )
    selected = re.fullmatch(r"([A-Z]+)_Q(\d+)", selected_question_id, re.IGNORECASE)
    if not match or not selected:
        return False

    start_category, start_number, end_category, end_number = match.groups()
    selected_category, selected_number = selected.groups()
    return (
        start_category.casefold() == end_category.casefold()
        and start_category.casefold() == selected_category.casefold()
        and int(start_number) <= int(selected_number) <= int(end_number)
    )


def valid_web_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def render_metric(label: str, value: str, formula: str) -> None:
    st.metric(label, value)
    st.caption(formula)


def render_distribution_chart(
    frame: pd.DataFrame, x_column: str, y_column: str, height: int = 280
) -> None:
    labels = frame[x_column].astype(str).tolist()
    colors = CHART_COLORS[: len(labels)]
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                f"{x_column}:N",
                sort=labels,
                axis=alt.Axis(labelAngle=-20, labelLimit=190),
            ),
            y=alt.Y(
                f"{y_column}:Q",
                scale=alt.Scale(domain=[0, max(1, int(frame[y_column].max()))]),
                axis=alt.Axis(format="d"),
            ),
            color=alt.Color(
                f"{x_column}:N",
                scale=alt.Scale(domain=labels, range=colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip(f"{x_column}:N", title=x_column),
                alt.Tooltip(f"{y_column}:Q", title="Claims", format="d"),
            ],
        )
        .properties(height=height)
        .configure(
            background="#FFFFFF",
            axis={
                "gridColor": "#E6E5DF",
                "domainColor": "#D0D1CB",
                "labelColor": "#4A554F",
                "titleColor": "#37443D",
            },
            view={"stroke": None},
        )
    )
    st.altair_chart(chart, width="stretch", theme=None)


def render_provenance(data: dict[str, object], metrics: dict[str, object]) -> None:
    st.subheader("Live project artifact counts")
    columns = st.columns(5)
    cards = [
        ("Metadata records", str(metrics["metadata_records"]), "metadata.csv"),
        (
            "Matched local images",
            str(metrics["matched_metadata_images"]),
            "Unique metadata image IDs found in the local image tree",
        ),
        (
            "Response inventory",
            f'{metrics["inventory_records"]} / {metrics["inventory_unique_images"]}',
            "Records / unique image IDs",
        ),
        (
            "Pilot images with local files",
            str(metrics["pilot_images_with_local_files"]),
            "Response-inventory image IDs with a local image",
        ),
        (
            "Claim annotation rows",
            str(metrics["annotation_rows"]),
            "Recognized rows after exact marker exclusion",
        ),
    ]
    for column, (label, value, caption) in zip(columns, cards):
        with column:
            st.metric(label, value)
            st.caption(caption)

    st.markdown("#### What the files actually establish")
    ground_truth = data["ground_truth"]
    image_index = data["image_index"]
    truth_local_count = metrics["ground_truth_images_with_local_files"]
    st.write(
        f"The ground-truth CSV contains **{metrics['ground_truth_records']} records**; "
        f"**{truth_local_count}** of its image IDs resolve to local image files. "
        "This is distinct from the 30 locally available response-inventory images."
    )
    st.write(
        f"**{metrics['category_correct_metadata_images']}** matched metadata IDs are "
        "stored under the folder named by their category. The remaining matched IDs "
        "are still found by basename; the app flags any folder mismatch in the explorer."
    )

    annotation_csv = data["annotations"]
    if metrics["annotation_synthetic_language_rows"]:
        st.warning(
            f'{metrics["annotation_synthetic_language_rows"]} annotation rows contain '
            "synthetic/simulated/demo provenance language in evidence_or_reason. "
            f'{data["marker_rows_excluded"]} rows contain the exact '
            f"`{SYNTHETIC_MARKER}` marker and are excluded. The other rows remain in "
            "the displayed paper-style calculations because they do not carry that "
            "exact marker; review this provenance before presenting the values as "
            "measured model performance or independently human-verified judgments."
        )
    if metrics["inventory_transcripts"] == 0:
        st.warning(
            "The response inventory has no populated response transcripts. Claims in "
            "the explorer come from response_annotations.csv and are not recovered "
            "model outputs."
        )

    version_values: dict[str, set[str]] = {model: set() for model in MODEL_LABELS}
    for row in data["inventory"].itertuples(index=False):
        model = canonical_model(row.model_name)
        version = row.model_version.strip()
        if model in version_values and version:
            version_values[model].add(version)
    version_summary = "; ".join(
        f"{model}: {', '.join(sorted(values)) if values else 'version not recorded'}"
        for model, values in version_values.items()
    )
    st.caption(
        "Model version provenance from the response inventory: " + version_summary
    )

    with st.expander("Source files and schema"):
        st.code(
            "\n".join(
                f"{name}: {path.as_posix()}"
                for name, path in CSV_FILES.items()
            )
            + "\nimages: data/images/raw/web/<category>/<image_id>.<extension>"
        )
        exclusions = pd.DataFrame(
            [
                {
                    "CSV": str(CSV_FILES[name]),
                    "Exact synthetic-marker rows excluded": count,
                }
                for name, count in data["marker_rows_excluded_by_file"].items()
            ]
        )
        st.dataframe(exclusions, hide_index=True, width="stretch")
        schemas = pd.DataFrame(
            [
                {"CSV": str(CSV_FILES[name]), "Columns": ", ".join(frame.columns)}
                for name, frame in (
                    (name, read_project_csv(path))
                    for name, path in CSV_FILES.items()
                )
            ]
        )
        st.dataframe(schemas, hide_index=True, width="stretch")


def render_dashboard(data: dict[str, object], metrics: dict[str, object]) -> None:
    st.set_page_config(
        page_title="BanglaMaterial-Bench | Pilot Demo",
        page_icon="🧵",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f5f4ef; }
        [data-testid="stHeader"] { background: rgba(245,244,239,.92); }
        .block-container { max-width: 1440px; padding-top: 2rem; }
        h1, h2, h3 { color: #173c35; }
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e6e5df;
            border-radius: 14px; padding: 14px 16px;
        }
        div[data-testid="stTabs"] button { font-weight: 650; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("BanglaMaterial-Bench")
    st.caption(
        "Local pilot dashboard · live from project CSVs and image folders · "
        "source files are read-only"
    )
    if metrics["annotation_synthetic_language_rows"]:
        st.warning(
            f'Provenance note: {metrics["annotation_synthetic_language_rows"]} '
            "annotation rows contain synthetic or simulated language in their "
            "evidence. The dashboard excludes rows with the exact "
            f"`{SYNTHETIC_MARKER}` marker, but does not silently reclassify other rows."
        )

    dashboard_tab, explorer_tab, provenance_tab = st.tabs(
        ["Accuracy dashboard", "Input → output explorer", "Data provenance"]
    )

    with dashboard_tab:
        st.subheader("Claim-level accuracy")
        first_row = st.columns(4)
        determinate = metrics["determinate"]
        total = metrics["total"]
        with first_row[0]:
            render_metric(
                "Determinate accuracy",
                f'{metrics["accuracy"]:.2%}' if metrics["accuracy"] is not None else "N/A",
                f'{metrics["correct"]} / {determinate} = C / (C + I)',
            )
        with first_row[1]:
            render_metric(
                "Determinate error rate",
                f'{metrics["error_rate"]:.2%}' if metrics["error_rate"] is not None else "N/A",
                f'{metrics["incorrect"]} / {determinate} = I / (C + I)',
            )
        with first_row[2]:
            render_metric(
                "Unsupported · all claims",
                f'{metrics["unsupported_rate"]:.2%}' if metrics["unsupported_rate"] is not None else "N/A",
                f'{metrics["unsupported"]} / {total} = U / N',
            )
        with first_row[3]:
            render_metric(
                "Needs review · all claims",
                f'{metrics["needs_review_rate"]:.2%}' if metrics["needs_review_rate"] is not None else "N/A",
                f'{metrics["needs_review"]} / {total} = R / N',
            )

        st.subheader("Correctness and error categories")
        left, right = st.columns(2)
        correctness_table = metrics["correctness_counts"].rename_axis(
            "Correctness"
        ).reset_index(name="Claims")
        error_table = metrics["error_counts"].rename_axis(
            "Error category"
        ).reset_index(name="Claims")
        with left:
            st.markdown("##### Correctness distribution")
            render_distribution_chart(correctness_table, "Correctness", "Claims")
            st.dataframe(correctness_table, hide_index=True, width="stretch")
        with right:
            st.markdown("##### Error-category distribution")
            render_distribution_chart(
                error_table.loc[error_table["Claims"].gt(0)],
                "Error category",
                "Claims",
            )
            st.dataframe(error_table, hide_index=True, width="stretch")

        st.subheader("Model-wise determinate accuracy")
        model_table = metrics["models"].copy()
        model_table["Accuracy"] = model_table["Accuracy"].map(
            lambda value: f"{value:.2%}" if pd.notna(value) else "N/A"
        )
        st.dataframe(model_table, hide_index=True, width="stretch")
        model_chart_data = metrics["models"].melt(
            id_vars="Model",
            value_vars=CORRECTNESS_LABELS,
            var_name="Correctness",
            value_name="Claims",
        )
        model_chart = (
            alt.Chart(model_chart_data)
            .mark_bar()
            .encode(
                x=alt.X("Model:N", sort=MODEL_LABELS),
                xOffset=alt.XOffset("Correctness:N", sort=CORRECTNESS_LABELS),
                y=alt.Y(
                    "Claims:Q",
                    scale=alt.Scale(
                        domain=[0, max(1, int(model_chart_data["Claims"].max()))]
                    ),
                    axis=alt.Axis(format="d"),
                ),
                color=alt.Color(
                    "Correctness:N",
                    sort=CORRECTNESS_LABELS,
                    scale=alt.Scale(
                        domain=CORRECTNESS_LABELS,
                        range=[
                            CORRECTNESS_CHART_COLORS[label]
                            for label in CORRECTNESS_LABELS
                        ],
                    ),
                    legend=alt.Legend(orient="bottom", columns=4),
                ),
                tooltip=[
                    alt.Tooltip("Model:N"),
                    alt.Tooltip("Correctness:N"),
                    alt.Tooltip("Claims:Q", format="d"),
                ],
            )
            .properties(height=280)
            .configure(
                background="#FFFFFF",
                axis={
                    "gridColor": "#E6E5DF",
                    "domainColor": "#D0D1CB",
                    "labelColor": "#4A554F",
                    "titleColor": "#37443D",
                },
                view={"stroke": None},
            )
        )
        st.altair_chart(model_chart, width="stretch", theme=None)
        st.caption(
            "The annotation CSV has no model_version column. Version labels shown in "
            "the paper or requested for the demo cannot be confirmed from these "
            "claim rows; see Data provenance for inventory version fields."
        )

    with explorer_tab:
        render_explorer(data)

    with provenance_tab:
        render_provenance(data, metrics)


def render_explorer(data: dict[str, object]) -> None:
    st.subheader("Trace a local image through the annotation pipeline")
    st.caption(
        "The panel joins the selected image, question bank, ground-truth CSV, "
        "annotation rows, and response-inventory share links by their stored IDs."
    )

    inventory = data["inventory"]
    image_index = data["image_index"]
    local_pilot_ids = sorted(
        set(inventory["image_id"].str.strip()) & set(image_index)
    )
    if not local_pilot_ids:
        st.info("No response-inventory image IDs currently resolve to local images.")
        return

    filters = st.columns(4)
    with filters[0]:
        category = st.selectbox("Category", CATEGORIES, key="explorer_category")
    category_image_ids = [
        image_id
        for image_id in local_pilot_ids
        if image_id.startswith(f"{category}_")
    ]
    if not category_image_ids:
        st.info(f"No local pilot images are available for {category}.")
        return
    with filters[1]:
        image_id = st.selectbox(
            "image_id", category_image_ids, key="explorer_image_id"
        )

    questions = data["questions"]
    category_questions = questions.loc[questions["category_id"].eq(category)].copy()
    category_questions = category_questions.sort_values("question_id")
    question_options = ["All category questions", "Unspecified question ID"] + (
        category_questions["question_id"].tolist()
    )
    with filters[2]:
        selected_question = st.selectbox(
            "question_id",
            question_options,
            index=2 if not category_questions.empty else 0,
            key="explorer_question_id",
        )
    with filters[3]:
        model = st.selectbox("Model", MODEL_LABELS, key="explorer_model")

    question_text = ""
    if selected_question == "All category questions":
        st.markdown(f"**Questions for {category}:**")
        st.dataframe(
            category_questions[["question_id", "question_bn"]],
            hide_index=True,
            width="stretch",
        )
    elif selected_question == "Unspecified question ID":
        st.info("No single question text is available for an unspecified question ID.")
    else:
        question_row = category_questions.loc[
            category_questions["question_id"].eq(selected_question)
        ]
        if not question_row.empty:
            question_text = question_row.iloc[0]["question_bn"]
            st.markdown(f"**{selected_question}**")
            st.write(question_text)

    image_path = Path(image_index[image_id])
    image_col, input_col = st.columns([1, 1.15])
    with image_col:
        st.markdown("#### Input image")
        st.image(str(image_path), caption=f"{image_id} · {image_path.parent.name}")
        if image_path.parent.name != category:
            st.warning(
                f"This image is stored under {image_path.parent.name}, not its "
                f"ID category folder ({category}). It is shown by exact image_id."
            )

    truth_rows = data["ground_truth"].loc[
        data["ground_truth"]["image_id"].str.strip().eq(image_id)
    ]
    with input_col:
        st.markdown("#### Ground-truth record")
        if truth_rows.empty:
            st.warning(
                "No exact image_id row exists in cultural_ground_truth.csv. "
                "The app does not infer or remap a record."
            )
        else:
            truth = truth_rows.iloc[0]
            for label, field in (
                ("Correct object", "correct_object"),
                ("Correct function", "correct_function"),
                ("Cultural origin", "cultural_origin"),
                ("Visual features", "visual_features"),
                ("Verified source", "verified_source"),
            ):
                st.markdown(f"**{label}**")
                st.write(truth[field] or "Not recorded")

    st.divider()
    st.markdown("#### Live Gemini image response")
    st.caption(
        "This sends the selected local image and the exact selected question to "
        "Google Gemini. The response is kept in this browser session and is not "
        "included in the paper-wide metrics. Clicking the button uses API quota "
        "and may incur charges under your Google plan."
    )
    st.caption(
        "Live model: Gemini 3.5 Flash-Lite. Google deprecates Gemini 2.5 Flash "
        "and routes that model ID to this replacement, so live results are not "
        "a reproduction of the original 2.5 model."
    )
    try:
        api_keys = configured_gemini_keys()
    except ValueError as error:
        api_keys = []
        st.error(f"Gemini key configuration error: {error}")

    if api_keys:
        st.caption(
            f"{len(api_keys)} Gemini key slot(s) configured. The first is used; "
            "another is tried only if the first is unauthorized (HTTP 401), never "
            "to bypass a rate limit."
        )
    else:
        st.info("Add Gemini keys in .streamlit/secrets.toml to enable live responses.")

    has_specific_question = bool(question_text.strip())
    if not has_specific_question:
        st.info("Select a specific question_id above before running Gemini.")
    if st.button(
        "Run Gemini on this image",
        key="run_live_gemini",
        disabled=not api_keys or not has_specific_question,
    ):
        with st.spinner("Sending the image and question to Gemini..."):
            try:
                live_answer = call_gemini_with_auth_fallback(
                    image_path, question_text, api_keys
                )
            except GeminiRequestError as error:
                st.error(str(error))
            except (FileNotFoundError, ValueError) as error:
                st.error(f"Could not prepare the Gemini request: {error}")
            else:
                st.session_state["live_gemini_result"] = {
                    "image_id": image_id,
                    "question_id": selected_question,
                    "model": GEMINI_MODEL_ID,
                    "text": live_answer,
                }

    current_signature = (image_id, selected_question, GEMINI_MODEL_ID)
    live_result = st.session_state.get("live_gemini_result")
    if (
        live_result
        and (
            live_result["image_id"],
            live_result["question_id"],
            live_result["model"],
        )
        == current_signature
    ):
        st.markdown("##### Live model answer")
        st.write(live_result["text"])
        st.caption(
            "Review factual claims against the ground-truth fields above. "
            "The model does not score itself."
        )
        review_key = f"{image_id}::{selected_question}::{GEMINI_MODEL_ID}"
        reviews_by_selection = st.session_state.setdefault("live_demo_reviews", {})
        with st.form("live_claim_review_form", clear_on_submit=True):
            claim_text = st.text_area(
                "Atomic claim from the answer",
                placeholder="Enter one factual claim to review",
            )
            correctness = st.selectbox("Your review", CORRECTNESS_LABELS)
            error_category = st.selectbox(
                "Error category",
                ERROR_CATEGORY_ORDER,
            )
            evidence = st.text_area(
                "Evidence or reason",
                placeholder="Explain how the claim compares with the source record",
            )
            submitted = st.form_submit_button("Add reviewed claim")

        if submitted:
            if not claim_text.strip() or not evidence.strip():
                st.error("Enter both an atomic claim and its evidence or reason.")
            else:
                reviews_by_selection.setdefault(review_key, []).append(
                    {
                        "claim": claim_text.strip(),
                        "correctness": correctness,
                        "error_category": error_category,
                        "evidence_or_reason": evidence.strip(),
                    }
                )

        live_reviews = reviews_by_selection.get(review_key, [])
        if live_reviews:
            review_counts = pd.Series(
                [row["correctness"] for row in live_reviews]
            ).value_counts().reindex(CORRECTNESS_LABELS, fill_value=0)
            live_correct = int(review_counts["Correct"])
            live_incorrect = int(review_counts["Incorrect"])
            live_unsupported = int(review_counts["Unsupported"])
            live_needs_review = int(review_counts["Needs Review"])
            live_total = len(live_reviews)
            live_determinate = live_correct + live_incorrect
            review_metrics = st.columns(4)
            with review_metrics[0]:
                st.metric(
                    "Live sample accuracy",
                    f"{live_correct / live_determinate:.2%}"
                    if live_determinate
                    else "N/A",
                )
                st.caption(
                    f"{live_correct} / {live_determinate} = C / (C + I)"
                )
            with review_metrics[1]:
                st.metric(
                    "Live sample error rate",
                    f"{live_incorrect / live_determinate:.2%}"
                    if live_determinate
                    else "N/A",
                )
                st.caption(
                    f"{live_incorrect} / {live_determinate} = I / (C + I)"
                )
            with review_metrics[2]:
                st.metric(
                    "Live sample unsupported",
                    f"{live_unsupported / live_total:.2%}",
                )
                st.caption(f"{live_unsupported} / {live_total} = U / N")
            with review_metrics[3]:
                st.metric(
                    "Live sample needs review",
                    f"{live_needs_review / live_total:.2%}",
                )
                st.caption(f"{live_needs_review} / {live_total} = R / N")
            st.dataframe(
                pd.DataFrame(live_reviews),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "These manually reviewed claims are session-only. They are not "
                "written to the project CSV or mixed into the paper metrics."
            )

    st.divider()
    st.markdown("#### Output annotations and response-inventory links")
    st.caption(
        "These are claim/evidence records from response_annotations.csv, not "
        "transcripts. The inventory currently contains no response text."
    )

    annotations = data["annotations"]
    selected_rows = annotations.loc[
        annotations["image_id"].str.strip().eq(image_id)
        & annotations["model_canonical"].eq(model)
    ].copy()
    if selected_question == "Unspecified question ID":
        selected_rows = selected_rows.loc[
            selected_rows["question_id"].str.strip().eq("")
        ]
    elif selected_question != "All category questions":
        selected_rows = selected_rows.loc[
            selected_rows["question_id"].map(
                lambda value: question_id_matches(value, selected_question)
            )
        ]

    if selected_rows.empty:
        st.info("No claim annotation rows match this image/model/question selection.")
    else:
        st.caption(f"{len(selected_rows)} matching annotation row(s)")
        for row in selected_rows.itertuples(index=False):
            with st.container(border=True):
                st.markdown(f"**{row.annotation_id} · {row.model_canonical}**")
                badge_background, badge_foreground = CORRECTNESS_BADGE_COLORS.get(
                    row.correctness, ("#ecebe7", "#44443f")
                )
                st.markdown(
                    f'<span style="display:inline-block;padding:3px 10px;'
                    f'border-radius:999px;background:{badge_background};'
                    f'color:{badge_foreground};font-weight:700;">'
                    f'{html.escape(row.correctness)}</span>'
                    f'&nbsp; <span style="color:#565650;">'
                    f'Error category: {html.escape(row.error_category_canonical)}'
                    f"</span>",
                    unsafe_allow_html=True,
                )
                if row.question_id.strip():
                    st.caption(f"Stored question_id: {row.question_id}")
                else:
                    st.caption("Stored question_id: blank")
                st.write(row.claim or "No claim text recorded.")
                st.markdown("**Evidence or reason**")
                st.write(row.evidence_or_reason or "Not recorded")

    share_rows = inventory.loc[
        inventory["image_id"].str.strip().eq(image_id)
        & inventory["model_name"].map(canonical_model).eq(model)
    ]
    links = [
        (row.response_id, row.URL.strip())
        for row in share_rows.itertuples(index=False)
        if valid_web_url(row.URL)
    ]
    if links:
        link_columns = st.columns(min(len(links), 3))
        for index, (response_id, url) in enumerate(links):
            with link_columns[index % len(link_columns)]:
                st.link_button(f"Open share URL · {response_id}", url)
    else:
        st.info("No valid share URL is recorded for this image/model pair.")


def run_sanity_check() -> None:
    data = load_project_data()
    metrics = calculate_metrics(data)
    if metrics["correctness_counts"].sum() != metrics["total"]:
        raise AssertionError("Correctness counts do not sum to the recognized total.")
    if metrics["error_counts"].sum() != metrics["total"]:
        raise AssertionError("Error categories do not sum to the recognized total.")
    if metrics["annotation_synthetic_language_rows"] > metrics["total"]:
        raise AssertionError("Synthetic-language count exceeds the annotation total.")

    report = {
        "source_files": {name: path.as_posix() for name, path in CSV_FILES.items()},
        "excluded_synthetic_marker_rows": data["marker_rows_excluded"],
        "excluded_synthetic_marker_rows_by_file": data[
            "marker_rows_excluded_by_file"
        ],
        "annotation_rows": metrics["annotation_rows"],
        "correctness": metrics["correctness_counts"].to_dict(),
        "determinate_accuracy": {
            "numerator": metrics["correct"],
            "denominator": metrics["determinate"],
            "rate": metrics["accuracy"],
        },
        "determinate_error_rate": {
            "numerator": metrics["incorrect"],
            "denominator": metrics["determinate"],
            "rate": metrics["error_rate"],
        },
        "unsupported_rate": metrics["unsupported_rate"],
        "needs_review_rate": metrics["needs_review_rate"],
        "errors": metrics["error_counts"].to_dict(),
        "models": metrics["models"].to_dict(orient="records"),
        "provenance": {
            key: metrics[key]
            for key in (
                "metadata_records",
                "matched_metadata_images",
                "category_correct_metadata_images",
                "inventory_records",
                "inventory_unique_images",
                "pilot_images_with_local_files",
                "ground_truth_records",
                "ground_truth_images_with_local_files",
                "annotation_synthetic_language_rows",
                "inventory_transcripts",
            )
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_sanity_check()
    else:
        try:
            loaded_data = load_project_data()
        except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
            st.set_page_config(page_title="BanglaMaterial-Bench | Data error")
            st.error(f"Could not load project data: {error}")
            st.stop()
        render_dashboard(loaded_data, calculate_metrics(loaded_data))
