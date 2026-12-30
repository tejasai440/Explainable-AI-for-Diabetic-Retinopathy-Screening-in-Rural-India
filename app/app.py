
"""Flask application for local diabetic retinopathy screening.

Run from the project root:
    python app/app.py

Open:
    http://127.0.0.1:5000

This is a research prototype, not a clinically validated diagnostic system.
"""

import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import cv2
from flask import (
    Flask,
    abort,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from drxai.config import GRADES  # noqa: E402
from drxai.inference import Screener, read_image  # noqa: E402
from drxai.preprocess import quality_check  # noqa: E402


MODEL_PATH = Path(
    os.environ.get("DR_MODEL", ROOT / "models" / "best_model.pt")
)
RESULTS = Path(
    os.environ.get("DR_RESULTS", ROOT / "app" / "results")
)

ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

_screener = None


def screener():
    """Load the model once and reuse it for subsequent requests."""
    global _screener

    if _screener is None and MODEL_PATH.exists():
        _screener = Screener(MODEL_PATH)

    return _screener


def render_error(message, code=400):
    """Render the upload page with a helpful error message."""
    return (
        render_template(
            "index.html",
            model_ready=MODEL_PATH.exists(),
            model_path=MODEL_PATH,
            error=message,
        ),
        code,
    )


@app.get("/")
def index():
    return render_template(
        "index.html",
        model_ready=MODEL_PATH.exists(),
        model_path=MODEL_PATH,
        error=None,
    )


@app.post("/screen")
def screen():
    """Validate an uploaded image, then run the DR screening pipeline."""
    if screener() is None:
        return render_error(
            "No trained model was found. Copy best_model.pt into the models folder.",
            503,
        )

    uploaded = request.files.get("image")

    if not uploaded or not uploaded.filename:
        return render_error("Choose a retinal photograph before screening.")

    if Path(uploaded.filename).suffix.lower() not in ALLOWED:
        return render_error(
            "Unsupported file type. Upload a PNG, JPG, BMP or TIFF image."
        )

    try:
        img = read_image(uploaded.read())
    except ValueError:
        return render_error(
            "The file could not be opened as an image. Check the file and try again."
        )

    # Run preliminary checks BEFORE model inference.
    warnings = quality_check(img)

    invalid_messages = [
        warning
        for warning in warnings
        if warning.startswith("INVALID_FUNDUS:")
    ]

    if invalid_messages:
        return render_error(
            "This image did not pass the preliminary retinal-image checks. "
            "No DR prediction was generated. Please upload a retinal fundus "
            "photograph. If this is a genuine retinal image, the heuristic "
            "may have rejected it; try another image or review the validation."
        )

    try:
        result = screener().screen(img)
    except ValueError:
        return render_error(
            "The image could not be processed. Please try another image."
        )

    rid = uuid.uuid4().hex[:12]
    out = RESULTS / rid
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(out / "processed.png"),
        cv2.cvtColor(result["processed"], cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(out / "heatmap.png"),
        cv2.cvtColor(result["heatmap"], cv2.COLOR_RGB2BGR),
    )

    record = {
        "id": rid,
        "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "patient": {
            key: request.form.get(key, "").strip()[:80]
            for key in ("name", "patient_id", "age", "sex", "eye")
        },
        "screened_by": request.form.get("screened_by", "").strip()[:80],
        "report": result["report"],
    }

    (out / "record.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    return redirect(url_for("result", rid=rid))


def _load(rid):
    """Load a saved report using its generated identifier."""
    if not rid.isalnum():
        abort(404)

    report_path = RESULTS / rid / "record.json"

    if not report_path.exists():
        abort(404)

    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/result/<rid>")
def result(rid):
    return render_template(
        "result.html",
        r=_load(rid),
        grades=GRADES,
    )


@app.get("/result/<rid>/<name>")
def result_file(rid, name):
    _load(rid)

    if name not in ("processed.png", "heatmap.png"):
        abort(404)

    return send_from_directory(RESULTS / rid, name)


@app.errorhandler(413)
def too_large(error):
    return render_error(
        "The image is larger than 25 MB. Export a smaller copy and upload it again.",
        413,
    )


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
