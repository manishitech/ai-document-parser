from __future__ import annotations

import csv
import hashlib
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional, Union
from fastapi.security import APIKeyHeader
from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, File, HTTPException, UploadFile, Security, status
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import hmac

load_dotenv()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("invoice-api")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    # Optional: enables header auth if set
    fastapi_api_key: str = os.getenv("FASTAPI_API_KEY", "")
    models: list[str] = [
        m.strip()
        for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
        if m.strip()
    ]
    max_upload_bytes: int = int(
        os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    allowed_extensions: set[str] = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}

    base_dir: Path = Path(
        os.getenv("BASE_DIR", r"D:\Manish\Learning\PlayGround\ai-document-parser")
    )

    @property
    def incoming_dir(self) -> Path:
        return Path(os.getenv("INCOMING_DIR", str(self.base_dir / "incoming")))

    @property
    def archive_dir(self) -> Path:
        return Path(os.getenv("ARCHIVE_DIR", str(self.base_dir / "archive")))

    @property
    def failed_dir(self) -> Path:
        return Path(os.getenv("FAILED_DIR", str(self.base_dir / "failed")))

    @property
    def output_csv(self) -> Path:
        return Path(os.getenv("OUTPUT_CSV", str(self.base_dir / "output" / "invoices.csv")))


settings = Settings()
CSV_LOCK = threading.Lock()
CSV_FIELDNAMES = [
    "source_file",
    "vendor_name",
    "invoice_number",
    "total_amount",
    "due_date",
]

app = FastAPI(
    title="Invoice API",
    description="API for extracting, appending, and archiving invoices",
    version="1.1.0",
)

_gemini_client: Optional[genai.Client] = None

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    expected_key = os.getenv("FASTAPI_API_KEY") or settings.fastapi_api_key
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="FASTAPI_API_KEY is not configured",
        )
    if not api_key or not hmac.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return api_key


def get_gemini_client() -> genai.Client:
    global _gemini_client
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=500, detail="GEMINI_API_KEY is not configured")
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=settings.gemini_api_key)
    return _gemini_client


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class InvoiceData(BaseModel):
    vendor_name: str = Field(..., description="Vendor issuing the invoice")
    invoice_number: str = Field(..., description="Unique invoice identifier")
    total_amount: float = Field(..., description="Total amount due")
    due_date: Optional[str] = Field(
        None, description="Due date in YYYY-MM-DD format")


class InvoiceRecord(InvoiceData):
    source_file: Optional[str] = None


class ArchiveRequest(BaseModel):
    filename: str
    target: str = Field(default="archive", pattern="^(archive|failed)$")


class AppendResponse(BaseModel):
    status: str
    appended: int
    skipped_duplicates: int
    file: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_filename(raw_name: str) -> str:
    name = Path(raw_name).name
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return name


def _infer_mime_type(filename: str, content_type: Optional[str]) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(settings.allowed_extensions)}",
        )
    if content_type:
        return content_type
    mapping = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".txt": "text/plain",
    }
    return mapping[ext]


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(token in msg for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))


def _extract_with_gemini(content: bytes, mime_type: str) -> InvoiceData:
    client = get_gemini_client()
    last_error: Optional[Exception] = None

    for model_name in settings.models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(
                            data=content, mime_type=mime_type),
                        (
                            "Extract the structured invoice details from this document. "
                            "Normalize dates to YYYY-MM-DD when possible."
                        ),
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=InvoiceData,
                        temperature=0,
                    ),
                )
                parsed = response.parsed
                if parsed is None:
                    raise ValueError("Model returned empty structured output")
                logger.info("Parsed invoice using model=%s", model_name)
                return parsed
            except Exception as exc:
                last_error = exc
                if _is_transient_error(exc):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                logger.warning(
                    "Model %s failed permanently: %s", model_name, exc)
                break

    raise HTTPException(
        status_code=503,
        detail=f"LLM extraction failed across models: {last_error}",
    )


def _move_from_incoming(filename: str, destination_dir: Path) -> Path:
    safe_name = _safe_filename(filename)
    src = settings.incoming_dir / safe_name
    if not src.exists():
        raise HTTPException(
            status_code=404, detail=f"File not found: {safe_name}")

    destination_dir.mkdir(parents=True, exist_ok=True)
    dst = destination_dir / safe_name
    if dst.exists():
        stamp = int(time.time())
        dst = destination_dir / f"{src.stem}_{stamp}{src.suffix}"

    shutil.move(str(src), str(dst))
    return dst


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/parse-invoice-file",
    response_model=InvoiceData,
    dependencies=[Depends(verify_api_key)],
)
async def parse_invoice_file(file: UploadFile = File(...)):
    safe_name = _safe_filename(file.filename or "upload.txt")
    mime_type = _infer_mime_type(safe_name, file.content_type)

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413, detail="Uploaded file exceeds size limit")

    sha256 = hashlib.sha256(content).hexdigest()[:12]
    logger.info("Parsing file=%s sha256=%s mime=%s",
                safe_name, sha256, mime_type)
    return _extract_with_gemini(content, mime_type)


@app.post(
    "/parse-invoices",
    response_model=InvoiceData,
    dependencies=[Depends(verify_api_key)],
)
def parse_invoices(raw_text: str):
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="raw_text cannot be empty")
    return _extract_with_gemini(raw_text.encode("utf-8"), "text/plain")


@app.post("/archive-file", dependencies=[Depends(verify_api_key)])
def archive_file(req: ArchiveRequest):
    target_dir = settings.failed_dir if req.target == "failed" else settings.archive_dir
    dst = _move_from_incoming(req.filename, target_dir)
    return {"status": req.target, "file": dst.name, "path": str(dst)}


@app.post(
    "/append-invoice",
    response_model=AppendResponse,
    dependencies=[Depends(verify_api_key)],
)
def append_invoice(
    payload: Union[list[InvoiceRecord], InvoiceRecord] = Body(...),
):
    records = payload if isinstance(payload, list) else [payload]
    if not records:
        raise HTTPException(
            status_code=400, detail="No invoice records provided")

    with CSV_LOCK:
        output_csv = settings.output_csv
        output_csv.parent.mkdir(parents=True, exist_ok=True)

        existing_rows: list[dict[str, str]] = []
        file_exists = output_csv.exists() and output_csv.stat().st_size > 0
        if file_exists:
            with output_csv.open("r", newline="", encoding="utf-8") as f:
                existing_rows = list(csv.DictReader(f))

        seen_keys = {
            (
                (r.get("vendor_name") or "").strip().lower(),
                (r.get("invoice_number") or "").strip().lower(),
            )
            for r in existing_rows
            if (r.get("vendor_name") or r.get("invoice_number"))
        }

        to_append: list[dict[str, object]] = []
        skipped = 0
        for rec in records:
            key = (rec.vendor_name.strip().lower(),
                   rec.invoice_number.strip().lower())
            if key in seen_keys:
                skipped += 1
                continue
            seen_keys.add(key)
            to_append.append(rec.model_dump())

        # Rewrite only if an existing CSV has a different header; otherwise true append.
        needs_header_sync = False
        if file_exists:
            with output_csv.open("r", newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), None)
                needs_header_sync = bool(header and header != CSV_FIELDNAMES)

        if needs_header_sync:
            merged = existing_rows + to_append
            with output_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(merged)
        elif to_append:
            with output_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
                if not file_exists:
                    writer.writeheader()
                writer.writerows(to_append)

    return AppendResponse(
        status="ok",
        appended=len(to_append),
        skipped_duplicates=skipped,
        file=str(output_csv),
    )
