import time
import fitz
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pathlib import Path
from uuid import uuid4
from uuid import UUID
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Document
from sqlalchemy import func, select, or_
from ai_service import analyze_document, analyze_document_groq
import os


app = FastAPI(
    title="MedDocs AI API",
    description="Intelligent Medical Document Management",
    version="1.0.0"
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@app.get("/")
def root():
    return {
        "message": "Welcome to MedDocs AI API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    db = SessionLocal()

    try:
        document = db.get(Document, document_id)

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        file_path = document.file_path

        db.delete(document)
        db.commit()

        if file_path and os.path.exists(file_path):
            os.remove(file_path)

        return {
            "message": "Document deleted successfully",
            "document_id": document_id
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum size is 20 MB."
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
        )

    document_id = str(uuid4())
    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    # Save PDF to disk
    file_path.write_bytes(content)

    # Save metadata to PostgreSQL
    db = SessionLocal()

    try:
        document = Document(
            id=document_id,
            filename=file.filename,
            file_path=str(file_path),
            size_bytes=len(content),
            status="uploaded"
        )

        db.add(document)
        db.commit()

        return {
            "message": "Document uploaded successfully",
            "document_id": document_id,
            "filename": file.filename,
            "size_bytes": len(content),
            "status": "uploaded"
        }

    except Exception:
        db.rollback()
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save document metadata"
        )

    finally:
        db.close()




@app.get("/documents/{document_id}/extract")
def extract_document_text(document_id: str):

    # Provjera ID-a dokumenta
    try:
        document_id = str(uuid4()) if False else str(
            __import__("uuid").UUID(document_id)
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID"
        )

    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    # Otvaranje PDF dokumenta
    try:
        with fitz.open(file_path) as pdf:

            pages = []

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text")

                pages.append({
                    "page": page_number,
                    "text": text
                })

            full_text = "\n".join(
                page["text"] for page in pages
            )

            return {
                "document_id": document_id,
                "filename": file_path.name,
                "total_pages": len(pdf),
                "total_characters": len(full_text),
                "pages": pages,
                "status": "extracted" if full_text.strip() else "no_text_found"
            }

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Could not read PDF document"
        )




@app.get("/documents")
def list_documents(
    search: str | None = Query(default=None, max_length=100),
    document_type: str | None = None,
    status: str | None = None,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100)
):  

    db = SessionLocal()

    try:
        query = select(Document)

        # Search by filename
        if search:
            query = query.where(
                Document.filename.ilike(f"%{search}%")
            )


        # Filter by document type
        if document_type:
            query = query.where(
                Document.document_type == document_type
            )

        # Filter by processing status
        if status:
            query = query.where(
                Document.status == status
            )


        # Count matching documents before pagination
        total = db.scalar(
            select(func.count()).select_from(query.subquery())
        )

        documents = db.scalars(
            query.order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        ).all()

        return {
            "total": total,
            "skip": skip,
            "limit": limit,
            "documents": [
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "size_bytes": doc.size_bytes,
                    "total_pages": doc.total_pages,
                    "status": doc.status,
                    "created_at": doc.created_at,
                    "document_type": doc.document_type,
                    "classification_confidence": doc.classification_confidence,
                    "summary": doc.summary,
                    "extracted_data": doc.extracted_data
                }
                for doc in documents
            ]
        }

    finally:
        db.close()


@app.get("/documents/{document_id}")
def get_document(document_id: str):

    db = SessionLocal()

    try:
        document = db.get(Document, document_id)

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        return {
            "id": document.id,
            "filename": document.filename,
            "size_bytes": document.size_bytes,
            "total_pages": document.total_pages,
            "status": document.status,
            "created_at": document.created_at,
            "document_type": document.document_type,
            "classification_confidence": document.classification_confidence,
            "summary": document.summary,
            "extracted_data": document.extracted_data
        }

    finally:
        db.close()


@app.post("/documents/{document_id}/process")
def process_document(document_id: str):

    try:
        document_id = str(UUID(document_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID"
        )

    db = SessionLocal()

    try:
        document = db.get(Document, document_id)

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        file_path = Path(document.file_path)

        if not file_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="PDF file not found"
            )

        document.status = "processing"
        db.commit()

        start_time = time.perf_counter()

        # Step 1: Extract PDF text
        try:
            with fitz.open(str(file_path)) as pdf:

                pages = []

                for page_number, page in enumerate(pdf, start=1):
                    page_text = page.get_text("text")

                    pages.append(
                        f"--- Page {page_number} ---\n{page_text}"
                    )

                extracted_text = "\n\n".join(pages)
                total_pages = len(pdf)

        except Exception:
            document.status = "extraction_failed"
            db.commit()

            raise HTTPException(
                status_code=422,
                detail="PDF text extraction failed"
            )

        document.total_pages = total_pages
        document.extracted_text = extracted_text
        document.status = "extracted"
        db.commit()


        # Step 2: Analyze document using Gemini
        try:
            ai_start = time.perf_counter()
            # ai_result = analyze_document(extracted_text)  # (gemini)
            # ai_result = analyze_document_ollama(extracted_text) #ollama local on this server
            ai_result = analyze_document_groq(extracted_text)

            ai_duration = time.perf_counter() - ai_start
            print(f"Gemini processing time: {ai_duration:.2f} seconds") 

            document.document_type = ai_result["document_type"]
            document.classification_confidence = ai_result["classification_confidence"]
            document.summary = ai_result["summary"]
            document.status = "processed"
            document.extracted_data = ai_result.get("extracted_data")

            db.commit()

        except Exception as e:
            import traceback

            print("AI ERROR:", repr(e))
            traceback.print_exc()   

            document.status = "ai_failed"
            db.commit()

            raise HTTPException(
                status_code=502,
                detail="AI document analysis failed"
            )


        total_duration = time.perf_counter() - start_time
        print(f"Total processing time: {total_duration:.2f} seconds")


        return {
            "document_id": document.id,
            "filename": document.filename,
            "total_pages": document.total_pages,
            "total_characters": len(extracted_text),
            "document_type": document.document_type,
            "classification_confidence": document.classification_confidence,
            "summary": document.summary,
            "status": document.status
        }

    finally:
        db.close()