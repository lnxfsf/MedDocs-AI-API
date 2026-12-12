import time
import uuid
import fitz
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Depends, status
from pathlib import Path
from uuid import uuid4
from uuid import UUID
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Document, User, Activity
from sqlalchemy import func, select, or_
from ai_service import analyze_document, analyze_document_groq
import os
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware

from schemas import UserRegister, Token
from auth import get_current_user, hash_password, verify_password, create_access_token
from fastapi.responses import FileResponse
from activity import log_activity
from rag_service import index_document, delete_document_vectors, search_document_chunks


from pydantic import BaseModel, Field

from ai_service import (
    analyze_document,
    analyze_document_groq,
    answer_question_groq,
)


app = FastAPI(
    title="MedDocs AI API",
    description="Intelligent Medical Document Management",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class BulkDeleteRequest(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=100)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@app.post("/auth/register", status_code=201)
def register(user_data: UserRegister):
    db = SessionLocal()

    try:
        existing_user = db.scalar(
            select(User).where(User.email == user_data.email.lower())
        )

        if existing_user:
            raise HTTPException(
                status_code=409,
                detail="Email is already registered"
            )

        new_user = User(
            id=str(uuid.uuid4()),
            email=user_data.email.lower(),
            hashed_password=hash_password(user_data.password)
        )

        db.add(new_user)
        db.commit()

        return {"message": "User registered successfully"}

    finally:
        db.close()


@app.post("/auth/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    db = SessionLocal()

    try:
        user = db.scalar(
            select(User).where(
                User.email == form_data.username.lower()
            )
        )
    
        if not user or not verify_password(
            form_data.password,
            user.hashed_password
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid email or password"
            )

        access_token = create_access_token(user.id)

        return {
            "access_token": access_token,
            "token_type": "bearer"
        }

    finally:
        db.close()

@app.get("/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email
    }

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
def delete_document(document_id: str, current_user: User = Depends(get_current_user)):

    db = SessionLocal()

    try:
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id
            )
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        file_path = document.file_path
        filename = document.filename

        try:
            delete_document_vectors(document_id=document.id, user_id=current_user.id)
        except Exception as error:
            print(f"QDRANT DELETE ERROR: {error!r}")

        # Log deletion activity before deleting the document
        log_activity(
            db=db,
            user_id=current_user.id,
            category="documents",
            action="delete",
            description=f"{filename} deleted",
            document_id=document.id
        )

        # Ensure activity is inserted before deleting the document
        db.flush()
        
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



@app.post("/documents/bulk-delete")
def bulk_delete_documents(
    request: BulkDeleteRequest,
    current_user: User = Depends(get_current_user)
):
    db = SessionLocal()


    try:
        document_ids = list(set(request.document_ids))

        documents = db.scalars(
            select(Document).where(
                Document.id.in_(document_ids),
                Document.user_id == current_user.id
            )
        ).all()

        # Require all requested documents to belong to the user
        if len(documents) != len(document_ids):
            raise HTTPException(
                status_code=404,
                detail="One or more documents were not found"
            )

        file_paths = []

        for document in documents:
            file_paths.append(document.file_path)

            try:
                delete_document_vectors(
                    document_id=document.id,
                    user_id=current_user.id,
                )
            except Exception as error:
                print(f"QDRANT DELETE ERROR: {error!r}")

            log_activity(
                db=db,
                user_id=current_user.id,
                category="documents",
                action="delete",
                description=f"{document.filename} deleted",
                document_id=document.id
            )

        # Insert activity records before deleting documents
        db.flush()

        for document in documents:
            db.delete(document)

        db.commit()

        # Delete physical PDF files after successful DB commit
        for file_path in file_paths:
            if file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError as error:
                    print(f"FILE DELETE ERROR: {error}")

        return {
            "message": "Documents deleted successfully",
            "deleted_count": len(documents),
            "document_ids": document_ids
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


@app.get("/documents/{document_id}/file")
def get_document_file(
    document_id: str,
    current_user: User = Depends(get_current_user)
):
    db = SessionLocal()

    try:
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id
            )
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        file_path = Path(document.file_path)

        if not file_path.exists():
            raise HTTPException(
                status_code=404,
                detail="PDF file not found"
            )

        return FileResponse(
            path=file_path,
            media_type="application/pdf",
            filename=document.filename,
            content_disposition_type="inline"
        )

    finally:
        db.close()



@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...),
                          current_user: User = Depends(get_current_user)):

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
            user_id=current_user.id, 
            filename=file.filename,
            file_path=str(file_path),
            size_bytes=len(content),
            status="uploaded"
        )

        db.add(document)
        # Execute INSERT for Document, but don't commit yet
        db.flush()

        log_activity(
            db=db,
            user_id=current_user.id,
            category="documents",
            action="upload",
            description=f"{file.filename} uploaded",
            document_id=document_id
        )


        db.commit()

        return {
            "message": "Document uploaded successfully",
            "document_id": document_id,
            "filename": file.filename,
            "size_bytes": len(content),
            "status": "uploaded"
        }

    except Exception as e:
        db.rollback()
        file_path.unlink(missing_ok=True)

        print(f"UPLOAD ERROR: {repr(e)}")   
        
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
    limit: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    sort_by: str = "created_at",
    order: str = "desc",
):  

    db = SessionLocal()

    try:
        query = select(Document).where(
            Document.user_id == current_user.id
        )   

        # Search by filename
        if search:
            query = query.where(
                Document.filename.ilike(f"%{search.strip()}%")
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

        # Allowed sorting fields
        sort_columns = {
            "created_at": Document.created_at,
            "filename": Document.filename,
        }

        if sort_by not in sort_columns:
            raise HTTPException(
                status_code=400,
                detail="Invalid sort field"
            )

        if order not in ["asc", "desc"]:
            raise HTTPException(
                status_code=400,
                detail="Invalid sort order"
            )

        sort_column = sort_columns[sort_by]

        if order == "asc":
            query = query.order_by(sort_column.asc())
        else:
            query = query.order_by(sort_column.desc())

        documents = db.scalars(
            query.offset(skip)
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
def get_document(document_id: str, current_user: User = Depends(get_current_user)):

    db = SessionLocal()

    try:
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id
            )
        )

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
def process_document(document_id: str, current_user: User = Depends(get_current_user)):

    try:
        document_id = str(UUID(document_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID"
        )

    db = SessionLocal()

    try:
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id
            )
        )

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

        log_activity(
            db=db,
            user_id=current_user.id,
            category="processing",
            action="started",
            description=f"Processing started for {document.filename}",
            document_id=document.id
        )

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

            log_activity(
                db=db,
                user_id=current_user.id,
                category="processing",
                action="extraction_failed",
                description=f"PDF text extraction failed for {document.filename}",
                document_id=document.id
            )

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

            indexed_chunks = 0
            rag_indexed = False
            try:
                indexed_chunks = index_document(
                    document_id=document.id,
                    user_id=current_user.id,
                    filename=document.filename,
                    document_type=document.document_type,
                    extracted_text=extracted_text,
                )
                rag_indexed = indexed_chunks > 0
                log_activity(
                    db=db,
                    user_id=current_user.id,
                    category="rag",
                    action="indexed",
                    description=f"{indexed_chunks} text chunks indexed for {document.filename}",
                    document_id=document.id,
                )
            except Exception as error:
                print(f"RAG INDEX ERROR: {error!r}")
                log_activity(
                    db=db,
                    user_id=current_user.id,
                    category="rag",
                    action="index_failed",
                    description=f"RAG indexing failed for {document.filename}",
                    document_id=document.id,
                )


            log_activity(
                db=db,
                user_id=current_user.id,
                category="ai",
                action="completed",
                description=f"AI analysis completed for {document.filename}",
                document_id=document.id
            )


            db.commit()

        except Exception as e:
            import traceback

            print("AI ERROR:", repr(e))
            traceback.print_exc()   

            document.status = "ai_failed"

            log_activity(
                db=db,
                user_id=current_user.id,
                category="ai",
                action="failed",
                description=f"AI analysis failed for {document.filename}",
                document_id=document.id
            )

            db.commit()

            raise HTTPException(
                status_code=502,
                detail="AI document analysis failed"
            )


        total_duration = time.perf_counter() - start_time
        print(f"Total processing time: {total_duration:.2f} seconds")

        log_activity(
            db=db,
            user_id=current_user.id,
            category="processing",
            action="completed",
            description=f"Processing completed for {document.filename}",
            document_id=document.id
        )

        db.commit()

        return {
            "document_id": document.id,
            "filename": document.filename,
            "total_pages": document.total_pages,
            "total_characters": len(extracted_text),
            "document_type": document.document_type,
            "classification_confidence": document.classification_confidence,
            "summary": document.summary,
            "status": document.status,
            "rag_indexed": rag_indexed,
            "indexed_chunks": indexed_chunks,
        }

    finally:
        db.close()


@app.post("/documents/{document_id}/index")
def reindex_document(document_id: str, current_user: User = Depends(get_current_user)):
    try:
        document_id = str(UUID(document_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID")

    db = SessionLocal()
    try:
        document = db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id,
            )
        )
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if not document.extracted_text:
            raise HTTPException(status_code=409, detail="Document has no extracted text")

        try:
            indexed_chunks = index_document(
                document_id=document.id,
                user_id=current_user.id,
                filename=document.filename,
                document_type=document.document_type,
                extracted_text=document.extracted_text,
            )
        except Exception as error:
            print(f"RAG INDEX ERROR: {error!r}")
            log_activity(
                db=db,
                user_id=current_user.id,
                category="rag",
                action="index_failed",
                description=f"RAG indexing failed for {document.filename}",
                document_id=document.id,
            )
            db.commit()
            raise HTTPException(status_code=503, detail="Document indexing failed")

        log_activity(
            db=db,
            user_id=current_user.id,
            category="rag",
            action="indexed",
            description=f"{indexed_chunks} text chunks indexed for {document.filename}",
            document_id=document.id,
        )
        db.commit()
        return {
            "document_id": document.id,
            "filename": document.filename,
            "indexed_chunks": indexed_chunks,
            "rag_indexed": indexed_chunks > 0,
        }
    finally:
        db.close()


@app.get("/activities")
def list_activities(
    skip: int = 0,
    limit: int = 20,
    current_user: User = Depends(get_current_user)
):
    db = SessionLocal()

    try:
        query = (
            select(Activity)
            .where(Activity.user_id == current_user.id)
            .order_by(Activity.created_at.desc())
        )

        total = db.scalar(
            select(func.count()).select_from(query.subquery())
        )

        activities = db.scalars(
            query
            .offset(skip)
            .limit(limit)
        ).all()

        return {
            "total": total,
            "skip": skip,
            "limit": limit,
            "activities": [
                {
                    "id": activity.id,
                    "category": activity.category,
                    "action": activity.action,
                    "description": activity.description,
                    "document_id": activity.document_id,
                    "created_at": activity.created_at
                }
                for activity in activities
            ]
        }

    finally:
        db.close()
    



@app.post("/chat/ask")
def ask_question(
    request: ChatRequest,
    current_user: User = Depends(get_current_user),
):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        # 1. Semantic search in Qdrant
        chunks = search_document_chunks(
            question=question,
            user_id=str(current_user.id),
            limit=5,
        )

        # 2. Generate answer using retrieved context
        result = answer_question_groq(
            question=question,
            context_chunks=chunks,
        )

        # 3. Validate sources against retrieved chunks
        valid_sources = []
        seen_sources = set()

        for chunk in chunks:
            source = {
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "document_id": chunk["document_id"],
            }

            key = (
                source["document_id"],
                source["page_number"],
            )

            if key not in seen_sources:
                valid_sources.append(source)
                seen_sources.add(key)

        return {
            "question": question,
            "answer": result["answer"],
            "sources": valid_sources,
            "chunks_found": len(chunks),
        }

    except Exception as error:
        print(f"Chat error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question"
        )