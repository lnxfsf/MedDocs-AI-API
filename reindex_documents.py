
from database import SessionLocal
from models import Document
from rag_service import index_document

db = SessionLocal()

try:
    documents = (
        db.query(Document)
        .filter(
            Document.status == "processed",
            Document.extracted_text.isnot(None),
            Document.extracted_text != "",
        )
        .all()
    )

    print(f"Pronađeno dokumenata: {len(documents)}")

    for document in documents:
        try:
            count = index_document(
                document_id=str(document.id),
                user_id=str(document.user_id),
                filename=document.filename,
                document_type=document.document_type,
                extracted_text=document.extracted_text,
            )

            print(f"[OK] {document.filename}: {count} chunkova")

        except Exception as error:
            print(f"[ERROR] {document.filename}: {error}")

finally:
    db.close()
