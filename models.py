
from datetime import datetime

from sqlalchemy import String, Integer, DateTime
from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import String, Integer, DateTime, Text, Float
from sqlalchemy.dialects.postgresql import JSONB
from database import Base


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    file_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    size_bytes: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    total_pages: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    status: Mapped[str] = mapped_column(
        String(50),
        default="uploaded",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )


    extracted_text: Mapped[str | None] = mapped_column(
    Text,
    nullable=True
    )


    document_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    classification_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    summary: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    extracted_data: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True
    )