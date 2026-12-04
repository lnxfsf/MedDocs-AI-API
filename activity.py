import uuid

from sqlalchemy.orm import Session

from models import Activity


def log_activity(
    db: Session,
    user_id: str,
    category: str,
    action: str,
    description: str,
    document_id: str | None = None
):
    activity = Activity(
        id=str(uuid.uuid4()),
        user_id=user_id,
        document_id=document_id,
        category=category,
        action=action,
        description=description
    )

    db.add(activity)
    

    return activity