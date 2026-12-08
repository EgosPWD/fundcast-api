from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.adapters.outbound.postgres.models import TrainingFileRow
from app.domain.entities import TrainingFile, TrainingFileStatus


def _to_domain(row: TrainingFileRow) -> TrainingFile:
    return TrainingFile(filename=row.filename, stored_path=row.stored_path, rows=row.rows,
                        uploaded_by=row.uploaded_by, status=TrainingFileStatus(row.status),
                        rows_inserted=row.rows_inserted, rows_duplicated=row.rows_duplicated,
                        rows_rejected=row.rows_rejected,
                        id=row.id, created_at=row.created_at)


class SqlAlchemyTrainingFileRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    def add(self, training_file: TrainingFile) -> TrainingFile:
        with self._sessions.begin() as session:
            row = TrainingFileRow(filename=training_file.filename,
                                  stored_path=training_file.stored_path, rows=training_file.rows,
                                  uploaded_by=training_file.uploaded_by,
                                  status=training_file.status.value,
                                  rows_inserted=training_file.rows_inserted,
                                  rows_duplicated=training_file.rows_duplicated,
                                  rows_rejected=training_file.rows_rejected)
            session.add(row)
            session.flush()
            session.refresh(row)
            return _to_domain(row)

    def get_by_id(self, training_file_id: int) -> TrainingFile | None:
        with self._sessions() as session:
            row = session.get(TrainingFileRow, training_file_id)
            return _to_domain(row) if row else None

    def get_latest(self, status: TrainingFileStatus | None = None) -> TrainingFile | None:
        query = select(TrainingFileRow).order_by(TrainingFileRow.id.desc()).limit(1)
        if status is not None:
            query = query.where(TrainingFileRow.status == status.value)
        with self._sessions() as session:
            row = session.scalar(query)
            return _to_domain(row) if row else None

    def update_status(
        self,
        training_file_id: int,
        status: TrainingFileStatus,
        rows_inserted: int | None = None,
        rows_duplicated: int | None = None,
    ) -> None:
        values: dict[str, object] = {"status": status.value}
        if rows_inserted is not None:
            values["rows_inserted"] = rows_inserted
        if rows_duplicated is not None:
            values["rows_duplicated"] = rows_duplicated
        with self._sessions.begin() as session:
            session.execute(update(TrainingFileRow)
                            .where(TrainingFileRow.id == training_file_id)
                            .values(**values))
