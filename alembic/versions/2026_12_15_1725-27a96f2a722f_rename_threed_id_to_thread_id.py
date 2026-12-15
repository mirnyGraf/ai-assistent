"""rename threed_id to thread_id

Revision ID: 27a96f2a722f
Revises: 5c191f791bed
Create Date: 2026-12-15 17:25:45.656542

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "27a96f2a722f"
down_revision: str | Sequence[str] | None = "5c191f791bed"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "support_tickets",
        "threed_id",
        new_column_name="thread_id",
    )


def downgrade() -> None:
    op.alter_column(
        "support_tickets",
        "thread_id",
        new_column_name="threed_id",
    )
