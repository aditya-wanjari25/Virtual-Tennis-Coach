"""add job recovery fields

Revision ID: b5e1c7a9d2f4
Revises: 146832c0b99f
Create Date: 2026-12-10 12:00:00.000000

attempts has a server default so existing rows get 0 without a backfill, and
the column can be NOT NULL from the start.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'b5e1c7a9d2f4'
down_revision: Union[str, Sequence[str], None] = '146832c0b99f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('jobs', sa.Column('attempts', sa.Integer(), server_default='0', nullable=False))
    op.add_column('jobs', sa.Column('started_at', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('jobs', 'started_at')
    op.drop_column('jobs', 'attempts')
