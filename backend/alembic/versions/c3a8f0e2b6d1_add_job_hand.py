"""add job hand

Revision ID: c3a8f0e2b6d1
Revises: b5e1c7a9d2f4
Create Date: 2026-12-11 10:00:00.000000

Server default 'right' so every existing job keeps the handedness it was in
fact analysed with -- the pipeline assumed right-handed until now.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'c3a8f0e2b6d1'
down_revision: Union[str, Sequence[str], None] = 'b5e1c7a9d2f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('jobs', sa.Column('hand', sa.String(), server_default='right', nullable=False))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('jobs', 'hand')
