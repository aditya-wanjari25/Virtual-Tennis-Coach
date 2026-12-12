"""add usage events

Revision ID: d4f2a9c1e7b3
Revises: c3a8f0e2b6d1
Create Date: 2026-12-12 10:00:00.000000

Backs rate limiting: one row per accepted analysis or chat message.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'd4f2a9c1e7b3'
down_revision: Union[str, Sequence[str], None] = 'c3a8f0e2b6d1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'usage_events',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('kind', sa.String(), nullable=False),
        sa.Column('client_key', sa.String(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_usage_events_kind_client_created', 'usage_events', ['kind', 'client_key', 'created_at'], unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_usage_events_kind_client_created', table_name='usage_events')
    op.drop_table('usage_events')
