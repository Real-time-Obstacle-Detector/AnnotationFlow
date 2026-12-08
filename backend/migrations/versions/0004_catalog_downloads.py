"""catalog downloads: progress and control columns, licence acceptance

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-07 23:00:00.000000
"""
import sqlalchemy as sa
import sqlmodel
from alembic import op

revision = '0004'
down_revision = '0003'
branch_labels = None
depends_on = None


def upgrade() -> None:
    text = sqlmodel.sql.sqltypes.AutoString
    with op.batch_alter_table('downloads', schema=None) as batch_op:
        batch_op.add_column(sa.Column('catalog_id', text(), nullable=False, server_default=''))
        batch_op.add_column(sa.Column('files_done', sa.Integer(), nullable=False, server_default='0'))
        batch_op.add_column(sa.Column('files_total', sa.Integer(), nullable=False, server_default='0'))
        batch_op.add_column(sa.Column('requested', text(), nullable=True))
        batch_op.add_column(sa.Column('delete_partial', sa.Boolean(), nullable=False, server_default=sa.false()))
    with op.batch_alter_table('models', schema=None) as batch_op:
        batch_op.add_column(sa.Column('revision', text(), nullable=True))
        batch_op.add_column(sa.Column('license_accepted_at', sa.DateTime(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('models', schema=None) as batch_op:
        batch_op.drop_column('license_accepted_at')
        batch_op.drop_column('revision')
    with op.batch_alter_table('downloads', schema=None) as batch_op:
        for name in ('delete_partial', 'requested', 'files_total', 'files_done', 'catalog_id'):
            batch_op.drop_column(name)
