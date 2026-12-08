"""runtimes: accelerator, install id and last error

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-07 22:00:00.000000
"""
import sqlalchemy as sa
import sqlmodel
from alembic import op

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table('runtimes', schema=None) as batch_op:
        batch_op.add_column(sa.Column('accelerator', sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.add_column(sa.Column('install_id', sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.add_column(sa.Column('error_message', sqlmodel.sql.sqltypes.AutoString(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('runtimes', schema=None) as batch_op:
        batch_op.drop_column('error_message')
        batch_op.drop_column('install_id')
        batch_op.drop_column('accelerator')
