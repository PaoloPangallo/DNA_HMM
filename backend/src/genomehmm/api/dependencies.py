"""Dependencies shared by the GenomeHMM API routes."""

from typing import cast

from fastapi import Request

from genomehmm.data import DatasetRepository


def get_repository(request: Request) -> DatasetRepository:
    """Return the repository owned by the current application instance."""
    return cast(DatasetRepository, request.app.state.dataset_repository)
