"""Application factory and Uvicorn entry point."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from genomehmm.api.routes import router
from genomehmm.data import DatasetRepository

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[4] / "data"
ALLOWED_ORIGINS = ("http://localhost:5173",)


def create_app(data_dir: Path | None = None) -> FastAPI:
    """Create a stateless API backed by one validated dataset repository."""
    resolved_data_dir = DEFAULT_DATA_DIR if data_dir is None else Path(data_dir)
    repository = DatasetRepository(resolved_data_dir)

    application = FastAPI(title="GenomeHMM Explorer", version="0.1.0")
    application.state.dataset_repository = repository
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS),
        allow_methods=["GET", "POST"],
        allow_headers=[],
    )
    application.include_router(router)
    return application


app = create_app()
