import logging
from fastapi import FastAPI
from app.api import router
from app.services.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Shopping Assistant")
app.include_router(router)

@app.on_event("startup")
async def startup_event():
    logger.info("🚀 Application started")

@app.get("/healthz")
def healthz():
    logger.debug("Health check called")
    return {"status": "ok"}
