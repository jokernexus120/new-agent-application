import redis.asyncio as redis
from typing import Dict, Any, Optional, List
from models.schemas import AgentResponse, ChatRequest, HumanSessionClosedRequest
import uuid
from datetime import timedelta
from pydantic import BaseModel
import json
from utils.logger import setup_logger
from config.config import Config

logger = setup_logger(
    __name__,
    log_file=Config.LOG_FILE,
    max_bytes=Config.MAX_BYTES,
    backup_count=Config.BACKUP_COUNT,
)


# ── Redis session manager (unchanged from your original) ───────────────────
class RedisSessionManager:
    def __init__(self, redis_host: str, redis_port: int, redis_db: int, session_timeout: int):
        self.redis_client = redis.Redis(
            host=redis_host, port=redis_port, db=redis_db, decode_responses=True
        )
        self.session_timeout = session_timeout

    async def close(self):
        await self.redis_client.close()

