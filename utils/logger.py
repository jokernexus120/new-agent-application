import logging
import json
import sys
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
import contextvars
import logging
from concurrent_log_handler import ConcurrentRotatingFileHandler

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# Request-scoped trace_id (safe across async boundaries)
trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "trace_id",
    default="-",
)


def get_trace_id() -> str:
    """Get the current request's trace_id from context."""
    return trace_id_var.get()


class TraceIdFilter(logging.Filter):
    """Inject trace_id from context into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = trace_id_var.get()
        return True


class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat() + "Z",
            "trace_id": getattr(record, "trace_id", "-"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "file": record.filename,
            "line": record.lineno,
        }

        # Add extra fields if provided
        if hasattr(record, "username"):
            log_obj["username"] = record.username
        if hasattr(record, "session_id"):
            log_obj["session_id"] = record.session_id
        if hasattr(record, "intent"):
            log_obj["intent"] = record.intent

        return json.dumps(log_obj, ensure_ascii=False)


def setup_logger(name: str, log_file: str = None, max_bytes: int = 10*1024*1024, backup_count: int = 5) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    trace_filter = TraceIdFilter()
    formatter = JSONFormatter()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(trace_filter)
    # add one more handler,output more one type log in file
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        file_handler = ConcurrentRotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(trace_filter)  # ✅ key line
        logger.addHandler(file_handler)

    return logger




def configure_logging(log_file: str = None, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 5):
    """Call once at startup to configure all loggers in the project."""

    trace_filter = TraceIdFilter()
    formatter = JSONFormatter()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(trace_filter)

    handlers = [console_handler]

    # File handler (optional)
    if log_file:
        file_handler = ConcurrentRotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(trace_filter)
        handlers.append(file_handler)

    # ✅ Apply to root logger — all child loggers inherit automatically
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers = []
    for h in handlers:
        root_logger.addHandler(h)





# main.py

class TraceIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        # Read from header, or generate a new one if absent
        trace_id = request.headers.get("trace_id") or str(uuid.uuid4())

        # Set into the ContextVar — this propagates to all log calls in this request
        token = trace_id_var.set(trace_id)
        try:
            response = await call_next(request)
            response.headers["trace_id"] = trace_id  # optional: echo it back
            return response
        finally:
            trace_id_var.reset(token)  # clean up after request

