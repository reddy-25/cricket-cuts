from redis import Redis
from rq import Queue, Worker

from app.core.config import Settings
from app.core.logging import configure_logging, get_logger


def main() -> None:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_json)
    conn = Redis.from_url(settings.redis_url)
    get_logger(__name__).info("worker_starting", queue=settings.queue_name)
    Worker([Queue(settings.queue_name, connection=conn)], connection=conn).work(with_scheduler=True)


if __name__ == "__main__":
    main()
