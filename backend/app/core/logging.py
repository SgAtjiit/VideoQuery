import logging
import sys

def setup_logging():
    log_format = "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Configure specific loggers for transparency
    logger = logging.getLogger("youtube_qa_backend")
    logger.setLevel(logging.DEBUG)
    
    # Set third party loggers to WARNING to keep console logs readable
    for name in ["urllib3", "httpx", "httpcore", "sentence_transformers", "qdrant_client"]:
        logging.getLogger(name).setLevel(logging.WARNING)
        
    return logger

logger = setup_logging()
