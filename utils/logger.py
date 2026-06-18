import logging
import sys
from pathlib import Path
from typing import Optional

class Colors:
    RESET = "\033[0m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BOLD = "\033[1m"

class FuzzerFormatter(logging.Formatter):
    FORMATS = {
        logging.DEBUG:    Colors.CYAN + "[%(asctime)s] [DEBUG] [%(name)s] %(message)s" + Colors.RESET,
        logging.INFO:     Colors.GREEN + "[%(asctime)s] [INFO]  [%(name)s] %(message)s" + Colors.RESET,
        logging.WARNING:  Colors.YELLOW + "[%(asctime)s] [WARN]  [%(name)s] %(message)s" + Colors.RESET,
        logging.ERROR:    Colors.RED + "[%(asctime)s] [ERROR] [%(name)s] %(message)s" + Colors.RESET,
        logging.CRITICAL: Colors.RED + Colors.BOLD + "[%(asctime)s] [CRIT]  [%(name)s] %(message)s" + Colors.RESET,
    }
    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt="%H:%M:%S")
        return formatter.format(record)

_logger_initialized = False
_log_file_path: Optional[Path] = None

def setup_logger(output_dir: str, debug: bool = False):
    global _logger_initialized, _log_file_path
    if _logger_initialized:
        return
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    _log_file_path = output_path / "fuzz_execution.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if debug else logging.INFO)
    root_logger.handlers = []
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(FuzzerFormatter())
    root_logger.addHandler(console_handler)
    file_handler = logging.FileHandler(_log_file_path, mode='w', encoding='utf-8')
    file_fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(file_fmt)
    root_logger.addHandler(file_handler)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    _logger_initialized = True
    logging.getLogger("System").info(f"Logging initialized. File: {_log_file_path}")

def get_logger(tag: str = "Root") -> logging.Logger:
    return logging.getLogger(tag)
