import multiprocessing, os
workers = int(os.getenv("WEB_CONCURRENCY", max(1, min(2, multiprocessing.cpu_count()))))   # each worker holds its own model copy
worker_class = "uvicorn.workers.UvicornWorker"; bind = f"0.0.0.0:{os.getenv('PORT', '8000')}"; timeout = 60; preload_app = False
