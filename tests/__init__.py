import os

# Isolate unit tests from writing synthetic events into data/localrag.log.jsonl
os.environ.setdefault("LOCAL_RAG_LOG_PATH", "off")
