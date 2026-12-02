import os

# Unit tests make no network calls: keep LangSmith off even when .env enables it. Set before any
# app import, since load_dotenv doesn't override existing env vars. (Tracing also serializes
# fake chat models, which drains their scripted-message iterators.)
os.environ["LANGSMITH_TRACING"] = "false"
