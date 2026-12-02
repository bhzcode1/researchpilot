from app.tools.calculator import calculator
from app.tools.doc_search import search_documents
from app.tools.email import draft_email
from app.tools.python_sandbox import run_python
from app.tools.web_search import web_search

TOOLS = [search_documents, web_search, calculator, run_python, draft_email]
