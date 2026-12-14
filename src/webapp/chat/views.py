import logging

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods, require_POST

from rag_gemma_local.rag.formatting import source_label
from webapp.chat import rag_singleton

logger = logging.getLogger(__name__)


@require_http_methods(["GET", "HEAD", "POST"])
def index(request: HttpRequest) -> HttpResponse:
    if request.method != "POST":
        return render(request, "chat/index.html")

    question = request.POST.get("question", "").strip()
    if not question:
        return render(
            request, "chat/index.html", {"error": "Enter a question."}, status=400
        )

    try:
        result = rag_singleton.ask(question)
    except Exception:
        logger.exception("Could not answer the question")
        return render(
            request,
            "chat/index.html",
            {
                "question": question,
                "error": "Could not answer the question. Check your RAG configuration.",
            },
            status=503,
        )

    return render(
        request,
        "chat/index.html",
        {
            "question": question,
            "answer": result.text if result.documents else "No source passages found.",
            "sources": [
                {"label": source_label(doc), "snippet": doc.page_content}
                for doc in result.documents
            ],
        },
    )


@require_POST
def reindex(request: HttpRequest) -> HttpResponse:
    try:
        count = rag_singleton.reindex()
    except rag_singleton.IndexBusyError:
        return render(
            request,
            "chat/index.html",
            {"error": "The document index is busy. Try again shortly."},
            status=409,
        )
    except Exception:
        logger.exception("Could not rebuild the document index")
        return render(
            request,
            "chat/index.html",
            {"error": "Re-indexing failed. Check the server logs for details."},
            status=503,
        )

    if count:
        messages.success(request, f"Indexed {count} document passages.")
    else:
        messages.warning(request, "No supported document content was found to index.")
    return redirect("chat:index")
