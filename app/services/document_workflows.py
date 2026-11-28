"""High-level document workflows that combine storage, indexing, and AI services."""
from __future__ import annotations

from typing import Any

from app.config.config import Settings
from app.services.session_storage import SessionStorage
from app.ai_module.retrieval import IndexService
from app.ai_module.document_ingestion import Embedder, ParsedDocument
from app.ai_module.schemas import AskRequest, ChatResponse, DocumentAnalysis, CompareResponse, SourceHit
from app.utils.model_provider import ModelProvider


class PortalService:
    """Orchestrates document upload, indexing, chat, analysis, and comparison."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.warehouse = SessionStorage(settings.storage_root)
        self.models = ModelProvider(settings)
        self.embedder = self._create_embedder()
        self.index = IndexService(self.warehouse, self.embedder, settings)
        self._chat_service = None
        self._conversations: dict[str, list[dict]] = {}

    def _create_embedder(self) -> Embedder:
        """Create the configured embedder."""
        from app.ai_module.document_ingestion import make_embedder
        return make_embedder(self.settings)

    @property
    def chat_service(self):
        if self._chat_service is None:
            from app.ai_module.document_chat import DocumentChatService
            self._chat_service = DocumentChatService(self.settings, self.models)
        return self._chat_service

    def create_session(self, owner: str) -> dict:
        """Create a new document session."""
        manifest = self.warehouse.create(owner)
        return {"session_id": manifest["session_id"]}

    def session_detail(self, session_id: str, owner: str) -> dict:
        """Get session details including document list."""
        manifest = self.warehouse.owned(session_id, owner)
        return {
            "session_id": session_id,
            "documents": manifest.get("documents", []),
            "created_at": manifest.get("created_at"),
        }

    def saved_dataset_session(self, owner: str) -> dict | None:
        """Find an existing session with dataset documents loaded."""
        sessions = self.warehouse.list_sessions(owner)
        for session in sessions:
            if session.get("documents") and self.index.has_saved_index(session["session_id"], session):
                return {
                    "session_id": session["session_id"],
                    "documents": session.get("documents", []),
                }
        return None

    def ingest(self, session_id: str, owner: str, documents: list[ParsedDocument]) -> dict:
        """Add documents to a session's vector index."""
        return self.index.add(session_id, owner, documents)

    def ingest_dataset(self, session_id: str, owner: str) -> dict:
        """Load documents from the configured dataset directory."""
        from app.ai_module.document_ingestion import DocumentIngestionService

        ingestion = DocumentIngestionService(self.settings)
        documents, skipped, total = ingestion.load_dataset()
        result = self.index.add(session_id, owner, documents)
        result["skipped"] = skipped
        result["total_files"] = total
        return result

    def chat(self, session_id: str, owner: str, request: AskRequest) -> ChatResponse:
        """Answer a question using indexed documents."""
        question = request.question.strip()
        conversation_id = request.conversation_id or session_id
        history = self._conversations.get(conversation_id, [])

        # Check for small talk first
        if self.chat_service.is_small_talk(question):
            answer = self.chat_service.answer_directly(question)
            return ChatResponse(
                answer=answer,
                sources=[],
                session_id=session_id,
                mode=self.settings.llm_provider,
                answer_kind="general",
            )

        # Rewrite query if there's history
        search_query = self.chat_service.rewrite_query(question, history) if history else question

        # Search for relevant chunks
        hits = self.index.search(session_id, owner, search_query, k=request.top_k)

        # Generate answer
        answer = self.chat_service.answer(question, hits, history)

        # Update conversation history
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        self._conversations[conversation_id] = history[-24:]  # Keep last 12 turns

        sources = [
            SourceHit(
                document=hit["document"],
                page=hit["page"],
                score=hit["score"],
                excerpt=hit["text"][:200] + "..." if len(hit["text"]) > 200 else hit["text"],
            )
            for hit in hits
        ]

        return ChatResponse(
            answer=answer,
            sources=sources,
            session_id=session_id,
            mode=self.settings.llm_provider,
            answer_kind="document",
        )

    def direct_chat(self, request: AskRequest) -> ChatResponse:
        """Answer a general question without document context."""
        answer = self.chat_service.answer_directly(request.question)
        return ChatResponse(
            answer=answer,
            sources=[],
            session_id=None,
            mode=self.settings.llm_provider,
            answer_kind="general",
        )

    def analyze(self, document: ParsedDocument) -> DocumentAnalysis:
        """Analyze a single document and return metadata/summary."""
        from langchain_core.output_parsers import StrOutputParser

        text = "\n\n".join(
            f"[Page {page.number}]\n{page.text[:5000]}"
            for page in document.pages
        )[:self.settings.max_analysis_extracted_chars]

        from app.ai_module.prompt_manager import PromptManager

        prompt = PromptManager.document_analysis(DocumentAnalysis)
        chain = prompt | self.models.model | PromptManager.analysis_parser(DocumentAnalysis)

        result = chain.invoke({
            "filename": document.filename,
            "pages": len(document.pages),
            "text": text,
            "provider": self.settings.llm_provider,
        })

        return DocumentAnalysis(**result)

    def compare(self, reference: ParsedDocument, actual: ParsedDocument) -> CompareResponse:
        """Compare two documents page by page."""
        from langchain_core.output_parsers import StrOutputParser
        from app.ai_module.prompt_manager import PromptManager
        from app.ai_module.schemas import ChangeItem

        changes = []
        max_pages = max(len(reference.pages), len(actual.pages))

        for i in range(min(max_pages, 10)):  # Limit to first 10 pages
            ref_text = reference.pages[i].text if i < len(reference.pages) else ""
            act_text = actual.pages[i].text if i < len(actual.pages) else ""

            if ref_text == act_text:
                changes.append(ChangeItem(page=i + 1, changed=False, summary="No changes"))
            else:
                prompt = PromptManager.document_compare()
                chain = prompt | self.models.model | StrOutputParser()
                summary = chain.invoke({"left": ref_text[:3000], "right": act_text[:3000]})
                changes.append(ChangeItem(page=i + 1, changed=True, summary=summary))

        return CompareResponse(
            changes=changes,
            reference_pages=len(reference.pages),
            actual_pages=len(actual.pages),
            mode=self.settings.llm_provider,
        )
