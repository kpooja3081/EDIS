"""Session-based document storage management."""
from __future__ import annotations

import json
import secrets
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException


class SessionStorage:
    """Manages per-session document storage with file-based persistence."""

    def __init__(self, storage_root: Path):
        self.storage_root = storage_root
        self.lock = threading.RLock()
        self._ensure_storage()

    def _ensure_storage(self) -> None:
        """Ensure storage directory exists."""
        self.storage_root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id: str) -> Path:
        """Get the storage path for a session."""
        return self.storage_root / "sessions" / session_id

    def create(self, owner: str) -> dict:
        """Create a new session and return its manifest."""
        with self.lock:
            session_id = secrets.token_hex(16)
            session_path = self.path(session_id)
            session_path.mkdir(parents=True, exist_ok=True)
            manifest = {
                "session_id": session_id,
                "owner": owner,
                "created_at": datetime.utcnow().isoformat(),
                "documents": [],
                "vector_backend": None,
                "embedding_profile": None,
            }
            self.write_json(session_path / "manifest.json", manifest)
            return manifest

    def get(self, session_id: str) -> Optional[dict]:
        """Get session manifest or None if not found."""
        manifest_path = self.path(session_id) / "manifest.json"
        if not manifest_path.exists():
            return None
        return self.read_json(manifest_path)

    def owned(self, session_id: str, owner: str) -> dict:
        """Get session manifest if owned by user, raise 404/403 otherwise."""
        manifest = self.get(session_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if manifest["owner"] != owner:
            raise HTTPException(status_code=403, detail="Not authorized to access this session")
        return manifest

    def delete(self, session_id: str, owner: str) -> None:
        """Delete a session and its contents."""
        with self.lock:
            manifest = self.owned(session_id, owner)
            session_path = self.path(session_id)
            if session_path.exists():
                import shutil
                shutil.rmtree(session_path)

    def list_sessions(self, owner: str) -> list[dict]:
        """List all sessions owned by user."""
        sessions_path = self.storage_root / "sessions"
        if not sessions_path.exists():
            return []
        result = []
        for session_dir in sessions_path.iterdir():
            if session_dir.is_dir():
                manifest = self.get(session_dir.name)
                if manifest and manifest.get("owner") == owner:
                    result.append(manifest)
        return sorted(result, key=lambda x: x.get("created_at", ""), reverse=True)

    def write_json(self, path: Path, data: Any) -> None:
        """Write JSON data to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))

    def read_json(self, path: Path) -> Any:
        """Read JSON data from file."""
        return json.loads(path.read_text())
