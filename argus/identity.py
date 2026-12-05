"""Persistent face identity: an on-disk gallery of named SFace embeddings.

Matching uses cosine similarity against every stored embedding; the best
match above the configured threshold wins. Everything stays in
`data/gallery.json` — local, portable, human-auditable.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .config import GALLERY_FILE, PEOPLE_DIR, DATA_DIR

GALLERY_VERSION = 1
SAFE_NAME = re.compile(r"[^A-Za-z0-9 _\-\.]")


def safe_name(name: str) -> str:
    cleaned = SAFE_NAME.sub("", name).strip().replace(" ", "_")
    return (cleaned or "subject")[:40]


@dataclass
class Person:
    name: str
    embeddings: list[np.ndarray] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    def centroid(self) -> np.ndarray:
        stack = np.stack(self.embeddings)
        vec = stack.mean(axis=0)
        return vec / (np.linalg.norm(vec) + 1e-9)


class FaceGallery:
    """Named embeddings with atomic JSON persistence."""

    def __init__(self, path: Path = GALLERY_FILE, max_per_person: int = 8):
        self.path = path
        self.max_per_person = max_per_person
        self._people: dict[str, Person] = {}
        self.load()

    # ── persistence ────────────────────────────────────────────────────────
    def load(self) -> None:
        self._people.clear()
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in data.get("people", []):
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            person = Person(name=name,
                            created=float(item.get("created", time.time())),
                            updated=float(item.get("updated", time.time())))
            for vec in item.get("embeddings", []):
                arr = np.asarray(vec, dtype=np.float32)
                if arr.ndim == 1 and arr.size >= 64:
                    person.embeddings.append(arr)
            self._people[name] = person

    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": GALLERY_VERSION,
            "people": [
                {
                    "name": p.name,
                    "created": p.created,
                    "updated": p.updated,
                    "embeddings": [vec.tolist() for vec in p.embeddings],
                }
                for p in self._people.values()
            ],
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.path)

    # ── queries ────────────────────────────────────────────────────────────
    @property
    def names(self) -> list[str]:
        return sorted(self._people)

    def person(self, name: str) -> Optional[Person]:
        return self._people.get(name)

    def match(self, embedding: np.ndarray, threshold: float = 0.363) -> tuple[Optional[str], float]:
        """Best cosine match above threshold. Returns (name or None, similarity)."""
        best_name: Optional[str] = None
        best_score = -1.0
        emb = embedding / (np.linalg.norm(embedding) + 1e-9)
        for person in self._people.values():
            for stored in person.embeddings:
                score = float(np.dot(emb, stored))
                if score > best_score:
                    best_score = score
                    best_name = person.name
        if best_name is None or best_score < threshold:
            return None, max(best_score, 0.0)
        return best_name, best_score

    # ── mutations ──────────────────────────────────────────────────────────
    def register(self, name: str, embedding: np.ndarray) -> Person:
        person = self._people.get(name) or Person(name=name)
        person.embeddings.append((embedding / (np.linalg.norm(embedding) + 1e-9)).astype(np.float32))
        if len(person.embeddings) > self.max_per_person:
            person.embeddings = person.embeddings[-self.max_per_person:]
        person.updated = time.time()
        self._people[name] = person
        self.save()
        return person

    def remove(self, name: str) -> bool:
        existed = self._people.pop(name, None) is not None
        if existed:
            self.save()
        return existed

    def rename(self, old: str, new: str) -> bool:
        person = self._people.pop(old, None)
        if person is None:
            return False
        person.name = new
        self._people[new] = person
        self.save()
        return True

    def fingerprint_of(self, name: str) -> Optional[str]:
        """Stable audit fingerprint for an enrolled identity (name + salt)."""
        from .security import face_fingerprint
        person = self._people.get(name)
        if person is None:
            return None
        return face_fingerprint(name, person.centroid())

    def save_thumbnail(self, name: str, aligned_bgr: np.ndarray) -> Optional[Path]:
        """Persist a small reference crop beside the gallery for the UI."""
        try:
            import cv2
            PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
            path = PEOPLE_DIR / f"{safe_name(name)}.jpg"
            cv2.imwrite(str(path), aligned_bgr)
            return path
        except Exception:
            return None
