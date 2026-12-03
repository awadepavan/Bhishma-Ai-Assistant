"""The Markdown knowledge loader.

Every test builds its own knowledge base in a temporary directory. None of
them read the real `data/` folder: those are the user's personal documents,
and a suite that asserted on their contents would break the moment they edited
a sentence.

Nothing here touches the network, the database, or a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.knowledge.loader import IGNORED_DIRECTORIES, MarkdownKnowledgeLoader
from app.knowledge.schemas import (
    UNCATEGORISED,
    KnowledgeLoadResult,
    LoadFailure,
    category_for,
    content_hash,
    normalize_content,
)
from app.knowledge.service import KnowledgeService
from tests.conftest import make_settings


def write(root: Path, relative: str, content: str = "# Heading\n\nBody text.") -> Path:
    """Create one file, making its parent directories."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def knowledge_root(tmp_path) -> Path:
    """A small knowledge base resembling the real one."""
    root = tmp_path / "data"
    write(root, "profile/personal.md", "# Personal\n\nBorn in Pune.")
    write(root, "profile/career.md", "# Career\n\nBuilding software.")
    write(root, "projects/bhishma.md", "# Bhishma\n\nA personal assistant.")
    write(root, "learning/python.md", "# Python\n\nLearning decorators.")
    write(root, "preferences/learning-style.md", "# Style\n\nHands-on examples.")
    return root


def paths_of(result: KnowledgeLoadResult) -> list[str]:
    return [document.relative_path for document in result.documents]


# --- discovery -------------------------------------------------------------


class TestDiscovery:
    def test_finds_every_markdown_file_recursively(self, knowledge_root) -> None:
        result = MarkdownKnowledgeLoader(knowledge_root).load()

        assert result.files_discovered == 5
        assert result.files_loaded == 5
        assert result.files_skipped == 0
        assert result.ok

    def test_adding_a_file_needs_no_code_change(self, knowledge_root) -> None:
        """The property that makes the knowledge base the user's to grow."""
        loader = MarkdownKnowledgeLoader(knowledge_root)
        assert loader.load().files_loaded == 5

        write(knowledge_root, "learning/rust.md", "# Rust\n\nOwnership.")

        assert loader.load().files_loaded == 6

    def test_arbitrary_nesting_is_supported(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "learning/python/oop.md")
        write(root, "learning/python/advanced/metaclasses.md")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == [
            "learning/python/advanced/metaclasses.md",
            "learning/python/oop.md",
        ]

    def test_non_markdown_files_are_ignored(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "notes.md")
        for name in ("data.json", "script.py", "page.tsx", "notes.txt", "readme"):
            (root / name).write_text("not markdown", encoding="utf-8")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["notes.md"]

    def test_the_database_living_beside_the_documents_is_not_loaded(
        self, tmp_path
    ) -> None:
        """The real `data/` also holds bhishma.db and its write-ahead log."""
        root = tmp_path / "data"
        write(root, "profile/personal.md")
        for name in ("bhishma.db", "bhishma.db-wal", "bhishma.db-shm", "backup.db"):
            (root / name).write_bytes(b"SQLite format 3\x00binary")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["profile/personal.md"]
        assert result.errors == []

    def test_hidden_files_and_directories_are_skipped(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "notes.md")
        write(root, ".drafts/unfinished.md")
        write(root, ".hidden.md")

        assert paths_of(MarkdownKnowledgeLoader(root).load()) == ["notes.md"]

    @pytest.mark.parametrize("ignored", sorted(IGNORED_DIRECTORIES)[:5])
    def test_dependency_directories_are_never_descended(
        self, tmp_path, ignored: str
    ) -> None:
        """A dependency's README is not the user's knowledge base."""
        root = tmp_path / "data"
        write(root, "notes.md")
        write(root, f"{ignored}/some-package/README.md")

        assert paths_of(MarkdownKnowledgeLoader(root).load()) == ["notes.md"]

    def test_a_directory_named_like_a_document_is_not_read(self, tmp_path) -> None:
        root = tmp_path / "data"
        (root / "notes.md").mkdir(parents=True)
        write(root, "real.md")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["real.md"]
        assert result.errors == []

    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path) -> None:
        """A knowledge base you have not created yet is simply empty."""
        result = MarkdownKnowledgeLoader(tmp_path / "nonexistent").load()

        assert result.files_discovered == 0
        assert result.documents == []
        assert result.errors == []
        assert result.ok

    def test_an_empty_directory_loads_nothing(self, tmp_path) -> None:
        root = tmp_path / "data"
        root.mkdir()

        assert MarkdownKnowledgeLoader(root).load().files_discovered == 0


class TestOrdering:
    def test_documents_come_back_in_path_order(self, knowledge_root) -> None:
        result = MarkdownKnowledgeLoader(knowledge_root).load()

        assert paths_of(result) == [
            "learning/python.md",
            "preferences/learning-style.md",
            "profile/career.md",
            "profile/personal.md",
            "projects/bhishma.md",
        ]

    def test_the_order_is_stable_across_scans(self, knowledge_root) -> None:
        """Filesystem traversal order is not; every consumer downstream cares."""
        loader = MarkdownKnowledgeLoader(knowledge_root)

        assert paths_of(loader.load()) == paths_of(loader.load())

    def test_ordering_does_not_depend_on_creation_order(self, tmp_path) -> None:
        root = tmp_path / "data"
        for name in ("zebra.md", "alpha.md", "middle.md"):
            write(root, f"notes/{name}")

        assert paths_of(MarkdownKnowledgeLoader(root).load()) == [
            "notes/alpha.md",
            "notes/middle.md",
            "notes/zebra.md",
        ]


# --- metadata --------------------------------------------------------------


class TestMetadata:
    def test_every_field_is_derived_from_the_path(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "projects/bhishma.md", "# Bhishma\n\nA personal assistant.")

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert document.relative_path == "projects/bhishma.md"
        assert document.filename == "bhishma.md"
        assert document.stem == "bhishma"
        assert document.extension == ".md"
        assert document.category == "projects"
        assert document.size_bytes > 0

    def test_the_relative_path_uses_forward_slashes(self, tmp_path) -> None:
        """A backslash in a persisted identifier is a portability bug."""
        root = tmp_path / "data"
        write(root, "learning/python/oop.md")

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert document.relative_path == "learning/python/oop.md"
        assert "\\" not in document.relative_path

    def test_no_absolute_path_leaks_into_the_document(self, tmp_path) -> None:
        """The identifier must not be machine-specific."""
        root = tmp_path / "data"
        write(root, "profile/personal.md")

        document = MarkdownKnowledgeLoader(root).load().documents[0]
        serialised = document.model_dump_json()

        assert str(tmp_path) not in serialised
        assert not Path(document.relative_path).is_absolute()

    def test_duplicate_filenames_in_different_folders_stay_distinct(
        self, tmp_path
    ) -> None:
        root = tmp_path / "data"
        write(root, "profile/notes.md", "Profile notes.")
        write(root, "projects/notes.md", "Project notes.")

        documents = MarkdownKnowledgeLoader(root).load().documents

        assert [item.relative_path for item in documents] == [
            "profile/notes.md",
            "projects/notes.md",
        ]
        assert {item.filename for item in documents} == {"notes.md"}
        assert documents[0].content_hash != documents[1].content_hash

    def test_a_document_is_immutable(self, tmp_path) -> None:
        """Otherwise content and content_hash could drift apart."""
        root = tmp_path / "data"
        write(root, "notes.md")
        document = MarkdownKnowledgeLoader(root).load().documents[0]

        with pytest.raises(Exception):  # noqa: B017 - pydantic frozen error
            document.content = "changed"


class TestCategory:
    @pytest.mark.parametrize(
        ("relative", "expected"),
        [
            ("profile/personal.md", "profile"),
            ("projects/bhishma.md", "projects"),
            ("learning/python.md", "learning"),
            ("preferences/learning-style.md", "preferences"),
            # Nesting deeper does not change the category: the top level is
            # what stays small enough to be a useful vocabulary.
            ("learning/python/oop.md", "learning"),
            ("learning/python/advanced/meta.md", "learning"),
        ],
    )
    def test_the_first_directory_names_the_category(
        self, tmp_path, relative: str, expected: str
    ) -> None:
        root = tmp_path / "data"
        write(root, relative)

        assert MarkdownKnowledgeLoader(root).load().documents[0].category == expected

    def test_a_file_in_the_root_is_uncategorised(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "loose-note.md")

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert document.category == UNCATEGORISED
        assert document.relative_path == "loose-note.md"

    def test_category_for_is_a_pure_function(self) -> None:
        assert category_for(("projects", "bhishma.md")) == "projects"
        assert category_for(("learning", "python", "oop.md")) == "learning"
        assert category_for(("loose.md",)) == UNCATEGORISED

    def test_categories_are_reported_sorted_and_unique(self, knowledge_root) -> None:
        result = MarkdownKnowledgeLoader(knowledge_root).load()

        assert result.categories() == ["learning", "preferences", "profile", "projects"]
        assert list(result.by_category()) == result.categories()


# --- encoding --------------------------------------------------------------


class TestEncoding:
    def test_unicode_survives_the_round_trip(self, tmp_path) -> None:
        """Windows defaults to cp1252, which mangles or rejects all of this."""
        root = tmp_path / "data"
        text = (
            "# Profile\n\n"
            "Marathi: मी पुण्यात राहतो\n"
            "Hindi: मैं सीख रहा हूँ\n"
            "Symbols: em dash — ellipsis … check ✓ arrow →\n"
            "Emoji: 🚀\n"
            "Quotes: “curly” and ‘single’\n"
        )
        write(root, "profile/personal.md", text)

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert "मी पुण्यात राहतो" in document.content
        assert "मैं सीख रहा हूँ" in document.content
        assert "—" in document.content
        assert "✓" in document.content
        assert "🚀" in document.content

    def test_utf8_is_read_regardless_of_the_platform_default(
        self, tmp_path, monkeypatch
    ) -> None:
        """Proves the encoding is explicit rather than inherited.

        The file is written as UTF-8 bytes directly and the interpreter's
        preferred encoding is reported as cp1252, which is what a Windows
        console actually reports. A loader relying on the default would
        mis-decode this; an explicit one does not care.
        """
        root = tmp_path / "data"
        root.mkdir()
        (root / "notes.md").write_bytes(bytes("Café — naïve ✓", "utf-8"))
        monkeypatch.setattr("locale.getpreferredencoding", lambda *args: "cp1252")

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert document.content == "Café — naïve ✓"

    def test_crlf_line_endings_are_normalised(self, tmp_path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "windows.md").write_bytes(b"# Title\r\n\r\nLine one.\r\nLine two.\r\n")

        document = MarkdownKnowledgeLoader(root).load().documents[0]

        assert "\r" not in document.content
        assert document.content == "# Title\n\nLine one.\nLine two."

    def test_the_same_file_hashes_the_same_on_either_platform(
        self, tmp_path
    ) -> None:
        """CRLF alone must not report every document as changed."""
        root = tmp_path / "data"
        root.mkdir()
        (root / "unix.md").write_bytes(b"# Title\n\nBody.\n")
        (root / "windows.md").write_bytes(b"# Title\r\n\r\nBody.\r\n")

        documents = MarkdownKnowledgeLoader(root).load().documents

        assert documents[0].content_hash == documents[1].content_hash

    def test_invalid_utf8_is_reported_not_raised(self, tmp_path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "good.md").write_text("# Fine\n\nReadable.", encoding="utf-8")
        # Latin-1 bytes that are not valid UTF-8.
        (root / "broken.md").write_bytes(b"# Caf\xe9\n\nBroken bytes.")

        result = MarkdownKnowledgeLoader(root).load()

        # One bad file must not cost the user the good ones.
        assert paths_of(result) == ["good.md"]
        assert len(result.errors) == 1
        assert result.errors[0].reason is LoadFailure.invalid_encoding
        assert result.errors[0].relative_path == "broken.md"


# --- hashing ---------------------------------------------------------------


class TestContentHash:
    def test_identical_content_hashes_identically(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "a/notes.md", "# Same\n\nIdentical text.")
        write(root, "b/notes.md", "# Same\n\nIdentical text.")

        documents = MarkdownKnowledgeLoader(root).load().documents

        assert documents[0].content_hash == documents[1].content_hash

    def test_changed_content_changes_the_hash(self, tmp_path) -> None:
        """The signal that says "this document needs reprocessing"."""
        root = tmp_path / "data"
        path = write(root, "notes.md", "# Original\n\nFirst version.")
        before = MarkdownKnowledgeLoader(root).load().documents[0].content_hash

        path.write_text("# Original\n\nSecond version.", encoding="utf-8")
        after = MarkdownKnowledgeLoader(root).load().documents[0].content_hash

        assert before != after

    def test_the_hash_does_not_depend_on_the_path(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "somewhere/deep/notes.md", "Body.")
        write(root, "elsewhere.md", "Body.")

        documents = MarkdownKnowledgeLoader(root).load().documents

        assert documents[0].content_hash == documents[1].content_hash

    def test_it_is_sha256_of_the_normalised_content(self) -> None:
        import hashlib

        text = "  # Title\n\nBody.  \n"
        expected = hashlib.sha256(
            normalize_content(text).encode("utf-8")
        ).hexdigest()

        assert content_hash(text) == expected
        assert len(content_hash(text)) == 64

    def test_it_is_stable_across_interpreter_runs(self) -> None:
        """Python's built-in hash() is randomised per process; this is not.

        Run in a genuinely separate interpreter, because within one process a
        randomised hash would still agree with itself and the test would pass
        while proving nothing.
        """
        import subprocess

        script = (
            f"import sys; sys.path.insert(0, {str(Path.cwd())!r});"
            "from app.knowledge.schemas import content_hash;"
            "print(content_hash('# Title\\n\\nStable body text.'))"
        )
        first = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        ).stdout.strip()
        second = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        ).stdout.strip()

        assert first == second == content_hash("# Title\n\nStable body text.")


# --- failures --------------------------------------------------------------


class TestEmptyAndBroken:
    def test_an_empty_file_is_skipped_and_reported(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "good.md", "# Real\n\nContent.")
        write(root, "empty.md", "")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["good.md"]
        assert result.files_discovered == 2
        assert result.files_skipped == 1
        assert result.errors[0].reason is LoadFailure.empty
        assert not result.ok

    @pytest.mark.parametrize("blank", ["", "   ", "\n\n\n", "\t\n  \r\n", "   \n \t "])
    def test_whitespace_only_files_are_treated_as_empty(
        self, tmp_path, blank: str
    ) -> None:
        root = tmp_path / "data"
        write(root, "blank.md", blank)

        result = MarkdownKnowledgeLoader(root).load()

        assert result.documents == []
        assert result.errors[0].reason is LoadFailure.empty

    def test_one_bad_file_does_not_stop_the_rest(self, tmp_path) -> None:
        root = tmp_path / "data"
        for index in range(5):
            write(root, f"notes/good-{index}.md", f"# Note {index}\n\nBody.")
        write(root, "notes/empty.md", "   ")
        (root / "notes" / "broken.md").write_bytes(b"\xff\xfe invalid")

        result = MarkdownKnowledgeLoader(root).load()

        assert result.files_discovered == 7
        assert result.files_loaded == 5
        assert result.files_skipped == 2

    def test_an_unreadable_file_is_reported_not_raised(
        self, tmp_path, monkeypatch
    ) -> None:
        """File permissions are unreliable on Windows, so the failure is
        injected at the read instead — the behaviour under test is the
        loader's handling, not the operating system's."""
        root = tmp_path / "data"
        write(root, "good.md", "# Fine\n\nReadable.")
        write(root, "locked.md", "# Locked\n\nUnreachable.")

        original = Path.read_text

        def refuse(self, *args, **kwargs):
            if self.name == "locked.md":
                raise PermissionError("file is locked by another process")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", refuse)
        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["good.md"]
        assert result.errors[0].reason is LoadFailure.unreadable
        assert result.errors[0].relative_path == "locked.md"

    def test_an_oversized_file_is_refused(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "huge.md", "x" * 5000)

        result = MarkdownKnowledgeLoader(root, max_bytes=1000).load()

        assert result.documents == []
        assert result.errors[0].reason is LoadFailure.too_large

    def test_errors_never_contain_a_traceback_or_absolute_path(
        self, tmp_path
    ) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "broken.md").write_bytes(b"\xff\xfe invalid")

        error = MarkdownKnowledgeLoader(root).load().errors[0]

        assert "Traceback" not in error.describe()
        assert str(tmp_path) not in error.model_dump_json()
        assert error.describe() == "broken.md: the file is not valid UTF-8"


# --- safety ----------------------------------------------------------------


class TestPathSafety:
    def test_nothing_outside_the_root_is_loaded(self, tmp_path) -> None:
        root = tmp_path / "data"
        write(root, "notes.md", "# Inside\n\nFine.")
        # A neighbouring file that must never become knowledge.
        (tmp_path / "secrets.md").write_text("GEMINI_API_KEY=real", encoding="utf-8")
        (tmp_path / ".env").write_text("GEMINI_API_KEY=real", encoding="utf-8")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["notes.md"]
        assert "GEMINI_API_KEY" not in " ".join(
            document.content for document in result.documents
        )

    def test_a_symlink_escaping_the_root_is_refused(self, tmp_path) -> None:
        """The knowledge root is a folder the user edits freely."""
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.md"
        secret.write_text("GEMINI_API_KEY=real", encoding="utf-8")

        root = tmp_path / "data"
        write(root, "notes.md", "# Inside\n\nFine.")
        try:
            (root / "escape.md").symlink_to(secret)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available to this user")

        result = MarkdownKnowledgeLoader(root).load()

        assert paths_of(result) == ["notes.md"]
        assert any(item.reason is LoadFailure.outside_root for item in result.errors)

    def test_a_traversal_name_cannot_escape(self, tmp_path) -> None:
        """`rglob` cannot produce `..`, and the containment check confirms it."""
        root = tmp_path / "data"
        write(root, "notes.md")
        loader = MarkdownKnowledgeLoader(root)

        assert not loader._within_root(root / ".." / ".env")
        assert not loader._within_root(tmp_path / "elsewhere.md")
        assert loader._within_root(root / "notes.md")

    def test_the_root_is_resolved_once(self, tmp_path) -> None:
        root = tmp_path / "data"
        root.mkdir()

        loader = MarkdownKnowledgeLoader(root / "." / ".." / "data")

        assert loader.root == root.resolve()
        assert loader.root.is_absolute()


class TestReadOnly:
    def test_loading_changes_nothing_on_disk(self, knowledge_root) -> None:
        """The user's data directory is the source of truth."""
        before = {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(knowledge_root.rglob("*"))
            if path.is_file()
        }

        MarkdownKnowledgeLoader(knowledge_root).load()

        after = {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(knowledge_root.rglob("*"))
            if path.is_file()
        }
        assert after == before

    def test_loading_creates_no_new_files(self, knowledge_root) -> None:
        before = sorted(path.name for path in knowledge_root.rglob("*"))

        MarkdownKnowledgeLoader(knowledge_root).load()

        assert sorted(path.name for path in knowledge_root.rglob("*")) == before

    def test_a_missing_directory_is_not_created(self, tmp_path) -> None:
        missing = tmp_path / "nonexistent"

        MarkdownKnowledgeLoader(missing).load()

        assert not missing.exists()


# --- service ---------------------------------------------------------------


class TestKnowledgeService:
    def test_it_reads_the_configured_directory(self, knowledge_root) -> None:
        settings = make_settings(knowledge_dir=knowledge_root)

        service = KnowledgeService(settings=settings)

        assert service.root == knowledge_root.resolve()
        assert service.load().files_loaded == 5

    def test_results_are_cached_between_calls(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)
        first = service.load()

        write(knowledge_root, "learning/rust.md", "# Rust\n\nOwnership.")

        # The cache holds a snapshot and does not pretend to watch the folder.
        assert service.load() is first
        assert service.load(refresh=True).files_loaded == 6

    def test_documents_can_be_narrowed_by_category(self, knowledge_root) -> None:
        service = KnowledgeService(root=knowledge_root)

        assert len(service.documents(category="profile")) == 2
        assert service.documents(category="PROFILE")  # case-insensitive
        assert service.documents(category="nonexistent") == []

    def test_a_document_can_be_fetched_by_its_identifier(
        self, knowledge_root
    ) -> None:
        service = KnowledgeService(root=knowledge_root)

        document = service.get("projects/bhishma.md")

        assert document is not None
        assert document.stem == "bhishma"
        # A pasted Windows path resolves to the same document.
        assert service.get("projects\\bhishma.md") == document
        assert service.get("does/not/exist.md") is None

    def test_a_missing_directory_is_reported_kindly(self, tmp_path) -> None:
        service = KnowledgeService(root=tmp_path / "nonexistent")

        assert not service.exists
        assert "No knowledge folder" in service.status_line()
        assert service.documents() == []

    def test_the_status_line_carries_counts_not_content(
        self, knowledge_root
    ) -> None:
        service = KnowledgeService(root=knowledge_root)

        line = service.status_line()

        assert "5 loaded" in line
        assert "Born in Pune" not in line


class TestResultSummary:
    def test_it_reports_counts_only(self, knowledge_root) -> None:
        result = MarkdownKnowledgeLoader(knowledge_root).load()

        rendered = result.render()

        assert "5 discovered" in rendered
        assert "5 loaded" in rendered
        assert "Born in Pune" not in rendered

    def test_grouping_preserves_path_order_within_a_category(
        self, knowledge_root
    ) -> None:
        grouped = MarkdownKnowledgeLoader(knowledge_root).load().by_category()

        assert [item.filename for item in grouped["profile"]] == [
            "career.md",
            "personal.md",
        ]

    def test_total_bytes_sums_the_documents(self, knowledge_root) -> None:
        result = MarkdownKnowledgeLoader(knowledge_root).load()

        assert result.total_bytes() == sum(
            item.size_bytes for item in result.documents
        )
