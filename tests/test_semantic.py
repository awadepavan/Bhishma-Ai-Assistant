"""Deterministic safety rules for semantic deduplication.

The measured facts these tests defend are recorded in app/memory/semantic.py:
on the configured embedding model, a contradiction scores *higher* than a
genuine paraphrase. Every rule here exists because similarity alone would get
that pair wrong.
"""

from __future__ import annotations

import pytest

from app.exceptions import InvalidInputError
from app.memory.embeddings.vectors import (
    cosine_similarity,
    normalize,
    pack,
    unpack,
    validate,
)
from app.memory.semantic import (
    MergeVerdict,
    Polarity,
    contradicts,
    distinguishing_terms,
    has_conflicting_specifics,
    may_merge,
    polarity,
    shares_subject,
)


class TestPolarity:
    @pytest.mark.parametrize(
        "text",
        [
            "User does not like Java.",
            "User doesn't enjoy meetings.",
            "User no longer uses Django.",
            "User dislikes verbose explanations.",
            "User never drinks coffee.",
            "User stopped learning Ruby.",
        ],
    )
    def test_detects_negative_statements(self, text: str) -> None:
        assert polarity(text) is Polarity.negative

    @pytest.mark.parametrize(
        "text",
        [
            "User likes Java.",
            "User is learning FastAPI.",
            "User prefers practical examples.",
            "User works as an AI Engineer.",
        ],
    )
    def test_detects_positive_statements(self, text: str) -> None:
        assert polarity(text) is Polarity.positive

    def test_handles_split_contractions(self) -> None:
        # Normalisation strips the apostrophe, so "doesn't" arrives as
        # "doesn t" and a naive word lookup would miss it entirely.
        assert polarity("User doesn't like Java.") is Polarity.negative


class TestContradiction:
    def test_negation_of_the_same_subject_is_a_contradiction(self) -> None:
        assert contradicts("User likes Java.", "User does not like Java.")

    def test_antonyms_are_a_contradiction(self) -> None:
        # Both statements are grammatically positive; only the verbs oppose.
        assert contradicts("User likes Python.", "User dislikes Python.")

    def test_negative_statements_about_different_things_do_not_contradict(self) -> None:
        # Without a shared subject, one being negative means nothing.
        assert not contradicts("User does not drink coffee.", "User likes Python.")

    def test_unrelated_statements_do_not_contradict(self) -> None:
        assert not contradicts("User enjoys hiking.", "User is learning FastAPI.")


class TestDistinguishingTerms:
    def test_collects_proper_nouns(self) -> None:
        assert distinguishing_terms("User is building Bhishma with FastAPI.") == {
            "bhishma",
            "fastapi",
        }

    def test_ignores_the_sentence_initial_capital(self) -> None:
        # "The" is capitalised because the sentence starts, not because it
        # names anything.
        assert distinguishing_terms("The user enjoys hiking.") == set()

    def test_ignores_the_word_user(self) -> None:
        assert distinguishing_terms("User enjoys hiking.") == set()

    def test_strips_trailing_punctuation(self) -> None:
        # "Python." and "Python" must be the same term, or every
        # sentence-final name would look like a different thing.
        assert distinguishing_terms("User uses Python.") == {"python"}

    def test_keeps_single_letter_names(self) -> None:
        # The "A" in "Project A" is the whole difference from "Project B".
        assert "a" in distinguishing_terms("User is working on Project A.")

    def test_keeps_identifiers_with_digits(self) -> None:
        assert "python3" in distinguishing_terms("user uses python3 daily")


class TestConflictingSpecifics:
    def test_different_named_things_conflict(self) -> None:
        assert has_conflicting_specifics(
            "User is working on Project A.", "User is working on Project B."
        )

    def test_elaboration_is_not_a_conflict(self) -> None:
        # One side naming more is detail, not disagreement.
        assert not has_conflicting_specifics(
            "User uses Python.", "User uses Python and Rust."
        )

    def test_no_names_means_no_conflict(self) -> None:
        assert not has_conflicting_specifics(
            "User prefers practical examples.", "User likes hands-on learning."
        )


class TestMayMerge:
    def test_merges_a_genuine_paraphrase(self) -> None:
        # The case semantic dedup exists for: almost no shared vocabulary.
        decision = may_merge(
            "User prefers practical programming examples.",
            "User learns best through hands-on coding examples.",
        )
        assert decision.verdict is MergeVerdict.merge

    def test_merges_identical_content(self) -> None:
        decision = may_merge("User enjoys hiking.", "user enjoys hiking")
        assert decision.is_merge

    @pytest.mark.parametrize(
        ("existing", "incoming"),
        [
            ("User likes Python.", "User dislikes Python."),
            ("User does not like Java.", "User likes Java."),
            ("User no longer uses Java.", "User uses Java."),
        ],
    )
    def test_never_merges_a_contradiction(self, existing: str, incoming: str) -> None:
        # These pairs score 0.86-0.88 cosine — higher than the true duplicate
        # above. No similarity threshold could separate them, which is the
        # entire reason this rule is not a threshold.
        decision = may_merge(existing, incoming)
        assert decision.verdict is MergeVerdict.conflict
        assert not decision.is_merge

    @pytest.mark.parametrize(
        ("existing", "incoming"),
        [
            ("User works as a Web Developer.", "User works as an AI Engineer."),
            ("User is working on Project A.", "User is working on Project B."),
            ("User is learning FastAPI.", "User is learning Django."),
        ],
    )
    def test_never_merges_different_specific_things(
        self, existing: str, incoming: str
    ) -> None:
        assert may_merge(existing, incoming).verdict is MergeVerdict.distinct

    def test_merges_an_elaboration(self) -> None:
        assert may_merge("User uses Python.", "User uses Python at work.").is_merge


class TestSharesSubject:
    def test_same_subject(self) -> None:
        assert shares_subject("User likes Python.", "User dislikes Python.")

    def test_different_subjects(self) -> None:
        assert not shares_subject("User likes Python.", "User enjoys hiking.")

    def test_empty_text_shares_nothing(self) -> None:
        assert not shares_subject("", "User likes Python.")


class TestVectors:
    def test_pack_round_trip_is_exact_for_float32(self) -> None:
        vector = [0.5, -0.25, 0.125, 1.0, 0.0]
        assert unpack(pack(vector)) == vector

    def test_packing_is_four_bytes_per_dimension(self) -> None:
        # The reason for this format over JSON: 768 dimensions is 3 KB here
        # and roughly 15 KB as JSON.
        assert len(pack([0.1] * 768)) == 768 * 4

    def test_rejects_a_truncated_blob(self) -> None:
        with pytest.raises(ValueError):
            unpack(b"\x00\x00\x80")

    def test_normalize_produces_a_unit_vector(self) -> None:
        result = normalize([3.0, 4.0])
        assert pytest.approx(sum(value**2 for value in result) ** 0.5) == 1.0

    def test_normalize_leaves_a_zero_vector_alone(self) -> None:
        assert normalize([0.0, 0.0]) == [0.0, 0.0]

    def test_cosine_of_identical_vectors_is_one(self) -> None:
        vector = normalize([1.0, 2.0, 3.0])
        assert pytest.approx(cosine_similarity(vector, vector)) == 1.0

    def test_cosine_of_orthogonal_vectors_is_zero(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    def test_cosine_of_mismatched_lengths_is_zero(self) -> None:
        # Different vector spaces must not silently produce a score.
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0

    def test_validate_rejects_an_empty_vector(self) -> None:
        with pytest.raises(InvalidInputError):
            validate([])

    def test_validate_rejects_nan(self) -> None:
        # NaN compares false against everything and propagates silently, so a
        # single bad value would quietly corrupt ranking rather than fail.
        with pytest.raises(InvalidInputError):
            validate([0.1, float("nan")])

    def test_validate_rejects_infinity(self) -> None:
        with pytest.raises(InvalidInputError):
            validate([float("inf"), 0.1])

    def test_validate_rejects_the_wrong_width(self) -> None:
        with pytest.raises(InvalidInputError):
            validate([0.1, 0.2], expected_dimensions=768)
