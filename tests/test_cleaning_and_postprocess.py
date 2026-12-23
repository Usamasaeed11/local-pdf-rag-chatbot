from dataclasses import replace

from app.cleaning import clean_pages
from app.config import Settings
from app.postprocess import Passage, aggregate, keyword_scores, rerank
from app.rag import retrieve
from app.sync import sync
from conftest import make_pdf


# ---------------------------------------------------------------- cleaning
def _pages(n=5):
    return [f"ACME Corp Confidential\nSection {i}\nBody text of page {i} about leave policy.\nPage {i} of {n}" for i in range(1, n + 1)]


def _long_pages(n=6):
    """Pages like a real handbook: two-line header, several body lines, 'Report | N' footer."""
    return [
        f"ACME Corp Confidential\nEmployee Handbook 2026\nChapter {i}\nLine one of chapter {i}.\nLine two of chapter {i}.\n"
        f"Line three of chapter {i}.\nLine four of chapter {i}.\nACME Handbook | {i}" for i in range(1, n + 1)
    ]


def test_repeated_headers_footers_and_page_numbers_are_removed():
    cleaned = clean_pages(_pages())
    for i, text in enumerate(cleaned, start=1):
        assert "ACME" not in text and "Page" not in text
        assert f"Body text of page {i} about leave policy." in text


def test_section_headings_are_kept_but_real_headers_footers_are_removed():
    cleaned = clean_pages(_pages())
    assert all(f"Section {i}" in text for i, text in enumerate(cleaned, start=1))


def test_two_line_headers_and_separated_footers_are_removed_on_full_pages():
    cleaned = clean_pages(_long_pages())
    for i, text in enumerate(cleaned, start=1):
        assert "ACME" not in text and "Employee Handbook" not in text
        assert f"Chapter {i}" in text and f"Line four of chapter {i}." in text


def test_standalone_page_numbers_removed_even_in_short_documents():
    cleaned = clean_pages(["Intro text here.\n1", "More text here.\n- 2 -"])
    assert cleaned == ["Intro text here.", "More text here."]


def test_numbers_inside_the_body_are_kept():
    text = "Rules\n1\nFirst rule applies.\n2\nSecond rule applies.\n3\nThird rule applies.\nEnd of page"
    cleaned = clean_pages([text])[0]
    assert "\n2\n" in cleaned  # a list number in the middle of a page is real content


def test_a_line_repeated_in_the_body_only_is_not_removed():
    pages = [f"Title {i}\nUnique content {i}\nImportant warning\nMore content {i}\nEnd {i}" for i in range(5)]
    assert all("Important warning" in p for p in clean_pages(pages))  # middle line, not a header/footer


def test_hyphenated_line_breaks_are_joined_and_spaces_tidied():
    cleaned = clean_pages(["The inter-\nnational   rules\n\n\n\nare   clear.\u00ad"])[0]
    assert cleaned == "The international rules\n\nare clear."


def test_clean_pages_keeps_page_count_and_empty_pages():
    assert clean_pages(["", "text", "  "]) == ["", "text", ""]


def test_headers_never_reach_the_index(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "policy.pdf", _pages())
    sync(settings, embeddings, db=db, client=client)
    col = client.get_collection(db.get_index_info().collection)
    text = " ".join(col.get()["documents"])
    assert "leave policy" in text and "ACME" not in text and "Page 3 of 5" not in text


# ---------------------------------------------------------------- rerank
def P(text, distance, page=1, start=0, source="a.pdf"):
    return Passage(0, text, source, page, distance, start=start)


def test_keyword_scores_reward_matching_words():
    passages = [P("Cats sleep a lot.", 0.3), P("Vacation days are twenty per year.", 0.3)]
    scores = keyword_scores("How many vacation days per year?", passages)
    assert scores[1] > scores[0] == 0.0


def test_rerank_moves_the_exact_match_to_the_top():
    vague = P("General remarks about company culture and teamwork.", 0.30)
    exact = P("Employees receive twenty vacation days every year.", 0.34)
    ranked = rerank("how many vacation days per year", [vague, exact])
    assert ranked[0] is exact and ranked[0].score > ranked[1].score


def test_rerank_keeps_meaning_when_no_words_match():
    close = P("Alpha beta gamma.", 0.2)
    far = P("Delta epsilon zeta.", 0.6)
    assert rerank("completely different words", [far, close])[0] is close


# ---------------------------------------------------------------- aggregate
def test_overlapping_chunks_on_one_page_are_merged_without_repeating_text():
    first = P("The leave policy gives every employee twenty days of paid leave each year.", 0.3, start=0)
    second = P("twenty days of paid leave each year. Unused days carry over for one year.", 0.35, start=47)
    merged = aggregate([second, first])
    assert len(merged) == 1
    assert merged[0].text == (
        "The leave policy gives every employee twenty days of paid leave each year. "
        "Unused days carry over for one year."
    )
    assert merged[0].distance == 0.3


def test_different_pages_and_files_stay_separate_and_are_renumbered_by_score():
    low = P("page two text", 0.5, page=2)
    high = P("page one text", 0.2, page=1)
    other = P("other file text", 0.3, source="b.pdf")
    out = aggregate([low, high, other])
    assert [p.text for p in out] == ["page one text", "other file text", "page two text"]
    assert [p.number for p in out] == [1, 2, 3]


def test_exact_duplicates_are_dropped():
    assert len(aggregate([P("same text", 0.2), P("same text", 0.2)])) == 1


def test_non_overlapping_chunks_on_one_page_are_not_merged():
    a = P("first part of the page", 0.2, start=0)
    b = P("a much later part", 0.3, start=500)
    assert len(aggregate([a, b])) == 2


# ---------------------------------------------------------------- end to end
def test_retrieval_reranks_and_merges(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "hr.pdf", [
        "Employees receive twenty vacation days every year.\nUnused vacation days carry over for twelve months.",
    ])
    make_pdf(settings.documents_dir / "misc.pdf", ["The cafeteria serves lunch from noon until two."])
    sync(settings, embeddings, db=db, client=client)

    result = retrieve("how many vacation days per year", [], settings, db, client, embeddings)
    assert result.passages[0].source == "hr.pdf"
    assert [p.number for p in result.passages] == list(range(1, len(result.passages) + 1))


def test_rerank_can_be_switched_off(settings, db, client, embeddings):
    off = replace(settings, rerank=False)
    off.documents_dir.mkdir()
    make_pdf(off.documents_dir / "hr.pdf", ["Employees receive twenty vacation days every year."])
    sync(off, embeddings, db=db, client=client)
    result = retrieve("vacation days", [], off, db, client, embeddings)
    assert result.passages and all(p.score == 0.0 for p in result.passages)


def test_cleaning_version_is_part_of_the_index_signature(monkeypatch):
    import app.config as config

    before = Settings().index_signature
    monkeypatch.setattr(config, "PIPELINE_VERSION", "999")
    assert Settings().index_signature != before
