from ai_text_detector.preprocessing import clean_text


def test_removes_html_tags_and_decodes_entities():
    assert clean_text("<p>Hello &amp; welcome</p>") == "Hello welcome"


def test_replaces_punctuation_without_joining_words():
    assert clean_text("well-written, text!") == "well written text"


def test_handles_none_and_empty_values():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""
