from collections_agent.sentences import HiddenTextFilter, SentenceBuffer, clean_sentence


def run(chunks):
    f = HiddenTextFilter()
    return "".join(f.push(c) for c in chunks) + f.flush()


def test_gemma_thought_block_removed_even_when_markers_are_split():
    chunks = ["<|chan", "nel>thought\nPlan: be kind. Offer", " options.<chan", "nel|>Sorry to hear", " that."]
    assert run(chunks) == "Sorry to hear that."


def test_qwen_think_block_removed():
    assert run(["<th", "ink>reasoning. more.</th", "ink>Hello."]) == "Hello."


def test_plain_text_and_lone_angle_bracket_pass():
    assert run(["Pay < $50 ", "today."]) == "Pay < $50 today."


def test_unclosed_block_is_dropped_at_the_end():
    assert run(["Hi. <think>never closed"]) == "Hi. "


def test_clean_sentence_strips_other_scripts_only_for_latin_calls():
    assert clean_sentence("Goodbye. 探") == ("Goodbye.", "探")
    assert clean_sentence("Rp 950.000 or ₱500, “ok”") == ("Rp 950.000 or ₱500, “ok”", "")
    assert clean_sentence("你好", latin_only=False) == ("你好", "")


def test_sentence_buffer_still_splits_after_filter():
    f, b = HiddenTextFilter(), SentenceBuffer()
    out = b.push(f.push("<|channel>thought\nx. y.<channel|>One. Two. "))
    assert out == ["One.", "Two."]
