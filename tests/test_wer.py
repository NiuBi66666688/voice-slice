from voiceslice.wer import wer, corpus_wer, _lev

def test_identical():
    assert wer("a b c", "a b c") == 0.0

def test_one_sub():
    assert abs(wer("a b c", "a b d") - 1/3) < 1e-9

def test_empty_hyp():
    assert wer("a b", "") == 1.0

def test_corpus_wer_weights_by_words():
    assert abs(corpus_wer(["a b c d"], ["a b c x"]) - 0.25) < 1e-9

def test_lev_insert():
    assert _lev(["a"], ["a", "b"]) == 1
