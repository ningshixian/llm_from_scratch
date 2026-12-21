from _loader import load_drill_module

REF = "02_whiteboard/01_primitives/06_bpe_minimal.py"


def test_simple_bpe_fit_and_tokenize():
    mod = load_drill_module(REF)
    bpe = mod.SimpleBPE()
    corpus = ["low", "low", "low", "lower", "newest", "widest"]
    bpe.fit(corpus, num_merges=5)
    assert len(bpe.merges) == 5
    tokens = bpe.tokenize("low newest")
    assert isinstance(tokens, list) and len(tokens) > 0
    assert "".join(tokens).replace("</w>", "") == "lownewest"
