"""默写题: Minimal BPE Tokenizer
要求: 从词级语料统计相邻符号对频次，迭代合并最高频对并支持 tokenize。
"""


class SimpleBPE:
    def __init__(self):
        self.merges = []

    def _get_stats(self, vocab: dict) -> dict:
        raise NotImplementedError("TODO: count adjacent symbol pairs weighted by word freq")

    def _merge_vocab(self, pair: tuple[str, str], vocab: dict) -> dict:
        raise NotImplementedError("TODO: merge occurrences of pair across vocab")

    def fit(self, corpus: list[str], num_merges: int) -> None:
        raise NotImplementedError("TODO: fit BPE merge rules")

    def tokenize(self, text: str) -> list[str]:
        raise NotImplementedError("TODO: apply learned merges to tokenize text")
