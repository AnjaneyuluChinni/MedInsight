import faiss
import re

from embeddings import get_embeddings


class VectorStore:
    def __init__(self):
        self.text_chunks = []
        self.index = None

    def build_index(self, chunks):
        if not chunks:
            raise ValueError("Cannot build an index from empty chunks.")

        self.text_chunks = chunks
        embeddings = get_embeddings(chunks)
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def search(self, query, k=3):
        if self.index is None or not self.text_chunks:
            return []

        candidate_count = min(max(k * 3, 6), len(self.text_chunks))
        query_embedding = get_embeddings([query])
        scores, indices = self.index.search(query_embedding, candidate_count)

        ranked_results = []

        for score, index in zip(scores[0], indices[0]):
            if not 0 <= index < len(self.text_chunks):
                continue

            chunk = self.text_chunks[index]
            ranked_results.append((self._rerank_score(query, chunk, float(score)), chunk))

        ranked_results.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in ranked_results[: min(k, len(ranked_results))]]

    def _rerank_score(self, query, chunk, semantic_score):
        query_tokens = self._tokenize(query)
        chunk_tokens = self._tokenize(chunk)

        if not query_tokens or not chunk_tokens:
            return semantic_score

        overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
        diagnosis_bonus = 0.0

        if any(token in query_tokens for token in {"diagnosis", "disease", "condition"}):
            diagnosis_terms = {"diagnosis", "diagnosed", "assessment", "impression", "angina", "disease"}
            if diagnosis_terms & chunk_tokens:
                diagnosis_bonus = 0.2

        return semantic_score + overlap + diagnosis_bonus

    @staticmethod
    def _tokenize(text):
        return set(re.findall(r"[a-zA-Z]+", text.lower()))