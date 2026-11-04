
def rank_chunk(retrieved_chunks: dict, top_n: int = 3) -> list:
    k = 60
    chunk_score_D = {}

    for chunk, score in retrieved_chunks.items():

        sparse_rank, dense_rank = score

        rrf_score = 0

        if sparse_rank is not None:
            rrf_score += 1 / (k + sparse_rank)

        if dense_rank is not None:
            rrf_score += 1 / (k + dense_rank)

        print(f"For chunk: {chunk}, RRF score: {rrf_score}")

        chunk_score_D[chunk] = rrf_score

    # Sort by RRF score in descending order
    ranked_chunks = sorted(
        chunk_score_D.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    # Return only the top 3
    return ranked_chunks[:top_n]
