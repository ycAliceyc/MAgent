from __future__ import annotations
from .retrieval import LiteratureRetriever
from .recommendation import TARGET_SYNONYMS


def build_query(target: str, material_context: str) -> str:
    if target not in TARGET_SYNONYMS:
        raise ValueError(f'Unsupported target: {target}')
    return (f'{material_context} lead-free halide perovskite '
            f'{TARGET_SYNONYMS[target]} machine learning descriptors '
            'feature importance structure composition electronic properties')


def search_property(retriever: LiteratureRetriever, *, target: str,
                    material_context: str, top_k: int = 12,
                    property_filter: bool = False) -> tuple[str, list[dict]]:
    if top_k < 1:
        raise ValueError('top_k must be positive')
    query = build_query(target, material_context)
    evidence = retriever.search(query,k=top_k,
                              property_filter=target if property_filter else None)
    return query,evidence
