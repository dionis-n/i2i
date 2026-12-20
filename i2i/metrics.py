"""Метрики из условия задачи. Запросы без релевантных объявлений не участвуют в среднем."""
import numpy as np


def ndcg_at_k(ranked, relevant, k=10) -> float:
    gains = [1 / np.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant]
    return sum(gains) / sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))


def recall_at_k(ranked, relevant, k=100) -> float:
    return sum(item in relevant for item in ranked[:k]) / len(relevant)
