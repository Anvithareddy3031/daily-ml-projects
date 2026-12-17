import numpy as np


def evaluate(scores, train_mask, test, counts, k=20):
    """Recall@k, NDCG@k, tail-recall@k (test items in least-popular half), and
    mean popularity percentile of recommended items. Train items are excluded."""
    s = np.where(train_mask, -np.inf, scores)
    top = np.argsort(-s, axis=1)[:, :k]
    n_users, n_items = s.shape
    hit = (top[:, :, None] == test[:, None, :])          # U,k,T
    recall = hit.any(1).sum(1) / test.shape[1]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hit.any(2) * disc[None]).sum(1)
    idcg = disc[:min(test.shape[1], k)].sum()
    order = np.argsort(np.argsort(-counts, kind="stable"), kind="stable")  # 0 = most popular
    tail = order >= n_items // 2
    tail_test = tail[test]                                # U,T
    hit_t = hit.any(1)                                    # U,T
    tail_recall = (hit_t & tail_test).sum() / max(tail_test.sum(), 1)
    pop_pct = (1 - order[top] / n_items).mean()           # 1 = head
    return dict(recall=recall.mean(), ndcg=(dcg / idcg).mean(),
                tail_recall=tail_recall, rec_pop=pop_pct)
