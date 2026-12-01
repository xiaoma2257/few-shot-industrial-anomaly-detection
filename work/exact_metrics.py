"""Exact binary AUROC via positive-vs-negative ranks, avoiding full ROC arrays.

No histogram approximation or quantization. Score ties get half credit.
This is useful for dense pixel evaluation with very sparse defect masks.
"""
import numpy as np

def pixel_auroc(masks,maps):
    if len(masks)!=len(maps): raise ValueError('Mismatched image count')
    positive=[]; negative=[]
    for mask,score in zip(masks,maps):
        mask=np.asarray(mask,dtype=bool).ravel(); score=np.asarray(score).ravel()
        if mask.shape!=score.shape or not np.isfinite(score).all(): raise ValueError('Invalid mask or score map')
        positive.append(score[mask]); negative.append(score[~mask])
    positive=np.concatenate(positive); negative=np.concatenate(negative)
    if not len(positive) or not len(negative): raise ValueError('AUROC requires both classes')
    negative.sort()
    lower=int(np.searchsorted(negative,positive,side='left').sum(dtype=np.int64))
    upper=int(np.searchsorted(negative,positive,side='right').sum(dtype=np.int64))
    return (lower+upper)/(2*len(positive)*len(negative))
