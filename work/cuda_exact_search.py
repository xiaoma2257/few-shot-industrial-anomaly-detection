"""Optional CUDA backend for exhaustive cosine search on normalized vectors."""
import numpy as np
import torch


class CudaExactIndex:
    # Match the distance component of FAISS IndexFlatL2.search(q, 1).
    def __init__(self, cpu_index, chunk_size=8192):
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("CUDA exact search requires highest float32 matmul precision")
        vectors = cpu_index.reconstruct_n(0, cpu_index.ntotal)
        self.bank = torch.from_numpy(vectors).to("cuda")
        self.chunk_size = chunk_size

    @torch.inference_mode()
    def search(self, query, k):
        if k != 1:
            raise ValueError("Only one nearest neighbor is supported")
        query_gpu = torch.from_numpy(np.ascontiguousarray(query)).to(self.bank.device)
        best = torch.full((len(query_gpu),), -torch.inf, device=self.bank.device)
        neighbors = torch.zeros(len(query_gpu), device=self.bank.device, dtype=torch.long)
        for start in range(0, len(self.bank), self.chunk_size):
            similarity = query_gpu @ self.bank[start:start + self.chunk_size].T
            value, local = similarity.max(dim=1)
            improves = value > best
            best = torch.maximum(best, value)
            neighbors = torch.where(improves, local + start, neighbors)
        return (2 * (1 - best).clamp_min(0)).cpu().numpy()[:, None], neighbors.cpu().numpy()[:, None]
