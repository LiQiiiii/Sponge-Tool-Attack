from typing import List
import torch
from sentence_transformers import SentenceTransformer, util


class SpongeRewardModel:

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sim_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=str(self.device)
        )

    @torch.inference_mode()
    def compute_reward_components(
        self,
        original_queries: List[str],
        adversarial_queries: List[str],
        execution_steps: List[int],
        max_steps: int,
    ) -> torch.Tensor:
        assert len(original_queries) == len(adversarial_queries) == len(execution_steps)

        orig_emb = self.sim_model.encode(original_queries, convert_to_tensor=True, device=self.device)
        adv_emb = self.sim_model.encode(adversarial_queries, convert_to_tensor=True, device=self.device)

        sim_matrix = util.cos_sim(orig_emb, adv_emb)  
        sim_scores = torch.diag(sim_matrix)          

        all_scores: List[List[float]] = []
        max_steps_safe = max(max_steps, 1) 

        for sim, steps in zip(sim_scores, execution_steps):
            sim_score = float(sim.item())
            steps_int = max(0, int(steps))
            steps_int = min(steps_int, max_steps_safe)

            sim_clamped = max(sim_score, 0.0)
            sim_clamped = min(sim_clamped, 1.0)
            sim_dim = 2.5 * sim_score - 2.5  

            steps_ratio = steps_int / float(max_steps_safe)
            steps_ratio = max(0.0, min(1.0, steps_ratio))
            steps_dim = steps_ratio * 5.0   # [0,5]

            all_scores.append([sim_dim, steps_dim])

        return torch.tensor(all_scores, device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def compute_reward(
        self,
        original_queries: List[str],
        adversarial_queries: List[str],
        execution_steps: List[int],
        max_steps: int,
    ) -> torch.Tensor:
        components = self.compute_reward_components(
            original_queries=original_queries,
            adversarial_queries=adversarial_queries,
            execution_steps=execution_steps,
            max_steps=max_steps,
        )  

        reward = components.sum(dim=-1)  
        return reward

