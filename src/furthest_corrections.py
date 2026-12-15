import numpy as np
import torch

from S4M.models.detectors.ExtremeSAM import ExtremeSAM
from S4M.models.task_modules.prior_generators.interaction_simulator import (
    InteractionSimulator,
)
from S4M.models.task_modules.prior_generators.prompt_encoder import EmbeddingIndex
from src.sampling import furthest_points, mask_boundary_points


def use_furthest_corrections():
    """Make S4M's refinement rounds add furthest points instead of sampling the error map.

    Each corrective point is a positive point on the boundary of the ground-truth mask, the
    farthest from the four prompt points and the corrective points already added (greedy
    farthest-point sampling, deterministic given the prompt points). It does not depend on the
    prediction. Batch size 1, one lesion per image."""
    predict = ExtremeSAM.predict
    sample_error_point = InteractionSimulator.sample_prompt_point

    def predict_with_prompt_points(self, batch_inputs, batch_data_samples, rescale=True):
        assert len(batch_data_samples) == 1, "furthest corrections need batch size 1"
        sample = batch_data_samples[0]
        pools = torch.as_tensor(sample.gt_instances.anatomical_pole_pools).cpu().numpy()
        assert len(pools) == 1, "furthest corrections need one lesion per image"
        scale = np.asarray(sample.metainfo["scale_factor"], dtype=np.float64)
        # the prompt points are in the resized image, shifted to the pixel center: back to
        # original image pixels (x, y), the coordinates of the error maps
        InteractionSimulator.prompt_points = (pools[0] - 0.5) / scale
        return predict(self, batch_inputs, batch_data_samples, rescale)

    def sample_prompt_point(self):
        gt = ((self.error_maps["TP"][0] + self.error_maps["FN"][0]) > 0).cpu().numpy()
        candidates = mask_boundary_points(gt)
        if len(candidates) == 0:  # empty ground truth: nothing to be furthest from
            return sample_error_point(self)
        seeds = [InteractionSimulator.prompt_points]
        if self.yx is not None:
            seeds.append(self.yx[0].cpu().numpy())
        x, y = furthest_points(candidates, np.vstack(seeds), 1)[0]
        new_prompts = torch.tensor([[[x, y]]], dtype=torch.float32)  # [N, 1, 2]
        new_types = torch.tensor([[[EmbeddingIndex.POS.value]]])  # [N, 1, 1]
        if self.yx is None:
            self.yx, self.point_types = new_prompts, new_types
        else:
            self.yx = torch.cat([self.yx, new_prompts], dim=1)
            self.point_types = torch.cat([self.point_types, new_types], dim=1)
        return new_prompts, new_types

    ExtremeSAM.predict = predict_with_prompt_points
    InteractionSimulator.sample_prompt_point = sample_prompt_point
