import numpy as np
import torch
from .latent_control import scene_tokens, wrap

def camera_scene(pose, route, index, red):
    targets = route[index:index + 4]
    tangents = targets - route[index-1:index-1+len(targets)]
    heading = np.arctan2(tangents[:, 1], tangents[:, 0])
    heading = pose[2] + np.clip(wrap(heading - pose[2]), -.70, .70)
    return scene_tokens(pose, np.column_stack((targets, heading)), red)


class MotionController:
    def __init__(self, actor):
        self.actor = actor
        self.device = next(actor.parameters()).device

    @torch.inference_mode()
    def predict(self, states, pose, route, index, red):
        scene = camera_scene(pose, route, index, red)
        history = torch.as_tensor(np.asarray(states)[None], device=self.device)
        tokens = torch.as_tensor(scene[None], device=self.device)
        output = self.actor(history, tokens)[0][0]
        if output.shape != (8,) or not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite or malformed Actor output")
        return output.clamp(-1., 1.).cpu().numpy()
