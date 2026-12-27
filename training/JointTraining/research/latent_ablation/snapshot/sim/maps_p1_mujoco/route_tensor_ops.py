"""Torch-only route observation and board progress helpers."""
import math
import torch

def wrap(value):
    return torch.remainder(value + math.pi, 2. * math.pi) - math.pi


def rotate_xy(vector, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y = vector.unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y), dim=-1)


def batched_tokens(position, yaw, route, route_len, index, red, red_count):
    """Equivalent to the CPU path tangent and scene token encoders."""
    world = torch.arange(len(position), device=position.device)[:, None]
    slots = torch.arange(4, device=position.device)
    indices = index[:, None] + slots
    valid = indices < route_len[:, None]
    targets = route[world, indices.clamp(max=route.shape[1]-1)]
    last = route[world, (indices - 1).clamp(min=0, max=route.shape[1]-1)]
    x, y = (targets - last).unbind(-1)
    delta = wrap(torch.atan2(y, x) - yaw[:, None]).clamp(-.70, .70)
    goal = torch.zeros((len(position), 4, 8), device=position.device)
    goal[..., :2] = rotate_xy(targets - position[:, None], yaw[:, None]) / .10
    goal[..., 2] = delta.sin()
    goal[..., 3] = delta.cos()
    goal[..., 4] = slots / 3.
    goal[..., 5] = 1.
    goal[..., 7] = 1.
    goal = goal.masked_fill(~valid[..., None], 0.)

    red_delta = red - position[:, None]
    red_valid = torch.arange(red.shape[1], device=position.device) < red_count[:, None]
    order = red_delta.square().sum(-1).masked_fill(~red_valid, float("inf"))
    order = order.argsort(dim=1, stable=True)[:, :4]
    obstacles = torch.zeros_like(goal)
    obstacles[..., :2] = rotate_xy(red_delta[world, order], yaw[:, None]) / .10
    obstacles[..., 6:] = 1.
    obstacles.masked_fill_(~red_valid.gather(1, order)[..., None], 0.)
    return torch.cat((goal, obstacles), dim=1)


def board_progress(position, grid, visited):
    """Body-center grid rules; returns updated bitset, outside, red, early green, new blue."""
    row = torch.floor((.35 - position[:, 1]) / .14).long()
    col = torch.floor((position[:, 0] + .35) / .14).long()
    inside = (row >= 0) & (row < 5) & (col >= 0) & (col < 5)
    idx = row.clamp(0,4)*5 + col.clamp(0,4)
    tile = grid.gather(1, idx[:,None]).squeeze(1)
    bit = torch.ones_like(idx) << idx
    blue = inside & (tile == 4) & ((visited & bit) == 0)
    visited = visited | torch.where(blue, bit, 0)
    all_bits = torch.ones(25, device=position.device, dtype=torch.long) << torch.arange(25, device=position.device)
    required = ((grid == 4).long() * all_bits).sum(dim=1)
    all_blue = (visited & required) == required
    return visited, ~inside, inside & (tile == 1), inside & (tile == 3) & ~all_blue, blue, all_blue
