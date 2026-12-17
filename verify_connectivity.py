"""VERIFICATION-ONLY: connectivity structure shared by the movement observation and the direct penalty.

Enabled by UAV_VERIFY_CONN_OBS=1 (observation) and UAV_VERIFY_CONN_PENALTY=shared (penalty). One batched
implementation serves both, so what a UAV is charged for is exactly what it can observe.

For every UAV i, D_i is the longest hop on its best route to the GS when each hop must go strictly closer to the
GS (the gs_reachable direction rule), choosing the route that minimises that longest hop:
    D_i = min( d(i,GS), min over j with d(j,GS) < d(i,GS) of max(d(i,j), D_j) ).
No range cut-off is applied, so D_i keeps growing with the size of the gap (D_i > 400 m = disconnected).
Its longest hop (u_i -> v_i) is the weak hop.

Penalty level  f(D) = 0.5*clip((D-340)/60, 0, 1) + 0.5*clip((D-400)/200, 0, 1).
For each task-holding UAV i (FOV or COM) with f(D_i) > 0 the responsible UAVs are
    i itself, the controllable ends of the weak hop, and, when D_i > 400 m, the idle UAV that can bridge the
    weak hop best (smallest R = max distance to its two ends).
They split  weight * f(D_i) / (number of task holders)  equally; the bridging UAV uses f(R) for its own part, so
it has a reason to approach before the gap is closed.
"""
import torch

NUM = 16
GS = NUM                      # index of the ground station among hop endpoints
RANGE_M = 400.0
FREE_M = 340.0
TAPER_M = 200.0
CONN_OBS_DIM = 10
TIE_M = 1e-3                   # metres; larger than the float32 error of the observation


def penalty_level(distance):
    return 0.5 * ((distance - FREE_M) / (RANGE_M - FREE_M)).clamp(0.0, 1.0) + 0.5 * (
        (distance - RANGE_M) / TAPER_M).clamp(0.0, 1.0)


def connectivity(pos, holder, idle, movable):
    """pos (B,16,3) metres with the GS at the origin; holder/idle/movable (B,16) bool."""
    b = pos.shape[0]
    dev = pos.device
    rows = torch.arange(b, device=dev)
    pts = torch.cat([pos, pos.new_zeros(b, 1, 3)], dim=1)                     # (B,17,3)
    hop = (pos[:, :, None, :] - pts[:, None, :, :]).norm(dim=-1)              # (B,16,17)
    d_gs = hop[:, :, GS]
    closer = torch.cat([d_gs[:, None, :] < d_gs[:, :, None],
                        torch.ones(b, NUM, 1, dtype=torch.bool, device=dev)], dim=2)
    best = torch.full((b, NUM + 1), float("inf"), device=dev, dtype=pos.dtype)
    best[:, GS] = 0.0
    nxt = torch.full((b, NUM), GS, dtype=torch.long, device=dev)
    wu = torch.zeros((b, NUM + 1), dtype=torch.long, device=dev)
    wv = torch.full((b, NUM + 1), GS, dtype=torch.long, device=dev)
    order = torch.argsort(d_gs, dim=1, stable=True)
    inf = float("inf")
    for k in range(NUM):
        i = order[:, k]
        row = hop[rows, i]
        cand = torch.where(closer[rows, i], torch.maximum(row, best), torch.full_like(row, inf))
        # equally good routes (same downstream weak hop): take the nearest next hop, not an arbitrary one
        tied = cand <= cand.min(dim=1, keepdim=True).values + TIE_M
        j = torch.where(tied, row, torch.full_like(row, inf)).min(dim=1).indices
        value = cand[rows, j]
        here = row[rows, j] >= best[rows, j]
        best[rows, i] = value
        nxt[rows, i] = j
        wu[rows, i] = torch.where(here, i, wu[rows, j])
        wv[rows, i] = torch.where(here, j, wv[rows, j])
    d = best[:, :NUM]
    wu, wv = wu[:, :NUM], wv[:, :NUM]
    level = penalty_level(d) * holder                                        # (B,16)
    ids = torch.arange(NUM, device=dev)

    # bridging UAV for each disconnected holder
    need = holder & (d > RANGE_M)
    to_u = torch.gather(hop, 2, wu[:, None, :].expand(b, NUM, NUM))           # [b,k,i] = d(k, u_i)
    to_v = torch.gather(hop, 2, wv[:, None, :].expand(b, NUM, NUM))
    reach = torch.maximum(to_u, to_v)
    usable = idle[:, :, None] & need[:, None, :] & (ids[None, :, None] != wu[:, None, :]) & (
        ids[None, :, None] != wv[:, None, :])
    reach = torch.where(usable, reach, torch.full_like(reach, inf))
    # co-located idle UAVs are equally good: the lowest id wins, independent of floating-point rounding
    k_help = (reach + 10.0 * TIE_M * ids[None, :, None]).min(dim=1).indices   # (B,16) per holder
    r_help = reach.gather(1, k_help[:, None, :])[:, 0, :]
    has_help = torch.isfinite(r_help)
    # an idle UAV wanted by several holders serves the one it can bridge best
    wants = (k_help[:, None, :] == ids[None, :, None]) & has_help[:, None, :]
    served = torch.where(wants, r_help[:, None, :].expand(b, NUM, NUM), torch.full_like(reach, inf))
    served = (served + 10.0 * TIE_M * ids[None, None, :]).min(dim=2).indices
    mine = served[rows[:, None], k_help] == ids[None, :]
    has_help = has_help & mine

    # duties: holder, weak-hop start, weak-hop end, bridging UAV
    me = ids[None, :].expand(b, NUM)
    ext_mov = torch.cat([movable, torch.zeros(b, 1, dtype=torch.bool, device=dev)], dim=1)
    active = level > 0
    start_ok = active & ext_mov.gather(1, wu) & (wu != me)
    end_ok = active & ext_mov.gather(1, wv)
    holder_ok = active & movable
    size = (holder_ok.long() + start_ok.long() + end_ok.long() + has_help.long()).clamp(min=1).to(pos.dtype)
    n_hold = holder.sum(dim=1, keepdim=True).clamp(min=1).to(pos.dtype)
    each = level / (n_hold * size)
    r_safe = torch.where(has_help, r_help, torch.zeros_like(r_help))
    each_help = penalty_level(r_safe) / (n_hold * size)
    who = torch.cat([me, wu, wv, k_help], dim=1)                              # (B,64)
    ok = torch.cat([holder_ok, start_ok, end_ok, has_help], dim=1)
    amount = torch.cat([each, each, each, each_help], dim=1) * ok
    share = torch.zeros((b, NUM + 1), dtype=pos.dtype, device=dev).scatter_add_(1, who, amount)[:, :NUM]

    # where each duty points to: holder at the weak hop -> other end, other holders -> their next hop
    point = lambda index: pts.gather(1, index[..., None].expand(b, NUM, 3))
    at_u, at_v = point(wu), point(wv)
    tgt = torch.cat([torch.where((wu == me)[..., None], at_v, point(nxt)), at_v, at_u, 0.5 * (at_u + at_v)], dim=1)
    score = torch.where((who[:, None, :] == ids[None, :, None]) & ok[:, None, :],
                        amount[:, None, :].expand(b, NUM, 4 * NUM), torch.full((b, NUM, 4 * NUM), -1.0, device=dev, dtype=pos.dtype))
    top, which = score.max(dim=2)
    duty = top > 0
    target = tgt.gather(1, which[..., None].expand(b, NUM, 3))
    return {"D": d, "next": nxt, "weak_u": wu, "weak_v": wv, "level": level, "share": share, "duty": duty,
            "target": target, "has_help": has_help, "helper": k_help, "next_pos": point(nxt),
            "size": size, "n_holders": n_hold}


def observation(pos, c, scale_m=1000.0):
    """(B,16,CONN_OBS_DIM): connected flag, D, next-hop vector and length, duty flag, vector/distance to the duty
    target, and the size of the charge."""
    nx = (c["next_pos"] - pos) / scale_m
    tg = (c["target"] - pos) / scale_m * c["duty"][..., None]
    return torch.stack([
        (c["D"] <= RANGE_M).to(pos.dtype), (c["D"] / scale_m).clamp(max=1.0),
        nx[..., 0], nx[..., 1], nx.norm(dim=-1),
        c["duty"].to(pos.dtype), tg[..., 0], tg[..., 1], tg.norm(dim=-1),
        (c["share"] * c["n_holders"]).clamp(max=1.0),
    ], dim=-1)
