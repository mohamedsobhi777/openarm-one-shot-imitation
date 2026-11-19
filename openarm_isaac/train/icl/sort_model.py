"""In-context decision model for multi-step tasks: variable number of demo key frames + one query frame ->
stop, or pick patch and goal patch (same heads as model.ICLModel) with padding masks over demo frames.

Frame-type embedding: demo frame k (after k steps) gets id k, the query gets QUERY_ID. Padded demo frames are
masked out of every attention. The stop head reads the mean of the query frame's tokens.

Options (added after the plain model stalled at picking any unsorted object, as the relational model had):
- demo_pointer: in every demo frame that precedes a step, a pointer finds the object moved next (supervised with the
  dataset's demo pick labels); the position-free appearance of the pointed-at cells forms one descriptor per demo
  step, and the pick adds the best (log-sum-exp) match between each query patch's appearance and those descriptors.
- goal_given_pick: the goal logits add a bilinear term with the query token at the picked patch (the label during
  training, the argmax at test), so the goal is the slot of the object that is picked. The sorting order is random,
  so with independent heads the pick and the goal can belong to two different valid objects.
- dest_pointer (needs demo_pointer): a second pointer finds, in the frame after each demo step, where the moved object
  was put (supervised with the demo's goal labels). The picked query patch weights the demo steps by its match
  scores, the weighted destination distribution is summarised by fixed 2-D position features, and a bilinear term
  between that summary and every query patch's position features is added to the goal logits: the goal is read from
  where the matching demonstrated object went (the camera is fixed, so a patch is the same place in every frame).
- joint_stop: the stop logit becomes the log-odds of "nothing to pick" against all patches together:
  stop_head(mean query token) - logsumexp(pick logits). With the usual losses (binary cross-entropy on stop, softmax
  cross-entropy on the pick) this is exactly one softmax over the 256 patches plus a stop class, so stopping competes
  with the pick evidence, including the match scores, instead of being read from the mean token alone.
- app_context (needs demo_pointer): the appearance embedding of a patch also sees its 3x3 neighbourhood (a
  convolution over the token grid, added to the per-token embedding). Size is read with 96% accuracy by a linear
  probe on one token and with 99% when the patches above and below are added.
- local_pick (needs demo_pointer and joint_stop): the pick logit of a patch is the match with the demonstrated
  objects plus a term that sees only that patch (a linear read of its frozen token and a learned bias per patch
  position: the camera and the bins are fixed), and the stop logit is a learned constant minus the log-sum-exp of
  the pick logits. Neither reads the query tokens after cross-attention. A diagnostic for the stop errors, which
  follow two counts (steps of the demonstration, objects already sorted; tables.py sortprior): this variant makes
  the same errors (sort_m6_s0: 0.74 of 450 test episodes against 0.80 without it), because every frozen token
  already tells how many objects are in the bins (figs/probe_context.py). The counts predict the stop label of
  0.85 of the training samples (icl.sort_label_prior); train_sort --balance-stop weights that away.
- stay_pointer (needs demo_pointer): the demonstration also shows which objects stay. A third pointer marks, in the
  demo frame after the last step, the patches of the objects still on the table (one sigmoid per patch, supervised
  with the generator's labels), and every query patch is matched against those patches with the same two
  projections as against the moved objects: stay = log-sum-exp over demo patches of (match + log sigmoid(pointer)).
  The match of a query patch then adds log sigmoid(match - stay), the log-probability that the demonstrated object it
  resembles most was moved and not left. Reason (tables.py sortstopwhy): the last model goes on after the last
  object almost only where an object that must stay shares its colour or its size with a moved demonstration
  object (0.02 of the final frames without such an object, 0.24 with two or more); an object of exactly that type
  is always among those the demonstration left, and nothing in the pick compared the two.
- type_match (needs demo_pointer): the two projections of the match are also trained directly on pairs of objects,
  one in the query frame and one in the first demonstration frame, with the generator's label "same colour and
  size" (loss_fn: a binary term on every pair through a learned scale and bias, and a ranking term that puts the
  demonstration objects of the query object's type first). Nothing changes in the forward pass that decides. Reason
  (tables.py sorthalfpick, figs/probe_appearance.py): what the models with the stay pointer still pick after the
  last object are objects of the other size, orange beside yellow and objects that share one feature with each of
  two moved objects, while a linear read of the frozen tokens tells all of them apart; the match was trained only
  through the pick and stop losses.
- stay_gain (with stay_pointer; default 1): the gate of the stay pointer, log sigmoid(match with the moved objects
  minus match with the left objects), is multiplied by this before it is added to the pick evidence. Reason
  (decision dumps of the models with stay_pointer and type_match): in about four of five final frames in which
  they go on, the picked object matches a left demonstration object better than any moved one, and the gate, which
  for a left object then subtracts only the difference of the two matches, leaves the pick above the stop. A larger
  gain can be set at evaluation (eval scripts: --stay-gain) or used in training (train_sort --stay-gain).
- diff_match (with stay_pointer): the pick adds the difference of the two matches, match with the moved objects
  minus match with the left objects, in place of the match with the moved objects plus the gate. Reason (tables.py
  sortdiffrule, sortstaygain; report "What is left: the gate, not the match"): with the gate, a half match, whose
  match with a moved object is itself above zero, keeps that match in its pick evidence and stays above the stop,
  while a decision that reads only the difference, on the same weights, gets 569 to 575 of 600 episodes against the
  models' 557 to 563, and a gate multiplied by 3 in training gets 563. With this option the level of the match with
  the moved objects no longer enters the pick, only its comparison with the left objects. stay_gain is not used. A
  checkpoint trained with it holds the buffer diff_match_on, so a script that builds the model without the option
  fails to load it instead of deciding with the gate.
- abstain_no_step (an attribute set after loading, not a training option; eval scripts: --abstain-no-step): with a
  demonstration that shows no step, the match is the log-sum-exp over no steps, minus infinity, instead of 0, so no
  patch is picked and the model stops. This is a rule, not something learned: training has no demonstration without
  a step. Reason: without a demonstration the models with stay_pointer move one object (5 of 30 closed-loop
  episodes completed, 28 to 42 of 600 right offline), the others almost never.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import decode  # noqa: F401  (same decoding of pointer + offset)


def position_features(grid: int, n_freq: int = 5) -> torch.Tensor:
    """(grid*grid, 2 + 4*n_freq) fixed features of each patch centre: x, y in (0, 1) and sin/cos at octave frequencies."""
    c = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
    y, x = torch.meshgrid(c, c, indexing="ij")
    xy = torch.stack([x.reshape(-1), y.reshape(-1)], -1)                      # row-major: index = v * grid + u
    ang = xy[:, None, :] * (torch.pi * 2 ** torch.arange(n_freq, dtype=torch.float32))[None, :, None]
    return torch.cat([xy, ang.sin().flatten(1), ang.cos().flatten(1)], -1)


class MaskedBlock(nn.Module):
    def __init__(self, d, heads, mlp=4, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x, kv=None, key_padding_mask=None):
        h = self.n1(x)
        k = h if kv is None else self.n1(kv)
        x = x + self.attn(h, k, k, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class SortICLModel(nn.Module):
    def __init__(self, in_dim=384, d=256, heads=8, n_spatial=2, n_cross=4, grids=None, n_frame_types=6, drop=0.1,
                 demo_pointer=False, goal_given_pick=False, dest_pointer=False, joint_stop=False, app_context=False,
                 local_pick=False, stay_pointer=False, type_match=False, stay_gain=1.0, diff_match=False):
        super().__init__()
        assert demo_pointer or not dest_pointer, "dest_pointer uses the match scores of demo_pointer"
        assert demo_pointer or not app_context, "app_context changes the appearance embedding of demo_pointer"
        assert (demo_pointer and joint_stop) or not local_pick, "local_pick reads the pick and the stop from the match scores"
        assert demo_pointer or not stay_pointer, "stay_pointer compares with the match scores of demo_pointer"
        assert demo_pointer or not type_match, "type_match trains the match projections of demo_pointer"
        assert stay_pointer or not diff_match, "diff_match compares with the match against the left objects of stay_pointer"
        self.type_match = type_match
        self.diff_match = diff_match   # the pick reads match(moved) - match(left) instead of match(moved) + gate
        self.stay_gain = stay_gain     # multiplies the gate of the stay pointer (1: the gate as first defined)
        self.abstain_no_step = False   # set after loading: a demonstration without a step then makes the model stop
        self.demo_pointer, self.goal_given_pick, self.dest_pointer, self.scale = demo_pointer, goal_given_pick, dest_pointer, d ** -0.5
        self.joint_stop, self.app_context, self.local_pick, self.stay_pointer = joint_stop, app_context, local_pick, stay_pointer
        grids = grids or {"overhead": 16, "wrist_left": 8, "wrist_right": 8}
        self.cams = list(grids); self.grids = grids
        self.proj = nn.Linear(in_dim, d)
        self.cam_emb = nn.Embedding(len(self.cams), d)
        self.frame_emb = nn.Embedding(n_frame_types, d)
        self.pos = nn.ParameterDict({c: nn.Parameter(torch.zeros(g * g, d)) for c, g in grids.items()})
        for p in self.pos.values():
            nn.init.trunc_normal_(p, std=0.02)
        self.spatial = nn.ModuleList([MaskedBlock(d, heads, drop=drop) for _ in range(n_spatial)])
        self.cross = nn.ModuleList([MaskedBlock(d, heads, drop=drop) for _ in range(n_cross)])
        self.norm = nn.LayerNorm(d)
        self.pick_logit = nn.Linear(d, 1); self.goal_logit = nn.Linear(d, 1)
        self.pick_off = nn.Linear(d, 2); self.goal_off = nn.Linear(d, 2)
        self.stop_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.drop = nn.Dropout(drop)
        if demo_pointer:
            self.dptr = nn.Linear(d, 1)
            self.app = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
            self.match_q = nn.Linear(d, d); self.match_k = nn.Linear(d, d)
            if app_context:
                self.app_ctx = nn.Conv2d(in_dim, d, 3, padding=1)
            if stay_pointer:
                self.sptr = nn.Linear(d, 1)
                nn.init.constant_(self.sptr.bias, -5.0)   # few patches hold an object that stayed: the gate starts near log(1/2) everywhere
            if type_match:
                self.tm_scale = nn.Parameter(torch.ones(())); self.tm_bias = nn.Parameter(torch.zeros(()))   # score -> "same type" logit
            if diff_match:
                self.register_buffer("diff_match_on", torch.ones(()))   # marks the checkpoint: a model built without the option does not load it
        if local_pick:
            self.pick_local = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 1))   # what the patch itself shows
            self.pick_pos = nn.Parameter(torch.zeros(grids["overhead"] ** 2))               # where it is (fixed camera, fixed bins)
            self.stop_bias = nn.Parameter(torch.zeros(()))
        if goal_given_pick:
            self.goal_q = nn.Linear(d, d); self.goal_k = nn.Linear(d, d)
        if dest_pointer:
            self.gptr = nn.Linear(d, 1)
            feat = position_features(grids["overhead"])
            self.register_buffer("dest_feat", feat, persistent=False)
            self.dest_q = nn.Linear(feat.shape[1], d); self.dest_k = nn.Linear(feat.shape[1], d)

    def appearance(self, raw):
        """Position-free appearance embedding of the external patches. raw: (..., n_ext, D) frozen tokens."""
        x = self.app(raw)
        if self.app_context:
            g = self.grids["overhead"]; lead = raw.shape[:-2]
            y = self.app[0](raw).reshape(-1, g, g, raw.shape[-1]).permute(0, 3, 1, 2)     # (N, D, g, g), row-major grid
            x = x + self.app_ctx(y).permute(0, 2, 3, 1).reshape(*lead, g * g, -1)
        return x

    def embed(self, tokens: dict, f: int, frame_ids):
        parts = []
        for ci, c in enumerate(self.cams):
            x = self.proj(tokens[c][:, f]) + self.pos[c][None] + self.cam_emb.weight[ci][None, None] + self.frame_emb(frame_ids[:, f])[:, None]
            parts.append(x)
        return self.drop(torch.cat(parts, dim=1))

    def forward(self, tokens: dict, frame_ids, valid, pick_idx=None):
        """tokens: cam -> (B, F, T_cam, D); frame_ids (B, F) long; valid (B, F) bool. Frame F-1 is the query.
        pick_idx (B,): the patch the goal is conditioned on with goal_given_pick (default: the argmax pick)."""
        B, Fn = frame_ids.shape
        frames = [self.embed(tokens, f, frame_ids) for f in range(Fn)]
        T = frames[0].shape[1]
        for blk in self.spatial:
            frames = [blk(x) for x in frames]
        demo = torch.cat(frames[:-1], dim=1)                                  # (B, (F-1)*T, d)
        demo_pad = (~valid[:, :-1]).repeat_interleave(T, dim=1)               # True = ignore
        q = frames[-1]
        q_pad = torch.zeros(B, T, dtype=torch.bool, device=q.device)
        for blk in self.cross:
            demo = blk(demo, key_padding_mask=demo_pad)
            q = blk(q, kv=torch.cat([demo, q], dim=1), key_padding_mask=torch.cat([demo_pad, q_pad], dim=1))
        q = self.norm(q)
        n_ext = self.grids["overhead"] ** 2
        ext = q[:, :n_ext]
        rows = torch.arange(B, device=ext.device)
        out = {}
        if self.local_pick:
            pick_logits = self.pick_local(tokens["overhead"][:, -1]).squeeze(-1) + self.pick_pos[None].to(ext.dtype)
        else:
            pick_logits = self.pick_logit(ext).squeeze(-1)
        if self.demo_pointer:
            Fd = Fn - 1
            demo_n = self.norm(demo).view(B, Fd, T, -1)[:, :, :n_ext]             # external patches of each demo frame
            ptr = self.dptr(demo_n).squeeze(-1)                                    # (B, Fd, n_ext)
            raw = tokens["overhead"]                                               # (B, Fn, n_ext, D)
            app_demo = self.appearance(raw[:, :Fd])
            desc = torch.einsum("bft,bftd->bfd", ptr.float().softmax(-1).to(app_demo.dtype), app_demo)
            qm = self.match_q(self.appearance(raw[:, -1]))                         # (B, n_ext, d)
            m = torch.einsum("btd,bfd->btf", qm, self.match_k(desc)).float() * self.scale
            has_step = torch.cat([valid[:, 1:Fd], torch.zeros_like(valid[:, :1])], 1)   # frame f precedes a step iff frame f+1 is a demo frame
            m = m.masked_fill(~has_step[:, None, :], -1e4)
            any_step = has_step.any(-1, keepdim=True)
            match = torch.where(any_step, torch.logsumexp(m, -1), torch.full_like(m[..., 0], -1e4 if self.abstain_no_step else 0.0))
            if self.stay_pointer:
                last = valid[:, :Fd].long().sum(1).clamp(min=1) - 1                # the demo frame after the last step
                sp = self.sptr(demo_n[rows, last]).squeeze(-1)                     # (B, n_ext): an object the demonstration left is here
                ms = torch.einsum("btd,bud->btu", qm, self.match_k(app_demo[rows, last])).float() * self.scale
                stay = torch.logsumexp(ms + F.logsigmoid(sp.float())[:, None, :], -1)   # best match with an object that stayed
                out["sptr_logits"] = sp; out["stay_match"] = stay; out["move_match"] = match   # both matches, before the gate
                if self.diff_match:
                    match = torch.where(any_step, match - stay, match)
                else:
                    match = match + torch.where(any_step, self.stay_gain * F.logsigmoid(match - stay), torch.zeros_like(match))
            pick_logits = pick_logits + match.to(pick_logits.dtype)
            out["dptr_logits"] = ptr
            if self.type_match:   # every query patch against every patch of the first demo frame (all objects on the table); loss only
                out["type_match"] = torch.einsum("btd,bud->btu", qm, self.match_k(app_demo[:, 0])).float() * self.scale
                out["tm_scale"] = self.tm_scale; out["tm_bias"] = self.tm_bias
        goal_logits = self.goal_logit(ext).squeeze(-1)
        idx = pick_logits.argmax(-1) if pick_idx is None else pick_idx
        if self.goal_given_pick:
            qp = ext[rows, idx]                                                    # query token at the picked patch
            goal_logits = goal_logits + (self.goal_q(ext) * self.goal_k(qp)[:, None]).sum(-1) * self.scale
        if self.dest_pointer:
            gp = self.gptr(demo_n).squeeze(-1)                                     # (B, Fd, n_ext)
            gp = torch.cat([gp[:, 1:], gp[:, :1]], 1)                              # step f is read in frame f+1 (the last entry is masked)
            w = torch.where(has_step.any(-1, keepdim=True), m[rows, idx].softmax(-1), torch.zeros_like(m[:, 0]))   # (B, Fd)
            dest = torch.einsum("bf,bft->bt", w, gp.float().softmax(-1))           # where the matching demo object was put
            summary = dest @ self.dest_feat                                        # (B, n_feat)
            goal_logits = goal_logits + (self.dest_q(self.dest_feat)[None] * self.dest_k(summary)[:, None]).sum(-1) * self.scale
            out["gptr_logits"] = gp; out["step_weights"] = w                       # (B, Fd): how much the pick reads each demo step
        if self.local_pick:
            stop_logit = self.stop_bias.float() - torch.logsumexp(pick_logits.float(), -1)
        else:
            stop_logit = self.stop_head(q.mean(1)).squeeze(-1)
            if self.joint_stop:
                stop_logit = stop_logit.float() - torch.logsumexp(pick_logits.float(), -1)
        out.update(pick_logits=pick_logits, goal_logits=goal_logits,
                   pick_off=torch.sigmoid(self.pick_off(ext)), goal_off=torch.sigmoid(self.goal_off(ext)),
                   stop_logit=stop_logit)
        return out


STAY_POS_WEIGHT = 20.0   # one to three of 256 patches hold an object that stayed


def loss_fn(out, batch, ptr_weight: float = 1.0):
    """batch["w"] (optional, (B,)): a weight per sample on the stop and the pick loss (train_sort --balance-stop)."""
    stop = batch["stop"]; w = batch.get("w")
    l_stop = F.binary_cross_entropy_with_logits(out["stop_logit"], stop, weight=w)
    act = stop < 0.5
    parts = {"stop": l_stop.item()}
    loss = l_stop
    if act.any():
        b = torch.arange(stop.shape[0], device=stop.device)[act]
        pi, gi = batch["pick_idx"][act], batch["goal_idx"][act]
        l_pick = F.cross_entropy(out["pick_logits"][act], pi) if w is None else (F.cross_entropy(out["pick_logits"][act], pi, reduction="none") * w[act]).mean()
        l_goal = F.cross_entropy(out["goal_logits"][act], gi)
        l_off = F.l1_loss(out["pick_off"][b, pi], batch["pick_off"][act]) + F.l1_loss(out["goal_off"][b, gi], batch["goal_off"][act])
        loss = loss + l_pick + l_goal + l_off
        parts.update(pick=l_pick.item(), goal=l_goal.item(), off=l_off.item())
    if "dptr_logits" in out and "dptr_idx" in batch and (batch["dptr_idx"] >= 0).any():   # auxiliary: the object moved at each demo step
        l_ptr = F.cross_entropy(out["dptr_logits"].flatten(0, 1), batch["dptr_idx"].flatten(), ignore_index=-100)
        loss = loss + ptr_weight * l_ptr; parts["demo_ptr"] = l_ptr.item()
    if "gptr_logits" in out and "gdst_idx" in batch and (batch["gdst_idx"] >= 0).any():   # auxiliary: where each demo step put it
        l_dst = F.cross_entropy(out["gptr_logits"].flatten(0, 1), batch["gdst_idx"].flatten(), ignore_index=-100)
        loss = loss + ptr_weight * l_dst; parts["demo_dst"] = l_dst.item()
    if "sptr_logits" in out and "stay_mask" in batch and batch["has_stay"].any():         # auxiliary: the objects the demo left
        hs = batch["has_stay"]
        l_stay = F.binary_cross_entropy_with_logits(out["sptr_logits"][hs], batch["stay_mask"][hs], pos_weight=out["sptr_logits"].new_tensor(STAY_POS_WEIGHT))
        loss = loss + ptr_weight * l_stay; parts["demo_stay"] = l_stay.item()
    if "type_match" in out and "tm_same" in batch and batch["tm_qmask"].any():            # auxiliary: same type or not, for pairs of objects
        s = out["type_match"]; rows = torch.arange(s.shape[0], device=s.device)[:, None, None]
        sc = s[rows, batch["tm_q"][:, :, None], batch["tm_d"][:, None, :]]                 # (B, O, O): query object against demo object
        pair = batch["tm_qmask"][:, :, None] & batch["tm_dmask"][:, None, :]; same = batch["tm_same"]
        l_tm = F.binary_cross_entropy_with_logits(out["tm_scale"] * sc[pair] + out["tm_bias"], same[pair])
        pos = same.sum(-1); use = batch["tm_qmask"] & (pos > 0)                             # query objects whose type the demonstration shows
        if use.any():   # the demo objects of its type before every other demo object
            logp = F.log_softmax(sc.masked_fill(~batch["tm_dmask"][:, None, :], -1e4), -1)
            l_tm = l_tm + (-(same * logp).sum(-1)[use] / pos[use]).mean()
        loss = loss + ptr_weight * l_tm; parts["type_match"] = l_tm.item()
    return loss, parts
