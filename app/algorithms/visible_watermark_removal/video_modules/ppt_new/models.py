"""numpy re-implementation of the python-side control flow of RAFT / RecurrentFlowCompleteNet /
InpaintGenerator. All heavy math runs in the ONNX sub-models through a backend (see session.py).

Every function mirrors the corresponding torch code in ProPainter (comments give the origin).
Arrays are float32, batch size is always 1 and dropped (T, C, H, W).
"""
import numpy as np

_ONE = np.ones((1,), np.float32)
_ZERO = np.zeros((1,), np.float32)


def _coords_grid(n, h, w):
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    grid = np.stack([xs, ys], axis=0)[None]
    return np.ascontiguousarray(np.broadcast_to(grid, (n, 2, h, w)))


# =============================================================================================
# RAFT (model/modules/flow_comp_raft.py::RAFT_bi + RAFT/raft.py)
# =============================================================================================
class RaftORT:
    def __init__(self, backend):
        self.b = backend

    def encode(self, frames):
        fmap, net, inp = self.b.run("raft_encoder", {"image": frames})
        return fmap, net, inp

    def _flow(self, fmap1, fmap2, net, inp, iters):
        b = self.b
        corr = b.run("raft_corr", {"fmap1": fmap1, "fmap2": fmap2}, device_out=True)
        n, _, h, w = net.shape
        coords1 = b.to_device(_coords_grid(n, h, w))
        net = b.to_device(net)
        inp = b.to_device(inp)
        for _ in range(iters):
            net, coords1 = b.run("raft_step", {"net": net, "inp": inp, "coords1": coords1,
                                              "corr0": corr[0], "corr1": corr[1], "corr2": corr[2],
                                              "corr3": corr[3]}, device_out=True)
        del corr
        return b.run("raft_upsample", {"net": net, "coords1": coords1})[0]

    def pairs(self, frames, iters=20):
        """RAFT_bi.forward: frames (t,3,H,W) -> flows_f, flows_b (t-1,2,H,W)."""
        fmap, net, inp = self.encode(frames)
        return self.pairs_from_features(fmap, net, inp, iters)

    def pairs_from_features(self, fmap, net, inp, iters=20):
        flows_f = self._flow(fmap[:-1], fmap[1:], net[:-1], inp[:-1], iters)
        flows_b = self._flow(fmap[1:], fmap[:-1], net[1:], inp[1:], iters)
        return flows_f, flows_b

    def video_flows(self, frames, iters=20, short_clip_len=None, scale=1.0):
        """inference_propainter.py "compute flow" block. frames (T,3,H,W) in [-1,1]."""
        T, _, H, W = frames.shape
        if scale != 1.0:
            frames, (H0, W0) = _resize_frames(frames, scale), (H, W)
        if short_clip_len is None:
            short_clip_len = default_short_clip_len(W)
        flows_f = np.empty((T - 1, 2) + frames.shape[2:], np.float32)
        flows_b = np.empty_like(flows_f)
        if T > short_clip_len:
            cache = None  # encoder outputs of the last frame of the previous clip
            for f in range(0, T, short_clip_len):
                end_f = min(T, f + short_clip_len)
                if f == 0:
                    feats = self.encode(frames[f:end_f])
                else:
                    new = self.encode(frames[f:end_f])
                    feats = tuple(np.concatenate([c, x], axis=0) for c, x in zip(cache, new))
                cache = tuple(x[-1:] for x in feats)
                if feats[0].shape[0] < 2:
                    continue
                ff, fb = self.pairs_from_features(*feats, iters=iters)
                s = max(f - 1, 0)
                flows_f[s:s + ff.shape[0]] = ff
                flows_b[s:s + fb.shape[0]] = fb
        else:
            flows_f[:], flows_b[:] = self.pairs(frames, iters)
        if scale != 1.0:
            flows_f = _resize_flows(flows_f, H0, W0)
            flows_b = _resize_flows(flows_b, H0, W0)
        return flows_f, flows_b


def default_short_clip_len(width):
    if width <= 640:
        return 12
    if width <= 720:
        return 8
    if width <= 1280:
        return 4
    return 2


def _resize_frames(frames, scale):
    import cv2
    T, C, H, W = frames.shape
    nh = int(H * scale) // 8 * 8
    nw = int(W * scale) // 8 * 8
    out = np.empty((T, C, nh, nw), np.float32)
    for i in range(T):
        out[i] = cv2.resize(frames[i].transpose(1, 2, 0), (nw, nh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
    return out


def _resize_flows(flows, H, W):
    import cv2
    T, _, h, w = flows.shape
    out = np.empty((T, 2, H, W), np.float32)
    sx, sy = W / w, H / h
    for i in range(T):
        f = cv2.resize(flows[i].transpose(1, 2, 0), (W, H), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
        out[i, 0] = f[0] * sx
        out[i, 1] = f[1] * sy
    return out


# =============================================================================================
# Recurrent flow completion (model/recurrent_flow_completion.py)
# =============================================================================================
class FlowCompleteORT:
    def __init__(self, backend):
        self.b = backend

    def _propagate(self, feat_mid):
        """BidirectionalPropagation.forward without the final fusion (done in fc_decoder)."""
        b = self.b
        t = feat_mid.shape[0]
        zeros = b.to_device(np.zeros((1,) + feat_mid.shape[1:], np.float32))
        frames = [feat_mid[i:i + 1] for i in range(t)]
        outs = {}
        for direction in ("backward", "forward"):
            order = range(t - 1, -1, -1) if direction == "backward" else range(t)
            res = [None] * t
            hist = []
            feat_prop = zeros
            for i, idx in enumerate(order):
                feeds = {"feat_current": frames[idx],
                         "feat_prop": feat_prop,
                         "feat_n2": hist[-2] if i > 1 else zeros,
                         "is_first": _ONE if i == 0 else _ZERO}
                if direction == "forward":
                    feeds["feat_backward"] = outs["backward"][idx]
                feat_prop = b.run(f"fc_{direction}_step", feeds, device_out=True)[0]
                hist.append(feat_prop)
                res[idx] = feat_prop
            outs[direction] = res
        to_np = b.to_numpy
        feat_b = np.concatenate([to_np(x) for x in outs["backward"]], axis=0)
        feat_f = np.concatenate([to_np(x) for x in outs["forward"]], axis=0)
        return feat_b, feat_f

    def forward(self, masked_flows, masks):
        """RecurrentFlowCompleteNet.forward (masking is done inside fc_encoder)."""
        feat_mid, feat_e1 = self.b.run("fc_encoder", {"flows": masked_flows[None], "masks": masks[None]})
        feat_b, feat_f = self._propagate(feat_mid)
        return self.b.run("fc_decoder", {"feat_b": feat_b, "feat_f": feat_f,
                                         "feat_mid": feat_mid, "feat_e1": feat_e1})[0]

    def forward_bidirect_flow(self, flows_f, flows_b, masks):
        """flows (t-1,2,H,W), masks (t,1,H,W) -> pred flows (t-1,2,H,W) x2."""
        masks_f = masks[:-1]
        masks_b = masks[1:]
        pred_f = self.forward(flows_f, masks_f)
        pred_b = self.forward(np.ascontiguousarray(flows_b[::-1]), np.ascontiguousarray(masks_b[::-1]))
        return pred_f, np.ascontiguousarray(pred_b[::-1])

    @staticmethod
    def combine_flow(flows_f, flows_b, pred_f, pred_b, masks):
        mf = masks[:-1]
        mb = masks[1:]
        return pred_f * mf + flows_f * (1 - mf), pred_b * mb + flows_b * (1 - mb)


# =============================================================================================
# ProPainter InpaintGenerator (model/propainter.py)
# =============================================================================================
class ProPainterORT:
    def __init__(self, backend):
        self.b = backend

    def img_propagation(self, masked_frames, flows_f, flows_b, masks):
        """img_prop_module (learnable=False, interpolation='nearest').

        masked_frames (t,3,H,W), flows (t-1,2,H,W), masks (t,1,H,W) -> prop_frames (t,3,H,W), masks (t,1,H,W)
        """
        b = self.b
        t = masked_frames.shape[0]
        # backward_1: frames t-1 .. 0, flows_forward[idx] for propagation, flows_backward[idx] for check
        feats_b, masks_b = [None] * t, [None] * t
        feat_prop = b.to_device(masked_frames[t - 1:t])
        mask_prop = b.to_device(masks[t - 1:t])
        feats_b[t - 1], masks_b[t - 1] = feat_prop, mask_prop
        for idx in range(t - 2, -1, -1):
            feat_prop, mask_prop = b.run("pp_img_prop_step", {
                "feat_current": masked_frames[idx:idx + 1], "mask_current": masks[idx:idx + 1],
                "feat_prop": feat_prop, "mask_prop": mask_prop,
                "flow_prop": flows_f[idx:idx + 1], "flow_check": flows_b[idx:idx + 1]}, device_out=True)
            feats_b[idx], masks_b[idx] = feat_prop, mask_prop
        # forward_1: frames 0 .. t-1 on top of the backward results, flows_backward[i-1] / flows_forward[i-1]
        out_f = np.empty_like(masked_frames)
        out_m = np.empty_like(masks)
        feat_prop, mask_prop = feats_b[0], masks_b[0]
        out_f[0], out_m[0] = b.to_numpy(feat_prop)[0], b.to_numpy(mask_prop)[0]
        for i in range(1, t):
            feat_prop, mask_prop = b.run("pp_img_prop_step", {
                "feat_current": feats_b[i], "mask_current": masks_b[i],
                "feat_prop": feat_prop, "mask_prop": mask_prop,
                "flow_prop": flows_b[i - 1:i], "flow_check": flows_f[i - 1:i]}, device_out=True)
            out_f[i], out_m[i] = b.to_numpy(feat_prop)[0], b.to_numpy(mask_prop)[0]
        return out_f, out_m

    def _feat_propagation(self, local_feat, ds_flows_f, ds_flows_b, prop_mask):
        """feat_prop_module (learnable=True) without the fuse (done in pp_transformer)."""
        b = self.b
        l_t = local_feat.shape[0]
        zf = np.zeros((1, 2) + local_feat.shape[2:], np.float32)
        frames = [local_feat[i:i + 1] for i in range(l_t)]
        masks = [prop_mask[i:i + 1] for i in range(l_t)]
        feats_b = [None] * l_t
        feat_prop = None
        for i, idx in enumerate(range(l_t - 1, -1, -1)):
            if i == 0:
                feeds = {"feat_current": frames[idx], "feat_prop": frames[idx], "flow_prop": zf,
                         "flow_check": zf, "mask_current": masks[idx], "is_first": _ONE}
            else:
                feeds = {"feat_current": frames[idx], "feat_prop": feat_prop,
                         "flow_prop": ds_flows_f[idx:idx + 1], "flow_check": ds_flows_b[idx:idx + 1],
                         "mask_current": masks[idx], "is_first": _ZERO}
            feat_prop = b.run("pp_backward_step", feeds, device_out=True)[0]
            feats_b[idx] = feat_prop
        feats_f = [None] * l_t
        for i in range(l_t):
            if i == 0:
                feeds = {"feat_current": feats_b[0], "feat_prop": feats_b[0], "flow_prop": zf,
                         "flow_check": zf, "mask_current": masks[0], "is_first": _ONE}
            else:
                feeds = {"feat_current": feats_b[i], "feat_prop": feat_prop,
                         "flow_prop": ds_flows_b[i - 1:i], "flow_check": ds_flows_f[i - 1:i],
                         "mask_current": masks[i], "is_first": _ZERO}
            feat_prop = b.run("pp_forward_step", feeds, device_out=True)[0]
            feats_f[i] = feat_prop
        to_np = b.to_numpy
        return (np.concatenate([to_np(x) for x in feats_b], axis=0),
                np.concatenate([to_np(x) for x in feats_f], axis=0))

    def inpaint(self, masked_frames, flows_f, flows_b, masks_in, masks_updated, num_local_frames, shrink=False):
        """InpaintGenerator.forward (eval). Returns pred (l_t,3,H,W) in [-1,1]."""
        l_t = num_local_frames
        enc_feat, ds_f, ds_b, prop_mask = self.b.run("pp_encoder", {
            "masked_frames": masked_frames, "masks_in": masks_in, "masks_updated": masks_updated,
            "flows_f": flows_f, "flows_b": flows_b})
        feats_b, feats_f = self._feat_propagation(enc_feat[:l_t], ds_f, ds_b, prop_mask)
        return self.b.run("pp_transformer", {"feats_b": feats_b, "feats_f": feats_f,
                                             "prop_mask": prop_mask, "enc_feat": enc_feat}, shrink=shrink)[0]
