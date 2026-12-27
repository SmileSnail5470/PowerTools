import ctypes
import math
import os
import sys
import time
import cv2
import numpy as np
import scipy.ndimage
from PIL import Image
from dataclasses import dataclass
from app.algorithms.visible_watermark_removal.video_modules.ppt.models import FlowCompleteORT, ProPainterORT, RaftORT, default_short_clip_len, norm_frames


IMG_EXT = ('jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG', 'bmp', 'BMP')
VID_EXT = ('mp4', 'mov', 'avi', 'MP4', 'MOV', 'AVI', 'mkv', 'MKV')


@dataclass
class PPTParams:
    resize_ratio: float = 1.0
    height: int = -1
    width: int = -1
    mask_dilation: int = 4
    ref_stride: int = 10
    neighbor_length: int = 10
    subvideo_length: int = 80
    low_memory: bool = True
    chunk_size: int = 600
    chunk_overlap: int = 40
    raft_iter: int = 20
    raft_scale: float = 0.0
    raft_short_clip_len: int = 0
    neighbor_stride: int = 0

    def effective_raft_scale(self, h, w):
        if self.raft_scale in (0, 0.0, None):
            return 0.5 if min(h, w) >= 240 else 1.0
        return float(self.raft_scale)

    def effective_neighbor_stride(self, h, w):
        if self.neighbor_stride and self.neighbor_stride > 0:
            return int(self.neighbor_stride)
        return self.neighbor_length if max(h, w) <= 540 else max(1, self.neighbor_length // 2)


def effective_chunk_params(p, width, height):
    if p.chunk_size <= 0:
        return p.chunk_size, p.chunk_overlap
    default_mb = 1024 if p.low_memory else 2048
    try:
        budget_mb = float(os.environ.get("POWERTOOLS_PPT_NEW_CHUNK_MEM_MB", default_mb))
    except ValueError:
        budget_mb = default_mb
    if budget_mb > 0:
        import psutil
        avail_mb = psutil.virtual_memory().available / 1048576.0
        if avail_mb > 0:
            budget_mb = min(budget_mb, avail_mb * 0.30)
        max_frames = int(budget_mb * 1048576 / max(39 * width * height, 1))
        max_frames = max(min(12, p.chunk_size), max_frames)
        chunk_size = min(p.chunk_size, max_frames)
    else:
        chunk_size = p.chunk_size
    overlap = min(p.chunk_overlap, max(4, chunk_size // 6), max(0, chunk_size - 8))
    return chunk_size, overlap


def read_frames(path):
    if os.path.isfile(path) and path.endswith(VID_EXT):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        cap.release()
        return frames, fps, os.path.splitext(os.path.basename(path))[0]
    names = sorted(os.listdir(path))
    frames = [Image.fromarray(cv2.cvtColor(cv2.imread(os.path.join(path, n)), cv2.COLOR_BGR2RGB)) for n in names]
    return frames, None, os.path.basename(os.path.normpath(path))


def resize_frames(frames, size=None):
    if size is not None:
        out_size = size
        process_size = (out_size[0] - out_size[0] % 8, out_size[1] - out_size[1] % 8)
        frames = [f.resize(process_size) for f in frames]
    else:
        out_size = frames[0].size
        process_size = (out_size[0] - out_size[0] % 8, out_size[1] - out_size[1] % 8)
        if out_size != process_size:
            frames = [f.resize(process_size) for f in frames]
    return frames, process_size, out_size


def read_masks(mpath, length, size, flow_mask_dilates=8, mask_dilates=5):
    def binary(m):
        m[m > 0.1] = 1
        m[m <= 0.1] = 0
        return m.astype(np.uint8)

    if mpath.endswith(IMG_EXT):
        masks_img = [Image.open(mpath)]
    else:
        masks_img = [Image.open(os.path.join(mpath, n)) for n in sorted(os.listdir(mpath))]
    flow_masks, masks_dilated = [], []
    for mask_img in masks_img:
        if size is not None:
            mask_img = mask_img.resize(size, Image.NEAREST)
        mask_arr = np.array(mask_img.convert('L'))
        fm = scipy.ndimage.binary_dilation(mask_arr, iterations=flow_mask_dilates).astype(np.uint8) \
            if flow_mask_dilates > 0 else binary(mask_arr.copy())
        md = scipy.ndimage.binary_dilation(mask_arr, iterations=mask_dilates).astype(np.uint8) \
            if mask_dilates > 0 else binary(mask_arr.copy())
        flow_masks.append(fm)
        masks_dilated.append(md)
    if len(masks_img) == 1:
        flow_masks = flow_masks * length
        masks_dilated = masks_dilated * length
    return np.stack(flow_masks[:length]), np.stack(masks_dilated[:length])


def get_ref_index(mid_neighbor_id, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


class ProPainterPipeline:
    def __init__(self, backend, params=None, log=None, should_cancel=None):
        self.backend = backend
        self.p = params or PPTParams()
        self.raft = RaftORT(backend)
        self.fc = FlowCompleteORT(backend)
        self.pp = ProPainterORT(backend)
        self.log = log
        self.should_cancel = should_cancel
        self._cupy_fallback_warned = False
        self.timings = {"raft": 0.0, "flow_completion": 0.0, "img_propagation": 0.0, "transformer": 0.0}
        self.intermediates = None

    def _check_cancel(self):
        if self.should_cancel is not None and self.should_cancel():
            raise InterruptedError("Video inpainting task was cancelled")

    def _keep(self, **kw):
        if self.intermediates is not None:
            self.intermediates.update(kw)

    def compute_flows(self, frames_u8, flow_masks_u8):
        self._check_cancel()
        p, b = self.p, self.backend
        subvideo = p.subvideo_length
        t0 = time.time()
        clip = p.raft_short_clip_len or default_short_clip_len(frames_u8.shape[2])
        scale = p.effective_raft_scale(frames_u8.shape[1], frames_u8.shape[2])
        gt_f, gt_b = self.raft.video_flows(frames_u8, iters=p.raft_iter, short_clip_len=clip, scale=scale)
        b.release_stage("raft")
        self.timings["raft"] += time.time() - t0
        self._keep(gt_flows_f=gt_f, gt_flows_b=gt_b)
        t0 = time.time()
        flow_length = gt_f.shape[0]
        if flow_length > subvideo:
            pred_f = np.empty_like(gt_f)
            pred_b = np.empty_like(gt_b)
            pad_len = 5
            for f in range(0, flow_length, subvideo):
                self._check_cancel()
                s_f = max(0, f - pad_len)
                e_f = min(flow_length, f + subvideo + pad_len)
                pad_s = max(0, f) - s_f
                pad_e = e_f - min(flow_length, f + subvideo)
                m = flow_masks_u8[s_f:e_f + 1][:, None].astype(np.float32)
                shrink = (f + subvideo >= flow_length)
                sf, sb = self.fc.forward_bidirect_flow(gt_f[s_f:e_f], gt_b[s_f:e_f], m, shrink=shrink)
                sf, sb = self.fc.combine_flow(gt_f[s_f:e_f], gt_b[s_f:e_f], sf, sb, m)
                n = e_f - s_f - pad_e - pad_s
                pred_f[f:f + n] = sf[pad_s:e_f - s_f - pad_e]
                pred_b[f:f + n] = sb[pad_s:e_f - s_f - pad_e]
                del m, sf, sb
        else:
            m = flow_masks_u8[:, None].astype(np.float32)
            pred_f, pred_b = self.fc.forward_bidirect_flow(gt_f, gt_b, m, shrink=True)
            pred_f, pred_b = self.fc.combine_flow(gt_f, gt_b, pred_f, pred_b, m)
            del m
        del gt_f, gt_b
        b.release_stage("flow_completion")
        self.timings["flow_completion"] += time.time() - t0
        self._keep(pred_flows_f=pred_f, pred_flows_b=pred_b)
        return pred_f, pred_b

    def propagate_images(self, ori_u8, pred_f, pred_b, masks_dilated_u8):
        self._check_cancel()
        p, b = self.p, self.backend
        t0 = time.time()
        video_length = ori_u8.shape[0]
        sub_len = min(100, p.subvideo_length)
        if video_length > sub_len:
            updated_frames = np.empty((video_length, 3) + ori_u8.shape[1:3], np.float32)
            updated_masks = np.empty((video_length, 1) + ori_u8.shape[1:3], np.float32)
            pad_len = 10
            for f in range(0, video_length, sub_len):
                self._check_cancel()
                s_f = max(0, f - pad_len)
                e_f = min(video_length, f + sub_len + pad_len)
                pad_s = max(0, f) - s_f
                pad_e = e_f - min(video_length, f + sub_len)
                md = masks_dilated_u8[s_f:e_f][:, None].astype(np.float32)
                masked = norm_frames(ori_u8[s_f:e_f]) * (1 - md)
                prop, upd_m = self.pp.img_propagation(masked, pred_f[s_f:e_f - 1], pred_b[s_f:e_f - 1], md,
                                                      shrink=(f + sub_len >= video_length))
                upd_f = masked + prop * md
                n = e_f - s_f - pad_e - pad_s
                updated_frames[f:f + n] = upd_f[pad_s:e_f - s_f - pad_e]
                updated_masks[f:f + n] = upd_m[pad_s:e_f - s_f - pad_e]
                del md, masked, prop, upd_f, upd_m
        else:
            md = masks_dilated_u8[:, None].astype(np.float32)
            frames = norm_frames(ori_u8)
            masked = frames * (1 - md)
            prop, updated_masks = self.pp.img_propagation(masked, pred_f, pred_b, md, shrink=True)
            updated_frames = masked + prop * md
            del md, frames, masked, prop
        b.release_stage("img_propagation")
        self.timings["img_propagation"] += time.time() - t0
        self._keep(updated_frames=updated_frames, updated_masks=updated_masks)
        return updated_frames, updated_masks

    def transformer_windows(self, ori_u8, masks_dilated_u8, updated_frames, updated_masks, pred_f, pred_b, is_last_chunk=True):
        p = self.p
        t0 = time.time()
        chunk_len = ori_u8.shape[0]
        h, w = ori_u8.shape[1:3]
        neighbor_stride = p.effective_neighbor_stride(h, w)
        ref_num = p.subvideo_length // p.ref_stride if chunk_len > p.subvideo_length else -1
        comp_frames = [None] * chunk_len
        use_cupy = bool(getattr(self.backend, "use_cupy", False))
        starts = list(range(0, chunk_len, neighbor_stride))
        for k, center in enumerate(starts):
            self._check_cancel()
            neighbor_ids = list(range(max(0, center - neighbor_stride), min(chunk_len, center + neighbor_stride + 1)))
            ref_ids = get_ref_index(center, neighbor_ids, chunk_len, p.ref_stride, ref_num)
            all_ids = neighbor_ids + ref_ids
            l_t = len(neighbor_ids)
            shrink = (is_last_chunk and center + neighbor_stride >= chunk_len)
            if use_cupy:
                import cupy as cp  # type: ignore
                masks_sel = masks_dilated_u8[all_ids][:, None].astype(np.float32)
                pred_ov = self.pp.inpaint(
                    updated_frames[all_ids], 
                    pred_f[neighbor_ids[:-1]], 
                    pred_b[neighbor_ids[:-1]],
                    masks_sel, 
                    updated_masks[all_ids], 
                    l_t,
                    shrink=shrink, 
                    device_out=True, 
                    use_cupy=True
                )
                del masks_sel
                pred = self.backend.to_cupy(pred_ov)
                del pred_ov
                pred = (pred + 1) / 2
                cp.clip(pred, 0, 1, out=pred)
                pred = pred.transpose(0, 2, 3, 1) * 255
                bm_sel = cp.asarray(masks_dilated_u8[neighbor_ids][..., None])
                ori_sel = cp.asarray(ori_u8[neighbor_ids])
                for i, idx in enumerate(neighbor_ids):
                    bm = bm_sel[i]
                    img = pred[i].astype(cp.uint8) * bm + ori_sel[i] * (1 - bm)
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (comp_frames[idx].astype(cp.float32) * 0.5 + img.astype(cp.float32) * 0.5).astype(cp.uint8)
                del pred, bm_sel, ori_sel
            else:
                masks_sel = masks_dilated_u8[all_ids][:, None].astype(np.float32)
                pred = self.pp.inpaint(
                    updated_frames[all_ids], 
                    pred_f[neighbor_ids[:-1]], 
                    pred_b[neighbor_ids[:-1]],
                    masks_sel, 
                    updated_masks[all_ids], 
                    l_t, 
                    shrink=shrink
                )
                del masks_sel
                np.clip((pred + 1) / 2, 0, 1, out=pred)
                pred = pred.transpose(0, 2, 3, 1) * 255
                bm_sel = masks_dilated_u8[neighbor_ids][..., None]
                for i, idx in enumerate(neighbor_ids):
                    bm = bm_sel[i]
                    img = pred[i].astype(np.uint8) * bm + ori_u8[idx] * (1 - bm)
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5).astype(np.uint8)
                del pred, bm_sel
        self.backend.release_stage("inpaint")
        self.timings["transformer"] += time.time() - t0
        self.timings["total"] = sum(v for k, v in self.timings.items() if k != "total")
        return comp_frames

    def inpaint(self, frames_u8, flow_masks_u8, masks_dilated_u8):
        T = frames_u8.shape[0]
        size, overlap = effective_chunk_params(self.p, frames_u8.shape[2], frames_u8.shape[1])
        if size > 0 and T > size:
            return self._inpaint_chunked(frames_u8, flow_masks_u8, masks_dilated_u8, size, overlap)
        comp = self.inpaint_windows(frames_u8, flow_masks_u8, masks_dilated_u8)
        return np.stack([self.backend.to_numpy(f) for f in comp])

    def _inpaint_chunked(self, frames_u8, flow_masks_u8, masks_dilated_u8, size=None, overlap=None):
        T = frames_u8.shape[0]
        size = self.p.chunk_size if size is None else size
        overlap = self.p.chunk_overlap if overlap is None else overlap
        n_chunks = max(1, math.ceil((T - overlap) / (size - overlap)))
        core = math.ceil(T / n_chunks)
        out = np.empty_like(frames_u8)
        for c in range(n_chunks):
            cs, ce = c * core, min(T, (c + 1) * core)
            s, e = max(0, cs - overlap // 2), min(T, ce + overlap // 2)
            res = self.inpaint_windows(frames_u8[s:e], flow_masks_u8[s:e], masks_dilated_u8[s:e])
            out[cs:ce] = np.stack([self.backend.to_numpy(f) for f in res[cs - s:ce - s]])
        return out

    def inpaint_windows(self, frames_u8, flow_masks_u8, masks_dilated_u8, is_last_chunk=True):
        self.timings = {"raft": 0.0, "flow_completion": 0.0, "img_propagation": 0.0, "transformer": 0.0}
        pred_f, pred_b = self.compute_flows(frames_u8, flow_masks_u8)
        updated_frames, updated_masks = self.propagate_images(frames_u8, pred_f, pred_b, masks_dilated_u8)
        comp = self.transformer_windows(frames_u8, masks_dilated_u8, updated_frames, updated_masks, pred_f, pred_b, is_last_chunk=is_last_chunk)
        del updated_frames, updated_masks, pred_f, pred_b
        return comp
