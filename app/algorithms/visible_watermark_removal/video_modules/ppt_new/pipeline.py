"""ProPainter video inpainting with onnxruntime only (no torch).

Mirrors ProPainter/inference_propainter.py (mode video_inpainting). All parameters have the
defaults of the torch script and can be changed.
"""
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import scipy.ndimage
from PIL import Image

from .models import FlowCompleteORT, ProPainterORT, RaftORT, default_short_clip_len
from .session import OrtBackend


@dataclass
class PPTParams:
    resize_ratio: float = 1.0       # resize scale for processing video
    height: int = -1                # processing height (-1: keep)
    width: int = -1                 # processing width (-1: keep)
    mask_dilation: int = 4          # mask dilation for video and flow masking
    ref_stride: int = 10            # stride of global reference frames
    neighbor_length: int = 10       # length of local neighboring frames
    subvideo_length: int = 80       # length of sub-video for long video inference
    raft_iter: int = 20             # iterations for RAFT inference
    raft_short_clip_len: int = 0    # frames per RAFT batch (0: same rule as torch, depends on width)
    raft_scale: float = 1.0         # <1.0 computes RAFT flow on a down-scaled video (faster, less memory)
    chunk_size: int = 600           # >0: split very long videos into independent chunks of this many frames
    chunk_overlap: int = 40         # overlap between chunks (frames)
    save_fps: int = 24
    save_frames: bool = True
    save_video: bool = False
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# input helpers (same semantics as inference_propainter.py)
# ----------------------------------------------------------------------------------------------
IMG_EXT = ('jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG', 'bmp', 'BMP')
VID_EXT = ('mp4', 'mov', 'avi', 'MP4', 'MOV', 'AVI', 'mkv', 'MKV')


def read_frames(path):
    """returns list of PIL RGB images, fps (or None), video name."""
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
        if not out_size == process_size:
            frames = [f.resize(process_size) for f in frames]
    return frames, process_size, out_size


def _binary_mask(mask, th=0.1):
    mask[mask > th] = 1
    mask[mask <= th] = 0
    return mask


def read_masks(mpath, length, size, flow_mask_dilates=8, mask_dilates=5):
    """-> flow_masks, masks_dilated as uint8 arrays (T,H,W) with values {0,1}."""
    if mpath.endswith(IMG_EXT):
        masks_img = [Image.open(mpath)]
    else:
        masks_img = [Image.open(os.path.join(mpath, n)) for n in sorted(os.listdir(mpath))]
    flow_masks, masks_dilated = [], []
    for mask_img in masks_img:
        if size is not None:
            mask_img = mask_img.resize(size, Image.NEAREST)
        mask_img = np.array(mask_img.convert('L'))
        if flow_mask_dilates > 0:
            fm = scipy.ndimage.binary_dilation(mask_img, iterations=flow_mask_dilates).astype(np.uint8)
        else:
            fm = _binary_mask(mask_img.copy()).astype(np.uint8)
        if mask_dilates > 0:
            md = scipy.ndimage.binary_dilation(mask_img, iterations=mask_dilates).astype(np.uint8)
        else:
            md = _binary_mask(mask_img.copy()).astype(np.uint8)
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


# ----------------------------------------------------------------------------------------------
# core
# ----------------------------------------------------------------------------------------------
class ProPainterPipeline:
    def __init__(self, backend, params=None, log=print):
        self.backend = backend
        self.p = params or PPTParams()
        self.raft = RaftORT(backend)
        self.fc = FlowCompleteORT(backend)
        self.pp = ProPainterORT(backend)
        self.log = log or (lambda *a, **k: None)
        self.timings = {}
        self.intermediates = None  # set to {} to keep intermediate results (debug / comparison)

    def _keep(self, **kw):
        if self.intermediates is not None:
            self.intermediates.update(kw)

    def inpaint(self, frames_u8, flow_masks_u8, masks_dilated_u8):
        """frames_u8 (T,H,W,3) RGB uint8 at processing size, masks (T,H,W) {0,1} -> (T,H,W,3) uint8."""
        T = frames_u8.shape[0]
        if self.p.chunk_size > 0 and T > self.p.chunk_size:
            return self._inpaint_chunked(frames_u8, flow_masks_u8, masks_dilated_u8)
        return self._inpaint(frames_u8, flow_masks_u8, masks_dilated_u8)

    def _inpaint_chunked(self, frames_u8, flow_masks_u8, masks_dilated_u8):
        T = frames_u8.shape[0]
        size, overlap = self.p.chunk_size, self.p.chunk_overlap
        n_chunks = max(1, math.ceil((T - overlap) / (size - overlap)))
        core = math.ceil(T / n_chunks)
        out = np.empty_like(frames_u8)
        for c in range(n_chunks):
            cs, ce = c * core, min(T, (c + 1) * core)
            s, e = max(0, cs - overlap // 2), min(T, ce + overlap // 2)
            self.log(f"chunk {c + 1}/{n_chunks}: frames [{s},{e}) core [{cs},{ce})")
            res = self._inpaint(frames_u8[s:e], flow_masks_u8[s:e], masks_dilated_u8[s:e])
            out[cs:ce] = res[cs - s:ce - s]
        return out

    def _inpaint(self, frames_u8, flow_masks_u8, masks_dilated_u8):
        p, b = self.p, self.backend
        video_length, h, w = frames_u8.shape[:3]
        frames = frames_u8.transpose(0, 3, 1, 2).astype(np.float32) / 255 * 2 - 1     # (T,3,H,W)
        flow_masks = flow_masks_u8[:, None].astype(np.float32)                           # (T,1,H,W)
        masks_dilated = masks_dilated_u8[:, None].astype(np.float32)

        # ---- compute flow ----
        t0 = time.time()
        clip = p.raft_short_clip_len or default_short_clip_len(w)
        gt_f, gt_b = self.raft.video_flows(frames, iters=p.raft_iter, short_clip_len=clip, scale=p.raft_scale)
        b.release_stage("raft")
        self.timings["raft"] = time.time() - t0
        self._keep(gt_flows_f=gt_f, gt_flows_b=gt_b)

        # ---- complete flow ----
        t0 = time.time()
        flow_length = gt_f.shape[0]
        if flow_length > p.subvideo_length:
            pred_f = np.empty_like(gt_f)
            pred_b = np.empty_like(gt_b)
            pad_len = 5
            for f in range(0, flow_length, p.subvideo_length):
                s_f = max(0, f - pad_len)
                e_f = min(flow_length, f + p.subvideo_length + pad_len)
                pad_len_s = max(0, f) - s_f
                pad_len_e = e_f - min(flow_length, f + p.subvideo_length)
                sf, sb = self.fc.forward_bidirect_flow(gt_f[s_f:e_f], gt_b[s_f:e_f], flow_masks[s_f:e_f + 1])
                sf, sb = self.fc.combine_flow(gt_f[s_f:e_f], gt_b[s_f:e_f], sf, sb, flow_masks[s_f:e_f + 1])
                n = e_f - s_f - pad_len_e - pad_len_s
                pred_f[f:f + n] = sf[pad_len_s:e_f - s_f - pad_len_e]
                pred_b[f:f + n] = sb[pad_len_s:e_f - s_f - pad_len_e]
        else:
            pred_f, pred_b = self.fc.forward_bidirect_flow(gt_f, gt_b, flow_masks)
            pred_f, pred_b = self.fc.combine_flow(gt_f, gt_b, pred_f, pred_b, flow_masks)
        del gt_f, gt_b, flow_masks
        b.release_stage("flow_completion")
        self.timings["flow_completion"] = time.time() - t0
        self._keep(pred_flows_f=pred_f, pred_flows_b=pred_b)

        # ---- image propagation ----
        t0 = time.time()
        masked_frames = frames * (1 - masks_dilated)
        sub_len = min(100, p.subvideo_length)
        if video_length > sub_len:
            updated_frames = np.empty_like(frames)
            updated_masks = np.empty_like(masks_dilated)
            pad_len = 10
            for f in range(0, video_length, sub_len):
                s_f = max(0, f - pad_len)
                e_f = min(video_length, f + sub_len + pad_len)
                pad_len_s = max(0, f) - s_f
                pad_len_e = e_f - min(video_length, f + sub_len)
                prop, upd_m = self.pp.img_propagation(masked_frames[s_f:e_f], pred_f[s_f:e_f - 1],
                                                      pred_b[s_f:e_f - 1], masks_dilated[s_f:e_f])
                md = masks_dilated[s_f:e_f]
                upd_f = frames[s_f:e_f] * (1 - md) + prop * md
                n = e_f - s_f - pad_len_e - pad_len_s
                updated_frames[f:f + n] = upd_f[pad_len_s:e_f - s_f - pad_len_e]
                updated_masks[f:f + n] = upd_m[pad_len_s:e_f - s_f - pad_len_e]
        else:
            prop, updated_masks = self.pp.img_propagation(masked_frames, pred_f, pred_b, masks_dilated)
            updated_frames = frames * (1 - masks_dilated) + prop * masks_dilated
        del masked_frames, prop, frames
        b.release_stage("img_propagation")
        self.timings["img_propagation"] = time.time() - t0
        self._keep(updated_frames=updated_frames, updated_masks=updated_masks)

        # ---- feature propagation + transformer ----
        t0 = time.time()
        ori_frames = frames_u8
        comp_frames = [None] * video_length
        neighbor_stride = p.neighbor_length // 2
        ref_num = p.subvideo_length // p.ref_stride if video_length > p.subvideo_length else -1
        binary_all = masks_dilated_u8[..., None].astype(np.uint8)  # (T,H,W,1)
        starts = list(range(0, video_length, neighbor_stride))
        for k, f in enumerate(starts):
            neighbor_ids = list(range(max(0, f - neighbor_stride), min(video_length, f + neighbor_stride + 1)))
            ref_ids = get_ref_index(f, neighbor_ids, video_length, p.ref_stride, ref_num)
            ids = neighbor_ids + ref_ids
            l_t = len(neighbor_ids)
            pred = self.pp.inpaint(updated_frames[ids], pred_f[neighbor_ids[:-1]], pred_b[neighbor_ids[:-1]],
                                   masks_dilated[ids], updated_masks[ids], l_t, shrink=(k == len(starts) - 1))
            pred = (pred + 1) / 2
            pred = pred.transpose(0, 2, 3, 1) * 255
            for i, idx in enumerate(neighbor_ids):
                bm = binary_all[idx]
                img = pred[i].astype(np.uint8) * bm + ori_frames[idx] * (1 - bm)
                if comp_frames[idx] is None:
                    comp_frames[idx] = img
                else:
                    comp_frames[idx] = comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5
                comp_frames[idx] = comp_frames[idx].astype(np.uint8)
        b.release_stage("inpaint")
        self.timings["transformer"] = time.time() - t0
        self.timings["total"] = sum(v for k, v in self.timings.items() if k != "total")
        return np.stack(comp_frames)


# ----------------------------------------------------------------------------------------------
# high level API
# ----------------------------------------------------------------------------------------------
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")


class PPTInferenceORT:
    """Drop-in style wrapper: video (dir / file) + mask (dir / png) -> output frames / video.

    precision: "fp32" (default, recommended on CPU) or "fp16" (recommended on CUDA; RAFT stays
    fp32 like ProPainter --fp16). A dict {model_name: precision} enables mixed setups.
    """

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, precision="fp32", providers=None, provider_options=None,
                 intra_op_num_threads=0, low_memory=True, session_factory=None, session_options=None,
                 enable_cpu_mem_arena=None, log=print, **params):
        self.backend = OrtBackend(model_dir, precision=precision, providers=providers,
                                  provider_options=provider_options, intra_op_num_threads=intra_op_num_threads,
                                  low_memory=low_memory, session_factory=session_factory,
                                  session_options=session_options,
                                  enable_cpu_mem_arena=enable_cpu_mem_arena)
        self.params = PPTParams(**params)
        self.log = log

    def load_inputs(self, video, mask, max_frames=-1):
        p = self.params
        frames, fps, video_name = read_frames(video)
        size = frames[0].size
        if not p.width == -1 and not p.height == -1:
            size = (p.width, p.height)
        if not p.resize_ratio == 1.0:
            size = (int(p.resize_ratio * size[0]), int(p.resize_ratio * size[1]))
        frames, size, out_size = resize_frames(frames, size)
        if max_frames > 0:
            frames = frames[:max_frames]
        flow_masks, masks_dilated = read_masks(mask, len(frames), size, p.mask_dilation, p.mask_dilation)
        frames_u8 = np.stack([np.array(f).astype(np.uint8) for f in frames])
        return frames_u8, flow_masks, masks_dilated, out_size, fps, video_name

    def run_arrays(self, frames_u8, flow_masks, masks_dilated, keep_intermediates=False):
        pipe = ProPainterPipeline(self.backend, self.params, log=self.log)
        if keep_intermediates:
            pipe.intermediates = {}
        try:
            out = pipe.inpaint(frames_u8, flow_masks, masks_dilated)
        finally:
            self.backend.release()
        self.timings = pipe.timings
        self.intermediates = pipe.intermediates
        return out

    def inference(self, video, mask, output_dir, max_frames=-1):
        p = self.params
        frames_u8, flow_masks, masks_dilated, out_size, fps, name = self.load_inputs(video, mask, max_frames)
        self.log(f"Processing: {name} [{len(frames_u8)} frames] process_size={frames_u8.shape[2]}x{frames_u8.shape[1]}")
        comp = self.run_arrays(frames_u8, flow_masks, masks_dilated)
        self.log("timings: " + ", ".join(f"{k}={v:.2f}s" for k, v in self.timings.items()))
        os.makedirs(output_dir, exist_ok=True)
        if p.save_frames:
            fdir = os.path.join(output_dir, "frames")
            os.makedirs(fdir, exist_ok=True)
            for idx, f in enumerate(comp):
                f = cv2.resize(f, out_size, interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(os.path.join(fdir, str(idx).zfill(4) + ".png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        if p.save_video:
            fps = fps or p.save_fps
            vw = cv2.VideoWriter(os.path.join(output_dir, "inpaint_out.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, out_size)
            for f in comp:
                vw.write(cv2.cvtColor(cv2.resize(f, out_size), cv2.COLOR_RGB2BGR))
            vw.release()
        return comp


def main():
    import argparse
    ap = argparse.ArgumentParser(description="ProPainter video inpainting (onnxruntime only)")
    ap.add_argument("-i", "--video", default="ProPainter/inputs/object_removal/bmx-trees")
    ap.add_argument("-m", "--mask", default="ProPainter/inputs/object_removal/bmx-trees_mask")
    ap.add_argument("-o", "--output", default="results")
    ap.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--providers", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no_low_memory", action="store_true")
    ap.add_argument("--enable_cpu_mem_arena", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--max_frames", type=int, default=-1)
    d = PPTParams()
    ap.add_argument("--resize_ratio", type=float, default=d.resize_ratio)
    ap.add_argument("--height", type=int, default=d.height)
    ap.add_argument("--width", type=int, default=d.width)
    ap.add_argument("--mask_dilation", type=int, default=d.mask_dilation)
    ap.add_argument("--ref_stride", type=int, default=d.ref_stride)
    ap.add_argument("--neighbor_length", type=int, default=d.neighbor_length)
    ap.add_argument("--subvideo_length", type=int, default=d.subvideo_length)
    ap.add_argument("--raft_iter", type=int, default=d.raft_iter)
    ap.add_argument("--raft_short_clip_len", type=int, default=d.raft_short_clip_len)
    ap.add_argument("--raft_scale", type=float, default=d.raft_scale)
    ap.add_argument("--chunk_size", type=int, default=d.chunk_size)
    ap.add_argument("--chunk_overlap", type=int, default=d.chunk_overlap)
    ap.add_argument("--save_fps", type=int, default=d.save_fps)
    ap.add_argument("--save_frames", action=argparse.BooleanOptionalAction, default=d.save_frames)
    ap.add_argument("--save_video", action=argparse.BooleanOptionalAction, default=d.save_video)
    a = ap.parse_args()
    pp = PPTInferenceORT(
        model_dir=a.model_dir, precision=a.precision, providers=a.providers or None,
        intra_op_num_threads=a.threads, low_memory=not a.no_low_memory,
        enable_cpu_mem_arena=a.enable_cpu_mem_arena,
        resize_ratio=a.resize_ratio, height=a.height, width=a.width,
        mask_dilation=a.mask_dilation, ref_stride=a.ref_stride,
        neighbor_length=a.neighbor_length, subvideo_length=a.subvideo_length,
        raft_iter=a.raft_iter, raft_short_clip_len=a.raft_short_clip_len, raft_scale=a.raft_scale,
        chunk_size=a.chunk_size, chunk_overlap=a.chunk_overlap, save_fps=a.save_fps,
        save_frames=a.save_frames, save_video=a.save_video)
    pp.inference(a.video, a.mask, a.output, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
