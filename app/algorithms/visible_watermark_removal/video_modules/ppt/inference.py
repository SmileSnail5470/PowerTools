import gc
import logging
import math
import os
import time
import cv2
import numpy as np
import scipy.ndimage
from PIL import Image
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from app.algorithms.visible_watermark_removal.video_modules.ppt.pipeline import (
    PPTParams,
    ProPainterPipeline,
    effective_chunk_params,
    read_frames,
    read_masks,
    resize_frames,
)
from app.algorithms.visible_watermark_removal.video_modules.ppt.session import OrtBackend, resolve_model_dir


ppt_logger = logging.getLogger("ppt")


def _env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value else default


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value else default


class PPTInferenceORT:
    def __init__(
        self,
        onnx_paths,
        resize_ratio=1.0,
        height=-1,
        width=-1,
        mask_dilation=4,
        ref_stride=10,
        neighbor_length=10,
        subvideo_length=80,
        low_memory=True,
        chunk_size=600,
        chunk_overlap=40,
    ):
        self.onnx_paths = onnx_paths
        self.model_dir = resolve_model_dir(onnx_paths)
        self.resize_ratio = resize_ratio
        self.height = height
        self.width = width
        self.mask_dilation = mask_dilation
        self.ref_stride = ref_stride
        self.neighbor_length = neighbor_length
        self.subvideo_length = subvideo_length
        self.low_memory = low_memory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.log = None
        self.should_cancel = None
        self.params = PPTParams(
            resize_ratio=resize_ratio, height=height, width=width, mask_dilation=mask_dilation,
            ref_stride=ref_stride, neighbor_length=neighbor_length, subvideo_length=subvideo_length,
            low_memory=low_memory, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            raft_iter=_env_int("POWERTOOLS_PPT_NEW_RAFT_ITER", 20),
            raft_scale=_env_float("POWERTOOLS_PPT_NEW_RAFT_SCALE", 0.0),
            raft_short_clip_len=_env_int("POWERTOOLS_PPT_NEW_RAFT_SHORT_CLIP_LEN", 0),
            neighbor_stride=_env_int("POWERTOOLS_PPT_NEW_NEIGHBOR_STRIDE", 0),
        )
        self.backend = OrtBackend(
            self.model_dir,
            intra_op_num_threads=_env_int("POWERTOOLS_PPT_NEW_THREADS", 0),
            low_memory=low_memory,
        )
        self.pipeline = ProPainterPipeline(self.backend, self.params, log=None, should_cancel=None)
        self.frames_name = []
        self.timings = {}

    def set_cancel_callback(self, callback):
        self.should_cancel = callback
        self.pipeline.should_cancel = callback

    def _log(self, msg, debug=True):
        if not debug:
            return
        if callable(self.log):
            self.log(msg)
        else:
            ppt_logger.info(msg)

    def release(self):
        self.backend.release_all()

    def _compute_sizes(self, input_frames_dir):
        first_frame = cv2.imread(os.path.join(input_frames_dir, self.frames_name[0]))
        h, w = first_frame.shape[:2]
        out_size = (w, h)
        size = out_size
        if self.width != -1 and self.height != -1:
            size = (self.width, self.height)
        if self.resize_ratio != 1.0:
            size = (int(self.resize_ratio * size[0]), int(self.resize_ratio * size[1]))
        process_size = (size[0] - size[0] % 8, size[1] - size[1] % 8)
        return process_size, out_size

    def _load_frames_range(self, input_frames_dir, start, end, process_size):
        pw, ph = process_size
        ori = np.empty((end - start, ph, pw, 3), dtype=np.uint8)
        for i in range(end - start):
            frame = cv2.imread(os.path.join(input_frames_dir, self.frames_name[start + i]))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if (frame.shape[1], frame.shape[0]) != (pw, ph):
                frame = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
            ori[i] = frame
        return ori

    def _load_ori_frames_range(self, input_frames_dir, start, end, process_size):
        return self._load_frames_range(input_frames_dir, start, end, process_size)

    def _load_masks_range(self, masks_dir, start, end, process_size, dilates=4):
        pw, ph = process_size
        count = end - start

        def dilate(path):
            mask_arr = np.array(Image.open(path).resize((pw, ph), Image.NEAREST).convert("L"))
            if dilates > 0:
                return (scipy.ndimage.binary_dilation(mask_arr, iterations=dilates) > 0).astype(np.uint8)
            return (mask_arr > 0.1).astype(np.uint8)

        if os.path.isfile(masks_dir):
            m = dilate(masks_dir)
            return np.broadcast_to(m, (count, ph, pw)).copy()
        mask_names = sorted(os.listdir(masks_dir))
        if not mask_names:
            raise ValueError(f"no mask files found in {masks_dir}")
        if len(mask_names) == 1:
            m = dilate(os.path.join(masks_dir, mask_names[0]))
            return np.broadcast_to(m, (count, ph, pw)).copy()
        masks = np.empty((count, ph, pw), dtype=np.uint8)
        for i in range(count):
            idx = start + i
            mname = mask_names[idx] if idx < len(mask_names) else mask_names[-1]
            masks[i] = dilate(os.path.join(masks_dir, mname))
        return masks

    def _plan_chunks(self, total_frames, chunk_size=None, overlap=None):
        chunk_size = self.chunk_size if chunk_size is None else chunk_size
        overlap = self.chunk_overlap if overlap is None else overlap
        if chunk_size <= 0 or total_frames <= chunk_size:
            return [(0, total_frames, 0, total_frames)]
        target_core = max(1, chunk_size - overlap)
        n_chunks = max(1, math.ceil((total_frames - overlap) / target_core))
        core_size = math.ceil((total_frames - overlap) / n_chunks)
        chunks = []
        for i in range(n_chunks):
            core_start = i * core_size
            core_end = min(total_frames, core_start + core_size)
            if i == n_chunks - 1:
                core_end = total_frames
            half_overlap = overlap // 2
            chunk_start = max(0, core_start - half_overlap)
            chunk_end = min(total_frames, core_end + half_overlap)
            if i == 0:
                chunk_start = 0
            if i == n_chunks - 1:
                chunk_end = total_frames
            chunks.append((chunk_start, chunk_end, core_start, core_end))
        return chunks

    def _imwrite(self, bgr_img, file_path, params=None):
        os.makedirs(os.path.abspath(os.path.dirname(file_path)), exist_ok=True)
        return cv2.imwrite(file_path, bgr_img, params)

    def _write_output_frame(self, idx, rgb_frame, out_size, output_dir):
        frame = cv2.resize(rgb_frame, out_size, interpolation=cv2.INTER_CUBIC)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self._imwrite(frame, os.path.join(output_dir, self.frames_name[idx]))

    def _queue_output_frame(self, writer, pending, idx, frame, out_size, output_dir):
        pending.append(writer.submit(self._write_output_frame, idx, frame, out_size, output_dir))
        if len(pending) >= 2:
            pending.popleft().result()

    def inference(self, input_frames_dir, masks_dir, output_dir, debug=True):
        try:
            return self._inference_impl(input_frames_dir, masks_dir, output_dir, debug=debug)
        finally:
            self.release()

    def _inference_impl(self, input_frames_dir, masks_dir, output_dir, debug=True):
        self.frames_name = sorted(os.listdir(input_frames_dir))
        total_frames = len(self.frames_name)
        process_size, out_size = self._compute_sizes(input_frames_dir)
        os.makedirs(output_dir, exist_ok=True)
        chunk_size, overlap = effective_chunk_params(self.params, process_size[0], process_size[1])
        chunks = self._plan_chunks(total_frames, chunk_size, overlap)
        self.pipeline.should_cancel = self.should_cancel
        self._log(
            f"Streaming pipeline: {total_frames} total frames, {len(chunks)} chunks, "
            f"chunk_size={chunk_size}, overlap={overlap}, "
            f"process_size={process_size}, low memory: {self.low_memory}, use cupy: {self.backend.use_cupy}, "
            f"raft_scale={self.params.effective_raft_scale(process_size[1], process_size[0])}, "
            f"neighbor_stride={self.params.effective_neighbor_stride(process_size[1], process_size[0])}",
            debug,
        )
        self.timings = {"raft": 0.0, "flow_completion": 0.0, "img_propagation": 0.0, "transformer": 0.0, "total": 0.0}
        self.pipeline.timings = {k: 0.0 for k in self.timings if k != "total"}
        t_all = time.time()
        for chunk_idx, (chunk_start, chunk_end, core_start, core_end) in enumerate(chunks):
            self.pipeline._check_cancel()
            local_core_start = core_start - chunk_start
            local_core_end = core_end - chunk_start
            chunk_t0 = time.time()
            self._process_chunk(
                input_frames_dir=input_frames_dir,
                masks_dir=masks_dir,
                output_dir=output_dir,
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                local_core_start=local_core_start,
                local_core_end=local_core_end,
                global_core_start=core_start,
                process_size=process_size,
                out_size=out_size,
                is_last_chunk=(chunk_idx == len(chunks) - 1),
                debug=debug,
            )
            self._log(f"Chunk {chunk_idx + 1}/{len(chunks)} (frames [{chunk_start}, {chunk_end})) done in {time.time() - chunk_t0:.2f}s", debug)
        for key in self.pipeline.timings:
            self.timings[key] = self.pipeline.timings.get(key, 0.0)
        self.timings["total"] = time.time() - t_all

    def _process_chunk(
            self, 
            input_frames_dir, 
            masks_dir, 
            output_dir, 
            chunk_start, 
            chunk_end,      
            local_core_start, 
            local_core_end, 
            global_core_start, 
            process_size, 
            out_size,
            is_last_chunk, 
            debug
        ):
        ori_u8 = self._load_frames_range(input_frames_dir, chunk_start, chunk_end, process_size)
        masks_dilated_u8 = self._load_masks_range(masks_dir, chunk_start, chunk_end, process_size, dilates=self.mask_dilation)
        flow_masks_u8 = masks_dilated_u8

        t_flow0 = time.time()
        pred_f, pred_b = self.pipeline.compute_flows(ori_u8, flow_masks_u8)
        self._log(f"Flow cost: {time.time() - t_flow0:.4f}s", debug)

        t_prop0 = time.time()
        updated_frames, updated_masks = self.pipeline.propagate_images(ori_u8, pred_f, pred_b, masks_dilated_u8)
        self._log(f"Image Propagation cost: {time.time() - t_prop0:.4f}s", debug)

        t_trans0 = time.time()
        comp_frames = self.pipeline.transformer_windows(
            ori_u8, masks_dilated_u8, updated_frames, updated_masks, pred_f, pred_b,
            is_last_chunk=is_last_chunk)
        del updated_frames, updated_masks, pred_f, pred_b, masks_dilated_u8, ori_u8
        self._log(f"Transformer cost: {time.time() - t_trans0:.4f}s", debug)

        pending = deque()
        with ThreadPoolExecutor(max_workers=1) as writer:
            for local_idx in range(local_core_start, local_core_end):
                global_idx = global_core_start + (local_idx - local_core_start)
                frame = self.backend.to_numpy(comp_frames[local_idx])
                comp_frames[local_idx] = None
                self._queue_output_frame(writer, pending, global_idx, frame, out_size, output_dir)
            while pending:
                pending.popleft().result()
        del comp_frames
        gc.collect()
        if self.low_memory and self.backend.use_cuda:
            self.backend.trim_device_memory()

    def load_inputs(self, video, mask, max_frames=-1):
        p = self.params
        frames, fps, video_name = read_frames(video)
        size = frames[0].size
        if not p.width == -1 and not p.height == -1:
            size = (p.width, p.height)
        if p.resize_ratio != 1.0:
            size = (int(p.resize_ratio * size[0]), int(p.resize_ratio * size[1]))
        frames, size, out_size = resize_frames(frames, size)
        if max_frames > 0:
            frames = frames[:max_frames]
        flow_masks, masks_dilated = read_masks(mask, len(frames), size, p.mask_dilation, p.mask_dilation)
        frames_u8 = np.stack([np.array(f).astype(np.uint8) for f in frames])
        return frames_u8, flow_masks, masks_dilated, out_size, fps, video_name

    def run_arrays(self, frames_u8, flow_masks, masks_dilated, keep_intermediates=False):
        self.pipeline.should_cancel = self.should_cancel
        self.pipeline.intermediates = {} if keep_intermediates else None
        try:
            out = self.pipeline.inpaint(frames_u8, flow_masks, masks_dilated)
        finally:
            self.backend.release_all()
        self.timings = dict(self.pipeline.timings)
        self.intermediates = self.pipeline.intermediates
        return out
