"""CUDA batch projection for the learner. Simulation uses the scalar CPU reference."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch

from .history import schema_for_counts
from .vo_guidance import FIELDS, _decode_geometry, batch_diagnostics, get_guidance


def _nvrtc():
    from numba.cuda.cudadrv.libs import open_cudalib
    try:
        return open_cudalib("nvrtc")
    except OSError:
        # CUDA wheels can supply NVRTC without a system CUDA toolkit.
        site = Path(torch.__file__).resolve().parent.parent
        patterns = (["torch/lib/nvrtc64_*_0.dll"] if sys.platform == "win32" else
                    ["nvidia/cuda_nvrtc/lib/libnvrtc.so.*", "nvidia/cu*/lib/libnvrtc.so.*", "torch/lib/libnvrtc*.so*"])
        for pattern in patterns:
            for lib in sorted(site.glob(pattern)):
                if "builtins" not in lib.name:
                    return ct.CDLL(str(lib))
        raise


def _compile_ptx(capability, obstacle_slots):
    """Use the wheel's CUDA runtime compiler without requiring nvcc or a host C++ compiler."""
    lib = _nvrtc()
    program = ct.c_void_p()
    source = Path(__file__).with_name("vo_batch.cu").read_bytes()

    def check(status):
        if status:
            raise RuntimeError(f"NVRTC returned error {status}")

    def output(size_function, data_function):
        size = ct.c_size_t()
        check(size_function(program, ct.byref(size)))
        buffer = ct.create_string_buffer(size.value)
        check(data_function(program, buffer))
        return buffer.value

    check(lib.nvrtcCreateProgram(ct.byref(program), source, b"vo_batch.cu", 0, None, None))
    try:
        arch = f"--gpu-architecture=compute_{capability[0]}{capability[1]}".encode()
        slots = f"-DVO_OBSTACLE_SLOTS={obstacle_slots}".encode()
        options = (ct.c_char_p * 3)(arch, b"--fmad=false", slots)
        status = lib.nvrtcCompileProgram(program, len(options), options)
        if status:
            log = output(lib.nvrtcGetProgramLogSize, lib.nvrtcGetProgramLog)
            raise RuntimeError(f"NVRTC error {status}: {log.decode(errors='replace')}")
        return output(lib.nvrtcGetPTXSize, lib.nvrtcGetPTX)
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=8)
def _kernel(device_index, obstacle_slots):
    try:
        from numba import cuda
        from numba.cuda.cudadrv.driver import launch_kernel
        with cuda.gpus[device_index]:
            context = cuda.current_context()
            module = context.create_module_ptx(_compile_ptx(context.device.compute_capability, obstacle_slots))
            return module, module.get_function("project"), cuda, launch_kernel
    except Exception as exc:
        warnings.warn(f"CUDA VO initialization failed on device {device_index}; using CPU VO: {exc}",
                      RuntimeWarning, stacklevel=2)
        return None


@lru_cache(maxsize=16)
def _models(guidance, device):
    rows = []
    for role, data in enumerate(guidance.model_data):
        rows.append(np.concatenate([*(a.ravel() for a in data), guidance.settings[role],
                                    guidance.world, guidance.radii[role:role+1]]))
    return torch.as_tensor(np.stack(rows), device=device)


def project_training_batch(cfg, state, obs, actions, device, *, reject_only=False, state_rows=None):
    """Return None when the runtime compiler is unavailable. All launches use the caller's stream."""
    started = time.perf_counter()
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        vessels = cfg["env"]["num_surface_blue"] + cfg["env"]["num_submarines"]
        kernel = _kernel(index, len(cfg["reefs"]) + vessels - 1)
        if kernel is None:
            return None
        _, function, cuda, launch_kernel = kernel
        guidance = get_guidance(cfg)
        batch = len(actions)
        schema = schema_for_counts(vessels, len(cfg["reefs"]))
        if (actions.shape != (batch, vessels, 2) or state.ndim != 2 or state.shape[1] < 9*vessels
                or not len(state) or not batch or len(obs) != len(state)
                or not obs.size or obs.size % (len(state)*vessels*schema.frame_dim)):
            raise ValueError("invalid joint CUDA VO batch shape")
        if state_rows is None:
            if len(state) != batch:
                raise ValueError("VO endpoint and action counts differ")
            rows = np.arange(batch, dtype=np.int32)
        else:
            indices = np.asarray(state_rows)
            if (not reject_only or indices.shape != (batch,) or indices.dtype.kind not in "iu"
                    or np.any(indices < 0) or np.any(indices >= len(state))):
                raise ValueError("invalid VO state_rows")
            unique, rows = np.unique(indices, return_inverse=True)
            state, obs = state[unique], obs[unique]
            rows = rows.astype(np.int32)
        if not np.isfinite(state).all() or not np.isfinite(obs).all():
            raise ValueError("VO inputs must be finite")
        # Reuse the CPU reference's receiver-local packet decoding (including
        # its float32 trigonometry); candidates share their endpoint geometry.
        frames = obs.reshape(len(state), vessels, -1, schema.frame_dim)[:, :, -1]
        q, local, previous, enabled = _decode_geometry(cfg, state, frames, range(vessels), guidance)
        obstacles = local.shape[1]
        packed = np.concatenate((q, previous[:, None], enabled.reshape(-1,1), local.reshape(len(q), -1)), axis=1)
        geometry = torch.as_tensor(packed, device=device)
        row_map = torch.as_tensor(rows, device=device)
        commands = torch.as_tensor(actions, device=device, dtype=torch.float32).detach().contiguous()
        projected = torch.empty_like(commands)
        diag = torch.empty((batch, vessels, len(FIELDS)), device=device, dtype=torch.float64)
        models = _models(guidance, torch.device("cuda", index))
        args = [ct.c_void_p(t.data_ptr()) for t in (geometry, models, row_map, commands, projected, diag)]
        jobs = batch*vessels
        args.extend(ct.c_int(x) for x in (jobs, vessels, cfg["env"]["num_surface_blue"], obstacles, reject_only))
        with cuda.gpus[index]:
            stream = cuda.external_stream(torch.cuda.current_stream(device).cuda_stream)
            launch_kernel(function.handle, (jobs+63)//64, 1, 1, 64, 1, 1, 0, stream.handle, args)
        if reject_only:
            flags = diag[:, :, 0].amin(dim=1).cpu().numpy()
            if not np.isfinite(flags).all():
                raise ValueError("VO inputs must be finite")
            return np.array(actions, dtype=np.float32, copy=True), dict(
                safe_mask=flags.astype(bool), vo_time_s=time.perf_counter()-started)
        detail = diag.cpu().numpy()
        if not np.isfinite(detail).all():
            raise ValueError("VO inputs must be finite")
        diagnostics = batch_diagnostics(detail)
        diagnostics["vo_time_s"] = time.perf_counter()-started
        return projected, diagnostics
