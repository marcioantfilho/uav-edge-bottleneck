from __future__ import annotations

import time

import numpy as np

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart


def _check_cuda(result):
    error, *rest = result if isinstance(result, tuple) else (result,)
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error {error}")
    if not rest:
        return None
    return rest[0] if len(rest) == 1 else tuple(rest)


class TrtRunner:
    def __init__(self, engine_path: str):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as handle:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(handle.read())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {engine_path} (built by another TensorRT version?)")
        self.context = self.engine.create_execution_context()
        self.stream = _check_cuda(cudart.cudaStreamCreate())
        self.names = [self.engine.get_tensor_name(index) for index in range(self.engine.num_io_tensors)]
        self.inputs = [tensor for tensor in self.names if self.engine.get_tensor_mode(tensor) == trt.TensorIOMode.INPUT]
        self.outputs = [tensor for tensor in self.names if tensor not in self.inputs]
        self.dtypes = {tensor: trt.nptype(self.engine.get_tensor_dtype(tensor)) for tensor in self.names}
        self.device_buffers: dict[str, tuple[int, int]] = {}
        self.image_input = next(tensor for tensor in self.inputs if len(self.engine.get_tensor_shape(tensor)) == 4)
        self.max_batch = self._max_batch()
        self.input_size = self._input_size()

    def _input_size(self) -> int:
        shape = self.engine.get_tensor_shape(self.image_input)
        return int(shape[1] if shape[-1] == 3 else shape[2])

    def _max_batch(self) -> int:
        shape = self.engine.get_tensor_shape(self.image_input)
        if shape[0] != -1:
            return int(shape[0])
        return int(self.engine.get_tensor_profile_shape(self.image_input, 0)[2][0])

    def _buffer(self, name: str, nbytes: int) -> int:
        pointer, capacity = self.device_buffers.get(name, (0, 0))
        if capacity < nbytes:
            if pointer:
                _check_cuda(cudart.cudaFree(pointer))
            pointer = _check_cuda(cudart.cudaMalloc(nbytes))
            self.device_buffers[name] = (pointer, nbytes)
        return self.device_buffers[name][0]

    def run(self, feeds: dict) -> tuple[dict, dict]:
        copy_kind = cudart.cudaMemcpyKind
        time_start = time.perf_counter()
        for name, array in feeds.items():
            name = self.image_input if name == "images" else name
            array = np.ascontiguousarray(array.astype(self.dtypes[name], copy=False))
            self.context.set_input_shape(name, array.shape)
            pointer = self._buffer(name, array.nbytes)
            _check_cuda(cudart.cudaMemcpyAsync(pointer, array.ctypes.data, array.nbytes, copy_kind.cudaMemcpyHostToDevice, self.stream))
            self.context.set_tensor_address(name, pointer)
        host_out = {}
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"output {name} has a data-dependent shape {shape}; not supported here")
            host_out[name] = np.empty(shape, self.dtypes[name])
            self.context.set_tensor_address(name, self._buffer(name, host_out[name].nbytes))
        _check_cuda(cudart.cudaStreamSynchronize(self.stream))
        time_copied_in = time.perf_counter()
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError("execute_async_v3 failed")
        _check_cuda(cudart.cudaStreamSynchronize(self.stream))
        time_computed = time.perf_counter()
        for name, array in host_out.items():
            _check_cuda(cudart.cudaMemcpyAsync(array.ctypes.data, self.device_buffers[name][0], array.nbytes,
                                          copy_kind.cudaMemcpyDeviceToHost, self.stream))
        _check_cuda(cudart.cudaStreamSynchronize(self.stream))
        time_copied_out = time.perf_counter()
        outputs = {tensor: array.astype(np.float32) if array.dtype == np.float16 else array for tensor, array in host_out.items()}
        return outputs, {"h2d_ms": (time_copied_in - time_start) * 1e3, "compute_ms": (time_computed - time_copied_in) * 1e3, "d2h_ms": (time_copied_out - time_computed) * 1e3}

    def close(self) -> None:
        for pointer, _ in self.device_buffers.values():
            cudart.cudaFree(pointer)
        self.device_buffers.clear()
        cudart.cudaStreamDestroy(self.stream)
