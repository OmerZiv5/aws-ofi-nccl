# Inflight profiler stub

No-op `nccl_ofi_profiler_v1` plugin. Loading it makes the profiler
interface allocate the per-rail inflight arrays that the inflight-requests
scheduler reads. It records no events.

Build (from the repository root):

    g++ -std=c++17 -O2 -fPIC -shared -Iinclude \
        -o libaws-ofi-nccl-profiler-stub.so contrib/inflight-profiler-stub/inflight_profiler_stub.cpp

Use: `OFI_PROFILER_PLUGIN=/abs/path/libaws-ofi-nccl-profiler-stub.so` (RDMA protocol only).
