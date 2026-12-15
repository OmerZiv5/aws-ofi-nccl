# Inflight profiler stub

No-op `nccl_ofi_profiler_v1` plugin. Loading it makes the profiler
interface allocate the per-rail inflight arrays that the inflight-requests
scheduler reads. It records no events.

Build (from the repository root):

    g++ -std=c++17 -O2 -fPIC -shared -pthread -Iinclude \
        -o libaws-ofi-nccl-profiler-stub.so contrib/inflight-profiler-stub/inflight_profiler_stub.cpp

Use: `OFI_PROFILER_PLUGIN=/abs/path/libaws-ofi-nccl-profiler-stub.so` (RDMA protocol only).

Optional CSV sampler (off unless set):

- `OFI_INFLIGHT_STUB_CSV=<prefix>` writes `<prefix>.<hostname>.<pid>.csv` with rows
  `t_ns,dev,rail,inflight_bytes,inflight_requests` (`t_ns` is CLOCK_MONOTONIC,
  `dev` is the NIC name of the rail, or `dev<id>` if unknown).
- `OFI_INFLIGHT_STUB_PERIOD_US` sample period, default 1000, minimum 100.

The sampler finds the hidden `nccl_ofi_prof_query_inflights()` in the
plugin's symbol table, so the plugin file must not be stripped.
