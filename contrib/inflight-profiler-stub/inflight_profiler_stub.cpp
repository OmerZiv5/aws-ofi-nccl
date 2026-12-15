/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Minimal aws-ofi-nccl profiler plugin (nccl_ofi_profiler_v1).
 *
 * It records nothing.  Its only purpose is to make the profiler interface
 * initialize successfully, because the plugin allocates its per-rail inflight
 * byte/request arrays (read by nccl_ofi_prof_query_inflights() and the
 * inflight-requests scheduler) only after a profiler plugin's init() returned 0.
 * The inflight counters do not depend on the event mask, so it asks for no
 * event categories.
 *
 * Load it with OFI_PROFILER_PLUGIN=/path/to/libaws-ofi-nccl-profiler-stub.so.
 */

#include <cstdint>
#include <cstdlib>

#include "tracing_impl/nccl_ofi_profiler_v1.h"

/* Rank of this process from the launcher's environment (0 if unknown) */
static uint32_t stub_rank()
{
	const char *vars[] = { "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "SLURM_PROCID" };
	for (const char *var : vars) {
		const char *val = getenv(var);
		if (val != nullptr && *val != '\0') {
			return static_cast<uint32_t>(strtoul(val, nullptr, 10));
		}
	}
	return 0;
}

static int stub_init(uint32_t, uint32_t, for_each_device_rail_func_t, uint64_t *events)
{
	*events = 0;
	return 0;
}

static void stub_term()
{
}

static uint32_t stub_get_local_rank()
{
	return stub_rank();
}

/* Called on the hot path even with an empty event mask (unconditional events) */
static uint64_t stub_record_event(uint64_t,
				  int,
				  nccl_ofi_plugin_event_t,
				  nccl_ofi_profile_event_phase_t,
				  nccl_ofi_profiler_params_v1_t *)
{
	return 0;
}

/* Looked up with dlsym("nccl_ofi_profiler_v1") */
extern "C" {
__attribute__((visibility("default"))) nccl_ofi_profiler_v1_t nccl_ofi_profiler_v1 = {
	"inflight-stub",
	stub_init,
	stub_term,
	stub_get_local_rank,
	stub_record_event,
};
}
