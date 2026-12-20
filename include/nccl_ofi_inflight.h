/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_INFLIGHT_H_
#define NCCL_OFI_INFLIGHT_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

/**
 * @brief	Inflight bytes and requests of one (device, rail)
 *
 * Padded to a cache line so that rails updated by different threads do not
 * share one.
 */
struct alignas(64) nccl_ofi_inflight_counter {
	std::atomic<uint64_t> bytes;
	std::atomic<uint64_t> count;
};

/* Counters of all (device, rail) pairs, indexed by dev_id * rails + rail_id.
 * nullptr while the counters are not enabled. */
extern nccl_ofi_inflight_counter *nccl_ofi_inflight_counters;
extern uint32_t nccl_ofi_inflight_rails_per_device;

/**
 * @brief	Allocate the counters of all devices of the plugin
 *
 * Used by the inflight-requests scheduler. Independent of the profiler
 * plugin. Does nothing for protocols other than RDMA. On allocation
 * failure the counters stay disabled and nccl_ofi_inflight_query() fails.
 */
void nccl_ofi_inflight_init();

/**
 * @brief	Allocate the counters of `num_devices' x `rails_per_device' rails
 */
int nccl_ofi_inflight_alloc(uint32_t num_devices, uint32_t rails_per_device);

/**
 * @brief	Free the counters
 */
void nccl_ofi_inflight_fini();

/**
 * @brief	Account for a posted transfer of `size' bytes on a rail
 */
static inline void nccl_ofi_inflight_add(int dev_id, uint16_t rail_id, size_t size)
{
	nccl_ofi_inflight_counter *c = nccl_ofi_inflight_counters;
	if (OFI_LIKELY(c != nullptr)) {
		c += dev_id * nccl_ofi_inflight_rails_per_device + rail_id;
		c->bytes.fetch_add(size, std::memory_order_relaxed);
		c->count.fetch_add(1, std::memory_order_relaxed);
	}
}

/**
 * @brief	Account for the completion of a transfer posted with
 *		nccl_ofi_inflight_add() with the same `size'
 */
static inline void nccl_ofi_inflight_sub(int dev_id, uint16_t rail_id, size_t size)
{
	nccl_ofi_inflight_counter *c = nccl_ofi_inflight_counters;
	if (OFI_LIKELY(c != nullptr)) {
		c += dev_id * nccl_ofi_inflight_rails_per_device + rail_id;
		c->bytes.fetch_sub(size, std::memory_order_relaxed);
		c->count.fetch_sub(1, std::memory_order_relaxed);
	}
}

/**
 * @brief	Query the inflight bytes and requests of a rail
 *
 * @return	true on success, false when no data is available for the rail
 */
bool nccl_ofi_inflight_query(int dev_id,
			     uint16_t rail_id,
			     uint64_t *inflight_bytes,
			     uint64_t *inflight_count);

#endif // End NCCL_OFI_INFLIGHT_H_
