/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_INFLIGHT_H_
#define NCCL_OFI_INFLIGHT_H_

#include <cstddef>
#include <cstdint>

/**
 * @brief	Inflight bytes and requests of one rail of an endpoint
 *
 * The counters are plain integers, not atomics. Each endpoint owns one array
 * of them (one entry per rail) and every writer and reader of that array
 * holds the endpoint's ep_lock:
 *
 *  - add: posting a data (or eager) send, from send() and from the
 *    pending-request retry, both under ep_lock;
 *  - sub: the completion handler of that send, run by ofi_process_cq() of
 *    the same endpoint (completion queues are per endpoint), under ep_lock;
 *  - read: nccl_net_ofi_inflight_requests_scheduler::get_schedule(), under
 *    ep_lock.
 *
 * The counters must never be shared by endpoints with different locks.
 */
struct nccl_ofi_inflight_counter {
	uint64_t bytes;
	uint64_t count;
};

/**
 * @brief	Account for a posted transfer of `size' bytes on a rail
 *
 * The caller holds the lock of the endpoint that owns `counter'.
 */
static inline void nccl_ofi_inflight_add(nccl_ofi_inflight_counter *counter, size_t size)
{
	counter->bytes += size;
	counter->count++;
}

/**
 * @brief	Account for the completion of a transfer posted with
 *		nccl_ofi_inflight_add() with the same `size'
 *
 * The caller holds the lock of the endpoint that owns `counter'.
 */
static inline void nccl_ofi_inflight_sub(nccl_ofi_inflight_counter *counter, size_t size)
{
	counter->bytes -= size;
	counter->count--;
}

#endif // End NCCL_OFI_INFLIGHT_H_
