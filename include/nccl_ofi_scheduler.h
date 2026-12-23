/*
 * Copyright (c) 2023 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_SCHEDULER_H_
#define NCCL_OFI_SCHEDULER_H_

#include <stdint.h>
#include <pthread.h>

#include "nccl_ofi_freelist.h"
#include "nccl_ofi_inflight.h"

/*
 * @brief	Transfer information for a rail.
 *
 * The transfer information descripes the stripe of a message that is
 * to be send over a specific rail. This struct is part of the
 * schedule that the scheduler provides.
 */
typedef struct nccl_net_ofi_xfer_info {
	/* Id of the rail */
	uint16_t rail_id;
	/* Offset of the stripe into the message */
	size_t offset;
	/* Size of the stripe in bytes */
	size_t msg_size;
} nccl_net_ofi_xfer_info_t;

/*
 * @brief	Schedule of a message
 *
 * A schedule is a partitioning of a message into stripes, each
 * assigned to a different rail.
 */
typedef struct nccl_net_ofi_schedule {
	/* Number of transfer information entries set by the scheduler */
	size_t num_xfer_infos;

	/* Backpointer to freelist element (for cleanup) */
	nccl_ofi_freelist::fl_entry *elem;

	/* Array of transfer information structs. The array has at
	 * least 'num_xfer_infos' entries. */
	nccl_net_ofi_xfer_info_t rail_xfer_infos[];
} nccl_net_ofi_schedule_t;

/*
 * @brief	Base scheduler class
 */
class nccl_net_ofi_scheduler {
public:
	/*
	 * @brief	Construct base scheduler
	 *
	 * @param	num_rails
	 *		Number of rails that the scheduler should use.
	 *		This parameter must be the same as the parameter used to invoke
	 *		the `get_schedule' method later.
	 */
	nccl_net_ofi_scheduler(int num_rails);
	virtual ~nccl_net_ofi_scheduler();

	/*
	 * @brief	Create schedule for a message
	 *
	 * @param	size
	 *		Size of the message in bytes
	 * @param	num_rails
	 *		Number of rails. This parameter must match the number of rails
	 *		provided to the initialization routine of the scheduler.
	 *
	 * @return	schedule, on success
	 *		NULL, on others
	 */
	virtual nccl_net_ofi_schedule_t *get_schedule(size_t size, int num_rails) = 0;

	/*
	 * @brief	Release schedule by returning it back to the scheduler
	 */
	void release_schedule(nccl_net_ofi_schedule_t *schedule);

	/* Freelist of schedules */
	nccl_ofi_freelist *schedule_fl;
};

/*
 * @brief	The inflight-requests scheduler
 *
 * Reads the inflight requests and bytes of each rail from an array of
 * nccl_ofi_inflight_counter, one entry per rail.  The array belongs to the
 * endpoint that owns the scheduler; the RDMA code path maintains it.  The
 * scheduler and all writers of the array are serialized by the same lock (see
 * get_schedule()).
 *
 * The first rail of a message is chosen by:
 *  1. fewest inflight requests,
 *  2. fewest inflight bytes,
 *  3. on a tie of 1 and 2, the first of the tied rails from the scheduler's
 *     round-robin position.
 * The round-robin position moves only when rule 3 decides (the best rail is
 * tied with another) and never for a zero-byte message.  Without inflight
 * data (plain round robin, see below) it moves for every message, zero-byte
 * messages included.
 *
 * Messages up to `min_stripe_size' bytes go to one rail.  Larger messages are
 * split into calc_num_stripes() stripes (128 B alignment, offsets in message
 * order); the first stripe goes to the chosen rail and the others
 * follow in rail order.
 *
 * Without a counter array (nullptr) the scheduler is a plain round robin that
 * does not read any inflight data. The control messages of an endpoint use it
 * that way: their rail does not depend on the load of the data rails, and the
 * decision costs no counter reads.
 */
class nccl_net_ofi_inflight_requests_scheduler : public nccl_net_ofi_scheduler {
public:
	/*
	 * @brief	Construct inflight-requests scheduler
	 *
	 * @param	num_rails
	 *		Number of rails
	 * @param	counters
	 *		Inflight data of the `num_rails' rails, or nullptr for plain
	 *		round robin. Must outlive the scheduler.
	 */
	nccl_net_ofi_inflight_requests_scheduler(int num_rails,
						 const nccl_ofi_inflight_counter *counters);

	/*
	 * @brief	Create schedule for a message
	 *
	 *		The caller must ensure serialized access, also with the
	 *		writers of the counter array; the scheduler has no lock of
	 *		its own.  In the RDMA protocol every get_schedule() and
	 *		release_schedule() call, and every update of the
	 *		endpoint's counters, runs with the endpoint's ep_lock held.
	 *
	 * @return	schedule, on success
	 *		NULL, on others
	 */
	nccl_net_ofi_schedule_t *get_schedule(size_t size, int num_rails) override;

	/* Round-robin position (rule 3 and the fallback) */
	unsigned int rr_counter;
	/* Minimum size of the message in bytes before message is multiplexed */
	size_t min_stripe_size;

private:
	/* First rail of a message split into `num_stripes' stripes */
	int pick_rail(int num_rails, size_t size, int num_stripes);

	const nccl_ofi_inflight_counter *counters;
};

/*
 * @brief 	The threshold scheduler
 *
 * Messages smaller or equal to `ROUND_ROBIN_THRESHOLD' bytes are
 * assigned round-robin; larger messages are multiplexed.
 */
class nccl_net_ofi_threshold_scheduler : public nccl_net_ofi_scheduler {
public:
	/*
	 * @brief	Construct threshold scheduler
	 *
	 * @param	num_rails
	 *		Number of rails
	 */
	nccl_net_ofi_threshold_scheduler(int num_rails);

	/*
	 * @brief	Create schedule for a message by multiplexing message or
	 *		assigning the message round-robin depending on the message size
	 *
	 *		The caller must ensure serialized access.
	 * 
	 * @param	size
	 *		Size of the message in bytes
	 * @param	num_rails
	 *		Number of rails. This parameter must match the number of rails
	 *		provided to the scheduler initialization routine.
	 *
	 * @return	schedule, on success
	 *		NULL, on others
	 */
	nccl_net_ofi_schedule_t *get_schedule(size_t size, int num_rails) override;

	/* Round robin counter */
	unsigned int rr_small_counter;
	unsigned int rr_counter;
	/* threshold for small messages */
	size_t max_small_msg_size;
	/* Minimum size of the message in bytes before message is
	 * multiplexed */
	size_t min_stripe_size;

	/*
	 * @brief	Calculate optimal number of stripes for the payload size
	 *		based on the min_stripe_size
	 *
	 * @param	size
	 *		The size of the message being transmitted
	 * @param	num_rails
	 *		The number of available rails for transmission
	 *
	 * @return	The adjusted number of stripes
	 */
	inline int get_num_stripes(size_t size, int num_rails);
};

#endif // End NCCL_OFI_SCHEDULER_H_
