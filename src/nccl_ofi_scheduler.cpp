/*
 * Copyright (c) 2023 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <algorithm>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdexcept>

#include "nccl_ofi_scheduler.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_math.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_pthread.h"

/*
 * @brief	Size of s schedule struct capable to store `num_rails' xfer info objects
 */
static inline size_t sizeof_schedule(int num_rails)
{
	return sizeof (nccl_net_ofi_schedule_t)
		+ num_rails * sizeof(nccl_net_ofi_xfer_info_t);
}

/*
 * @brief  This function calculates the optimal number of stripes
 * for the payload size based on the min_stripe_size.
 * It first determines the initial number of stripes based on the message size
 * and the minimum stripe size, ensuring that the result is at least 1 and at
 * most the number of available rails.
 * The function then adjusts the number of stripes to be the largest factor of
 * the number of rails that is less than or equal to the initial number of stripes.
 *
 * @param	size
 * 		The size of the message being transmitted.
 * @param 	num_rails
 * 		The number of available rails for transmission.
 *
 * @return	Returns the adjusted number of stripes.
 *
 */
static inline int calc_num_stripes(size_t size, int num_rails, size_t min_stripe_size)
{
	/* Number of stripes is at least 1 for zero-sized messages and at most equal to num of rails */
	int num_stripes = (int)std::max(1UL,
					std::min(NCCL_OFI_DIV_CEIL(size, min_stripe_size),
						 static_cast<long unsigned>(num_rails)));

	/* Start the loop from num_stripes and skip 1, as num_rails % 1 is always true.
	 * This avoids the overhead of the mod operation in latency-sensitive cases.
	 */
	for (int i = num_stripes; i > 1; i--) {
		if ((num_rails % i) == 0) {
			num_stripes = i;
			break;
		}
	}
	return num_stripes;
}

/*
 * @brief  This function calculates the optimal number of stripes
 * for the payload size based on the min_stripe_size.
 * It first determines the initial number of stripes based on the message size
 * and the minimum stripe size, ensuring that the result is at least 1 and at
 * most the number of available rails.
 * The function then adjusts the number of stripes to be the largest factor of
 * the number of rails that is less than or equal to the initial number of stripes.
 *
 * @param	size
 * 		The size of the message being transmitted.
 * @param 	scheduler_p
 * 		Pointer to threshold scheduler
 * @param 	num_rails
 * 		The number of available rails for transmission.
 *
 * @return	Returns the adjusted number of stripes.
 *
 */
inline int nccl_net_ofi_threshold_scheduler::get_num_stripes(size_t size, int num_rails)
{
	/* Number of stripes is at least 1 for zero-sized messages and at most equal to num of rails */
	int num_stripes = (int)std::max(1UL, std::min(NCCL_OFI_DIV_CEIL(size,
									this->min_stripe_size),
						      static_cast<long unsigned>(num_rails)));

	/* Start the loop from num_stripes and skip 1, as num_rails % 1 is always true.
	 * This avoids the overhead of the mod operation in latency-sensitive cases.
	 */
	for (int i = num_stripes; i > 1; i--) {
		if ((num_rails % i) == 0) {
			num_stripes = i;
			break;
		}
	}
	return num_stripes;
}

/*
 * Internal: Set schedule that multiplexes messages to all rails.
 *
 * A mininal stripe size `max_stripe_size' is calculated (multiple of
 * `align') that is sufficient to assign the whole message. Rails are
 * filled from low id to large id. The last rail may get assigned less
 * data. The number of rails are calculated based on the ratio of
 * (`data_size` / `min_stripe_size`)
 * 
 * The caller must ensure serialized access.
 */
static inline int set_schedule_by_threshold(nccl_net_ofi_threshold_scheduler *scheduler,
					    size_t size,
					    int num_rails,
					    size_t align,
					    nccl_net_ofi_schedule_t *schedule)
{
	int ret = 0;
	int num_stripes = 0;

	assert(num_rails > 0);

	if (size <= scheduler->max_small_msg_size) {
		int curr_rail_id = scheduler->rr_small_counter;
		scheduler->rr_small_counter = (scheduler->rr_small_counter + 1) % num_rails;

		schedule->num_xfer_infos = 1;

		schedule->rail_xfer_infos[0].rail_id = curr_rail_id;
		schedule->rail_xfer_infos[0].offset = 0;
		schedule->rail_xfer_infos[0].msg_size = size;
		NCCL_OFI_TRACE(NCCL_NET, "scheduler: short size %lu rail %d", size, curr_rail_id);
	} else {
		num_stripes = scheduler->get_num_stripes(size, num_rails);
		assert(num_stripes <= num_rails);

		int curr_rail_id = scheduler->rr_counter;
		scheduler->rr_counter = (scheduler->rr_counter + num_stripes) % num_rails;

		/* Number of bytes left to assign */
		size_t left = size;
		/* Offset into message */
		size_t offset = 0;

		/* Calculate max stripe size as a multiple of 128 for alignment.
		 * Split message size across stripes, ensuring each stripe is within max_stripe_size and LL128 aligned */
		size_t max_stripe_size = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(size, num_stripes), align) * align;

		schedule->num_xfer_infos = num_stripes;

		NCCL_OFI_TRACE(NCCL_NET, "scheduler: long size %lu start rail %d num_rails %d", size, curr_rail_id, num_stripes);
		/* Compute stripes and assign to rails */
		for (int stripe_idx = 0; stripe_idx < num_stripes; ++stripe_idx) {
			size_t stripe_size = std::min(left, max_stripe_size);

			schedule->rail_xfer_infos[stripe_idx].rail_id = curr_rail_id;
			schedule->rail_xfer_infos[stripe_idx].offset = offset;
			schedule->rail_xfer_infos[stripe_idx].msg_size = stripe_size;

			offset += stripe_size;
			left -= stripe_size;

			curr_rail_id = (curr_rail_id + 1) % num_rails;
		}
	}

	return ret;
}

void nccl_net_ofi_scheduler::release_schedule(nccl_net_ofi_schedule_t *schedule)
{
	assert(this->schedule_fl != NULL);

	this->schedule_fl->entry_free(schedule->elem);
}

/*
 * @brief	Create schedule for a message by myltiplexing message or
 *		assigning the message round-robin depending on the message size.
 *
 * Messages smaller or equal to `ROUND_ROBIN_THRESHOLD' bytes are
 * assigned round-robin; larger messages are multiplexed.
 * 
 * The caller must ensure serialized access.
 *
 * @param	scheduler_p
 *		Pointer to threshold scheduler
 * @param	size
 *		Size of the message in bytes
 * @param	num_rails
 *		Number of rails. This parameter must match the number of rails
 *		provided to the scheduler initialization routine.
 *
 * @return	schedule, on success
 *		NULL, on others
 */
nccl_net_ofi_schedule_t *nccl_net_ofi_threshold_scheduler::get_schedule(size_t size,
									int num_rails)
{
	nccl_net_ofi_schedule_t *schedule;
	/* Align stripes to LL128 requirement */
	size_t align = 128;
	int ret;

	nccl_ofi_freelist::fl_entry *elem = this->schedule_fl->entry_alloc();
	if (OFI_UNLIKELY(!elem)) {
		NCCL_OFI_WARN("Failed to allocate schedule");
		return NULL;
	}

	schedule = (nccl_net_ofi_schedule_t *)elem->ptr;
	assert(schedule);
	schedule->elem = elem;

	ret = set_schedule_by_threshold(this, size, num_rails, align,
					schedule);
	if (OFI_UNLIKELY(ret)) {
		this->release_schedule(schedule);
		schedule = NULL;
	}

	return schedule;
}

nccl_net_ofi_scheduler::nccl_net_ofi_scheduler(int num_rails)
{
	this->schedule_fl = new nccl_ofi_freelist(sizeof_schedule(num_rails), 16, 16, 0, NULL, NULL,
						  "Scheduler", true);
}

nccl_net_ofi_scheduler::~nccl_net_ofi_scheduler()
{
	delete this->schedule_fl;
}

nccl_net_ofi_inflight_requests_scheduler::nccl_net_ofi_inflight_requests_scheduler(
	int num_rails, const nccl_ofi_inflight_counter *counters_arg)
	: nccl_net_ofi_scheduler(num_rails),
	  rr_counter(0),
	  min_stripe_size(ofi_nccl_min_stripe_size()),
	  counters(counters_arg)
{
}

/*
 * Pick the first rail of a message that is split into `num_stripes' stripes.
 * See the class comment for the rules.  The rails are scanned from the
 * round-robin position, so among tied rails the first one from it wins.
 *
 * Hot path: the counters are read directly (no query call per rail) and the
 * rail index wraps with a compare instead of a modulo. rr_counter is always
 * below num_rails and num_stripes <= num_rails.
 */
int nccl_net_ofi_inflight_requests_scheduler::pick_rail(int num_rails, size_t size, int num_stripes)
{
	/* Keep a stale position (a caller that changed num_rails) in range */
	if (OFI_UNLIKELY(this->rr_counter >= static_cast<unsigned int>(num_rails))) {
		this->rr_counter = 0;
	}
	int best = static_cast<int>(this->rr_counter);
	bool tied = false;

	if (this->counters != nullptr) {
		const nccl_ofi_inflight_counter *c = this->counters;
		uint64_t best_count = c[best].count;
		uint64_t best_bytes = c[best].bytes;
		int r = best;

		for (int i = 1; i < num_rails; i++) {
			if (++r == num_rails) {
				r = 0;
			}
			const uint64_t count = c[r].count;
			const uint64_t bytes = c[r].bytes;
			if (count == best_count && bytes == best_bytes) {
				tied = true;
			} else if (count < best_count ||
				   (count == best_count && bytes < best_bytes)) {
				best = r;
				best_count = count;
				best_bytes = bytes;
				tied = false;
			}
		}

		/* The round-robin position moves only when the best rail is tied with
		 * another one, never for a zero-byte message */
		if (size == 0 || !tied) {
			return best;
		}
	}

	/* Plain round robin always moves on, zero-byte messages included */
	int next = best + num_stripes;
	if (next >= num_rails) {
		next -= num_rails;
	}
	this->rr_counter = static_cast<unsigned int>(next);
	return best;
}

nccl_net_ofi_schedule_t *nccl_net_ofi_inflight_requests_scheduler::get_schedule(size_t size,
										int num_rails)
{
	/* Align stripes to LL128 requirement */
	const size_t align = 128;

	assert(num_rails > 0);

	nccl_ofi_freelist::fl_entry *elem = this->schedule_fl->entry_alloc();
	if (OFI_UNLIKELY(!elem)) {
		NCCL_OFI_WARN("Failed to allocate schedule");
		return NULL;
	}

	nccl_net_ofi_schedule_t *schedule = (nccl_net_ofi_schedule_t *)elem->ptr;
	assert(schedule);
	schedule->elem = elem;

	const int num_stripes = calc_num_stripes(size, num_rails, this->min_stripe_size);
	assert(num_stripes <= num_rails);
	int rail_id = this->pick_rail(num_rails, size, num_stripes);

	/* Stripe layout: calc_num_stripes() stripes, aligned to 128 B */
	const size_t max_stripe_size =
		NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(size, num_stripes), align) * align;
	size_t left = size;
	size_t offset = 0;

	schedule->num_xfer_infos = num_stripes;
	for (int i = 0; i < num_stripes; ++i) {
		size_t stripe_size = std::min(left, max_stripe_size);

		schedule->rail_xfer_infos[i].rail_id = rail_id;
		schedule->rail_xfer_infos[i].offset = offset;
		schedule->rail_xfer_infos[i].msg_size = stripe_size;

		offset += stripe_size;
		left -= stripe_size;
		if (++rail_id == num_rails) {
			rail_id = 0;
		}
	}

	NCCL_OFI_TRACE(NCCL_NET,
		       "scheduler: inflight-requests size %zu first rail %d stripes %d",
		       size,
		       static_cast<int>(schedule->rail_xfer_infos[0].rail_id),
		       num_stripes);

	return schedule;
}

nccl_net_ofi_threshold_scheduler::nccl_net_ofi_threshold_scheduler(int num_rails)
	: nccl_net_ofi_scheduler(num_rails),
	  rr_small_counter(0),
	  rr_counter(0),
	  max_small_msg_size(ofi_nccl_sched_max_small_msg_size()),
	  min_stripe_size(ofi_nccl_min_stripe_size())
{
}
