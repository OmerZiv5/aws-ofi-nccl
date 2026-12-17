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

void nccl_net_ofi_scheduler::release_schedule(nccl_net_ofi_schedule_t *schedule)
{
	assert(this->schedule_fl != NULL);

	this->schedule_fl->entry_free(schedule->elem);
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
	int num_rails, int dev_id_arg, nccl_net_ofi_inflight_query_fn_t query_arg)
	: nccl_net_ofi_scheduler(num_rails),
	  rr_counter(0),
	  min_stripe_size(ofi_nccl_min_stripe_size()),
	  sched_reqs(num_rails, 0),
	  warned_unavailable(false),
	  dev_id(dev_id_arg),
	  query(query_arg)
{
}

/*
 * Pick the first rail of a message that is split into `num_stripes' stripes.
 * See the class comment for the rules.  The rails are scanned from the
 * round-robin position, so a full tie resolves to it.
 */
int nccl_net_ofi_inflight_requests_scheduler::pick_rail(int num_rails, size_t size, int num_stripes)
{
	const int rr_start = static_cast<int>(this->rr_counter % num_rails);
	int best = rr_start;
	uint64_t best_count = 0, best_bytes = 0;
	bool have_data = this->query != nullptr;
	bool full_tie = true;

	for (int i = 0; have_data && i < num_rails; i++) {
		const int r = (rr_start + i) % num_rails;
		uint64_t bytes = 0, count = 0;
		if (!this->query(this->dev_id, static_cast<uint16_t>(r), &bytes, &count)) {
			have_data = false;
			break;
		}
		if (i == 0) {
			best_count = count;
			best_bytes = bytes;
			continue;
		}
		const uint64_t sched = this->sched_reqs[r];
		const uint64_t best_sched = this->sched_reqs[best];
		if (count != best_count || bytes != best_bytes || sched != best_sched) {
			full_tie = false;
		}
		if (count < best_count ||
		    (count == best_count &&
		     (bytes < best_bytes || (bytes == best_bytes && sched < best_sched)))) {
			best = r;
			best_count = count;
			best_bytes = bytes;
		}
	}

	if (OFI_UNLIKELY(!have_data)) {
		best = rr_start;
		if (!this->warned_unavailable) {
			this->warned_unavailable = true;
			const char *plugin = getenv("OFI_PROFILER_PLUGIN");
			if (plugin != nullptr && plugin[0] != '\0') {
				/* The user asked for a profiler, but it delivers no data */
				NCCL_OFI_WARN("Inflight-requests scheduler: per-rail inflight "
					      "data is unavailable (device %d) although "
					      "OFI_PROFILER_PLUGIN is set, using round robin.",
					      this->dev_id);
			} else {
				NCCL_OFI_INFO(NCCL_NET,
					      "Inflight-requests scheduler: per-rail inflight "
					      "data is unavailable (device %d), using round "
					      "robin. Set OFI_PROFILER_PLUGIN to a profiler "
					      "plugin library to enable it.",
					      this->dev_id);
			}
		}
	}

	/* Round robin always moves on without data (including for zero-byte
	 * messages); with data it moves only on a full tie, never for a
	 * zero-byte message */
	if (!have_data || (size > 0 && full_tie)) {
		this->rr_counter = (best + num_stripes) % num_rails;
	}
	return best;
}

nccl_net_ofi_schedule_t *nccl_net_ofi_inflight_requests_scheduler::get_schedule(size_t size,
										int num_rails)
{
	/* Align stripes to LL128 requirement */
	const size_t align = 128;

	assert(num_rails > 0);
	assert(static_cast<size_t>(num_rails) <= this->sched_reqs.size());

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
		/* Each stripe is one request on its rail */
		this->sched_reqs[rail_id] += 1;

		offset += stripe_size;
		left -= stripe_size;
		rail_id = (rail_id + 1) % num_rails;
	}
	/*
	 * Keep sched_reqs bounded: only the differences between rails matter
	 * for rule 3.  Subtract the minimum (no underflow, every entry is at
	 * least the minimum) and cap the lead of a rail over the least used
	 * one at num_rails.  Without the cap a rail that was avoided for a
	 * long time (e.g. loaded) would take every message on an inflight tie
	 * until its count caught up with the lifetime count of the others.
	 * The cap makes that catch-up at most num_rails picks.
	 */
	const uint64_t min_reqs =
		*std::min_element(this->sched_reqs.begin(), this->sched_reqs.begin() + num_rails);
	for (int r = 0; r < num_rails; r++) {
		this->sched_reqs[r] =
			std::min<uint64_t>(this->sched_reqs[r] - min_reqs, num_rails);
	}

	NCCL_OFI_TRACE(NCCL_NET,
		       "scheduler: inflight-requests size %zu first rail %d stripes %d",
		       size,
		       static_cast<int>(schedule->rail_xfer_infos[0].rail_id),
		       num_stripes);

	return schedule;
}
