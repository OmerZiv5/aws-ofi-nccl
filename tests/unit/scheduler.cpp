/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <stdint.h>

#include <algorithm>
#include <vector>

#include <nccl/err.h>
#include <nccl/net.h>

#include "unit_test.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_scheduler.h"
#include "nccl_ofi.h"
#include "nccl_ofi_param.h"

static inline int verify_xfer_info(nccl_net_ofi_xfer_info_t *xfer, nccl_net_ofi_xfer_info_t *ref_xfer, int xfer_id)
{
	int ret = ref_xfer->rail_id != xfer->rail_id
		|| ref_xfer->offset != xfer->offset
		|| ref_xfer->msg_size != xfer->msg_size;

	if (ret) {
		NCCL_OFI_WARN("Expected rail_xfer_infos[%i] ={rail_id = %i, offset = %zu, msg_size = %zu}, but got {rail_id = %i, offset = %zu, msg_size = %zu}",
			      xfer_id,
			      ref_xfer->rail_id,
			      ref_xfer->offset,
			      ref_xfer->msg_size,
			      xfer->rail_id,
			      xfer->offset,
			      xfer->msg_size);
	}
	return ret;
}

static inline int verify_schedule(nccl_net_ofi_schedule_t *schedule, nccl_net_ofi_schedule_t *ref_schedule)
{
	int ret = 0;

	if (!schedule) {
		NCCL_OFI_WARN("Invalid schedule. Expected schedule, but got NULL");
		return 1;
	}

	if (schedule->num_xfer_infos != ref_schedule->num_xfer_infos) {
		NCCL_OFI_WARN("Wrong number of xfer infos. Expected %zu, but got %zu",
			      ref_schedule->num_xfer_infos, schedule->num_xfer_infos);
		return 1;
	}

	for (size_t info_id = 0; info_id != schedule->num_xfer_infos; ++info_id) {
		ret |= verify_xfer_info(&schedule->rail_xfer_infos[info_id],
				     &ref_schedule->rail_xfer_infos[info_id], info_id);
	}

	return ret;
}

static inline int create_ref_schedule(nccl_net_ofi_schedule_t **schedule, int num_xfer_infos)
{
	int ret = 0;
	*schedule = (nccl_net_ofi_schedule_t *)malloc(sizeof(nccl_net_ofi_schedule_t) +
	                                              num_xfer_infos * sizeof(nccl_net_ofi_xfer_info_t));

	if (!(*schedule)) {
		NCCL_OFI_WARN("Could not allocate schedule");
		return -ENOMEM;
	}
	(*schedule)->num_xfer_infos = num_xfer_infos;

	return ret;
}

static inline int set_ref_schedule(nccl_net_ofi_schedule_t *schedule, size_t index, int rail_id, int offset, int msg_size)
{
	int ret = 0;
	if (index >= schedule->num_xfer_infos) {
		NCCL_OFI_WARN("Index out of bounds");
		return -EINVAL;
	}

	schedule->rail_xfer_infos[index].rail_id = rail_id;
	schedule->rail_xfer_infos[index].offset = offset;
	schedule->rail_xfer_infos[index].msg_size = msg_size;

	return ret;
}

static inline int test_multiplexer(nccl_net_ofi_scheduler *scheduler,
				   int num_rails,
				   size_t msg_size,
				   size_t num_stripes,
				   int *rail_id,
				   size_t *offset,
				   size_t *msg_size_per_stripe)
{
	int ret = 0;
	nccl_net_ofi_schedule_t *ref_schedule;
	nccl_net_ofi_schedule_t *schedule = NULL;
	if (create_ref_schedule(&ref_schedule, num_stripes)) {
		return ret;
	};

	schedule = scheduler->get_schedule(msg_size, num_rails);
	if (!schedule) {
		NCCL_OFI_WARN("Failed to get schedule");
		free(ref_schedule);
		return ret;
	}
	for (size_t idx = 0; idx < num_stripes; idx++) {
		set_ref_schedule(ref_schedule, idx, rail_id[idx], offset[idx], msg_size_per_stripe[idx]);
	}

	ret = verify_schedule(schedule, ref_schedule);
	if (ret) {
		NCCL_OFI_WARN("Verification failed");
		free(ref_schedule);
		return ret;
	}
	scheduler->release_schedule(schedule);
	free(ref_schedule);
	return ret;
}

/*
 * Verify a schedule of `msg_size' bytes that is split into `num_stripes'
 * stripes on consecutive rails starting at `first_rail'. Stripes are 128 B
 * aligned and have offsets in message order.
 */
static inline int test_stripes(nccl_net_ofi_scheduler *scheduler,
			       int num_rails,
			       size_t msg_size,
			       int num_stripes,
			       int first_rail)
{
	const size_t align = 128;
	size_t stripe_size = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(msg_size, num_stripes), align) * align;
	std::vector<int> rail_ids(num_stripes);
	std::vector<size_t> offsets(num_stripes);
	std::vector<size_t> sizes(num_stripes);
	size_t left = msg_size;

	for (int idx = 0; idx < num_stripes; idx++) {
		rail_ids[idx] = (first_rail + idx) % num_rails;
		offsets[idx] = msg_size - left;
		sizes[idx] = std::min(left, stripe_size);
		left -= sizes[idx];
	}

	return test_multiplexer(scheduler, num_rails, msg_size, num_stripes,
				rail_ids.data(), offsets.data(), sizes.data());
}

static inline int test_round_robin_scheduler()
{
	const size_t align = 128;
	const size_t min_stripe_size = ofi_nccl_min_stripe_size();
	int ret = 0;

	/* The first rail of single-stripe messages rotates over the rails,
	 * independent of the message size. Zero-sized messages rotate too. */
	const size_t small_sizes[] = {0, 1, 64, 1024, 100 * 1024};
	for (int num_rails : {2, 4}) {
		nccl_net_ofi_scheduler *scheduler = new nccl_net_ofi_round_robin_scheduler(num_rails);
		for (int iter = 0; iter < 8 * num_rails; iter++) {
			size_t size = small_sizes[iter % 5];
			ret = test_stripes(scheduler, num_rails, size, 1, iter % num_rails);
			if (ret) {
				NCCL_OFI_WARN("Round-robin verification failed for %d rails, iteration %d",
					      num_rails, iter);
				delete scheduler;
				return ret;
			}
		}
		delete scheduler;
	}

	/* Messages above min_stripe_size are split into stripes. The first
	 * stripe is on the rail of the counter and the counter advances past
	 * the stripes. */
	int num_rails = 4;
	nccl_net_ofi_scheduler *scheduler = new nccl_net_ofi_round_robin_scheduler(num_rails);
	struct {
		size_t size;
		int num_stripes;
		int first_rail;
	} large_msgs[] = {
		{1, 1, 0},					/* counter 0 -> 1 */
		{min_stripe_size + 1, 2, 1},			/* counter 1 -> 3 */
		{min_stripe_size + align, 2, 3},		/* counter 3 -> 1 */
		{(2 * min_stripe_size) + align + 1, 2, 1},	/* counter 1 -> 3 */
		{(3 * min_stripe_size) + 1, 4, 3},		/* counter 3 -> 3 */
		{4 * min_stripe_size, 4, 3},			/* counter 3 -> 3 */
		{0, 1, 3},					/* counter 3 -> 0 */
		{64, 1, 0},					/* counter 0 -> 1 */
	};
	for (const auto &msg : large_msgs) {
		ret = test_stripes(scheduler, num_rails, msg.size, msg.num_stripes, msg.first_rail);
		if (ret) {
			NCCL_OFI_WARN("Striping verification failed for size %zu", msg.size);
			delete scheduler;
			return ret;
		}
	}
	delete scheduler;

	/* Two instances rotate independently of each other */
	nccl_net_ofi_scheduler *ctrl_scheduler = new nccl_net_ofi_round_robin_scheduler(num_rails);
	nccl_net_ofi_scheduler *data_scheduler = new nccl_net_ofi_round_robin_scheduler(num_rails);
	struct {
		bool ctrl;
		size_t size;
		int first_rail;
	} interleaved[] = {
		{true, 64, 0}, {false, 1024, 0}, {true, 64, 1}, {true, 64, 2},
		{false, 1024, 1}, {true, 64, 3}, {false, 1024, 2}, {true, 64, 0},
	};
	for (const auto &msg : interleaved) {
		ret = test_stripes(msg.ctrl ? ctrl_scheduler : data_scheduler, num_rails,
				   msg.size, 1, msg.first_rail);
		if (ret) {
			NCCL_OFI_WARN("Independence verification failed");
			break;
		}
	}
	delete ctrl_scheduler;
	delete data_scheduler;

	return ret;
}

int main(int argc, char *argv[])
{
	int ret = 0;

	unit_test_init();

	ret = test_round_robin_scheduler();

	/** Success!? **/
	return ret;
}
