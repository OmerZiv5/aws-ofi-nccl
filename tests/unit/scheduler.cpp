/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <nccl/err.h>
#include <nccl/net.h>

#include "unit_test.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_scheduler.h"
#include "nccl_ofi.h"
#include "nccl_ofi_param.h"

/* ---- inflight-requests scheduler ---- */

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			NCCL_OFI_WARN("%s:%d: check failed: %s", __FILE__, __LINE__, #cond);       \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

#define MAX_RAILS 4

/* Fake per-rail inflight counters read by the scheduler */
static nccl_ofi_inflight_counter fake[MAX_RAILS];

static void fake_reset()
{
	memset(fake, 0, sizeof(fake));
}

/* Schedule a message on `num_rails' rails and return its first rail (-1 on error) */
static int pick_n(nccl_net_ofi_scheduler *s, size_t size, int num_rails)
{
	nccl_net_ofi_schedule_t *sch = s->get_schedule(size, num_rails);
	if (sch == NULL) {
		return -1;
	}
	int rail = sch->rail_xfer_infos[0].rail_id;
	s->release_schedule(sch);
	return rail;
}

/* Schedule a message on two rails and return its first rail */
static int first_rail(nccl_net_ofi_scheduler *s, size_t size)
{
	return pick_n(s, size, 2);
}

static int test_inflight_requests_scheduler()
{
	/* Rule 1: fewer inflight requests wins, even with more inflight bytes */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[0].count = 1;
		fake[0].bytes = 1 << 20;
		fake[1].count = 2;
		fake[1].bytes = 64;
		CHECK(first_rail(&s, 16) == 0);
		fake[1].count = 0;
		CHECK(first_rail(&s, 16) == 1);
	}

	/* Rule 2: equal requests, fewer inflight bytes wins */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[0].count = fake[1].count = 3;
		fake[0].bytes = 200;
		fake[1].bytes = 100;
		CHECK(first_rail(&s, 16) == 1);
		fake[0].bytes = 50;
		CHECK(first_rail(&s, 16) == 0);
	}

	/* Rule 3: a full tie rotates over all rails (2 and 4 rails) */
	for (int n = 2; n <= MAX_RAILS; n += 2) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(n, fake);
		for (int i = 0; i < 4 * n; i++) {
			CHECK(pick_n(&s, 16, n) == i % n);
		}
	}

	/* A tie among some rails only rotates over those rails */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(4, fake);
		/* Rails 1 and 3 are the least loaded */
		fake[0].count = fake[2].count = 2;
		fake[1].count = fake[3].count = 1;
		for (int i = 0; i < 8; i++) {
			CHECK(pick_n(&s, 16, 4) == (i % 2 ? 3 : 1));
		}
		/* Same requests everywhere; rails 0 and 2 hold fewer bytes */
		fake[0].count = fake[1].count = fake[2].count = fake[3].count = 1;
		fake[0].bytes = fake[2].bytes = 10;
		fake[1].bytes = fake[3].bytes = 20;
		int seen[MAX_RAILS] = {};
		for (int i = 0; i < 8; i++) {
			int rail = pick_n(&s, 16, 4);
			CHECK(rail == 0 || rail == 2);
			seen[rail]++;
		}
		CHECK(seen[0] == 4 && seen[2] == 4);
	}

	/* A zero-byte message follows the rules but leaves round robin unchanged */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		for (int i = 0; i < 6; i++) {
			nccl_net_ofi_schedule_t *sch = s.get_schedule(0, 2);
			CHECK(sch && sch->num_xfer_infos == 1 &&
			      sch->rail_xfer_infos[0].msg_size == 0);
			/* Full tie: the round-robin rail */
			CHECK(sch->rail_xfer_infos[0].rail_id == 0);
			s.release_schedule(sch);
			CHECK(s.rr_counter == 0);
		}
		/* Fewer inflight requests still wins for a zero-byte message */
		fake[0].count = 1;
		CHECK(first_rail(&s, 0) == 1);
		CHECK(s.rr_counter == 0);
	}

	/* Large message: two aligned stripes, first on the rail with fewer requests */
	for (int loaded = 0; loaded < 2; loaded++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[loaded].count = 1;
		fake[loaded].bytes = 16;
		fake[1 - loaded].bytes = 4096; /* more bytes, but fewer requests */
		size_t size = 1000001;
		nccl_net_ofi_schedule_t *sch = s.get_schedule(size, 2);
		CHECK(sch && sch->num_xfer_infos == 2);
		CHECK(sch->rail_xfer_infos[0].rail_id == 1 - loaded);
		CHECK(sch->rail_xfer_infos[1].rail_id == loaded);
		CHECK(sch->rail_xfer_infos[0].offset == 0);
		CHECK(sch->rail_xfer_infos[0].msg_size % 128 == 0);
		CHECK(sch->rail_xfer_infos[1].offset == sch->rail_xfer_infos[0].msg_size);
		CHECK(sch->rail_xfer_infos[0].msg_size + sch->rail_xfer_infos[1].msg_size == size);
		s.release_schedule(sch);
	}

	/* No counters (control messages, GIN): plain round robin */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler f(2, nullptr);
		int bad = 0;
		for (int i = 0; i < 6; i++) {
			bad += first_rail(&f, 16) != i % 2;
		}
		/* A zero-byte message moves round robin like any other */
		unsigned int rr = f.rr_counter;
		bad += first_rail(&f, 0) != static_cast<int>(rr);
		bad += f.rr_counter != (rr + 1) % 2;
		CHECK(bad == 0);
	}

	/* Plain round robin: a sequence of zero-byte messages alternates the rails */
	for (int n = 2; n <= MAX_RAILS; n += 2) {
		nccl_net_ofi_inflight_requests_scheduler s(n, nullptr);
		for (int i = 0; i < 4 * n; i++) {
			CHECK(pick_n(&s, 0, n) == i % n);
		}
	}

	/* Fully tied counters on an odd number of rails rotate over all rails */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(3, fake);
		for (int i = 0; i < 7; i++) {
			CHECK(pick_n(&s, 16, 3) == i % 3);
		}
	}

	/* A round-robin position beyond a smaller num_rails is brought back in range */
	{
		nccl_net_ofi_inflight_requests_scheduler s(4, nullptr);
		CHECK(pick_n(&s, 16, 4) == 0);
		CHECK(pick_n(&s, 16, 4) == 1);
		CHECK(pick_n(&s, 16, 4) == 2);
		/* The position is 3 now */
		CHECK(pick_n(&s, 16, 2) == 0);
	}

	return 0;
}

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

static inline int test_threshold_scheduler()
{
	size_t align = 128;
	int num_rails = 4;
	int num_stripes = 0;
	int ret = 0;

	size_t min_stripe_size = 4096;

	ofi_nccl_min_stripe_size.set(4096);
	ofi_nccl_sched_max_small_msg_size.set(64);

	nccl_net_ofi_scheduler *scheduler = new nccl_net_ofi_threshold_scheduler(num_rails);

	/* To ensure that the LL128 alignment is maintained below message sizes are tested between the multiple of
	`min_stripe_size`
	1. min_stripe_size + 1
	2. min_stripe_size + align - 1
	3. min_stripe_size + align
	4. min_stripe_size + align + 1
	5. 2*min_stripe_size - 1
	6. 2*min_stripe_size
	*/

	/* Verify that message with less than or equal to `min_stripe_size' bytes is assigned
	 * round-robin. Verify that zero-sized messages is also assigned one rail and follow
	 * round-robin algorithm */
	num_stripes = 1;
	size_t msg_sizes_1[6] = {0,
	                         (min_stripe_size / 2) + align - 1,
	                         (min_stripe_size / 2) + align,
	                         (min_stripe_size / 2) + align + 1,
	                         min_stripe_size - 1,
	                         min_stripe_size};
	size_t msg_size_per_stripe_1[6][1] =
		{{msg_sizes_1[0]}, {msg_sizes_1[1]}, {msg_sizes_1[2]}, {msg_sizes_1[3]}, {msg_sizes_1[4]}, {msg_sizes_1[5]}};
	int rail_ids_1[6][1] = {{0}, {0}, {1}, {2}, {3}, {0}}; /* In round-robin for each iteration a new rail-id is used */
	size_t offsets_1[6][1] = {{0}, {0}, {0}, {0}, {0}, {0}}; /* Offset remaines 0 in round robin */
	for (int iter = 0; iter < 6; iter++) {
		ret = test_multiplexer(scheduler,
		                       num_rails,
		                       msg_sizes_1[iter],
		                       num_stripes,
		                       rail_ids_1[iter],
		                       offsets_1[iter],
		                       msg_size_per_stripe_1[iter]);
		if (ret) {
			NCCL_OFI_WARN("Verification failed");
			return ret;
		}
	}

	/* Verify that messages with greater than the `min_stripe_size' but less than 2x `min_stripe_size`
	 * bytes are assigned 2 rail multiplexing */
	num_stripes = 2;
	size_t msg_sizes_2[6] = {min_stripe_size + 1,
	                         min_stripe_size + align - 1,
	                         min_stripe_size + align,
	                         min_stripe_size + align + 1,
	                         (2 * min_stripe_size) - 1,
	                         (2 * min_stripe_size)};
	size_t stripe_size[6];
	size_t remaining_stripe_size[6];
	for (int iter = 0; iter < 6; iter++) {
		stripe_size[iter] = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(msg_sizes_2[iter], num_stripes), align) * align;
		remaining_stripe_size[iter] = msg_sizes_2[iter] - stripe_size[iter];
	}

	/* For each message ensure that two rails are used. Also ensure that the rail-id pairs
	 * are round-robin between each schedule */
	int rail_ids_2[6][2] = {{1, 2}, {3, 0}, {1, 2}, {3, 0}, {1, 2}, {3, 0}};
	size_t offsets_2[6][2] = {{0, stripe_size[0]},
				  {0, stripe_size[1]},
				  {0, stripe_size[2]},
				  {0, stripe_size[3]},
				  {0, stripe_size[4]},
				  {0, stripe_size[5]}};
	size_t msg_size_per_stripe_2[6][2] = {{stripe_size[0], remaining_stripe_size[0]},
	                                      {stripe_size[1], remaining_stripe_size[1]},
	                                      {stripe_size[2], remaining_stripe_size[2]},
	                                      {stripe_size[3], remaining_stripe_size[3]},
	                                      {stripe_size[4], remaining_stripe_size[4]},
	                                      {stripe_size[5], remaining_stripe_size[5]}};
	for (int iter = 0; iter < 6; iter++) {
		ret = test_multiplexer(scheduler,
		                       num_rails,
		                       msg_sizes_2[iter],
		                       num_stripes,
		                       rail_ids_2[iter],
		                       offsets_2[iter],
		                       msg_size_per_stripe_2[iter]);
		if (ret) {
			NCCL_OFI_WARN("Verification failed");
			return ret;
		}
	}

	/* Verify that messages with greater than the 2x `min_stripe_size' but less than or equal to
	 * 3x `min_stripe_size` bytes are also assigned 2 rail multiplexing */
	num_stripes = 2;
	size_t msg_sizes_3[6] = {(2 * min_stripe_size) + 1,
	                         (2 * min_stripe_size) + align - 1,
	                         (2 * min_stripe_size) + align,
	                         (2 * min_stripe_size) + align + 1,
	                         (3 * min_stripe_size) - 1,
	                         (3 * min_stripe_size)};
	for (int iter = 0; iter < 6; iter++) {
		stripe_size[iter] = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(msg_sizes_3[iter], num_stripes), align) * align;
		remaining_stripe_size[iter] = msg_sizes_3[iter] - (2 * stripe_size[iter]) / 2;
	}
	/* For each message ensure that three rails are used. Also ensure that the rail-id triplets
	 * are round-robin between each schedule */
	int rail_ids_3[6][2] = {{1, 2}, {3, 0}, {1, 2}, {3, 0}, {1, 2}, {3, 0}};
	size_t offsets_3[6][2] = {{0, (stripe_size[0] * 2) / 2},
				  {0, (stripe_size[1] * 2) / 2},
				  {0, (stripe_size[2] * 2) / 2},
				  {0, (stripe_size[3] * 2) / 2},
				  {0, (stripe_size[4] * 2) / 2},
				  {0, (stripe_size[5] * 2) / 2}};
	size_t msg_size_per_stripe_3[6][2] = {{(stripe_size[0] * 2) / 2, remaining_stripe_size[0]},
	                                      {(stripe_size[1] * 2) / 2, remaining_stripe_size[1]},
	                                      {(stripe_size[2] * 2) / 2, remaining_stripe_size[2]},
	                                      {(stripe_size[3] * 2) / 2, remaining_stripe_size[3]},
	                                      {(stripe_size[4] * 2) / 2, remaining_stripe_size[4]},
	                                      {(stripe_size[5] * 2) / 2, remaining_stripe_size[5]}};

	for (int iter = 0; iter < 6; iter++) {
		ret = test_multiplexer(scheduler,
		                       num_rails,
		                       msg_sizes_3[iter],
		                       num_stripes,
		                       rail_ids_3[iter],
		                       offsets_3[iter],
		                       msg_size_per_stripe_3[iter]);
		if (ret) {
			NCCL_OFI_WARN("Verification failed");
			return ret;
		}
	}

	/* Verify that messages with greater than the 3x `min_stripe_size' are assigned 4 rail multiplexing */
	num_stripes = 4;
	size_t msg_sizes_4[6] = {(3 * min_stripe_size) + 1,
	                         (3 * min_stripe_size) + align - 1,
	                         (3 * min_stripe_size) + align,
	                         (3 * min_stripe_size) + align + 1,
	                         (4 * min_stripe_size) - 1,
	                         (4 * min_stripe_size)};
	for (int iter = 0; iter < 6; iter++) {
		stripe_size[iter] = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(msg_sizes_4[iter], num_stripes), align) * align;
		remaining_stripe_size[iter] = msg_sizes_4[iter] - (3 * stripe_size[iter]);
	}
	/* For each message ensure that all four rails are used. */
	int rail_ids_4[6][4] = {{1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}, {1, 2, 3, 0}};
	size_t offsets_4[6][4] = {{0, stripe_size[0], stripe_size[0] * 2, stripe_size[0] * 3},
				  {0, stripe_size[1], stripe_size[1] * 2, stripe_size[1] * 3},
				  {0, stripe_size[2], stripe_size[2] * 2, stripe_size[2] * 3},
				  {0, stripe_size[3], stripe_size[3] * 2, stripe_size[3] * 3},
				  {0, stripe_size[4], stripe_size[4] * 2, stripe_size[4] * 3},
				  {0, stripe_size[5], stripe_size[5] * 2, stripe_size[5] * 3}};
	size_t msg_size_per_stripe_4[6][4] = {{stripe_size[0], stripe_size[0], stripe_size[0], remaining_stripe_size[0]},
	                                      {stripe_size[1], stripe_size[1], stripe_size[1], remaining_stripe_size[1]},
	                                      {stripe_size[2], stripe_size[2], stripe_size[2], remaining_stripe_size[2]},
	                                      {stripe_size[3], stripe_size[3], stripe_size[3], remaining_stripe_size[3]},
	                                      {stripe_size[4], stripe_size[4], stripe_size[4], remaining_stripe_size[4]},
	                                      {stripe_size[5], stripe_size[5], stripe_size[5], remaining_stripe_size[5]}};

	for (int iter = 0; iter < 6; iter++) {
		ret = test_multiplexer(scheduler,
		                       num_rails,
		                       msg_sizes_4[iter],
		                       num_stripes,
		                       rail_ids_4[iter],
		                       offsets_4[iter],
		                       msg_size_per_stripe_4[iter]);
		if (ret) {
			NCCL_OFI_WARN("Verification failed");
			return ret;
		}
	}

	delete scheduler;
	return 0;
}

int main(int argc, char *argv[])
{
	int ret = 0;

	unit_test_init();

	ret = test_threshold_scheduler();
	if (ret == 0) {
		ret = test_inflight_requests_scheduler();
	}

	/** Success!? **/
	return ret;
}
