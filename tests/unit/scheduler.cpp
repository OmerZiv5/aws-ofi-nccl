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

/* ---- inflight-requests scheduler ---- */

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			NCCL_OFI_WARN("%s:%d: check failed: %s", __FILE__, __LINE__, #cond);       \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

#define MAX_RAILS 4

/* Fake per-rail inflight table read by fake_query; rails >= fake_rails fail */
static uint64_t fake_bytes[MAX_RAILS];
static uint64_t fake_count[MAX_RAILS];
static int fake_rails = 2;
static int fake_dev_seen = -1;

static bool fake_query(int dev_id, uint16_t rail_id, uint64_t *bytes, uint64_t *count)
{
	fake_dev_seen = dev_id;
	if (rail_id >= fake_rails) {
		return false;
	}
	*bytes = fake_bytes[rail_id];
	*count = fake_count[rail_id];
	return true;
}

static bool failing_query(int, uint16_t, uint64_t *, uint64_t *)
{
	return false;
}

static void fake_reset(int rails = 2)
{
	memset(fake_bytes, 0, sizeof(fake_bytes));
	memset(fake_count, 0, sizeof(fake_count));
	fake_rails = rails;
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

/* Counts warnings while installed as the logger */
static ncclDebugLogger_t saved_logger;
static int warn_count;
static int info_count;
static void
counting_logger(ncclDebugLogLevel level, unsigned long, const char *, int, const char *, ...)
{
	if (level == NCCL_LOG_WARN) {
		warn_count++;
	} else if (level == NCCL_LOG_INFO) {
		info_count++;
	}
}

static int test_inflight_requests_scheduler()
{
	/* Rule 1: fewer inflight requests wins, even with more inflight bytes */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 3, fake_query);
		fake_count[0] = 1;
		fake_bytes[0] = 1 << 20;
		fake_count[1] = 2;
		fake_bytes[1] = 64;
		CHECK(first_rail(&s, 16) == 0);
		CHECK(fake_dev_seen == 3);
		fake_count[1] = 0;
		CHECK(first_rail(&s, 16) == 1);
	}

	/* Rule 2: equal requests, fewer inflight bytes wins */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		fake_count[0] = fake_count[1] = 3;
		fake_bytes[0] = 200;
		fake_bytes[1] = 100;
		CHECK(first_rail(&s, 16) == 1);
		fake_bytes[0] = 50;
		CHECK(first_rail(&s, 16) == 0);
	}

	/* Rule 3: a full tie rotates over all rails (2 and 4 rails) */
	for (int n = 2; n <= MAX_RAILS; n += 2) {
		fake_reset(n);
		nccl_net_ofi_inflight_requests_scheduler s(n, 0, fake_query);
		for (int i = 0; i < 4 * n; i++) {
			CHECK(pick_n(&s, 16, n) == i % n);
		}
	}

	/* A tie among some rails only rotates over those rails */
	{
		fake_reset(4);
		nccl_net_ofi_inflight_requests_scheduler s(4, 0, fake_query);
		/* Rails 1 and 3 are the least loaded */
		fake_count[0] = fake_count[2] = 2;
		fake_count[1] = fake_count[3] = 1;
		for (int i = 0; i < 8; i++) {
			CHECK(pick_n(&s, 16, 4) == (i % 2 ? 3 : 1));
		}
		/* Same requests everywhere; rails 0 and 2 hold fewer bytes */
		fake_count[0] = fake_count[1] = fake_count[2] = fake_count[3] = 1;
		fake_bytes[0] = fake_bytes[2] = 10;
		fake_bytes[1] = fake_bytes[3] = 20;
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
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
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
		fake_count[0] = 1;
		CHECK(first_rail(&s, 0) == 1);
		CHECK(s.rr_counter == 0);
	}

	/* Large message: two aligned stripes, first on the rail with fewer requests */
	for (int loaded = 0; loaded < 2; loaded++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		fake_count[loaded] = 1;
		fake_bytes[loaded] = 16;
		fake_bytes[1 - loaded] = 4096; /* more bytes, but fewer requests */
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

	/* Null or failing query: round robin and a single warning per scheduler */
	{
		/* A profiler was requested, so the missing data is a warning */
		setenv("OFI_PROFILER_PLUGIN", "/nonexistent/profiler.so", 1);
		saved_logger = ofi_log_function;
		ofi_log_function = counting_logger;
		warn_count = 0;
		nccl_net_ofi_inflight_requests_scheduler f(2, 0, failing_query);
		nccl_net_ofi_inflight_requests_scheduler n(2, 0, nullptr);
		int bad = 0;
		for (int i = 0; i < 6; i++) {
			bad += first_rail(&f, 16) != i % 2;
			bad += first_rail(&n, 16) != i % 2;
		}
		int warns_two = warn_count;
		/* Without data a zero-byte message moves round robin like any other */
		unsigned int rr = f.rr_counter;
		bad += first_rail(&f, 0) != static_cast<int>(rr);
		bad += f.rr_counter != (rr + 1) % 2;
		/* Query fails for rail 2 only: the whole decision is round robin */
		nccl_net_ofi_inflight_requests_scheduler t(3, 0, fake_query);
		fake_reset(2);
		fake_count[0] = 5;
		for (int i = 0; i < 6; i++) {
			nccl_net_ofi_schedule_t *sch = t.get_schedule(16, 3);
			bad += sch == NULL || sch->rail_xfer_infos[0].rail_id != i % 3;
			if (sch) {
				t.release_schedule(sch);
			}
		}
		ofi_log_function = saved_logger;
		CHECK(bad == 0);
		CHECK(warns_two == 2);
		CHECK(warn_count == 3);
	}

	/* No profiler requested: the same fallback logs once at INFO, never WARN */
	{
		unsetenv("OFI_PROFILER_PLUGIN");
		saved_logger = ofi_log_function;
		ofi_log_function = counting_logger;
		warn_count = info_count = 0;
		nccl_net_ofi_inflight_requests_scheduler f(2, 0, failing_query);
		int bad = 0;
		for (int i = 0; i < 6; i++) {
			bad += first_rail(&f, 16) != i % 2;
		}
		ofi_log_function = saved_logger;
		CHECK(bad == 0);
		CHECK(warn_count == 0);
		CHECK(info_count == 1);
	}

	/* Fallback round robin: a sequence of zero-byte messages alternates the rails */
	for (int n = 2; n <= MAX_RAILS; n += 2) {
		nccl_net_ofi_inflight_requests_scheduler s(n, 0, nullptr);
		for (int i = 0; i < 4 * n; i++) {
			CHECK(pick_n(&s, 0, n) == i % n);
		}
	}

	/* Default query without a profiler plugin: no data, round robin */
	{
		nccl_net_ofi_inflight_requests_scheduler s(2, 0);
		for (int i = 0; i < 4; i++) {
			CHECK(first_rail(&s, 16) == i % 2);
		}
	}

	return 0;
}

int main(int argc, char *argv[])
{
	int ret = 0;

	unit_test_init();

	ret = test_threshold_scheduler();
	if (ret) {
		return ret;
	}

	ret = test_inflight_requests_scheduler();

	/** Success!? **/
	return ret;
}
