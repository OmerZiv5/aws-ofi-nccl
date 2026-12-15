/*
 * Copyright (c) 2023-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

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

/* Fake per-rail inflight table read by fake_query (one device, two rails) */
static uint64_t fake_bytes[2];
static uint64_t fake_count[2];
static int fake_dev_seen = -1;

static bool fake_query(int dev_id, uint16_t rail_id, uint64_t *bytes, uint64_t *count)
{
	fake_dev_seen = dev_id;
	if (rail_id >= 2) {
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

static void fake_reset()
{
	fake_bytes[0] = fake_bytes[1] = 0;
	fake_count[0] = fake_count[1] = 0;
}

static void fake_add(int rail, uint64_t bytes)
{
	fake_bytes[rail] += bytes;
	fake_count[rail] += 1;
}

static void fake_sub(int rail, uint64_t bytes)
{
	fake_bytes[rail] -= bytes;
	fake_count[rail] -= 1;
}

/* Schedule a message and return its first rail; the schedule is released */
static int first_rail(nccl_net_ofi_scheduler *s, size_t size)
{
	nccl_net_ofi_schedule_t *sch = s->get_schedule(size, 2);
	if (sch == NULL) {
		return -1;
	}
	int rail = sch->rail_xfer_infos[0].rail_id;
	s->release_schedule(sch);
	return rail;
}

/* One stripe in flight in the fake table */
struct inflight_entry {
	int due;
	int rail;
	uint64_t bytes;
};

/*
 * Discrete model: every get_schedule() is one step.  A message adds each
 * stripe to the fake table when it is scheduled and removes it `delay' steps
 * later.  With `counted' false the message is not put in the table (ctrl
 * messages: the PR does not count fi_writemsg).  Bytes and requests are
 * counted per rail and per class (0 = ctrl, 1 = data).
 */
struct inflight_sim {
	int step = 0;
	std::vector<inflight_entry> pending;
	uint64_t sent[2][2] = {};
	uint64_t reqs[2][2] = {};

	void retire()
	{
		for (size_t i = 0; i < pending.size();) {
			if (pending[i].due <= step) {
				fake_sub(pending[i].rail, pending[i].bytes);
				pending[i] = pending.back();
				pending.pop_back();
			} else {
				i++;
			}
		}
	}

	int post(nccl_net_ofi_scheduler *s, int cls, size_t size, int delay, bool counted = true)
	{
		retire();
		nccl_net_ofi_schedule_t *sch = s->get_schedule(size, 2);
		if (sch == NULL) {
			return -1;
		}
		int rail = sch->rail_xfer_infos[0].rail_id;
		for (size_t i = 0; i < sch->num_xfer_infos; i++) {
			nccl_net_ofi_xfer_info_t *x = &sch->rail_xfer_infos[i];
			if (counted) {
				fake_add(x->rail_id, x->msg_size);
				pending.push_back({ step + delay, x->rail_id, x->msg_size });
			}
			sent[x->rail_id][cls] += x->msg_size;
			reqs[x->rail_id][cls] += 1;
		}
		s->release_schedule(sch);
		step++;
		return rail;
	}

	uint64_t rail_total(int r) const
	{
		return sent[r][0] + sent[r][1];
	}
};

/* |a - b| <= pct % of max(a, b) */
static bool within_pct(uint64_t a, uint64_t b, unsigned pct)
{
	uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
	return (hi - lo) * 100 <= hi * pct;
}

/* Counts warnings while installed as the logger */
static ncclDebugLogger_t saved_logger;
static int warn_count;
static void
counting_logger(ncclDebugLogLevel level, unsigned long, const char *, int, const char *, ...)
{
	if (level == NCCL_LOG_WARN) {
		warn_count++;
	}
}

/*
 * Model of the hardware lock-in: per op of a 2-rank all-to-all, the ctrl
 * (64 B) is posted first and is still in flight when the data is scheduled;
 * the ctrl completes first.  With `pipelined' the data of op k completes only
 * after the ctrl of op k+1 has been scheduled, else at the end of op k.  With
 * `count_ctrl' false, ctrl messages are not in the table (this is what the
 * PR's counters do: fi_writemsg is not counted).
 */
static void alltoall_model(size_t data_size, bool pipelined, bool count_ctrl, uint64_t out[2][2])
{
	fake_reset();
	nccl_net_ofi_inflight_requests_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
	/* Production default MIN_STRIPE_SIZE */
	cs.min_stripe_size = ds.min_stripe_size = 128 * 1024;
	uint64_t sent[2][2] = {};
	int prev_data_rail = -1;
	std::vector<nccl_net_ofi_xfer_info_t> prev_data;

	for (int op = 0; op < 1000; op++) {
		nccl_net_ofi_schedule_t *c = cs.get_schedule(64, 2);
		int c_rail = c->rail_xfer_infos[0].rail_id;
		cs.release_schedule(c);
		if (count_ctrl) {
			fake_add(c_rail, 64);
		}
		sent[c_rail][0] += 64;

		/* Pipelined: previous data completes after this ctrl was scheduled */
		if (pipelined && prev_data_rail >= 0) {
			for (auto &x : prev_data) {
				fake_sub(x.rail_id, x.msg_size);
			}
			prev_data.clear();
		}

		nccl_net_ofi_schedule_t *d = ds.get_schedule(data_size, 2);
		for (size_t i = 0; i < d->num_xfer_infos; i++) {
			prev_data.push_back(d->rail_xfer_infos[i]);
			fake_add(d->rail_xfer_infos[i].rail_id, d->rail_xfer_infos[i].msg_size);
			sent[d->rail_xfer_infos[i].rail_id][1] += d->rail_xfer_infos[i].msg_size;
		}
		prev_data_rail = d->rail_xfer_infos[0].rail_id;
		ds.release_schedule(d);

		/* Ctrl completes first */
		if (count_ctrl) {
			fake_sub(c_rail, 64);
		}
		if (!pipelined) {
			for (auto &x : prev_data) {
				fake_sub(x.rail_id, x.msg_size);
			}
			prev_data.clear();
		}
	}
	for (auto &x : prev_data) {
		fake_sub(x.rail_id, x.msg_size);
	}
	memcpy(out, sent, sizeof(sent));
}

static int test_inflight_requests_scheduler()
{
	/*
	 * The threshold test has already read MIN_STRIPE_SIZE (4096), so it
	 * cannot be set again here.  Tests that model production traffic set the
	 * scheduler member to the production default (128 KiB) instead.
	 */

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

	/* Rule 3: equal inflight data, fewer requests handed out by this scheduler */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		CHECK(first_rail(&s, 1000) == 0); /* full tie: round robin, rr -> 1 */
		CHECK(s.sched_reqs[0] == 1 && s.sched_reqs[1] == 0);
		CHECK(first_rail(&s, 10) == 1); /* rule 3 */
		CHECK(s.rr_counter == 1);	 /* rule 3 does not move round robin */
		s.sched_reqs[0] = 5;
		s.sched_reqs[1] = 2;
		CHECK(first_rail(&s, 10) == 1); /* rule 3 */
		CHECK(first_rail(&s, 10) == 1); /* rule 3: 5 vs 3 */
		CHECK(s.sched_reqs[1] == 4);
		CHECK(s.rr_counter == 1);
	}

	/* Rule 4: full tie each time, round robin */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		for (int i = 0; i < 6; i++) {
			/* Keep the cumulative requests equal before each message */
			s.sched_reqs[0] = s.sched_reqs[1] = 0;
			CHECK(first_rail(&s, 16) == i % 2);
		}
	}

	/* Zero-byte messages follow the rules but leave round robin unchanged */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		for (int i = 0; i < 6; i++) {
			nccl_net_ofi_schedule_t *sch = s.get_schedule(0, 2);
			CHECK(sch && sch->num_xfer_infos == 1 &&
			      sch->rail_xfer_infos[0].msg_size == 0);
			/* Full tie goes to rail 0, then rule 3 picks rail 1 */
			CHECK(sch->rail_xfer_infos[0].rail_id == i % 2);
			s.release_schedule(sch);
			CHECK(s.rr_counter == 0);
		}
		CHECK(s.sched_reqs[0] == 3 && s.sched_reqs[1] == 3);
		/* Fewer inflight requests still wins for a zero-byte message */
		fake_count[0] = 1;
		CHECK(first_rail(&s, 0) == 1);
		CHECK(s.rr_counter == 0);
	}

	/* Traced pattern C(64),D(16); ctrl is not counted by the query (PR) */
	for (int delay = 1; delay <= 4; delay++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
		inflight_sim sim;
		for (int i = 0; i < 1000; i++) {
			CHECK(sim.post(&cs, 0, 64, delay, false) >= 0);
			CHECK(sim.post(&ds, 1, 16, delay) >= 0);
		}
		printf("requests C64/D16 delay %d: ctrl reqs %lu/%lu data reqs %lu/%lu "
		       "data bytes %lu/%lu\n",
		       delay,
		       (unsigned long)sim.reqs[0][0],
		       (unsigned long)sim.reqs[1][0],
		       (unsigned long)sim.reqs[0][1],
		       (unsigned long)sim.reqs[1][1],
		       (unsigned long)sim.sent[0][1],
		       (unsigned long)sim.sent[1][1]);
		CHECK(within_pct(sim.reqs[0][1], sim.reqs[1][1], 1));
		CHECK(within_pct(sim.reqs[0][0], sim.reqs[1][0], 1));
	}

	/*
	 * Per-op pattern C,C,D(16),D(0); ctrl not counted, both D counted (the
	 * PR counts a zero-byte send as one request).  An op is 4 steps.  From
	 * delay 4 on, the D(0) of op k is still in flight when the D(16) of op
	 * k+1 is scheduled, and the D(16) is still in flight when the D(0) is:
	 * the payload locks onto one rail and the zero-byte requests onto the
	 * other.  That is a property of the "fewest inflight requests" rule; it
	 * is reported for those delays, not asserted.
	 */
	for (int delay = 1; delay <= 8; delay++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
		inflight_sim sim;
		uint64_t payload[2] = {}, zero[2] = {};
		for (int i = 0; i < 1000; i++) {
			CHECK(sim.post(&cs, 0, 64, delay, false) >= 0);
			CHECK(sim.post(&cs, 0, 64, delay, false) >= 0);
			int r = sim.post(&ds, 1, 16, delay);
			CHECK(r >= 0);
			payload[r] += 16;
			int z = sim.post(&ds, 1, 0, delay);
			CHECK(z >= 0);
			zero[z] += 1;
		}
		printf("requests C,C,D16,D0 delay %d: payload bytes %lu/%lu "
		       "zero-byte reqs %lu/%lu\n",
		       delay,
		       (unsigned long)payload[0],
		       (unsigned long)payload[1],
		       (unsigned long)zero[0],
		       (unsigned long)zero[1]);
		uint64_t d =
			payload[0] > payload[1] ? payload[0] - payload[1] : payload[1] - payload[0];
		if (delay < 4) {
			CHECK(d <= 16);
		} else if (d > 16) {
			printf("requests C,C,D16,D0 delay %d: payload LOCK-IN (reported only)\n",
			       delay);
		}
	}

	/*
	 * Lock-in model of the 2-rank all-to-all on hardware, data 16 B ..
	 * 256 KiB, 1000 ops per size.  With ctrl not counted (PR counters),
	 * bytes per rail must be within 10% and data must not sit on one rail
	 * with ctrl on the other.  The ctrl-counted variants are reported only.
	 */
	{
		struct {
			bool pipelined;
			bool count_ctrl;
			const char *name;
		} variants[] = {
			{ false, false, "data done within op, ctrl not counted (PR counters)" },
			{ true,
			  false,
			  "data done after next ctrl, ctrl not counted (PR counters)" },
			{ false, true, "data done within op, ctrl counted" },
			{ true, true, "data done after next ctrl, ctrl counted" },
		};
		for (auto &v : variants) {
			int failed = 0;
			for (size_t size = 16; size <= 256 * 1024; size *= 2) {
				uint64_t sent[2][2];
				alltoall_model(size, v.pipelined, v.count_ctrl, sent);
				uint64_t t0 = sent[0][0] + sent[0][1], t1 = sent[1][0] + sent[1][1];
				bool split = (sent[0][1] == 0 && sent[1][0] == 0) ||
					     (sent[1][1] == 0 && sent[0][0] == 0);
				bool ok = within_pct(t0, t1, 10) && !split;
				printf("requests alltoall [%s] size %zu: ctrl %lu/%lu data %lu/%lu "
				       "total %lu/%lu %s\n",
				       v.name,
				       size,
				       (unsigned long)sent[0][0],
				       (unsigned long)sent[1][0],
				       (unsigned long)sent[0][1],
				       (unsigned long)sent[1][1],
				       (unsigned long)t0,
				       (unsigned long)t1,
				       ok ? "ok" : "LOCK-IN");
				failed += !ok;
			}
			if (!v.count_ctrl) {
				CHECK(failed == 0);
			} else {
				printf("requests alltoall [%s]: %d sizes locked in "
				       "(reported only)\n",
				       v.name,
				       failed);
			}
		}
	}

	/*
	 * Unequal sizes: small (1 KiB) and large (64 KiB, one stripe) data
	 * messages interleaved on one rail pair.  A count rule ignores size, so
	 * this reports the bytes balance; only the request balance is checked.
	 */
	for (int delay = 1; delay <= 4; delay++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler ds(2, 0, fake_query);
		ds.min_stripe_size = 128 * 1024;
		inflight_sim sim;
		for (int i = 0; i < 1000; i++) {
			CHECK(sim.post(&ds, 1, 1024, delay) >= 0);
			CHECK(sim.post(&ds, 1, 64 * 1024, delay) >= 0);
		}
		uint64_t b0 = sim.sent[0][1], b1 = sim.sent[1][1];
		uint64_t hi = b0 > b1 ? b0 : b1;
		printf("requests S1K/L64K delay %d: reqs %lu/%lu bytes %lu/%lu "
		       "(bytes gap %lu%% of max)\n",
		       delay,
		       (unsigned long)sim.reqs[0][1],
		       (unsigned long)sim.reqs[1][1],
		       (unsigned long)b0,
		       (unsigned long)b1,
		       (unsigned long)(hi ? ((b0 > b1 ? b0 - b1 : b1 - b0) * 100 / hi) : 0));
		CHECK(within_pct(sim.reqs[0][1], sim.reqs[1][1], 1));
	}

	/* Large message: two aligned stripes, first on the rail with fewer requests */
	for (int loaded = 0; loaded < 2; loaded++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, 0, fake_query);
		fake_add(loaded, 16);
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
		/* Each stripe is one request */
		CHECK(s.sched_reqs[0] == 1 && s.sched_reqs[1] == 1);
		s.release_schedule(sch);
	}

	/* Null or failing query: round robin and a single warning per scheduler */
	{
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
		/* Zero-byte messages leave the round-robin counter unchanged here too */
		unsigned int rr = f.rr_counter;
		bad += first_rail(&f, 0) != static_cast<int>(rr);
		bad += f.rr_counter != rr;
		/* Query fails for rail 2 only: the whole decision is round robin */
		nccl_net_ofi_inflight_requests_scheduler t(3, 0, fake_query);
		fake_reset();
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
	if (!ret) {
		ret = test_inflight_requests_scheduler();
	}

	/** Success!? **/
	return ret;
}
