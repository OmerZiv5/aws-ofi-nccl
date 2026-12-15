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

/* ---- inflight scheduler ---- */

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
 * later.  Bytes are counted per rail and per class (0 = ctrl, 1 = data).
 */
struct inflight_sim {
	int step = 0;
	std::vector<inflight_entry> pending;
	uint64_t sent[2][2] = {};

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

	int post(nccl_net_ofi_scheduler *s, int cls, size_t size, int delay)
	{
		retire();
		nccl_net_ofi_schedule_t *sch = s->get_schedule(size, 2);
		if (sch == NULL) {
			return -1;
		}
		int rail = sch->rail_xfer_infos[0].rail_id;
		for (size_t i = 0; i < sch->num_xfer_infos; i++) {
			nccl_net_ofi_xfer_info_t *x = &sch->rail_xfer_infos[i];
			fake_add(x->rail_id, x->msg_size);
			pending.push_back({ step + delay, x->rail_id, x->msg_size });
			sent[x->rail_id][cls] += x->msg_size;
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
	nccl_net_ofi_inflight_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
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

static int test_inflight_scheduler()
{
	ofi_nccl_min_stripe_size.set(128 * 1024);

	/* Rule 1: lower inflight bytes wins, even with more requests */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 3, fake_query);
		fake_bytes[0] = 100;
		fake_count[0] = 1;
		fake_bytes[1] = 64;
		fake_count[1] = 5;
		CHECK(first_rail(&s, 16) == 1);
		CHECK(fake_dev_seen == 3);
		fake_bytes[1] = 200;
		CHECK(first_rail(&s, 16) == 0);
	}

	/* Rule 2: equal bytes, fewer inflight requests wins */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 0, fake_query);
		fake_bytes[0] = fake_bytes[1] = 64;
		fake_count[0] = 2;
		fake_count[1] = 1;
		CHECK(first_rail(&s, 16) == 1);
		fake_count[0] = 0;
		CHECK(first_rail(&s, 16) == 0);
	}

	/* Rule 3: equal inflight, fewer bytes handed out by this scheduler wins */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 0, fake_query);
		CHECK(first_rail(&s, 1000) == 0); /* full tie: round robin */
		CHECK(s.sched_bytes[0] == 1000 && s.sched_bytes[1] == 0);
		CHECK(first_rail(&s, 10) == 1); /* rule 3 */
		CHECK(first_rail(&s, 10) == 1); /* rule 3: 1000 vs 10 */
		CHECK(s.sched_bytes[1] == 20);
	}

	/* Rule 4: full tie each time, round robin */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 0, fake_query);
		for (int i = 0; i < 6; i++) {
			/* Keep the cumulative bytes equal before each message */
			s.sched_bytes[0] = s.sched_bytes[1] = 0;
			CHECK(first_rail(&s, 16) == i % 2);
		}
	}

	/* Zero-byte messages leave the round-robin counter unchanged */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 0, fake_query);
		for (int i = 0; i < 5; i++) {
			nccl_net_ofi_schedule_t *sch = s.get_schedule(0, 2);
			CHECK(sch && sch->num_xfer_infos == 1 &&
			      sch->rail_xfer_infos[0].msg_size == 0);
			CHECK(sch->rail_xfer_infos[0].rail_id == 0);
			s.release_schedule(sch);
		}
		CHECK(s.rr_counter == 0);
	}

	/* Traced pattern C(64),D(16) on a ctrl and a data scheduler sharing one table */
	for (int delay = 1; delay <= 4; delay++) {
		fake_reset();
		nccl_net_ofi_inflight_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
		inflight_sim sim;
		for (int i = 0; i < 1000; i++) {
			CHECK(sim.post(&cs, 0, 64, delay) >= 0);
			CHECK(sim.post(&ds, 1, 16, delay) >= 0);
		}
		bool ok = within_pct(sim.sent[0][0], sim.sent[1][0], 1) &&
			  within_pct(sim.sent[0][1], sim.sent[1][1], 1) &&
			  within_pct(sim.rail_total(0), sim.rail_total(1), 1);
		printf("inflight C64/D16 delay %d: ctrl %lu/%lu data %lu/%lu total %lu/%lu %s\n",
		       delay,
		       (unsigned long)sim.sent[0][0],
		       (unsigned long)sim.sent[1][0],
		       (unsigned long)sim.sent[0][1],
		       (unsigned long)sim.sent[1][1],
		       (unsigned long)sim.rail_total(0),
		       (unsigned long)sim.rail_total(1),
		       ok ? "balanced" : "LOCK-IN (expected failure, see below)");
		/*
		 * Expected failure for delay 2: a C in flight makes its rail look
		 * busier, so D takes the other rail; at the next C the D is still
		 * in flight, so C takes the first rail again.  This is the known
		 * weakness of "fewest inflight bytes"; the rule is kept as
		 * specified and the case is reported, not asserted.
		 */
		if (delay != 2) {
			CHECK(ok);
		}
	}

	/* Per-op pattern C,C,D(16),D(0): the payload alternates over the two rails */
	{
		fake_reset();
		nccl_net_ofi_inflight_scheduler cs(2, 0, fake_query), ds(2, 0, fake_query);
		inflight_sim sim;
		uint64_t payload[2] = {};
		for (int i = 0; i < 1000; i++) {
			CHECK(sim.post(&cs, 0, 64, 3) >= 0);
			CHECK(sim.post(&cs, 0, 64, 3) >= 0);
			int r = sim.post(&ds, 1, 16, 3);
			CHECK(r >= 0);
			payload[r] += 16;
			CHECK(sim.post(&ds, 1, 0, 3) >= 0);
		}
		printf("inflight C,C,D16,D0: payload %lu/%lu\n",
		       (unsigned long)payload[0],
		       (unsigned long)payload[1]);
		uint64_t d =
			payload[0] > payload[1] ? payload[0] - payload[1] : payload[1] - payload[0];
		CHECK(d <= 16);
	}

	/*
	 * Lock-in regression model of the 2-rank all-to-all on hardware, data
	 * 16 B .. 256 KiB, 1000 ops per size.  Bytes per rail must be within
	 * 10%, and data must not sit all on one rail with ctrl on the other.
	 */
	{
		struct {
			bool pipelined;
			bool count_ctrl;
			const char *name;
		} variants[] = {
			{ false, true, "data done within op, ctrl counted" },
			{ true, true, "data done after next ctrl, ctrl counted" },
			{ true,
			  false,
			  "data done after next ctrl, ctrl not counted (PR counters)" },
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
				printf("inflight alltoall [%s] size %zu: ctrl %lu/%lu data %lu/%lu "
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
			/*
			 * Expected failure for the pipelined variant with ctrl
			 * counted: reproduces the hardware lock-in (data on one
			 * rail, ctrl on the other).  Reported, not asserted, so
			 * the user can decide on the rule.
			 */
			if (!(v.pipelined && v.count_ctrl)) {
				CHECK(failed == 0);
			} else if (failed) {
				printf("inflight alltoall [%s]: XFAIL, %d sizes locked in\n",
				       v.name,
				       failed);
			}
		}
	}

	/* Large message: two aligned stripes, first on the less loaded rail */
	for (int loaded = 0; loaded < 2; loaded++) {
		fake_reset();
		nccl_net_ofi_inflight_scheduler s(2, 0, fake_query);
		fake_add(loaded, 4096);
		size_t size = 1000001;
		nccl_net_ofi_schedule_t *sch = s.get_schedule(size, 2);
		CHECK(sch && sch->num_xfer_infos == 2);
		CHECK(sch->rail_xfer_infos[0].rail_id == 1 - loaded);
		CHECK(sch->rail_xfer_infos[1].rail_id == loaded);
		CHECK(sch->rail_xfer_infos[0].offset == 0);
		CHECK(sch->rail_xfer_infos[0].msg_size % 128 == 0);
		CHECK(sch->rail_xfer_infos[1].offset == sch->rail_xfer_infos[0].msg_size);
		CHECK(sch->rail_xfer_infos[0].msg_size + sch->rail_xfer_infos[1].msg_size == size);
		CHECK(s.sched_bytes[0] + s.sched_bytes[1] == size);
		s.release_schedule(sch);
	}

	/* Null or failing query: round robin and a single warning */
	{
		saved_logger = ofi_log_function;
		ofi_log_function = counting_logger;
		warn_count = 0;
		nccl_net_ofi_inflight_scheduler f(2, 0, failing_query);
		nccl_net_ofi_inflight_scheduler n(2, 0, nullptr);
		int bad = 0;
		for (int i = 0; i < 6; i++) {
			bad += first_rail(&f, 16) != i % 2;
			bad += first_rail(&n, 16) != i % 2;
		}
		/* Zero-byte messages leave the round-robin counter unchanged here too */
		unsigned int rr = f.rr_counter;
		bad += first_rail(&f, 0) != static_cast<int>(rr);
		bad += f.rr_counter != rr;
		ofi_log_function = saved_logger;
		CHECK(bad == 0);
		CHECK(warn_count == 1);
	}

	/* Default query without a profiler plugin: no data, round robin */
	{
		nccl_net_ofi_inflight_scheduler s(2, 0);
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
		ret = test_inflight_scheduler();
	}

	/** Success!? **/
	return ret;
}
