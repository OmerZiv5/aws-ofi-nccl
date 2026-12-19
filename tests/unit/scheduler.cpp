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

	ret = test_inflight_requests_scheduler();

	/** Success!? **/
	return ret;
}
