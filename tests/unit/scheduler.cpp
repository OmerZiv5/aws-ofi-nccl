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

	/* No counters: round robin and a single warning per scheduler */
	{
		/* A profiler was requested, so the missing data is a warning */
		setenv("OFI_PROFILER_PLUGIN", "/nonexistent/profiler.so", 1);
		saved_logger = ofi_log_function;
		ofi_log_function = counting_logger;
		warn_count = 0;
		nccl_net_ofi_inflight_requests_scheduler f(2, nullptr);
		nccl_net_ofi_inflight_requests_scheduler n(2, nullptr);
		int bad = 0;
		for (int i = 0; i < 6; i++) {
			bad += first_rail(&f, 16) != i % 2;
			bad += first_rail(&n, 16) != i % 2;
		}
		/* Without data a zero-byte message moves round robin like any other */
		unsigned int rr = f.rr_counter;
		bad += first_rail(&f, 0) != static_cast<int>(rr);
		bad += f.rr_counter != (rr + 1) % 2;
		ofi_log_function = saved_logger;
		CHECK(bad == 0);
		CHECK(warn_count == 2);
	}

	/* No profiler requested: the same fallback logs once at INFO, never WARN */
	{
		unsetenv("OFI_PROFILER_PLUGIN");
		saved_logger = ofi_log_function;
		ofi_log_function = counting_logger;
		warn_count = info_count = 0;
		nccl_net_ofi_inflight_requests_scheduler f(2, nullptr);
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
		nccl_net_ofi_inflight_requests_scheduler s(n, nullptr);
		for (int i = 0; i < 4 * n; i++) {
			CHECK(pick_n(&s, 0, n) == i % n);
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
