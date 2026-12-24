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
	/* Cost = inflight bytes + 16 KiB per inflight request; the lowest cost wins */

	/* Bytes win: 1 x 1 MiB (1 MiB + 16 KiB) loses to 10 x 1 KiB (10 KiB + 160 KiB) */
	for (int a = 0; a < 2; a++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[a].count = 1;
		fake[a].bytes = 1 << 20;
		fake[1 - a].count = 10;
		fake[1 - a].bytes = 10 * 1024;
		for (int i = 0; i < 4; i++) {
			CHECK(first_rail(&s, 16) == 1 - a);
		}
	}
	NCCL_OFI_INFO(NCCL_INIT, "cost: 10 x 1 KiB beats 1 x 1 MiB");

	/* Requests win: 4 x 64 B (256 B + 64 KiB) loses to 1 x 32 KiB (32 KiB + 16 KiB) */
	for (int a = 0; a < 2; a++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[a].count = 4;
		fake[a].bytes = 4 * 64;
		fake[1 - a].count = 1;
		fake[1 - a].bytes = 32 * 1024;
		for (int i = 0; i < 4; i++) {
			CHECK(first_rail(&s, 16) == 1 - a);
		}
	}
	NCCL_OFI_INFO(NCCL_INIT, "cost: 1 x 32 KiB beats 4 x 64 B");

	/* Equal costs from different (bytes, requests) splits: round robin over them */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[0].bytes = 16 * 1024; /* 16 KiB, no request */
		fake[1].count = 1;         /* no byte, one request */
		for (int i = 0; i < 6; i++) {
			CHECK(first_rail(&s, 16) == i % 2);
		}

		/* 4 rails: rails 0, 1 and 2 cost 32 KiB, rail 3 costs 48 KiB */
		nccl_net_ofi_inflight_requests_scheduler s4(4, fake);
		fake[0].bytes = 32 * 1024;
		fake[0].count = 0;
		fake[1].bytes = 16 * 1024;
		fake[1].count = 1;
		fake[2].bytes = 0;
		fake[2].count = 2;
		fake[3].bytes = 16 * 1024;
		fake[3].count = 2;
		for (int i = 0; i < 9; i++) {
			CHECK(pick_n(&s4, 16, 4) == i % 3);
		}
		NCCL_OFI_INFO(NCCL_INIT, "cost: equal costs from different splits rotate");
	}

	/*
	 * Equal sizes on 2 rails, sent in pairs that both complete before the next
	 * pair: the picks follow round robin (0,1,0,1,...). Moving the position only
	 * on ties gave 0,1,1,0,0,1,1,0.
	 */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		const size_t size = 4096;
		for (int i = 0; i < 8; i++) {
			int rail = first_rail(&s, size);
			CHECK(rail == i % 2);
			nccl_ofi_inflight_add(&fake[rail], size);
			if (i % 2) {
				nccl_ofi_inflight_sub(&fake[0], size);
				nccl_ofi_inflight_sub(&fake[1], size);
			}
		}
		CHECK(fake[0].count == 0 && fake[1].count == 0);
		NCCL_OFI_INFO(NCCL_INIT, "rr: equal-size pairs on 2 rails go 0,1,0,1,...");
	}

	/* A full tie rotates over all rails (2 and 4 rails) */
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

	/* A zero-byte message follows the rule and moves round robin like any other */
	{
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		for (int i = 0; i < 6; i++) {
			nccl_net_ofi_schedule_t *sch = s.get_schedule(0, 2);
			CHECK(sch && sch->num_xfer_infos == 1 &&
			      sch->rail_xfer_infos[0].msg_size == 0);
			/* Full tie: the round-robin rail */
			CHECK(sch->rail_xfer_infos[0].rail_id == i % 2);
			s.release_schedule(sch);
			CHECK(s.rr_counter == static_cast<unsigned int>((i + 1) % 2));
		}
		/* The lower cost still wins for a zero-byte message, and the position moves */
		fake[1].count = 1;
		CHECK(first_rail(&s, 0) == 0);
		CHECK(s.rr_counter == 1);
		NCCL_OFI_INFO(NCCL_INIT, "rr: zero-byte messages move the position");
	}

	/* Large message: two aligned stripes, first on the rail with the lower cost */
	for (int loaded = 0; loaded < 2; loaded++) {
		fake_reset();
		nccl_net_ofi_inflight_requests_scheduler s(2, fake);
		fake[loaded].count = 1;
		fake[loaded].bytes = 16;
		fake[1 - loaded].bytes = 4096; /* 4 KiB < 16 B + 16 KiB */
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

/* ---- full stripe layout ---- */

static inline int verify_xfer_info(nccl_net_ofi_xfer_info_t *xfer,
				   nccl_net_ofi_xfer_info_t *ref_xfer, int xfer_id)
{
	int ret = ref_xfer->rail_id != xfer->rail_id
		|| ref_xfer->offset != xfer->offset
		|| ref_xfer->msg_size != xfer->msg_size;

	if (ret) {
		NCCL_OFI_WARN("Expected rail_xfer_infos[%i] ={rail_id = %i, offset = %zu, "
			      "msg_size = %zu}, but got {rail_id = %i, offset = %zu, "
			      "msg_size = %zu}",
			      xfer_id, ref_xfer->rail_id, ref_xfer->offset, ref_xfer->msg_size,
			      xfer->rail_id, xfer->offset, xfer->msg_size);
	}
	return ret;
}

static inline int verify_schedule(nccl_net_ofi_schedule_t *schedule,
				  nccl_net_ofi_schedule_t *ref_schedule)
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
	*schedule = (nccl_net_ofi_schedule_t *)malloc(sizeof(nccl_net_ofi_schedule_t) +
		num_xfer_infos * sizeof(nccl_net_ofi_xfer_info_t));

	if (!(*schedule)) {
		NCCL_OFI_WARN("Could not allocate schedule");
		return -ENOMEM;
	}
	(*schedule)->num_xfer_infos = num_xfer_infos;

	return 0;
}

static inline int set_ref_schedule(nccl_net_ofi_schedule_t *schedule, size_t index, int rail_id,
				   size_t offset, size_t msg_size)
{
	if (index >= schedule->num_xfer_infos) {
		NCCL_OFI_WARN("Index out of bounds");
		return -EINVAL;
	}

	schedule->rail_xfer_infos[index].rail_id = rail_id;
	schedule->rail_xfer_infos[index].offset = offset;
	schedule->rail_xfer_infos[index].msg_size = msg_size;

	return 0;
}

#define LAYOUT_MAX_RAILS 8
#define LAYOUT_ALIGN 128
#define LAYOUT_MIN_STRIPE_SIZE 4096

/*
 * Schedule `size' bytes on `num_rails' rails and check the whole layout:
 * `num_stripes' stripes, stripe 0 on `first_rail', the others on the next
 * rails in order, equal stripes aligned to 128 B, the last stripe takes the
 * remainder and the offsets are contiguous.
 */
static int verify_layout(nccl_net_ofi_scheduler *s, size_t size, int num_rails,
			 int num_stripes, int first_rail)
{
	nccl_net_ofi_schedule_t *ref = NULL;
	CHECK(create_ref_schedule(&ref, num_stripes) == 0);

	size_t stripe = NCCL_OFI_DIV_CEIL(NCCL_OFI_DIV_CEIL(size, num_stripes), LAYOUT_ALIGN) *
		LAYOUT_ALIGN;
	size_t last = size - (num_stripes - 1) * stripe;
	if (last > stripe) {
		NCCL_OFI_WARN("Bad reference layout for size %zu on %d stripes", size, num_stripes);
		free(ref);
		return 1;
	}
	for (int i = 0; i < num_stripes; i++) {
		set_ref_schedule(ref, i, (first_rail + i) % num_rails, i * stripe,
				 i == num_stripes - 1 ? last : stripe);
	}

	nccl_net_ofi_schedule_t *sch = s->get_schedule(size, num_rails);
	int ret = verify_schedule(sch, ref);
	if (ret) {
		NCCL_OFI_WARN("Layout check failed: size %zu num_rails %d", size, num_rails);
	}
	if (sch) {
		s->release_schedule(sch);
	}
	free(ref);
	return ret;
}

/* Sizes grouped by NCCL_OFI_DIV_CEIL(size, min_stripe_size), capped at 5 (large) */
#define LAYOUT_NUM_GROUPS 5
#define LAYOUT_SIZES_PER_GROUP 7

static int test_inflight_requests_layout()
{
	const size_t align = LAYOUT_ALIGN;
	const size_t m = LAYOUT_MIN_STRIPE_SIZE;

	/* Same sizes as the threshold scheduler test on master, plus 1 B and large sizes */
	const size_t sizes[LAYOUT_NUM_GROUPS][LAYOUT_SIZES_PER_GROUP] = {
		{0, 1, (m / 2) + align - 1, (m / 2) + align, (m / 2) + align + 1, m - 1, m},
		{m + 1, m + align - 1, m + align, m + align + 1, (2 * m) - 1, 2 * m, 2 * m},
		{(2 * m) + 1, (2 * m) + align - 1, (2 * m) + align, (2 * m) + align + 1,
		 (3 * m) - 1, 3 * m, 3 * m},
		{(3 * m) + 1, (3 * m) + align - 1, (3 * m) + align, (3 * m) + align + 1,
		 (4 * m) - 1, 4 * m, 4 * m},
		{(8 * m) + 1, (8 * m) + align - 1, (8 * m) + align, (8 * m) + align + 1,
		 1000001, 1 << 20, (1 << 20) + 1},
	};

	/*
	 * Expected stripes per size group: k = min(group, num_rails), lowered
	 * to the largest divisor of num_rails in (1, k], or kept when there is
	 * none (calc_num_stripes(), as on master). Large sizes (more than
	 * LAYOUT_MAX_RAILS * m) use all rails.
	 */
	const int rails[] = {1, 2, 3, 4, 6, 8};
	const int stripes[][LAYOUT_NUM_GROUPS] = {
		{1, 1, 1, 1, 1}, /* 1 rail */
		{1, 2, 2, 2, 2}, /* 2 rails */
		{1, 2, 3, 3, 3}, /* 3 rails: 2 does not divide 3, no divisor, kept */
		{1, 2, 2, 4, 4}, /* 4 rails: 3 stripes rounds down to 2 */
		{1, 2, 3, 3, 6}, /* 6 rails: 4 stripes rounds down to 3 */
		{1, 2, 2, 4, 8}, /* 8 rails */
	};

	CHECK(ofi_nccl_min_stripe_size() == LAYOUT_MIN_STRIPE_SIZE);

	for (size_t r = 0; r < sizeof(rails) / sizeof(rails[0]); r++) {
		const int n = rails[r];

		/* All counters zero: every rail is tied, so the pick is round robin. The
		 * position moves by the number of stripes on every message, 0 B included. */
		{
			nccl_ofi_inflight_counter zero[LAYOUT_MAX_RAILS] = {};
			nccl_net_ofi_inflight_requests_scheduler s(n, zero);
			int rr = 0;
			for (int g = 0; g < LAYOUT_NUM_GROUPS; g++) {
				for (int i = 0; i < LAYOUT_SIZES_PER_GROUP; i++) {
					size_t size = sizes[g][i];
					int k = stripes[r][g];
					CHECK(verify_layout(&s, size, n, k, rr) == 0);
					rr = (rr + k) % n;
					CHECK(s.rr_counter == static_cast<unsigned int>(rr));
				}
			}
		}

		/* One rail with a lower cost than all others: it takes stripe 0 and the
		 * position moves on from it by the number of stripes */
		for (int free_rail = 0; free_rail < n; free_rail++) {
			nccl_ofi_inflight_counter load[LAYOUT_MAX_RAILS] = {};
			for (int i = 0; i < n; i++) {
				load[i].count = (i == free_rail) ? 0 : 1;
				load[i].bytes = 64;
			}
			nccl_net_ofi_inflight_requests_scheduler s(n, load);
			for (int g = 0; g < LAYOUT_NUM_GROUPS; g++) {
				for (int i = 0; i < LAYOUT_SIZES_PER_GROUP; i++) {
					size_t size = sizes[g][i];
					int k = stripes[r][g];
					CHECK(verify_layout(&s, size, n, k, free_rail) == 0);
					CHECK(s.rr_counter ==
					      static_cast<unsigned int>((free_rail + k) % n));
				}
			}
		}

		NCCL_OFI_INFO(NCCL_INIT, "layout: %d rails, %d schedules checked", n,
			      (n + 1) * LAYOUT_NUM_GROUPS * LAYOUT_SIZES_PER_GROUP);
	}

	/* A tied 2-stripe message on 4 rails moves the position by 2 */
	{
		nccl_ofi_inflight_counter zero[LAYOUT_MAX_RAILS] = {};
		nccl_net_ofi_inflight_requests_scheduler s(4, zero);
		CHECK(verify_layout(&s, m + 1, 4, 2, 0) == 0);
		CHECK(s.rr_counter == 2);
		CHECK(verify_layout(&s, 16, 4, 1, 2) == 0);
		CHECK(s.rr_counter == 3);
		/* 2 stripes from rail 3 wrap to rail 0 */
		CHECK(verify_layout(&s, 2 * m, 4, 2, 3) == 0);
		CHECK(s.rr_counter == 1);
		NCCL_OFI_INFO(NCCL_INIT, "layout: tied 2-stripe message moves rr by 2");
	}

	return 0;
}

int main(int argc, char *argv[])
{
	int ret = 0;

	unit_test_init();

	/* The parameter can only be set before its first read */
	if (ofi_nccl_min_stripe_size.set(LAYOUT_MIN_STRIPE_SIZE) != 0) {
		NCCL_OFI_WARN("Could not set OFI_NCCL_MIN_STRIPE_SIZE");
		return 1;
	}

	ret = test_inflight_requests_scheduler();
	if (ret == 0) {
		ret = test_inflight_requests_layout();
	}

	/** Success!? **/
	return ret;
}
