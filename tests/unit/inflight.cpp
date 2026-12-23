/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include "unit_test.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_inflight.h"

static const uint32_t num_rails = 4;

static void check(const nccl_ofi_inflight_counter &c, uint64_t bytes, uint64_t count)
{
	assert_always(c.bytes == bytes);
	assert_always(c.count == count);
}

int main(int argc, char *argv[])
{
	unit_test_init();

	nccl_ofi_inflight_counter counters[num_rails] = {};

	nccl_ofi_inflight_add(&counters[2], 4096);
	nccl_ofi_inflight_add(&counters[2], 8192);
	check(counters[2], 12288, 2);
	/* Other rails are not touched */
	check(counters[0], 0, 0);
	check(counters[1], 0, 0);
	check(counters[3], 0, 0);

	nccl_ofi_inflight_sub(&counters[2], 4096);
	check(counters[2], 8192, 1);
	nccl_ofi_inflight_sub(&counters[2], 8192);
	check(counters[2], 0, 0);

	return 0;
}
