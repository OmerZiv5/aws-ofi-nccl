/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <thread>
#include <vector>

#include "unit_test.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_inflight.h"

static const uint32_t num_devices = 2;
static const uint32_t num_rails = 4;
static const size_t num_threads = 8;
static const size_t num_iters = 10000;

static void query_check(int dev_id, uint16_t rail_id, uint64_t bytes, uint64_t count)
{
	uint64_t b = 0, c = 0;
	assert_always(nccl_ofi_inflight_query(dev_id, rail_id, &b, &c));
	assert_always(b == bytes);
	assert_always(c == count);
}

static void add_sub_task(int dev_id, uint16_t rail_id)
{
	for (size_t i = 0; i < num_iters; i++) {
		nccl_ofi_inflight_add(dev_id, rail_id, 100);
		nccl_ofi_inflight_add(dev_id, rail_id, 20);
		nccl_ofi_inflight_sub(dev_id, rail_id, 100);
	}
}

static void single_thread_test()
{
	uint64_t b = 0, c = 0;

	/* Not enabled: no data, add and sub do nothing */
	assert_always(!nccl_ofi_inflight_query(0, 0, &b, &c));
	nccl_ofi_inflight_add(0, 0, 1);
	nccl_ofi_inflight_sub(0, 0, 1);

	assert_always(nccl_ofi_inflight_alloc(num_devices, num_rails) == 0);
	for (uint32_t d = 0; d < num_devices; d++) {
		for (uint16_t r = 0; r < num_rails; r++) {
			query_check(d, r, 0, 0);
		}
	}

	nccl_ofi_inflight_add(1, 2, 4096);
	nccl_ofi_inflight_add(1, 2, 8192);
	query_check(1, 2, 12288, 2);
	/* Other rails and devices are not touched */
	query_check(0, 2, 0, 0);
	query_check(1, 1, 0, 0);
	query_check(1, 3, 0, 0);

	nccl_ofi_inflight_sub(1, 2, 4096);
	query_check(1, 2, 8192, 1);
	nccl_ofi_inflight_sub(1, 2, 8192);
	query_check(1, 2, 0, 0);

	/* Out of range */
	assert_always(!nccl_ofi_inflight_query(num_devices, 0, &b, &c));
	assert_always(!nccl_ofi_inflight_query(0, num_rails, &b, &c));
	assert_always(!nccl_ofi_inflight_query(-1, 0, &b, &c));

	nccl_ofi_inflight_fini();
	assert_always(!nccl_ofi_inflight_query(1, 2, &b, &c));
}

static void multi_thread_test()
{
	assert_always(nccl_ofi_inflight_alloc(num_devices, num_rails) == 0);

	/* Half of the threads share rail (0, 0), the others rail (1, 3) */
	std::vector<std::thread> threads;
	for (size_t i = 0; i < num_threads; i++) {
		if (i % 2 == 0) {
			threads.emplace_back(add_sub_task, 0, 0);
		} else {
			threads.emplace_back(add_sub_task, 1, 3);
		}
	}
	for (auto &t : threads) {
		t.join();
	}

	/* Each iteration leaves 20 bytes and one request inflight */
	const uint64_t expected = (num_threads / 2) * num_iters;
	query_check(0, 0, expected * 20, expected);
	query_check(1, 3, expected * 20, expected);
	query_check(0, 1, 0, 0);

	nccl_ofi_inflight_fini();
}

int main(int argc, char *argv[])
{
	unit_test_init();

	single_thread_test();
	multi_thread_test();

	return 0;
}
