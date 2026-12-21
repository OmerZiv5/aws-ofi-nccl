/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <mutex>
#include <thread>
#include <vector>

#include "unit_test.h"
#include "nccl_ofi_assert.h"
#include "nccl_ofi_inflight.h"

static const uint32_t num_rails = 4;
static const size_t num_threads = 8;
static const size_t num_iters = 10000;

/* Stand-in for an endpoint: its counters and the lock that protects them */
struct fake_ep {
	std::mutex ep_lock;
	nccl_ofi_inflight_counter counters[num_rails] = {};
};

static void check(const nccl_ofi_inflight_counter &c, uint64_t bytes, uint64_t count)
{
	assert_always(c.bytes == bytes);
	assert_always(c.count == count);
}

/* A thread of an endpoint: counters are only touched with ep_lock held */
static void add_sub_task(fake_ep *ep, uint16_t rail_id)
{
	for (size_t i = 0; i < num_iters; i++) {
		std::lock_guard<std::mutex> lock(ep->ep_lock);
		nccl_ofi_inflight_add(&ep->counters[rail_id], 100);
		nccl_ofi_inflight_add(&ep->counters[rail_id], 20);
		nccl_ofi_inflight_sub(&ep->counters[rail_id], 100);
	}
}

static void single_thread_test()
{
	fake_ep ep;

	for (uint16_t r = 0; r < num_rails; r++) {
		check(ep.counters[r], 0, 0);
	}

	nccl_ofi_inflight_add(&ep.counters[2], 4096);
	nccl_ofi_inflight_add(&ep.counters[2], 8192);
	check(ep.counters[2], 12288, 2);
	/* Other rails are not touched */
	check(ep.counters[0], 0, 0);
	check(ep.counters[1], 0, 0);
	check(ep.counters[3], 0, 0);

	nccl_ofi_inflight_sub(&ep.counters[2], 4096);
	check(ep.counters[2], 8192, 1);
	nccl_ofi_inflight_sub(&ep.counters[2], 8192);
	check(ep.counters[2], 0, 0);
}

/* Threads sharing an endpoint serialize on its lock; endpoints are independent */
static void multi_thread_test()
{
	fake_ep ep_a;
	fake_ep ep_b;

	std::vector<std::thread> threads;
	for (size_t i = 0; i < num_threads; i++) {
		if (i % 2 == 0) {
			threads.emplace_back(add_sub_task, &ep_a, 0);
		} else {
			threads.emplace_back(add_sub_task, &ep_b, 3);
		}
	}
	for (auto &t : threads) {
		t.join();
	}

	/* Each iteration leaves 20 bytes and one request inflight */
	const uint64_t expected = (num_threads / 2) * num_iters;
	check(ep_a.counters[0], expected * 20, expected);
	check(ep_b.counters[3], expected * 20, expected);
	check(ep_a.counters[3], 0, 0);
	check(ep_b.counters[0], 0, 0);
}

int main(int argc, char *argv[])
{
	unit_test_init();

	single_thread_test();
	multi_thread_test();

	return 0;
}
