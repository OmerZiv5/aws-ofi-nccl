/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "unit_test.h"
#include "stats/rail_stats.h"

#define CHECK(x)								\
	if (!(x)) {								\
		fprintf(stderr, "Failure: %s (line %d)\n", #x, __LINE__);	\
		exit(1);							\
	}

static std::vector<std::string> split(const std::string &s, char sep)
{
	std::vector<std::string> v;
	std::stringstream ss(s);
	std::string item;
	while (std::getline(ss, item, sep)) {
		v.push_back(item);
	}
	return v;
}

static void test_rows_and_summing()
{
	rail_stats_registry reg;
	CHECK(reg.slot(-1, 0) == nullptr);
	CHECK(reg.slot(0, rail_stats_registry::MAX_RAILS) == nullptr);
	CHECK(reg.slot(rail_stats_registry::MAX_DEVS, 0) == nullptr);

	reg.register_rail(0, 0, "rdmap85s0");
	reg.register_rail(0, 1, "rdmap86s0");
	/* A second plugin device on the same NIC and rail id is summed, not duplicated */
	reg.register_rail(1, 0, "rdmap85s0");

	reg.slot(0, 0)->post(RAIL_STATS_CTRL, 64);
	reg.slot(0, 0)->post(RAIL_STATS_DATA, 1000);
	reg.slot(0, 0)->complete(RAIL_STATS_DATA, 400);
	reg.slot(1, 0)->post(RAIL_STATS_DATA, 24);
	reg.slot(0, 1)->post(RAIL_STATS_CTRL, 8);
	reg.slot(0, 1)->complete(RAIL_STATS_CTRL, 8);

	std::string out;
	reg.append_csv_rows(42, out);
	std::vector<std::string> lines = split(out, '\n');
	CHECK(lines.size() == 2);
	CHECK(lines[0] == "42,rdmap85s0,0,64,0,1024,400");
	CHECK(lines[1] == "42,rdmap86s0,1,8,8,0,0");
}

static void test_concurrent_counts()
{
	rail_stats_registry reg;
	reg.register_rail(0, 0, "rdmap1s0");
	rail_stats_slot *s = reg.slot(0, 0);

	std::vector<std::thread> threads;
	for (int t = 0; t < 4; t++) {
		threads.emplace_back([s] {
			for (int i = 0; i < 10000; i++) {
				s->post(RAIL_STATS_DATA, 3);
				s->complete(RAIL_STATS_DATA, 3);
			}
		});
	}
	for (auto &t : threads) {
		t.join();
	}
	CHECK(s->posted[RAIL_STATS_DATA].load() == 120000);
	CHECK(s->completed[RAIL_STATS_DATA].load() == 120000);
}

static void test_sampler_file()
{
	rail_stats_registry reg;
	reg.register_rail(0, 0, "rdmap110s0");
	reg.slot(0, 0)->post(RAIL_STATS_DATA, 100);

	std::string path = rail_stats_file_name("/tmp/rail_stats_unit_test");
	CHECK(path.find(std::to_string(getpid())) != std::string::npos);
	{
		/* Period below the minimum is raised to the minimum */
		rail_stats_sampler sampler(reg, path, 1);
		usleep(20000);
	}

	std::ifstream in(path.c_str());
	std::string line;
	CHECK(std::getline(in, line));
	CHECK(line + "\n" == rail_stats_registry::csv_header());
	int rows = 0;
	uint64_t prev = 0;
	while (std::getline(in, line)) {
		std::vector<std::string> f = split(line, ',');
		CHECK(f.size() == 7);
		CHECK(f[1] == "rdmap110s0");
		CHECK(f[5] == "100");
		uint64_t t = strtoull(f[0].c_str(), NULL, 10);
		CHECK(t >= prev);
		prev = t;
		rows++;
	}
	/* At least the final sample at teardown; at most one per 100us */
	CHECK(rows >= 1);
	CHECK(rows <= 20000 / 100 + 2);
	unlink(path.c_str());

	/* Unwritable path throws */
	bool threw = false;
	try {
		rail_stats_sampler bad(reg, "/nonexistent-dir/x.csv", 1000);
	} catch (const std::exception &) {
		threw = true;
	}
	CHECK(threw);
}

int main(int argc, char *argv[])
{
	unit_test_init();
	test_rows_and_summing();
	test_concurrent_counts();
	test_sampler_file();
	printf("Test completed successfully\n");
	return 0;
}
