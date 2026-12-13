/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <chrono>
#include <ctime>
#include <map>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <utility>

#include "stats/rail_stats.h"

bool rail_stats_enabled = false;

static std::unique_ptr<rail_stats_sampler> global_sampler;
static std::mutex global_sampler_mutex;

rail_stats_registry &rail_stats_global()
{
	static rail_stats_registry registry;
	return registry;
}

void rail_stats_registry::register_rail(int dev_id, uint16_t rail_id, const std::string &nic_name)
{
	if (slot(dev_id, rail_id) == nullptr) {
		return;
	}
	std::lock_guard<std::mutex> lock(mutex);
	names[dev_id][rail_id] = nic_name;
	registered[dev_id][rail_id] = true;
}

void rail_stats_registry::append_csv_rows(uint64_t t_ns, std::string &out) const
{
	struct sums {
		uint64_t v[4] = {};
	};
	std::map<std::pair<std::string, int>, sums> rows;

	std::lock_guard<std::mutex> lock(mutex);
	for (size_t d = 0; d < MAX_DEVS; d++) {
		for (size_t r = 0; r < MAX_RAILS; r++) {
			if (!registered[d][r]) {
				continue;
			}
			const rail_stats_slot &s = slots[d][r];
			/* Read completed before posted (acquire): a completion seen
			 * here had its post counted earlier, so posted >= completed. */
			uint64_t cc = s.completed[RAIL_STATS_CTRL].load(std::memory_order_acquire);
			uint64_t dc = s.completed[RAIL_STATS_DATA].load(std::memory_order_acquire);
			uint64_t cp = s.posted[RAIL_STATS_CTRL].load(std::memory_order_relaxed);
			uint64_t dp = s.posted[RAIL_STATS_DATA].load(std::memory_order_relaxed);
			sums &a = rows[std::make_pair(names[d][r], static_cast<int>(r))];
			a.v[0] += cp;
			a.v[1] += cc;
			a.v[2] += dp;
			a.v[3] += dc;
		}
	}

	for (const auto &row : rows) {
		out += std::to_string(t_ns);
		out += ',';
		out += row.first.first;
		out += ',';
		out += std::to_string(row.first.second);
		for (int i = 0; i < 4; i++) {
			out += ',';
			out += std::to_string(row.second.v[i]);
		}
		out += '\n';
	}
}

uint64_t rail_stats_sampler::monotonic_ns()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

rail_stats_sampler::rail_stats_sampler(const rail_stats_registry &registry_arg,
				       const std::string &path, uint64_t period_us_arg)
	: registry(registry_arg),
	  out(path.c_str(), std::ios::out | std::ios::trunc),
	  period_us(period_us_arg < MIN_PERIOD_US ? MIN_PERIOD_US : period_us_arg)
{
	if (!out) {
		throw std::runtime_error("rail stats: cannot open " + path);
	}
	out << rail_stats_registry::csv_header();
	out.flush();
	thread = std::thread(&rail_stats_sampler::run, this);
}

rail_stats_sampler::~rail_stats_sampler()
{
	{
		std::lock_guard<std::mutex> lock(stop_mutex);
		stop = true;
	}
	stop_cv.notify_all();
	thread.join();
}

void rail_stats_sampler::run()
{
	std::string buf;
	auto last_flush = std::chrono::steady_clock::now();
	std::unique_lock<std::mutex> lock(stop_mutex);

	while (!stop) {
		stop_cv.wait_for(lock, std::chrono::microseconds(period_us),
				 [this] { return stop; });
		/* One more sample is taken when stop is seen, so the file ends at teardown. */
		buf.clear();
		registry.append_csv_rows(monotonic_ns(), buf);
		out << buf;
		auto now = std::chrono::steady_clock::now();
		if (stop || now - last_flush >= std::chrono::seconds(1)) {
			out.flush();
			last_flush = now;
		}
	}
	out.flush();
}

std::string rail_stats_file_name(const std::string &prefix)
{
	char host[256] = "unknown";
	gethostname(host, sizeof(host) - 1);
	host[sizeof(host) - 1] = '\0';
	return prefix + "." + host + "." + std::to_string(getpid()) + ".csv";
}

void rail_stats_start(const std::string &prefix, uint64_t period_us)
{
	std::lock_guard<std::mutex> lock(global_sampler_mutex);
	if (global_sampler || prefix.empty()) {
		return;
	}
	global_sampler.reset(new rail_stats_sampler(rail_stats_global(),
						    rail_stats_file_name(prefix), period_us));
	rail_stats_enabled = true;
}

void rail_stats_stop()
{
	std::lock_guard<std::mutex> lock(global_sampler_mutex);
	/* rail_stats_enabled stays true so late completions still balance the counters. */
	global_sampler.reset();
}
