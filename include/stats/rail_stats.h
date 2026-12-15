/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_STATS_RAIL_STATS_H_
#define NCCL_OFI_STATS_RAIL_STATS_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

/**
 * @brief Per-rail posted/completed byte counters, split by traffic class.
 *
 * Inflight bytes of a class = posted - completed.  Counters only grow
 * (monotonic), so a sampler can take differences at any time.
 *
 * Data path users call post() / complete() on a slot obtained from
 * slot().  Both are a single relaxed atomic add.  The data path never
 * takes a lock.
 */
enum rail_stats_class : unsigned { RAIL_STATS_CTRL = 0, RAIL_STATS_DATA = 1 };

struct alignas(64) rail_stats_slot {
	std::atomic<uint64_t> posted[2];
	std::atomic<uint64_t> completed[2];

	void post(rail_stats_class cls, uint64_t bytes)
	{
		posted[cls].fetch_add(bytes, std::memory_order_relaxed);
	}
	void complete(rail_stats_class cls, uint64_t bytes)
	{
		completed[cls].fetch_add(bytes, std::memory_order_release);
	}
};

class rail_stats_registry {
public:
	static constexpr size_t MAX_DEVS = 128;
	static constexpr size_t MAX_RAILS = 4;

	/**
	 * @brief Name a (plugin device, rail) slot after its NIC.
	 *        Control path only.  Several slots may share a NIC name and rail
	 *        id; their counters are summed in the output.
	 */
	void register_rail(int dev_id, uint16_t rail_id, const std::string &nic_name);

	/** @brief Slot for a (plugin device, rail), or nullptr when out of range. */
	rail_stats_slot *slot(int dev_id, uint16_t rail_id)
	{
		if (dev_id < 0 || static_cast<size_t>(dev_id) >= MAX_DEVS || rail_id >= MAX_RAILS) {
			return nullptr;
		}
		return &slots[dev_id][rail_id];
	}

	/**
	 * @brief Append one CSV row per distinct (NIC name, rail id) to @p out.
	 *        Takes only the registration mutex, never a data path lock.
	 */
	void append_csv_rows(uint64_t t_ns, std::string &out) const;

	static const char *csv_header()
	{
		return "t_ns,dev,rail,ctrl_posted,ctrl_completed,data_posted,data_completed\n";
	}

private:
	rail_stats_slot slots[MAX_DEVS][MAX_RAILS] = {};
	std::string names[MAX_DEVS][MAX_RAILS];
	bool registered[MAX_DEVS][MAX_RAILS] = {};
	mutable std::mutex mutex;
};

/**
 * @brief Thread that appends registry rows to a CSV file every period.
 */
class rail_stats_sampler {
public:
	/** @brief Open @p path and start sampling. Throws std::runtime_error on failure. */
	rail_stats_sampler(const rail_stats_registry &registry_arg, const std::string &path,
			   uint64_t period_us_arg);
	/** @brief Writes a final sample, flushes and joins the thread. */
	~rail_stats_sampler();

	rail_stats_sampler(const rail_stats_sampler &) = delete;
	rail_stats_sampler &operator=(const rail_stats_sampler &) = delete;

	static constexpr uint64_t MIN_PERIOD_US = 100;

	static uint64_t monotonic_ns();

private:
	void run();

	const rail_stats_registry &registry;
	std::ofstream out;
	uint64_t period_us;
	bool stop = false;
	std::mutex stop_mutex;
	std::condition_variable stop_cv;
	std::thread thread;
};

/* Process-wide instance used by the RDMA protocol. */
rail_stats_registry &rail_stats_global();

/**
 * @brief Start the global sampler writing to <prefix>.<host>.<pid>.csv.
 *        Idempotent; no-op for an empty prefix.  The counters themselves are
 *        always on (the rail scheduler reads them); the sampler only
 *        writes them out.
 */
void rail_stats_start(const std::string &prefix, uint64_t period_us);
/** @brief Stop the global sampler (final sample + flush). Idempotent. */
void rail_stats_stop();

/** @brief <prefix>.<hostname>.<pid>.csv */
std::string rail_stats_file_name(const std::string &prefix);

#endif /* NCCL_OFI_STATS_RAIL_STATS_H_ */
