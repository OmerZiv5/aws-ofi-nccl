/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/*
 * Minimal aws-ofi-nccl profiler plugin (nccl_ofi_profiler_v1).
 *
 * It records nothing.  Its only purpose is to make the profiler interface
 * initialize successfully, because the plugin allocates its per-rail inflight
 * byte/request arrays (read by nccl_ofi_prof_query_inflights() and the
 * inflight-requests scheduler) only after a profiler plugin's init() returned 0.
 * The inflight counters do not depend on the event mask, so it asks for no
 * event categories.
 *
 * Load it with OFI_PROFILER_PLUGIN=/path/to/libaws-ofi-nccl-profiler-stub.so.
 *
 * Optional CSV sampler: with OFI_INFLIGHT_STUB_CSV=<prefix> a thread reads
 * nccl_ofi_prof_query_inflights() for every (device, rail) each
 * OFI_INFLIGHT_STUB_PERIOD_US microseconds (default 1000, minimum 100) and
 * writes <prefix>.<hostname>.<pid>.csv with rows
 * t_ns,dev,rail,inflight_bytes,inflight_requests.
 */

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "tracing_impl/nccl_ofi_profiler_v1.h"

/* Rank of this process from the launcher's environment (0 if unknown) */
static uint32_t stub_rank()
{
	const char *vars[] = { "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "SLURM_PROCID" };
	for (const char *var : vars) {
		const char *val = getenv(var);
		if (val != nullptr && *val != '\0') {
			return static_cast<uint32_t>(strtoul(val, nullptr, 10));
		}
	}
	return 0;
}

/* ---- CSV sampler ---- */

typedef bool (*query_fn_t)(int dev_id,
			   uint16_t rail_id,
			   uint64_t *inflight_bytes,
			   uint64_t *inflight_count);

/* C++ name of nccl_ofi_prof_query_inflights(int, uint16_t, uint64_t *, uint64_t *) */
static const char query_sym[] = "_Z29nccl_ofi_prof_query_inflightsitPmS_";

static std::atomic<bool> sampler_stop(false);
/* Heap-held and never deleted: a joinable static std::thread would call
 * std::terminate() at exit if term() is never called */
static std::thread *sampler_thread = nullptr;
static std::atomic<bool> sampler_running(false);

/* NIC name of each (device, rail), filled by for_each_device_rail() in init() */
static std::vector<std::string> rail_names;
static uint32_t name_dev = 0;
static uint32_t name_rails = 0;

static void on_rail(int rail_id, const char *device_name)
{
	if (rail_id >= 0 && static_cast<uint32_t>(rail_id) < name_rails && device_name != nullptr) {
		rail_names[name_dev * name_rails + rail_id] = device_name;
	}
}

static void stub_warn(const char *msg, const char *arg)
{
	fprintf(stderr, "[inflight-profiler-stub] WARN: %s%s\n", msg, arg ? arg : "");
}

/*
 * Find the address of a local (hidden) function in the loaded ELF object
 * that contains `in_obj', by reading the object's .symtab from disk.
 *
 * shortcut: nccl_ofi_prof_query_inflights() is built with hidden visibility,
 * so dlsym() cannot see it; this only works if the plugin file is not
 * stripped.  Upgrade: have the plugin export the query (or pass it to init()).
 */
static void *find_local_symbol(const void *in_obj, const char *name)
{
	Dl_info info;
	if (dladdr(in_obj, &info) == 0 || info.dli_fname == nullptr) {
		return nullptr;
	}
	int fd = open(info.dli_fname, O_RDONLY);
	if (fd < 0) {
		return nullptr;
	}
	struct stat st;
	void *map = MAP_FAILED;
	if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) > sizeof(Elf64_Ehdr)) {
		map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	}
	close(fd);
	if (map == MAP_FAILED) {
		return nullptr;
	}

	void *addr = nullptr;
	const size_t size = st.st_size;
	const char *base = static_cast<const char *>(map);
	const Elf64_Ehdr *eh = reinterpret_cast<const Elf64_Ehdr *>(base);
	if (memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 && eh->e_ident[EI_CLASS] == ELFCLASS64 &&
	    eh->e_shoff + static_cast<size_t>(eh->e_shnum) * sizeof(Elf64_Shdr) <= size) {
		const Elf64_Shdr *sh = reinterpret_cast<const Elf64_Shdr *>(base + eh->e_shoff);
		for (int i = 0; i < eh->e_shnum && addr == nullptr; i++) {
			if (sh[i].sh_type != SHT_SYMTAB || sh[i].sh_link >= eh->e_shnum) {
				continue;
			}
			const Elf64_Shdr *strs = &sh[sh[i].sh_link];
			if (sh[i].sh_offset + sh[i].sh_size > size ||
			    strs->sh_offset + strs->sh_size > size) {
				continue;
			}
			const Elf64_Sym *sym =
				reinterpret_cast<const Elf64_Sym *>(base + sh[i].sh_offset);
			const size_t nsym = sh[i].sh_size / sizeof(Elf64_Sym);
			for (size_t j = 0; j < nsym; j++) {
				if (ELF64_ST_TYPE(sym[j].st_info) != STT_FUNC ||
				    sym[j].st_value == 0 || sym[j].st_name >= strs->sh_size) {
					continue;
				}
				if (strcmp(base + strs->sh_offset + sym[j].st_name, name) == 0) {
					addr = static_cast<char *>(info.dli_fbase) +
					       sym[j].st_value;
					break;
				}
			}
		}
	}
	munmap(map, size);

	/* The address must lie in the same object */
	Dl_info check;
	if (addr != nullptr && (dladdr(addr, &check) == 0 || check.dli_fbase != info.dli_fbase)) {
		addr = nullptr;
	}
	return addr;
}

/*
 * Resolve the query: exported symbol (dlsym RTLD_DEFAULT), then the plugin
 * object that holds `in_plugin' reopened with RTLD_NOLOAD, then the plugin's
 * .symtab.
 */
static query_fn_t resolve_query(const void *in_plugin)
{
	void *sym = dlsym(RTLD_DEFAULT, query_sym);
	if (sym == nullptr && in_plugin != nullptr) {
		Dl_info info;
		if (dladdr(in_plugin, &info) != 0 && info.dli_fname != nullptr) {
			void *h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
			if (h != nullptr) {
				sym = dlsym(h, query_sym);
				dlclose(h);
			}
		}
		if (sym == nullptr) {
			sym = find_local_symbol(in_plugin, query_sym);
		}
	}
	return reinterpret_cast<query_fn_t>(sym);
}

static void sampler_join();

static uint64_t now_ns()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

/* `names' is the thread's own copy, so exit-time destructors cannot free it */
static void sampler_main(FILE *out,
			 query_fn_t query,
			 uint32_t ndev,
			 uint32_t nrails,
			 uint64_t period_ns,
			 std::vector<std::string> names)
{
	std::string buf;
	char row[160];
	uint64_t next = now_ns();
	uint64_t last_flush = next;

	while (!sampler_stop.load(std::memory_order_relaxed)) {
		const uint64_t t = now_ns();
		for (uint32_t d = 0; d < ndev; d++) {
			for (uint32_t r = 0; r < nrails; r++) {
				uint64_t bytes = 0, count = 0;
				if (!query(static_cast<int>(d),
					   static_cast<uint16_t>(r),
					   &bytes,
					   &count)) {
					continue;
				}
				int n = snprintf(row,
						 sizeof(row),
						 "%" PRIu64 ",%s,%u,%" PRIu64 ",%" PRIu64 "\n",
						 t,
						 names[d * nrails + r].c_str(),
						 r,
						 bytes,
						 count);
				if (n > 0) {
					buf.append(row, static_cast<size_t>(n));
				}
			}
		}
		if (t - last_flush >= 1000000000ULL) {
			fwrite(buf.data(), 1, buf.size(), out);
			fflush(out);
			buf.clear();
			last_flush = t;
		}

		/* Sleep to the next period in steps of at most 10 ms */
		next += period_ns;
		for (;;) {
			uint64_t cur = now_ns();
			if (cur >= next || sampler_stop.load(std::memory_order_relaxed)) {
				break;
			}
			uint64_t step = std::min<uint64_t>(next - cur, 10000000ULL);
			struct timespec ts = { static_cast<time_t>(step / 1000000000ULL),
					       static_cast<long>(step % 1000000000ULL) };
			nanosleep(&ts, nullptr);
		}
		/* Fell behind (e.g. descheduled): skip missed periods */
		if (now_ns() > next + period_ns) {
			next = now_ns();
		}
	}
	fwrite(buf.data(), 1, buf.size(), out);
	fclose(out);
}

/*
 * Start the sampler if OFI_INFLIGHT_STUB_CSV is set.  Called from init(), so
 * it runs before the plugin allocates its inflight arrays; until then the
 * query returns false and no rows are written.
 */
static void sampler_start(uint32_t ndev, uint32_t nrails, for_each_device_rail_func_t for_each)
{
	const char *prefix = getenv("OFI_INFLIGHT_STUB_CSV");
	if (prefix == nullptr || *prefix == '\0' || ndev == 0 || nrails == 0) {
		return;
	}

	uint64_t period_us = 1000;
	const char *p = getenv("OFI_INFLIGHT_STUB_PERIOD_US");
	if (p != nullptr && *p != '\0') {
		period_us = strtoull(p, nullptr, 10);
	}
	if (period_us < 100) {
		period_us = 100;
	}

	query_fn_t query = resolve_query(reinterpret_cast<const void *>(for_each));
	if (query == nullptr) {
		stub_warn("nccl_ofi_prof_query_inflights not found, CSV sampler disabled", nullptr);
		return;
	}

	rail_names.assign(static_cast<size_t>(ndev) * nrails, std::string());
	name_rails = nrails;
	for (uint32_t d = 0; d < ndev; d++) {
		name_dev = d;
		if (for_each != nullptr) {
			for_each(static_cast<int>(d), on_rail);
		}
		for (uint32_t r = 0; r < nrails; r++) {
			if (rail_names[d * nrails + r].empty()) {
				rail_names[d * nrails + r] = "dev" + std::to_string(d);
			}
		}
	}

	char host[256] = "unknown";
	gethostname(host, sizeof(host) - 1);
	host[sizeof(host) - 1] = '\0';
	std::string path =
		std::string(prefix) + "." + host + "." + std::to_string(getpid()) + ".csv";
	FILE *out = fopen(path.c_str(), "w");
	if (out == nullptr) {
		stub_warn("cannot open CSV file, sampler disabled: ", path.c_str());
		return;
	}
	fputs("t_ns,dev,rail,inflight_bytes,inflight_requests\n", out);

	sampler_stop.store(false);
	sampler_thread = new std::thread(
		sampler_main, out, query, ndev, nrails, period_us * 1000, rail_names);
	sampler_running.store(true);
	/* Flush and stop also when the process exits without term() */
	atexit(sampler_join);
}

static void sampler_join()
{
	if (sampler_running.exchange(false)) {
		sampler_stop.store(true);
		sampler_thread->join();
		delete sampler_thread;
		sampler_thread = nullptr;
	}
}

/* ---- profiler v1 callbacks ---- */

static int stub_init(uint32_t device_count,
		     uint32_t rails_per_device,
		     for_each_device_rail_func_t for_each_device_rail,
		     uint64_t *events)
{
	*events = 0;
	sampler_start(device_count, rails_per_device, for_each_device_rail);
	return 0;
}

static void stub_term()
{
	sampler_join();
}

static uint32_t stub_get_local_rank()
{
	return stub_rank();
}

/* Called on the hot path even with an empty event mask (unconditional events) */
static uint64_t stub_record_event(uint64_t,
				  int,
				  nccl_ofi_plugin_event_t,
				  nccl_ofi_profile_event_phase_t,
				  nccl_ofi_profiler_params_v1_t *)
{
	return 0;
}

/* Looked up with dlsym("nccl_ofi_profiler_v1") */
extern "C" {
__attribute__((visibility("default"))) nccl_ofi_profiler_v1_t nccl_ofi_profiler_v1 = {
	"inflight-stub",
	stub_init,
	stub_term,
	stub_get_local_rank,
	stub_record_event,
};
}
