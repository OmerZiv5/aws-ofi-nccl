/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include <algorithm>
#include <new>

#include "nccl_ofi_inflight.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_rdma.h"
#include "nccl_ofi_api.h"

nccl_ofi_inflight_counter *nccl_ofi_inflight_counters = nullptr;
uint32_t nccl_ofi_inflight_rails_per_device = 0;
static uint32_t num_devices = 0;

int nccl_ofi_inflight_alloc(uint32_t num_devices_arg, uint32_t rails_per_device)
{
	nccl_ofi_inflight_fini();

	nccl_ofi_inflight_counter *counters =
		new (std::nothrow) nccl_ofi_inflight_counter[num_devices_arg * rails_per_device]();
	if (counters == nullptr) {
		NCCL_OFI_WARN("Failed to allocate inflight counters for %u devices X %u rails",
			      num_devices_arg,
			      rails_per_device);
		return -ENOMEM;
	}

	num_devices = num_devices_arg;
	nccl_ofi_inflight_rails_per_device = rails_per_device;
	nccl_ofi_inflight_counters = counters;
	return 0;
}

void nccl_ofi_inflight_init()
{
	if (ofi_nccl_protocol.get() != PROTOCOL::RDMA) {
		return;
	}

	nccl_net_ofi_plugin_t *plugin = nccl_net_ofi_get_plugin();
	if (plugin == nullptr || plugin->get_num_devices() == 0) {
		NCCL_OFI_WARN("Cannot allocate inflight counters, no devices");
		return;
	}

	uint32_t rails_per_device = 0;
	for (size_t i = 0; i < plugin->get_num_devices(); i++) {
		auto *device = static_cast<nccl_net_ofi_rdma_device_t *>(plugin->get_device(i));
		rails_per_device = std::max(rails_per_device, static_cast<uint32_t>(device->num_rails));
	}

	if (nccl_ofi_inflight_alloc(plugin->get_num_devices(), rails_per_device) == 0) {
		NCCL_OFI_INFO(NCCL_INIT, "inflight counters enabled (self-managed)");
	}
}

void nccl_ofi_inflight_fini()
{
	delete[] nccl_ofi_inflight_counters;
	nccl_ofi_inflight_counters = nullptr;
	nccl_ofi_inflight_rails_per_device = 0;
	num_devices = 0;
}

bool nccl_ofi_inflight_query(int dev_id,
			     uint16_t rail_id,
			     uint64_t *inflight_bytes,
			     uint64_t *inflight_count)
{
	if (OFI_UNLIKELY(nccl_ofi_inflight_counters == nullptr || dev_id < 0 ||
			 static_cast<uint32_t>(dev_id) >= num_devices ||
			 rail_id >= nccl_ofi_inflight_rails_per_device)) {
		return false;
	}

	const nccl_ofi_inflight_counter *c =
		&nccl_ofi_inflight_counters[dev_id * nccl_ofi_inflight_rails_per_device + rail_id];
	*inflight_bytes = c->bytes.load(std::memory_order_relaxed);
	*inflight_count = c->count.load(std::memory_order_relaxed);
	return true;
}
