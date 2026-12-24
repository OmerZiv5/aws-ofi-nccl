/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/**
 * Tests that a SENDRECV receive only accepts messages from its connected peer.
 *
 * Rank 0 accepts two connections from rank 1 on one listen communicator: the
 * peer, from one device of rank 1, and another sender, from a second device of
 * rank 1, so the two senders have different endpoint addresses. The other
 * sender is given the peer's tag, as a sender that guesses the tag would use,
 * and sends a message larger than the receive rank 0 posted for the peer.
 *
 * That message must not complete, truncate or fail the receive. The peer's
 * message must then complete the receive with the peer's data.
 */

#include "config.h"

/*
 * The test sets the tag of a SENDRECV send communicator, which only the
 * plugin's internal header describes. Its logging macros clash with the
 * functional test ones, so drop them before including functional_test.h.
 */
#include "nccl_ofi_sendrecv.h"
#undef NCCL_OFI_WARN
#undef NCCL_OFI_INFO
#undef NCCL_OFI_TRACE
#undef NCCL_OFI_TRACE_WHEN

#include "functional_test.h"

#include <chrono>

class SendrecvDirectedRecvTest : public TestScenario {
public:
	SendrecvDirectedRecvTest()
		: TestScenario("SENDRECV Directed Recv Test")
	{
	}

	void setup(ThreadContext &ctx) override
	{
		MPITHROW(MPI_Comm_rank(ctx.thread_comm, &ctx.rank));
		OFINCCLTHROW(ext_net->devices(&ctx.ndev));
		if (ctx.ndev < 2) {
			throw std::runtime_error("Test needs at least two devices");
		}

		char handle[NCCL_NET_HANDLE_MAXSIZE] = {};
		if (ctx.rank == 0) {
			OFINCCLTHROW(ext_net->listen(net_ctx, 0, handle, &lcomm));
			MPITHROW(MPI_Send(handle, NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, 1, 0,
					  ctx.thread_comm));
		} else {
			MPITHROW(MPI_Recv(handle, NCCL_NET_HANDLE_MAXSIZE, MPI_CHAR, 0, 0,
					  ctx.thread_comm, MPI_STATUS_IGNORE));
		}

		/* Connect the peer first, then the other sender, from another device */
		connect_one(ctx, handle, 0, &peer_comm);
		MPITHROW(MPI_Barrier(ctx.thread_comm));
		connect_one(ctx, handle, 1, &other_comm);

		if (ctx.rank == 1) {
			auto *peer = static_cast<nccl_net_ofi_sendrecv_send_comm *>(
				static_cast<nccl_net_ofi_send_comm *>(peer_comm));
			auto *other = static_cast<nccl_net_ofi_sendrecv_send_comm *>(
				static_cast<nccl_net_ofi_send_comm *>(other_comm));
			other->tag = peer->tag;
		}
	}

	void run(ThreadContext &ctx) override
	{
		if (ctx.rank == 0) {
			run_receiver(ctx);
		} else {
			run_senders(ctx);
		}
	}

	void teardown(ThreadContext &ctx) override
	{
		auto close = (ctx.rank == 0) ? ext_net->closeRecv : ext_net->closeSend;
		for (void **comm : { &peer_comm, &other_comm }) {
			if (*comm != nullptr) {
				OFINCCLTHROW(close(*comm));
				*comm = nullptr;
			}
		}
		if (lcomm != nullptr) {
			OFINCCLTHROW(ext_net->closeListen(lcomm));
			lcomm = nullptr;
		}
	}

private:
	static constexpr size_t PEER_SIZE = 1024;
	/* Larger than the receive, but small enough to be sent eagerly */
	static constexpr size_t OTHER_SIZE = 4096;
	static constexpr int TAG = 1;
	static constexpr int PEER_VALUE = 'P';
	static constexpr int OTHER_VALUE = 'X';

	void *lcomm = nullptr;
	/* Send communicators on rank 1, receive communicators on rank 0 */
	void *peer_comm = nullptr;
	void *other_comm = nullptr;

	void connect_one(ThreadContext &ctx, const char *handle, int dev, void **comm)
	{
		/* connect() changes the handle, so use a fresh copy each time */
		char handle_copy[NCCL_NET_HANDLE_MAXSIZE];
		memcpy(handle_copy, handle, sizeof(handle_copy));
		test_nccl_net_device_handle_t *dev_handle = nullptr;

		while (*comm == nullptr) {
			if (ctx.rank == 0) {
				OFINCCLTHROW(ext_net->accept(lcomm, comm, &dev_handle));
			} else {
				OFINCCLTHROW(ext_net->connect(net_ctx, dev, handle_copy, comm,
							      &dev_handle));
			}
		}
	}

	void send_and_wait(void *scomm, size_t size, int value)
	{
		void *buf = nullptr;
		void *mhandle = nullptr;
		void *req = nullptr;
		int done = 0;

		OFINCCLTHROW(allocate_buff(&buf, size, NCCL_PTR_HOST));
		OFINCCLTHROW(initialize_buff(buf, size, NCCL_PTR_HOST, value));
		OFINCCLTHROW(ext_net->regMr(scomm, buf, size, NCCL_PTR_HOST, &mhandle));
		post_send(ext_net, scomm, buf, size, TAG, mhandle, &req);
		while (!done) {
			OFINCCLTHROW(ext_net->test(req, &done, nullptr));
		}
		OFINCCLTHROW(ext_net->deregMr(scomm, mhandle));
		OFINCCLTHROW(deallocate_buffer(buf, NCCL_PTR_HOST));
	}

	void run_senders(ThreadContext &ctx)
	{
		int recv_ok = 0;

		MPITHROW(MPI_Barrier(ctx.thread_comm));
		send_and_wait(other_comm, OTHER_SIZE, OTHER_VALUE);
		MPITHROW(MPI_Send(&recv_ok, 1, MPI_INT, 0, 0, ctx.thread_comm));

		MPITHROW(MPI_Recv(&recv_ok, 1, MPI_INT, 0, 0, ctx.thread_comm, MPI_STATUS_IGNORE));
		if (recv_ok) {
			send_and_wait(peer_comm, PEER_SIZE, PEER_VALUE);
		}
	}

	void run_receiver(ThreadContext &ctx)
	{
		char *buf = nullptr;
		char *expected = nullptr;
		void *mhandle = nullptr;
		void *req = nullptr;
		size_t sizes[1] = { PEER_SIZE };
		int tags[1] = { TAG };
		int done = 0;
		int size = 0;

		OFINCCLTHROW(allocate_buff((void **)&buf, PEER_SIZE, NCCL_PTR_HOST));
		OFINCCLTHROW(initialize_buff(buf, PEER_SIZE, NCCL_PTR_HOST, 0));
		OFINCCLTHROW(ext_net->regMr(peer_comm, buf, PEER_SIZE, NCCL_PTR_HOST, &mhandle));
		post_recv(ext_net, peer_comm, 1, (void **)&buf, sizes, tags, &mhandle, &req);
		MPITHROW(MPI_Barrier(ctx.thread_comm));

		/*
		 * Poll the receive until the other sender's message was sent, and
		 * a little longer, so that the plugin sees it if it would match.
		 */
		MPI_Request sent_req;
		int sent = 0;
		int token = 0;
		MPITHROW(MPI_Irecv(&token, 1, MPI_INT, 1, 0, ctx.thread_comm, &sent_req));
		auto deadline = std::chrono::steady_clock::time_point::max();
		ncclResult_t test_res = ncclSuccess;
		while (!done && test_res == ncclSuccess &&
		       std::chrono::steady_clock::now() < deadline) {
			test_res = ext_net->test(req, &done, &size);
			if (!sent) {
				MPITHROW(MPI_Test(&sent_req, &sent, MPI_STATUS_IGNORE));
				if (sent) {
					deadline = std::chrono::steady_clock::now() +
						   std::chrono::milliseconds(500);
				}
			}
		}
		if (!sent) {
			MPITHROW(MPI_Wait(&sent_req, MPI_STATUS_IGNORE));
		}

		int recv_ok = (test_res == ncclSuccess && !done);
		MPITHROW(MPI_Send(&recv_ok, 1, MPI_INT, 1, 0, ctx.thread_comm));
		if (!recv_ok) {
			NCCL_OFI_WARN("Receive for the peer took the other sender's message: "
				      "result %d, done %d, size %d", test_res, done, size);
			throw std::runtime_error("Receive accepted a message from another sender");
		}

		while (!done) {
			OFINCCLTHROW(ext_net->test(req, &done, &size));
		}
		if (size != static_cast<int>(PEER_SIZE)) {
			throw std::runtime_error("Receive completed with size " +
						 std::to_string(size));
		}
		OFINCCLTHROW(allocate_buff((void **)&expected, PEER_SIZE, NCCL_PTR_HOST));
		OFINCCLTHROW(initialize_buff(expected, PEER_SIZE, NCCL_PTR_HOST, PEER_VALUE));
		OFINCCLTHROW(validate_data(buf, expected, PEER_SIZE, NCCL_PTR_HOST));

		OFINCCLTHROW(deallocate_buffer(expected, NCCL_PTR_HOST));
		OFINCCLTHROW(ext_net->deregMr(peer_comm, mhandle));
		OFINCCLTHROW(deallocate_buffer(buf, NCCL_PTR_HOST));
	}
};

int main()
{
	/*
	 * The test only applies to the SENDRECV protocol. Set it before the
	 * plugin reads its parameters in init().
	 */
	setenv("OFI_NCCL_PROTOCOL", "SENDRECV", 1);

	TestSuite suite;
	SendrecvDirectedRecvTest test;
	suite.add(&test);
	return suite.run_all();
}
