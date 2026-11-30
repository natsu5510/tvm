/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file mpiccl.cc
 * \brief Disco CCL backend on top of MPI (CPU tensors).
 *
 * Requirements:
 *  - Every disco worker lives in its own MPI process, i.e. a SocketSession with one
 *    worker per node whose controller and remote nodes are all launched by one `mpirun`:
 *      mpirun -np 1 python controller.py : -np N-1 python -m tvm.exec.disco_remote_socket_session
 *             <host> <port> 1
 *  - MPI is initialized once per process (MPI_THREAD_SERIALIZED) on the first `init_ccl`,
 *    and finalized at process exit. One mpirun job therefore supports a single session.
 *  - MPI_COMM_WORLD ranks are re-ordered with MPI_Comm_split so that comm rank == worker_id.
 */
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/disco/builtin.h>
#include <tvm/runtime/disco/disco_worker.h>
#include <tvm/runtime/disco/session.h>
#include <tvm/runtime/logging.h>

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace tvm {
namespace runtime {
namespace mpiccl {

#ifndef TVM_DISCO_CCL_NAME
#define TVM_DISCO_CCL_NAME "mpiccl"
#endif

#define MPI_CALL(cmd)                                                          \
  do {                                                                         \
    int _rc = (cmd);                                                           \
    if (_rc != MPI_SUCCESS) {                                                  \
      char _msg[MPI_MAX_ERROR_STRING];                                         \
      int _len = 0;                                                            \
      MPI_Error_string(_rc, _msg, &_len);                                      \
      TVM_FFI_THROW(InternalError) << "MPI error in " #cmd ": "                \
                                   << std::string(_msg, _len);                 \
    }                                                                          \
  } while (0)

/*! \brief Per-worker-thread state. A new worker thread is created for every session. */
struct MPICCLContext {
  DiscoWorker* worker = nullptr;
  MPI_Comm global_comm = MPI_COMM_NULL;
  MPI_Comm group_comm = MPI_COMM_NULL;

  static MPICCLContext* Get() {
    thread_local static MPICCLContext ctx;
    return &ctx;
  }
};

inline int64_t DTypeBytes(DLDataType dtype) { return (dtype.bits * dtype.lanes + 7) / 8; }

inline int64_t NumBytes(const Tensor& t) { return t.Shape().Product() * DTypeBytes(t->dtype); }

inline int ToCount(int64_t bytes, const char* what) {
  TVM_FFI_CHECK(bytes >= 0 && bytes <= INT_MAX, ValueError)
      << TVM_DISCO_CCL_NAME " " << what << ": message of " << bytes
      << " bytes exceeds INT_MAX, which MPI counts cannot express";
  return static_cast<int>(bytes);
}

MPI_Datatype AsMPIDataType(DLDataType dtype) {
  if (dtype == DLDataType{kDLFloat, 32, 1}) return MPI_FLOAT;
  if (dtype == DLDataType{kDLFloat, 64, 1}) return MPI_DOUBLE;
  if (dtype == DLDataType{kDLInt, 32, 1}) return MPI_INT32_T;
  if (dtype == DLDataType{kDLInt, 64, 1}) return MPI_INT64_T;
  TVM_FFI_THROW(ValueError) << TVM_DISCO_CCL_NAME " allreduce: unsupported dtype " << dtype
                            << " (supported: float32, float64, int32, int64)";
  return MPI_DATATYPE_NULL;  // unreachable
}

MPI_Op AsMPIOp(ReduceKind kind) {
  switch (kind) {
    case ReduceKind::kSum:
    case ReduceKind::kAvg:  // summed, then divided by the communicator size
      return MPI_SUM;
    case ReduceKind::kProd:
      return MPI_PROD;
    case ReduceKind::kMin:
      return MPI_MIN;
    case ReduceKind::kMax:
      return MPI_MAX;
  }
  TVM_FFI_THROW(ValueError) << TVM_DISCO_CCL_NAME ": unsupported ReduceKind "
                            << static_cast<int>(kind);
  return MPI_OP_NULL;  // unreachable
}

template <typename T>
static void DivideInPlace(T* data, int64_t n, int div) {
  for (int64_t i = 0; i < n; ++i) data[i] /= static_cast<T>(div);
}

static void DivideInPlaceBytes(void* data, int64_t numel, DLDataType dtype, int div) {
  if (dtype == DLDataType{kDLFloat, 32, 1})
    DivideInPlace(static_cast<float*>(data), numel, div);
  else if (dtype == DLDataType{kDLFloat, 64, 1})
    DivideInPlace(static_cast<double*>(data), numel, div);
  else if (dtype == DLDataType{kDLInt, 32, 1})
    DivideInPlace(static_cast<int32_t*>(data), numel, div);
  else if (dtype == DLDataType{kDLInt, 64, 1})
    DivideInPlace(static_cast<int64_t*>(data), numel, div);
  else
    TVM_FFI_THROW(ValueError) << TVM_DISCO_CCL_NAME ": kAvg unsupported dtype " << dtype;
}

static void FinalizeAtExit() {
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) MPI_Finalize();
}

void InitCCL(Session sess, ffi::Shape device_ids) {
  DRef func = sess->GetGlobalFunc("runtime.disco." TVM_DISCO_CCL_NAME ".init_ccl_per_worker");
  DLOG(INFO) << "Initializing " TVM_DISCO_CCL_NAME " with devices: " << device_ids;
  sess->CallPacked(func, device_ids);
}

void InitCCLPerWorker(ffi::Shape /*device_ids*/) {
  static std::mutex init_mutex;
  std::lock_guard<std::mutex> lock(init_mutex);

  DiscoWorker* worker = DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker != nullptr) << "Must be called on a DiscoWorker thread";
  const int num_workers = worker->num_workers;
  const int worker_id = worker->worker_id;

  // Reject launches that are not "one mpirun job, one worker per process" *before* MPI_Init:
  // a singleton MPI_Init cannot be undone, and MPI cannot be re-initialized in this process.
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    const char* env_size = std::getenv("OMPI_COMM_WORLD_SIZE");
    TVM_FFI_CHECK(env_size != nullptr && std::atoi(env_size) == num_workers, ValueError)
        << TVM_DISCO_CCL_NAME " requires every disco worker to be its own MPI process: launch a "
        << "SocketSession with num_workers_per_node=1 under a single mpirun, e.g. `mpirun -np 1 "
        << "python controller.py : -np " << num_workers - 1
        << " python -m tvm.exec.disco_remote_socket_session <host> <port> 1`. Got num_workers="
        << num_workers << ", OMPI_COMM_WORLD_SIZE=" << (env_size ? env_size : "(unset)");
    int provided = -1;
    MPI_CALL(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_SERIALIZED, &provided));
    TVM_FFI_CHECK(provided >= MPI_THREAD_SERIALIZED, InternalError)
        << TVM_DISCO_CCL_NAME " needs MPI_THREAD_SERIALIZED, but MPI provided level " << provided;
    std::atexit(FinalizeAtExit);
  } else {
    int provided = -1;
    MPI_CALL(MPI_Query_thread(&provided));
    TVM_FFI_CHECK(provided >= MPI_THREAD_SERIALIZED, InternalError)
        << TVM_DISCO_CCL_NAME " needs MPI_THREAD_SERIALIZED, but MPI was initialized with level "
        << provided;
  }
  MPI_CALL(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

  int world_size = 0;
  MPI_CALL(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
  TVM_FFI_CHECK_EQ(world_size, num_workers, ValueError)
      << TVM_DISCO_CCL_NAME ": MPI_COMM_WORLD has " << world_size << " processes, but the session "
      << "has " << num_workers << " workers; one worker per MPI process is required";

  // World rank order follows the SocketSession accept order, not worker_id: re-order by worker_id.
  MPICCLContext* ctx = MPICCLContext::Get();
  MPI_CALL(MPI_Comm_split(MPI_COMM_WORLD, 0, worker_id, &ctx->global_comm));
  MPI_CALL(MPI_Comm_set_errhandler(ctx->global_comm, MPI_ERRORS_RETURN));
  std::vector<int> ids(num_workers, -1);
  MPI_CALL(MPI_Allgather(&worker_id, 1, MPI_INT, ids.data(), 1, MPI_INT, ctx->global_comm));
  for (int i = 0; i < num_workers; ++i) {
    TVM_FFI_CHECK_EQ(ids[i], i, ValueError)
        << TVM_DISCO_CCL_NAME ": worker ids across MPI processes are not 0.." << num_workers - 1
        << " (rank " << i << " reports worker " << ids[i] << ")";
  }

  if (worker->num_groups == 1) {
    ctx->group_comm = ctx->global_comm;
  } else {
    int group_size = num_workers / worker->num_groups;
    MPI_CALL(MPI_Comm_split(ctx->global_comm, worker_id / group_size, worker_id % group_size,
                            &ctx->group_comm));
    MPI_CALL(MPI_Comm_set_errhandler(ctx->group_comm, MPI_ERRORS_RETURN));
  }
  ctx->worker = worker;
  worker->ccl = TVM_DISCO_CCL_NAME;
}

inline MPI_Comm GetComm(bool in_group) {
  MPICCLContext* ctx = MPICCLContext::Get();
  TVM_FFI_ICHECK(ctx->worker != nullptr && ctx->worker == DiscoWorker::ThreadLocal())
      << TVM_DISCO_CCL_NAME " is not initialized on this worker; call init_ccl first";
  return in_group ? ctx->group_comm : ctx->global_comm;
}

inline int CommRank(MPI_Comm comm) {
  int rank = 0;
  MPI_CALL(MPI_Comm_rank(comm, &rank));
  return rank;
}

inline int CommSize(MPI_Comm comm) {
  int size = 0;
  MPI_CALL(MPI_Comm_size(comm, &size));
  return size;
}

void SyncWorker() {}

void AllReduce(Tensor send, int kind, bool in_group, Tensor recv) {
  TVM_FFI_CHECK(0 <= kind && kind <= 4, ValueError) << "Unknown ReduceKind: " << kind;
  ReduceKind reduce_kind = static_cast<ReduceKind>(kind);
  MPI_Comm comm = GetComm(in_group);
  int64_t numel = send.Shape().Product();
  TVM_FFI_CHECK_EQ(numel, recv.Shape().Product(), ValueError)
      << TVM_DISCO_CCL_NAME " allreduce: send and recv must have the same number of elements";
  TVM_FFI_CHECK(send->dtype == recv->dtype, ValueError)
      << TVM_DISCO_CCL_NAME " allreduce: send and recv must have the same dtype";
  MPI_Datatype dtype = AsMPIDataType(send->dtype);
  int count = ToCount(numel, "allreduce");
  const void* sendbuf = (send->data == recv->data) ? MPI_IN_PLACE : send->data;
  MPI_CALL(MPI_Allreduce(sendbuf, recv->data, count, dtype, AsMPIOp(reduce_kind), comm));
  if (reduce_kind == ReduceKind::kAvg) {
    DivideInPlaceBytes(recv->data, numel, recv->dtype, CommSize(comm));
  }
}

void AllGather(Tensor send, bool in_group, Tensor recv) {
  MPI_Comm comm = GetComm(in_group);
  int64_t send_bytes = NumBytes(send);
  TVM_FFI_CHECK_EQ(send_bytes * CommSize(comm), NumBytes(recv), ValueError)
      << TVM_DISCO_CCL_NAME " allgather: recv must be comm_size times as large as send";
  int count = ToCount(send_bytes, "allgather");
  MPI_CALL(MPI_Allgather(send->data, count, MPI_BYTE, recv->data, count, MPI_BYTE, comm));
}

void BroadcastFromWorker0(ffi::Optional<Tensor> send, bool in_group, Tensor recv) {
  MPI_Comm comm = GetComm(in_group);
  int64_t bytes = NumBytes(recv);
  if (CommRank(comm) == 0) {
    TVM_FFI_CHECK(send.has_value(), ValueError)
        << TVM_DISCO_CCL_NAME " broadcast: the root worker must provide a send buffer";
    TVM_FFI_CHECK_EQ(NumBytes(send.value()), bytes, ValueError)
        << TVM_DISCO_CCL_NAME " broadcast: send and recv sizes differ";
    if (send.value()->data != recv->data) {
      std::memcpy(recv->data, send.value()->data, static_cast<size_t>(bytes));
    }
  }
  MPI_CALL(MPI_Bcast(recv->data, ToCount(bytes, "broadcast"), MPI_BYTE, 0, comm));
}

void ScatterFromWorker0(ffi::Optional<Tensor> send, bool in_group, Tensor recv) {
  MPI_Comm comm = GetComm(in_group);
  int64_t recv_bytes = NumBytes(recv);
  const void* sendbuf = nullptr;
  if (CommRank(comm) == 0) {
    TVM_FFI_CHECK(send.has_value(), ValueError)
        << TVM_DISCO_CCL_NAME " scatter: the root worker must provide a send buffer";
    int num_receiver = CommSize(comm);
    int64_t numel = send.value().Shape().Product();
    TVM_FFI_CHECK_EQ(numel % num_receiver, 0, ValueError)
        << TVM_DISCO_CCL_NAME " scatter: numel " << numel << " is not divisible by "
        << num_receiver << " receivers";
    TVM_FFI_CHECK_EQ(NumBytes(send.value()), recv_bytes * num_receiver, ValueError)
        << TVM_DISCO_CCL_NAME " scatter: each shard of send must match recv";
    sendbuf = send.value()->data;
  }
  int count = ToCount(recv_bytes, "scatter");
  MPI_CALL(MPI_Scatter(sendbuf, count, MPI_BYTE, recv->data, count, MPI_BYTE, 0, comm));
}

void GatherToWorker0(Tensor send, bool in_group, ffi::Optional<Tensor> recv) {
  MPI_Comm comm = GetComm(in_group);
  int64_t send_bytes = NumBytes(send);
  void* recvbuf = nullptr;
  if (CommRank(comm) == 0) {
    TVM_FFI_CHECK(recv.has_value(), ValueError)
        << TVM_DISCO_CCL_NAME " gather: the root worker must provide a recv buffer";
    TVM_FFI_CHECK_EQ(NumBytes(recv.value()), send_bytes * CommSize(comm), ValueError)
        << TVM_DISCO_CCL_NAME " gather: recv must be comm_size times as large as send";
    recvbuf = recv.value()->data;
  }
  int count = ToCount(send_bytes, "gather");
  MPI_CALL(MPI_Gather(send->data, count, MPI_BYTE, recvbuf, count, MPI_BYTE, 0, comm));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".init_ccl", InitCCL)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".init_ccl_per_worker", InitCCLPerWorker)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".allreduce", AllReduce)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".allgather", AllGather)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".broadcast_from_worker0", BroadcastFromWorker0)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".scatter_from_worker0", ScatterFromWorker0)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".gather_to_worker0", GatherToWorker0)
      .def("runtime.disco." TVM_DISCO_CCL_NAME ".sync_worker", SyncWorker);
}

}  // namespace mpiccl
}  // namespace runtime
}  // namespace tvm
