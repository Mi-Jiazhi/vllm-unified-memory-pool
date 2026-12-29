// GIL-free native TCP side-channel for PPTokenRing cpu_gloo_async mode.
// Zero GPU SMs, zero Python GIL interaction on the send/recv/flag-release path.

#include <arpa/inet.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <errno.h>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using CuEventSynchronizeFn = int (*)(void*);

CuEventSynchronizeFn get_cu_event_sync() {
  static CuEventSynchronizeFn fn = []() -> CuEventSynchronizeFn {
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return nullptr;
    return reinterpret_cast<CuEventSynchronizeFn>(
        dlsym(lib, "cuEventSynchronize"));
  }();
  return fn;
}

bool send_all(int fd, const void* buf, size_t len) {
  const char* p = static_cast<const char*>(buf);
  while (len > 0) {
    ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

bool recv_all(int fd, void* buf, size_t len) {
  char* p = static_cast<char*>(buf);
  while (len > 0) {
    ssize_t n = ::recv(fd, p, len, MSG_WAITALL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    p += n;
    len -= static_cast<size_t>(n);
  }
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
  return true;
}

struct SendJob {
  const void* ptr;
  size_t nbytes;
  void* cu_event;
  uint64_t seq;
};

struct Sender {
  std::vector<int> fds;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<SendJob> q;
  std::atomic<uint64_t> completed_seq{0};
  std::atomic<int> err{0};
  bool stop = false;
  std::thread th;

  void run() {
    auto ev_sync = get_cu_event_sync();
    while (true) {
      SendJob job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop || !q.empty(); });
        if (stop && q.empty()) break;
        job = q.front();
        q.pop_front();
      }
      if (job.cu_event != nullptr && ev_sync != nullptr) {
        int rc = ev_sync(job.cu_event);
        if (rc != 0) {
          err.store(rc, std::memory_order_release);
          completed_seq.store(job.seq, std::memory_order_release);
          continue;
        }
      }
      bool ok = true;
      for (int fd : fds) {
        if (!send_all(fd, job.ptr, job.nbytes)) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        err.store(EIO, std::memory_order_release);
      }
      completed_seq.store(job.seq, std::memory_order_release);
    }
  }
};

struct RecvJob {
  void* recv_ptr;
  size_t nbytes;
  int32_t* counts_ptr;
  int32_t num_reqs;
  int32_t width;
  uint64_t seq;
};

struct Receiver {
  int fd = -1;
  uint32_t* flag_host = nullptr;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<RecvJob> q;
  std::mutex done_mu;
  std::condition_variable done_cv;
  std::atomic<uint64_t> done_seq{0};
  std::atomic<int> err{0};
  bool stop = false;
  std::thread th;

  void run() {
    while (true) {
      RecvJob job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop || !q.empty(); });
        if (stop && q.empty()) break;
        job = q.front();
        q.pop_front();
      }
      bool ok = recv_all(fd, job.recv_ptr, job.nbytes);
      if (ok && job.counts_ptr != nullptr && job.width > 1) {
        const int32_t* src = static_cast<const int32_t*>(job.recv_ptr);
        for (int32_t i = 0; i < job.num_reqs; ++i) {
          job.counts_ptr[i] = src[i * job.width + 1];
        }
      }
      if (!ok) {
        err.store(EIO, std::memory_order_release);
      }
      // Release-store to mapped pinned host flag wakes GPU Command Processor
      // (cuStreamWaitValue32_v2) with ZERO Python GIL dependency.
      if (flag_host != nullptr) {
        __atomic_store_n(
            flag_host, static_cast<uint32_t>(job.seq & 0xFFFFFFFFu),
            __ATOMIC_RELEASE);
      }
      {
        std::lock_guard<std::mutex> lk(done_mu);
        done_seq.store(job.seq, std::memory_order_release);
      }
      done_cv.notify_all();
    }
  }
};

}  // namespace

extern "C" {

void* pp_ring_sender_create(const int* fds, int num_fds) {
  auto* s = new Sender();
  s->fds.assign(fds, fds + num_fds);
  for (int fd : s->fds) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  }
  s->th = std::thread([s] { s->run(); });
  s->th.detach();
  return s;
}

void pp_ring_sender_push(void* handle, const void* ptr, size_t nbytes,
                         void* cu_event, uint64_t seq) {
  auto* s = static_cast<Sender*>(handle);
  {
    std::lock_guard<std::mutex> lk(s->mu);
    s->q.push_back(SendJob{ptr, nbytes, cu_event, seq});
  }
  s->cv.notify_one();
}

uint64_t pp_ring_sender_completed_seq(void* handle) {
  auto* s = static_cast<Sender*>(handle);
  return s->completed_seq.load(std::memory_order_acquire);
}

int pp_ring_sender_err(void* handle) {
  auto* s = static_cast<Sender*>(handle);
  return s->err.load(std::memory_order_acquire);
}

void* pp_ring_receiver_create(int fd, uint32_t* flag_host) {
  auto* r = new Receiver();
  r->fd = fd;
  r->flag_host = flag_host;
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
  r->th = std::thread([r] { r->run(); });
  r->th.detach();
  return r;
}

void pp_ring_receiver_push(void* handle, void* recv_ptr, size_t nbytes,
                           int32_t* counts_ptr, int32_t num_reqs, int32_t width,
                           uint64_t seq) {
  auto* r = static_cast<Receiver*>(handle);
  {
    std::lock_guard<std::mutex> lk(r->mu);
    r->q.push_back(RecvJob{recv_ptr, nbytes, counts_ptr, num_reqs, width, seq});
  }
  r->cv.notify_one();
}

void pp_ring_receiver_wait_cpu(void* handle, uint64_t seq) {
  auto* r = static_cast<Receiver*>(handle);
  if (r->done_seq.load(std::memory_order_acquire) >= seq) return;
  std::unique_lock<std::mutex> lk(r->done_mu);
  r->done_cv.wait(lk, [&] {
    return r->done_seq.load(std::memory_order_acquire) >= seq;
  });
}

uint64_t pp_ring_receiver_done_seq(void* handle) {
  auto* r = static_cast<Receiver*>(handle);
  return r->done_seq.load(std::memory_order_acquire);
}

int pp_ring_receiver_err(void* handle) {
  auto* r = static_cast<Receiver*>(handle);
  return r->err.load(std::memory_order_acquire);
}

}  // extern "C"
