// Diagnostics only (LD_PRELOAD): callers inside a shared object whose path
// contains SMCUT_MARLIN_MATCH (default "_moe_C") see SMCUT_MARLIN_RESERVE fewer
// SMs from cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount). Marlin MoE
// sizes its persistent grid from that value. Inert when UNIFIED_KV_ROLE is
// consumer: the resident peer-fetch CTAs live on the producer's GPUs only.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*get_attr_fn)(int*, int, int);
enum { kMultiProcessorCount = 16, kInvalidValue = 1 };

static get_attr_fn real_get_attr(void) {
  static get_attr_fn fn;
  if (!fn) {
    fn = (get_attr_fn)dlvsym(RTLD_NEXT, "cudaDeviceGetAttribute",
                             "libcudart.so.13");
    if (!fn) fn = (get_attr_fn)dlsym(RTLD_NEXT, "cudaDeviceGetAttribute");
  }
  return fn;
}

int cudaDeviceGetAttribute(int* value, int attr, int device) {
  get_attr_fn fn = real_get_attr();
  if (!fn) return kInvalidValue;
  int rc = fn(value, attr, device);
  if (rc != 0 || attr != kMultiProcessorCount) return rc;
  const char* reserve_env = getenv("SMCUT_MARLIN_RESERVE");
  int reserve = reserve_env ? atoi(reserve_env) : 0;
  if (reserve <= 0 || *value <= reserve) return rc;
  const char* role = getenv("UNIFIED_KV_ROLE");
  if (role && strcmp(role, "consumer") == 0) return rc;
  const char* match = getenv("SMCUT_MARLIN_MATCH");
  if (!match) match = "_moe_C";
  Dl_info info;
  if (dladdr(__builtin_return_address(0), &info) && info.dli_fname &&
      strstr(info.dli_fname, match)) {
    static int logged;
    if (!logged) {
      logged = 1;
      fprintf(stderr, "[smcut] pid=%d %s sees %d of %d SMs\n", getpid(),
              info.dli_fname, *value - reserve, *value);
    }
    *value -= reserve;
  }
  return rc;
}
