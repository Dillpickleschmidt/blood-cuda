/** Catch invalid graph handles and unfinished work on driver errors. */
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int capturing, graph_live, exec_live, pending;

static int fails(const char *stage) {
  const char *failure = getenv("FAIL_GRAPH");
  return failure && strcmp(failure, stage) == 0;
}

int cuStreamCreate(void **stream, unsigned flags) {
  assert(flags == 1);
  *stream = &capturing;
  return 0;
}

int cuStreamDestroy_v2(void *stream) {
  assert(stream == &capturing && !capturing && !graph_live && !exec_live);
  return 0;
}

int cuStreamBeginCapture_v2(void *stream, int mode) {
  assert(stream == &capturing && mode == 1 && !capturing && !graph_live);
  assert(!fails("missing"));
  if (fails("begin"))
    return 900;
  capturing = 1;
  return 0;
}

int cuStreamEndCapture(void *stream, void **graph) {
  assert(stream == &capturing && capturing);
  capturing = 0;
  // An error can leave a non-null value in a driver output.
  *graph = &graph_live;
  graph_live = !fails("end") && !fails("record-end");
  return graph_live ? 0 : 901;
}

int cuGraphInstantiateWithFlags(void **exec, void *graph, uint64_t flags) {
  assert(graph == &graph_live && graph_live && flags == 0);
  *exec = &exec_live;
  exec_live = !fails("instantiate");
  return exec_live ? 0 : 2;
}

int cuGraphDestroy(void *graph) {
  assert(graph == &graph_live && graph_live);
  graph_live = 0;
  return fails("release") ? 1 : 0;
}

int cuGraphLaunch(void *exec, void *stream) {
  assert(exec == &exec_live && exec_live && stream == &capturing);
  if (fails("launch"))
    return 701;
  pending = 1;
  return 0;
}

int cuStreamSynchronize(void *stream) {
  assert(stream == &capturing && !capturing);
  int status = pending && (fails("sync") || fails("replay-sync")) ? 700 : 0;
  pending = 0;
  return status;
}

int cuGraphExecDestroy(void *exec) {
  assert(exec == &exec_live && exec_live && !pending);
  exec_live = 0;
  return fails("destroy") ? 400 : 0;
}
