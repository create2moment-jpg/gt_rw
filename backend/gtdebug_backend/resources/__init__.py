"""Resource management (W24, docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md).

Modules (import them directly; this file stays minimal because several builders add modules here):
  registry  RAM ResourceRegistry (L2): every in-memory cache registers cost / evict / clear / stats
  config    cache configuration: fixed cache root, limits, quotas, prefetch, sources; unsafe-root refusal
  disk      DiskCache (L1): content-addressed objects, sqlite index, LRU, pins, quotas, gc, integrity, locking
  sources   SourceAdapters (L0): local / mounted paths, remote stubs, read-through into L1
  prefetch  Prefetcher: bounded, cancellable background read-ahead of frames around the viewed one
  api       ResourceManager behind /api/x/resources/ (status, limits, clear, pin, gc, prefetch)
"""
