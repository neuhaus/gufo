# Multiple RDMA devices for tensor parallelism

`TextRunnerTpOptions` in `gufo/ext/text.hpp` accepts up to eight distinct
comma-separated names in `rdma_device`. The new optional list `gid_indices`
supplies one GID index per device in that order. An empty list selects GIDs
automatically for multiple devices. Single-device callers keep using
`gid_index` and need only rebuild.
