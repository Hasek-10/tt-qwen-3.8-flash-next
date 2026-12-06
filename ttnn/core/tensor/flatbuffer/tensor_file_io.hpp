// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// How tensor files are mapped and written: the part of tenstorrent/tt-metal#57982 ("Map tensor files MAP_SHARED so
// pinned uploads don't copy every page") that applies to this tree's file format.  Upstream keeps these in
// tensor_file_layout.{hpp,cpp} next to a newer file layout (64-byte data alignment), which this tree does not have;
// the format written here is unchanged.  Used by serialization.cpp and overlapped_serialization.cpp.

#pragma once

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

#include <fmt/format.h>

#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt-logger/tt-logger.hpp>

namespace ttnn::tensor_file_io {

// Maps all `file_size` bytes of the tensor file open on the read-only descriptor `fd` with PROT_READ.  The returned
// owner unmaps the file when the last reference goes, so the caller can hand it to a `MemoryPin`.  `file_name` is for
// error reporting only.
//
// The mapping is MAP_SHARED wherever the filesystem allows it, because uploads over the pinned-write threshold pin it
// read-only as a device DMA source when the IOMMU translates.  A long-term read-only pin of a MAP_PRIVATE file mapping
// makes the kernel first replace every page with a private anonymous copy (copy-on-write unshare), which is slower
// than the upload and doubles resident memory.  Where the page cache holds the file in PMD-sized folios it never
// finishes on kernels without "mm: do not install PMD mappings when handling a COW fault": the unshare splits the huge
// PMD, the retried read fault maps it again, and the pin ioctl spins at 100% system time.  A shared mapping is pinned
// in place.  The cost is that the device reads the file's page cache: writing the file in place while a pin is cached
// changes what later uploads from that pin transfer.  `replace_tensor_file` replaces a file instead of rewriting it,
// so only other writers can do that.
//
// Some filesystems accept MAP_PRIVATE but refuse MAP_SHARED (FUSE in direct-I/O mode fails it with ENODEV).  The
// mapping then falls back to MAP_PRIVATE, which loads correctly; PinnedMemoryCache declines read-only pins of private
// file mappings (#63423), so uploads from it are copied rather than pinned.
inline std::shared_ptr<void> map_tensor_file(int fd, size_t file_size, std::string_view file_name) {
    void* mapping = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        const int shared_errno = errno;
        mapping = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        TT_FATAL(
            mapping != MAP_FAILED,
            "Failed to mmap file \"{}\": MAP_SHARED failed with \"{}\", MAP_PRIVATE with \"{}\"",
            file_name,
            strerror(shared_errno),
            strerror(errno));
        // Once per process: a model loads many tensor files from one filesystem, and they all fall back alike.
        static std::once_flag private_mapping_warned;
        std::call_once(private_mapping_warned, [&] {
            log_warning(
                tt::LogMetal,
                "Mapped \"{}\" MAP_PRIVATE because MAP_SHARED failed with \"{}\". Uploads of tensors loaded from a "
                "privately mapped file are copied rather than pinned. Reported for the first such file only.",
                file_name,
                strerror(shared_errno));
        });
    }
    return std::shared_ptr<void>(mapping, [file_size](void* addr) { munmap(addr, file_size); });
}

// Writes a file by calling `write_contents(file)` on a new file in the same directory, named
// `<file_name>.tmp.<pid>.<n>`, and renaming it over `file_name`.  An existing file is replaced, not rewritten in place:
// a tensor loaded from it keeps it mapped (MAP_SHARED, above) and may have it pinned for uploads, and rewriting it in
// place would change that tensor's contents under it, or kill its readers with SIGBUS where the new file is shorter.
// rename(2) is atomic, so a concurrent reader sees the old file or the complete new one, and of two racing writers the
// last rename wins.  When `file_name` is a symlink, the link itself is replaced.
//
// The temporary file is created exclusively (containers sharing a cache can share a pid).  When `file_name` exists the
// new file gets exactly its permission bits; otherwise 0666 under the umask, as fopen would.  It is removed if writing
// fails; a writer killed outright leaves it behind, and its name does not end in .tensorbin.
template <typename WriteContents>
void replace_tensor_file(const std::string& file_name, WriteContents&& write_contents) {
    static std::atomic<uint64_t> next_temp_file_id{0};
    struct stat file_stat{};
    const bool file_exists = stat(file_name.c_str(), &file_stat) == 0;
    const mode_t mode = file_exists ? (file_stat.st_mode & 0777) : 0666;

    std::string temp_name;
    int fd = -1;
    while (true) {
        temp_name =
            fmt::format("{}.tmp.{}.{}", file_name, getpid(), next_temp_file_id.fetch_add(1, std::memory_order_relaxed));
        fd = open(temp_name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
        if (fd != -1) {
            break;
        }
        TT_FATAL(
            errno == EEXIST,
            "Cannot create a temporary file next to \"{}\": errno={} \"{}\"",
            file_name,
            errno,
            strerror(errno));
    }
    auto remove_temp_file = ttsl::make_cleanup([&temp_name]() { unlink(temp_name.c_str()); });
    // open() applies the umask to `mode`.
    if (file_exists && fchmod(fd, mode) != 0) {
        const int fchmod_errno = errno;
        close(fd);
        TT_THROW(
            "Cannot set the permissions of a temporary file next to \"{}\": errno={} \"{}\"",
            file_name,
            fchmod_errno,
            strerror(fchmod_errno));
    }

    auto close_file = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> file(fdopen(fd, "wb"), close_file);
    if (file == nullptr) {
        const int fdopen_errno = errno;
        close(fd);
        TT_THROW(
            "Cannot open a temporary file next to \"{}\" for writing: errno={} \"{}\"",
            file_name,
            fdopen_errno,
            strerror(fdopen_errno));
    }

    write_contents(file.get());
    // Close before publishing: a deferred write error (ENOSPC, a network file system) surfaces at fclose, and only a
    // fully written file may be renamed into place.
    TT_FATAL(fclose(file.release()) == 0, "Failed to write \"{}\": errno={} \"{}\"", file_name, errno, strerror(errno));
    TT_FATAL(
        rename(temp_name.c_str(), file_name.c_str()) == 0,
        "Failed to rename \"{}\" to \"{}\": errno={} \"{}\"",
        temp_name,
        file_name,
        errno,
        strerror(errno));
    std::move(remove_temp_file).cancel();
}

}  // namespace ttnn::tensor_file_io
