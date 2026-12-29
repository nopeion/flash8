#pragma once
// Read-only memory mapping (Windows + POSIX). Files can exceed available RAM: the OS
// pages in only what we touch, which is the basis of the NVMe tier.

#include <cstdint>
#include <string>

namespace f8 {

class MappedFile {
public:
    MappedFile() = default;
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }
    bool valid() const { return data_ != nullptr; }

private:
    uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;   // HANDLE
    void* map_handle_ = nullptr;    // HANDLE
#else
    int fd_ = -1;
#endif
};

}  // namespace f8
