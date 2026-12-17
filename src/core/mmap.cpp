#include "core/mmap.hpp"

#include "core/common.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace f8 {

MappedFile::MappedFile(const std::string& path) {
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    F8_CHECK(file != INVALID_HANDLE_VALUE, ("cannot open " + path).c_str());
    LARGE_INTEGER li;
    F8_CHECK(GetFileSizeEx(file, &li), "GetFileSizeEx failed");
    size_ = static_cast<uint64_t>(li.QuadPart);
    if (size_ == 0) {
        CloseHandle(file);
        return;  // empty file: valid() is true but data_ stays null
    }
    HANDLE map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) {
        CloseHandle(file);
        throw Error("CreateFileMapping failed for " + path);
    }
    auto* p = static_cast<uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    if (!p) {
        CloseHandle(map);
        CloseHandle(file);
        throw Error("MapViewOfFile failed for " + path);
    }
    data_ = p;
    map_handle_ = map;
    file_handle_ = file;
}

MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
    if (map_handle_) CloseHandle(map_handle_);
    if (file_handle_) CloseHandle(file_handle_);
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_),
      file_handle_(other.file_handle_), map_handle_(other.map_handle_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        this->~MappedFile();
        new (this) MappedFile(std::move(other));
    }
    return *this;
}

}  // namespace f8
