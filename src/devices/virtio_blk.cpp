// =============================================================================
// devices/virtio_blk.cpp — VirtIO-MMIO v2 Block Device Implementation
// =============================================================================

#include "devices/virtio_blk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr uint32_t kVirtioFeatureVersion1LoWord1 = 1U << 0;  // `VIRTIO_F_VERSION_1` (bit 32).

constexpr bool is_valid_access_size(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

constexpr uint64_t width_mask(uint8_t bytes) noexcept {
    return (bytes >= 8) ? ~uint64_t{0}
                        : ((uint64_t{1} << (static_cast<uint64_t>(bytes) * 8ULL)) - 1ULL);
}

void set_low_u32(uint64_t& reg, uint32_t lo) noexcept {
    reg = (reg & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(lo);
}

void set_high_u32(uint64_t& reg, uint32_t hi) noexcept {
    reg = (reg & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(hi) << 32);
}

}  // namespace

VirtioBlk::VirtioBlk(AddressSpace& bus, Plic& plic, uint32_t irq,
                     std::function<void(uint64_t paddr)> on_code_page_write)
    : bus_(bus), plic_(plic), irq_(irq), on_code_page_write_(std::move(on_code_page_write)) {}

bool VirtioBlk::attach_image(const std::string& path) {
    std::fstream stream(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!stream.is_open()) {
        return false;
    }

    stream.seekg(0, std::ios::end);
    const std::streampos end_pos = stream.tellg();
    if (end_pos < 0) {
        return false;
    }

    mem_image_.clear();
    file_stream_ = std::move(stream);
    disk_size_bytes_ = static_cast<uint64_t>(end_pos);
    return true;
}

void VirtioBlk::attach_memory_image(std::vector<uint8_t> data) {
    if (file_stream_.is_open()) {
        file_stream_.close();
    }
    disk_size_bytes_ = static_cast<uint64_t>(data.size());
    mem_image_ = std::move(data);
}

void VirtioBlk::reset_device() noexcept {
    status_ = 0U;
    device_features_sel_ = 0U;
    driver_features_sel_ = 0U;
    driver_features_ = {};
    queue_sel_ = 0U;
    queue_num_ = 0U;
    queue_ready_ = false;
    queue_desc_ = 0ULL;
    queue_driver_ = 0ULL;
    queue_device_ = 0ULL;
    last_avail_idx_ = 0U;
    interrupt_status_ = 0U;
    plic_.set_irq(irq_, false);
}

void VirtioBlk::notify_code_pages(uint64_t paddr, size_t len) const {
    if (len == 0U || !on_code_page_write_) {
        return;
    }

    uint64_t page = paddr & ~kPageMask;
    const uint64_t last_page = (paddr + static_cast<uint64_t>(len) - 1ULL) & ~kPageMask;
    while (true) {
        if (bus_.is_code_page(page)) {
            on_code_page_write_(page);
        }
        if (page == last_page) {
            break;
        }
        page += kPageSize;
    }
}

bool VirtioBlk::dma_read(uint64_t paddr, void* dst, size_t len) const {
    if (len == 0U) {
        return true;
    }

    const uint8_t* src = bus_.dram_host_ptr(paddr, len);
    if (src == nullptr) {
        return false;
    }

    std::memcpy(dst, src, len);
    return true;
}

bool VirtioBlk::dma_write(uint64_t paddr, const void* src, size_t len) {
    if (len == 0U) {
        return true;
    }

    uint8_t* dst = bus_.dram_host_ptr(paddr, len);
    if (dst == nullptr) {
        return false;
    }

    std::memcpy(dst, src, len);
    notify_code_pages(paddr, len);
    return true;
}

bool VirtioBlk::read_disk(uint64_t offset, uint8_t* dst, size_t len) {
    if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
        return false;
    }
    if (len == 0U) {
        return true;
    }

    if (!mem_image_.empty()) {
        std::memcpy(dst, mem_image_.data() + offset, len);
        return true;
    }

    if (file_stream_.is_open()) {
        file_stream_.clear();
        file_stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        file_stream_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len));
        return file_stream_.good();
    }

    return false;
}

bool VirtioBlk::write_disk(uint64_t offset, const uint8_t* src, size_t len) {
    if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
        return false;
    }
    if (len == 0U) {
        return true;
    }

    if (!mem_image_.empty()) {
        std::memcpy(mem_image_.data() + offset, src, len);
        return true;
    }

    if (file_stream_.is_open()) {
        file_stream_.clear();
        file_stream_.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
        file_stream_.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(len));
        return file_stream_.good();
    }

    return false;
}

void VirtioBlk::flush_disk() {
    if (file_stream_.is_open()) {
        file_stream_.flush();
    }
}

bool VirtioBlk::read_desc(uint16_t idx, VirtqDesc& out) const {
    if (idx >= queue_num_) {
        return false;
    }
    // Each `virtq_desc` is 16 bytes packed in guest little-endian DRAM.
    std::array<uint8_t, 16> raw{};
    if (!dma_read(queue_desc_ + static_cast<uint64_t>(idx) * 16ULL, raw.data(), raw.size())) {
        return false;
    }
    std::memcpy(&out.addr, raw.data() + 0U, sizeof(out.addr));
    std::memcpy(&out.len, raw.data() + 8U, sizeof(out.len));
    std::memcpy(&out.flags, raw.data() + 12U, sizeof(out.flags));
    std::memcpy(&out.next, raw.data() + 14U, sizeof(out.next));
    return true;
}

bool VirtioBlk::collect_chain(uint16_t head_idx, std::vector<VirtqDesc>& chain) const {
    chain.clear();
    uint16_t cur = head_idx;
    for (uint32_t step = 0U; step < queue_num_; ++step) {
        VirtqDesc desc{};
        if (!read_desc(cur, desc)) {
            return false;
        }
        chain.push_back(desc);
        if ((desc.flags & kDescFlagNext) == 0U) {
            return chain.size() >= 2U;
        }
        cur = desc.next;
        // Detect descriptor cycles exceeding `queue_num_`.
        if (step + 1U == queue_num_) {
            return false;
        }
    }

    return false;
}

uint8_t VirtioBlk::execute_blk_io(const BlkReqHeader& req, const std::vector<VirtqDesc>& chain,
                                  uint32_t& bytes_written) {
    if (req.type == kReqFlush) {
        flush_disk();
        return kStatusOk;
    }

    if (req.type != kReqIn && req.type != kReqOut) {
        return kStatusUnsupp;
    }

    const bool is_read = (req.type == kReqIn);
    const uint64_t max_sectors = disk_size_bytes_ / kSectorSize;
    if (req.sector > max_sectors) {
        return kStatusIoErr;
    }

    uint64_t disk_offset = req.sector * kSectorSize;
    for (size_t i = 1U; i + 1U < chain.size(); ++i) {
        const VirtqDesc& data_desc = chain[i];
        const bool desc_writable = (data_desc.flags & kDescFlagWrite) != 0U;
        if (desc_writable != is_read) {
            return kStatusIoErr;
        }
        if (disk_offset > disk_size_bytes_ || data_desc.len > disk_size_bytes_ - disk_offset) {
            return kStatusIoErr;
        }

        uint8_t* dram_ptr = bus_.dram_host_ptr(data_desc.addr, data_desc.len);
        if (dram_ptr == nullptr) {
            return kStatusIoErr;
        }

        if (is_read) {
            if (!read_disk(disk_offset, dram_ptr, data_desc.len)) {
                return kStatusIoErr;
            }
            notify_code_pages(data_desc.addr, data_desc.len);
            bytes_written += data_desc.len;
        } else {
            if (!write_disk(disk_offset, dram_ptr, data_desc.len)) {
                return kStatusIoErr;
            }
        }

        disk_offset += data_desc.len;
    }

    if (!is_read) {
        flush_disk();
    }
    return kStatusOk;
}

uint32_t VirtioBlk::process_chain(uint16_t head_idx) {
    std::vector<VirtqDesc> chain;
    chain.reserve(4U);
    if (!collect_chain(head_idx, chain)) {
        return 0U;
    }

    const VirtqDesc& status_desc = chain.back();
    if ((status_desc.flags & kDescFlagWrite) == 0U || status_desc.len < 1U) {
        return 0U;
    }

    uint8_t req_status = kStatusIoErr;
    uint32_t bytes_written = 0U;

    // Descriptor 0 must be device-readable and carry the 16-byte `virtio_blk_req`.
    const VirtqDesc& hdr_desc = chain.front();
    BlkReqHeader req{};
    if ((hdr_desc.flags & kDescFlagWrite) == 0U && hdr_desc.len >= 16U &&
        dma_read(hdr_desc.addr, &req, sizeof(req))) {
        req_status = execute_blk_io(req, chain, bytes_written);
    }

    if (dma_write(status_desc.addr, &req_status, 1U)) {
        bytes_written += 1U;
    }
    return bytes_written;
}

void VirtioBlk::process_queue() {
    if (!queue_ready_ || queue_num_ == 0U) {
        return;
    }

    // `avail->idx` lives at offset +2 in the Driver Area (`QueueDriver`).
    uint16_t avail_idx = 0U;
    if (!dma_read(queue_driver_ + 2ULL, &avail_idx, sizeof(avail_idx))) {
        return;
    }

    bool processed_any = false;
    while (last_avail_idx_ != avail_idx) {
        const uint16_t avail_slot =
            static_cast<uint16_t>(last_avail_idx_ % static_cast<uint16_t>(queue_num_));
        uint16_t head_idx = 0U;
        if (!dma_read(queue_driver_ + 4ULL + static_cast<uint64_t>(avail_slot) * 2ULL, &head_idx,
                      sizeof(head_idx))) {
            break;
        }
        ++last_avail_idx_;

        const uint32_t bytes_written = process_chain(head_idx);

        uint16_t used_idx = 0U;
        if (!dma_read(queue_device_ + 2ULL, &used_idx, sizeof(used_idx))) {
            break;
        }

        const uint16_t used_slot =
            static_cast<uint16_t>(used_idx % static_cast<uint16_t>(queue_num_));
        const uint64_t elem_paddr = queue_device_ + 4ULL + static_cast<uint64_t>(used_slot) * 8ULL;
        const uint32_t elem_id = static_cast<uint32_t>(head_idx);
        if (!dma_write(elem_paddr + 0ULL, &elem_id, sizeof(elem_id)) ||
            !dma_write(elem_paddr + 4ULL, &bytes_written, sizeof(bytes_written))) {
            break;
        }

        const uint16_t next_used_idx = static_cast<uint16_t>(used_idx + 1U);
        if (!dma_write(queue_device_ + 2ULL, &next_used_idx, sizeof(next_used_idx))) {
            break;
        }
        processed_any = true;
    }

    if (processed_any) {
        interrupt_status_ |= kIrqUsedRing;
        plic_.set_irq(irq_, true);
    }
}

uint64_t VirtioBlk::read(uint64_t offset, uint8_t size) {
    if (!is_valid_access_size(size) || offset >= kSize) {
        return 0ULL;
    }

    // Device-specific config space (`0x100..0x107`: 64-bit `capacity` in sectors).
    if (offset >= kRegConfigBase) {
        const uint64_t cfg_off = offset - kRegConfigBase;
        if (cfg_off >= 8ULL) {
            return 0ULL;
        }
        const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 8ULL - cfg_off));
        const uint64_t cap = capacity_sectors();
        return (cap >> (cfg_off * 8ULL)) & width_mask(avail);
    }

    if (size != 4U || (offset & 3ULL) != 0ULL) {
        return 0ULL;
    }

    switch (offset) {
        case kRegMagicValue:
            return static_cast<uint64_t>(kMagicValue);
        case kRegVersion:
            return static_cast<uint64_t>(kVersion);
        case kRegDeviceId:
            return static_cast<uint64_t>(kDeviceIdBlk);
        case kRegVendorId:
            return static_cast<uint64_t>(kVendorIdQemu);
        case kRegDeviceFeatures:
            if (device_features_sel_ == 1U) {
                return static_cast<uint64_t>(kVirtioFeatureVersion1LoWord1);
            }
            return 0ULL;
        case kRegQueueNumMax:
            return (queue_sel_ == 0U) ? static_cast<uint64_t>(kQueueNumMax) : 0ULL;
        case kRegQueueReady:
            return (queue_sel_ == 0U && queue_ready_) ? 1ULL : 0ULL;
        case kRegInterruptStatus:
            return static_cast<uint64_t>(interrupt_status_);
        case kRegStatus:
            return static_cast<uint64_t>(status_);
        case kRegConfigGeneration:
            return 0ULL;
        default:
            return 0ULL;
    }
}

void VirtioBlk::write(uint64_t offset, uint8_t size, uint64_t value) {
    if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kRegConfigBase) {
        return;
    }

    const uint32_t val32 = static_cast<uint32_t>(value);

    switch (offset) {
        case kRegDeviceFeaturesSel:
            device_features_sel_ = val32;
            return;

        case kRegDriverFeatures:
            if (driver_features_sel_ < driver_features_.size()) {
                driver_features_[driver_features_sel_] = val32;
            }
            return;

        case kRegDriverFeaturesSel:
            driver_features_sel_ = val32;
            return;

        case kRegQueueSel:
            queue_sel_ = val32;
            return;

        case kRegQueueNum:
            if (queue_sel_ == 0U && val32 > 0U && val32 <= kQueueNumMax) {
                queue_num_ = val32;
            }
            return;

        case kRegQueueReady:
            if (queue_sel_ == 0U) {
                queue_ready_ = (val32 & 1U) != 0U;
            }
            return;

        case kRegQueueNotify:
            if (val32 == 0U) {
                process_queue();
            }
            return;

        case kRegInterruptAck:
            interrupt_status_ &= ~val32;
            plic_.set_irq(irq_, interrupt_status_ != 0U);
            return;

        case kRegStatus:
            if (val32 == 0U) {
                reset_device();
                return;
            }
            status_ = val32 & 0xFFU;
            return;

        case kRegQueueDescLow:
            if (queue_sel_ == 0U) {
                set_low_u32(queue_desc_, val32);
            }
            return;

        case kRegQueueDescHigh:
            if (queue_sel_ == 0U) {
                set_high_u32(queue_desc_, val32);
            }
            return;

        case kRegQueueDriverLow:
            if (queue_sel_ == 0U) {
                set_low_u32(queue_driver_, val32);
            }
            return;

        case kRegQueueDriverHigh:
            if (queue_sel_ == 0U) {
                set_high_u32(queue_driver_, val32);
            }
            return;

        case kRegQueueDeviceLow:
            if (queue_sel_ == 0U) {
                set_low_u32(queue_device_, val32);
            }
            return;

        case kRegQueueDeviceHigh:
            if (queue_sel_ == 0U) {
                set_high_u32(queue_device_, val32);
            }
            return;

        default:
            return;
    }
}

}  // namespace prism
