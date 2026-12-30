// Passes bfp8 weights to the kernels as stored. extension::run of kohakutt 0.1.0 unpacks inputs with ktt::dense into a bf16 copy (twice the bytes to read).
// We replace that function's slot (one GOT entry) in this process's _ktt_native.so, and only return the stored handle for block float inputs while our launch runs.
// Every other call goes to the original function. This is enabled only for a verified build (build-id); otherwise bfp8 inputs are refused.
#include "stored_inputs.hpp"

#include <elf.h>
#include <link.h>

#include <cstring>

#include <ATen/core/dispatch/Dispatcher.h>

namespace ktt {
    struct TtStorage;
    TtStorage& storage_of(const at::Tensor& t);
}  // namespace ktt

namespace p150a {
    namespace {
        constexpr unsigned char kBuild[] = {0x9b, 0xb4, 0xca, 0xdc, 0xeb, 0x38, 0x17, 0xb0, 0xc1, 0x09, 0x12, 0x1d, 0xaa, 0x51, 0xde, 0xad, 0xc8, 0x12, 0xcc, 0xa5};
        constexpr const char* kDense = "_ZN3ktt5denseERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKN2at6TensorE";
        using Handle = std::shared_ptr<void>;  // The layout of shared_ptr is the same whatever type it holds
        using Dense = Handle (*)(const std::string&, const at::Tensor&);
        Dense original = nullptr;
        thread_local bool keep = false;

        // Start of TtStorage (checked by disassembly): handle, size vector.
        struct StorageHead {
            Handle handle;
            std::vector<int64_t> sizes;
        };
        const StorageHead& head_of(const at::Tensor& t) { return *reinterpret_cast<const StorageHead*>(&ktt::storage_of(t)); }

        Handle dense_or_stored(const std::string& name, const at::Tensor& t) {
            if (keep && block_format(t) == "bfp8") {
                TORCH_CHECK(lendable(t), "p150a_kernels: a bfp8 input must be a whole stored tensor");
                return head_of(t).handle;
            }
            return original(name, t);
        }

        int visit(dl_phdr_info* info, size_t, void* found) {
            if (!info->dlpi_name || !std::strstr(info->dlpi_name, "_ktt_native.so")) return 0;
            const ElfW(Dyn)* dyn = nullptr;
            bool build = false;
            for (int i = 0; i < info->dlpi_phnum; ++i) {
                const auto& p = info->dlpi_phdr[i];
                const auto* at = reinterpret_cast<const char*>(info->dlpi_addr + p.p_vaddr);
                if (p.p_type == PT_DYNAMIC) dyn = reinterpret_cast<const ElfW(Dyn)*>(at);
                if (p.p_type == PT_NOTE) {
                    for (const char *n = at, *end = at + p.p_memsz; n < end;) {
                        const auto* h = reinterpret_cast<const ElfW(Nhdr)*>(n);
                        const char* desc = n + sizeof(*h) + ((h->n_namesz + 3) & ~3u);
                        if (h->n_type == NT_GNU_BUILD_ID && h->n_descsz == sizeof(kBuild) && !std::memcmp(desc, kBuild, sizeof(kBuild))) build = true;
                        n = desc + ((h->n_descsz + 3) & ~3u);
                    }
                }
            }
            if (!dyn || !build) return 1;
            const ElfW(Rela)* rela = nullptr;
            const ElfW(Sym)* sym = nullptr;
            const char* str = nullptr;
            size_t size = 0;
            for (; dyn->d_tag != DT_NULL; ++dyn) {
                if (dyn->d_tag == DT_JMPREL) rela = reinterpret_cast<const ElfW(Rela)*>(dyn->d_un.d_ptr);
                if (dyn->d_tag == DT_PLTRELSZ) size = dyn->d_un.d_val;
                if (dyn->d_tag == DT_SYMTAB) sym = reinterpret_cast<const ElfW(Sym)*>(dyn->d_un.d_ptr);
                if (dyn->d_tag == DT_STRTAB) str = reinterpret_cast<const char*>(dyn->d_un.d_ptr);
            }
            for (size_t i = 0; rela && sym && str && i < size / sizeof(*rela); ++i) {
                if (!std::strcmp(str + sym[ELF64_R_SYM(rela[i].r_info)].st_name, kDense)) {
                    *static_cast<void***>(found) = reinterpret_cast<void**>(info->dlpi_addr + rela[i].r_offset);
                }
            }
            return 1;
        }

        bool install() {
            void** slot = nullptr;
            dl_iterate_phdr(visit, &slot);
            void* real = dlsym(RTLD_DEFAULT, kDense);
            if (!slot || !real) return false;
            original = reinterpret_cast<Dense>(real);
            __atomic_store_n(slot, reinterpret_cast<void*>(&dense_or_stored), __ATOMIC_RELEASE);
            return true;
        }
    }  // namespace

    std::string block_format(const at::Tensor& t) {
        static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("ktt::storage_format", "").typed<std::string(const at::Tensor&)>();
        auto f = op.call(t);
        return f == "bfp8" || f == "bfp4" ? f : "";
    }
    bool lendable(const at::Tensor& t) {
        const auto& head = head_of(t);
        return head.handle && at::IntArrayRef(head.sizes) == t.sizes() && t.storage_offset() == 0 && t.is_contiguous();
    }

    KeepStored::KeepStored(bool wanted) : before(keep) {
        static const bool ready = install();
        TORCH_CHECK(ready || !wanted, "p150a_kernels: bfp8 inputs are not supported on this kohakutt build");
        keep = wanted;
    }
    KeepStored::~KeepStored() { keep = before; }
}  // namespace p150a
