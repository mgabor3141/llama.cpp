#include "ggml-expert-store-v2.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#define XXH_STATIC_LINKING_ONLY
#include "xxhash.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <thread>
#include <fcntl.h>
#include <mutex>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <tuple>
#include <array>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct expert_arena {
    void * base;
    size_t size;
    size_t logical_size;
    size_t protected_bytes;
    size_t page;
    std::vector<uint8_t> resident;
    bool nohuge=false;
    std::mutex mu;
};

static std::atomic<size_t> g_arena_virtual{0}, g_arena_logical{0}, g_arena_populated{0}, g_arena_metadata{0}, g_arena_descriptors{0}, g_audit_protected{0};
static std::atomic<size_t> g_source_fds{0}, g_source_index{0}, g_source_hash_states{0};
static ggml_expert_store_repack_init_fn g_repack_init=nullptr;static ggml_expert_store_repack_set_fn g_repack_set=nullptr;
void ggml_expert_store_set_repack_hooks(ggml_expert_store_repack_init_fn i,ggml_expert_store_repack_set_fn s){g_repack_init=i;g_repack_set=s;}


static expert_arena * arena_of(ggml_backend_buffer_t b) { return (expert_arena *) b->context; }
static void range_pages(expert_arena * a, size_t off, size_t len, size_t & first, size_t & last) {
    if (off > a->size || len > a->size - off) GGML_ABORT("expert-store: range outside arena");
    first = off/a->page;
    last = len ? (off + len - 1)/a->page + 1 : first;
}
static bool resident_locked(expert_arena * a, size_t off, size_t len) {
    size_t first, last; range_pages(a, off, len, first, last);
    for (size_t i = first; i < last; ++i) if (!a->resident[i]) return false;
    return true;
}
static void require_tensor_range(ggml_backend_buffer_t b, const ggml_tensor * t, size_t off, size_t len, const char * op) {
    auto * a = arena_of(b);
    const uintptr_t base = (uintptr_t) a->base;
    const uintptr_t data = (uintptr_t) t->data;
    if (data < base || data - base > a->size || off > a->size - (data-base) || len > a->size-(data-base)-off) {
        GGML_ABORT("expert-store: %s outside store arena for tensor '%s'", op, t->name);
    }
    std::lock_guard<std::mutex> lock(a->mu);
    if (!resident_locked(a, data-base+off, len)) {
        GGML_ABORT("expert-store: %s overlaps a non-host-resident range for tensor '%s' (offset=%zu size=%zu)", op, t->name, off, len);
    }
}
static void arena_free(ggml_backend_buffer_t b) {
    auto * a = arena_of(b);
    size_t populated=0;for(size_t i=0;i<a->resident.size();++i)if(a->resident[i]){size_t begin=i*a->page;if(begin<a->logical_size)populated+=std::min(a->page,a->logical_size-begin);}
    g_arena_virtual-=a->size; g_arena_logical-=a->logical_size;
    g_arena_populated-=populated; g_arena_metadata-=a->resident.capacity(); g_arena_descriptors-=sizeof(expert_arena); g_audit_protected-=a->protected_bytes;
    munmap(a->base, a->size);
    delete a;
}
static void * arena_base(ggml_backend_buffer_t b) { return arena_of(b)->base; }
static enum ggml_status arena_init_tensor(ggml_backend_buffer_t, ggml_tensor * t) { return g_repack_init ? g_repack_init(t) : GGML_STATUS_SUCCESS; }
static void arena_memset(ggml_backend_buffer_t b, ggml_tensor * t, uint8_t v, size_t o, size_t n) { require_tensor_range(b,t,o,n,"memset"); memset((char*)t->data+o,v,n); }
static void arena_set(ggml_backend_buffer_t b, ggml_tensor * t, const void * p, size_t o, size_t n) { require_tensor_range(b,t,o,n,"set"); if(g_repack_set&&t->extra){if(o||n!=ggml_nbytes(t)||g_repack_set(t,p,n))GGML_ABORT("expert-store: repack set failed");}else memcpy((char*)t->data+o,p,n); }
static void arena_get(ggml_backend_buffer_t b, const ggml_tensor * t, void * p, size_t o, size_t n) { require_tensor_range(b,t,o,n,"get"); memcpy(p,(char*)t->data+o,n); }
static bool arena_cpy(ggml_backend_buffer_t b, const ggml_tensor * src, ggml_tensor * dst) {
    require_tensor_range(b,dst,0,ggml_nbytes(dst),"copy destination");
    if (!src->buffer || !ggml_backend_buffer_is_host(src->buffer)) return false;
    if (ggml_expert_store_is_buffer(src->buffer)) require_tensor_range(src->buffer,src,0,ggml_nbytes(src),"copy source");
    memcpy(dst->data,src->data,ggml_nbytes(dst)); return true;
}
static void arena_clear(ggml_backend_buffer_t b, uint8_t v) {
    auto * a=arena_of(b); std::lock_guard<std::mutex> lock(a->mu);
    if (!resident_locked(a,0,a->size)) GGML_ABORT("expert-store: clear overlaps non-host-resident pages");
    memset(a->base,v,a->size);
}
static const ggml_backend_buffer_i arena_i = { arena_free, arena_base, arena_init_tensor, arena_memset, arena_set, arena_get, nullptr, nullptr, arena_cpy, arena_clear, nullptr };
static ggml_backend_buffer_t arena_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t page=(size_t)sysconf(_SC_PAGESIZE);
    if (!size || size > SIZE_MAX-(page-1)) return nullptr;
    const size_t logical=(size+page-1)&~(page-1);
    size_t audit_pages=0; if(const char*e=getenv("LLAMA_EXPERT_STORE_PROTECT_PADDING_PAGES")) audit_pages=strtoull(e,nullptr,10);
    if(audit_pages>1024 || audit_pages>(SIZE_MAX-logical)/page) return nullptr;
    const size_t rounded=logical+audit_pages*page;
    void * p=mmap(nullptr,rounded,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p==MAP_FAILED) return nullptr;
    try {
        std::unique_ptr<expert_arena> a(new expert_arena{p,rounded,size,audit_pages*page,page,std::vector<uint8_t>(rounded/page,1),false,{}});
        if(audit_pages){if(mprotect((char*)p+logical,audit_pages*page,PROT_NONE)){munmap(p,rounded);return nullptr;}for(size_t i=logical/page;i<rounded/page;++i)a->resident[i]=0;}
        if(getenv("LLAMA_EXPERT_STORE_TEST_ARENA_ALLOC_THROW"))throw std::bad_alloc();
        ggml_backend_buffer_t buffer=ggml_backend_buffer_init(buft,arena_i,a.get(),rounded);
        if(!buffer){munmap(p,rounded);return nullptr;}
        a.release();
        g_arena_virtual+=rounded;g_arena_logical+=size;g_arena_populated+=size;g_arena_metadata+=rounded/page;g_arena_descriptors+=sizeof(expert_arena);g_audit_protected+=audit_pages*page;
        return buffer;
    } catch (...) { munmap(p,rounded); return nullptr; }
}
static size_t arena_alignment(ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); }
static size_t arena_max_size(ggml_backend_buffer_type_t) { return SIZE_MAX; }
static bool arena_host(ggml_backend_buffer_type_t) { return true; }
static const char * arena_name(ggml_backend_buffer_type_t) { return "ExpertStoreV2Host"; }

ggml_backend_buffer_type_t ggml_backend_expert_store_buffer_type(void) {
    static ggml_backend_buffer_type type = { { arena_name, arena_alloc, arena_alignment, arena_max_size, nullptr, arena_host }, nullptr, nullptr };
    return &type;
}
int ggml_expert_store_v2_enabled(void) { const char * e=getenv("LLAMA_EXPERT_STORE"); return e && !strcmp(e,"1"); }
int ggml_expert_store_is_buffer(const ggml_backend_buffer_t b) { return b && b->buft==ggml_backend_expert_store_buffer_type(); }
size_t ggml_expert_store_page_size(void) { return (size_t)sysconf(_SC_PAGESIZE); }
void ggml_expert_store_memory_report_get(ggml_expert_store_memory_report*r){if(!r)return;*r={g_arena_virtual.load(),g_arena_logical.load(),g_arena_populated.load(),g_arena_metadata.load(),g_arena_descriptors.load(),g_audit_protected.load(),g_source_fds.load(),g_source_index.load(),g_source_hash_states.load()};}
int ggml_expert_store_range_resident(const ggml_backend_buffer_t b,size_t o,size_t n) { if(!ggml_expert_store_is_buffer(b)) return 0; auto*a=arena_of(b); std::lock_guard<std::mutex> l(a->mu); return resident_locked(a,o,n); }
static size_t logical_page_bytes(const expert_arena * a,size_t page_index){size_t begin=page_index*a->page;if(begin>=a->logical_size)return 0;return std::min(a->page,a->logical_size-begin);}
int ggml_expert_store_prepare_host_write(ggml_backend_buffer_t b,size_t o,size_t n){if(!ggml_expert_store_is_buffer(b))return 0;auto*a=arena_of(b);size_t f,l;range_pages(a,o,n,f,l);std::lock_guard<std::mutex>lock(a->mu);return mprotect((char*)a->base+f*a->page,(l-f)*a->page,PROT_READ|PROT_WRITE)==0;}
int ggml_expert_store_publish_host_write(ggml_backend_buffer_t b,size_t o,size_t n){if(!ggml_expert_store_is_buffer(b))return 0;auto*a=arena_of(b);size_t f,l;range_pages(a,o,n,f,l);std::lock_guard<std::mutex>lock(a->mu);size_t added=0;for(size_t i=f;i<l;++i)if(!a->resident[i]){a->resident[i]=1;added+=logical_page_bytes(a,i);}g_arena_populated+=added;return 1;}
int ggml_expert_store_set_resident(ggml_backend_buffer_t b,size_t o,size_t n,int resident) {
    if (!ggml_expert_store_is_buffer(b)) return 0;
    auto * a=arena_of(b); size_t f,l; range_pages(a,o,n,f,l); if(f==l)return 1;
    const size_t po=f*a->page, pn=(l-f)*a->page;
    if(resident){if(!ggml_expert_store_prepare_host_write(b,o,n))return 0;return ggml_expert_store_publish_host_write(b,o,n);}
    std::lock_guard<std::mutex> lock(a->mu);
#ifdef MADV_NOHUGEPAGE
    if(!a->nohuge){if(madvise(a->base,a->size,MADV_NOHUGEPAGE))return 0;a->nohuge=true;}
#endif
    if(mprotect((char*)a->base+po,pn,PROT_NONE))return 0;
    size_t removed=0;for(size_t i=f;i<l;++i)if(a->resident[i]){a->resident[i]=0;removed+=logical_page_bytes(a,i);}g_arena_populated-=removed;
    if(madvise((char*)a->base+po,pn,MADV_DONTNEED))return 0;
    return 1;
}

struct ggml_expert_source { int fd; ggml_expert_source_identity id; };
ggml_expert_source * ggml_expert_source_open(const char * path){
    int fd=open(path,O_RDONLY|O_CLOEXEC); if(fd<0)return nullptr; struct stat st{}; if(fstat(fd,&st)){close(fd);return nullptr;}
    unsigned char kb[1024]; ssize_t n=pread(fd,kb,sizeof(kb),0); if(n<0){close(fd);return nullptr;}
    auto*s=new ggml_expert_source{fd,{(uint64_t)st.st_size,(int64_t)st.st_mtim.tv_sec,XXH3_64bits(kb,(size_t)n)}}; return s;
}
void ggml_expert_source_close(ggml_expert_source*s){if(s){close(s->fd);delete s;}}
int ggml_expert_source_identity_get(const ggml_expert_source*s,ggml_expert_source_identity*out){if(!s||!out)return 0;*out=s->id;return 1;}
int ggml_expert_source_read(ggml_expert_source*s,uint64_t off,void*dst,size_t n,uint64_t*h){if(!s||!dst||off>s->id.size||n>s->id.size-off)return 0;size_t done=0;while(done<n){ssize_t r=pread(s->fd,(char*)dst+done,n-done,(off_t)(off+done));if(r<=0)return 0;done+=(size_t)r;}if(h)*h=XXH3_64bits(dst,n);return 1;}

struct model_part { size_t file_idx; uint64_t offset; size_t size; };
struct model_bundle { std::vector<model_part> parts; XXH3_state_t * hash_state=nullptr; uint64_t xxh3=0; size_t bytes=0; int next_role=1; };
struct source_key_hash { size_t operator()(const std::pair<uint64_t,int64_t>&k)const{return (size_t)(k.first^(uint64_t)k.second*0x9e3779b97f4a7c15ULL);} };
struct ggml_expert_model_source { std::vector<int> fds; std::vector<uint64_t> sizes; std::vector<void*> capture_maps; std::unordered_map<std::pair<uint64_t,int64_t>,model_bundle,source_key_hash> bundles; std::set<std::tuple<size_t,uint64_t,size_t>> hashed_ranges; std::condition_variable range_cv; std::mutex mu; };
static bool pread_full(int fd, uint64_t off, void * dst, size_t n) {
    size_t done=0; while(done<n) { ssize_t r=pread(fd,(char*)dst+done,n-done,(off_t)(off+done)); if(r<=0)return false; done+=(size_t)r; } return true;
}
ggml_expert_model_source * ggml_expert_model_source_create(const int * fds,size_t n) {
    if(!fds||!n)return nullptr;
    auto*s=new ggml_expert_model_source;s->bundles.reserve(2048);
    for(size_t i=0;i<n;++i){int d=fcntl(fds[i],F_DUPFD_CLOEXEC,3);if(d<0){ggml_expert_model_source_destroy(s);return nullptr;}struct stat st{};if(fstat(d,&st)){close(d);ggml_expert_model_source_destroy(s);return nullptr;}void*map=mmap(nullptr,(size_t)st.st_size,PROT_READ,MAP_PRIVATE,d,0);if(map==MAP_FAILED){close(d);ggml_expert_model_source_destroy(s);return nullptr;}s->fds.push_back(d);s->sizes.push_back((uint64_t)st.st_size);s->capture_maps.push_back(map);++g_source_fds;}return s;
}
void ggml_expert_model_source_destroy(ggml_expert_model_source*s){if(s){for(size_t i=0;i<s->capture_maps.size();++i)if(s->capture_maps[i])munmap(s->capture_maps[i],(size_t)s->sizes[i]);for(int fd:s->fds){close(fd);--g_source_fds;}for(const auto&kv:s->bundles){g_source_index-=sizeof(kv.first)+sizeof(model_bundle)+kv.second.parts.capacity()*sizeof(model_part);if(kv.second.hash_state){XXH3_freeState(kv.second.hash_state);g_source_hash_states-=sizeof(XXH3_state_t);}}delete s;}}
int ggml_expert_model_source_add_bundle_ranges(ggml_expert_model_source*s,uint64_t owner,int64_t expert,const size_t fi[3],const uint64_t off[3],const size_t n[3]){
 if(!s||!fi||!off||!n)return 0;
 model_bundle b;XXH3_state_t*state=XXH3_createState();if(!state)return 0;g_source_hash_states+=sizeof(XXH3_state_t);if(XXH3_64bits_reset(state)!=XXH_OK){XXH3_freeState(state);g_source_hash_states-=sizeof(XXH3_state_t);return 0;}
 for(int r=0;r<3;++r){if(fi[r]>=s->fds.size()||!s->capture_maps[fi[r]]||off[r]>s->sizes[fi[r]]||n[r]>s->sizes[fi[r]]-off[r]||!n[r]||XXH3_64bits_update(state,(const char*)s->capture_maps[fi[r]]+off[r],n[r])!=XXH_OK){XXH3_freeState(state);g_source_hash_states-=sizeof(XXH3_state_t);return 0;}b.parts.push_back({fi[r],off[r],n[r]});b.bytes+=n[r];}
 b.xxh3=XXH3_64bits_digest(state);b.next_role=4;XXH3_freeState(state);g_source_hash_states-=sizeof(XXH3_state_t);std::lock_guard<std::mutex>l(s->mu);auto key=std::make_pair(owner,expert);auto ok=s->bundles.emplace(key,std::move(b)).second;if(ok){auto&i=s->bundles.find(key)->second;g_source_index+=sizeof(key)+sizeof(model_bundle)+i.parts.capacity()*sizeof(model_part);}return ok;
}
int ggml_expert_model_source_mark_range_hashed(ggml_expert_model_source*s,size_t fi,uint64_t off,size_t n){if(!s)return 0;{std::lock_guard<std::mutex>l(s->mu);s->hashed_ranges.emplace(fi,off,n);}s->range_cv.notify_all();return 1;}
int ggml_expert_model_source_wait_release_range(ggml_expert_model_source*s,size_t fi,uint64_t off,size_t n){if(!s||fi>=s->capture_maps.size())return 0;{std::unique_lock<std::mutex>l(s->mu);s->range_cv.wait(l,[&]{return s->hashed_ranges.count({fi,off,n})!=0;});}const size_t page=(size_t)sysconf(_SC_PAGESIZE);const uint64_t begin=off&~(uint64_t)(page-1);const uint64_t end=(off+n+page-1)&~(uint64_t)(page-1);return madvise((char*)s->capture_maps[fi]+begin,(size_t)(end-begin),MADV_DONTNEED)==0;}
const void*ggml_expert_model_source_capture_data(ggml_expert_model_source*s,size_t fi,uint64_t off,size_t n){if(!s||fi>=s->capture_maps.size()||!s->capture_maps[fi]||off>s->sizes[fi]||n>s->sizes[fi]-off)return nullptr;return(const char*)s->capture_maps[fi]+off;}
int ggml_expert_model_source_finish_capture(ggml_expert_model_source*s){if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);for(size_t i=0;i<s->capture_maps.size();++i)if(s->capture_maps[i]){if(munmap(s->capture_maps[i],(size_t)s->sizes[i]))return 0;s->capture_maps[i]=nullptr;}return 1;}
int ggml_expert_model_source_add_part(ggml_expert_model_source*s,uint64_t owner,int64_t expert,int role,size_t fi,uint64_t off,size_t n,const void*data){
 if(!s||role<1||role>3||fi>=s->fds.size()||!data||!n)return 0;
 if(off>s->sizes[fi]||n>s->sizes[fi]-off)return 0;
 auto key=std::make_pair(owner,expert);model_bundle*bp=nullptr;{
 std::lock_guard<std::mutex>l(s->mu);auto it=s->bundles.find(key);bool fresh=it==s->bundles.end();if(fresh&&role!=1)return 0;if(fresh)it=s->bundles.emplace(key,model_bundle{}).first;auto&b=it->second;if(role!=b.next_role)return 0;size_t old=b.parts.capacity();b.parts.push_back({fi,off,n});b.bytes+=n;if(fresh){g_source_index+=sizeof(key)+sizeof(model_bundle);b.hash_state=XXH3_createState();if(!b.hash_state||XXH3_64bits_reset(b.hash_state)!=XXH_OK){s->bundles.erase(it);return 0;}g_source_hash_states+=sizeof(XXH3_state_t);}g_source_index+=(b.parts.capacity()-old)*sizeof(model_part);++b.next_role;bp=&b;}
 if(XXH3_64bits_update(bp->hash_state,data,n)!=XXH_OK)return 0;
 bp->xxh3=XXH3_64bits_digest(bp->hash_state);if(role==3){XXH3_freeState(bp->hash_state);bp->hash_state=nullptr;g_source_hash_states-=sizeof(XXH3_state_t);}return 1;}
int ggml_expert_model_source_recovery_read(ggml_expert_model_source*s,uint64_t owner,int64_t expert,void*dst,size_t cap,size_t*out){
    if(!s||!dst)return 0;
    std::lock_guard<std::mutex>l(s->mu);auto it=s->bundles.find({owner,expert});if(it==s->bundles.end()||it->second.parts.size()!=3||cap<it->second.bytes)return 0;size_t at=0;
    for(const auto&p:it->second.parts){if(!pread_full(s->fds[p.file_idx],p.offset,(char*)dst+at,p.size))return 0;at+=p.size;}uint64_t got=XXH3_64bits(dst,at);if(got!=it->second.xxh3){fprintf(stderr,"expert-store: recovery hash mismatch owner=%llu expert=%lld expected=%016llx got=%016llx\n",(unsigned long long)owner,(long long)expert,(unsigned long long)it->second.xxh3,(unsigned long long)got);return 0;}if(out)*out=at;return 1;
}
int ggml_expert_model_source_validate_all(ggml_expert_model_source*s,size_t*out){if(!s)return 0;std::vector<std::pair<uint64_t,int64_t>>keys;size_t max=0;{std::lock_guard<std::mutex>l(s->mu);for(auto&kv:s->bundles){keys.push_back(kv.first);max=std::max(max,kv.second.bytes);}}std::vector<unsigned char>data(max);size_t count=0;for(auto&k:keys){size_t got=0;if(!ggml_expert_model_source_recovery_read(s,k.first,k.second,data.data(),data.size(),&got))return 0;++count;}if(out)*out=count;return 1;}
size_t ggml_expert_model_source_bundle_count(const ggml_expert_model_source*s){return s?s->bundles.size():0;}

struct placement_copy { uint64_t id=0,generation=0; ggml_expert_store_tier tier=GGML_EXPERT_STORE_HOST; std::array<void*,3> parts{}; uint32_t pins=0; bool retired=false,verified=true; };
struct placement_bundle { std::array<const void*,3> tensors{}; std::array<void*,3> canonical{}; std::array<size_t,3> bytes{}; std::array<ggml_backend_buffer_t,3> buffers{}; std::array<size_t,3> offsets{}; uint64_t generation=1,authority=0; std::vector<placement_copy> copies; bool preparing=false; ggml_expert_store_ticket prepared{}; };
struct model_placement { std::mutex mu; bool closed=false; std::set<const void*> expected,registered; std::map<std::pair<int32_t,int64_t>,placement_bundle> bundles; uint64_t next_copy=1,next_ticket=1; };
static std::mutex g_models_mu;
static std::map<const void*,std::shared_ptr<model_placement>> g_models;
static std::shared_ptr<model_placement> get_model(const void*m){std::lock_guard<std::mutex>l(g_models_mu);auto i=g_models.find(m);return i==g_models.end()?nullptr:i->second;}
size_t ggml_expert_store_model_count(void){std::lock_guard<std::mutex>l(g_models_mu);return g_models.size();}
int ggml_expert_store_model_begin(const void*m){if(!m)return 0;std::lock_guard<std::mutex>l(g_models_mu);return g_models.emplace(m,std::make_shared<model_placement>()).second;}
void ggml_expert_store_model_end(const void*m){
    if(const ggml_expert_store_gpu_hooks*h=ggml_expert_store_gpu_hooks_get();h&&h->release)h->release(m);
    // Teardown waits for outstanding read pins: a pin is a promise that its
    // bytes stay valid until unpin, so the placement table must outlive it.
    auto s=get_model(m);
    if(s){
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        for(;;){
            {std::lock_guard<std::mutex>l(s->mu);uint32_t pins=0;for(auto&kv:s->bundles)for(auto&c:kv.second.copies)pins+=c.pins;if(!pins)break;}
            if(std::chrono::steady_clock::now()>deadline)GGML_ABORT("expert-store: model teardown with outstanding pins after 30 s");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    std::lock_guard<std::mutex>l(g_models_mu);g_models.erase(m);
}
int ggml_expert_store_expect_tensor(const void*m,const void*t){auto s=get_model(m);if(!s||!t)return 0;std::lock_guard<std::mutex>l(s->mu);if(s->closed)return 0;return s->expected.insert(t).second;}
int ggml_expert_store_register_bundle(const void*m,int32_t layer,int64_t expert,const int roles[3],const void*const tensors[3],void*const canonical[3],const size_t bytes[3],const ggml_backend_buffer_t buffers[3],const size_t offsets[3]){auto s=get_model(m);if(!s||!roles||!tensors||!canonical||!bytes)return 0;std::lock_guard<std::mutex>l(s->mu);if(s->closed||roles[0]!=1||roles[1]!=2||roles[2]!=3)return 0;for(int i=0;i<3;++i)if(!tensors[i]||!canonical[i]||!bytes[i]||!s->expected.count(tensors[i]))return 0;if(tensors[0]==tensors[1]||tensors[0]==tensors[2]||tensors[1]==tensors[2])return 0;auto key=std::make_pair(layer,expert);if(s->bundles.count(key))return 0;placement_bundle b;b.tensors={tensors[0],tensors[1],tensors[2]};b.canonical={canonical[0],canonical[1],canonical[2]};b.bytes={bytes[0],bytes[1],bytes[2]};if(buffers){b.buffers={buffers[0],buffers[1],buffers[2]};b.offsets={offsets[0],offsets[1],offsets[2]};}b.authority=s->next_copy;b.copies.push_back({s->next_copy++,1,GGML_EXPERT_STORE_HOST,b.canonical,0,false,true});s->bundles.emplace(key,std::move(b));for(int j=0;j<3;++j)s->registered.insert(tensors[j]);return 1;}
int ggml_expert_store_audit_hole(const void*m,int32_t layer,int64_t expert){auto s=get_model(m);if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;for(int r=0;r<3;++r)if(!i->second.buffers[r]||!ggml_expert_store_set_resident(i->second.buffers[r],i->second.offsets[r],i->second.bytes[r],0))return 0;for(auto&c:i->second.copies)if(c.id==i->second.authority)c.verified=false;return 1;}
int ggml_expert_store_registration_is_complete(const void*m){auto s=get_model(m);if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);return s->expected==s->registered;}
int ggml_expert_store_registration_validate_model(const void*m){auto s=get_model(m);if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);s->closed=true;return s->expected==s->registered;}
int ggml_expert_store_pin_tensor_read(const void*tensor,int64_t expert,ggml_expert_store_pin*p,int*role){
 if(!tensor||!p||!role)return 0;
 std::vector<std::shared_ptr<model_placement>>models;{std::lock_guard<std::mutex>l(g_models_mu);for(auto&kv:g_models)models.push_back(kv.second);}
 for(auto&s:models){std::lock_guard<std::mutex>l(s->mu);if(!s->closed||!s->registered.count(tensor))continue;for(auto&be:s->bundles){if(be.first.second!=expert)continue;for(int r=0;r<3;++r){if(be.second.tensors[r]!=tensor)continue;for(auto&c:be.second.copies){if(c.id!=be.second.authority||c.retired||!c.verified)continue;++c.pins;p->layer=be.first.first;p->expert=expert;p->copy_id=c.id;p->generation=c.generation;p->tier=c.tier;for(int j=0;j<3;++j){p->parts[j]=c.parts[j];p->part_bytes[j]=be.second.bytes[j];if(!p->parts[j]){--c.pins;return 0;}}*role=r;return 1;}}}}
 return 0;
}
int ggml_expert_store_pin_read(const void*m,int32_t layer,int64_t expert,ggml_expert_store_pin*p){auto s=get_model(m);if(!s||!p)return 0;std::lock_guard<std::mutex>l(s->mu);if(!s->closed)return 0;auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;for(auto&c:i->second.copies)if(c.id==i->second.authority&&!c.retired&&c.verified){++c.pins;p->layer=layer;p->expert=expert;p->copy_id=c.id;p->generation=c.generation;p->tier=c.tier;for(int j=0;j<3;++j){p->parts[j]=c.parts[j];p->part_bytes[j]=i->second.bytes[j];if(!p->parts[j]){--c.pins;return 0;}}return 1;}return 0;}
int ggml_expert_store_unpin_read(const void*m,const ggml_expert_store_pin*p){if(!p)return 0;std::vector<std::shared_ptr<model_placement>>models;if(m){auto s=get_model(m);if(s)models.push_back(s);}else{std::lock_guard<std::mutex>l(g_models_mu);for(auto&kv:g_models)models.push_back(kv.second);}for(auto&s:models){std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({p->layer,p->expert});if(i==s->bundles.end())continue;for(auto&c:i->second.copies)if(c.id==p->copy_id&&c.generation==p->generation&&c.tier==p->tier&&c.pins){--c.pins;return 1;}}return 0;}
int ggml_expert_store_prepare_copy(const void*m,int32_t layer,int64_t expert,ggml_expert_store_tier tier,void*const parts[3],ggml_expert_store_ticket*t){auto s=get_model(m);if(!s||!parts||!t)return 0;for(int j=0;j<3;++j)if(!parts[j])return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({layer,expert});if(i==s->bundles.end()||i->second.preparing)return 0;auto&b=i->second;b.preparing=true;b.prepared={layer,expert,b.generation,s->next_ticket++,tier,{parts[0],parts[1],parts[2]}};*t=b.prepared;return 1;}
static bool ticket_eq(const ggml_expert_store_ticket&a,const ggml_expert_store_ticket&b){return a.layer==b.layer&&a.expert==b.expert&&a.generation==b.generation&&a.serial==b.serial&&a.tier==b.tier;}
static int publish_copy_impl(const void*m,const ggml_expert_store_ticket*t,bool keep_host){auto s=get_model(m);if(!s||!t)return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({t->layer,t->expert});if(i==s->bundles.end())return 0;auto&b=i->second;if(!b.preparing||!ticket_eq(b.prepared,*t)||b.generation!=t->generation)return 0;if(t->tier==GGML_EXPERT_STORE_HOST)for(int r=0;r<3;++r)if(b.buffers[r]&&!ggml_expert_store_publish_host_write(b.buffers[r],b.offsets[r],b.bytes[r]))return 0;if(keep_host){// dual-readable publish is only defined for DEVICE over HOST authority
 if(t->tier!=GGML_EXPERT_STORE_DEVICE)return 0;bool host_auth=false;for(auto&c:b.copies)if(c.id==b.authority&&c.tier==GGML_EXPERT_STORE_HOST&&!c.retired)host_auth=true;if(!host_auth)return 0;}else{for(auto&c:b.copies)if(c.id==b.authority)c.retired=true;}++b.generation;b.authority=s->next_copy;b.copies.push_back({s->next_copy++,b.generation,t->tier,{t->parts[0],t->parts[1],t->parts[2]},0,false,true});b.preparing=false;return 1;}
int ggml_expert_store_publish_copy(const void*m,const ggml_expert_store_ticket*t){return publish_copy_impl(m,t,false);}
int ggml_expert_store_publish_copy_keep_host(const void*m,const ggml_expert_store_ticket*t){return publish_copy_impl(m,t,true);}
int ggml_expert_store_pin_tensor_read_tier(const void*tensor,int64_t expert,ggml_expert_store_tier tier,ggml_expert_store_pin*p,int*role){
 if(!tensor||!p||!role)return 0;
 std::vector<std::shared_ptr<model_placement>>models;{std::lock_guard<std::mutex>l(g_models_mu);for(auto&kv:g_models)models.push_back(kv.second);}
 for(auto&s:models){std::lock_guard<std::mutex>l(s->mu);if(!s->closed||!s->registered.count(tensor))continue;for(auto&be:s->bundles){if(be.first.second!=expert)continue;for(int r=0;r<3;++r){if(be.second.tensors[r]!=tensor)continue;placement_copy*best=nullptr;for(auto&c:be.second.copies){if(c.retired||!c.verified||c.tier!=tier)continue;if(!best||c.id==be.second.authority)best=&c;}if(!best)return 0;++best->pins;p->layer=be.first.first;p->expert=expert;p->copy_id=best->id;p->generation=best->generation;p->tier=best->tier;for(int j=0;j<3;++j){p->parts[j]=best->parts[j];p->part_bytes[j]=be.second.bytes[j];if(!p->parts[j]){--best->pins;return 0;}}*role=r;return 1;}}}
 return 0;
}
int ggml_expert_store_cancel_copy(const void*m,const ggml_expert_store_ticket*t){auto s=get_model(m);if(!s||!t)return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({t->layer,t->expert});if(i==s->bundles.end()||!i->second.preparing||!ticket_eq(i->second.prepared,*t))return 0;i->second.preparing=false;return 1;}
int ggml_expert_store_try_reclaim(const void*m,int32_t layer,int64_t expert){auto s=get_model(m);if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;auto&b=i->second;for(auto&c:b.copies)if(c.retired&&!c.pins&&c.tier==GGML_EXPERT_STORE_HOST)for(int r=0;r<3;++r)if(b.buffers[r]&&!ggml_expert_store_set_resident(b.buffers[r],b.offsets[r],b.bytes[r],0))return 0;auto&v=b.copies;v.erase(std::remove_if(v.begin(),v.end(),[](const placement_copy&c){return c.retired&&!c.pins;}),v.end());return 1;}
int ggml_expert_store_try_prepare_canonical_host(const void*m,int32_t layer,int64_t expert,ggml_expert_store_ticket*t){auto s=get_model(m);if(!s||!t)return 0;std::array<void*,3>parts{};{std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;for(const auto&c:i->second.copies)if(c.tier==GGML_EXPERT_STORE_HOST&&c.retired&&c.pins)return 0;for(int r=0;r<3;++r)if(i->second.buffers[r]&&!ggml_expert_store_prepare_host_write(i->second.buffers[r],i->second.offsets[r],i->second.bytes[r]))return 0;parts=i->second.canonical;}void*raw[3]={parts[0],parts[1],parts[2]};return ggml_expert_store_prepare_copy(m,layer,expert,GGML_EXPERT_STORE_HOST,raw,t);}

int ggml_expert_store_demote_device_authority(const void*m,int32_t layer,int64_t expert){
    auto s=get_model(m);if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);
    auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;auto&b=i->second;
    placement_copy*dev=nullptr,*host=nullptr;
    for(auto&c:b.copies){
        if(c.id==b.authority&&c.tier==GGML_EXPERT_STORE_DEVICE&&!c.retired)dev=&c;
        if(c.tier==GGML_EXPERT_STORE_HOST&&!c.retired&&c.verified)host=&c;
    }
    if(!dev||!host||dev->pins)return 0;
    b.authority=host->id;++b.generation;
    const uint64_t dev_id=dev->id;
    b.copies.erase(std::remove_if(b.copies.begin(),b.copies.end(),
        [dev_id](const placement_copy&c){return c.id==dev_id;}),b.copies.end());
    return 1;
}
int ggml_expert_store_debug_bundle(const void*m,int32_t layer,int64_t expert,ggml_expert_store_bundle_debug*out){
    auto s=get_model(m);if(!s||!out)return 0;std::lock_guard<std::mutex>l(s->mu);
    auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;const auto&b=i->second;
    *out={};out->authority_tier=-1;out->generation=b.generation;out->authority_copy_id=b.authority;out->preparing=b.preparing;
    for(const auto&c:b.copies){++out->n_copies;out->pins_total+=c.pins;
        if(c.retired)++out->n_retired;else{++out->n_live;if(c.id==b.authority){++out->n_authority_live;out->authority_tier=(int32_t)c.tier;}}}
    return 1;
}
int ggml_expert_store_bundle_types(const void*m,int32_t layer,int64_t expert,int32_t types[3]){auto s=get_model(m);if(!s||!types)return 0;std::lock_guard<std::mutex>l(s->mu);auto i=s->bundles.find({layer,expert});if(i==s->bundles.end())return 0;for(int r=0;r<3;++r){const ggml_tensor*t=(const ggml_tensor*)i->second.tensors[r];if(!t)return 0;types[r]=(int32_t)t->type;}return 1;}
int ggml_expert_store_admit_gpu_rows(int rows,int prefill,int device_only,double cpu_row_us,const ggml_expert_store_admission_costs*c){ if(rows<=0)return 0;if(prefill||device_only)return 1;if(!c||!(cpu_row_us>0))return 0;static const int a[4]={1,8,32,64};double fixed=c->fixed_us[0];if(rows>=64)fixed=c->fixed_us[3];else for(int i=1;i<4;++i)if(rows<=a[i]){double f=(double)(rows-a[i-1])/(a[i]-a[i-1]);fixed=c->fixed_us[i-1]+f*(c->fixed_us[i]-c->fixed_us[i-1]);break;}return rows*cpu_row_us>fixed;}
void ggml_expert_store_admission_env(ggml_expert_store_admission_costs*costs,double*cpu_gbps){
    // Defaults are the measured M2 microbench C_fix table (docs/M2-MICROBENCH.md).
    // Parsed on every call (cheap, thread-0 only) so tests can vary the env;
    // malformed values fall back to the measured defaults.
    ggml_expert_store_admission_costs c{{16.468,26.154,61.459,108.521}};
    double bw=26.0;
    if(const char*e=getenv("LLAMA_EXPERT_STORE_CFIX_US")){
        double v[4];
        if(sscanf(e,"%lf,%lf,%lf,%lf",v,v+1,v+2,v+3)==4&&v[0]>0&&v[1]>0&&v[2]>0&&v[3]>0){
            for(int i=0;i<4;++i)c.fixed_us[i]=v[i];
        }
    }
    if(const char*e=getenv("LLAMA_EXPERT_STORE_CPU_GBPS")){double v=atof(e);if(v>0)bw=v;}
    if(costs)*costs=c;
    if(cpu_gbps)*cpu_gbps=bw;
}

struct ggml_expert_store_lifecycle {
    std::mutex mu; std::condition_variable cv;
    bool node_live=false, released=false;
};
ggml_expert_store_lifecycle*ggml_expert_store_lifecycle_init(void){return new(std::nothrow) ggml_expert_store_lifecycle;}
void ggml_expert_store_lifecycle_free(ggml_expert_store_lifecycle*lc){delete lc;}
int ggml_expert_store_lifecycle_node_begin(ggml_expert_store_lifecycle*lc){
    if(!lc)return 0;std::lock_guard<std::mutex>l(lc->mu);
    if(lc->released||lc->node_live)return 0;
    lc->node_live=true;return 1;
}
void ggml_expert_store_lifecycle_node_end(ggml_expert_store_lifecycle*lc){
    if(!lc)return;{std::lock_guard<std::mutex>l(lc->mu);lc->node_live=false;}lc->cv.notify_all();
}
void ggml_expert_store_lifecycle_release_drain(ggml_expert_store_lifecycle*lc){
    if(!lc)return;std::unique_lock<std::mutex>l(lc->mu);
    lc->released=true; // no new nodes
    lc->cv.wait(l,[lc]{return !lc->node_live;});
}
int ggml_expert_store_lifecycle_released(const ggml_expert_store_lifecycle*lc){
    if(!lc)return 1;std::lock_guard<std::mutex>l(const_cast<ggml_expert_store_lifecycle*>(lc)->mu);return lc->released;
}
void ggml_expert_store_lifecycle_reset(ggml_expert_store_lifecycle*lc){
    if(!lc)return;std::lock_guard<std::mutex>l(lc->mu);lc->released=false;lc->node_live=false;
}

void ggml_expert_store_slot_txn_reset(ggml_expert_store_slot_txn*t){if(t){t->stage=GGML_EXPERT_STORE_SLOT_FREE;t->verified=0;}}
int ggml_expert_store_slot_txn_reserve(ggml_expert_store_slot_txn*t){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_FREE)return 0;t->stage=GGML_EXPERT_STORE_SLOT_RESERVED;t->verified=0;return 1;}
int ggml_expert_store_slot_txn_upload_begin(ggml_expert_store_slot_txn*t){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_RESERVED)return 0;t->stage=GGML_EXPERT_STORE_SLOT_UPLOADING;return 1;}
int ggml_expert_store_slot_txn_upload_complete(ggml_expert_store_slot_txn*t,int verified){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_UPLOADING)return 0;if(!verified){t->stage=GGML_EXPERT_STORE_SLOT_RESERVED;t->verified=0;return 0;}t->stage=GGML_EXPERT_STORE_SLOT_UPLOADED;t->verified=1;return 1;}
int ggml_expert_store_slot_txn_publish(ggml_expert_store_slot_txn*t){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_UPLOADED||!t->verified)return 0;t->stage=GGML_EXPERT_STORE_SLOT_PUBLISHED;return 1;}
int ggml_expert_store_slot_txn_retire(ggml_expert_store_slot_txn*t){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_PUBLISHED)return 0;t->stage=GGML_EXPERT_STORE_SLOT_DRAINING;return 1;}
int ggml_expert_store_slot_txn_reuse(ggml_expert_store_slot_txn*t,uint32_t outstanding_pins){if(!t||t->stage!=GGML_EXPERT_STORE_SLOT_DRAINING||outstanding_pins)return 0;t->stage=GGML_EXPERT_STORE_SLOT_FREE;t->verified=0;return 1;}

static ggml_expert_store_gpu_hooks g_gpu_hooks;static std::atomic<bool> g_gpu_hooks_set{false};
void ggml_expert_store_set_gpu_hooks(const ggml_expert_store_gpu_hooks*h){if(h){g_gpu_hooks=*h;g_gpu_hooks_set=true;}else g_gpu_hooks_set=false;}
const ggml_expert_store_gpu_hooks*ggml_expert_store_gpu_hooks_get(void){return g_gpu_hooks_set?&g_gpu_hooks:nullptr;}
static ggml_expert_model_source * g_gpu_source = nullptr;
ggml_expert_model_source * ggml_expert_store_v2_gpu_source(void){return g_gpu_source;}
int ggml_expert_store_v2_post_reserve(const void*model,int32_t n_layers,int64_t n_experts,ggml_expert_model_source*source){const ggml_expert_store_gpu_hooks*h=ggml_expert_store_gpu_hooks_get();if(!h||!h->post_reserve)return 1;g_gpu_source=source;const int ok=h->post_reserve(model,n_layers,n_experts);g_gpu_source=nullptr;return ok;}

static int m2_repin_host(const void*tensor,int expert,ggml_expert_store_pin*pin,int*role){
    ggml_expert_store_pin host_pin;int host_role;
    if(!ggml_expert_store_pin_tensor_read_tier(tensor,expert,GGML_EXPERT_STORE_HOST,&host_pin,&host_role))return 0;
    ggml_expert_store_unpin_read(nullptr,pin);*pin=host_pin;*role=host_role;return 1;
}
int ggml_expert_store_m2_admit(const void*tensor,int n_as,const int64_t*counts,ggml_expert_store_pin*pins,int*roles,const unsigned char*valid,size_t expert_bytes,int prefill,int64_t*out_gpu_rows){
    int64_t gpu_rows=0;int gpu_experts=0;
    for(int e=0;e<n_as;++e)if(counts[e]>0&&valid[e]&&pins[e].tier==GGML_EXPERT_STORE_DEVICE){gpu_rows+=counts[e];++gpu_experts;}
    if(out_gpu_rows)*out_gpu_rows=gpu_rows;
    if(gpu_rows==0)return 0;
    if(gpu_rows<=GGML_EXPERT_STORE_V2_MAX_GPU_ROWS){
        ggml_expert_store_admission_costs costs;double bw=0;ggml_expert_store_admission_env(&costs,&bw);
        // CPU alternative streams each GPU-set expert part once per node.
        const double cpu_row_us=((double)expert_bytes*gpu_experts)/(bw*1000.0*(double)gpu_rows);
        if(ggml_expert_store_admit_gpu_rows((int)gpu_rows,prefill,0,cpu_row_us,&costs))return 1;
        // Below the measured crossover: host-preferred execution; device-only
        // bundles (no live host copy) force dispatch (design r3 §5.4).
        int device_only=0;
        for(int e=0;e<n_as;++e){
            if(!(counts[e]>0&&valid[e]&&pins[e].tier==GGML_EXPERT_STORE_DEVICE))continue;
            if(!m2_repin_host(tensor,e,&pins[e],&roles[e]))device_only=1;
        }
        if(!device_only)return 0;
        if(out_gpu_rows){*out_gpu_rows=0;for(int e=0;e<n_as;++e)if(counts[e]>0&&valid[e]&&pins[e].tier==GGML_EXPERT_STORE_DEVICE)*out_gpu_rows+=counts[e];}
        return 1;
    }
    // Oversized GPU set (large prefill node): whole node on CPU when host
    // copies exist; otherwise the caller must fail closed.
    return ggml_expert_store_m2_host_plan(tensor,n_as,counts,pins,roles,valid)?0:-1;
}
int ggml_expert_store_m2_host_plan(const void*tensor,int n_as,const int64_t*counts,ggml_expert_store_pin*pins,int*roles,const unsigned char*valid){
    for(int e=0;e<n_as;++e){
        if(!(counts[e]>0&&valid[e]&&pins[e].tier!=GGML_EXPERT_STORE_HOST))continue;
        if(!m2_repin_host(tensor,e,&pins[e],&roles[e]))return 0;
    }
    return 1;
}
