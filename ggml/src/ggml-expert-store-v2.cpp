#include "ggml-expert-store-v2.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#define XXH_STATIC_LINKING_ONLY
#include "xxhash.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <map>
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
    std::mutex mu;
};

static std::atomic<size_t> g_arena_virtual{0}, g_arena_logical{0}, g_arena_populated{0}, g_arena_metadata{0}, g_arena_descriptors{0}, g_audit_protected{0};
static std::atomic<size_t> g_source_fds{0}, g_source_index{0}, g_source_hash_states{0};
static std::atomic<size_t> g_store_tensors{0};
static std::atomic<size_t> g_registered_tensors{0};
static std::atomic<bool> g_registration_closed{false};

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
    g_arena_virtual-=a->size; g_arena_logical-=a->logical_size;
    g_arena_populated-=a->logical_size; g_arena_metadata-=a->resident.capacity(); g_arena_descriptors-=sizeof(expert_arena); g_audit_protected-=a->protected_bytes;
    munmap(a->base, a->size);
    delete a;
}
static void * arena_base(ggml_backend_buffer_t b) { return arena_of(b)->base; }
static enum ggml_status arena_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    g_store_tensors.fetch_add(1, std::memory_order_relaxed);
    return GGML_STATUS_SUCCESS;
}
static void arena_memset(ggml_backend_buffer_t b, ggml_tensor * t, uint8_t v, size_t o, size_t n) { require_tensor_range(b,t,o,n,"memset"); memset((char*)t->data+o,v,n); }
static void arena_set(ggml_backend_buffer_t b, ggml_tensor * t, const void * p, size_t o, size_t n) { require_tensor_range(b,t,o,n,"set"); memcpy((char*)t->data+o,p,n); }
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
    const size_t page=(size_t)sysconf(_SC_PAGESIZE); const size_t logical=(size+page-1)&~(page-1);
    size_t audit_pages=0; if(const char*e=getenv("LLAMA_EXPERT_STORE_PROTECT_PADDING_PAGES")) audit_pages=strtoull(e,nullptr,10);
    if(audit_pages>1024 || audit_pages>(SIZE_MAX-logical)/page) GGML_ABORT("expert-store: invalid padding audit page count");
    const size_t rounded=logical+audit_pages*page;
    void * p=mmap(nullptr,rounded,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p==MAP_FAILED) return nullptr;
#ifdef MADV_NOHUGEPAGE
    (void)madvise(p,rounded,MADV_NOHUGEPAGE);
#endif
    auto * a=new expert_arena{p,rounded,size,audit_pages*page,page,std::vector<uint8_t>(rounded/page,1),{}};
    if(audit_pages){mprotect((char*)p+logical,audit_pages*page,PROT_NONE);for(size_t i=logical/page;i<rounded/page;++i)a->resident[i]=0;}
    g_arena_virtual+=rounded;g_arena_logical+=size;g_arena_populated+=size;g_arena_metadata+=a->resident.capacity();g_arena_descriptors+=sizeof(expert_arena);g_audit_protected+=a->protected_bytes;
    return ggml_backend_buffer_init(buft,arena_i,a,rounded);
}
static size_t arena_alignment(ggml_backend_buffer_type_t) { return (size_t)sysconf(_SC_PAGESIZE); }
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
int ggml_expert_store_set_resident(ggml_backend_buffer_t b,size_t o,size_t n,int resident) {
    if (!ggml_expert_store_is_buffer(b)) return 0;
    auto * a=arena_of(b); size_t f,l; range_pages(a,o,n,f,l); if(f==l)return 1;
    const size_t po=f*a->page, pn=(l-f)*a->page; std::lock_guard<std::mutex> lock(a->mu);
    if(resident) { if(mprotect((char*)a->base+po,pn,PROT_READ|PROT_WRITE)) return 0; }
    else { if(madvise((char*)a->base+po,pn,MADV_DONTNEED)||mprotect((char*)a->base+po,pn,PROT_NONE)) return 0; }
    for(size_t i=f;i<l;++i) a->resident[i]=resident?1:0;
    return 1;
}
void ggml_expert_store_registration_reset(void){g_store_tensors=0;g_registered_tensors=0;g_registration_closed=false;}
void ggml_expert_store_registration_note(size_t n){ if(g_registration_closed.load()) GGML_ABORT("expert-store: registration after graph fence"); g_registered_tensors.fetch_add(n); }
int ggml_expert_store_registration_complete(void){return g_store_tensors.load()>0&&g_store_tensors.load()==g_registered_tensors.load();}
int ggml_expert_store_registration_validate(void){g_registration_closed=true; if(g_store_tensors.load()!=g_registered_tensors.load()){fprintf(stderr,"expert-store: registration fence failed: tensors=%zu registered=%zu\n",g_store_tensors.load(),g_registered_tensors.load());return 0;} return 1;}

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
struct model_bundle { std::vector<model_part> parts; XXH3_state_t * hash_state = nullptr; uint64_t xxh3 = 0; size_t bytes = 0; };
struct ggml_expert_model_source { std::vector<int> fds; std::map<std::pair<uint64_t,int64_t>,model_bundle> bundles; std::mutex mu; };
static bool pread_full(int fd, uint64_t off, void * dst, size_t n) {
    size_t done=0; while(done<n) { ssize_t r=pread(fd,(char*)dst+done,n-done,(off_t)(off+done)); if(r<=0)return false; done+=(size_t)r; } return true;
}
ggml_expert_model_source * ggml_expert_model_source_create(const int * fds,size_t n) {
    if(!fds||!n)return nullptr;
    auto*s=new ggml_expert_model_source;
    for(size_t i=0;i<n;++i){int d=fcntl(fds[i],F_DUPFD_CLOEXEC,3);if(d<0){ggml_expert_model_source_destroy(s);return nullptr;}s->fds.push_back(d);++g_source_fds;}return s;
}
void ggml_expert_model_source_destroy(ggml_expert_model_source*s){if(s){for(int fd:s->fds){close(fd);--g_source_fds;}for(const auto&kv:s->bundles){g_source_index-=sizeof(kv.first)+sizeof(model_bundle)+kv.second.parts.capacity()*sizeof(model_part);XXH3_freeState(kv.second.hash_state);if(kv.second.hash_state)g_source_hash_states-=sizeof(XXH3_state_t);}delete s;}}
int ggml_expert_model_source_add_part(ggml_expert_model_source*s,uint64_t owner,int64_t expert,size_t fi,uint64_t off,size_t n,const void*data){
    if(!s||fi>=s->fds.size()||!data||!n)return 0;
    struct stat st{};if(fstat(s->fds[fi],&st)||off>(uint64_t)st.st_size||n>(uint64_t)st.st_size-off)return 0;
    auto key=std::make_pair(owner,expert);model_bundle * bp=nullptr;{
        std::lock_guard<std::mutex> l(s->mu);bool fresh=!s->bundles.count(key);auto &b=s->bundles[key];size_t old_cap=b.parts.capacity();b.parts.push_back({fi,off,n});b.bytes+=n;if(fresh){g_source_index+=sizeof(key)+sizeof(model_bundle);b.hash_state=XXH3_createState();if(b.hash_state)g_source_hash_states+=sizeof(XXH3_state_t);if(!b.hash_state||XXH3_64bits_reset(b.hash_state)!=XXH_OK)return 0;}g_source_index+=(b.parts.capacity()-old_cap)*sizeof(model_part);bp=&b;
    }
    if(XXH3_64bits_update(bp->hash_state,data,n)!=XXH_OK)return 0;
    bp->xxh3=XXH3_64bits_digest(bp->hash_state);return 1;
}
int ggml_expert_model_source_add_bundle(ggml_expert_model_source*s,uint64_t owner,int64_t expert,const size_t fi[3],const uint64_t off[3],const size_t sz[3],const void*const data[3]){
    if(!s||!fi||!off||!sz||!data)return 0;
    model_bundle b;XXH3_state_t*h=XXH3_createState();if(!h||XXH3_64bits_reset(h)!=XXH_OK)return 0;
    for(size_t i=0;i<3;++i){if(fi[i]>=s->fds.size()||!data[i]||!sz[i]){XXH3_freeState(h);return 0;}struct stat st{};if(fstat(s->fds[fi[i]],&st)||off[i]>(uint64_t)st.st_size||sz[i]>(uint64_t)st.st_size-off[i]){XXH3_freeState(h);return 0;}b.parts.push_back({fi[i],off[i],sz[i]});b.bytes+=sz[i];XXH3_64bits_update(h,data[i],sz[i]);}
    b.xxh3=XXH3_64bits_digest(h);XXH3_freeState(h);std::lock_guard<std::mutex>l(s->mu);auto key=std::make_pair(owner,expert);if(s->bundles.count(key))return 0;g_source_index+=sizeof(key)+sizeof(model_bundle)+b.parts.capacity()*sizeof(model_part);s->bundles.emplace(key,std::move(b));return 1;
}
int ggml_expert_model_source_recovery_read(ggml_expert_model_source*s,uint64_t owner,int64_t expert,void*dst,size_t cap,size_t*out){
    if(!s||!dst)return 0;
    std::lock_guard<std::mutex>l(s->mu);auto it=s->bundles.find({owner,expert});if(it==s->bundles.end()||cap<it->second.bytes)return 0;size_t at=0;
    for(const auto&p:it->second.parts){if(!pread_full(s->fds[p.file_idx],p.offset,(char*)dst+at,p.size))return 0;at+=p.size;}uint64_t got=XXH3_64bits(dst,at);if(got!=it->second.xxh3){fprintf(stderr,"expert-store: recovery hash mismatch owner=%llu expert=%lld expected=%016llx got=%016llx\n",(unsigned long long)owner,(long long)expert,(unsigned long long)it->second.xxh3,(unsigned long long)got);return 0;}if(out)*out=at;return 1;
}
size_t ggml_expert_model_source_bundle_count(const ggml_expert_model_source*s){return s?s->bundles.size():0;}

struct copy_obj { uint64_t id,generation; int tier; uint32_t pins; bool retired; void*loc; };
struct copy_entry { uint64_t generation=1; uint64_t authority=0; void*canonical=nullptr; std::vector<copy_obj> copies; };
struct ggml_expert_copy_store { std::mutex mu; std::map<uint64_t,copy_entry> entries; uint64_t next_id=1; };
ggml_expert_copy_store*ggml_expert_copy_store_create(){return new ggml_expert_copy_store;}
void ggml_expert_copy_store_destroy(ggml_expert_copy_store*s){delete s;}
int ggml_expert_copy_store_register_host(ggml_expert_copy_store*s,uint64_t k,void*c){if(!s||!c)return 0;std::lock_guard<std::mutex>l(s->mu);if(s->entries.count(k))return 0;copy_entry e;e.canonical=c;e.authority=s->next_id;e.copies.push_back({s->next_id++,1,0,0,false,c});s->entries.emplace(k,std::move(e));return 1;}
int ggml_expert_copy_store_pin(ggml_expert_copy_store*s,uint64_t k,ggml_expert_copy_pin*p){if(!s||!p)return 0;std::lock_guard<std::mutex>l(s->mu);auto it=s->entries.find(k);if(it==s->entries.end())return 0;for(auto&c:it->second.copies)if(c.id==it->second.authority&&!c.retired){++c.pins;*p={c.id,c.generation,c.tier};return 1;}return 0;}
int ggml_expert_copy_store_unpin(ggml_expert_copy_store*s,uint64_t k,const ggml_expert_copy_pin*p){if(!s||!p)return 0;std::lock_guard<std::mutex>l(s->mu);auto it=s->entries.find(k);if(it==s->entries.end())return 0;for(auto&c:it->second.copies)if(c.id==p->copy_id&&c.generation==p->generation&&c.tier==p->tier&&c.pins){--c.pins;return 1;}return 0;}
int ggml_expert_copy_store_publish_device(ggml_expert_copy_store*s,uint64_t k){if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);auto it=s->entries.find(k);if(it==s->entries.end())return 0;auto&e=it->second;for(auto&c:e.copies)if(c.id==e.authority)c.retired=true;++e.generation;e.authority=s->next_id;e.copies.push_back({s->next_id++,e.generation,1,0,false,nullptr});return 1;}
int ggml_expert_copy_store_try_demote_host(ggml_expert_copy_store*s,uint64_t k){if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);auto it=s->entries.find(k);if(it==s->entries.end())return 0;auto&e=it->second;for(const auto&c:e.copies)if(c.tier==0&&c.retired&&c.pins)return 0;e.copies.erase(std::remove_if(e.copies.begin(),e.copies.end(),[](const copy_obj&c){return c.retired&&!c.pins;}),e.copies.end());for(auto&c:e.copies)if(c.id==e.authority)c.retired=true;++e.generation;e.authority=s->next_id;e.copies.push_back({s->next_id++,e.generation,0,0,false,e.canonical});return 1;}
uint64_t ggml_expert_copy_store_generation(ggml_expert_copy_store*s,uint64_t k){if(!s)return 0;std::lock_guard<std::mutex>l(s->mu);auto it=s->entries.find(k);return it==s->entries.end()?0:it->second.generation;}
