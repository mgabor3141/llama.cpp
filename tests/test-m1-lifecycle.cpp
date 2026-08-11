#include "llama.h"
#include "../ggml/src/ggml-expert-store-v2.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

static size_t rss_kib(){std::ifstream f("/proc/self/status");std::string k;while(f>>k){if(k=="VmRSS:"){size_t v;f>>v;return v;}std::string rest;std::getline(f,rest);}return 0;}
int main(int argc,char**argv){if(argc!=2)return 2;setenv("LLAMA_EXPERT_STORE","1",1);llama_backend_init();size_t base=rss_kib(),after[2]={};
 setenv("LLAMA_EXPERT_STORE_TEST_THROW_AFTER_MODEL_BEGIN","1",1);auto fp=llama_model_default_params();fp.n_gpu_layers=0;fp.load_mode=LLAMA_LOAD_MODE_NONE;llama_model*failed=llama_model_load_from_file(argv[1],fp);unsetenv("LLAMA_EXPERT_STORE_TEST_THROW_AFTER_MODEL_BEGIN");if(failed||ggml_expert_store_model_count()!=0){if(failed)llama_model_free(failed);return 4;}printf("constructor_failure_active_models=0\n");
 for(int i=0;i<2;++i){auto p=llama_model_default_params();p.n_gpu_layers=0;p.load_mode=LLAMA_LOAD_MODE_NONE;llama_model*m=llama_model_load_from_file(argv[1],p);if(!m)return 3;ggml_expert_store_memory_report r{};ggml_expert_store_memory_report_get(&r);printf("cycle=%d loaded_rss_kib=%zu arena_virtual=%zu arena_logical=%zu arena_populated=%zu residency_metadata=%zu descriptors=%zu audit_protected=%zu source_fds=%zu source_index=%zu source_hash_states=%zu\n",i+1,rss_kib(),r.arena_virtual_bytes,r.arena_logical_bytes,r.arena_populated_bytes,r.residency_metadata_bytes,r.descriptor_bytes,r.protected_audit_bytes,r.source_fd_count,r.source_index_bytes,r.source_hash_state_bytes);llama_model_free(m);after[i]=rss_kib();printf("cycle=%d freed_rss_kib=%zu\n",i+1,after[i]);}
 llama_backend_free();printf("base_rss_kib=%zu growth_cycle1_kib=%zd growth_cycle2_kib=%zd drift_kib=%zd\n",base,(ssize_t)after[0]-(ssize_t)base,(ssize_t)after[1]-(ssize_t)base,(ssize_t)after[1]-(ssize_t)after[0]);return 0;}
