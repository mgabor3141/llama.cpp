#include "../ggml/src/ggml-expert-store-v2.h"
#include "ggml.h"
#include "gguf.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/fs.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static int fails;
static void ok(bool v,const char*m){if(!v){fprintf(stderr,"FAIL: %s\n",m);++fails;}}
template<class F> static void aborts(F fn,const char*m){pid_t p=fork();if(p==0){fn();_exit(0);}int st=0;waitpid(p,&st,0);ok(WIFSIGNALED(st)&&WTERMSIG(st)==SIGABRT,m);}

int main(int argc,char**argv){
 { ggml_expert_store_admission_costs c{{16.468,26.154,61.459,108.521}}; ok(!ggml_expert_store_admit_gpu_rows(0,0,0,257,&c),"zero rows rejected"); ok(ggml_expert_store_admit_gpu_rows(1,0,0,257,&c),"measured one-row dispatch admitted"); ok(!ggml_expert_store_admit_gpu_rows(1,0,0,10,&c),"small dual-readable node host preferred"); ok(ggml_expert_store_admit_gpu_rows(1,0,1,1,&c),"device-only forces dispatch"); }
 if(argc==4&&std::string(argv[1])=="--fixture-tamper"){
  int in=open(argv[2],O_RDONLY),out=open(argv[3],O_CREAT|O_TRUNC|O_RDWR,0600);if(in<0||out<0||ioctl(out,FICLONE,in))return 10;close(in);
  gguf_init_params gp={true,nullptr};gguf_context*g=gguf_init_from_file(argv[3],gp);if(!g)return 11;size_t off=0,n=0;for(int i=0;i<gguf_get_n_tensors(g);++i)if(strstr(gguf_get_tensor_name(g,i),"ffn_gate_exps.weight")){off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i);n=gguf_get_tensor_size(g,i)/64;break;}gguf_free(g);if(!n)return 12;
  std::vector<unsigned char>d(n),r(n);if(pread(out,d.data(),n,off)!=(ssize_t)n)return 13;int fds[]={out};auto*s=ggml_expert_model_source_create(fds,1);if(!s||!ggml_expert_model_source_add_part(s,0,0,1,0,off,n,d.data()))return 14;unsigned char x=d[0]^1;if(pwrite(out,&x,1,off)!=1)return 15;size_t got=0;int accepted=ggml_expert_model_source_recovery_read(s,0,0,r.data(),r.size(),&got);ggml_expert_model_source_destroy(s);close(out);unlink(argv[3]);printf("fixture_expert_offset=%zu bytes=%zu tamper_detected=%d\n",off,n,!accepted);return accepted?16:0;
 }
 const size_t page=ggml_expert_store_page_size();ggml_expert_store_memory_report fail_before{},fail_after{};ggml_expert_store_memory_report_get(&fail_before);setenv("LLAMA_EXPERT_STORE_TEST_ARENA_ALLOC_THROW","1",1);auto*failed_arena=ggml_backend_buft_alloc_buffer(ggml_backend_expert_store_buffer_type(),page);unsetenv("LLAMA_EXPERT_STORE_TEST_ARENA_ALLOC_THROW");ggml_expert_store_memory_report_get(&fail_after);ok(!failed_arena&&!memcmp(&fail_before,&fail_after,sizeof(fail_before)),"arena allocation failure rolls back ownership and ledger");auto*b=ggml_backend_buft_alloc_buffer(ggml_backend_expert_store_buffer_type(),4*page);ok(b&&ggml_backend_buffer_is_host(b),"host-flavored scheduler buffer");
 ggml_init_params ip={ggml_tensor_overhead()*8,nullptr,true};auto*c=ggml_init(ip);auto*t=ggml_new_tensor_1d(c,GGML_TYPE_I8,3*page);ggml_set_name(t,"synthetic.experts");ok(ggml_backend_tensor_alloc(b,t,ggml_backend_buffer_get_base(b))==GGML_STATUS_SUCCESS&&t->data==ggml_backend_buffer_get_base(b),"stable arena base");
 unsigned char q=7,z=0;ggml_backend_tensor_set(t,&q,7,1);ggml_backend_tensor_get(t,&z,7,1);ok(z==q,"resident callbacks");auto before=ggml_expert_store_memory_report{};ggml_expert_store_memory_report_get(&before);ok(ggml_expert_store_set_resident(b,page,page,0),"demote page");auto hole=ggml_expert_store_memory_report{};ggml_expert_store_memory_report_get(&hole);ok(before.arena_populated_bytes-hole.arena_populated_bytes==page,"populated ledger decrements");
 aborts([&]{unsigned char x;ggml_backend_tensor_get(t,&x,page,1);},"get hole abort");aborts([&]{unsigned char x=1;ggml_backend_tensor_set(t,&x,page,1);},"set hole abort");aborts([&]{ggml_backend_tensor_memset(t,1,page,1);},"memset hole abort");aborts([&]{ggml_backend_buffer_clear(b,0);},"clear hole abort");
 auto*bcpu=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),3*page);auto*c2=ggml_init(ip);auto*dst=ggml_new_tensor_1d(c2,GGML_TYPE_I8,3*page);ggml_backend_tensor_alloc(bcpu,dst,ggml_backend_buffer_get_base(bcpu));aborts([&]{ggml_backend_tensor_copy(t,dst);},"generic source copy uses get callback");aborts([&]{ggml_backend_tensor_copy(dst,t);},"generic destination copy uses set callback");
 ok(ggml_expert_store_prepare_host_write(b,page,page),"prepare host write");memset((char*)t->data+page,9,page);ok(ggml_expert_store_publish_host_write(b,page,page),"publish verified host write");ggml_expert_store_memory_report after{};ggml_expert_store_memory_report_get(&after);ok(after.arena_populated_bytes==before.arena_populated_bytes,"populated ledger restores");ggml_backend_buffer_free(bcpu);ggml_free(c2);ggml_backend_buffer_free(b);ggml_free(c);

 int m1=1,m2=2,ta=1,tb=2,tc=3;void*canon[3]={&ta,&tb,&tc};const void*tensors[3]={&ta,&tb,&tc};size_t bytes[3]={1,1,1};int roles[3]={1,2,3},badroles[3]={1,3,2};ok(ggml_expert_store_model_begin(&m1)&&ggml_expert_store_model_begin(&m2),"independent models");for(auto*x:tensors)ok(ggml_expert_store_expect_tensor(&m1,x),"expect identity");ok(!ggml_expert_store_register_bundle(&m1,0,0,badroles,tensors,canon,bytes,nullptr,nullptr),"reordered roles rejected");ok(ggml_expert_store_register_bundle(&m1,0,0,roles,tensors,canon,bytes,nullptr,nullptr),"atomic bundle register");ok(!ggml_expert_store_register_bundle(&m1,0,0,roles,tensors,canon,bytes,nullptr,nullptr),"duplicate bundle rejected");ok(ggml_expert_store_registration_validate_model(&m1),"identity fence complete");ok(!ggml_expert_store_expect_tensor(&m1,&m2),"late registration hard fails");ok(ggml_expert_store_expect_tensor(&m2,&m2),"second model fence not clobbered");
 ggml_expert_store_pin old{};ok(ggml_expert_store_pin_read(&m1,0,0,&old)&&old.generation==1&&old.parts[0]==&ta,"real placement pin returns location");void*dev[3]={(void*)0x1000,(void*)0x2000,(void*)0x3000};void*nil[3]={};ggml_expert_store_ticket ticket{};ok(!ggml_expert_store_prepare_copy(&m1,0,0,GGML_EXPERT_STORE_DEVICE,nil,&ticket),"nullptr prepared copy rejected");ok(ggml_expert_store_prepare_copy(&m1,0,0,GGML_EXPERT_STORE_DEVICE,dev,&ticket)&&ggml_expert_store_publish_copy(&m1,&ticket),"prepared device copy published");ok(!ggml_expert_store_try_prepare_canonical_host(&m1,0,0,&ticket),"canonical reuse deferred by exact old pin");ok(ggml_expert_store_unpin_read(&m1,&old),"old generation unpin");ok(ggml_expert_store_try_prepare_canonical_host(&m1,0,0,&ticket)&&ggml_expert_store_publish_copy(&m1,&ticket),"canonical host republished after drain");ok(!ggml_expert_store_unpin_read(&m1,&old),"stale unpin rejected");
 // M2: dual-readable keep-host publish + tier pinning (device copy lifecycle).
 {
  int m3=3,t1=1,t2=2,t3=3;void*canon3[3]={&t1,&t2,&t3};const void*tensors3[3]={&t1,&t2,&t3};size_t bytes3[3]={1,1,1};int roles3[3]={1,2,3};
  ok(ggml_expert_store_model_begin(&m3),"m2 model");
  for(auto*x:tensors3)ggml_expert_store_expect_tensor(&m3,x);
  ok(ggml_expert_store_register_bundle(&m3,0,0,roles3,tensors3,canon3,bytes3,nullptr,nullptr),"m2 bundle");
  ok(ggml_expert_store_registration_validate_model(&m3),"m2 fence");
  void*dev3[3]={(void*)0x11000,(void*)0x12000,(void*)0x13000};ggml_expert_store_ticket tk{};
  // keep-host is only defined for DEVICE tickets
  ok(ggml_expert_store_prepare_copy(&m3,0,0,GGML_EXPERT_STORE_HOST,canon3,&tk)&&!ggml_expert_store_publish_copy_keep_host(&m3,&tk)&&ggml_expert_store_cancel_copy(&m3,&tk),"keep-host rejects HOST ticket");
  ok(ggml_expert_store_prepare_copy(&m3,0,0,GGML_EXPERT_STORE_DEVICE,dev3,&tk)&&ggml_expert_store_publish_copy_keep_host(&m3,&tk),"keep-host device publish");
  ggml_expert_store_pin auth{},host{};int role=-1;
  ok(ggml_expert_store_pin_read(&m3,0,0,&auth)&&auth.tier==GGML_EXPERT_STORE_DEVICE&&auth.parts[1]==dev3[1],"authority is device copy");
  ok(ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_HOST,&host,&role)&&role==1&&host.parts[1]==&t2,"host copy stays pinnable");
  ggml_expert_store_pin devp{};int drole=-1;
  ok(ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_DEVICE,&devp,&drole)&&devp.copy_id==auth.copy_id,"tier pin resolves device authority");
  ok(ggml_expert_store_unpin_read(&m3,&auth)&&ggml_expert_store_unpin_read(&m3,&host)&&ggml_expert_store_unpin_read(&m3,&devp),"m2 unpins");
  // second keep-host publish must fail: authority is no longer HOST
  ok(ggml_expert_store_prepare_copy(&m3,0,0,GGML_EXPERT_STORE_DEVICE,dev3,&tk)&&!ggml_expert_store_publish_copy_keep_host(&m3,&tk)&&ggml_expert_store_cancel_copy(&m3,&tk),"keep-host requires HOST authority");
  ggml_expert_store_model_end(&m3);
 }
 { ggml_expert_store_admission_costs c{};double bw=0;ggml_expert_store_admission_env(&c,&bw);ok(c.fixed_us[0]>0&&bw>0,"admission env defaults"); }
 std::atomic<bool>stop{false},stress_ok{true};std::vector<std::thread>readers;for(int k=0;k<4;++k)readers.emplace_back([&]{while(!stop){ggml_expert_store_pin p{};if(ggml_expert_store_pin_read(&m1,0,0,&p)){if(!p.parts[0]||!ggml_expert_store_unpin_read(&m1,&p))stress_ok=false;}}});for(int i=0;i<200;++i){void**loc=(i&1)?dev:canon;auto tier=(i&1)?GGML_EXPERT_STORE_DEVICE:GGML_EXPERT_STORE_HOST;if(ggml_expert_store_prepare_copy(&m1,0,0,tier,loc,&ticket)){if(!ggml_expert_store_publish_copy(&m1,&ticket))stress_ok=false;ggml_expert_store_try_reclaim(&m1,0,0);}}stop=true;for(auto&th:readers)th.join();ok(stress_ok,"concurrent pin publish unpin stress");ggml_expert_store_model_end(&m1);ggml_expert_store_model_end(&m2);

 char path[]="/tmp/expert-split-XXXXXX";int fd=mkstemp(path);const char a[]="gate",u[]="up",d[]="down";write(fd,a,sizeof(a));write(fd,u,sizeof(u));write(fd,d,sizeof(d));int fds[]={fd};auto*src=ggml_expert_model_source_create(fds,1);ok(src,"source create");size_t afi[3]={0,0,0};uint64_t aoff[3]={0,sizeof(a),sizeof(a)+sizeof(u)};size_t an[3]={sizeof(a),sizeof(u),sizeof(d)};ok(ggml_expert_model_source_capture_data(src,0,0,sizeof(a))&&!memcmp(ggml_expert_model_source_capture_data(src,0,0,sizeof(a)),a,sizeof(a)),"capture mapping exposes source bytes");ok(ggml_expert_model_source_add_bundle_ranges(src,5,0,afi,aoff,an)&&ggml_expert_model_source_finish_capture(src),"asynchronous whole-bundle range identity");char ar[32]{};size_t arn=0;ok(ggml_expert_model_source_recovery_read(src,5,0,ar,sizeof(ar),&arn)&&arn==sizeof(a)+sizeof(u)+sizeof(d),"asynchronous range recovery identity");ok(!ggml_expert_model_source_add_part(src,4,0,2,0,sizeof(a),sizeof(u),u),"reordered first part rejected atomically");ok(ggml_expert_model_source_add_part(src,4,0,1,0,0,sizeof(a),a)&&ggml_expert_model_source_add_part(src,4,0,2,0,sizeof(a),sizeof(u),u)&&ggml_expert_model_source_add_part(src,4,0,3,0,sizeof(a)+sizeof(u),sizeof(d),d),"gate up down completes atomically");ok(!ggml_expert_model_source_add_part(src,4,0,3,0,0,sizeof(d),d),"duplicate part rejected");char rr[32]{};size_t rn=0;ok(ggml_expert_model_source_recovery_read(src,4,0,rr,sizeof(rr),&rn),"three-part recovery");ggml_expert_model_source_destroy(src);close(fd);unlink(path);
 fprintf(stderr,"Expert Store V2 tests: %s\n",fails?"FAILED":"OK");return fails?1:0;
}
