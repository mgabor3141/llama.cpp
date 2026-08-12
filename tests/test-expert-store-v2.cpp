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
  // transactional-claim rollback: demote device authority back to host
  {
   ggml_expert_store_pin dp{};int dr=-1;
   ok(ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_DEVICE,&dp,&dr),"pin device before demote");
   ok(!ggml_expert_store_demote_device_authority(&m3,0,0),"demote refuses while the device copy is pinned");
   ok(ggml_expert_store_unpin_read(&m3,&dp),"unpin device");
   ggml_expert_store_bundle_debug dbg{};
   ok(ggml_expert_store_debug_bundle(&m3,0,0,&dbg)&&dbg.authority_tier==GGML_EXPERT_STORE_DEVICE,"device authority before demote");
   const uint64_t gen=dbg.generation;
   ok(ggml_expert_store_demote_device_authority(&m3,0,0),"demote rolls back to host authority");
   ok(ggml_expert_store_debug_bundle(&m3,0,0,&dbg)&&dbg.authority_tier==GGML_EXPERT_STORE_HOST&&dbg.generation==gen+1&&dbg.n_authority_live==1,"host authority restored, generation bumped");
   ggml_expert_store_pin hp2{};int hr2=-1;
   ok(ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_HOST,&hp2,&hr2)&&hp2.parts[1]==&t2,"host pin after demote");
   ok(!ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_DEVICE,&hp2,&hr2),"device copy gone after demote");
   ggml_expert_store_pin hp3{};int hr3=-1;ok(ggml_expert_store_pin_tensor_read_tier(&t2,0,GGML_EXPERT_STORE_HOST,&hp3,&hr3),"repin host");ok(ggml_expert_store_unpin_read(&m3,&hp3),"unpin");
   // teardown waits for outstanding pins: hold hp2's pin in a thread and
   // assert model_end does not return before unpin
   std::atomic<bool> ended{false};
   std::thread ender([&]{ggml_expert_store_model_end(&m3);ended=true;});
   std::this_thread::sleep_for(std::chrono::milliseconds(60));
   ok(!ended.load(),"model teardown waits for outstanding pins");
   ok(ggml_expert_store_unpin_read(nullptr,&hp2),"drain final pin");
   ender.join();
   ok(ended.load(),"model teardown completes after pin drain");
  }
 }
 { ggml_expert_store_admission_costs c{};double bw=0;ggml_expert_store_admission_env(&c,&bw);ok(c.fixed_us[0]>0&&bw>0,"admission env defaults");
   setenv("LLAMA_EXPERT_STORE_CFIX_US","garbage,1,2",1);setenv("LLAMA_EXPERT_STORE_CPU_GBPS","-4",1);
   ggml_expert_store_admission_env(&c,&bw);ok(c.fixed_us[0]==16.468&&bw==26.0,"malformed admission env falls back to measured defaults");
   setenv("LLAMA_EXPERT_STORE_CFIX_US","10,20,40,80",1);setenv("LLAMA_EXPERT_STORE_CPU_GBPS","52",1);
   ggml_expert_store_admission_env(&c,&bw);ok(c.fixed_us[3]==80&&bw==52,"admission env override");
   unsetenv("LLAMA_EXPERT_STORE_CFIX_US");unsetenv("LLAMA_EXPERT_STORE_CPU_GBPS");
   // interpolation boundaries: fixed cost at the measured anchors
   ggml_expert_store_admission_costs a{{10,20,40,80}};
   ok(!ggml_expert_store_admit_gpu_rows(1,0,0,10.0,&a)&&ggml_expert_store_admit_gpu_rows(1,0,0,10.01,&a),"anchor rows=1 strict inequality (equal cost stays host)");
   ok(!ggml_expert_store_admit_gpu_rows(8,0,0,2.5,&a)&&ggml_expert_store_admit_gpu_rows(8,0,0,2.51,&a),"anchor rows=8 boundary");
   ok(!ggml_expert_store_admit_gpu_rows(32,0,0,1.25,&a)&&ggml_expert_store_admit_gpu_rows(32,0,0,1.26,&a),"anchor rows=32 boundary");
   ok(!ggml_expert_store_admit_gpu_rows(64,0,0,1.25,&a)&&ggml_expert_store_admit_gpu_rows(64,0,0,1.26,&a),"anchor rows=64 boundary");
   ok(!ggml_expert_store_admit_gpu_rows(128,0,0,80.0/128,&a)&&ggml_expert_store_admit_gpu_rows(128,0,0,80.0/128+0.01,&a),"rows>64 clamps to the 64-row fixed cost");
   // midpoint interpolation: rows=20 between anchors 8 (20us) and 32 (40us) -> 30us
   ok(!ggml_expert_store_admit_gpu_rows(20,0,0,1.5,&a)&&ggml_expert_store_admit_gpu_rows(20,0,0,1.51,&a),"linear interpolation between anchors");
   ok(ggml_expert_store_admit_gpu_rows(1,1,0,0.0001,&a),"prefill always admits"); }

 // m2_admit edge cases through the real helper (fake pins, no graph).
 {
  int mm=42;int t1=1,t2=2,t3=3;void*canon[3]={&t1,&t2,&t3};const void*tensors[3]={&t1,&t2,&t3};size_t bytes[3]={1,1,1};int roles[3]={1,2,3};
  ok(ggml_expert_store_model_begin(&mm),"admit model");for(auto*x:tensors)ggml_expert_store_expect_tensor(&mm,x);
  ok(ggml_expert_store_register_bundle(&mm,0,0,roles,tensors,canon,bytes,nullptr,nullptr)&&ggml_expert_store_registration_validate_model(&mm),"admit bundle");
  void*dev[3]={(void*)0x1000,(void*)0x2000,(void*)0x3000};ggml_expert_store_ticket tk{};
  ok(ggml_expert_store_prepare_copy(&mm,0,0,GGML_EXPERT_STORE_DEVICE,dev,&tk)&&ggml_expert_store_publish_copy_keep_host(&mm,&tk),"admit device copy");
  ggml_expert_store_pin pin{};int role=-1;
  ok(ggml_expert_store_pin_tensor_read_tier(&t1,0,GGML_EXPERT_STORE_DEVICE,&pin,&role),"admit device pin");
  int64_t counts512=512,counts513=513,gpu_rows=0;unsigned char valid=1;
  setenv("LLAMA_EXPERT_STORE_CPU_GBPS","0.000001",1); // makes CPU cost enormous
  ok(ggml_expert_store_m2_admit(&t1,1,&counts512,&pin,&role,&valid,4096,0,&gpu_rows)==1&&gpu_rows==512,"512 rows dispatch at the ring boundary");
  // 513 rows exceed the ring: falls back to host copies (dual-readable)
  ok(ggml_expert_store_m2_admit(&t1,1,&counts513,&pin,&role,&valid,4096,0,&gpu_rows)==0&&pin.tier==GGML_EXPERT_STORE_HOST,"513 rows fall back to the live host copy");
  ok(ggml_expert_store_unpin_read(&mm,&pin),"admit unpin");
  ggml_expert_store_model_end(&mm);
  // device-only bundle (host retired by a plain device publish)
  int mm2=43;int u1=1,u2=2,u3=3;void*canon2[3]={&u1,&u2,&u3};const void*tensors2[3]={&u1,&u2,&u3};
  ok(ggml_expert_store_model_begin(&mm2),"device-only model");for(auto*x:tensors2)ggml_expert_store_expect_tensor(&mm2,x);
  ok(ggml_expert_store_register_bundle(&mm2,0,0,roles,tensors2,canon2,bytes,nullptr,nullptr)&&ggml_expert_store_registration_validate_model(&mm2),"device-only bundle");
  ok(ggml_expert_store_prepare_copy(&mm2,0,0,GGML_EXPERT_STORE_DEVICE,dev,&tk)&&ggml_expert_store_publish_copy(&mm2,&tk),"retire host copy");
  ggml_expert_store_pin pin2{};int role2=-1;
  ok(ggml_expert_store_pin_tensor_read_tier(&u1,0,GGML_EXPERT_STORE_DEVICE,&pin2,&role2),"device-only pin");
  ok(!ggml_expert_store_pin_tensor_read_tier(&u1,0,GGML_EXPERT_STORE_HOST,&pin,&role),"no host copy after plain device publish");
  ok(ggml_expert_store_m2_admit(&u1,1,&counts513,&pin2,&role2,&valid,4096,0,&gpu_rows)==-1,"oversized device-only set fails closed");
  // below-crossover device-only forces dispatch (prefill=0, tiny CPU cost)
  setenv("LLAMA_EXPERT_STORE_CPU_GBPS","1000000",1);
  int64_t one=1;
  ok(ggml_expert_store_m2_admit(&u1,1,&one,&pin2,&role2,&valid,4096,0,&gpu_rows)==1&&gpu_rows==1,"device-only forces dispatch below crossover");
  // prefill admits through the real helper
  ok(ggml_expert_store_m2_admit(&u1,1,&one,&pin2,&role2,&valid,4096,1,&gpu_rows)==1,"prefill admits via m2_admit");
  unsetenv("LLAMA_EXPERT_STORE_CPU_GBPS");
  ok(ggml_expert_store_unpin_read(&mm2,&pin2),"admit unpin 2");
  ggml_expert_store_model_end(&mm2);
 }

 // Dispatcher lifecycle guard: release drains the live node (m2-tests HIGH 1).
 {
  auto*lc=ggml_expert_store_lifecycle_init();ok(lc!=nullptr,"lifecycle init");
  ok(ggml_expert_store_lifecycle_node_begin(lc),"node begin");
  ok(!ggml_expert_store_lifecycle_node_begin(lc),"second concurrent node rejected");
  std::atomic<int> phase{0};
  std::thread releaser([&]{phase=1;ggml_expert_store_lifecycle_release_drain(lc);phase=2;});
  while(phase!=1)std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  ok(phase==1,"release blocks while a node is live");
  ok(!ggml_expert_store_lifecycle_node_begin(lc),"new node rejected once release started");
  ggml_expert_store_lifecycle_node_end(lc);
  releaser.join();
  ok(phase==2&&ggml_expert_store_lifecycle_released(lc),"release proceeds after node end");
  ok(!ggml_expert_store_lifecycle_node_begin(lc),"released lifecycle admits no nodes");
  ggml_expert_store_lifecycle_reset(lc);
  ok(ggml_expert_store_lifecycle_node_begin(lc),"reset re-admits nodes");
  ggml_expert_store_lifecycle_node_end(lc);
  ggml_expert_store_lifecycle_free(lc);
 }

 // Slot-reuse ordering contract (m2-tests item 9): every out-of-order
 // transition fails closed.
 {
  ggml_expert_store_slot_txn t;ggml_expert_store_slot_txn_reset(&t);
  ok(!ggml_expert_store_slot_txn_upload_begin(&t)&&!ggml_expert_store_slot_txn_publish(&t)&&!ggml_expert_store_slot_txn_retire(&t)&&!ggml_expert_store_slot_txn_reuse(&t,0),"free slot rejects everything but reserve");
  ok(ggml_expert_store_slot_txn_reserve(&t)&&!ggml_expert_store_slot_txn_reserve(&t),"reserve once");
  ok(!ggml_expert_store_slot_txn_publish(&t)&&!ggml_expert_store_slot_txn_upload_complete(&t,1),"reserved slot cannot publish or complete");
  ok(ggml_expert_store_slot_txn_upload_begin(&t)&&!ggml_expert_store_slot_txn_publish(&t),"publish before completion event rejected");
  ok(!ggml_expert_store_slot_txn_upload_complete(&t,0)&&t.stage==GGML_EXPERT_STORE_SLOT_RESERVED,"unverified completion rolls back to reserved");
  ok(ggml_expert_store_slot_txn_upload_begin(&t)&&ggml_expert_store_slot_txn_upload_complete(&t,1),"verified completion");
  ok(ggml_expert_store_slot_txn_publish(&t)&&!ggml_expert_store_slot_txn_publish(&t),"publish exactly once after verified completion");
  ok(!ggml_expert_store_slot_txn_reuse(&t,0),"published slot cannot be reused before retire");
  ok(ggml_expert_store_slot_txn_retire(&t),"retire published slot");
  ok(!ggml_expert_store_slot_txn_reuse(&t,3),"reuse rejected while pins outstanding");
  ok(ggml_expert_store_slot_txn_reuse(&t,0)&&t.stage==GGML_EXPERT_STORE_SLOT_FREE,"reuse after pin drain");
 }
 // Full-tuple placement stress (m2-tests HIGH 3): readers assert that all
 // three parts belong to one copy (consistent tier/pointer tuple), that
 // pinned bytes stay immutable until unpin, that exactly one live authority
 // exists, and that reclaim never removes a pinned copy.
 {
  // real byte-backed copies so immutability is observable
  static unsigned char host_bytes[3][8],dev_bytes[3][8];
  for(int r=0;r<3;++r){memset(host_bytes[r],0x10+r,8);memset(dev_bytes[r],0x60+r,8);}
  void*hostp[3]={host_bytes[0],host_bytes[1],host_bytes[2]};void*devp[3]={dev_bytes[0],dev_bytes[1],dev_bytes[2]};
  int sm=7;int s1=1,s2=2,s3=3;const void*st_[3]={&s1,&s2,&s3};size_t sb[3]={8,8,8};int sroles[3]={1,2,3};
  ok(ggml_expert_store_model_begin(&sm),"stress model");for(auto*x:st_)ggml_expert_store_expect_tensor(&sm,x);
  ok(ggml_expert_store_register_bundle(&sm,0,0,sroles,st_,hostp,sb,nullptr,nullptr)&&ggml_expert_store_registration_validate_model(&sm),"stress bundle");
  std::atomic<bool>sstop{false};std::atomic<int>sfail{0};
  auto is_set=[&](void*const*set,const ggml_expert_store_pin&p){for(int r=0;r<3;++r)if(p.parts[r]!=set[r])return false;return true;};
  std::vector<std::thread>rd;
  for(int k=0;k<4;++k)rd.emplace_back([&]{
   while(!sstop){
    ggml_expert_store_pin p{};
    if(!ggml_expert_store_pin_read(&sm,0,0,&p))continue;
    // tuple consistency: all three parts from exactly one copy set, and the
    // tier matches that set
    const bool h=is_set(hostp,p),d=is_set(devp,p);
    if(h==d||(h&&p.tier!=GGML_EXPERT_STORE_HOST)||(d&&p.tier!=GGML_EXPERT_STORE_DEVICE))++sfail;
    // pinned bytes immutable until unpin (publishers never mutate copies)
    const unsigned char want=h?0x10:0x60;
    for(int r=0;r<3;++r)for(int b=0;b<8;++b)if(((unsigned char*)p.parts[r])[b]!=(unsigned char)(want+r))++sfail;
    // exactly one live authority at every instant
    ggml_expert_store_bundle_debug dbg{};
    if(!ggml_expert_store_debug_bundle(&sm,0,0,&dbg)||dbg.n_authority_live!=1)++sfail;
    if(!ggml_expert_store_unpin_read(&sm,&p))++sfail;
   }});
  ggml_expert_store_ticket stk{};
  for(int i=0;i<400;++i){
   void**loc=(i&1)?devp:hostp;auto tier=(i&1)?GGML_EXPERT_STORE_DEVICE:GGML_EXPERT_STORE_HOST;
   if(ggml_expert_store_prepare_copy(&sm,0,0,tier,loc,&stk)){
    if(!ggml_expert_store_publish_copy(&sm,&stk))++sfail;
    ggml_expert_store_try_reclaim(&sm,0,0);
    // reclaim must never remove a pinned copy: pinned readers above verify
    // bytes after this call; additionally the copy count stays bounded
    ggml_expert_store_bundle_debug dbg{};
    if(!ggml_expert_store_debug_bundle(&sm,0,0,&dbg)||dbg.n_copies>8||dbg.n_authority_live!=1)++sfail;
   }
  }
  sstop=true;for(auto&th:rd)th.join();
  ok(sfail==0,"full-tuple stress: tier/pointer tuple, immutability, single authority, bounded copies");
  ggml_expert_store_model_end(&sm);
 }
 std::atomic<bool>stop{false},stress_ok{true};std::vector<std::thread>readers;for(int k=0;k<4;++k)readers.emplace_back([&]{while(!stop){ggml_expert_store_pin p{};if(ggml_expert_store_pin_read(&m1,0,0,&p)){if(!p.parts[0]||!ggml_expert_store_unpin_read(&m1,&p))stress_ok=false;}}});for(int i=0;i<200;++i){void**loc=(i&1)?dev:canon;auto tier=(i&1)?GGML_EXPERT_STORE_DEVICE:GGML_EXPERT_STORE_HOST;if(ggml_expert_store_prepare_copy(&m1,0,0,tier,loc,&ticket)){if(!ggml_expert_store_publish_copy(&m1,&ticket))stress_ok=false;ggml_expert_store_try_reclaim(&m1,0,0);}}stop=true;for(auto&th:readers)th.join();ok(stress_ok,"concurrent pin publish unpin stress");ggml_expert_store_model_end(&m1);ggml_expert_store_model_end(&m2);

 char path[]="/tmp/expert-split-XXXXXX";int fd=mkstemp(path);const char a[]="gate",u[]="up",d[]="down";write(fd,a,sizeof(a));write(fd,u,sizeof(u));write(fd,d,sizeof(d));int fds[]={fd};auto*src=ggml_expert_model_source_create(fds,1);ok(src,"source create");size_t afi[3]={0,0,0};uint64_t aoff[3]={0,sizeof(a),sizeof(a)+sizeof(u)};size_t an[3]={sizeof(a),sizeof(u),sizeof(d)};ok(ggml_expert_model_source_capture_data(src,0,0,sizeof(a))&&!memcmp(ggml_expert_model_source_capture_data(src,0,0,sizeof(a)),a,sizeof(a)),"capture mapping exposes source bytes");ok(ggml_expert_model_source_add_bundle_ranges(src,5,0,afi,aoff,an)&&ggml_expert_model_source_finish_capture(src),"asynchronous whole-bundle range identity");char ar[32]{};size_t arn=0;ok(ggml_expert_model_source_recovery_read(src,5,0,ar,sizeof(ar),&arn)&&arn==sizeof(a)+sizeof(u)+sizeof(d),"asynchronous range recovery identity");ok(!ggml_expert_model_source_add_part(src,4,0,2,0,sizeof(a),sizeof(u),u),"reordered first part rejected atomically");ok(ggml_expert_model_source_add_part(src,4,0,1,0,0,sizeof(a),a)&&ggml_expert_model_source_add_part(src,4,0,2,0,sizeof(a),sizeof(u),u)&&ggml_expert_model_source_add_part(src,4,0,3,0,sizeof(a)+sizeof(u),sizeof(d),d),"gate up down completes atomically");ok(!ggml_expert_model_source_add_part(src,4,0,3,0,0,sizeof(d),d),"duplicate part rejected");char rr[32]{};size_t rn=0;ok(ggml_expert_model_source_recovery_read(src,4,0,rr,sizeof(rr),&rn),"three-part recovery");
 // xxh3 tamper detection in the ordinary unit run (m2-tests item 5): corrupt
 // one byte of the on-disk source; every later recovery must fail.
 {unsigned char x;ok(pread(fd,&x,1,0)==1,"read tamper byte");x^=1;ok(pwrite(fd,&x,1,0)==1,"tamper source byte");
  ok(!ggml_expert_model_source_recovery_read(src,4,0,rr,sizeof(rr),&rn),"tampered bundle recovery fails (xxh3)");
  ok(!ggml_expert_model_source_recovery_read(src,5,0,rr,sizeof(rr),&rn),"tampered range-identity bundle recovery fails (xxh3)");
  x^=1;ok(pwrite(fd,&x,1,0)==1,"restore source byte");
  ok(ggml_expert_model_source_recovery_read(src,4,0,rr,sizeof(rr),&rn),"restored bundle recovers again");}
 ggml_expert_model_source_destroy(src);close(fd);unlink(path);
 fprintf(stderr,"Expert Store V2 tests: %s\n",fails?"FAILED":"OK");return fails?1:0;
}
