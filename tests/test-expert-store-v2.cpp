#include "../ggml/src/ggml-expert-store-v2.h"
#include "ggml.h"
#include "gguf.h"
#include <array>
#include <atomic>
#include <cmath>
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

 // ==== M3: rate limiter admission math (design r3 §4.4) ====
 {
  ggml_expert_store_limiter_cfg lc;ggml_expert_store_limiter_cfg_default(&lc);
  ok(lc.w_decode==1&&lc.w_idle==4&&lc.guard_floor_us==2000,"limiter defaults per design (W=1 decode, W=4 idle, 2ms guard floor)");
  lc.bytes_per_sec=100e6;lc.burst_bytes=2e6;lc.idle_after_us=250000;
  auto*l=ggml_expert_store_limiter_create(&lc);ok(l!=nullptr,"limiter create");
  int64_t t=1000000;
  // build a 10ms decode cadence
  for(int i=0;i<5;++i){ggml_expert_store_limiter_session_enter(l,t);ggml_expert_store_limiter_session_leave(l,t+2000);t+=10000;}
  // no new transfer while a session is active
  ggml_expert_store_limiter_session_enter(l,t);
  ok(!ggml_expert_store_limiter_admit(l,t+100,0,1000000,100,0),"no issue while a graph session is active");
  ggml_expert_store_limiter_session_leave(l,t+2000);
  // right after leave: inside guard-safe window (predicted next enter at
  // t+10ms, guard = max(2ms, ewma-copy)), a small copy is admitted
  ok(ggml_expert_store_limiter_admit(l,t+2050,0,1000000,100,0),"admitted immediately after session leave");
  // W = 1 while decode cadence is active
  ok(!ggml_expert_store_limiter_admit(l,t+2060,0,1000000,100,0),"W=1 during decode: second in-flight refused");
  ggml_expert_store_limiter_complete(l,0,1000000);
  // guard interval: too close to the expected next session_enter
  ok(!ggml_expert_store_limiter_admit(l,t+9500,0,1000000,3000,0),"guard interval refuses issue near expected next enter");
  ggml_expert_store_limiter_counters cnts{};ggml_expert_store_limiter_counters_get(l,&cnts);
  ok(cnts.refused_session==1&&cnts.refused_window==1&&cnts.refused_guard==1,"limiter refusal counters");
  // idle windows: W rises to w_idle
  t+=1000000; // > idle_after_us since the last enter
  int got=0;for(int i=0;i<6;++i)got+=ggml_expert_store_limiter_admit(l,t,0,100000,100,0);
  ok(got==4,"idle window admits exactly w_idle in-flight");
  for(int i=0;i<got;++i)ggml_expert_store_limiter_complete(l,0,100000);
  // byte budget: bucket exhaustion refuses, time refills
  ok(!ggml_expert_store_limiter_admit(l,t,0,3000000,100,0),"burst budget refuses oversized issue");
  int drained=0;while(ggml_expert_store_limiter_admit(l,t,0,500000,100,0)){ggml_expert_store_limiter_complete(l,0,500000);++drained;}
  ok(drained>=2,"budget drains");
  ggml_expert_store_limiter_counters_get(l,&cnts);ok(cnts.refused_budget>=2,"budget refusals counted");
  ok(ggml_expert_store_limiter_admit(l,t+1000000,0,500000,100,0),"token bucket refills with time");
  ggml_expert_store_limiter_complete(l,0,500000);
  // forced (overdue) issue bypasses session/guard/budget but never the window
  ggml_expert_store_limiter_session_enter(l,t+2000000);
  ok(ggml_expert_store_limiter_admit(l,t+2000100,0,50000000,100,1),"forced issue bypasses session + budget");
  ok(!ggml_expert_store_limiter_admit(l,t+2000100,0,1000,100,1),"forced issue still honors the in-flight window");
  ggml_expert_store_limiter_complete(l,0,50000000);
  ggml_expert_store_limiter_session_leave(l,t+2002000);
  ggml_expert_store_limiter_free(l);
 }

 // ==== M3: heat/LRU policy with delayed admission (design r3 §6.5) ====
 {
  ggml_expert_store_policy_cfg pc;ggml_expert_store_policy_cfg_default(&pc);
  ok(pc.w_decode>pc.w_spec&&pc.w_spec>pc.w_prefill,"phase weights: accepted decode > spec > prefill");
  pc.n_layers=1;pc.n_experts=4;pc.slots_per_layer=2;pc.decay=0.5;pc.admit_margin=1.25;pc.admit_delay=3;pc.max_promote_delay=8;
  auto*p=ggml_expert_store_policy_create(&pc);ok(p!=nullptr,"policy create");
  // phase weighting
  ggml_expert_store_policy_touch(p,0,0,10,GGML_EXPERT_STORE_PHASE_DECODE);
  ggml_expert_store_policy_touch(p,0,1,10,GGML_EXPERT_STORE_PHASE_PREFILL);
  ggml_expert_store_policy_touch(p,0,2,10,GGML_EXPERT_STORE_PHASE_SPEC);
  ok(ggml_expert_store_policy_heat(p,0,0)==10.0&&ggml_expert_store_policy_heat(p,0,1)==2.5&&ggml_expert_store_policy_heat(p,0,2)==5.0,
     "phase-weighted heat accumulation");
  // decay per committed token
  ggml_expert_store_policy_commit_tokens(p,1);
  ok(ggml_expert_store_policy_heat(p,0,0)==5.0,"multiplicative decay per committed token");
  ggml_expert_store_policy_commit_tokens(p,2);
  ok(ggml_expert_store_policy_heat(p,0,0)==1.25,"decay compounds across tokens");
  // free-capacity fill is immediate (no admission delay)
  int32_t pr=-1,de=-1;int64_t over=-1;
  ok(ggml_expert_store_policy_suggest(p,0,1,-1,&pr,&de,&over)&&pr==0&&de==-1,"free slots fill immediately with the hottest bundle");
  ggml_expert_store_policy_set_resident(p,0,0,1);
  ok(ggml_expert_store_policy_suggest(p,0,1,-1,&pr,&de,&over)&&pr==2&&de==-1,"second hottest fills the second slot");
  ggml_expert_store_policy_set_resident(p,0,2,1);
  // slots full: candidate must beat margin x victim for admit_delay tokens
  ggml_expert_store_policy_touch(p,0,3,100,GGML_EXPERT_STORE_PHASE_DECODE);
  ok(!ggml_expert_store_policy_suggest(p,0,0,-1,&pr,&de,&over),"eligible candidate is delayed (admission delay)");
  ggml_expert_store_policy_commit_tokens(p,2);
  ggml_expert_store_policy_touch(p,0,3,100,GGML_EXPERT_STORE_PHASE_DECODE);
  ok(!ggml_expert_store_policy_suggest(p,0,0,-1,&pr,&de,&over),"still below the delay bound");
  ggml_expert_store_policy_commit_tokens(p,1);
  ggml_expert_store_policy_touch(p,0,3,100,GGML_EXPERT_STORE_PHASE_DECODE);
  ok(ggml_expert_store_policy_suggest(p,0,0,-1,&pr,&de,&over)&&pr==3&&over==0,"promoted after admit_delay committed tokens");
  // eviction = coldest resident; skip_demote excludes a pinned victim
  double h0=ggml_expert_store_policy_heat(p,0,0),h2=ggml_expert_store_policy_heat(p,0,2);
  const int32_t coldest=h0<=h2?0:2,other=h0<=h2?2:0;
  ok(de==coldest,"eviction picks the coldest resident");
  ok(ggml_expert_store_policy_suggest(p,0,0,coldest,&pr,&de,&over)&&de==other,"pinned victim skipped via skip_demote");
  // overdue grows toward the K bound
  ggml_expert_store_policy_commit_tokens(p,5);
  ggml_expert_store_policy_touch(p,0,3,1000,GGML_EXPERT_STORE_PHASE_DECODE);
  ok(ggml_expert_store_policy_suggest(p,0,0,-1,&pr,&de,&over)&&over==5,"overdue counts tokens beyond eligibility");
  ok(ggml_expert_store_policy_overdue_max(p)>=5,"overdue high-water tracked");
  // persistence roundtrip in the M2 heat-file format
  char hp[]="/tmp/es2-heat-XXXXXX";int hfd=mkstemp(hp);close(hfd);
  ok(ggml_expert_store_policy_save(p,hp),"heat save");
  auto*p2=ggml_expert_store_policy_create(&pc);
  ok(ggml_expert_store_policy_load(p2,hp)>0,"heat load");
  bool same=true;for(int e2=0;e2<4;++e2)if(fabs(ggml_expert_store_policy_heat(p2,0,e2)-ggml_expert_store_policy_heat(p,0,e2))>1e-9)same=false;
  ok(same,"heat persistence roundtrip preserves values");
  {FILE*f=fopen(hp,"r");char line[64];bool fmt=fgets(line,sizeof(line),f)&&line[0]=='#';long a,b2;double h;
   fmt=fmt&&fgets(line,sizeof(line),f)&&sscanf(line,"%ld %ld %lf",&a,&b2,&h)==3;fclose(f);
   ok(fmt,"heat file uses the M2 static-placement format");}
  unlink(hp);
  ggml_expert_store_policy_free(p2);ggml_expert_store_policy_free(p);
 }

 // ==== M3: migration engine over fake copy hooks (design r3 §4.2) ====
 {
  // fake device backend: 8 slots x 3 parts x 32 B, async ops complete after
  // one extra poll (exercises the pending path)
  enum { M3NS=8, M3PART=32 };
  struct m3fake {
    std::vector<std::array<std::vector<unsigned char>,3>> slots;
    std::vector<int> freel;
    std::vector<unsigned char> staging;
    struct fop{int ticks;};
    int acquires=0,releases=0;
  } fb;
  fb.slots.resize(M3NS);
  for(int i=M3NS-1;i>=0;--i){for(int r=0;r<3;++r)fb.slots[i][r].assign(M3PART,0);fb.freel.push_back(i);}
  fb.staging.assign(1<<16,0);
  ggml_expert_store_migrate_hooks mh{};
  mh.backend=&fb;
  mh.slot_acquire=[](void*b,void*parts[3],void**slot)->int{auto*f=(m3fake*)b;if(f->freel.empty())return 0;int i=f->freel.back();f->freel.pop_back();f->acquires++;for(int r=0;r<3;++r)parts[r]=f->slots[i][r].data();*slot=(void*)(intptr_t)(i+1);return 1;};
  mh.slot_release=[](void*b,void*slot){auto*f=(m3fake*)b;f->releases++;f->freel.push_back((int)(intptr_t)slot-1);};
  mh.staging=[](void*b,size_t*n)->void*{auto*f=(m3fake*)b;*n=f->staging.size();return f->staging.data();};
  mh.h2d_begin=[](void*b,void*slot,const void*st,const size_t pb[3],void**op)->int{auto*f=(m3fake*)b;int i=(int)(intptr_t)slot-1;const char*s=(const char*)st;for(int r=0;r<3;++r){memcpy(f->slots[i][r].data(),s,pb[r]);s+=pb[r];}*op=new m3fake::fop{1};return 1;};
  mh.d2h_begin=[](void*b,void*const dev[3],const size_t pb[3],void*st,void**op)->int{(void)b;char*d=(char*)st;for(int r=0;r<3;++r){memcpy(d,dev[r],pb[r]);d+=pb[r];}*op=new m3fake::fop{1};return 1;};
  mh.poll=[](void*b,void*op)->int{(void)b;auto*f=(m3fake::fop*)op;if(f->ticks-->0)return 0;delete f;return 1;};

  // model: 2 layers x 4 experts, byte-backed canonical parts; temp-file source
  static unsigned char canon[2][4][3][M3PART];
  int em=99;std::vector<int>ekeys(2*4*3);const void*etensors[2][4][3];
  ok(ggml_expert_store_model_begin(&em),"engine model");
  char sp2[]="/tmp/es2-src-XXXXXX";int sfd=mkstemp(sp2);
  for(int l2=0;l2<2;++l2)for(int e2=0;e2<4;++e2){
    int roles2[3]={1,2,3};void*cp[3];const void*tp[3];size_t bs[3]={M3PART,M3PART,M3PART};
    for(int r=0;r<3;++r){
      for(size_t i=0;i<M3PART;++i)canon[l2][e2][r][i]=(unsigned char)(l2*64+e2*16+r*4+i);
      cp[r]=canon[l2][e2][r];tp[r]=&ekeys[(l2*4+e2)*3+r];etensors[l2][e2][r]=tp[r];
      ggml_expert_store_expect_tensor(&em,tp[r]);
    }
    ok(ggml_expert_store_register_bundle(&em,l2,e2,roles2,tp,cp,bs,nullptr,nullptr),"engine bundle register");
  }
  ok(ggml_expert_store_registration_validate_model(&em),"engine fence");
  // source file: bundles concatenated in registration order
  for(int l2=0;l2<2;++l2)for(int e2=0;e2<4;++e2)for(int r=0;r<3;++r)
    ok(write(sfd,canon[l2][e2][r],M3PART)==(ssize_t)M3PART,"source write");
  int sfds2[]={sfd};auto*esrc=ggml_expert_model_source_create(sfds2,1);ok(esrc!=nullptr,"engine source");
  uint64_t off2=0;
  for(int l2=0;l2<2;++l2)for(int e2=0;e2<4;++e2)for(int r=0;r<3;++r){
    ok(ggml_expert_model_source_add_part(esrc,(uint64_t)l2,e2,r+1,0,off2,M3PART,canon[l2][e2][r]),"source part");
    off2+=M3PART;
  }
  uint64_t bh=0;ok(ggml_expert_model_source_bundle_hash(esrc,0,0,&bh)&&bh!=0,"bundle hash accessor");

  ggml_expert_store_policy_cfg pc;ggml_expert_store_policy_cfg_default(&pc);
  pc.n_layers=2;pc.n_experts=4;pc.slots_per_layer=2;pc.decay=0.9;pc.admit_delay=3;pc.max_promote_delay=64;
  auto*pol=ggml_expert_store_policy_create(&pc);
  ggml_expert_store_limiter_cfg lc;ggml_expert_store_limiter_cfg_default(&lc);
  lc.bytes_per_sec=1e12;lc.burst_bytes=1e12;lc.guard_floor_us=0;
  auto*lim=ggml_expert_store_limiter_create(&lc);
  ggml_expert_store_engine_cfg ecg;ggml_expert_store_engine_cfg_default(&ecg);
  ecg.n_layers=2;ecg.n_experts=4;ecg.max_inflight=2;
  auto*eng=ggml_expert_store_engine_create(&em,esrc,pol,lim,&mh,&ecg);
  ok(eng!=nullptr,"engine create");
  int64_t t=1;auto step=[&](int n){int w=0;for(int i=0;i<n;++i){w+=ggml_expert_store_engine_step(eng,t);t+=10000;}return w;};
  ggml_expert_store_engine_counters ec{};

  // 1. free-capacity promotion of the hottest bundles (slot_txn ordered)
  ggml_expert_store_policy_touch(pol,0,0,8,GGML_EXPERT_STORE_PHASE_DECODE);
  ggml_expert_store_policy_touch(pol,0,1,6,GGML_EXPERT_STORE_PHASE_DECODE);
  ggml_expert_store_policy_touch(pol,1,2,5,GGML_EXPERT_STORE_PHASE_DECODE);
  step(6);
  ok(ggml_expert_store_engine_resident(eng,0,0)&&ggml_expert_store_engine_resident(eng,0,1)&&ggml_expert_store_engine_resident(eng,1,2),
     "hottest bundles promoted into free slots");
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(ec.promotes==3&&ec.verify_fail==0&&ec.rolled_back==0,"clean promotes");
  // device bytes match the GGUF source bytes
  {ggml_expert_store_pin dp{};ok(ggml_expert_store_pin_read(&em,0,0,&dp)&&dp.tier==GGML_EXPERT_STORE_DEVICE,"promoted authority is DEVICE");
   bool bytes_ok=true;for(int r=0;r<3;++r)if(memcmp(dp.parts[r],canon[0][0][r],M3PART))bytes_ok=false;
   ok(bytes_ok,"promoted device copy holds the source bundle bytes");
   ggml_expert_store_pin hp2{};int hr=-1;
   ok(ggml_expert_store_pin_tensor_read_tier(etensors[0][0][0],0,GGML_EXPERT_STORE_HOST,&hp2,&hr),"KEEP_HOST_COPY: host stays pinnable");
   ggml_expert_store_unpin_read(&em,&hp2);ggml_expert_store_unpin_read(&em,&dp);}

  // 2. failure injections fail closed with rollback (promote of (1,3))
  ggml_expert_store_policy_touch(pol,1,3,4,GGML_EXPERT_STORE_PHASE_DECODE);
  setenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_FAIL_READ","1",1);step(2);
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(!ggml_expert_store_engine_resident(eng,1,3)&&ec.rolled_back>=1,"staging read failure rolls back");
  unsetenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_FAIL_READ");
  long long rb=ec.rolled_back;
  setenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_FAIL_H2D","1",1);step(2);
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(!ggml_expert_store_engine_resident(eng,1,3)&&ec.rolled_back>rb,"H2D issue failure rolls back");
  unsetenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_FAIL_H2D");
  setenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_VERIFY_FAIL","1",1);step(4);
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(!ggml_expert_store_engine_resident(eng,1,3)&&ec.verify_fail>=1,"unverified completion rolls back and is counted");
  unsetenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_VERIFY_FAIL");
  {ggml_expert_store_bundle_debug dbg{};
   ok(ggml_expert_store_debug_bundle(&em,1,3,&dbg)&&dbg.authority_tier==GGML_EXPERT_STORE_HOST&&dbg.n_authority_live==1,
      "rolled-back bundle keeps HOST authority");}
  step(4);
  ok(ggml_expert_store_engine_resident(eng,1,3),"same bundle promotes cleanly after injections clear");
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(ec.verify_fail==1,"no further verify failures");

  // 3. delayed admission + eviction through the engine (layer 0)
  ggml_expert_store_policy_commit_tokens(pol,50); // cool history
  ggml_expert_store_policy_touch(pol,0,1,100,GGML_EXPERT_STORE_PHASE_DECODE); // keep (0,1) hot => (0,0) coldest
  ggml_expert_store_policy_touch(pol,0,2,1000,GGML_EXPERT_STORE_PHASE_DECODE); // candidate
  step(1);
  ok(!ggml_expert_store_engine_resident(eng,0,2),"engine honors the admission delay");
  ggml_expert_store_policy_commit_tokens(pol,3);
  ggml_expert_store_policy_touch(pol,0,2,1000,GGML_EXPERT_STORE_PHASE_DECODE);
  // pinned victim defers the demote (never blocks)
  ggml_expert_store_pin vp{};int vr=-1;
  ok(ggml_expert_store_pin_tensor_read_tier(etensors[0][0][0],0,GGML_EXPERT_STORE_DEVICE,&vp,&vr),"pin eviction victim (0,0)");
  ggml_expert_store_engine_counters_get(eng,&ec);const long long defer0=ec.deferred_drain;
  step(2);
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(ggml_expert_store_engine_resident(eng,0,0)&&ec.deferred_drain>defer0,"pinned victim demote deferred, not blocked");
  ggml_expert_store_unpin_read(&em,&vp);
  step(6);
  ok(!ggml_expert_store_engine_resident(eng,0,0)&&ggml_expert_store_engine_resident(eng,0,2),
     "after pin drain: coldest evicted (demote-by-drop), candidate promoted");
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(ec.demotes_drop>=1&&ec.verify_fail==1,"demote-by-drop counted, no new verify failures");

  // 4. demote D2H restore honoring the canonical-address drain rule:
  // manufacture a device-only bundle (retired host copy still pinned)
  {
   void*mslot=nullptr;void*mparts[3];
   ok(mh.slot_acquire(&fb,mparts,&mslot),"manual slot acquire");
   ggml_expert_store_pin oldhost{};
   ok(ggml_expert_store_pin_read(&em,1,0,&oldhost)&&oldhost.tier==GGML_EXPERT_STORE_HOST,"pin host copy of (1,0)");
   for(int r=0;r<3;++r)memcpy(mparts[r],canon[1][0][r],M3PART);
   ggml_expert_store_ticket mt{};
   ok(ggml_expert_store_prepare_copy(&em,1,0,GGML_EXPERT_STORE_DEVICE,mparts,&mt)&&ggml_expert_store_publish_copy(&em,&mt),
      "plain device publish retires the host copy");
   ok(ggml_expert_store_engine_note_resident(eng,1,0,mslot),"note manual residency");
   // layer 1 now holds 3 residents (> quota 2): the hot non-resident (1,1)
   // makes policy want a demote of the coldest resident (1,0), which has no
   // live host copy => D2H restore; the retired host copy is still pinned
   // => canonical drain defers the restore
   ggml_expert_store_policy_touch(pol,1,2,50,GGML_EXPERT_STORE_PHASE_DECODE);
   ggml_expert_store_policy_touch(pol,1,3,50,GGML_EXPERT_STORE_PHASE_DECODE);
   ggml_expert_store_policy_touch(pol,1,1,80,GGML_EXPERT_STORE_PHASE_DECODE);
   ggml_expert_store_policy_commit_tokens(pol,4);
   ggml_expert_store_policy_touch(pol,1,1,80,GGML_EXPERT_STORE_PHASE_DECODE);
   step(1); // observe candidacy
   ggml_expert_store_policy_commit_tokens(pol,4);
   ggml_expert_store_policy_touch(pol,1,1,80,GGML_EXPERT_STORE_PHASE_DECODE);
   ggml_expert_store_engine_counters_get(eng,&ec);const long long defer1=ec.deferred_drain;
   step(3);
   ggml_expert_store_engine_counters_get(eng,&ec);
   ok(ggml_expert_store_engine_resident(eng,1,0)&&ec.deferred_drain>defer1&&ec.demotes_restore==0,
      "canonical-address drain defers the D2H restore while the retired host copy is pinned");
   ggml_expert_store_unpin_read(&em,&oldhost);
   // corrupt-D2H injection: verify fails, device stays authoritative
   setenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_CORRUPT_D2H","1",1);
   step(4);
   ggml_expert_store_engine_counters_get(eng,&ec);
   ok(ggml_expert_store_engine_resident(eng,1,0)&&ec.verify_fail==2&&ec.demotes_restore==0,
      "corrupted D2H detected: rollback keeps device authority (fail closed)");
   unsetenv("LLAMA_EXPERT_STORE_TEST_MIGRATE_CORRUPT_D2H");
   memset(canon[1][0][0],0,M3PART); // restore must rewrite the canonical bytes
   step(8);
   ggml_expert_store_engine_counters_get(eng,&ec);
   ok(!ggml_expert_store_engine_resident(eng,1,0)&&ec.demotes_restore==1,"D2H restore demotes after drain");
   bool restored=true;
   for(size_t i=0;i<M3PART;++i)if(canon[1][0][0][i]!=(unsigned char)(1*64+0*16+0*4+i))restored=false;
   ok(restored,"restore rewrote the canonical host bytes (verified against the load-time hash)");
   ggml_expert_store_bundle_debug dbg{};
   ok(ggml_expert_store_debug_bundle(&em,1,0,&dbg)&&dbg.authority_tier==GGML_EXPERT_STORE_HOST&&dbg.n_authority_live==1,
      "restored bundle has HOST authority");
   step(4); // pending_free drains the retired device copy and frees the slot
   ggml_expert_store_engine_counters_get(eng,&ec);
   ok(ec.pending_free==0,"retired device copy drained, slot reusable");
  }

  // 5. bounded in-flight window: flood candidates, in-flight never exceeds cap
  ggml_expert_store_policy_commit_tokens(pol,10);
  for(int e2=0;e2<4;++e2){ggml_expert_store_policy_touch(pol,0,e2,500+e2,GGML_EXPERT_STORE_PHASE_DECODE);ggml_expert_store_policy_touch(pol,1,e2,500+e2,GGML_EXPERT_STORE_PHASE_DECODE);}
  ggml_expert_store_policy_commit_tokens(pol,10);
  for(int e2=0;e2<4;++e2){ggml_expert_store_policy_touch(pol,0,e2,500+e2,GGML_EXPERT_STORE_PHASE_DECODE);ggml_expert_store_policy_touch(pol,1,e2,500+e2,GGML_EXPERT_STORE_PHASE_DECODE);}
  bool window_ok=true;
  for(int i=0;i<20;++i){ggml_expert_store_engine_step(eng,t);t+=10000;
    ggml_expert_store_engine_counters_get(eng,&ec);if(ec.inflight>2)window_ok=false;}
  ok(window_ok,"bounded in-flight migration window respected");
  step(40);
  ok(ggml_expert_store_engine_converged(eng),"desired map converges");
  ggml_expert_store_engine_counters_get(eng,&ec);
  ok(ec.verify_fail==2&&ec.bytes_local+ec.bytes_remote==ec.bytes_promoted+ec.bytes_demoted,
     "NUMA byte classification covers all migrated bytes");
  ok(ggml_expert_store_policy_overdue_max(pol)<pc.max_promote_delay,"no promotion exceeded the K bound");

  ggml_expert_store_engine_free(eng);
  ggml_expert_store_policy_free(pol);
  ggml_expert_store_limiter_free(lim);
  ggml_expert_model_source_destroy(esrc);close(sfd);unlink(sp2);
  ggml_expert_store_model_end(&em);
 }

 fprintf(stderr,"Expert Store V2 tests: %s\n",fails?"FAILED":"OK");return fails?1:0;
}
