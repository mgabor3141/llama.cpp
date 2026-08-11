#include "../ggml/src/ggml-expert-store-v2.h"
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <sys/ioctl.h>
#include <linux/fs.h>
#include <vector>
#include <string>
#include <unistd.h>

static int fails;
static void ok(bool v,const char*m){if(!v){fprintf(stderr,"FAIL: %s\n",m);++fails;}}
int main(int argc,char**argv){
    if(argc==4&&std::string(argv[1])=="--fixture-tamper"){
        int in=open(argv[2],O_RDONLY),out=open(argv[3],O_CREAT|O_TRUNC|O_RDWR,0600);if(in<0||out<0||ioctl(out,FICLONE,in))return 10;close(in);
        gguf_init_params gp={true,nullptr};gguf_context*g=gguf_init_from_file(argv[3],gp);if(!g)return 11;size_t off=0,n=0;for(int i=0;i<gguf_get_n_tensors(g);++i)if(strstr(gguf_get_tensor_name(g,i),"ffn_gate_exps.weight")){off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i);n=gguf_get_tensor_size(g,i)/64;break;}gguf_free(g);if(!n)return 12;
        std::vector<unsigned char>data(n),recovery(n);if(pread(out,data.data(),n,off)!=(ssize_t)n)return 13;int fds[]={out};auto*src=ggml_expert_model_source_create(fds,1);if(!src||!ggml_expert_model_source_add_part(src,0,0,0,off,n,data.data()))return 14;unsigned char x=data[0]^1;if(pwrite(out,&x,1,off)!=1)return 15;size_t got=0;int accepted=ggml_expert_model_source_recovery_read(src,0,0,recovery.data(),recovery.size(),&got);ggml_expert_model_source_destroy(src);close(out);unlink(argv[3]);printf("fixture_expert_offset=%zu bytes=%zu tamper_detected=%d\n",off,n,!accepted);return accepted?16:0;
    }
    const size_t page=ggml_expert_store_page_size();
    auto * b=ggml_backend_buft_alloc_buffer(ggml_backend_expert_store_buffer_type(),4*page);
    ok(b&&ggml_backend_buffer_is_host(b),"arena is host-flavored");
    ggml_init_params ip={ggml_tensor_overhead()*4,nullptr,true}; auto *ctx=ggml_init(ip);
    auto*t=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*page);ggml_set_name(t,"synthetic.experts");
    ok(ggml_backend_tensor_alloc(b,t,ggml_backend_buffer_get_base(b))==GGML_STATUS_SUCCESS,"tensor gets real arena base");
    ok(t->data==ggml_backend_buffer_get_base(b),"canonical tensor address");
    unsigned char in=0x5a,out=0;ggml_backend_tensor_set(t,&in,page+7,1);ggml_backend_tensor_get(t,&out,page+7,1);ok(out==in,"resident callbacks round trip");
    ok(ggml_expert_store_set_resident(b,page,page,0),"create synthetic hole");
    ok(!ggml_expert_store_range_resident(b,page,1),"hole inventory visible");
    pid_t p=fork();if(p==0){unsigned char x;ggml_backend_tensor_get(t,&x,page,1);_exit(0);}int st=0;waitpid(p,&st,0);ok(WIFSIGNALED(st)&&WTERMSIG(st)==SIGABRT,"generic callback loudly aborts on hole");
    ok(ggml_expert_store_set_resident(b,page,page,1),"repopulate canonical page");
    ggml_backend_buffer_free(b);ggml_free(ctx);

    char path[]="/tmp/expert-source-XXXXXX";int fd=mkstemp(path);const char bytes[]="persistent-source-identity";write(fd,bytes,sizeof(bytes));close(fd);
    auto*s=ggml_expert_source_open(path);ggml_expert_source_identity id{};ok(s&&ggml_expert_source_identity_get(s,&id),"source identity captured");
    char moved[128];snprintf(moved,sizeof(moved),"%s.old",path);rename(path,moved);fd=open(path,O_CREAT|O_WRONLY,0600);write(fd,"replacement",11);close(fd);
    char got[sizeof(bytes)]{};uint64_t hash=0;ok(ggml_expert_source_read(s,0,got,sizeof(got),&hash)&&!memcmp(got,bytes,sizeof(bytes)),"lifetime fd survives path replacement");ok(hash!=0&&id.first_kb_xxh3!=0,"xxh3 captured at first read and identity");ggml_expert_source_close(s);unlink(path);unlink(moved);

    ggml_expert_store_registration_reset();
    auto*b2=ggml_backend_buft_alloc_buffer(ggml_backend_expert_store_buffer_type(),page);auto*c2=ggml_init(ip);auto*t2=ggml_new_tensor_1d(c2,GGML_TYPE_I8,16);
    ggml_backend_tensor_alloc(b2,t2,ggml_backend_buffer_get_base(b2));ok(!ggml_expert_store_registration_complete(),"unregistered store tensor blocks fence");
    ggml_expert_store_registration_note(1);ok(ggml_expert_store_registration_complete()&&ggml_expert_store_registration_validate(),"registration completes before graph fence");ggml_backend_buffer_free(b2);ggml_free(c2);
    // A fence with matching zero is valid for non-store models.
    ggml_expert_store_registration_reset();ok(ggml_expert_store_registration_validate(),"zero-store registration fence passes");

    // Review schedule: a generation-N HOST reader survives publication, and
    // canonical HOST reuse is deferred rather than waited on.
    char canonical[32]{};auto*cs=ggml_expert_copy_store_create();ok(ggml_expert_copy_store_register_host(cs,7,canonical),"register canonical host copy");
    ggml_expert_copy_pin old{};ok(ggml_expert_copy_store_pin(cs,7,&old)&&old.tier==0&&old.generation==1,"pin generation-N host copy");
    ok(ggml_expert_copy_store_publish_device(cs,7)&&ggml_expert_copy_store_generation(cs,7)==2,"publish new authoritative copy");
    ok(!ggml_expert_copy_store_try_demote_host(cs,7),"demote deferred while retired canonical copy pinned");
    ok(ggml_expert_copy_store_unpin(cs,7,&old),"generation-qualified old-copy unpin");
    ok(ggml_expert_copy_store_try_demote_host(cs,7)&&ggml_expert_copy_store_generation(cs,7)==3,"canonical address reused only after drain");
    ok(!ggml_expert_copy_store_unpin(cs,7,&old),"stale pin cannot affect replacement host copy");ggml_expert_copy_store_destroy(cs);

    char split[]="/tmp/expert-split-XXXXXX";fd=mkstemp(split);const char part0[]="gate-part";const char part1[]="up-part";write(fd,part0,sizeof(part0));write(fd,part1,sizeof(part1));
    int sfds[]={fd};auto*ms=ggml_expert_model_source_create(sfds,1);ok(ms,"create split-aware source");
    ok(ggml_expert_model_source_add_part(ms,9,4,0,0,sizeof(part0),part0),"index/hash first bundle part");ok(ggml_expert_model_source_add_part(ms,9,4,0,sizeof(part0),sizeof(part1),part1),"index/hash second bundle part");
    char recovered[64]{};size_t recovered_n=0;ok(ggml_expert_model_source_recovery_read(ms,9,4,recovered,sizeof(recovered),&recovered_n)&&recovered_n==sizeof(part0)+sizeof(part1),"verified recovery read");
    char flip='X';pwrite(fd,&flip,1,sizeof(part0)+1);ok(!ggml_expert_model_source_recovery_read(ms,9,4,recovered,sizeof(recovered),&recovered_n),"tampered source rejected by load-time identity");
    ggml_expert_model_source_destroy(ms);close(fd);unlink(split);

    fprintf(stderr,"Expert Store V2 tests: %s\n",fails?"FAILED":"OK");return fails?1:0;
}
