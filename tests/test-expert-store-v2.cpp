#include "../ggml/src/ggml-expert-store-v2.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;
static void ok(bool v,const char*m){if(!v){fprintf(stderr,"FAIL: %s\n",m);++fails;}}
int main(){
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
    fprintf(stderr,"Expert Store V2 tests: %s\n",fails?"FAILED":"OK");return fails?1:0;
}
