#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc,char**argv){if(argc<4){fprintf(stderr,"usage: %s MODEL OUTPUT PROMPT...\n",argv[0]);return 2;}llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_NONE;llama_model*m=llama_model_load_from_file(argv[1],mp);if(!m)return 3;const llama_vocab*v=llama_model_get_vocab(m);FILE*out=fopen(argv[2],"wb");if(!out)return 4;uint32_t magic=0x4d314c47,n_prompts=argc-3,n_vocab=llama_vocab_n_tokens(v);fwrite(&magic,4,1,out);fwrite(&n_prompts,4,1,out);fwrite(&n_vocab,4,1,out);
 for(int a=3;a<argc;++a){std::string p=argv[a];int32_t n=llama_tokenize(v,p.data(),p.size(),nullptr,0,true,true);if(n>=0)return 5;std::vector<llama_token>tok(-n);if(llama_tokenize(v,p.data(),p.size(),tok.data(),tok.size(),true,true)<0)return 6;auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=512;cp.n_ubatch=512;llama_context*c=llama_init_from_model(m,cp);if(!c)return 7;llama_batch b=llama_batch_get_one(tok.data(),tok.size());std::vector<int8_t> want(tok.size(),1);b.logits=want.data();if(llama_decode(c,b))return 8;uint32_t nt=tok.size();fwrite(&nt,4,1,out);for(uint32_t i=0;i<nt;++i){const float*l=llama_get_logits_ith(c,i);if(!l)return 9;fwrite(l,sizeof(float),n_vocab,out);}llama_free(c);}
 fclose(out);llama_model_free(m);llama_backend_free();return 0;}
